//! §A Asset loading.
//!
//! A compiled model on disk is a directory containing `weights.json` (the
//! [`Manifest`]) plus, per shape bucket, a `.pkt` stream and its `.map.json` /
//! sidecars. [`ModelBundle::load`] reads the manifest and every bucket once at
//! startup; nothing here is on the hot path.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use plow_asset::Manifest;
pub use plow_asset::Phase;

use crate::text::tokenizer::{load_tokenizer_with, Tokenize};
use crate::{Result, RuntimeError};

mod bucket;
// Gated on either vendor, not on `cuda`: the AMD engine binds the same weights
// by the same names. Note this pulls no new dependency — the reader mmaps the
// shards and parses the safetensors header itself, so it needs only `memmap2`,
// which is unconditional.
#[cfg(any(feature = "cuda", feature = "hsa", feature = "cpu"))]
// The prefetcher/slab helpers are GPU upload machinery; a cpu-only build binds directly.
#[cfg_attr(not(any(feature = "cuda", feature = "hsa")), allow(dead_code))]
pub mod checkpoint;
#[cfg(test)]
mod declared_tests;
pub mod serve;
#[cfg(any(feature = "cuda", feature = "hsa", feature = "cpu"))]
pub use checkpoint::Checkpoint;
pub mod devblob;
/// The DSA lightning indexer's fp8 -> bf16 upcast. Gated with `checkpoint` for the same
/// reason `shard` is: it is a rule about how a checkpoint tensor becomes a bound one.
#[cfg(any(feature = "cuda", feature = "hsa"))]
pub mod dsa_indexer;
/// Packet extensions: finding `extension.pkt` beside a serving directory and applying the
/// six-rule load contract in `plow_asset::extension` (docs/arch/19, phases 2 and 3).
pub mod extension;
#[cfg(feature = "gguf")]
pub mod gguf;
/// One read, parse and hash of a packet (and its `build.json`) per load.
pub mod packet_image;
/// Declarative runtime weight binding for `PacketRuntime` packets (`packet_weights.json`).
pub mod packet_weights;
/// Megatron weight sharding. Gated with `checkpoint` — it is the rule for which
/// slice of a checkpoint tensor a rank binds, and useless without one.
#[cfg(any(feature = "cuda", feature = "hsa"))]
pub mod shard;
pub use bucket::{Bucket, BucketKey};

/// One compiled model: its manifest, every shape bucket (keyed by
/// `(phase, batch, seq)` for O(1) dispatch), and the model's tokenizer.
pub struct ModelBundle {
    /// Directory the assets were loaded from (weights resolved relative to it).
    pub dir: PathBuf,
    pub manifest: Manifest,
    buckets: HashMap<BucketKey, Bucket>,
    /// The model's tokenizer — a real HF `tokenizer.json` when present
    /// (feature `hf-tokenizer`), else the byte fallback.
    tokenizer: Arc<dyn Tokenize>,
    /// The checkpoint's own `chat_template.jinja`, compiled once. `None` when
    /// the assets ship no template, in which case the built-in per-family
    /// prompt builders serve instead.
    chat_template: Option<Arc<crate::serve::template::ChatTemplate>>,
    /// What the CHECKPOINT says about sampling defaults and reasoning framing.
    serving: crate::serve::config::ServingConfig,
    serve: Arc<serve::ServeInfo>,
    reasoning: crate::serve::reasoning::ReasoningMode,
    /// Built on the first tool-calling request.
    special_text: std::sync::OnceLock<Arc<crate::serve::tools::SpecialText>>,
    reasoning_specials: std::sync::OnceLock<bool>,
    think_markers:
        std::sync::OnceLock<std::result::Result<Arc<crate::serve::think::ThinkMarkers>, String>>,
    /// vLLM `--chat-template`, set once at startup; replaces the packet's template.
    template_override: std::sync::OnceLock<Arc<crate::serve::template::ChatTemplate>>,
    /// Built on the first `response_format` request: it scans the vocabulary.
    #[cfg(feature = "hf-tokenizer")]
    grammar: std::sync::OnceLock<std::result::Result<Arc<crate::text::guided::GrammarEnv>, String>>,
    is_speech: bool,
    is_audio: bool,
    endpoints: Vec<&'static str>,
}

/// The vendor an assets directory's packet targets, read from its `weights.json` alone.
pub fn target_vendor(dir: &Path) -> Option<hwspec::Vendor> {
    hwspec::registry::lookup(&ModelBundle::target_gpu(dir)?).map(|s| s.vendor)
}

impl ModelBundle {
    /// The `gpu` a bundle's `weights.json` targets, read without loading the bundle.
    pub fn target_gpu(dir: &Path) -> Option<String> {
        #[derive(serde::Deserialize)]
        struct Target {
            gpu: String,
        }
        let raw = std::fs::read(dir.join("weights.json")).ok()?;
        serde_json::from_slice::<Target>(&raw).ok().map(|t| t.gpu)
    }

    /// Load every artifact under `dir`. Validates each address map and packet
    /// stream up front so a bad asset fails loudly at startup, never mid-serve.
    pub fn load(dir: impl AsRef<Path>) -> Result<Self> {
        let dir = dir.as_ref().to_path_buf();
        let manifest_path = dir.join("weights.json");
        let manifest: Manifest = read_json(&manifest_path)?;

        let mut buckets = HashMap::with_capacity(manifest.buckets.len());
        for stat in &manifest.buckets {
            let key = BucketKey::new(&stat.phase, stat.batch, stat.seq);
            let bucket = Bucket::load(&dir, stat)?;
            buckets.insert(key, bucket);
        }

        // Load the model's tokenizer from `tokenizer.json` (byte fallback if
        // absent / feature off). Loaded once at startup, shared per request.
        let checkpoint = serve::checkpoint_dir(&dir);
        let tokenizer = load_tokenizer_with(&dir, &checkpoint);
        let serve = Arc::new(serve::resolve(&dir, &checkpoint)?);
        let chat_template = if serve.from_packet {
            match serve.manifest.chat.as_ref() {
                Some(c) if serve.manifest.declares_response() => {
                    // Version 2: the packet declares the tool syntax and the trace markers;
                    // nothing is read from the template text, and one that does not compile
                    // refuses the load rather than falling back to a builder.
                    declared_template(c, &dir)?
                }
                Some(c) => c.template.clone().and_then(|text| {
                    crate::serve::template::compile(
                        text,
                        c.source
                            .clone()
                            .unwrap_or_else(|| "model.pkt serve.json".into()),
                        c.bos_token.clone(),
                        c.eos_token.clone(),
                    )
                }),
                None => None,
            }
        } else {
            crate::serve::template::load(&dir).or_else(|| crate::serve::template::load(&checkpoint))
        };
        let serving =
            crate::serve::config::ServingConfig::from_defaults(serve.manifest.sampling.as_ref());
        tracing::info!(
            temperature = serving.default_sampling.temperature,
            top_p = serving.default_sampling.top_p,
            top_k = serving.default_sampling.top_k,
            "serving config resolved from the checkpoint"
        );
        match &chat_template {
            Some(t) => {
                tracing::info!(source = %t.source, from_packet = serve.from_packet, "chat template loaded")
            }
            None if serve.from_packet => tracing::info!(
                dir = %dir.display(),
                builtin = ?serve.manifest.chat.as_ref().and_then(|c| c.builtin.as_deref()),
                "the packet carries no chat template"
            ),
            None => tracing::warn!(
                dir = %dir.display(),
                "legacy packet without serve.json and no chat template beside the weights — using \
                 the built-in prompt builders"
            ),
        }

        let reasoning = crate::serve::reasoning::ReasoningMode::resolve(
            &serve,
            chat_template.as_ref().and_then(|t| t.reasoning),
        );

        #[cfg(feature = "cuda")]
        let is_speech = crate::tts::guided_lm::GuidedLmContract::load(&dir)
            .ok()
            .flatten()
            .is_some()
            || crate::tts::SpeechContract::load(&dir)
                .ok()
                .flatten()
                .is_some();
        #[cfg(not(feature = "cuda"))]
        let is_speech = crate::tts::SpeechContract::load(&dir)
            .ok()
            .flatten()
            .is_some();

        let is_audio = !is_speech
            && (dir.join("audio_lm_contract.json").is_file()
                || crate::asr::serving::is_audio_lm(&dir).unwrap_or(false));

        let endpoints = if is_speech {
            vec!["audio/speech"]
        } else if is_audio {
            vec!["audio/transcriptions", "audio/transcriptions/stream"]
        } else {
            vec!["chat/completions", "completions"]
        };

        Ok(ModelBundle {
            dir,
            manifest,
            buckets,
            tokenizer,
            chat_template,
            serving,
            reasoning,
            serve,
            special_text: std::sync::OnceLock::new(),
            reasoning_specials: std::sync::OnceLock::new(),
            think_markers: std::sync::OnceLock::new(),
            template_override: std::sync::OnceLock::new(),
            #[cfg(feature = "hf-tokenizer")]
            grammar: std::sync::OnceLock::new(),
            is_speech,
            is_audio,
            endpoints,
        })
    }

    pub fn is_speech(&self) -> bool {
        self.is_speech
    }

    pub fn is_audio(&self) -> bool {
        self.is_audio
    }

    pub fn endpoints(&self) -> &[&'static str] {
        &self.endpoints
    }

    /// The vocabulary constrained decoding compiles grammars against; `Err` when the tokenizer
    /// cannot give every token's exact bytes.
    #[cfg(feature = "hf-tokenizer")]
    pub fn grammar_env(&self) -> std::result::Result<&Arc<crate::text::guided::GrammarEnv>, &str> {
        self.grammar
            .get_or_init(|| {
                let pieces = self
                    .tokenizer
                    .token_pieces()
                    .ok_or("this tokenizer cannot map every token to its bytes")?;
                let t = std::time::Instant::now();
                let env = crate::text::guided::GrammarEnv::new(
                    pieces,
                    self.tokenizer.vocab_size(),
                    self.tokenizer.added_tokens(),
                )?;
                tracing::info!(
                    ms = t.elapsed().as_millis() as u64,
                    "constrained decoding: vocabulary ready"
                );
                Ok(Arc::new(env))
            })
            .as_ref()
            .map_err(String::as_str)
    }

    /// The tokenizer's special-token text, for stripping after tool-call parsing.
    pub fn special_text(&self) -> &Arc<crate::serve::tools::SpecialText> {
        self.special_text.get_or_init(|| {
            Arc::new(crate::serve::tools::SpecialText::new(
                self.tokenizer.special_tokens(),
            ))
        })
    }

    /// Whether the reasoning markers are special tokens: the generation must then be decoded with
    /// special tokens kept for the split to see them (Gemma 4's `<|channel>` / `<channel|>`).
    pub fn reasoning_in_specials(&self) -> bool {
        *self.reasoning_specials.get_or_init(|| {
            self.reasoning.markers().is_some_and(|(open, close)| {
                let s = self.special_text();
                s.any_in(open) || s.any_in(close)
            })
        })
    }

    /// The reasoning markers as token ids, for thinking control; why not when the model has none
    /// or they are not special tokens. Built (and logged) on first use: it scans the vocabulary.
    pub fn think_markers(
        &self,
    ) -> std::result::Result<Arc<crate::serve::think::ThinkMarkers>, String> {
        self.think_markers
            .get_or_init(|| {
                let markers = self
                    .reasoning
                    .markers()
                    .ok_or_else(|| "the model has no reasoning markers".to_string())?;
                let m = crate::serve::think::ThinkMarkers::tokenize(
                    self.tokenizer.as_ref(),
                    self.special_text(),
                    markers,
                );
                match &m {
                    Ok(m) => tracing::info!(
                        open = markers.0,
                        open_id = m.open,
                        close = markers.1,
                        close_id = m.close,
                        newline_ids = m.newline.len(),
                        "thinking control: marker ids"
                    ),
                    Err(e) => tracing::warn!(error = %e, "thinking control unavailable"),
                }
                m.map(Arc::new)
            })
            .clone()
    }

    /// The checkpoint's serving config (sampling defaults + reasoning framing).
    pub fn serving(&self) -> &crate::serve::config::ServingConfig {
        &self.serving
    }

    /// The serve manifest: the packet's `serve.json`, or a legacy packet's checkpoint reads.
    pub fn serve(&self) -> &serve::ServeInfo {
        &self.serve
    }

    pub fn reasoning(&self) -> crate::serve::reasoning::ReasoningMode {
        self.reasoning
    }

    /// The model's advertised name (its API slug source).
    pub fn network(&self) -> &str {
        &self.manifest.network
    }

    /// Tokens its downstream stage consumes together (a speech packet's codec frame), 1 when
    /// none: a decode quantum that ends mid-group holds the finished part of a frame back.
    pub fn decode_token_group(&self) -> usize {
        crate::tts::SpeechContract::load(&self.dir)
            .ok()
            .flatten()
            .map_or(1, |c| c.frame_codes.max(1))
    }

    /// The model's tokenizer (real HF tokenizer when available, else bytes).
    pub fn tokenizer(&self) -> &Arc<dyn Tokenize> {
        &self.tokenizer
    }

    /// The checkpoint's compiled chat template, when it ships one.
    pub fn chat_template(&self) -> Option<&Arc<crate::serve::template::ChatTemplate>> {
        self.template_override.get().or(self.chat_template.as_ref())
    }

    /// vLLM `--chat-template`: `t` is a file or the template text. The reasoning framing stays the
    /// one resolved at load; a template whose markers differ is refused.
    pub fn override_chat_template(&self, t: &str) -> std::result::Result<(), String> {
        let (text, source) = match std::fs::read_to_string(t) {
            Ok(text) => (text, t.to_string()),
            Err(_) if t.contains("{%") || t.contains("{{") => {
                (t.to_string(), "--chat-template".into())
            }
            Err(e) => return Err(format!("{t}: {e}")),
        };
        let compiled = match &self.chat_template {
            Some(base) => base.recompile(text, source),
            None => crate::serve::template::ChatTemplate::compile(text, source, None, None),
        }
        .map_err(|e| format!("the template does not compile: {e}"))?;
        if let (Some(m), Some(own)) = (compiled.reasoning, self.reasoning.markers()) {
            if m != own {
                return Err(format!(
                    "it frames the trace with {}…{}, the model's packet with {}…{}",
                    m.0, m.1, own.0, own.1
                ));
            }
        }
        tracing::info!(source = %compiled.source, "chat template overridden");
        let _ = self.template_override.set(compiled);
        Ok(())
    }

    /// Look up the compiled bucket serving `(phase, batch, seq)`.
    pub fn bucket(&self, key: BucketKey) -> Option<&Bucket> {
        self.buckets.get(&key)
    }

    /// Every compiled bucket key, for admission's bucket-ladder rounding (§I).
    pub fn bucket_keys(&self) -> impl Iterator<Item = BucketKey> + '_ {
        self.buckets.keys().copied()
    }

    pub fn bucket_count(&self) -> usize {
        self.buckets.len()
    }
}

/// Read + deserialize a JSON artifact, attributing errors to its path.
/// A version-2 packet's chat template, compiled with what the packet declares (the manifest was
/// validated at parse, so the ids are known and the template compiled once already).
fn declared_template(
    c: &plow_asset::serve_manifest::ChatSpec,
    dir: &Path,
) -> Result<Option<Arc<crate::serve::template::ChatTemplate>>> {
    let Some(text) = c.template.clone() else {
        return Ok(None);
    };
    let response = c.response.as_ref().ok_or_else(|| {
        RuntimeError::Device(format!(
            "{}: serve.json declares no response",
            dir.display()
        ))
    })?;
    let tools = response.tool_support().ok_or_else(|| {
        RuntimeError::Device(format!(
            "{}: serve.json declares tool syntax {:?}, which this build does not parse",
            dir.display(),
            response.tools
        ))
    })?;
    let reasoning = crate::serve::reasoning::ReasoningMode::declared(&response.reasoning).markers();
    crate::serve::template::ChatTemplate::compile_declared(
        text,
        c.source
            .clone()
            .unwrap_or_else(|| "model.pkt serve.json".into()),
        c.bos_token.clone(),
        c.eos_token.clone(),
        tools,
        reasoning,
    )
    .map(Some)
    .map_err(|e| {
        RuntimeError::Device(format!(
            "{}: chat template does not compile: {e}",
            dir.display()
        ))
    })
}

pub(crate) fn read_json<T: serde::de::DeserializeOwned>(path: &Path) -> Result<T> {
    let bytes = fs::read(path).map_err(|source| RuntimeError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    serde_json::from_slice(&bytes).map_err(|source| RuntimeError::Json {
        path: path.to_path_buf(),
        source,
    })
}
