//! §H Tokenizer — the HuggingFace `tokenizers` library (BPE / WordPiece /
//! Unigram, loads a model's `tokenizer.json`) under the `hf-tokenizer` feature;
//! a byte-level fallback stands in by default so the runtime works offline.
//!
//! [`load_tokenizer`] picks the best available tokenizer for a model directory:
//! a real `tokenizer.json` when present (feature on), else [`ByteTokenizer`].

use std::path::Path;
use std::sync::Arc;

/// A tokenizer the runtime can encode/decode with. `Send + Sync` so a loaded
/// tokenizer can be shared across the async request handlers.
pub trait Tokenize: Send + Sync {
    fn encode(&self, text: &str) -> Vec<u32>;
    fn encode_with_special_tokens(&self, text: &str, _add_special_tokens: bool) -> Vec<u32> {
        self.encode(text)
    }
    fn decode(&self, ids: &[u32]) -> String;
    /// `decode` keeping special tokens as their text (tool-call parsers read the markers).
    fn decode_keep_special(&self, ids: &[u32]) -> String {
        self.decode(ids)
    }
    /// Append `decode` (or `decode_keep_special`) of `ids` to `out`; the per-token detokenize
    /// calls this into reused buffers.
    fn decode_append(&self, ids: &[u32], keep_special: bool, out: &mut String) {
        out.push_str(&if keep_special {
            self.decode_keep_special(ids)
        } else {
            self.decode(ids)
        });
    }
    /// Fast-path lookup for a single token that decodes to a standalone valid UTF-8 slice without
    /// interacting with neighbouring tokens (no byte fallback, no partial multibyte sequence).
    fn fast_token_text(&self, _id: u32, _keep_special: bool) -> Option<&str> {
        None
    }
    /// The text of every token `decode` drops as special.
    fn special_tokens(&self) -> Vec<String> {
        Vec::new()
    }
    /// Number of token ids accepted by the model embedding table.
    fn vocab_size(&self) -> usize;
    /// An upper bound on the input bytes one token covers; `usize::MAX` when unknown.
    fn max_token_bytes(&self) -> usize {
        usize::MAX
    }
    /// Every id's bytes in the decoded output (`None`: special, or not a token), for constrained
    /// decoding; `None` when the tokenizer cannot say exactly.
    fn token_pieces(&self) -> Option<Vec<Option<Vec<u8>>>> {
        None
    }
    /// Every added token (special or not) and its id: call markers a grammar pins to one token.
    fn added_tokens(&self) -> Vec<(String, u32)> {
        Vec::new()
    }
    /// True for the byte-fallback tokenizer. A real model served through the
    /// byte fallback produces silent garbage (the ids bear no relation to the
    /// checkpoint's vocab), so the GPU-engine install path refuses it loudly.
    fn is_byte_fallback(&self) -> bool {
        false
    }
}

/// UTF-8 byte tokenizer: id = byte value. Deterministic, dependency-free — the
/// fallback when no `tokenizer.json` is present or the feature is off.
pub struct ByteTokenizer;

impl Tokenize for ByteTokenizer {
    fn encode(&self, text: &str) -> Vec<u32> {
        text.bytes().map(|b| b as u32).collect()
    }

    /// Ids past the byte range (a `/detokenize` caller's) are skipped, not wrapped onto a byte.
    fn decode(&self, ids: &[u32]) -> String {
        let bytes: Vec<u8> = ids.iter().filter_map(|&id| u8::try_from(id).ok()).collect();
        String::from_utf8_lossy(&bytes).into_owned()
    }

    fn decode_append(&self, ids: &[u32], _keep_special: bool, out: &mut String) {
        thread_local! {
            static BYTES: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
        }
        BYTES.with_borrow_mut(|bytes| {
            bytes.clear();
            bytes.extend(ids.iter().filter_map(|&id| u8::try_from(id).ok()));
            out.push_str(&String::from_utf8_lossy(bytes));
        });
    }

    fn fast_token_text(&self, id: u32, _keep_special: bool) -> Option<&str> {
        if id < 128 {
            const ASCII: [&str; 128] = [
                "\x00", "\x01", "\x02", "\x03", "\x04", "\x05", "\x06", "\x07", "\x08", "\t", "\n",
                "\x0b", "\x0c", "\r", "\x0e", "\x0f", "\x10", "\x11", "\x12", "\x13", "\x14",
                "\x15", "\x16", "\x17", "\x18", "\x19", "\x1a", "\x1b", "\x1c", "\x1d", "\x1e",
                "\x1f", " ", "!", "\"", "#", "$", "%", "&", "'", "(", ")", "*", "+", ",", "-", ".",
                "/", "0", "1", "2", "3", "4", "5", "6", "7", "8", "9", ":", ";", "<", "=", ">",
                "?", "@", "A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M", "N",
                "O", "P", "Q", "R", "S", "T", "U", "V", "W", "X", "Y", "Z", "[", "\\", "]", "^",
                "_", "`", "a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l", "m", "n",
                "o", "p", "q", "r", "s", "t", "u", "v", "w", "x", "y", "z", "{", "|", "}", "~",
                "\x7f",
            ];
            Some(ASCII[id as usize])
        } else {
            None
        }
    }

    fn vocab_size(&self) -> usize {
        256
    }

    fn max_token_bytes(&self) -> usize {
        1
    }

    fn is_byte_fallback(&self) -> bool {
        true
    }
}

/// Load the best tokenizer for a compiled-model directory: a real HF
/// `tokenizer.json` (feature `hf-tokenizer`) when present, else the byte
/// fallback. Never fails — a missing/broken tokenizer degrades to bytes with a
/// warning, so serving still works.
pub fn load_tokenizer(dir: &Path) -> Arc<dyn Tokenize> {
    load_tokenizer_with(dir, &dir.join("checkpoint"))
}

/// [`load_tokenizer`] for a bundle whose HF files live in `checkpoint` (see
/// `asset::serve::checkpoint_dir`): `dir` first, then `checkpoint`.
pub fn load_tokenizer_with(dir: &Path, checkpoint: &Path) -> Arc<dyn Tokenize> {
    #[cfg(feature = "hf-tokenizer")]
    {
        let path = [
            dir.join("tokenizer.json"),
            checkpoint.join("tokenizer.json"),
            dir.join("tokenizer-compat/tokenizer.json"),
            checkpoint.join("tokenizer-compat/tokenizer.json"),
        ]
        .into_iter()
        .find(|p| p.exists())
        .unwrap_or_else(|| dir.join("tokenizer.json"));
        if path.exists() {
            match HfTokenizer::from_file(&path) {
                Ok(t) => {
                    tracing::info!(path = %path.display(), "loaded HF tokenizer");
                    return Arc::new(t);
                }
                Err(e) => {
                    tracing::warn!(error = %e, "tokenizer.json failed to load; byte fallback")
                }
            }
        }
        for base in [dir, checkpoint] {
            if base.join("vocab.json").is_file() && base.join("merges.txt").is_file() {
                match HfTokenizer::from_qwen2_files(base) {
                    Ok(t) => return Arc::new(t),
                    Err(e) => tracing::warn!(error = %e, "Qwen2 tokenizer failed to load"),
                }
            }
        }
    }
    let _ = (dir, checkpoint);
    Arc::new(ByteTokenizer)
}

/// A HuggingFace `tokenizers`-backed tokenizer loaded from a `tokenizer.json`.
#[cfg(feature = "hf-tokenizer")]
pub struct HfTokenizer {
    inner: tokenizers::Tokenizer,
    #[cfg(feature = "fastokens")]
    encoder: Option<Box<fastokens::Tokenizer>>,
    /// `get_vocab_size(true)` rebuilds the whole vocab map per call (~10 ms on a 154k vocab);
    /// the vocabulary never changes after load.
    vocab_size: usize,
    max_token_bytes: usize,
    fast: bool,
    /// Smallest split-encode piece in bytes; `None` encodes serially.
    split_min: Option<usize>,
    /// Allocation-free exact decode for the decoder chains it emulates.
    table: Option<super::detok::DecodeTable>,
}

/// Pre-tokenizer patterns under which a single ASCII space between two ASCII letters always ends
/// one pre-token and starts the next, with no lookaround reaching across it. Encoding pieces cut
/// there gives the whole-text ids. GLM-5.x `tokenizer.json`, then the Qwen2 override below.
#[cfg(feature = "hf-tokenizer")]
const SPLIT_SAFE_PATTERNS: &[&str] = &[
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
    QWEN2_PATTERN,
];

#[cfg(feature = "hf-tokenizer")]
const QWEN2_PATTERN: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// Smallest piece a split encode hands a thread, unless `PLOW_ENCODE_SPLIT_MIN` overrides it.
/// This is the real cap on a prompt's encode parallelism, not the pool size: an 8192-token prompt
/// is about 32 KB, so at 4096 it splits 8 ways however many threads the pool has.
#[cfg(feature = "hf-tokenizer")]
const SPLIT_MIN_BYTES: usize = 4096;

/// Split-encode defaults for a metaspace one-word BPE, which otherwise encodes a whole prompt as
/// ONE word, serially, inside TTFT. Gemma-4 served wall (bench-like prompts, 16 threads, 512 B):
/// 46.0 -> 43.7 ms at 1k, 131.6 -> 122.4 at 4k (26B); C1 TTFT 50.1 -> 47.3 ms at 1k (12B). A 1k
/// prompt is ~5 KB, so the 4096-byte floor would not split it.
#[cfg(feature = "hf-tokenizer")]
const ONE_WORD_THREADS: u32 = 16;
#[cfg(feature = "hf-tokenizer")]
const ONE_WORD_SPLIT_MIN_BYTES: usize = 512;

#[cfg(feature = "hf-tokenizer")]
static ENCODE_POOL: std::sync::OnceLock<Option<rayon::ThreadPool>> = std::sync::OnceLock::new();

/// Gemma-class tokenizers: the normalizer turns every space into `▁`, so the Split-on-space
/// pre-tokenizer never fires and BPE sees ONE word — 8.9 ms for a 4k-token prompt, inside TTFT.
/// A cut before a space that sits between two ASCII letters is exact iff no vocabulary token has
/// an ASCII letter directly before `▁`: every merge result is a vocabulary token, so the first
/// merge to cross the cut would have to be one. (Gemma-4's only word->space token is `>▁</`.)
#[cfg(feature = "hf-tokenizer")]
fn metaspace_bpe_split_safe(t: &tokenizers::Tokenizer) -> bool {
    let json = |v: Option<serde_json::Value>| v.unwrap_or_default();
    let norm = json(
        t.get_normalizer()
            .and_then(|n| serde_json::to_value(n).ok()),
    );
    let pre = json(
        t.get_pre_tokenizer()
            .and_then(|p| serde_json::to_value(p).ok()),
    );
    norm["type"] == "Replace"
        && norm["pattern"]["String"] == " "
        && norm["content"] == "\u{2581}"
        && pre["type"] == "Split"
        && pre["pattern"]["String"] == " "
        && pre["behavior"] == "MergedWithPrevious"
        && pre["invert"] == false
        && !t.get_vocab(false).keys().any(|k| {
            k.as_bytes()
                .windows(4)
                .any(|w| w[0].is_ascii_alphabetic() && w[1..] == *"\u{2581}".as_bytes())
        })
}

#[cfg(feature = "hf-tokenizer")]
fn split_safe(t: &tokenizers::Tokenizer) -> bool {
    use tokenizers::PostProcessor;
    let pre = t
        .get_pre_tokenizer()
        .and_then(|p| serde_json::to_value(p).ok())
        .unwrap_or_default();
    let steps = pre["pretokenizers"]
        .as_array()
        .map_or(&[][..], Vec::as_slice);
    let pre_ok = pre["type"] == "Sequence"
        && matches!(steps, [split, byte_level]
            if split["type"] == "Split"
                && split["pattern"]["Regex"].as_str().is_some_and(|r| SPLIT_SAFE_PATTERNS.contains(&r))
                && split["behavior"] == "Isolated"
                && split["invert"] == false
                && byte_level["type"] == "ByteLevel"
                && byte_level["add_prefix_space"] == false
                && byte_level["use_regex"] == false);
    ((pre_ok && t.get_normalizer().is_none()) || metaspace_bpe_split_safe(t))
        && t.get_truncation().is_none()
        && t.get_padding().is_none()
        && t.get_post_processor()
            .map_or(true, |p| p.added_tokens(false) == 0)
        && matches!(t.get_model(), tokenizers::models::ModelWrapper::BPE(b) if b.dropout.is_none())
        && t.get_added_tokens_decoder()
            .values()
            .all(|a| !a.lstrip && !a.rstrip && !a.single_word && !a.content.contains(' '))
}

/// Cut `text` into at most `parts` pieces, each cut just before a space that sits between two
/// ASCII letters.
#[cfg(feature = "hf-tokenizer")]
fn split_pieces(text: &str, parts: usize) -> Vec<&str> {
    let b = text.as_bytes();
    let mut out = Vec::with_capacity(parts);
    let mut start = 0;
    for i in 1..parts {
        let mut p = (b.len() * i / parts).max(start + 1);
        while p + 1 < b.len()
            && !(b[p] == b' ' && b[p - 1].is_ascii_alphabetic() && b[p + 1].is_ascii_alphabetic())
        {
            p += 1;
        }
        if p + 1 >= b.len() {
            break;
        }
        out.push(&text[start..p]);
        start = p;
    }
    out.push(&text[start..]);
    out
}

#[cfg(feature = "hf-tokenizer")]
fn encode_split(
    inner: &tokenizers::Tokenizer,
    pool: &rayon::ThreadPool,
    text: &str,
    add_special_tokens: bool,
    floor: usize,
) -> Option<Vec<u32>> {
    use rayon::prelude::*;
    let parts = (text.len() / floor).min(pool.current_num_threads());
    if parts < 2 {
        return None;
    }
    let pieces = split_pieces(text, parts);
    let ids: tokenizers::Result<Vec<Vec<u32>>> = pool.install(|| {
        pieces
            .par_iter()
            .map(|p| {
                inner
                    .encode_fast(*p, add_special_tokens)
                    .map(|e| e.get_ids().to_vec())
            })
            .collect()
    });
    Some(ids.map(|v| v.concat()).unwrap_or_default())
}

#[cfg(feature = "hf-tokenizer")]
impl HfTokenizer {
    #[cfg(feature = "fastokens")]
    fn bpe_encoder(
        inner: &tokenizers::Tokenizer,
        vocab_size: usize,
    ) -> Option<Box<fastokens::Tokenizer>> {
        if !matches!(inner.get_model(), tokenizers::models::ModelWrapper::BPE(b)
            if b.dropout.is_none() && !b.ignore_merges)
            || inner.get_truncation().is_some()
            || inner.get_padding().is_some()
        {
            return None;
        }
        // Serialize the effective pipeline, including any checkpoint-specific overrides.
        let encoder = fastokens::Tokenizer::from_json(serde_json::to_value(inner).ok()?).ok()?;
        if encoder.vocab_size() != vocab_size {
            return None;
        }
        let check = |probe: &str| {
            for special in [false, true] {
                if encoder.encode_with_special_tokens(probe, special).ok()?
                    != inner.encode_fast(probe, special).ok()?.get_ids()
                {
                    return None;
                }
            }
            Some(())
        };
        for probe in [
            "",
            " hello\nworld  123!",
            "a\u{301} 日本 नमस्ते 🦀",
            "\r\n\t\0🧑🏿‍💻",
            "<|im_start|>user\n<start_of_turn>",
        ] {
            check(probe)?;
        }
        for token in inner.get_added_vocabulary().get_vocab().keys() {
            check(token)?;
            check(&format!("a {token} b"))?;
            check(&format!("a{token}b"))?;
            check(&format!("{token}{token}"))?;
        }
        Some(Box::new(encoder))
    }

    pub fn from_qwen2_files(dir: &Path) -> crate::Result<Self> {
        let fail = |e: String| crate::RuntimeError::Msg(format!("Qwen2 tokenizer: {e}"));
        let config: serde_json::Value = serde_json::from_slice(
            &std::fs::read(dir.join("tokenizer_config.json")).map_err(|e| fail(e.to_string()))?,
        )
        .map_err(|e| fail(e.to_string()))?;
        if !matches!(
            config["tokenizer_class"].as_str(),
            Some("Qwen2Tokenizer" | "Qwen2TokenizerFast")
        ) {
            return Err(fail(
                "vocab/merges loading requires a Qwen2 tokenizer class".into(),
            ));
        }
        let model = tokenizers::models::bpe::BPE::from_file(
            &dir.join("vocab.json").to_string_lossy(),
            &dir.join("merges.txt").to_string_lossy(),
        )
        .build()
        .map_err(|e| fail(e.to_string()))?;
        let mut inner = tokenizers::Tokenizer::new(model);
        let added = config["added_tokens_decoder"]
            .as_object()
            .ok_or_else(|| fail("missing added_tokens_decoder".into()))?;
        let mut tokens = added
            .iter()
            .map(|(id, value)| {
                let id = id.parse::<u32>().map_err(|e| fail(e.to_string()))?;
                let token: tokenizers::AddedToken =
                    serde_json::from_value(value.clone()).map_err(|e| fail(e.to_string()))?;
                Ok((id, token))
            })
            .collect::<crate::Result<Vec<_>>>()?;
        tokens.sort_by_key(|(id, _)| *id);
        for (id, token) in tokens {
            let content = token.content.clone();
            inner.add_tokens([token]).map_err(|e| fail(e.to_string()))?;
            if inner.token_to_id(&content) != Some(id) {
                return Err(fail(format!("token {content:?} must have id {id}")));
            }
        }
        Self::qwen2_processors(&mut inner, &config)?;
        Ok(Self::loaded(inner))
    }

    fn loaded(inner: tokenizers::Tokenizer) -> Self {
        let rt = crate::config::RuntimeConfig::get();
        let one_word = (rt.encode_threads.is_none() || rt.encode_split_min.is_none())
            && metaspace_bpe_split_safe(&inner);
        let threads = rt.encode_threads.or(one_word.then_some(ONE_WORD_THREADS));
        let floor = rt.encode_split_min.map_or(
            if one_word {
                ONE_WORD_SPLIT_MIN_BYTES
            } else {
                SPLIT_MIN_BYTES
            },
            |n| (n as usize).max(1),
        );
        let split = match threads.filter(|&n| n >= 2) {
            Some(_) if !split_safe(&inner) => {
                tracing::warn!("PLOW_ENCODE_THREADS: tokenizer is not split-safe; encoding serially");
                false
            }
            Some(n) => ENCODE_POOL
                .get_or_init(|| {
                    rayon::ThreadPoolBuilder::new()
                        .num_threads(n as usize)
                        .thread_name(|i| format!("plow-encode-{i}"))
                        .build()
                        .map_err(|e| tracing::warn!(error = %e, "PLOW_ENCODE_THREADS: pool build failed; encoding serially"))
                        .ok()
                })
                .is_some(),
            None => false,
        };
        // A vocabulary string is never shorter than the input it covers (byte-level and `▁` encode
        // a byte as 1-3 bytes); the margin covers a normalizer that composes (NFKC Hangul is 3:1).
        let max_token_bytes = inner
            .get_vocab(true)
            .keys()
            .map(String::len)
            .max()
            .unwrap_or(1)
            .saturating_mul(4);
        let vocab_size = inner.get_vocab_size(true);
        HfTokenizer {
            #[cfg(feature = "fastokens")]
            encoder: if rt.encode_fast {
                Self::bpe_encoder(&inner, vocab_size)
            } else {
                None
            },
            vocab_size,
            max_token_bytes,
            table: super::detok::DecodeTable::build(&inner),
            inner,
            fast: rt.encode_fast,
            split_min: split.then_some(floor),
        }
    }

    /// Load a `tokenizer.json` from disk.
    pub fn from_file(path: &std::path::Path) -> crate::Result<Self> {
        let mut inner = tokenizers::Tokenizer::from_file(path)
            .map_err(|e| crate::RuntimeError::Msg(format!("tokenizer load: {e}")))?;
        if let Some(dir) = path.parent() {
            let config = [
                dir.join("tokenizer_config.json"),
                dir.join("checkpoint/tokenizer_config.json"),
            ]
            .into_iter()
            .find_map(|p| std::fs::read(p).ok())
            .and_then(|b| serde_json::from_slice::<serde_json::Value>(&b).ok());
            if let Some(config) = config.filter(|c| {
                matches!(
                    c["tokenizer_class"].as_str(),
                    Some("Qwen2Tokenizer" | "Qwen2TokenizerFast")
                )
            }) {
                Self::qwen2_processors(&mut inner, &config)?;
            }
        }
        Ok(Self::loaded(inner))
    }

    fn qwen2_processors(
        inner: &mut tokenizers::Tokenizer,
        config: &serde_json::Value,
    ) -> crate::Result<()> {
        use tokenizers::pre_tokenizers::{
            byte_level::ByteLevel,
            sequence::Sequence,
            split::{Split, SplitPattern},
        };
        // Transformers reconstructs Qwen2's processors from its class, overriding
        // tokenizer.json's combining-mark regex. Match that reference API behavior.
        let split = Split::new(
                    SplitPattern::Regex(r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+".into()),
                    tokenizers::SplitDelimiterBehavior::Isolated, false,
                ).map_err(|e| crate::RuntimeError::Msg(format!("Qwen2 tokenizer: {e}")))?;
        let prefix = config["add_prefix_space"].as_bool().unwrap_or(false);
        inner.with_pre_tokenizer(Some(Sequence::new(vec![
            split.into(),
            ByteLevel::new(prefix, true, false).into(),
        ])));
        inner.with_decoder(Some(ByteLevel::default()));
        Ok(())
    }
}

#[cfg(feature = "hf-tokenizer")]
impl Tokenize for HfTokenizer {
    fn encode(&self, text: &str) -> Vec<u32> {
        self.encode_with_special_tokens(text, false)
    }

    fn encode_with_special_tokens(&self, text: &str, add_special_tokens: bool) -> Vec<u32> {
        #[cfg(feature = "fastokens")]
        if let Some(encoder) = &self.encoder {
            if let Ok(ids) = encoder.encode_with_special_tokens(text, add_special_tokens) {
                return ids;
            }
        }
        if let (Some(floor), Some(Some(pool))) = (self.split_min, ENCODE_POOL.get()) {
            if let Some(ids) = encode_split(&self.inner, pool, text, add_special_tokens, floor) {
                return ids;
            }
        }
        if self.fast {
            self.inner.encode_fast(text, add_special_tokens)
        } else {
            self.inner.encode(text, add_special_tokens)
        }
        .map(|e| e.get_ids().to_vec())
        .unwrap_or_default()
    }

    fn decode(&self, ids: &[u32]) -> String {
        match &self.table {
            Some(t) => {
                let mut s = String::new();
                t.decode_into(ids, true, &mut s);
                s
            }
            None => self.inner.decode(ids, true).unwrap_or_default(),
        }
    }

    fn decode_keep_special(&self, ids: &[u32]) -> String {
        match &self.table {
            Some(t) => {
                let mut s = String::new();
                t.decode_into(ids, false, &mut s);
                s
            }
            None => self.inner.decode(ids, false).unwrap_or_default(),
        }
    }

    fn decode_append(&self, ids: &[u32], keep_special: bool, out: &mut String) {
        match &self.table {
            Some(t) => t.decode_into(ids, !keep_special, out),
            None => out.push_str(&self.inner.decode(ids, !keep_special).unwrap_or_default()),
        }
    }

    fn fast_token_text(&self, id: u32, keep_special: bool) -> Option<&str> {
        self.table
            .as_ref()
            .and_then(|t| t.fast_text(id as usize, !keep_special))
    }

    fn token_pieces(&self) -> Option<Vec<Option<Vec<u8>>>> {
        self.table.as_ref().map(|t| t.pieces())
    }

    fn added_tokens(&self) -> Vec<(String, u32)> {
        self.inner
            .get_added_tokens_decoder()
            .into_iter()
            .map(|(id, t)| (t.content, id))
            .collect()
    }

    fn special_tokens(&self) -> Vec<String> {
        self.inner
            .get_added_tokens_decoder()
            .into_values()
            .filter(|t| t.special)
            .map(|t| t.content)
            .collect()
    }

    fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    fn max_token_bytes(&self) -> usize {
        self.max_token_bytes
    }
}

#[cfg(all(test, feature = "hf-tokenizer"))]
mod tests {
    use super::*;
    use std::str::FromStr;

    #[test]
    fn byte_decode_skips_ids_past_a_byte() {
        assert_eq!(ByteTokenizer.decode(&[104, 0x168, u32::MAX, 105]), "hi");
    }

    fn glm_like(add_prefix_space: bool) -> tokenizers::Tokenizer {
        use tokenizers::pre_tokenizers::byte_level::ByteLevel;
        let mut alphabet: Vec<char> = ByteLevel::alphabet().into_iter().collect();
        alphabet.sort_unstable();
        let mut vocab: serde_json::Map<String, serde_json::Value> = alphabet
            .iter()
            .enumerate()
            .map(|(i, c)| (c.to_string(), i.into()))
            .collect();
        let merges = [
            "h e", "l l", "he ll", "Ġ w", "Ġw o", "o r", "Ġ a", "i t", "' s", "1 2",
        ];
        for m in merges {
            let n = vocab.len();
            vocab.insert(m.replace(' ', ""), n.into());
        }
        let n = vocab.len();
        let json = serde_json::json!({
            "version": "1.0", "truncation": null, "padding": null, "normalizer": null,
            "added_tokens": [{"id": n, "content": "<|user|>", "single_word": false, "lstrip": false,
                "rstrip": false, "normalized": false, "special": true}],
            "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
                {"type": "Split", "pattern": {"Regex": SPLIT_SAFE_PATTERNS[0]}, "behavior": "Isolated", "invert": false},
                {"type": "ByteLevel", "add_prefix_space": add_prefix_space, "trim_offsets": true, "use_regex": false}]},
            "post_processor": {"type": "ByteLevel", "add_prefix_space": true, "trim_offsets": false, "use_regex": true},
            "decoder": null,
            "model": {"type": "BPE", "dropout": null, "unk_token": null, "continuing_subword_prefix": null,
                "end_of_word_suffix": null, "fuse_unk": false, "byte_fallback": false, "ignore_merges": true,
                "vocab": vocab, "merges": merges}
        });
        tokenizers::Tokenizer::from_str(&json.to_string()).unwrap()
    }

    fn texts() -> Vec<String> {
        let frags = [
            "hello", " world", "it's", " a", "  ", "\n", "\r\n", "\t", "123", "4567", "é", "日本",
            "<|user|>", "x", " 's", "!?", "a b", "a  b", "a \nb", "ab12 cd", " ", "Z",
        ];
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        (0..64)
            .map(|_| {
                let mut s = String::new();
                while s.len() < 40_000 {
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    s.push_str(frags[(seed % frags.len() as u64) as usize]);
                }
                s
            })
            .collect()
    }

    #[test]
    fn pieces_cut_only_between_ascii_letters_and_rejoin() {
        for text in texts() {
            for parts in [2, 3, 8] {
                let pieces = split_pieces(&text, parts);
                assert!(pieces.len() <= parts);
                assert_eq!(pieces.concat(), text);
                for w in pieces.windows(2) {
                    let (a, b) = (w[0].as_bytes(), w[1].as_bytes());
                    assert!(a.last().unwrap().is_ascii_alphabetic());
                    assert!(b[0] == b' ' && b[1].is_ascii_alphabetic());
                }
            }
        }
        assert_eq!(split_pieces("no-cut-here", 4), vec!["no-cut-here"]);
    }

    #[test]
    fn split_encode_matches_whole_text_encode() {
        let t = glm_like(false);
        assert!(split_safe(&t));
        assert!(!split_safe(&glm_like(true)));
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(8)
            .build()
            .unwrap();
        for text in texts() {
            for special in [false, true] {
                let whole = t.encode(text.as_str(), special).unwrap().get_ids().to_vec();
                let split = encode_split(&t, &pool, &text, special, SPLIT_MIN_BYTES)
                    .expect("long text splits");
                assert_eq!(split, whole);
            }
        }
        assert!(encode_split(&t, &pool, "hello world", false, SPLIT_MIN_BYTES).is_none());
    }

    /// Gemma's shape: space -> `▁` normalizer, a Split-on-space that never fires, one-word BPE.
    /// `letter_space` adds the token that makes a letter-space-letter cut unsafe.
    fn gemma_like(letter_space: bool) -> tokenizers::Tokenizer {
        let mut alphabet: Vec<char> = texts().concat().chars().filter(|&c| c != ' ').collect();
        alphabet.push('\u{2581}');
        alphabet.sort_unstable();
        alphabet.dedup();
        let mut vocab: serde_json::Map<String, serde_json::Value> = alphabet
            .iter()
            .enumerate()
            .map(|(i, c)| (c.to_string(), i.into()))
            .collect();
        let mut merges = vec![
            "h e",
            "l l",
            "he ll",
            "\u{2581} w",
            "\u{2581}w o",
            "o r",
            "\u{2581} a",
            "i t",
            "\u{2581} \u{2581}",
            "1 2",
        ];
        if letter_space {
            merges.push("o \u{2581}");
        }
        for m in &merges {
            let n = vocab.len();
            vocab.insert(m.replace(' ', ""), n.into());
        }
        let n = vocab.len();
        vocab.insert("<unk>".into(), n.into());
        let json = serde_json::json!({
            "version": "1.0", "truncation": null, "padding": null,
            "normalizer": {"type": "Replace", "pattern": {"String": " "}, "content": "\u{2581}"},
            "added_tokens": [{"id": n + 1, "content": "<|user|>", "single_word": false, "lstrip": false,
                "rstrip": false, "normalized": false, "special": true}],
            "pre_tokenizer": {"type": "Split", "pattern": {"String": " "},
                "behavior": "MergedWithPrevious", "invert": false},
            "post_processor": null, "decoder": null,
            "model": {"type": "BPE", "dropout": null, "unk_token": "<unk>",
                "continuing_subword_prefix": null, "end_of_word_suffix": null, "fuse_unk": true,
                "byte_fallback": false, "ignore_merges": false, "vocab": vocab, "merges": merges}
        });
        tokenizers::Tokenizer::from_str(&json.to_string()).unwrap()
    }

    #[cfg(feature = "fastokens")]
    #[test]
    fn fastokens_matches_metaspace_bpe() {
        let mut inner = gemma_like(false);
        inner
            .add_tokens([tokenizers::AddedToken::from("whole", false)
                .single_word(true)
                .normalized(false)])
            .unwrap();
        let whole = inner.token_to_id("whole").unwrap();
        let tok = HfTokenizer::loaded(inner);
        assert!(tok.encoder.is_some());
        assert_eq!(tok.encode("whole"), [whole]);
        assert!(!tok.encode("awholeb").contains(&whole));
        for s in [
            "hello world <|user|>",
            "a<|user|>b awholeb whole",
            "<|user|><|user|>wholewhole",
            "  it's 123\n日本",
            "ab c".repeat(1024).as_str(),
        ] {
            for special in [false, true] {
                assert_eq!(
                    tok.encode_with_special_tokens(s, special),
                    tok.inner.encode_fast(s, special).unwrap().get_ids()
                );
            }
        }
    }

    #[cfg(feature = "fastokens")]
    #[test]
    fn fastokens_falls_back_for_unsupported_models() {
        let glm = glm_like(false);
        assert!(HfTokenizer::bpe_encoder(&glm, glm.get_vocab_size(true)).is_none());
        let mut inner = gemma_like(false);
        inner.with_padding(Some(Default::default()));
        assert!(HfTokenizer::bpe_encoder(&inner, inner.get_vocab_size(true)).is_none());
    }

    #[cfg(feature = "fastokens")]
    #[test]
    #[ignore = "set HOSTBENCH_TOKENIZER to a BPE tokenizer.json"]
    fn host_fastokens_parity() {
        use crate::serve::mux::host_bench::compare;
        let mut tok =
            HfTokenizer::from_file(Path::new(&std::env::var("HOSTBENCH_TOKENIZER").unwrap()))
                .unwrap();
        let encoder = tok.encoder.take().expect("Fastokens fell back to HF");
        for text in texts()
            .into_iter()
            .take(8)
            .chain(
                tok.added_tokens()
                    .into_iter()
                    .map(|(t, _)| format!("a {t} b")),
            )
            .chain([
                "\r\n\t\0🧑🏿‍💻 e\u{301} नमस्ते 中文 العربية".into(),
                "a".repeat(16384),
            ])
        {
            for special in [false, true] {
                let ids = encoder.encode_with_special_tokens(&text, special).unwrap();
                let expected = tok.inner.encode_fast(text.as_str(), special).unwrap();
                assert!(
                    ids == expected.get_ids(),
                    "ID mismatch for {text:.80} special={special}"
                );
            }
        }
        for len in [1, 128, 1024] {
            let input = "The quick brown fox jumps over the lazy dog. ".repeat(len);
            compare(
                "fastokens",
                input.len(),
                8,
                || tok.encode(&input),
                || encoder.encode_with_special_tokens(&input, false).unwrap(),
            );
        }
    }

    #[test]
    fn metaspace_bpe_split_encode_matches_whole_text_encode() {
        let t = gemma_like(false);
        assert!(split_safe(&t));
        assert!(!split_safe(&gemma_like(true)));
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(8)
            .build()
            .unwrap();
        for text in texts() {
            let whole = t.encode(text.as_str(), false).unwrap().get_ids().to_vec();
            let split =
                encode_split(&t, &pool, &text, false, SPLIT_MIN_BYTES).expect("long text splits");
            assert_eq!(split, whole);
        }
    }

    /// `PLOW_TEST_BLOB=<model.pkt>` of a Gemma-4 recipe: its `tokenizer.json` splits at the
    /// `PLOW_ENCODE_THREADS=16` / `PLOW_ENCODE_SPLIT_MIN=512` the recipes used to pin.
    #[test]
    #[ignore = "set PLOW_TEST_BLOB"]
    fn gemma_tokenizer_splits_like_the_recipe() {
        let rt = crate::config::RuntimeConfig::get();
        assert!(rt.encode_threads.is_none() && rt.encode_split_min.is_none());
        let blob = std::path::PathBuf::from(std::env::var("PLOW_TEST_BLOB").unwrap());
        let t = HfTokenizer::from_file(&blob.with_file_name("tokenizer.json")).unwrap();
        assert_eq!(t.split_min, Some(512));
        let pool = ENCODE_POOL.get().and_then(Option::as_ref).unwrap();
        assert_eq!(pool.current_num_threads(), 16);
    }

    /// Unset `PLOW_ENCODE_THREADS` / `PLOW_ENCODE_SPLIT_MIN`: only a metaspace one-word BPE splits.
    #[test]
    fn split_encode_defaults_follow_the_tokenizer() {
        let rt = crate::config::RuntimeConfig::get();
        if rt.encode_threads.is_some() || rt.encode_split_min.is_some() {
            return;
        }
        assert_eq!(
            HfTokenizer::loaded(gemma_like(false)).split_min,
            Some(ONE_WORD_SPLIT_MIN_BYTES)
        );
        assert_eq!(HfTokenizer::loaded(gemma_like(true)).split_min, None);
        assert_eq!(HfTokenizer::loaded(glm_like(false)).split_min, None);
    }

    #[test]
    fn vocab_size_is_the_loaded_vocab_with_added_tokens() {
        let dir = std::env::temp_dir().join(format!("plowrt_tok_vocab_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("tokenizer.json");
        let t = glm_like(false);
        t.save(&path, false).unwrap();
        let hf = HfTokenizer::from_file(&path).unwrap();
        assert_eq!(hf.vocab_size(), t.get_vocab_size(true));
        assert_eq!(hf.vocab_size(), 256 + 10 + 1);
        std::fs::remove_dir_all(&dir).ok();
    }
}
