//! Signature of one TPU executable (`<program>.json` beside `<program>.tpx`): every argument
//! and result in call order. Written by the emitter, read by the runtime.

use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ArgKind {
    Weight,
    State,
    Step,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ArgSig {
    pub name: String,
    pub kind: ArgKind,
    pub dtype: String,
    pub shape: Vec<i64>,
    /// For `state`: the result index that aliases this argument.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub result: Option<usize>,
    /// For `weight`: assembled at load from these checkpoint tensors, concatenated along the
    /// second-to-last axis (a kernel's block layout). Empty = the checkpoint tensor `name`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub parts: Vec<WeightPart>,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ObjectSig {
    pub program: String,
    pub rows: usize,
    /// Sequence slots and positions every cache of the packet holds.
    #[serde(default)]
    pub slots: usize,
    #[serde(default)]
    pub ctx: usize,
    /// Sliding-cache ring rows and window (0 = no sliding cache).
    #[serde(default)]
    pub ring: u32,
    #[serde(default)]
    pub window: u32,
    /// Context rows a decode program's attention reads (0 = the whole capacity). Every row it
    /// steps must sit below this.
    #[serde(default)]
    pub attend: usize,
    /// A prefill program whose padding rows all land on the last cache row instead of past
    /// the chunk.
    #[serde(default)]
    pub pad_clamped: bool,
    /// Output vocabulary width when `"out.logits"` is present in `results` (0 = argmax only).
    #[serde(default, skip_serializing_if = "is_zero")]
    pub vocab: usize,
    /// Element type of `"out.logits"` (`"bf16"` or `"f32"`), when emitted.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub logits_dtype: Option<String>,
    pub args: Vec<ArgSig>,
    /// Result names in order; a name that is a state argument replaces that state.
    pub results: Vec<String>,
}

fn is_zero(v: &usize) -> bool {
    *v == 0
}

impl ObjectSig {
    /// Reject malformed shapes, duplicate state declarations, or invalid result aliases before loading.
    pub fn validate(&self) -> Result<(), String> {
        let mut states = std::collections::HashSet::new();
        let mut aliased = std::collections::HashSet::new();
        for a in &self.args {
            let mut elems: usize = 1;
            for &d in &a.shape {
                let dim = usize::try_from(d).map_err(|_| {
                    format!(
                        "tpu object {}: arg {} has negative dimension {d}",
                        self.program, a.name
                    )
                })?;
                elems = elems.checked_mul(dim).ok_or_else(|| {
                    format!(
                        "tpu object {}: arg {} shape {:?} overflows element count",
                        self.program, a.name, a.shape
                    )
                })?;
            }
            if a.kind == ArgKind::State {
                if !states.insert(a.name.as_str()) {
                    return Err(format!(
                        "tpu object {}: duplicate state arg {}",
                        self.program, a.name
                    ));
                }
                let Some(idx) = a.result else {
                    return Err(format!(
                        "tpu object {}: state arg {} has no result alias",
                        self.program, a.name
                    ));
                };
                if idx >= self.results.len() || self.results[idx] != a.name {
                    return Err(format!(
                        "tpu object {}: state arg {} aliases invalid result {idx}",
                        self.program, a.name
                    ));
                }
                if !aliased.insert(idx) {
                    return Err(format!(
                        "tpu object {}: duplicate state result alias {idx}",
                        self.program
                    ));
                }
            } else if a.result.is_some() {
                return Err(format!(
                    "tpu object {}: non-state arg {} declares a result alias",
                    self.program, a.name
                ));
            }
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WeightPart {
    pub name: String,
    /// Take the tensor with its last two axes exchanged.
    #[serde(default)]
    pub transposed: bool,
}

/// File name of an object directory's build record.
pub const OBJECT_SET: &str = "objects.json";

/// `objects.json`: what compiled a directory of executables and from what. Written by the
/// object build, checked by the runtime before any executable is loaded.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ObjectSet {
    pub key: ObjectKey,
    pub objects: Vec<ObjectEntry>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub asr_sha256: Option<String>,
}

/// A serialized executable loads only into the library version that wrote it.
impl ObjectSet {
    pub fn validate_entries(&self) -> Result<(), String> {
        let mut names = std::collections::HashSet::new();
        if self.objects.is_empty() {
            return Err("empty TPU program set".into());
        }
        for entry in &self.objects {
            let name = entry.program.as_str();
            if !crate::dist::is_safe_relative_path(name)
                || name.contains('/')
                || matches!(name, "asr" | "objects")
                || !names.insert(name)
            {
                return Err(format!("invalid or duplicate TPU program name {name:?}"));
            }
            if self.asr_sha256.is_some() && entry.signature_sha256.is_none() {
                return Err(format!("missing ASR signature digest for {name}"));
            }
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ObjectKey {
    pub platform_version: String,
    /// `(major, minor)` of the library's PJRT API.
    pub pjrt_api: (i32, i32),
    pub libtpu_sha256: String,
    /// The serialized `CompileOptionsProto`, hex.
    pub compile_options: String,
    /// `LIBTPU_INIT_ARGS` at compile time, when set.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub libtpu_init_args: String,
    /// SHA-256 of the paired `model.pkt` (R2), when built beside a packet.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub packet_hash: String,
}

impl ObjectKey {
    /// Why executables built under `self` do not load into a device reporting `platform`, `api`,
    /// library digest, `LIBTPU_INIT_ARGS`, and optional paired packet hash, if they do not.
    pub fn refuses(
        &self,
        platform: &str,
        api: (i32, i32),
        libtpu_sha256: Option<&str>,
        libtpu_init_args: Option<&str>,
        packet_hash: Option<&str>,
    ) -> Option<String> {
        if self.platform_version != platform {
            return Some(format!(
                "built by {:?}, the device runs {platform:?}",
                self.platform_version
            ));
        }
        if self.pjrt_api != api {
            return Some(format!(
                "built against PJRT API {}.{}, the library has {}.{}",
                self.pjrt_api.0, self.pjrt_api.1, api.0, api.1
            ));
        }
        if let Some(live) = libtpu_sha256 {
            if !self.libtpu_sha256.is_empty() && self.libtpu_sha256 != live {
                return Some(format!(
                    "built with libtpu sha256 {}, the live library is {live}",
                    self.libtpu_sha256
                ));
            }
        }
        if let Some(live) = libtpu_init_args {
            if self.libtpu_init_args != live {
                return Some(format!(
                    "built with LIBTPU_INIT_ARGS={:?}, the live process has {live:?}",
                    self.libtpu_init_args
                ));
            }
        }
        if let Some(live_pkt) = packet_hash {
            if !self.packet_hash.is_empty() && self.packet_hash != live_pkt {
                return Some(format!(
                    "built for packet {}, bundle holds {live_pkt}",
                    self.packet_hash
                ));
            }
        }
        None
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ObjectEntry {
    pub program: String,
    pub module_sha256: String,
    pub tpx_sha256: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub signature_sha256: Option<String>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn optional_prefill_programs_must_match_their_prompt_and_rung() {
        let mut pipeline: TpuAsrPipeline = serde_json::from_value(serde_json::json!({
            "encoder": "enc", "decoder": {"1": "decode", "64": "prefill"}, "frames": 800,
            "frontend": {}, "filterbank": [], "prompt": {"kind": "cross_attention",
                "projection": "cross", "prefix": [1, 2], "languages": {},
                "automatic": 3, "eos": 0, "max_tokens": 16}
        }))
        .unwrap();
        assert!(pipeline.validate_decoder_programs(|_| None).is_ok());
        pipeline.scalar_greedy = Some(TpuGreedyDecode {
            program: "chunk".into(),
            steps: 4,
        });
        assert!(pipeline.validate_decoder_programs(|_| None).is_err());
        assert!(pipeline.validate_decoder_programs(|_| Some(1)).is_ok());
        pipeline.scalar_greedy.as_mut().unwrap().steps = 1;
        assert!(pipeline.validate_decoder_programs(|_| Some(1)).is_err());
        pipeline.scalar_greedy = None;
        pipeline.initial = Some("first".into());
        assert!(pipeline.validate_decoder_programs(|_| Some(2)).is_err());
        assert!(pipeline.validate_decoder_programs(|_| Some(3)).is_ok());
        pipeline.initial = None;
        pipeline.prefill_kv.insert(32, "kv".into());
        assert!(pipeline.validate_decoder_programs(|_| Some(32)).is_err());
        pipeline.prefill_kv.clear();
        pipeline.prefill_kv.insert(64, "kv".into());
        assert!(pipeline.validate_decoder_programs(|_| None).is_err());
        assert!(pipeline.validate_decoder_programs(|_| Some(64)).is_ok());
    }

    #[test]
    fn speech_objects_require_identified_signatures_and_distinct_programs() {
        let entry = ObjectEntry {
            program: "encode".into(),
            module_sha256: String::new(),
            tpx_sha256: String::new(),
            signature_sha256: None,
        };
        let mut set = ObjectSet {
            objects: vec![entry],
            ..Default::default()
        };
        assert!(set.validate_entries().is_ok());
        set.asr_sha256 = Some("asr".into());
        assert!(set.validate_entries().is_err());
        set.objects[0].signature_sha256 = Some("sig".into());
        set.objects.push(set.objects[0].clone());
        assert!(set.validate_entries().is_err());
    }

    #[test]
    fn a_key_refuses_another_library_by_name() {
        let key = ObjectKey {
            platform_version: "v6 lite, build 7".into(),
            pjrt_api: (0, 90),
            libtpu_sha256: "deadbeef".into(),
            packet_hash: "pkt111".into(),
            ..ObjectKey::default()
        };
        assert_eq!(
            key.refuses(
                "v6 lite, build 7",
                (0, 90),
                Some("deadbeef"),
                Some(""),
                Some("pkt111")
            ),
            None
        );
        assert!(key
            .refuses(
                "v6 lite, build 8",
                (0, 90),
                Some("deadbeef"),
                Some(""),
                None
            )
            .unwrap()
            .contains("build 8"));
        assert!(key
            .refuses(
                "v6 lite, build 7",
                (0, 91),
                Some("deadbeef"),
                Some(""),
                None
            )
            .unwrap()
            .contains("0.91"));
        assert!(key
            .refuses(
                "v6 lite, build 7",
                (0, 90),
                Some("cafebabe"),
                Some(""),
                None
            )
            .unwrap()
            .contains("cafebabe"));
        assert!(key
            .refuses(
                "v6 lite, build 7",
                (0, 90),
                Some("deadbeef"),
                Some("--flag=1"),
                None
            )
            .unwrap()
            .contains("LIBTPU_INIT_ARGS"));
        assert!(key
            .refuses(
                "v6 lite, build 7",
                (0, 90),
                Some("deadbeef"),
                Some(""),
                Some("pkt222")
            )
            .unwrap()
            .contains("pkt222"));
        let set = ObjectSet {
            key,
            asr_sha256: None,
            objects: vec![ObjectEntry {
                program: "copy".into(),
                signature_sha256: None,
                module_sha256: "aa".into(),
                tpx_sha256: "bb".into(),
            }],
        };
        let text = serde_json::to_string(&set).unwrap();
        assert_eq!(serde_json::from_str::<ObjectSet>(&text).unwrap(), set);
    }

    #[test]
    fn a_written_signature_reads_back_and_omits_unset_fields() {
        let sig = ObjectSig {
            program: "decode-1-a8192".into(),
            rows: 1,
            slots: 20,
            ctx: 12288,
            args: vec![
                ArgSig {
                    name: "kv.c.0".into(),
                    kind: ArgKind::State,
                    dtype: "f8e4m3b11fnuz".into(),
                    shape: vec![20, 16, 2048, 256],
                    result: Some(0),
                    parts: vec![],
                },
                ArgSig {
                    name: "in.step".into(),
                    kind: ArgKind::Step,
                    dtype: "s32".into(),
                    shape: vec![3, 20],
                    result: None,
                    parts: vec![],
                },
            ],
            results: vec!["kv.c.0".into(), "out.tokens".into()],
            ..ObjectSig::default()
        };
        let text = serde_json::to_string(&sig).unwrap();
        assert!(text.contains(r#""kind":"state""#) && text.contains(r#""result":0"#));
        assert!(!text.contains("parts"));
        assert_eq!(serde_json::from_str::<ObjectSig>(&text).unwrap(), sig);
        // a signature written before optional fields existed
        let old = r#"{"program":"swap","rows":0,"args":[],"results":[]}"#;
        assert_eq!(serde_json::from_str::<ObjectSig>(old).unwrap().attend, 0);
    }

    #[test]
    fn object_sig_validate_rejects_bad_aliases_and_overflow() {
        let mut sig = ObjectSig {
            program: "decode-1".into(),
            args: vec![ArgSig {
                name: "s0".into(),
                kind: ArgKind::State,
                dtype: "bf16".into(),
                shape: vec![4, 4],
                result: Some(0),
                parts: vec![],
            }],
            results: vec!["s0".into()],
            ..ObjectSig::default()
        };
        assert!(sig.validate().is_ok());

        // State without result alias is rejected.
        sig.args[0].result = None;
        assert!(sig.validate().is_err());

        // Out-of-bounds result index is rejected.
        sig.args[0].result = Some(3);
        assert!(sig.validate().is_err());

        // Non-state declaring a result alias is rejected.
        sig.args[0].kind = ArgKind::Step;
        sig.args[0].result = Some(0);
        assert!(sig.validate().is_err());

        // Shape element-count overflow is rejected.
        sig.args[0].result = None;
        sig.args[0].shape = vec![i64::MAX, 3];
        assert!(sig.validate().is_err());
    }
}

#[derive(Serialize, Deserialize)]
pub struct TpuGreedyDecode {
    pub program: String,
    pub steps: usize,
}

#[derive(Serialize, Deserialize)]
pub struct TpuAsrPipeline {
    pub encoder: String,
    /// Shorter mel capacities returning the same padded hidden tensor as the full window.
    #[serde(default, skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    pub encoder_rungs: std::collections::BTreeMap<usize, String>,
    pub decoder: std::collections::BTreeMap<usize, String>,
    /// Intermediate prompt chunks that update KV without returning a token.
    #[serde(default, skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    pub prefill_kv: std::collections::BTreeMap<usize, String>,
    /// Exact initial prompt length, with attention restricted to freshly computed keys.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub initial: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parallel_decode: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scalar_greedy: Option<TpuGreedyDecode>,
    #[serde(default, skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    pub parallel_rungs: std::collections::BTreeMap<usize, String>,
    pub frames: usize,
    pub frontend: std::collections::BTreeMap<String, u64>,
    pub filterbank: Vec<f32>,
    pub prompt: AsrConditioning,
}

impl TpuAsrPipeline {
    pub fn validate_decoder_programs(
        &self,
        rows: impl Fn(&str) -> Option<usize>,
    ) -> Result<(), String> {
        for (&n, name) in &self.prefill_kv {
            if n < 2 || !self.decoder.contains_key(&n) || rows(name) != Some(n) {
                return Err(format!("KV prefill {name} has no matching decoder rung"));
            }
        }
        if let Some(name) = &self.initial {
            match &self.prompt {
                AsrConditioning::CrossAttention { prefix, .. }
                    if rows(name).is_some_and(|n| n == prefix.len() + 1) => {}
                _ => {
                    return Err(format!(
                        "initial decoder {name} must cover the exact cross-attention prompt"
                    ))
                }
            }
        }
        if let Some(greedy) = &self.scalar_greedy {
            if greedy.steps < 2 || rows(&greedy.program) != Some(1) {
                return Err(
                    "multi-token greedy decode needs a single-row program and at least two steps"
                        .into(),
                );
            }
        }
        if !self.parallel_rungs.is_empty() && self.parallel_decode.is_none() {
            return Err("parallel decoder rungs need a maximum-width decoder".into());
        }
        for (&width, name) in &self.parallel_rungs {
            if width < 2 || rows(name) != Some(1) {
                return Err(format!("invalid parallel decoder rung {width}: {name}"));
            }
        }
        if let Some(name) = &self.parallel_decode {
            if rows(name) != Some(1) {
                return Err(format!(
                    "parallel decoder {name} needs a one-token step per slot"
                ));
            }
        }
        Ok(())
    }
}

#[derive(Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum AsrConditioning {
    AudioTokens {
        pipeline: crate::packet_pipeline::PacketPipeline,
    },
    CrossAttention {
        projection: String,
        prefix: Vec<u32>,
        languages: std::collections::BTreeMap<String, u32>,
        automatic: u32,
        eos: u32,
        max_tokens: usize,
    },
}
