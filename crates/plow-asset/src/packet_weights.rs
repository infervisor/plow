//! `packet_weights.json`: declarative runtime weight bindings for `PacketRuntime` packets.
//!
//! Instead of baking multi-hundred-MB quantized/repacked weights into `DevBlob::init` at compile
//! time, speech/audio/multimodal packets emit weight tensors with `init = None` and record how
//! `plowrt` materializes each tensor from the model's checkpoint (`.safetensors` or `.gguf`) at
//! load time. Keeping weights out of the packet keeps `.pkt` files a few MB, leaves `plowc` a pure
//! compiler, and lets `plowrt` load directly from upstream pinned checkpoints.

use serde::{Deserialize, Serialize};

pub const SECTION: &str = "packet_weights.json";
pub const VERSION: u32 = 1;

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PacketWeights {
    pub version: u32,
    /// Optional GGUF filename hint inside the checkpoint directory (e.g.
    /// `"nemotron-3.5-asr-streaming-0.6b.q8_0.gguf"`). When present, the runtime opens that GGUF
    /// file (or discovers a matching GGUF in the checkpoint directory).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gguf_file: Option<String>,
    pub bindings: Vec<WeightBinding>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WeightBinding {
    /// Exact tensor name in `DevBlob::tensors` (must have `init = None`).
    pub tensor: String,
    /// Primary checkpoint source tensor key(s), concatenated along axis 0 when multiple are given.
    pub sources: Vec<String>,
    /// Optional alternate source key(s) preferred when present in safetensors (e.g. HF BF16/F32
    /// weights alongside a GGUF checkpoint).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub prefer_hf_sources: Vec<String>,
    /// Declarative load-time transform from checkpoint tensor(s) to packet tensor bytes.
    pub transform: WeightTransform,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BatchNormFoldOutput {
    Weight,
    Bias,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
pub enum WeightTransform {
    /// Raw bytes verbatim from the checkpoint tensor (or widened BF16 -> F32 if `widen_bf16_if_needed`
    /// is true and target bytes == 2 * source bytes).
    Raw {
        #[serde(default)]
        widen_bf16_if_needed: bool,
    },
    /// Decode checkpoint tensor(s) (F32/BF16/F16/Q8_0) to packed little-endian F32.
    F32,
    /// Decode checkpoint tensor(s) (F32/BF16/F16/Q8_0) to packed little-endian IEEE F16.
    F16,
    /// Decode checkpoint tensor(s) (F32/BF16/F16/Q8_0) to packed little-endian BF16.
    Bf16,
    /// Decode source(s) `[total_rows, k]` (optional row slice `row_offset..row_offset+n`, optional
    /// inner transpose `[a, b] -> [b, a]` per row where `a * b == k`), then quantize per-row to
    /// Ada FP8 E4M3FN (`n * k` bytes aligned to 16 + `n` LE F32 scales).
    RowFp8 {
        n: usize,
        k: usize,
        #[serde(default)]
        row_offset: usize,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        transpose_inner: Option<[usize; 2]>,
    },
    /// Repack GGUF `Q8_0` interleaved blocks (`n * (k/32) * 34` bytes) to planar
    /// `[n * k i8 quants | n * (k/32) f16 scales]`.
    Q8Planar { n: usize, k: usize },
    /// Fold BatchNorm1d into DWConv1d.
    /// - `has_dw_bias = true`: 6 sources `[dw_weight, dw_bias, bn_weight, bn_bias, bn_mean, bn_var]`.
    /// - `has_dw_bias = false`: 5 sources `[dw_weight, bn_weight, bn_bias, bn_mean, bn_var]`.
    /// Outputs `[k, c]` (`transpose_kc = true`) or `[c, k]` (`transpose_kc = false`) F32 weight,
    /// or `[c]` F32 bias.
    BatchNormFoldDw1d {
        c: usize,
        k: usize,
        eps_bits: u64,
        has_dw_bias: bool,
        transpose_kc: bool,
        output: BatchNormFoldOutput,
    },
    /// Block BF16 `[out, input_channels, taps]` conv weights to `[out, input_channels/16, taps, 16]`.
    BlockConvBf16 { input_channels: usize, taps: usize },
    /// Quantize `[out, input_channels, taps]` BF16/F32 conv weights to Ada FP8
    /// `[out, input_channels/32, taps, 32]` + `[out]` F32 per-channel scales (aligned to 16B).
    BlockConvAdaFp8 { input_channels: usize, taps: usize },
}

impl PacketWeights {
    pub fn parse(raw: &[u8]) -> Result<Self, String> {
        let s: PacketWeights =
            serde_json::from_slice(raw).map_err(|e| format!("{SECTION}: {e}"))?;
        s.validate()?;
        Ok(s)
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.version != VERSION {
            return Err(format!(
                "{SECTION}: version {} (this runtime reads {VERSION})",
                self.version
            ));
        }
        if let Some(f) = &self.gguf_file {
            if f.is_empty() || f.contains(['/', '\\']) || f == "." || f == ".." {
                return Err(format!("{SECTION}: invalid gguf_file {f:?}"));
            }
        }
        let mut seen = std::collections::BTreeSet::new();
        for b in &self.bindings {
            if b.tensor.is_empty() || !seen.insert(b.tensor.as_str()) {
                return Err(format!(
                    "{SECTION}: duplicate or empty tensor name {:?}",
                    b.tensor
                ));
            }
            if b.sources.is_empty() || b.sources.iter().any(String::is_empty) {
                return Err(format!(
                    "{SECTION}: `{}` must name at least one non-empty source",
                    b.tensor
                ));
            }
            if b.prefer_hf_sources.iter().any(String::is_empty) {
                return Err(format!(
                    "{SECTION}: `{}` has an empty prefer_hf_sources entry",
                    b.tensor
                ));
            }
            match &b.transform {
                WeightTransform::Raw { .. } => {
                    if b.sources.len() != 1 {
                        return Err(format!(
                            "{SECTION}: `{}` raw transform expects exactly 1 source",
                            b.tensor
                        ));
                    }
                }
                WeightTransform::RowFp8 {
                    n,
                    k,
                    transpose_inner,
                    ..
                } => {
                    if *n == 0 || *k == 0 || *k % 128 != 0 {
                        return Err(format!(
                            "{SECTION}: `{}` row_fp8 requires n>0 and k>0 multiple of 128, got {n}x{k}",
                            b.tensor
                        ));
                    }
                    if let Some([a, c]) = transpose_inner {
                        if a.checked_mul(*c) != Some(*k) {
                            return Err(format!(
                                "{SECTION}: `{}` transpose_inner [{a}, {c}] does not multiply to k={k}",
                                b.tensor
                            ));
                        }
                    }
                }
                WeightTransform::Q8Planar { n, k } => {
                    if *n == 0 || *k == 0 || *k % 32 != 0 {
                        return Err(format!(
                            "{SECTION}: `{}` q8_planar requires n>0 and k>0 multiple of 32, got {n}x{k}",
                            b.tensor
                        ));
                    }
                }
                WeightTransform::BatchNormFoldDw1d {
                    c, k, has_dw_bias, ..
                } => {
                    let need = if *has_dw_bias { 6 } else { 5 };
                    if b.sources.len() != need || *c == 0 || *k == 0 {
                        return Err(format!(
                            "{SECTION}: `{}` batch_norm_fold_dw1d requires {need} sources and positive c/k",
                            b.tensor
                        ));
                    }
                }
                WeightTransform::BlockConvBf16 {
                    input_channels,
                    taps,
                } => {
                    if b.sources.len() != 1
                        || *input_channels == 0
                        || *input_channels % 16 != 0
                        || *taps == 0
                    {
                        return Err(format!(
                            "{SECTION}: `{}` block_conv_bf16 requires 1 source, input_channels % 16 == 0, taps > 0",
                            b.tensor
                        ));
                    }
                }
                WeightTransform::BlockConvAdaFp8 {
                    input_channels,
                    taps,
                } => {
                    if b.sources.len() != 1
                        || *input_channels == 0
                        || *input_channels % 32 != 0
                        || *taps == 0
                    {
                        return Err(format!(
                            "{SECTION}: `{}` block_conv_ada_fp8 requires 1 source, input_channels % 32 == 0, taps > 0",
                            b.tensor
                        ));
                    }
                }
                WeightTransform::F32 | WeightTransform::F16 | WeightTransform::Bf16 => {}
            }
        }
        Ok(())
    }

    pub fn by_tensor(&self) -> std::collections::BTreeMap<&str, &WeightBinding> {
        self.bindings
            .iter()
            .map(|b| (b.tensor.as_str(), b))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_and_validation() {
        let pw = PacketWeights {
            version: VERSION,
            gguf_file: Some("model.q8_0.gguf".into()),
            bindings: vec![
                WeightBinding {
                    tensor: "enc.qkv#fp8".into(),
                    sources: vec!["q".into(), "k".into(), "v".into()],
                    prefer_hf_sources: vec!["hf.q".into(), "hf.k".into(), "hf.v".into()],
                    transform: WeightTransform::RowFp8 {
                        n: 384,
                        k: 128,
                        row_offset: 0,
                        transpose_inner: None,
                    },
                },
                WeightBinding {
                    tensor: "enc.dw.w".into(),
                    sources: vec![
                        "dw.w".into(),
                        "dw.b".into(),
                        "bn.w".into(),
                        "bn.b".into(),
                        "bn.mean".into(),
                        "bn.var".into(),
                    ],
                    prefer_hf_sources: Vec::new(),
                    transform: WeightTransform::BatchNormFoldDw1d {
                        c: 1280,
                        k: 9,
                        eps_bits: 1e-5f64.to_bits(),
                        has_dw_bias: true,
                        transpose_kc: true,
                        output: BatchNormFoldOutput::Weight,
                    },
                },
            ],
        };
        let bytes = serde_json::to_vec(&pw).unwrap();
        let parsed = PacketWeights::parse(&bytes).unwrap();
        assert_eq!(parsed, pw);

        // Reject bad versions, bad gguf_file paths, duplicate tensors, non-128 RowFp8 K.
        for bad in [
            r#"{"version":2,"bindings":[]}"#,
            r#"{"version":1,"gguf_file":"../bad.gguf","bindings":[]}"#,
            r#"{"version":1,"bindings":[{"tensor":"a","sources":["x"],"transform":{"op":"row_fp8","n":1,"k":64}}]}"#,
            r#"{"version":1,"bindings":[{"tensor":"a","sources":["x"],"transform":{"op":"batch_norm_fold_dw1d","c":8,"k":3,"eps_bits":0,"output":"weight"}}]}"#,
            r#"{"version":1,"bindings":[{"tensor":"a","sources":["x"],"transform":{"op":"f32"}},{"tensor":"a","sources":["y"],"transform":{"op":"f32"}}]}"#,
        ] {
            assert!(PacketWeights::parse(bad.as_bytes()).is_err(), "{bad}");
        }
    }
}
