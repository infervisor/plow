//! `packet_weights.json`: declarative, dtype-contracted runtime weight bindings for `PacketRuntime`.
//!
//! Speech/audio/multimodal packets emit weight tensors with `init = None` and record the exact
//! checkpoint source tensor names, expected source dtypes, and contracted transforms in this
//! section. `plowrt` strictly validates every source tensor's dtype against this contract before
//! reading any payload bytes — never silently guessing or converting without an asset contract.

use serde::{Deserialize, Serialize};

pub const SECTION: &str = "packet_weights.json";
pub const VERSION: u32 = 2;

/// Exact checkpoint tensor dtype contracted by `plowc` at asset compile time.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WeightDType {
    F32,
    Bf16,
    F16,
    F8E4M3,
    Q8_0,
}

impl WeightDType {
    pub fn from_safetensors(s: &str) -> Result<Self, String> {
        match s {
            "F32" => Ok(Self::F32),
            "BF16" => Ok(Self::Bf16),
            "F16" => Ok(Self::F16),
            "F8_E4M3" => Ok(Self::F8E4M3),
            other => Err(format!("unsupported safetensors dtype {other:?}")),
        }
    }

    pub fn element_bytes(self) -> Option<usize> {
        match self {
            Self::F32 => Some(4),
            Self::Bf16 | Self::F16 => Some(2),
            Self::F8E4M3 => Some(1),
            Self::Q8_0 => None,
        }
    }
}

/// One checkpoint source tensor and the exact dtype contracted by `plowc`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WeightSource {
    pub name: String,
    pub dtype: WeightDType,
}

impl WeightSource {
    pub fn new(name: impl Into<String>, dtype: WeightDType) -> Self {
        Self {
            name: name.into(),
            dtype,
        }
    }
}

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
    /// Contracted checkpoint source tensor(s) and their exact dtypes (concatenated along axis 0
    /// when multiple are given, except structured transforms like `RowFp8Prepacked` /
    /// `BatchNormFoldDw1d`).
    pub sources: Vec<WeightSource>,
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
    /// Exact byte-for-byte identity copy from 1 checkpoint tensor (zero conversion, zero-copy).
    Raw,
    /// Lossless raw-byte axis-0 concatenation of sources sharing one exact dtype (zero conversion).
    Concat,
    /// Explicit lossless BF16 -> F32 bit widening (requires every source to be `WeightDType::Bf16`).
    WidenBf16ToF32,
    /// Contracted conversion from declared source dtype(s) to packed little-endian F32.
    F32,
    /// Contracted conversion from declared source dtype(s) to packed little-endian IEEE F16.
    F16,
    /// Contracted conversion from declared source dtype(s) to packed little-endian BF16.
    Bf16,
    /// Zero-conversion loader for pre-quantized FP8 E4M3 checkpoints: pairs of
    /// `(weight: F8E4M3, scale: F32)` concatenated along axis 0 (optional row slice + optional
    /// inner byte transpose `[a, b] -> [b, a]` where `a * b == k`), packed into Ada layout
    /// `[n * k e4m3 bytes (16B aligned) | n LE F32 scales]`.
    RowFp8Prepacked {
        n: usize,
        k: usize,
        #[serde(default)]
        row_offset: usize,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        transpose_inner: Option<[usize; 2]>,
    },
    /// Contracted per-row FP8 E4M3FN quantization from declared source dtype(s) `[total_rows, k]`
    /// (optional row slice `row_offset..row_offset+n`, optional inner transpose `[a, b] -> [b, a]`
    /// per row where `a * b == k`), packed as `n * k` bytes aligned to 16 + `n` LE F32 scales.
    RowFp8 {
        n: usize,
        k: usize,
        #[serde(default)]
        row_offset: usize,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        transpose_inner: Option<[usize; 2]>,
    },
    /// Lossless repack of GGUF `Q8_0` interleaved blocks (`n * (k/32) * 34` bytes) to planar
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
    /// Lossless block permutation of BF16 `[out, input_channels, taps]` conv weights to
    /// `[out, input_channels/16, taps, 16]`.
    BlockConvBf16 { input_channels: usize, taps: usize },
    /// Zero-conversion block permutation of pre-quantized FP8 `[out, input_channels, taps]` conv
    /// weights `(weight: F8E4M3, scale: F32)` to `[out, input_channels/32, taps, 32]` + `[out]` F32
    /// per-channel scales (aligned to 16B).
    BlockConvAdaFp8Prepacked { input_channels: usize, taps: usize },
    /// Contracted Ada FP8 quantization of `[out, input_channels, taps]` conv weights to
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
                "{SECTION}: version {} (this runtime reads {VERSION}; re-emit packet)",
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
            if b.sources.is_empty() || b.sources.iter().any(|s| s.name.is_empty()) {
                return Err(format!(
                    "{SECTION}: `{}` must name at least one non-empty source",
                    b.tensor
                ));
            }
            let reject_fp8_decode = || {
                if b.sources.iter().any(|s| s.dtype == WeightDType::F8E4M3) {
                    return Err(format!(
                        "{SECTION}: `{}` cannot decode unscaled f8_e4m3 source with {:?}",
                        b.tensor, b.transform
                    ));
                }
                Ok(())
            };
            match &b.transform {
                WeightTransform::Raw => {
                    if b.sources.len() != 1 {
                        return Err(format!(
                            "{SECTION}: `{}` raw transform expects exactly 1 source",
                            b.tensor
                        ));
                    }
                }
                WeightTransform::Concat => {
                    let first = b.sources[0].dtype;
                    if b.sources.iter().any(|s| s.dtype != first) {
                        return Err(format!(
                            "{SECTION}: `{}` concat requires identical source dtypes",
                            b.tensor
                        ));
                    }
                }
                WeightTransform::WidenBf16ToF32 => {
                    if b.sources.iter().any(|s| s.dtype != WeightDType::Bf16) {
                        return Err(format!(
                            "{SECTION}: `{}` widen_bf16_to_f32 requires all sources to be bf16",
                            b.tensor
                        ));
                    }
                }
                WeightTransform::RowFp8Prepacked {
                    n,
                    k,
                    transpose_inner,
                    ..
                } => {
                    if *n == 0 || *k == 0 || *k % 128 != 0 {
                        return Err(format!(
                            "{SECTION}: `{}` row_fp8_prepacked requires n>0 and k>0 multiple of 128, got {n}x{k}",
                            b.tensor
                        ));
                    }
                    if b.sources.len() < 2 || b.sources.len() % 2 != 0 {
                        return Err(format!(
                            "{SECTION}: `{}` row_fp8_prepacked requires (weight, scale) source pairs",
                            b.tensor
                        ));
                    }
                    for pair in b.sources.chunks_exact(2) {
                        if pair[0].dtype != WeightDType::F8E4M3 || pair[1].dtype != WeightDType::F32
                        {
                            return Err(format!(
                                "{SECTION}: `{}` row_fp8_prepacked requires (f8_e4m3, f32) pairs",
                                b.tensor
                            ));
                        }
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
                WeightTransform::RowFp8 {
                    n,
                    k,
                    transpose_inner,
                    ..
                } => {
                    reject_fp8_decode()?;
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
                    if b.sources.iter().any(|s| s.dtype != WeightDType::Q8_0) {
                        return Err(format!(
                            "{SECTION}: `{}` q8_planar requires all sources to be q8_0",
                            b.tensor
                        ));
                    }
                }
                WeightTransform::BatchNormFoldDw1d {
                    c, k, has_dw_bias, ..
                } => {
                    reject_fp8_decode()?;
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
                        || b.sources[0].dtype != WeightDType::Bf16
                        || *input_channels == 0
                        || *input_channels % 16 != 0
                        || *taps == 0
                    {
                        return Err(format!(
                            "{SECTION}: `{}` block_conv_bf16 requires 1 bf16 source, input_channels % 16 == 0, taps > 0",
                            b.tensor
                        ));
                    }
                }
                WeightTransform::BlockConvAdaFp8Prepacked {
                    input_channels,
                    taps,
                } => {
                    if b.sources.len() != 2
                        || b.sources[0].dtype != WeightDType::F8E4M3
                        || b.sources[1].dtype != WeightDType::F32
                        || *input_channels == 0
                        || *input_channels % 32 != 0
                        || *taps == 0
                    {
                        return Err(format!(
                            "{SECTION}: `{}` block_conv_ada_fp8_prepacked requires (f8_e4m3, f32) sources, input_channels % 32 == 0, taps > 0",
                            b.tensor
                        ));
                    }
                }
                WeightTransform::BlockConvAdaFp8 {
                    input_channels,
                    taps,
                } => {
                    reject_fp8_decode()?;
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
                WeightTransform::F32 | WeightTransform::F16 | WeightTransform::Bf16 => {
                    reject_fp8_decode()?;
                }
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
                    sources: vec![
                        WeightSource::new("q", WeightDType::F8E4M3),
                        WeightSource::new("q.scale", WeightDType::F32),
                        WeightSource::new("k", WeightDType::F8E4M3),
                        WeightSource::new("k.scale", WeightDType::F32),
                    ],
                    transform: WeightTransform::RowFp8Prepacked {
                        n: 256,
                        k: 128,
                        row_offset: 0,
                        transpose_inner: None,
                    },
                },
                WeightBinding {
                    tensor: "enc.dw.w".into(),
                    sources: vec![
                        WeightSource::new("dw.w", WeightDType::Bf16),
                        WeightSource::new("dw.b", WeightDType::Bf16),
                        WeightSource::new("bn.w", WeightDType::F32),
                        WeightSource::new("bn.b", WeightDType::F32),
                        WeightSource::new("bn.mean", WeightDType::F32),
                        WeightSource::new("bn.var", WeightDType::F32),
                    ],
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

        for bad in [
            r#"{"version":1,"bindings":[]}"#,
            r#"{"version":2,"gguf_file":"../bad.gguf","bindings":[]}"#,
            r#"{"version":2,"bindings":[{"tensor":"a","sources":[{"name":"x","dtype":"bf16"}],"transform":{"op":"row_fp8","n":1,"k":64}}]}"#,
            r#"{"version":2,"bindings":[{"tensor":"a","sources":[{"name":"x","dtype":"f32"}],"transform":{"op":"widen_bf16_to_f32"}}]}"#,
            r#"{"version":2,"bindings":[{"tensor":"a","sources":[{"name":"x","dtype":"bf16"}],"transform":{"op":"q8_planar","n":1,"k":32}}]}"#,
            r#"{"version":2,"bindings":[{"tensor":"a","sources":[{"name":"x","dtype":"f8_e4m3"}],"transform":{"op":"row_fp8_prepacked","n":1,"k":128}}]}"#,
            r#"{"version":2,"bindings":[{"tensor":"a","sources":[{"name":"x","dtype":"f8_e4m3"}],"transform":{"op":"f32"}}]}"#,
            r#"{"version":2,"bindings":[{"tensor":"a","sources":[{"name":"x","dtype":"f32"},{"name":"y","dtype":"bf16"}],"transform":{"op":"concat"}}]}"#,
            r#"{"version":2,"bindings":[{"tensor":"a","sources":[{"name":"x","dtype":"f32"}],"transform":{"op":"raw"}},{"tensor":"a","sources":[{"name":"y","dtype":"f32"}],"transform":{"op":"raw"}}]}"#,
        ] {
            assert!(PacketWeights::parse(bad.as_bytes()).is_err(), "{bad}");
        }
    }
}
