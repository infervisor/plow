//! Runtime loader and declarative transformer for `packet_weights.json`.
//!
//! Materializes non-inline weight tensors declared by a `PacketRuntime` packet directly from the
//! model's checkpoint directory (`.safetensors` and/or `.gguf`) at startup, keeping `.pkt` assets
//! small and free of baked upstream weights.

use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};

use plow_asset::packet_weights::{
    BatchNormFoldOutput, PacketWeights, WeightBinding, WeightTransform, SECTION,
};

use crate::asset::devblob::DevBlob;
use crate::{Result, RuntimeError};

/// Parse `packet_weights.json` from a packet blob if present.
pub fn parse_packet_weights(blob: &DevBlob, raw: &[u8]) -> Result<Option<PacketWeights>> {
    let Some(bytes) = blob.reserved_metadata(raw, SECTION)? else {
        return Ok(None);
    };
    let parsed = PacketWeights::parse(bytes).map_err(RuntimeError::Rejected)?;
    for b in &parsed.bindings {
        let Some(td) = blob.tensors.iter().find(|t| t.name == b.tensor) else {
            return Err(RuntimeError::Rejected(format!(
                "{SECTION}: binding references unknown packet tensor {:?}",
                b.tensor
            )));
        };
        if td.init.is_some() {
            return Err(RuntimeError::Rejected(format!(
                "{SECTION}: tensor {:?} already has inline init bytes",
                b.tensor
            )));
        }
    }
    Ok(Some(parsed))
}

/// Resolve the checkpoint path for a packet carrying `packet_weights.json`.
///
/// Search order:
/// 1. Explicit caller-supplied checkpoint path.
/// 2. `<packet_dir>/checkpoint` (standard `plowc` / `plowrt pull` bundle symlink).
/// 3. `<packet_dir>/../checkpoint` (sub-bundle such as `codec/audiovae.pkt`).
/// 4. `<packet_dir>` itself if it directly contains matching safetensors or GGUF files.
pub fn resolve_checkpoint_path(
    packet_path: &Path,
    explicit: Option<&Path>,
    pw: &PacketWeights,
) -> Result<PathBuf> {
    if let Some(p) = explicit {
        if p.exists() {
            return Ok(p.to_path_buf());
        }
        return Err(RuntimeError::Rejected(format!(
            "{}: explicit checkpoint {} does not exist",
            packet_path.display(),
            p.display()
        )));
    }
    let parent = packet_path.parent().unwrap_or_else(|| Path::new("."));
    let direct = parent.join("checkpoint");
    if direct.exists() {
        return Ok(direct);
    }
    if let Some(grand) = parent.parent() {
        let up = grand.join("checkpoint");
        if up.exists() {
            return Ok(up);
        }
    }
    if dir_has_checkpoint_files(parent, pw.gguf_file.as_deref()) {
        return Ok(parent.to_path_buf());
    }
    Err(RuntimeError::Rejected(format!(
        "{}: packet carries {SECTION} (runtime checkpoint weights) but no checkpoint was found at \
         {} or beside the packet",
        packet_path.display(),
        direct.display()
    )))
}

fn dir_has_checkpoint_files(dir: &Path, gguf_hint: Option<&str>) -> bool {
    if let Some(name) = gguf_hint {
        if dir.join(name).is_file() {
            return true;
        }
    }
    let Ok(entries) = std::fs::read_dir(dir) else {
        return false;
    };
    for entry in entries.flatten() {
        let p = entry.path();
        if !p.is_file() {
            continue;
        }
        let Some(name) = p.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        if name.ends_with(".safetensors")
            || (name.ends_with(".gguf") && !name.starts_with("tokenizer."))
        {
            return true;
        }
    }
    false
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SourceDType {
    F32,
    Bf16,
    F16,
    Q8_0,
    Other,
}

struct SafetensorsEntry {
    shard_idx: usize,
    dtype: SourceDType,
    start: usize,
    end: usize,
}

struct SafetensorsDir {
    maps: Vec<memmap2::Mmap>,
    tensors: HashMap<String, SafetensorsEntry>,
}

impl SafetensorsDir {
    fn open(dir: &Path) -> Result<Self> {
        let mut paths = Vec::new();
        if dir.is_file() {
            if dir.extension().and_then(|s| s.to_str()) == Some("safetensors") {
                paths.push(dir.to_path_buf());
            }
        } else if dir.is_dir() {
            let entries = std::fs::read_dir(dir).map_err(|source| RuntimeError::Io {
                path: dir.to_path_buf(),
                source,
            })?;
            for entry in entries {
                let p = entry
                    .map_err(|source| RuntimeError::Io {
                        path: dir.to_path_buf(),
                        source,
                    })?
                    .path();
                if p.is_file() && p.extension().and_then(|s| s.to_str()) == Some("safetensors") {
                    paths.push(p);
                }
            }
            paths.sort();
        }
        let mut maps = Vec::with_capacity(paths.len());
        let mut tensors = HashMap::new();
        for p in paths {
            let file = File::open(&p).map_err(|source| RuntimeError::Io {
                path: p.clone(),
                source,
            })?;
            // SAFETY: safetensors checkpoints are immutable while mapped.
            let map = unsafe { memmap2::Mmap::map(&file) }.map_err(|source| RuntimeError::Io {
                path: p.clone(),
                source,
            })?;
            if map.len() < 8 {
                return Err(RuntimeError::Rejected(format!(
                    "{}: truncated safetensors header",
                    p.display()
                )));
            }
            let hlen = u64::from_le_bytes(map[0..8].try_into().unwrap()) as usize;
            let data_start = 8usize.checked_add(hlen).ok_or_else(|| {
                RuntimeError::Rejected(format!("{}: safetensors header overflow", p.display()))
            })?;
            if data_start > map.len() {
                return Err(RuntimeError::Rejected(format!(
                    "{}: safetensors header exceeds file length",
                    p.display()
                )));
            }
            let header: serde_json::Value =
                serde_json::from_slice(&map[8..data_start]).map_err(|e| {
                    RuntimeError::Rejected(format!(
                        "{}: invalid safetensors JSON header: {e}",
                        p.display()
                    ))
                })?;
            let Some(obj) = header.as_object() else {
                return Err(RuntimeError::Rejected(format!(
                    "{}: safetensors header is not a JSON object",
                    p.display()
                )));
            };
            let shard_idx = maps.len();
            for (name, meta) in obj {
                if name == "__metadata__" {
                    continue;
                }
                let dtype = match meta.get("dtype").and_then(|v| v.as_str()) {
                    Some("F32") => SourceDType::F32,
                    Some("BF16") => SourceDType::Bf16,
                    Some("F16") => SourceDType::F16,
                    Some(_) => SourceDType::Other,
                    None => continue,
                };
                let Some(offs) = meta.get("data_offsets").and_then(|v| v.as_array()) else {
                    continue;
                };
                if offs.len() != 2 {
                    continue;
                }
                let (Some(s), Some(e)) = (offs[0].as_u64(), offs[1].as_u64()) else {
                    continue;
                };
                let start = data_start.checked_add(s as usize).ok_or_else(|| {
                    RuntimeError::Rejected(format!("{}: offset overflow for {name}", p.display()))
                })?;
                let end = data_start.checked_add(e as usize).ok_or_else(|| {
                    RuntimeError::Rejected(format!("{}: offset overflow for {name}", p.display()))
                })?;
                if start > end || end > map.len() {
                    return Err(RuntimeError::Rejected(format!(
                        "{}: out-of-range offsets for {name}",
                        p.display()
                    )));
                }
                tensors.insert(
                    name.clone(),
                    SafetensorsEntry {
                        shard_idx,
                        dtype,
                        start,
                        end,
                    },
                );
            }
            maps.push(map);
        }
        Ok(Self { maps, tensors })
    }

    fn contains(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    fn get(&self, name: &str) -> Option<(SourceDType, &[u8])> {
        let e = self.tensors.get(name)?;
        Some((e.dtype, &self.maps[e.shard_idx][e.start..e.end]))
    }
}

/// Open checkpoint reader backing `PacketWeights` materialization (safetensors and/or GGUF).
pub struct PacketWeightLoader {
    safetensors: SafetensorsDir,
    #[cfg(feature = "gguf")]
    gguf: Option<crate::asset::gguf::GgufFile>,
}

impl PacketWeightLoader {
    pub fn open(checkpoint_path: &Path, pw: &PacketWeights) -> Result<Self> {
        let safetensors = SafetensorsDir::open(checkpoint_path)?;

        #[cfg(feature = "gguf")]
        let gguf = {
            let gguf_path = resolve_gguf_file(checkpoint_path, pw.gguf_file.as_deref());
            match gguf_path {
                Some(p) => Some(crate::asset::gguf::GgufFile::open(&p)?),
                None => None,
            }
        };
        #[cfg(not(feature = "gguf"))]
        if pw.gguf_file.is_some() && safetensors.tensors.is_empty() {
            return Err(RuntimeError::Rejected(format!(
                "{}: packet references GGUF {:?} but plowrt was built without the `gguf` feature",
                checkpoint_path.display(),
                pw.gguf_file
            )));
        }

        Ok(Self {
            safetensors,
            #[cfg(feature = "gguf")]
            gguf,
        })
    }

    fn read_tensor(&self, name: &str, prefer_safetensors: bool) -> Result<(SourceDType, &[u8])> {
        if prefer_safetensors {
            if let Some(hit) = self.safetensors.get(name) {
                return Ok(hit);
            }
            return Err(RuntimeError::Rejected(format!(
                "safetensors tensor {name:?} is missing"
            )));
        }
        #[cfg(feature = "gguf")]
        if let Some(gguf) = &self.gguf {
            if let Ok(t) = gguf.tensor(name) {
                let dtype = match t.dtype {
                    gguf_rs_lib::format::types::GGUFTensorType::F32 => SourceDType::F32,
                    gguf_rs_lib::format::types::GGUFTensorType::F16 => SourceDType::F16,
                    gguf_rs_lib::format::types::GGUFTensorType::BF16 => SourceDType::Bf16,
                    gguf_rs_lib::format::types::GGUFTensorType::Q8_0 => SourceDType::Q8_0,
                    _ => SourceDType::Other,
                };
                return Ok((dtype, t.bytes));
            }
        }
        if let Some(hit) = self.safetensors.get(name) {
            return Ok(hit);
        }
        Err(RuntimeError::Rejected(format!(
            "checkpoint tensor {name:?} is missing"
        )))
    }

    /// Materialize one declared weight binding and verify its exact output byte length.
    pub fn materialize(&self, binding: &WeightBinding, expected_bytes: usize) -> Result<Vec<u8>> {
        let use_hf = !binding.prefer_hf_sources.is_empty()
            && binding
                .prefer_hf_sources
                .iter()
                .all(|k| self.safetensors.contains(k));
        let sources: &[String] = if use_hf {
            &binding.prefer_hf_sources
        } else {
            &binding.sources
        };
        let bytes = match &binding.transform {
            WeightTransform::Raw {
                widen_bf16_if_needed,
            } => {
                let (dtype, raw) = self.read_tensor(&sources[0], use_hf)?;
                if raw.len() == expected_bytes {
                    raw.to_vec()
                } else if *widen_bf16_if_needed
                    && dtype == SourceDType::Bf16
                    && raw.len() * 2 == expected_bytes
                {
                    let mut out = Vec::with_capacity(expected_bytes);
                    for c in raw.chunks_exact(2) {
                        let bits = u32::from(u16::from_le_bytes([c[0], c[1]])) << 16;
                        out.extend_from_slice(&bits.to_le_bytes());
                    }
                    out
                } else {
                    return Err(RuntimeError::Rejected(format!(
                        "{}: raw tensor {:?} ({dtype:?}) has {} bytes, expected {expected_bytes}",
                        binding.tensor,
                        sources[0],
                        raw.len()
                    )));
                }
            }
            WeightTransform::F32 => {
                let vals = self.read_concat_f32(sources, use_hf)?;
                f32_to_le_bytes(&vals)
            }
            WeightTransform::F16 => {
                let vals = self.read_concat_f32(sources, use_hf)?;
                f32_to_f16_bytes(&vals)
            }
            WeightTransform::Bf16 => {
                // Preserve exact Q8_0 -> BF16 dequant path when reading GGUF Q8_0.
                let vals = self.read_concat_f32(sources, use_hf)?;
                f32_to_bf16_bytes(&vals)
            }
            WeightTransform::RowFp8 {
                n,
                k,
                row_offset,
                transpose_inner,
            } => {
                let vals = self.read_concat_f32(sources, use_hf)?;
                let start = row_offset
                    .checked_mul(*k)
                    .ok_or_else(|| RuntimeError::Rejected("row_offset overflow".into()))?;
                let len = n
                    .checked_mul(*k)
                    .ok_or_else(|| RuntimeError::Rejected("row_fp8 n*k overflow".into()))?;
                let end = start
                    .checked_add(len)
                    .ok_or_else(|| RuntimeError::Rejected("row_fp8 end overflow".into()))?;
                if end > vals.len() {
                    return Err(RuntimeError::Rejected(format!(
                        "{}: row_fp8 slice {}..{} exceeds source len {}",
                        binding.tensor,
                        start,
                        end,
                        vals.len()
                    )));
                }
                let slice = &vals[start..end];
                if let Some([a, b]) = *transpose_inner {
                    let mut transp = vec![0.0f32; len];
                    for row in 0..*n {
                        let src_row = &slice[row * *k..(row + 1) * *k];
                        let dst_row = &mut transp[row * *k..(row + 1) * *k];
                        for ia in 0..a {
                            for ib in 0..b {
                                dst_row[ib * a + ia] = src_row[ia * b + ib];
                            }
                        }
                    }
                    quantize_row_fp8(&transp, *n, *k)?
                } else {
                    quantize_row_fp8(slice, *n, *k)?
                }
            }
            WeightTransform::Q8Planar { n, k } => {
                let mut combined = Vec::new();
                for src in sources {
                    let (dtype, raw) = self.read_tensor(src, use_hf)?;
                    if dtype != SourceDType::Q8_0 {
                        return Err(RuntimeError::Rejected(format!(
                            "{}: q8_planar requires Q8_0 source, got {dtype:?} for {src:?}",
                            binding.tensor
                        )));
                    }
                    combined.extend_from_slice(raw);
                }
                repack_q8_0_to_planar(&combined, *n, *k)?
            }
            WeightTransform::BatchNormFoldDw1d {
                c,
                k,
                eps_bits,
                has_dw_bias,
                transpose_kc,
                output,
            } => {
                let dw_w = self.read_concat_f32(&sources[0..1], use_hf)?;
                let (dw_b, bn_base) = if *has_dw_bias {
                    (Some(self.read_concat_f32(&sources[1..2], use_hf)?), 2usize)
                } else {
                    (None, 1usize)
                };
                let bn_w = self.read_concat_f32(&sources[bn_base..bn_base + 1], use_hf)?;
                let bn_b = self.read_concat_f32(&sources[bn_base + 1..bn_base + 2], use_hf)?;
                let bn_mean = self.read_concat_f32(&sources[bn_base + 2..bn_base + 3], use_hf)?;
                let bn_var = self.read_concat_f32(&sources[bn_base + 3..bn_base + 4], use_hf)?;
                if dw_w.len() != c * k
                    || dw_b.as_ref().is_some_and(|b| b.len() != *c)
                    || bn_w.len() != *c
                    || bn_b.len() != *c
                    || bn_mean.len() != *c
                    || bn_var.len() != *c
                {
                    return Err(RuntimeError::Rejected(format!(
                        "{}: batch_norm_fold_dw1d shape mismatch for c={c}, k={k}",
                        binding.tensor
                    )));
                }
                let eps = f64::from_bits(*eps_bits);
                match output {
                    BatchNormFoldOutput::Weight => {
                        let mut folded = vec![0.0f32; k * c];
                        for ch in 0..*c {
                            let scale = f64::from(bn_w[ch]) / (f64::from(bn_var[ch]) + eps).sqrt();
                            for t in 0..*k {
                                let v = (f64::from(dw_w[ch * k + t]) * scale) as f32;
                                if *transpose_kc {
                                    folded[t * c + ch] = v;
                                } else {
                                    folded[ch * k + t] = v;
                                }
                            }
                        }
                        f32_to_le_bytes(&folded)
                    }
                    BatchNormFoldOutput::Bias => {
                        let mut folded = vec![0.0f32; *c];
                        for ch in 0..*c {
                            let scale = f64::from(bn_w[ch]) / (f64::from(bn_var[ch]) + eps).sqrt();
                            let base_b = dw_b.as_ref().map_or(0.0f64, |b| f64::from(b[ch]));
                            folded[ch] = ((base_b - f64::from(bn_mean[ch])) * scale
                                + f64::from(bn_b[ch]))
                                as f32;
                        }
                        f32_to_le_bytes(&folded)
                    }
                }
            }
            WeightTransform::BlockConvBf16 {
                input_channels,
                taps,
            } => {
                let (dtype, raw) = self.read_tensor(&sources[0], use_hf)?;
                if dtype != SourceDType::Bf16 {
                    return Err(RuntimeError::Rejected(format!(
                        "{}: block_conv_bf16 requires BF16 source, got {dtype:?}",
                        binding.tensor
                    )));
                }
                block_conv_weights_bf16(raw, *input_channels, *taps)?
            }
            WeightTransform::BlockConvAdaFp8 {
                input_channels,
                taps,
            } => {
                let (dtype, raw) = self.read_tensor(&sources[0], use_hf)?;
                let vals = decode_to_f32(&sources[0], dtype, raw)?;
                block_conv_weights_ada_fp8(&vals, *input_channels, *taps)?
            }
        };
        if bytes.len() != expected_bytes {
            return Err(RuntimeError::Rejected(format!(
                "{}: materialized {} bytes, expected {expected_bytes}",
                binding.tensor,
                bytes.len()
            )));
        }
        Ok(bytes)
    }

    fn read_concat_f32(
        &self,
        sources: &[String],
        prefer_safetensors_only: bool,
    ) -> Result<Vec<f32>> {
        let mut out = Vec::new();
        for src in sources {
            let (dtype, raw) = self.read_tensor(src, prefer_safetensors_only)?;
            out.extend_from_slice(&decode_to_f32(src, dtype, raw)?);
        }
        Ok(out)
    }
}

#[cfg(feature = "gguf")]
fn resolve_gguf_file(checkpoint_path: &Path, hint: Option<&str>) -> Option<PathBuf> {
    if checkpoint_path.is_file() {
        return (checkpoint_path.extension().and_then(|s| s.to_str()) == Some("gguf"))
            .then(|| checkpoint_path.to_path_buf());
    }
    if let Some(name) = hint {
        let exact = checkpoint_path.join(name);
        if exact.is_file() {
            return Some(exact);
        }
    }
    let mut candidates: Vec<PathBuf> = std::fs::read_dir(checkpoint_path)
        .ok()?
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.is_file()
                && p.extension().and_then(|s| s.to_str()) == Some("gguf")
                && p.file_name()
                    .and_then(|s| s.to_str())
                    .is_some_and(|n| !n.starts_with("tokenizer."))
        })
        .collect();
    candidates.sort();
    candidates.into_iter().next()
}

fn decode_to_f32(name: &str, dtype: SourceDType, raw: &[u8]) -> Result<Vec<f32>> {
    match dtype {
        SourceDType::F32 => {
            if raw.len() % 4 != 0 {
                return Err(RuntimeError::Rejected(format!(
                    "{name}: F32 byte len {} not divisible by 4",
                    raw.len()
                )));
            }
            Ok(raw
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect())
        }
        SourceDType::Bf16 => {
            if raw.len() % 2 != 0 {
                return Err(RuntimeError::Rejected(format!(
                    "{name}: BF16 byte len {} not divisible by 2",
                    raw.len()
                )));
            }
            Ok(raw
                .chunks_exact(2)
                .map(|c| f32::from_bits(u32::from(u16::from_le_bytes([c[0], c[1]])) << 16))
                .collect())
        }
        SourceDType::F16 => {
            if raw.len() % 2 != 0 {
                return Err(RuntimeError::Rejected(format!(
                    "{name}: F16 byte len {} not divisible by 2",
                    raw.len()
                )));
            }
            Ok(raw
                .chunks_exact(2)
                .map(|c| f16_bits_to_f32(u16::from_le_bytes([c[0], c[1]])))
                .collect())
        }
        SourceDType::Q8_0 => {
            if raw.len() % 34 != 0 {
                return Err(RuntimeError::Rejected(format!(
                    "{name}: Q8_0 byte len {} not divisible by 34",
                    raw.len()
                )));
            }
            let nb = raw.len() / 34;
            let mut out = Vec::with_capacity(nb * 32);
            for blk in raw.chunks_exact(34) {
                let s = f16_bits_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                for &q in &blk[2..34] {
                    out.push(f32::from(q as i8) * s);
                }
            }
            Ok(out)
        }
        SourceDType::Other => Err(RuntimeError::Rejected(format!(
            "{name}: unsupported checkpoint dtype for decode"
        ))),
    }
}

fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = u32::from(h >> 15) << 31;
    let exp = u32::from((h >> 10) & 31);
    let mut frac = u32::from(h & 1023);
    let bits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            let mut sh = 0u32;
            while (frac & 1024) == 0 {
                frac <<= 1;
                sh += 1;
            }
            sign | ((127 - 14 - sh) << 23) | ((frac & 1023) << 13)
        }
    } else if exp == 31 {
        sign | 0x7f80_0000 | (frac << 13)
    } else {
        sign | ((exp + 112) << 23) | (frac << 13)
    };
    f32::from_bits(bits)
}

fn f32_to_f16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let frac = bits & 0x7f_ffff;
    if exp == 255 {
        return sign | 0x7c00 | if frac != 0 { 0x0200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7bff;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = frac | 0x80_0000;
        let shift = (14 - e) as u32;
        let round = (m >> (shift - 1)) & 1;
        return sign | ((m >> shift) + round) as u16;
    }
    let half_frac = frac >> 13;
    let rem = frac & 0x1fff;
    let round_up = rem > 0x1000 || (rem == 0x1000 && (half_frac & 1) != 0);
    let mut out = ((e as u32) << 10) | half_frac;
    if round_up {
        out += 1;
    }
    if out >= 0x7c00 {
        return sign | 0x7bff;
    }
    sign | out as u16
}

fn f32_to_bf16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    if (bits >> 23) & 0xff == 0xff {
        return (bits >> 16) as u16;
    }
    let rounding = 0x7fffu32 + ((bits >> 16) & 1u32);
    ((bits.wrapping_add(rounding)) >> 16) as u16
}

fn f32_to_e4m3fn(v: f32) -> u8 {
    let clamped = v.clamp(-448.0, 448.0);
    let bits = clamped.to_bits();
    let sign = ((bits >> 31) as u8) << 7;
    let abs_bits = bits & 0x7fff_ffff;
    if abs_bits == 0 {
        return sign;
    }
    let exp = ((abs_bits >> 23) & 0xff) as i32 - 127;
    let mant = abs_bits & 0x7f_ffff;
    if exp < -6 {
        let q = (clamped.abs() * 512.0).round_ties_even() as u32;
        return if q >= 8 {
            sign | 0x08
        } else {
            sign | (q as u8)
        };
    }
    let e_biased = (exp + 7) as u32;
    let frac = mant >> 20;
    let rem = mant & 0xf_ffff;
    let round_up = rem > 0x8_0000 || (rem == 0x8_0000 && (frac & 1) != 0);
    let mut code = (e_biased << 3) | frac;
    if round_up {
        code += 1;
    }
    if code > 0x7e {
        code = 0x7e;
    }
    sign | (code as u8)
}

fn f32_to_le_bytes(v: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 4);
    for &x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

fn f32_to_f16_bytes(v: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 2);
    for &x in v {
        out.extend_from_slice(&f32_to_f16_bits(x).to_le_bytes());
    }
    out
}

fn f32_to_bf16_bytes(v: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 2);
    for &x in v {
        out.extend_from_slice(&f32_to_bf16_bits(x).to_le_bytes());
    }
    out
}

fn quantize_row_fp8(vals: &[f32], n: usize, k: usize) -> Result<Vec<u8>> {
    if vals.len() != n * k || k % 128 != 0 {
        return Err(RuntimeError::Rejected(format!(
            "row_fp8: bad len {} for {n}x{k}",
            vals.len()
        )));
    }
    let scale_off = (n * k + 15) & !15;
    let mut out = vec![0u8; scale_off + n * 4];
    for row in 0..n {
        let src = &vals[row * k..(row + 1) * k];
        let rmax = src.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        let scale = rmax / 448.0;
        let inv = if scale > 0.0 { 1.0 / scale } else { 0.0 };
        let dst = &mut out[row * k..(row + 1) * k];
        for i in 0..k {
            dst[i] = f32_to_e4m3fn(src[i] * inv);
        }
        out[scale_off + row * 4..scale_off + (row + 1) * 4].copy_from_slice(&scale.to_le_bytes());
    }
    Ok(out)
}

fn repack_q8_0_to_planar(raw: &[u8], n: usize, k: usize) -> Result<Vec<u8>> {
    if k % 32 != 0 {
        return Err(RuntimeError::Rejected(format!(
            "q8_planar: K={k} not multiple of 32"
        )));
    }
    let nb = k / 32;
    let expected = n * nb * 34;
    if raw.len() != expected {
        return Err(RuntimeError::Rejected(format!(
            "q8_planar: bytes {} != {expected} for [{n}, {k}]",
            raw.len()
        )));
    }
    let mut out = vec![0u8; expected];
    let (quants, scales) = out.split_at_mut(n * k);
    for row in 0..n {
        for b in 0..nb {
            let src = &raw[(row * nb + b) * 34..(row * nb + b + 1) * 34];
            let s_off = (row * nb + b) * 2;
            scales[s_off..s_off + 2].copy_from_slice(&src[0..2]);
            let q_off = row * k + b * 32;
            quants[q_off..q_off + 32].copy_from_slice(&src[2..34]);
        }
    }
    Ok(out)
}

fn block_conv_weights_bf16(bytes: &[u8], input_channels: usize, taps: usize) -> Result<Vec<u8>> {
    let row_bytes = input_channels * taps * 2;
    if row_bytes == 0 || bytes.len() % row_bytes != 0 {
        return Err(RuntimeError::Rejected(format!(
            "block_conv_bf16: byte len {} not multiple of {row_bytes}",
            bytes.len()
        )));
    }
    let mut blocked = vec![0u8; bytes.len()];
    for (src, dst) in bytes
        .chunks_exact(row_bytes)
        .zip(blocked.chunks_exact_mut(row_bytes))
    {
        for channel in 0..input_channels {
            for tap in 0..taps {
                let from = (channel * taps + tap) * 2;
                let to = ((channel / 16 * taps + tap) * 16 + channel % 16) * 2;
                dst[to..to + 2].copy_from_slice(&src[from..from + 2]);
            }
        }
    }
    Ok(blocked)
}

fn block_conv_weights_ada_fp8(vals: &[f32], input_channels: usize, taps: usize) -> Result<Vec<u8>> {
    let row_elems = input_channels * taps;
    if row_elems == 0 || vals.len() % row_elems != 0 {
        return Err(RuntimeError::Rejected(format!(
            "block_conv_ada_fp8: elem len {} not multiple of {row_elems}",
            vals.len()
        )));
    }
    let out_channels = vals.len() / row_elems;
    let scale_off = (out_channels * row_elems + 15) & !15;
    let mut out = vec![0u8; scale_off + out_channels * 4];
    for (n, src) in vals.chunks_exact(row_elems).enumerate() {
        let amax = src.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        let scale = (amax / 448.0).max(1e-12);
        let inv = 1.0 / scale;
        let dst = &mut out[n * row_elems..(n + 1) * row_elems];
        for channel in 0..input_channels {
            for tap in 0..taps {
                let v = src[channel * taps + tap];
                let to = (channel / 32 * taps + tap) * 32 + channel % 32;
                dst[to] = f32_to_e4m3fn(v * inv);
            }
        }
        out[scale_off + n * 4..scale_off + (n + 1) * 4].copy_from_slice(&scale.to_le_bytes());
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    fn write_safetensors(path: &Path, tensors: &[(&str, &str, Vec<usize>, Vec<u8>)]) {
        let mut header = BTreeMap::new();
        let mut offset = 0usize;
        let mut body = Vec::new();
        for (name, dtype, shape, data) in tensors {
            let start = offset;
            let end = start + data.len();
            offset = end;
            body.extend_from_slice(data);
            header.insert(
                (*name).to_string(),
                serde_json::json!({
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [start, end],
                }),
            );
        }
        let hbytes = serde_json::to_vec(&header).unwrap();
        let mut file = Vec::with_capacity(8 + hbytes.len() + body.len());
        file.extend_from_slice(&(hbytes.len() as u64).to_le_bytes());
        file.extend_from_slice(&hbytes);
        file.extend_from_slice(&body);
        std::fs::write(path, file).unwrap();
    }

    #[test]
    fn materializes_fp8_transpose_bn_fold_and_block_conv_from_safetensors() {
        let dir = std::env::temp_dir().join(format!("plow-pw-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let row0: Vec<f32> = (0..128).map(|i| (i as f32 - 64.0) * 0.05).collect();
        let row1: Vec<f32> = (0..128).map(|i| (i as f32 - 32.0) * 0.02).collect();
        let mut mat = Vec::new();
        mat.extend_from_slice(&row0);
        mat.extend_from_slice(&row1);

        // BatchNorm fold inputs: C=2, K=3
        let dw_w = vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
        let dw_b = vec![0.5f32, -0.5];
        let bn_w = vec![2.0f32, 0.5];
        let bn_b = vec![0.1f32, 0.2];
        let bn_mean = vec![0.25f32, -0.25];
        let bn_var = vec![4.0f32, 9.0];

        write_safetensors(
            &dir.join("model.safetensors"),
            &[
                ("w0", "F32", vec![2, 128], f32_to_le_bytes(&mat)),
                ("dw.w", "F32", vec![2, 3], f32_to_le_bytes(&dw_w)),
                ("dw.b", "F32", vec![2], f32_to_le_bytes(&dw_b)),
                ("bn.w", "F32", vec![2], f32_to_le_bytes(&bn_w)),
                ("bn.b", "F32", vec![2], f32_to_le_bytes(&bn_b)),
                ("bn.m", "F32", vec![2], f32_to_le_bytes(&bn_mean)),
                ("bn.v", "F32", vec![2], f32_to_le_bytes(&bn_var)),
            ],
        );

        let pw = PacketWeights {
            version: plow_asset::packet_weights::VERSION,
            gguf_file: None,
            bindings: vec![
                WeightBinding {
                    tensor: "w0#fp8_row1".into(),
                    sources: vec!["w0".into()],
                    prefer_hf_sources: Vec::new(),
                    transform: WeightTransform::RowFp8 {
                        n: 1,
                        k: 128,
                        row_offset: 1,
                        transpose_inner: None,
                    },
                },
                WeightBinding {
                    tensor: "dw.folded.w".into(),
                    sources: vec![
                        "dw.w".into(),
                        "dw.b".into(),
                        "bn.w".into(),
                        "bn.b".into(),
                        "bn.m".into(),
                        "bn.v".into(),
                    ],
                    prefer_hf_sources: Vec::new(),
                    transform: WeightTransform::BatchNormFoldDw1d {
                        c: 2,
                        k: 3,
                        eps_bits: 0.0f64.to_bits(),
                        has_dw_bias: true,
                        transpose_kc: true,
                        output: BatchNormFoldOutput::Weight,
                    },
                },
                WeightBinding {
                    tensor: "dw.folded.b".into(),
                    sources: vec![
                        "dw.w".into(),
                        "dw.b".into(),
                        "bn.w".into(),
                        "bn.b".into(),
                        "bn.m".into(),
                        "bn.v".into(),
                    ],
                    prefer_hf_sources: Vec::new(),
                    transform: WeightTransform::BatchNormFoldDw1d {
                        c: 2,
                        k: 3,
                        eps_bits: 0.0f64.to_bits(),
                        has_dw_bias: true,
                        transpose_kc: true,
                        output: BatchNormFoldOutput::Bias,
                    },
                },
            ],
        };

        let loader = PacketWeightLoader::open(&dir, &pw).unwrap();
        let fp8 = loader.materialize(&pw.bindings[0], 128 + 4).unwrap();
        assert_eq!(fp8, quantize_row_fp8(&row1, 1, 128).unwrap());

        let fw = loader.materialize(&pw.bindings[1], 6 * 4).unwrap();
        let fw_vals: Vec<f32> = fw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        // scale[0] = 2/sqrt(4) = 1.0, scale[1] = 0.5/sqrt(9) = 1/6; output layout [K=3, C=2]
        assert!((fw_vals[0] - 1.0).abs() < 1e-6);
        assert!((fw_vals[1] - 4.0 / 6.0).abs() < 1e-6);
        assert!((fw_vals[2] - 2.0).abs() < 1e-6);
        assert!((fw_vals[3] - 5.0 / 6.0).abs() < 1e-6);

        let fb = loader.materialize(&pw.bindings[2], 2 * 4).unwrap();
        let fb_vals: Vec<f32> = fb
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        // b[0] = (0.5 - 0.25)*1.0 + 0.1 = 0.35; b[1] = (-0.5 + 0.25)*(1/6) + 0.2
        assert!((fb_vals[0] - 0.35).abs() < 1e-6);
        assert!((fb_vals[1] - (-0.25 / 6.0 + 0.2)).abs() < 1e-6);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    #[ignore = "real packet check via TEST_PACKET_WEIGHTS=/path/to/pkt"]
    fn materializes_every_binding_from_real_packet() {
        let raw_list = std::env::var("TEST_PACKET_WEIGHTS")
            .expect("set TEST_PACKET_WEIGHTS to colon-separated .pkt paths");
        for path_str in raw_list.split(':').filter(|s| !s.is_empty()) {
            let path = Path::new(path_str);
            let image = crate::asset::packet_image::PacketImage::open(path).unwrap();
            let pw = parse_packet_weights(&image.blob, &image.raw)
                .unwrap()
                .expect("packet must carry packet_weights.json");
            let ckpt = resolve_checkpoint_path(path, None, &pw).unwrap();
            let loader = PacketWeightLoader::open(&ckpt, &pw).unwrap();
            let by_name = pw.by_tensor();
            let mut count = 0usize;
            let mut total_bytes = 0usize;
            for td in &image.blob.tensors {
                if let Some(binding) = by_name.get(td.name.as_str()) {
                    let bytes = loader.materialize(binding, td.bytes as usize).unwrap();
                    assert_eq!(bytes.len(), td.bytes as usize);
                    count += 1;
                    total_bytes += bytes.len();
                }
            }
            assert_eq!(count, pw.bindings.len());
            assert!(count > 0);
            eprintln!(
                "VERIFIED {}: {count} runtime-bound tensors materialized ({:.1} MiB) from {}",
                path.display(),
                total_bytes as f64 / (1024.0 * 1024.0),
                ckpt.display()
            );
        }
    }
}
