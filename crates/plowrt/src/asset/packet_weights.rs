//! Runtime loader and strictly dtype-contracted materializer for `packet_weights.json`.
//!
//! Materializes non-inline weight tensors declared by a `PacketRuntime` packet directly from the
//! model's checkpoint directory (`.safetensors` and/or `.gguf`) at startup. Every source tensor's
//! actual checkpoint dtype is verified against the exact `WeightDType` recorded by `plowc` in
//! `packet_weights.json` before any payload bytes are read. `Raw` bindings are zero-copy borrowed
//! from the mmap, and non-`Raw` bindings stream in L1-resident per-row passes across CPU cores in
//! bounded-memory parallel waves so load-time overhead is negligible.

use std::borrow::Cow;
use std::collections::HashMap;
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};

use plow_asset::packet_weights::{
    BatchNormFoldOutput, PacketWeights, WeightBinding, WeightDType, WeightSource, WeightTransform,
    SECTION,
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
/// 2. Explicit per-bundle `--assets DIR,checkpoint=PATH` registered for `<packet_dir>` or
///    `<packet_dir>/..` (for sub-bundles).
/// 3. `<packet_dir>/checkpoint` (standard `plowc` / `plowrt pull` bundle symlink).
/// 4. `<packet_dir>/../checkpoint` (sub-bundle such as `codec/audiovae.pkt`).
/// 5. `<packet_dir>` itself if it directly contains matching safetensors or GGUF files.
/// 6. Process-wide `PLOW_CHECKPOINT` / `--rt-checkpoint`.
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
    for dir in std::iter::once(parent).chain(parent.parent()) {
        let (path, source) = crate::asset::serve::checkpoint_source(dir);
        if source == crate::asset::serve::CheckpointSource::Explicit {
            if path.exists() {
                return Ok(path);
            }
            return Err(RuntimeError::Rejected(format!(
                "{}: explicit checkpoint {} (from {source}) does not exist",
                packet_path.display(),
                path.display()
            )));
        }
    }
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
    if let Some(process) = crate::config::RuntimeConfig::get()
        .checkpoint
        .as_deref()
        .filter(|p| !p.is_empty())
    {
        let p = PathBuf::from(process);
        if p.exists() {
            return Ok(p);
        }
    }
    Err(RuntimeError::Rejected(format!(
        "{}: packet carries {SECTION} (runtime checkpoint weights) but no checkpoint was found at \
         {} or beside the packet",
        packet_path.display(),
        direct.display()
    )))
}

/// Header-only validation of `packet_weights.json` bindings against `checkpoint_path`.
/// Returns packet tensor names whose checkpoint sources are missing, and rejects any source tensor
/// whose checkpoint header dtype violates the asset contract (without mapping payload bytes).
pub(crate) fn missing_bindings(checkpoint_path: &Path, pw: &PacketWeights) -> Result<Vec<String>> {
    let st_dtypes = read_safetensors_catalog(checkpoint_path)?;
    let mut gguf_dtypes: HashMap<String, Option<WeightDType>> = HashMap::new();
    #[cfg(feature = "gguf")]
    {
        if let Some(gguf_path) = resolve_gguf_file(checkpoint_path, pw.gguf_file.as_deref()) {
            let file = File::open(&gguf_path).map_err(|source| RuntimeError::Io {
                path: gguf_path.clone(),
                source,
            })?;
            let reader = gguf_rs_lib::reader::file_reader::GGUFFileReader::new(
                std::io::BufReader::new(file),
            )
            .map_err(|e| {
                RuntimeError::Rejected(format!("invalid GGUF {}: {e}", gguf_path.display()))
            })?;
            for info in reader.tensor_infos() {
                gguf_dtypes.insert(
                    info.name().to_string(),
                    gguf_tensor_dtype(info.tensor_type()),
                );
            }
        }
    }
    #[cfg(not(feature = "gguf"))]
    if pw.gguf_file.is_some() && st_dtypes.is_empty() {
        return Err(RuntimeError::Rejected(format!(
            "{}: packet references GGUF {:?} but plowrt was built without the `gguf` feature",
            checkpoint_path.display(),
            pw.gguf_file
        )));
    }

    let mut missing = Vec::new();
    for b in &pw.bindings {
        let mut absent = false;
        for src in &b.sources {
            let actual = if src.dtype == WeightDType::Q8_0 {
                gguf_dtypes.get(&src.name)
            } else {
                match (st_dtypes.get(&src.name), gguf_dtypes.get(&src.name)) {
                    (Some(hit), _) if *hit == Some(src.dtype) => Some(hit),
                    (_, Some(hit)) if *hit == Some(src.dtype) => Some(hit),
                    (Some(hit), _) => Some(hit),
                    (None, gguf) => gguf,
                }
            };
            match actual {
                None => {
                    absent = true;
                    break;
                }
                Some(Some(dt)) if *dt == src.dtype => {}
                Some(other) => {
                    return Err(RuntimeError::Rejected(format!(
                        "{}: checkpoint tensor {:?} has dtype {:?}, asset contract requires {:?}",
                        b.tensor, src.name, other, src.dtype
                    )));
                }
            }
        }
        if absent {
            missing.push(b.tensor.clone());
        }
    }
    Ok(missing)
}

#[cfg(feature = "gguf")]
fn gguf_tensor_dtype(dt: gguf_rs_lib::format::types::GGUFTensorType) -> Option<WeightDType> {
    use gguf_rs_lib::format::types::GGUFTensorType;
    match dt {
        GGUFTensorType::F32 => Some(WeightDType::F32),
        GGUFTensorType::F16 => Some(WeightDType::F16),
        GGUFTensorType::BF16 => Some(WeightDType::Bf16),
        GGUFTensorType::Q8_0 => Some(WeightDType::Q8_0),
        _ => None,
    }
}

fn parse_safetensors_dtype(s: Option<&str>) -> Option<WeightDType> {
    match s {
        Some("F32") => Some(WeightDType::F32),
        Some("BF16") => Some(WeightDType::Bf16),
        Some("F16") => Some(WeightDType::F16),
        Some("F8_E4M3") => Some(WeightDType::F8E4M3),
        _ => None,
    }
}

fn collect_safetensors_paths(dir: &Path) -> Result<Vec<PathBuf>> {
    let mut paths = Vec::new();
    if dir.is_file() {
        let resolved = std::fs::canonicalize(dir).unwrap_or_else(|_| dir.to_path_buf());
        if resolved
            .extension()
            .and_then(|s| s.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("safetensors"))
        {
            paths.push(resolved);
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
            if p.is_file()
                && p.extension()
                    .and_then(|s| s.to_str())
                    .is_some_and(|e| e.eq_ignore_ascii_case("safetensors"))
            {
                paths.push(p);
            }
        }
        paths.sort();
    }
    Ok(paths)
}

fn read_safetensors_catalog(dir: &Path) -> Result<HashMap<String, Option<WeightDType>>> {
    let mut have = HashMap::new();
    for path in collect_safetensors_paths(dir)? {
        let io = |source| RuntimeError::Io {
            path: path.clone(),
            source,
        };
        let mut f = File::open(&path).map_err(io)?;
        let mut len = [0u8; 8];
        f.read_exact(&mut len).map_err(io)?;
        let n = u64::from_le_bytes(len);
        let size = f.metadata().map_err(io)?.len();
        if n > size.saturating_sub(8) || n > 512 << 20 {
            return Err(RuntimeError::Rejected(format!(
                "safetensors {}: header length {n} out of range ({size} bytes)",
                path.display()
            )));
        }
        let mut header = vec![0u8; n as usize];
        f.read_exact(&mut header).map_err(io)?;
        let names: serde_json::Map<String, serde_json::Value> = serde_json::from_slice(&header)
            .map_err(|e| {
                RuntimeError::Rejected(format!("safetensors {}: bad header: {e}", path.display()))
            })?;
        for (k, v) in names {
            if k == "__metadata__" {
                continue;
            }
            let dt = parse_safetensors_dtype(v.get("dtype").and_then(|d| d.as_str()));
            have.insert(k, dt);
        }
    }
    Ok(have)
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

struct SafetensorsEntry {
    shard_idx: usize,
    dtype: Option<WeightDType>,
    start: usize,
    end: usize,
}

struct SafetensorsDir {
    maps: Vec<memmap2::Mmap>,
    tensors: HashMap<String, SafetensorsEntry>,
}

impl SafetensorsDir {
    fn open(dir: &Path) -> Result<Self> {
        let paths = collect_safetensors_paths(dir)?;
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
                let Some(dtype_str) = meta.get("dtype").and_then(|v| v.as_str()) else {
                    continue;
                };
                let dtype = parse_safetensors_dtype(Some(dtype_str));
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

    fn get(&self, name: &str) -> Option<(Option<WeightDType>, &[u8])> {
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

    /// Look up `src` and enforce `actual_dtype == src.dtype` before returning payload bytes.
    fn read_checked(&self, tensor: &str, src: &WeightSource) -> Result<&[u8]> {
        let found: Option<(Option<WeightDType>, &[u8])> = {
            #[cfg(feature = "gguf")]
            let gguf_hit = self.gguf.as_ref().and_then(|g| {
                g.tensor(&src.name)
                    .ok()
                    .map(|t| (gguf_tensor_dtype(t.dtype), t.bytes))
            });
            #[cfg(not(feature = "gguf"))]
            let gguf_hit: Option<(Option<WeightDType>, &[u8])> = None;

            if src.dtype == WeightDType::Q8_0 {
                gguf_hit
            } else {
                match (self.safetensors.get(&src.name), gguf_hit) {
                    (Some(hit), _) if hit.0 == Some(src.dtype) => Some(hit),
                    (_, Some(hit)) if hit.0 == Some(src.dtype) => Some(hit),
                    (Some(hit), _) => Some(hit),
                    (None, gguf) => gguf,
                }
            }
        };
        let Some((actual, raw)) = found else {
            return Err(RuntimeError::Rejected(format!(
                "{tensor}: checkpoint tensor {:?} (expected {:?}) is missing",
                src.name, src.dtype
            )));
        };
        if actual != Some(src.dtype) {
            return Err(RuntimeError::Rejected(format!(
                "{tensor}: checkpoint tensor {:?} has dtype {actual:?}, asset contract requires {:?}",
                src.name, src.dtype
            )));
        }
        Ok(raw)
    }

    /// Materialize one declared weight binding, returning a zero-copy `Cow::Borrowed` mmap slice
    /// for `WeightTransform::Raw` and verifying exact dtype and byte length.
    pub fn materialize<'a>(
        &'a self,
        binding: &WeightBinding,
        expected_bytes: usize,
    ) -> Result<Cow<'a, [u8]>> {
        let tname = binding.tensor.as_str();
        let sources = &binding.sources;
        if let WeightTransform::Raw = &binding.transform {
            let raw = self.read_checked(tname, &sources[0])?;
            if raw.len() != expected_bytes {
                return Err(RuntimeError::Rejected(format!(
                    "{tname}: raw tensor {:?} ({:?}) has {} bytes, expected {expected_bytes}",
                    sources[0].name,
                    sources[0].dtype,
                    raw.len()
                )));
            }
            return Ok(Cow::Borrowed(raw));
        }

        let bytes = match &binding.transform {
            WeightTransform::Raw => unreachable!(),
            WeightTransform::Concat => {
                let mut out = Vec::with_capacity(expected_bytes);
                for src in sources {
                    out.extend_from_slice(self.read_checked(tname, src)?);
                }
                out
            }
            WeightTransform::WidenBf16ToF32 => {
                let mut out = Vec::with_capacity(expected_bytes);
                for src in sources {
                    let raw = self.read_checked(tname, src)?;
                    if raw.len() % 2 != 0 {
                        return Err(RuntimeError::Rejected(format!(
                            "{tname}: BF16 source {:?} byte len {} not even",
                            src.name,
                            raw.len()
                        )));
                    }
                    for c in raw.chunks_exact(2) {
                        let bits = u32::from(u16::from_le_bytes([c[0], c[1]])) << 16;
                        out.extend_from_slice(&bits.to_le_bytes());
                    }
                }
                out
            }
            WeightTransform::F32 => self.stream_to_f32(tname, sources, expected_bytes)?,
            WeightTransform::F16 => self.stream_to_f16(tname, sources, expected_bytes)?,
            WeightTransform::Bf16 => self.stream_to_bf16(tname, sources, expected_bytes)?,
            WeightTransform::RowFp8Prepacked {
                n,
                k,
                row_offset,
                transpose_inner,
            } => {
                self.pack_row_fp8_prepacked(tname, sources, *n, *k, *row_offset, *transpose_inner)?
            }
            WeightTransform::RowFp8 {
                n,
                k,
                row_offset,
                transpose_inner,
            } => self.stream_row_fp8(tname, sources, *n, *k, *row_offset, *transpose_inner)?,
            WeightTransform::Q8Planar { n, k } => {
                let mut slices = Vec::with_capacity(sources.len());
                for src in sources {
                    slices.push(self.read_checked(tname, src)?);
                }
                repack_q8_0_slices_to_planar(&slices, *n, *k)?
            }
            WeightTransform::BatchNormFoldDw1d {
                c,
                k,
                eps_bits,
                has_dw_bias,
                transpose_kc,
                output,
            } => {
                let dw_w = self.decode_source_f32(tname, &sources[0])?;
                let (dw_b, bn_base) = if *has_dw_bias {
                    (Some(self.decode_source_f32(tname, &sources[1])?), 2usize)
                } else {
                    (None, 1usize)
                };
                let bn_w = self.decode_source_f32(tname, &sources[bn_base])?;
                let bn_b = self.decode_source_f32(tname, &sources[bn_base + 1])?;
                let bn_mean = self.decode_source_f32(tname, &sources[bn_base + 2])?;
                let bn_var = self.decode_source_f32(tname, &sources[bn_base + 3])?;
                let dw_elems = c.checked_mul(*k).ok_or_else(|| {
                    RuntimeError::Rejected(format!(
                        "{tname}: batch_norm_fold_dw1d c*k overflow for c={c}, k={k}"
                    ))
                })?;
                if dw_w.len() != dw_elems
                    || dw_b.as_ref().is_some_and(|b| b.len() != *c)
                    || bn_w.len() != *c
                    || bn_b.len() != *c
                    || bn_mean.len() != *c
                    || bn_var.len() != *c
                {
                    return Err(RuntimeError::Rejected(format!(
                        "{tname}: batch_norm_fold_dw1d shape mismatch for c={c}, k={k}"
                    )));
                }
                let eps = f64::from_bits(*eps_bits);
                match output {
                    BatchNormFoldOutput::Weight => {
                        let mut folded = vec![0.0f32; dw_elems];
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
                let raw = self.read_checked(tname, &sources[0])?;
                block_conv_weights_bf16(raw, *input_channels, *taps)?
            }
            WeightTransform::BlockConvAdaFp8Prepacked {
                input_channels,
                taps,
            } => {
                let w_raw = self.read_checked(tname, &sources[0])?;
                let s_raw = self.read_checked(tname, &sources[1])?;
                block_conv_weights_ada_fp8_prepacked(w_raw, s_raw, *input_channels, *taps)?
            }
            WeightTransform::BlockConvAdaFp8 {
                input_channels,
                taps,
            } => {
                let raw = self.read_checked(tname, &sources[0])?;
                block_conv_weights_ada_fp8_streaming(
                    &sources[0].name,
                    sources[0].dtype,
                    raw,
                    *input_channels,
                    *taps,
                )?
            }
        };
        if bytes.len() != expected_bytes {
            return Err(RuntimeError::Rejected(format!(
                "{tname}: materialized {} bytes, expected {expected_bytes}",
                bytes.len()
            )));
        }
        Ok(Cow::Owned(bytes))
    }

    /// Materialize a batch of bindings in bounded-memory parallel waves across CPU cores and
    /// deliver each tensor's bytes to `on_ready(item_index, bytes)`.
    ///
    /// `WeightTransform::Raw` items are zero-copy borrowed from the mmap and delivered directly;
    /// transformed items execute in parallel waves capped at `WAVE_BYTES` (~64 MiB) so peak host
    /// memory stays small while multi-core throughput keeps load-time overhead negligible.
    pub fn for_each_materialized<F>(
        &self,
        items: &[(&WeightBinding, usize)],
        mut on_ready: F,
    ) -> Result<()>
    where
        F: FnMut(usize, &[u8]) -> Result<()>,
    {
        const WAVE_BYTES: usize = 64 * 1024 * 1024;
        const WAVE_MAX_ITEMS: usize = 64;

        let mut pending: Vec<(usize, &WeightBinding, usize)> = Vec::new();
        for (idx, &(binding, expected_bytes)) in items.iter().enumerate() {
            if matches!(binding.transform, WeightTransform::Raw) {
                let raw = self.materialize(binding, expected_bytes)?;
                on_ready(idx, &raw)?;
            } else {
                pending.push((idx, binding, expected_bytes));
            }
        }
        if pending.is_empty() {
            return Ok(());
        }

        let max_workers = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .clamp(1, 16);

        let mut pos = 0usize;
        while pos < pending.len() {
            let start = pos;
            let mut wave_bytes = 0usize;
            while pos < pending.len() && (pos - start) < WAVE_MAX_ITEMS {
                let next_bytes = pending[pos].2;
                if pos > start && wave_bytes.saturating_add(next_bytes) > WAVE_BYTES {
                    break;
                }
                wave_bytes = wave_bytes.saturating_add(next_bytes);
                pos += 1;
            }
            let wave = &pending[start..pos];
            if wave.len() == 1 || max_workers == 1 {
                for &(idx, binding, expected) in wave {
                    let data = self.materialize(binding, expected)?;
                    on_ready(idx, &data)?;
                }
                continue;
            }

            let workers = max_workers.min(wave.len());
            let slots: Vec<std::sync::Mutex<Option<Result<Vec<u8>>>>> = (0..wave.len())
                .map(|_| std::sync::Mutex::new(None))
                .collect();
            let next_slot = std::sync::atomic::AtomicUsize::new(0);

            std::thread::scope(|scope| {
                for _ in 0..workers {
                    let next_ref = &next_slot;
                    let slots_ref = &slots;
                    scope.spawn(move || loop {
                        let i = next_ref.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if i >= wave.len() {
                            break;
                        }
                        let (_, binding, expected) = wave[i];
                        let res = self.materialize(binding, expected).map(Cow::into_owned);
                        *slots_ref[i].lock().expect("materializer slot mutex") = Some(res);
                    });
                }
            });

            for (i, slot) in slots.into_iter().enumerate() {
                let data = slot
                    .into_inner()
                    .expect("materializer slot mutex")
                    .expect("worker materialized every wave slot")?;
                on_ready(wave[i].0, &data)?;
            }
        }
        Ok(())
    }

    fn decode_source_f32(&self, tensor: &str, src: &WeightSource) -> Result<Vec<f32>> {
        let raw = self.read_checked(tensor, src)?;
        decode_to_f32(&src.name, src.dtype, raw)
    }

    fn stream_to_f32(
        &self,
        tensor: &str,
        sources: &[WeightSource],
        expected_bytes: usize,
    ) -> Result<Vec<u8>> {
        let mut out = Vec::with_capacity(expected_bytes);
        for src in sources {
            let raw = self.read_checked(tensor, src)?;
            match src.dtype {
                WeightDType::F32 => out.extend_from_slice(raw),
                WeightDType::Bf16 => {
                    if raw.len() % 2 != 0 {
                        return Err(RuntimeError::Rejected(format!(
                            "{}: BF16 byte len {} not even",
                            src.name,
                            raw.len()
                        )));
                    }
                    for c in raw.chunks_exact(2) {
                        let bits = u32::from(u16::from_le_bytes([c[0], c[1]])) << 16;
                        out.extend_from_slice(&bits.to_le_bytes());
                    }
                }
                WeightDType::F16 => {
                    if raw.len() % 2 != 0 {
                        return Err(RuntimeError::Rejected(format!(
                            "{}: F16 byte len {} not even",
                            src.name,
                            raw.len()
                        )));
                    }
                    for c in raw.chunks_exact(2) {
                        let v = f16_bits_to_f32(u16::from_le_bytes([c[0], c[1]]));
                        out.extend_from_slice(&v.to_le_bytes());
                    }
                }
                WeightDType::Q8_0 => {
                    if raw.len() % 34 != 0 {
                        return Err(RuntimeError::Rejected(format!(
                            "{}: Q8_0 byte len {} not divisible by 34",
                            src.name,
                            raw.len()
                        )));
                    }
                    for blk in raw.chunks_exact(34) {
                        let s = f16_bits_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                        for &q in &blk[2..34] {
                            out.extend_from_slice(&(f32::from(q as i8) * s).to_le_bytes());
                        }
                    }
                }
                WeightDType::F8E4M3 => {
                    return Err(RuntimeError::Rejected(format!(
                        "{tensor}: cannot decode unscaled f8_e4m3 source {:?}",
                        src.name
                    )));
                }
            }
        }
        Ok(out)
    }

    fn stream_to_f16(
        &self,
        tensor: &str,
        sources: &[WeightSource],
        expected_bytes: usize,
    ) -> Result<Vec<u8>> {
        let mut out = Vec::with_capacity(expected_bytes);
        for src in sources {
            let raw = self.read_checked(tensor, src)?;
            match src.dtype {
                WeightDType::F16 => out.extend_from_slice(raw),
                WeightDType::F32 => {
                    if raw.len() % 4 != 0 {
                        return Err(RuntimeError::Rejected(format!(
                            "{}: F32 byte len {} not divisible by 4",
                            src.name,
                            raw.len()
                        )));
                    }
                    for c in raw.chunks_exact(4) {
                        let v = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                        out.extend_from_slice(&f32_to_f16_bits(v).to_le_bytes());
                    }
                }
                WeightDType::Bf16 => {
                    if raw.len() % 2 != 0 {
                        return Err(RuntimeError::Rejected(format!(
                            "{}: BF16 byte len {} not even",
                            src.name,
                            raw.len()
                        )));
                    }
                    for c in raw.chunks_exact(2) {
                        let v = f32::from_bits(u32::from(u16::from_le_bytes([c[0], c[1]])) << 16);
                        out.extend_from_slice(&f32_to_f16_bits(v).to_le_bytes());
                    }
                }
                WeightDType::Q8_0 => {
                    if raw.len() % 34 != 0 {
                        return Err(RuntimeError::Rejected(format!(
                            "{}: Q8_0 byte len {} not divisible by 34",
                            src.name,
                            raw.len()
                        )));
                    }
                    for blk in raw.chunks_exact(34) {
                        let s = f16_bits_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                        for &q in &blk[2..34] {
                            out.extend_from_slice(
                                &f32_to_f16_bits(f32::from(q as i8) * s).to_le_bytes(),
                            );
                        }
                    }
                }
                WeightDType::F8E4M3 => {
                    return Err(RuntimeError::Rejected(format!(
                        "{tensor}: cannot decode unscaled f8_e4m3 source {:?}",
                        src.name
                    )));
                }
            }
        }
        Ok(out)
    }

    fn stream_to_bf16(
        &self,
        tensor: &str,
        sources: &[WeightSource],
        expected_bytes: usize,
    ) -> Result<Vec<u8>> {
        let mut out = Vec::with_capacity(expected_bytes);
        for src in sources {
            let raw = self.read_checked(tensor, src)?;
            match src.dtype {
                WeightDType::Bf16 => out.extend_from_slice(raw),
                WeightDType::F32 => {
                    if raw.len() % 4 != 0 {
                        return Err(RuntimeError::Rejected(format!(
                            "{}: F32 byte len {} not divisible by 4",
                            src.name,
                            raw.len()
                        )));
                    }
                    for c in raw.chunks_exact(4) {
                        let v = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                        out.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
                    }
                }
                WeightDType::F16 => {
                    if raw.len() % 2 != 0 {
                        return Err(RuntimeError::Rejected(format!(
                            "{}: F16 byte len {} not even",
                            src.name,
                            raw.len()
                        )));
                    }
                    for c in raw.chunks_exact(2) {
                        let v = f16_bits_to_f32(u16::from_le_bytes([c[0], c[1]]));
                        out.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
                    }
                }
                WeightDType::Q8_0 => {
                    if raw.len() % 34 != 0 {
                        return Err(RuntimeError::Rejected(format!(
                            "{}: Q8_0 byte len {} not divisible by 34",
                            src.name,
                            raw.len()
                        )));
                    }
                    for blk in raw.chunks_exact(34) {
                        let s = f16_bits_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                        for &q in &blk[2..34] {
                            out.extend_from_slice(
                                &f32_to_bf16_bits(f32::from(q as i8) * s).to_le_bytes(),
                            );
                        }
                    }
                }
                WeightDType::F8E4M3 => {
                    return Err(RuntimeError::Rejected(format!(
                        "{tensor}: cannot decode unscaled f8_e4m3 source {:?}",
                        src.name
                    )));
                }
            }
        }
        Ok(out)
    }

    /// Zero-conversion packing of pre-quantized `(F8_E4M3, F32 scale)` source pairs into Ada
    /// `[n * k e4m3 bytes (16B aligned) | n LE F32 scales]`.
    fn pack_row_fp8_prepacked(
        &self,
        tensor: &str,
        sources: &[WeightSource],
        n: usize,
        k: usize,
        row_offset: usize,
        transpose_inner: Option<[usize; 2]>,
    ) -> Result<Vec<u8>> {
        let elems = n
            .checked_mul(k)
            .ok_or_else(|| RuntimeError::Rejected("row_fp8_prepacked n*k overflow".into()))?;
        if k == 0 || k % 128 != 0 {
            return Err(RuntimeError::Rejected(format!(
                "{tensor}: row_fp8_prepacked requires k>0 multiple of 128, got {k}"
            )));
        }
        let scale_off = elems
            .checked_add(15)
            .ok_or_else(|| RuntimeError::Rejected("row_fp8_prepacked align overflow".into()))?
            & !15;
        let scale_bytes = n
            .checked_mul(4)
            .ok_or_else(|| RuntimeError::Rejected("row_fp8_prepacked scale overflow".into()))?;
        let total = scale_off
            .checked_add(scale_bytes)
            .ok_or_else(|| RuntimeError::Rejected("row_fp8_prepacked total overflow".into()))?;

        let mut parts: Vec<(&[u8], &[u8], usize)> = Vec::with_capacity(sources.len() / 2);
        let mut total_rows = 0usize;
        for pair in sources.chunks_exact(2) {
            let w_raw = self.read_checked(tensor, &pair[0])?;
            let s_raw = self.read_checked(tensor, &pair[1])?;
            if w_raw.len() % k != 0 {
                return Err(RuntimeError::Rejected(format!(
                    "{tensor}: prepacked fp8 weight {:?} len {} not multiple of k={k}",
                    pair[0].name,
                    w_raw.len()
                )));
            }
            let rows = w_raw.len() / k;
            if s_raw.len() != rows * 4 {
                return Err(RuntimeError::Rejected(format!(
                    "{tensor}: prepacked fp8 scale {:?} len {} != {}*4",
                    pair[1].name,
                    s_raw.len(),
                    rows
                )));
            }
            total_rows = total_rows.checked_add(rows).ok_or_else(|| {
                RuntimeError::Rejected("row_fp8_prepacked total_rows overflow".into())
            })?;
            parts.push((w_raw, s_raw, rows));
        }
        let end_row = row_offset.checked_add(n).ok_or_else(|| {
            RuntimeError::Rejected("row_fp8_prepacked row_offset overflow".into())
        })?;
        if end_row > total_rows {
            return Err(RuntimeError::Rejected(format!(
                "{tensor}: row_fp8_prepacked rows {row_offset}..{end_row} exceed {total_rows}"
            )));
        }

        let mut out = vec![0u8; total];
        let mut src_row_base = 0usize;
        for (w_raw, s_raw, rows) in parts {
            let part_end = src_row_base + rows;
            let take_lo = row_offset.max(src_row_base);
            let take_hi = end_row.min(part_end);
            if take_lo < take_hi {
                let local_lo = take_lo - src_row_base;
                let local_hi = take_hi - src_row_base;
                let dst_lo = take_lo - row_offset;
                let count = take_hi - take_lo;
                if let Some([a, b]) = transpose_inner {
                    for r in 0..count {
                        let s_row = &w_raw[(local_lo + r) * k..(local_lo + r + 1) * k];
                        let d_row = &mut out[(dst_lo + r) * k..(dst_lo + r + 1) * k];
                        for ia in 0..a {
                            for ib in 0..b {
                                d_row[ib * a + ia] = s_row[ia * b + ib];
                            }
                        }
                    }
                } else {
                    out[dst_lo * k..(dst_lo + count) * k]
                        .copy_from_slice(&w_raw[local_lo * k..local_hi * k]);
                }
                out[scale_off + dst_lo * 4..scale_off + (dst_lo + count) * 4]
                    .copy_from_slice(&s_raw[local_lo * 4..local_hi * 4]);
            }
            src_row_base = part_end;
        }
        Ok(out)
    }

    /// L1-resident single-pass per-row FP8 E4M3FN quantization (no full-matrix `Vec<f32>`).
    fn stream_row_fp8(
        &self,
        tensor: &str,
        sources: &[WeightSource],
        n: usize,
        k: usize,
        row_offset: usize,
        transpose_inner: Option<[usize; 2]>,
    ) -> Result<Vec<u8>> {
        let elems = n
            .checked_mul(k)
            .ok_or_else(|| RuntimeError::Rejected("row_fp8 n*k overflow".into()))?;
        if k == 0 || k % 128 != 0 {
            return Err(RuntimeError::Rejected(format!(
                "{tensor}: row_fp8 requires k>0 multiple of 128, got {k}"
            )));
        }
        let scale_off = elems
            .checked_add(15)
            .ok_or_else(|| RuntimeError::Rejected("row_fp8 scale alignment overflow".into()))?
            & !15;
        let scale_bytes = n
            .checked_mul(4)
            .ok_or_else(|| RuntimeError::Rejected("row_fp8 scale bytes overflow".into()))?;
        let total = scale_off
            .checked_add(scale_bytes)
            .ok_or_else(|| RuntimeError::Rejected("row_fp8 output size overflow".into()))?;

        let mut parts: Vec<(WeightDType, &[u8], usize)> = Vec::with_capacity(sources.len());
        let mut total_rows = 0usize;
        for src in sources {
            let raw = self.read_checked(tensor, src)?;
            let row_bytes = source_row_bytes(src.dtype, k).ok_or_else(|| {
                RuntimeError::Rejected(format!(
                    "{tensor}: unsupported dtype {:?} for row_fp8 source {:?}",
                    src.dtype, src.name
                ))
            })?;
            if raw.len() % row_bytes != 0 {
                return Err(RuntimeError::Rejected(format!(
                    "{tensor}: row_fp8 source {:?} len {} not multiple of row bytes {row_bytes}",
                    src.name,
                    raw.len()
                )));
            }
            let rows = raw.len() / row_bytes;
            total_rows = total_rows
                .checked_add(rows)
                .ok_or_else(|| RuntimeError::Rejected("row_fp8 total_rows overflow".into()))?;
            parts.push((src.dtype, raw, rows));
        }

        let end_row = row_offset
            .checked_add(n)
            .ok_or_else(|| RuntimeError::Rejected("row_fp8 row_offset overflow".into()))?;
        if end_row > total_rows {
            return Err(RuntimeError::Rejected(format!(
                "{tensor}: row_fp8 slice {row_offset}..{end_row} exceeds source rows {total_rows}"
            )));
        }

        let mut out = vec![0u8; total];
        let mut row_buf = vec![0.0f32; k];
        let mut transp_buf = if transpose_inner.is_some() {
            vec![0.0f32; k]
        } else {
            Vec::new()
        };

        let mut src_row_base = 0usize;
        for (dtype, raw, rows) in parts {
            let part_end = src_row_base + rows;
            let take_lo = row_offset.max(src_row_base);
            let take_hi = end_row.min(part_end);
            if take_lo < take_hi {
                let row_bytes = source_row_bytes(dtype, k).unwrap();
                for global_row in take_lo..take_hi {
                    let local_row = global_row - src_row_base;
                    let dst_row = global_row - row_offset;
                    decode_slice_into_f32(
                        dtype,
                        &raw[local_row * row_bytes..(local_row + 1) * row_bytes],
                        &mut row_buf,
                    );
                    let src_vals: &[f32] = if let Some([a, b]) = transpose_inner {
                        for ia in 0..a {
                            for ib in 0..b {
                                transp_buf[ib * a + ia] = row_buf[ia * b + ib];
                            }
                        }
                        &transp_buf
                    } else {
                        &row_buf
                    };
                    let rmax = src_vals.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
                    let scale = rmax / 448.0;
                    let inv = if scale > 0.0 { 1.0 / scale } else { 0.0 };
                    let dst = &mut out[dst_row * k..(dst_row + 1) * k];
                    for i in 0..k {
                        dst[i] = f32_to_e4m3fn(src_vals[i] * inv);
                    }
                    out[scale_off + dst_row * 4..scale_off + (dst_row + 1) * 4]
                        .copy_from_slice(&scale.to_le_bytes());
                }
            }
            src_row_base = part_end;
        }
        Ok(out)
    }
}

fn source_row_bytes(dtype: WeightDType, elems: usize) -> Option<usize> {
    match dtype {
        WeightDType::F32 => elems.checked_mul(4),
        WeightDType::Bf16 | WeightDType::F16 => elems.checked_mul(2),
        WeightDType::Q8_0 if elems % 32 == 0 => (elems / 32).checked_mul(34),
        _ => None,
    }
}

#[inline]
fn decode_slice_into_f32(dtype: WeightDType, raw: &[u8], dst: &mut [f32]) {
    match dtype {
        WeightDType::F32 => {
            for (d, c) in dst.iter_mut().zip(raw.chunks_exact(4)) {
                *d = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            }
        }
        WeightDType::Bf16 => {
            for (d, c) in dst.iter_mut().zip(raw.chunks_exact(2)) {
                *d = f32::from_bits(u32::from(u16::from_le_bytes([c[0], c[1]])) << 16);
            }
        }
        WeightDType::F16 => {
            for (d, c) in dst.iter_mut().zip(raw.chunks_exact(2)) {
                *d = f16_bits_to_f32(u16::from_le_bytes([c[0], c[1]]));
            }
        }
        WeightDType::Q8_0 => {
            for (dst_blk, blk) in dst.chunks_exact_mut(32).zip(raw.chunks_exact(34)) {
                let s = f16_bits_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                for (d, &q) in dst_blk.iter_mut().zip(&blk[2..34]) {
                    *d = f32::from(q as i8) * s;
                }
            }
        }
        WeightDType::F8E4M3 => unreachable!("validated before decode"),
    }
}

#[cfg(feature = "gguf")]
fn resolve_gguf_file(checkpoint_path: &Path, hint: Option<&str>) -> Option<PathBuf> {
    if checkpoint_path.is_file() {
        let resolved = std::fs::canonicalize(checkpoint_path)
            .unwrap_or_else(|_| checkpoint_path.to_path_buf());
        return resolved
            .extension()
            .and_then(|s| s.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
            .then_some(resolved);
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
                && p.extension()
                    .and_then(|s| s.to_str())
                    .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
                && p.file_name()
                    .and_then(|s| s.to_str())
                    .is_some_and(|n| !n.starts_with("tokenizer."))
        })
        .collect();
    candidates.sort();
    candidates.into_iter().next()
}

fn decode_to_f32(name: &str, dtype: WeightDType, raw: &[u8]) -> Result<Vec<f32>> {
    match dtype {
        WeightDType::F32 => {
            if raw.len() % 4 != 0 {
                return Err(RuntimeError::Rejected(format!(
                    "{name}: F32 byte len {} not divisible by 4",
                    raw.len()
                )));
            }
            let mut out = vec![0.0f32; raw.len() / 4];
            decode_slice_into_f32(dtype, raw, &mut out);
            Ok(out)
        }
        WeightDType::Bf16 | WeightDType::F16 => {
            if raw.len() % 2 != 0 {
                return Err(RuntimeError::Rejected(format!(
                    "{name}: {dtype:?} byte len {} not divisible by 2",
                    raw.len()
                )));
            }
            let mut out = vec![0.0f32; raw.len() / 2];
            decode_slice_into_f32(dtype, raw, &mut out);
            Ok(out)
        }
        WeightDType::Q8_0 => {
            if raw.len() % 34 != 0 {
                return Err(RuntimeError::Rejected(format!(
                    "{name}: Q8_0 byte len {} not divisible by 34",
                    raw.len()
                )));
            }
            let mut out = vec![0.0f32; (raw.len() / 34) * 32];
            decode_slice_into_f32(dtype, raw, &mut out);
            Ok(out)
        }
        WeightDType::F8E4M3 => Err(RuntimeError::Rejected(format!(
            "{name}: cannot decode unscaled f8_e4m3 checkpoint tensor"
        ))),
    }
}

#[inline]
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

#[inline]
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

#[inline]
fn f32_to_bf16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    if (bits >> 23) & 0xff == 0xff {
        return (bits >> 16) as u16;
    }
    let rounding = 0x7fffu32 + ((bits >> 16) & 1u32);
    ((bits.wrapping_add(rounding)) >> 16) as u16
}

#[inline]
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

fn repack_q8_0_slices_to_planar(slices: &[&[u8]], n: usize, k: usize) -> Result<Vec<u8>> {
    if k % 32 != 0 {
        return Err(RuntimeError::Rejected(format!(
            "q8_planar: K={k} not multiple of 32"
        )));
    }
    let nb = k / 32;
    let nk = n
        .checked_mul(k)
        .ok_or_else(|| RuntimeError::Rejected("q8_planar n*k overflow".into()))?;
    let expected = n
        .checked_mul(nb)
        .and_then(|v| v.checked_mul(34))
        .ok_or_else(|| RuntimeError::Rejected("q8_planar size overflow".into()))?;
    let total_in: usize = slices.iter().map(|s| s.len()).sum();
    if total_in != expected {
        return Err(RuntimeError::Rejected(format!(
            "q8_planar: bytes {total_in} != {expected} for [{n}, {k}]"
        )));
    }
    let row_bytes = nb * 34;
    let mut out = vec![0u8; expected];
    let (quants, scales) = out.split_at_mut(nk);
    let mut row = 0usize;
    for raw in slices {
        if raw.len() % row_bytes != 0 {
            return Err(RuntimeError::Rejected(format!(
                "q8_planar: slice bytes {} not multiple of row bytes {row_bytes}",
                raw.len()
            )));
        }
        for row_raw in raw.chunks_exact(row_bytes) {
            for b in 0..nb {
                let src = &row_raw[b * 34..(b + 1) * 34];
                let s_off = (row * nb + b) * 2;
                scales[s_off..s_off + 2].copy_from_slice(&src[0..2]);
                let q_off = row * k + b * 32;
                quants[q_off..q_off + 32].copy_from_slice(&src[2..34]);
            }
            row += 1;
        }
    }
    Ok(out)
}

fn block_conv_weights_bf16(bytes: &[u8], input_channels: usize, taps: usize) -> Result<Vec<u8>> {
    if input_channels == 0 || input_channels % 16 != 0 || taps == 0 {
        return Err(RuntimeError::Rejected(format!(
            "block_conv_bf16: invalid input_channels={input_channels} taps={taps}"
        )));
    }
    let row_bytes = input_channels
        .checked_mul(taps)
        .and_then(|v| v.checked_mul(2))
        .ok_or_else(|| RuntimeError::Rejected("block_conv_bf16 row_bytes overflow".into()))?;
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

fn block_conv_weights_ada_fp8_prepacked(
    w_raw: &[u8],
    s_raw: &[u8],
    input_channels: usize,
    taps: usize,
) -> Result<Vec<u8>> {
    if input_channels == 0 || input_channels % 32 != 0 || taps == 0 {
        return Err(RuntimeError::Rejected(format!(
            "block_conv_ada_fp8_prepacked: invalid input_channels={input_channels} taps={taps}"
        )));
    }
    let row_elems = input_channels
        .checked_mul(taps)
        .ok_or_else(|| RuntimeError::Rejected("block_conv_ada_fp8 row_elems overflow".into()))?;
    if row_elems == 0 || w_raw.len() % row_elems != 0 {
        return Err(RuntimeError::Rejected(format!(
            "block_conv_ada_fp8_prepacked: weight byte len {} not multiple of {row_elems}",
            w_raw.len()
        )));
    }
    let out_channels = w_raw.len() / row_elems;
    let scale_bytes = out_channels
        .checked_mul(4)
        .ok_or_else(|| RuntimeError::Rejected("block_conv_ada_fp8 scales overflow".into()))?;
    if s_raw.len() != scale_bytes {
        return Err(RuntimeError::Rejected(format!(
            "block_conv_ada_fp8_prepacked: scale len {} != {scale_bytes}",
            s_raw.len()
        )));
    }
    let scale_off = w_raw
        .len()
        .checked_add(15)
        .ok_or_else(|| RuntimeError::Rejected("block_conv_ada_fp8 align overflow".into()))?
        & !15;
    let total = scale_off
        .checked_add(scale_bytes)
        .ok_or_else(|| RuntimeError::Rejected("block_conv_ada_fp8 output size overflow".into()))?;
    let mut out = vec![0u8; total];
    for (n, src) in w_raw.chunks_exact(row_elems).enumerate() {
        let dst = &mut out[n * row_elems..(n + 1) * row_elems];
        for channel in 0..input_channels {
            for tap in 0..taps {
                let to = (channel / 32 * taps + tap) * 32 + channel % 32;
                dst[to] = src[channel * taps + tap];
            }
        }
    }
    out[scale_off..scale_off + scale_bytes].copy_from_slice(s_raw);
    Ok(out)
}

fn block_conv_weights_ada_fp8_streaming(
    name: &str,
    dtype: WeightDType,
    raw: &[u8],
    input_channels: usize,
    taps: usize,
) -> Result<Vec<u8>> {
    if input_channels == 0 || input_channels % 32 != 0 || taps == 0 {
        return Err(RuntimeError::Rejected(format!(
            "block_conv_ada_fp8: invalid input_channels={input_channels} taps={taps}"
        )));
    }
    let row_elems = input_channels
        .checked_mul(taps)
        .ok_or_else(|| RuntimeError::Rejected("block_conv_ada_fp8 row_elems overflow".into()))?;
    let row_bytes = source_row_bytes(dtype, row_elems).ok_or_else(|| {
        RuntimeError::Rejected(format!(
            "{name}: unsupported dtype {dtype:?} for block_conv_ada_fp8"
        ))
    })?;
    if row_bytes == 0 || raw.len() % row_bytes != 0 {
        return Err(RuntimeError::Rejected(format!(
            "{name}: block_conv_ada_fp8 byte len {} not multiple of {row_bytes}",
            raw.len()
        )));
    }
    let out_channels = raw.len() / row_bytes;
    let total_elems = out_channels
        .checked_mul(row_elems)
        .ok_or_else(|| RuntimeError::Rejected("block_conv_ada_fp8 elems overflow".into()))?;
    let scale_off = total_elems
        .checked_add(15)
        .ok_or_else(|| RuntimeError::Rejected("block_conv_ada_fp8 align overflow".into()))?
        & !15;
    let scale_bytes = out_channels
        .checked_mul(4)
        .ok_or_else(|| RuntimeError::Rejected("block_conv_ada_fp8 scales overflow".into()))?;
    let total = scale_off
        .checked_add(scale_bytes)
        .ok_or_else(|| RuntimeError::Rejected("block_conv_ada_fp8 output size overflow".into()))?;
    let mut out = vec![0u8; total];
    let mut row_buf = vec![0.0f32; row_elems];
    for (n, row_raw) in raw.chunks_exact(row_bytes).enumerate() {
        decode_slice_into_f32(dtype, row_raw, &mut row_buf);
        let amax = row_buf.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        let scale = (amax / 448.0).max(1e-12);
        let inv = 1.0 / scale;
        let dst = &mut out[n * row_elems..(n + 1) * row_elems];
        for channel in 0..input_channels {
            for tap in 0..taps {
                let v = row_buf[channel * taps + tap];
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

    fn f32_to_bf16_bytes(v: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(v.len() * 2);
        for &x in v {
            out.extend_from_slice(&f32_to_bf16_bits(x).to_le_bytes());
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

    #[test]
    fn enforces_strict_dtype_contract_and_zero_copy_raw_and_prepacked_fp8() {
        let dir = std::env::temp_dir().join(format!("plow-pw-strict-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let raw_f32 = vec![1.0f32, -2.0, 3.5, 4.25];
        let bf16_src = vec![1.0f32, -2.5, 0.25, 4.0];
        let fp8_w0: Vec<u8> = (0..128u8).map(|i| (i & 0x3f) | 0x20).collect();
        let fp8_s0 = vec![0.125f32];
        let fp8_w1: Vec<u8> = (0..128u8).map(|i| ((i + 7) & 0x3f) | 0x10).collect();
        let fp8_s1 = vec![0.5f32];
        let conv_fp8_w: Vec<u8> = (0..(2 * 32 * 3) as u8).collect();
        let conv_fp8_s = vec![0.25f32, 0.75f32];

        write_safetensors(
            &dir.join("model.safetensors"),
            &[
                ("raw.f32", "F32", vec![4], f32_to_le_bytes(&raw_f32)),
                ("bf16.w", "BF16", vec![4], f32_to_bf16_bytes(&bf16_src)),
                ("q.w", "F8_E4M3", vec![1, 128], fp8_w0.clone()),
                ("q.scale", "F32", vec![1], f32_to_le_bytes(&fp8_s0)),
                ("k.w", "F8_E4M3", vec![1, 128], fp8_w1.clone()),
                ("k.scale", "F32", vec![1], f32_to_le_bytes(&fp8_s1)),
                ("conv.w", "F8_E4M3", vec![2, 32, 3], conv_fp8_w.clone()),
                ("conv.scale", "F32", vec![2], f32_to_le_bytes(&conv_fp8_s)),
            ],
        );

        let pw = PacketWeights {
            version: plow_asset::packet_weights::VERSION,
            gguf_file: None,
            bindings: vec![
                WeightBinding {
                    tensor: "raw.f32".into(),
                    sources: vec![WeightSource::new("raw.f32", WeightDType::F32)],
                    transform: WeightTransform::Raw,
                },
                WeightBinding {
                    tensor: "widened.f32".into(),
                    sources: vec![WeightSource::new("bf16.w", WeightDType::Bf16)],
                    transform: WeightTransform::WidenBf16ToF32,
                },
                WeightBinding {
                    tensor: "qk#fp8".into(),
                    sources: vec![
                        WeightSource::new("q.w", WeightDType::F8E4M3),
                        WeightSource::new("q.scale", WeightDType::F32),
                        WeightSource::new("k.w", WeightDType::F8E4M3),
                        WeightSource::new("k.scale", WeightDType::F32),
                    ],
                    transform: WeightTransform::RowFp8Prepacked {
                        n: 2,
                        k: 128,
                        row_offset: 0,
                        transpose_inner: None,
                    },
                },
                WeightBinding {
                    tensor: "conv#fp8".into(),
                    sources: vec![
                        WeightSource::new("conv.w", WeightDType::F8E4M3),
                        WeightSource::new("conv.scale", WeightDType::F32),
                    ],
                    transform: WeightTransform::BlockConvAdaFp8Prepacked {
                        input_channels: 32,
                        taps: 3,
                    },
                },
            ],
        };

        assert!(missing_bindings(&dir, &pw).unwrap().is_empty());

        let loader = PacketWeightLoader::open(&dir, &pw).unwrap();

        // Raw must borrow straight from mmap without copying/allocating.
        let raw_cow = loader.materialize(&pw.bindings[0], 16).unwrap();
        assert!(matches!(raw_cow, Cow::Borrowed(_)));
        assert_eq!(raw_cow.as_ref(), f32_to_le_bytes(&raw_f32).as_slice());

        // WidenBf16ToF32 is exact lossless.
        let widened = loader.materialize(&pw.bindings[1], 16).unwrap();
        assert_eq!(widened.as_ref(), f32_to_le_bytes(&bf16_src).as_slice());

        // Prepacked RowFp8 copies bytes & scales verbatim with zero quantization.
        let qk = loader.materialize(&pw.bindings[2], 256 + 8).unwrap();
        assert_eq!(&qk[0..128], fp8_w0.as_slice());
        assert_eq!(&qk[128..256], fp8_w1.as_slice());
        assert_eq!(&qk[256..260], f32_to_le_bytes(&fp8_s0).as_slice());
        assert_eq!(&qk[260..264], f32_to_le_bytes(&fp8_s1).as_slice());

        // Prepacked BlockConvAdaFp8 permutes bytes & appends scales with zero quantization.
        let conv = loader.materialize(&pw.bindings[3], 192 + 8).unwrap();
        assert_eq!(conv[0], conv_fp8_w[0]);
        assert_eq!(conv[1], conv_fp8_w[3]); // channel=1, tap=0 -> index 1
        assert_eq!(&conv[192..200], f32_to_le_bytes(&conv_fp8_s).as_slice());

        // Parallel batch API delivers every tensor in index order.
        let items: Vec<(&WeightBinding, usize)> = vec![
            (&pw.bindings[0], 16),
            (&pw.bindings[1], 16),
            (&pw.bindings[2], 264),
            (&pw.bindings[3], 200),
        ];
        let mut seen = Vec::new();
        loader
            .for_each_materialized(&items, |idx, bytes| {
                seen.push((idx, bytes.len()));
                Ok(())
            })
            .unwrap();
        assert_eq!(seen, vec![(0, 16), (1, 16), (2, 264), (3, 200)]);

        // Strict dtype contract rejection: claiming `bf16.w` is F32 must fail closed in BOTH
        // header-only `missing_bindings` and `materialize`.
        let wrong_dtype = PacketWeights {
            version: plow_asset::packet_weights::VERSION,
            gguf_file: None,
            bindings: vec![WeightBinding {
                tensor: "bad".into(),
                sources: vec![WeightSource::new("bf16.w", WeightDType::F32)],
                transform: WeightTransform::Raw,
            }],
        };
        assert!(missing_bindings(&dir, &wrong_dtype).is_err());
        assert!(loader.materialize(&wrong_dtype.bindings[0], 8).is_err());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn materializes_streaming_fp8_bn_fold_block_conv_q8_planar_and_symlink() {
        let dir = std::env::temp_dir().join(format!("plow-pw-stream-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let row0: Vec<f32> = (0..128).map(|i| (i as f32 - 64.0) * 0.05).collect();
        let row1: Vec<f32> = (0..128).map(|i| (i as f32 - 32.0) * 0.02).collect();
        let mut mat = Vec::new();
        mat.extend_from_slice(&row0);
        mat.extend_from_slice(&row1);

        let dw_w = vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
        let dw_b = vec![0.5f32, -0.5];
        let bn_w = vec![2.0f32, 0.5];
        let bn_b = vec![0.1f32, 0.2];
        let bn_mean = vec![0.25f32, -0.25];
        let bn_var = vec![4.0f32, 9.0];
        let conv_bf16_vals: Vec<f32> = (0..(2 * 16 * 3)).map(|i| (i as f32) * 0.25).collect();
        let conv_fp8_vals: Vec<f32> = (0..(2 * 32 * 3)).map(|i| (i as f32 - 96.0) * 0.1).collect();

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
                (
                    "conv.bf16",
                    "BF16",
                    vec![2, 16, 3],
                    f32_to_bf16_bytes(&conv_bf16_vals),
                ),
                (
                    "conv.fp8",
                    "F32",
                    vec![2, 32, 3],
                    f32_to_le_bytes(&conv_fp8_vals),
                ),
            ],
        );

        let pw = PacketWeights {
            version: plow_asset::packet_weights::VERSION,
            gguf_file: None,
            bindings: vec![
                WeightBinding {
                    tensor: "w0#fp8_row1".into(),
                    sources: vec![WeightSource::new("w0", WeightDType::F32)],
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
                        WeightSource::new("dw.w", WeightDType::F32),
                        WeightSource::new("dw.b", WeightDType::F32),
                        WeightSource::new("bn.w", WeightDType::F32),
                        WeightSource::new("bn.b", WeightDType::F32),
                        WeightSource::new("bn.m", WeightDType::F32),
                        WeightSource::new("bn.v", WeightDType::F32),
                    ],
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
                        WeightSource::new("dw.w", WeightDType::F32),
                        WeightSource::new("dw.b", WeightDType::F32),
                        WeightSource::new("bn.w", WeightDType::F32),
                        WeightSource::new("bn.b", WeightDType::F32),
                        WeightSource::new("bn.m", WeightDType::F32),
                        WeightSource::new("bn.v", WeightDType::F32),
                    ],
                    transform: WeightTransform::BatchNormFoldDw1d {
                        c: 2,
                        k: 3,
                        eps_bits: 0.0f64.to_bits(),
                        has_dw_bias: true,
                        transpose_kc: true,
                        output: BatchNormFoldOutput::Bias,
                    },
                },
                WeightBinding {
                    tensor: "conv.bf16.blocked".into(),
                    sources: vec![WeightSource::new("conv.bf16", WeightDType::Bf16)],
                    transform: WeightTransform::BlockConvBf16 {
                        input_channels: 16,
                        taps: 3,
                    },
                },
                WeightBinding {
                    tensor: "conv.fp8.blocked".into(),
                    sources: vec![WeightSource::new("conv.fp8", WeightDType::F32)],
                    transform: WeightTransform::BlockConvAdaFp8 {
                        input_channels: 32,
                        taps: 3,
                    },
                },
                WeightBinding {
                    tensor: "cast.f16".into(),
                    sources: vec![WeightSource::new("bn.w", WeightDType::F32)],
                    transform: WeightTransform::F16,
                },
            ],
        };

        let loader = PacketWeightLoader::open(&dir, &pw).unwrap();
        let fp8 = loader.materialize(&pw.bindings[0], 128 + 4).unwrap();
        let rmax = row1.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        assert_eq!(&fp8[128..132], (rmax / 448.0).to_le_bytes().as_slice());

        let fw = loader.materialize(&pw.bindings[1], 6 * 4).unwrap();
        let fw_vals: Vec<f32> = fw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        assert!((fw_vals[0] - 1.0).abs() < 1e-6);
        assert!((fw_vals[1] - 4.0 / 6.0).abs() < 1e-6);

        let fb = loader.materialize(&pw.bindings[2], 2 * 4).unwrap();
        let fb_vals: Vec<f32> = fb
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        assert!((fb_vals[0] - 0.35).abs() < 1e-6);

        let blocked_bf16 = loader.materialize(&pw.bindings[3], 192).unwrap();
        assert_eq!(blocked_bf16.len(), 192);

        let blocked_fp8 = loader.materialize(&pw.bindings[4], 200).unwrap();
        assert_eq!(blocked_fp8.len(), 200);

        let cast_f16 = loader.materialize(&pw.bindings[5], 4).unwrap();
        assert_eq!(cast_f16.as_ref(), f32_to_f16_bytes(&bn_w).as_slice());

        // Q8_0 -> planar repack check
        let mut q8_raw = Vec::new();
        for row in 0..2u8 {
            for blk in 0..2u8 {
                let scale = f32_to_f16_bits(1.0 + f32::from(row * 2 + blk));
                q8_raw.extend_from_slice(&scale.to_le_bytes());
                for q in 0..32u8 {
                    q8_raw.push(row.wrapping_mul(64).wrapping_add(blk * 32 + q));
                }
            }
        }
        let planar = repack_q8_0_slices_to_planar(&[&q8_raw], 2, 64).unwrap();
        assert_eq!(planar.len(), 136);
        assert_eq!(&planar[0..32], &q8_raw[2..34]);
        assert_eq!(&planar[128..130], &q8_raw[0..2]);

        // Overflow checks
        assert!(repack_q8_0_slices_to_planar(&[&[]], usize::MAX, 32).is_err());
        assert!(block_conv_weights_bf16(&[], usize::MAX & !15, 3).is_err());
        assert!(block_conv_weights_ada_fp8_streaming(
            "x",
            WeightDType::F32,
            &[],
            usize::MAX & !31,
            3
        )
        .is_err());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn resolves_symlinked_single_file_and_explicit_bundle_checkpoint() {
        let root = std::env::temp_dir().join(format!("plow-pw-resolve-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let ckpt_dir = root.join("ckpt");
        let bundle_dir = root.join("bundle");
        let explicit_dir = root.join("explicit");
        std::fs::create_dir_all(&ckpt_dir).unwrap();
        std::fs::create_dir_all(&bundle_dir).unwrap();
        std::fs::create_dir_all(&explicit_dir).unwrap();

        let st_file = ckpt_dir.join("model.safetensors");
        write_safetensors(&st_file, &[("w", "F32", vec![1], f32_to_le_bytes(&[1.0]))]);

        let link = bundle_dir.join("checkpoint");
        std::os::unix::fs::symlink(&st_file, &link).unwrap();
        let pw = PacketWeights {
            version: plow_asset::packet_weights::VERSION,
            gguf_file: None,
            bindings: vec![WeightBinding {
                tensor: "w".into(),
                sources: vec![WeightSource::new("w", WeightDType::F32)],
                transform: WeightTransform::Raw,
            }],
        };
        let pkt = bundle_dir.join("model.pkt");
        let resolved = resolve_checkpoint_path(&pkt, None, &pw).unwrap();
        assert_eq!(resolved, link);
        let loader = PacketWeightLoader::open(&resolved, &pw).unwrap();
        assert_eq!(
            loader.materialize(&pw.bindings[0], 4).unwrap().as_ref(),
            f32_to_le_bytes(&[1.0]).as_slice()
        );
        assert!(missing_bindings(&resolved, &pw).unwrap().is_empty());

        crate::asset::serve::set_checkpoint(&bundle_dir, &explicit_dir).unwrap();
        let explicit_resolved = resolve_checkpoint_path(&pkt, None, &pw).unwrap();
        crate::asset::serve::clear_checkpoint(&bundle_dir);
        assert_eq!(explicit_resolved, explicit_dir);

        let _ = std::fs::remove_dir_all(&root);
    }
}
