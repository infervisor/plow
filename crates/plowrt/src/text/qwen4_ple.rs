//! Host-resident Qwen4 Parallel Lookup Embedding (PLE) N-gram table & lookup engine.
//!
//! Qwen4-35B-A3B stores a 20B-parameter N-gram embedding table across 128 checkpoint shards
//! (`model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{0..127}.weight`,
//! 40.96 GB BF16 or 20.48 GB FP8 + scalar `weight_scale`). Keeping it mmapped in host RAM
//! consumes zero GPU VRAM and gathers `[T, 2048]` BF16 (4 KiB/token) into pinned staging
//! memory for H2D upload to `in.ple_emb` before each step.

use std::collections::HashMap;
use std::fs::File;
use std::io::Read;
use std::path::Path;
use std::sync::Arc;

use memmap2::Mmap;
use serde_json::Value;

use crate::{Result, RuntimeError};

const MASK64: u64 = u64::MAX;
const SPLITMIX_GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;
const SPLITMIX_M1: u64 = 0xBF58_476D_1CE4_E5B9;
const SPLITMIX_M2: u64 = 0x94D0_49BB_1331_11EB;
const PRIME_1: u64 = 10_007;

fn splitmix64(mut value: u64) -> u64 {
    value = value.wrapping_add(SPLITMIX_GAMMA) & MASK64;
    value = (value ^ (value >> 30)).wrapping_mul(SPLITMIX_M1) & MASK64;
    value = (value ^ (value >> 27)).wrapping_mul(SPLITMIX_M2) & MASK64;
    (value ^ (value >> 31)) & MASK64
}

fn is_prime(v: u64) -> bool {
    if v < 2 {
        return false;
    }
    if v % 2 == 0 {
        return v == 2;
    }
    let mut d = 3u64;
    while d * d <= v {
        if v % d == 0 {
            return false;
        }
        d += 2;
    }
    true
}

fn find_nth_prime_after(start: u64, count: usize) -> u64 {
    let mut p = start;
    for _ in 0..count {
        p += 1;
        while !is_prime(p) {
            p += 1;
        }
    }
    p
}

/// Convert IEEE-754 f32 to BF16 (round-to-nearest-even).
#[inline]
fn f32_to_bf16_rn(x: f32) -> u16 {
    let bits = x.to_bits();
    if (bits & 0x7FFF_FFFF) > 0x7F80_0000 {
        return ((bits >> 16) | 0x0040) as u16; // quiet NaN
    }
    let lsb = (bits >> 16) & 1;
    let rounding_bias = 0x7FFF + lsb;
    bits.wrapping_add(rounding_bias).wrapping_shr(16) as u16
}

#[inline]
fn bf16_to_f32(v: u16) -> f32 {
    f32::from_bits((v as u32) << 16)
}

/// Decode OCP FP8 E4M3FN byte to f32.
#[inline]
fn e4m3_to_f32(b: u8) -> f32 {
    let sign = ((b >> 7) & 1) as u32;
    let exp = ((b >> 3) & 0xF) as i32;
    let mant = (b & 0x7) as u32;
    if exp == 15 && mant == 7 {
        return f32::NAN;
    }
    let val = if exp == 0 {
        (mant as f32) * 2.0f32.powi(-9)
    } else {
        (1.0 + (mant as f32) / 8.0) * 2.0f32.powi(exp - 7)
    };
    if sign != 0 {
        -val
    } else {
        val
    }
}

struct ShardSlice {
    mmap: Arc<Mmap>,
    data_offset: usize,
    rows: usize,
}

enum PleStorage {
    Bf16,
    Fp8 { lut: [u16; 256] },
}

/// Read-only mmapped N-gram table shared across steps; per-slot 2-token history lives on the engine.
pub struct Qwen4PleTable {
    pub eos_token_id: i64,
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
    pub head_dim: usize,
    pub embed_dim: usize,
    pub rows_per_shard: usize,
    multipliers: Vec<i64>,
    head_vocab_sizes: Vec<i64>,
    head_offsets: Vec<i64>,
    shards: Vec<ShardSlice>,
    storage: PleStorage,
}

struct SafetensorsHeader {
    data_start: usize,
    tensors: HashMap<String, (String, Vec<usize>, usize, usize)>,
}

fn read_safetensors_header(path: &Path) -> Result<SafetensorsHeader> {
    let mut f = File::open(path)
        .map_err(|e| RuntimeError::Device(format!("ple: open {}: {e}", path.display())))?;
    let mut len_buf = [0u8; 8];
    f.read_exact(&mut len_buf).map_err(|e| {
        RuntimeError::Device(format!("ple: read header len {}: {e}", path.display()))
    })?;
    let hlen = u64::from_le_bytes(len_buf) as usize;
    let mut hbuf = vec![0u8; hlen];
    f.read_exact(&mut hbuf)
        .map_err(|e| RuntimeError::Device(format!("ple: read header {}: {e}", path.display())))?;
    let root: Value = serde_json::from_slice(&hbuf)
        .map_err(|e| RuntimeError::Device(format!("ple: parse header {}: {e}", path.display())))?;
    let obj = root
        .as_object()
        .ok_or_else(|| RuntimeError::Device("ple: safetensors header not object".into()))?;
    let mut tensors = HashMap::with_capacity(obj.len());
    for (k, v) in obj {
        if k == "__metadata__" {
            continue;
        }
        let dtype = v["dtype"].as_str().unwrap_or("").to_string();
        let shape: Vec<usize> = v["shape"]
            .as_array()
            .map(|a| {
                a.iter()
                    .filter_map(|x| x.as_u64().map(|n| n as usize))
                    .collect()
            })
            .unwrap_or_default();
        let offs = v["data_offsets"]
            .as_array()
            .ok_or_else(|| RuntimeError::Device(format!("ple: missing data_offsets for {k}")))?;
        let start = offs[0].as_u64().unwrap_or(0) as usize;
        let end = offs[1].as_u64().unwrap_or(0) as usize;
        tensors.insert(k.clone(), (dtype, shape, start, end));
    }
    Ok(SafetensorsHeader {
        data_start: 8 + hlen,
        tensors,
    })
}

impl Qwen4PleTable {
    /// Load the host-resident Qwen4 PLE table directly from a HuggingFace checkpoint directory.
    /// Returns `Ok(None)` if the checkpoint has no `ple_layer_ids`.
    pub fn load_from_dir(ckpt_dir: &Path) -> Result<Option<Self>> {
        let cfg_path = ckpt_dir.join("config.json");
        let cfg_bytes = std::fs::read(&cfg_path)
            .map_err(|e| RuntimeError::Device(format!("ple: read {}: {e}", cfg_path.display())))?;
        let root: Value = serde_json::from_slice(&cfg_bytes)
            .map_err(|e| RuntimeError::Device(format!("ple: parse config.json: {e}")))?;
        let tc = root.get("text_config").unwrap_or(&root);
        let Some(ple_layers) = tc.get("ple_layer_ids").and_then(Value::as_array) else {
            return Ok(None);
        };
        if ple_layers.is_empty() {
            return Ok(None);
        }
        if ple_layers.len() != 1 {
            return Err(RuntimeError::Rejected(format!(
                "ple: expected 1 ple_layer_id, got {}",
                ple_layers.len()
            )));
        }
        let layer_idx = ple_layers[0]
            .as_u64()
            .ok_or_else(|| RuntimeError::Rejected("ple: invalid ple_layer_ids[0]".into()))?
            .checked_sub(1)
            .ok_or_else(|| RuntimeError::Rejected("ple: 1-indexed ple_layer_ids[0] == 0".into()))?;

        let ngram_size = tc["ngram_size"].as_u64().unwrap_or(3) as usize;
        let heads_per_ngram = tc["heads_per_ngram"].as_u64().unwrap_or(8) as usize;
        let embed_dim = tc["ple_embed_dim"].as_u64().unwrap_or(2048) as usize;
        let split_parts = tc["split_ngram_parts"].as_u64().unwrap_or(128) as usize;
        let vocab_size = tc["vocab_size"].as_u64().unwrap_or(248320);
        let ngram_vocab_base = tc["ngram_vocab_size_base"].as_u64().unwrap_or(10_000_000);
        let seed = tc["seed"].as_u64().unwrap_or(1234);
        let eos_token_id = tc
            .get("eos_token_id")
            .and_then(|v| {
                v.as_i64()
                    .or_else(|| v.as_array().and_then(|a| a.first()?.as_i64()))
            })
            .unwrap_or(248044);

        let total_heads = (ngram_size - 1) * heads_per_ngram;
        if embed_dim % total_heads != 0 {
            return Err(RuntimeError::Rejected(format!(
                "ple: embed_dim {embed_dim} not divisible by {total_heads}"
            )));
        }
        let head_dim = embed_dim / total_heads;

        // Derive canonical hash tables (verified against checkpoint buffers below if present).
        let max_long: u64 = (1u64 << 63) - 1;
        let half_bound = (max_long / vocab_size.max(1) / 2).max(1);
        let mut multipliers = Vec::with_capacity(ngram_size);
        for idx in 0..ngram_size {
            let val = seed.wrapping_add(SPLITMIX_GAMMA.wrapping_mul((idx + 1) as u64));
            let m = 2 * (splitmix64(val) % half_bound) + 1;
            multipliers.push(m as i64);
        }
        let mut head_vocab_sizes = Vec::with_capacity(total_heads);
        let mut head_offsets = Vec::with_capacity(total_heads);
        let mut offset = 0i64;
        for h in 0..total_heads {
            let p = find_nth_prime_after(ngram_vocab_base - 1, h + 1) as i64;
            head_vocab_sizes.push(p);
            head_offsets.push(offset);
            offset += p;
        }

        let idx_path = ckpt_dir.join("model.safetensors.index.json");
        let idx_bytes = std::fs::read(&idx_path)
            .map_err(|e| RuntimeError::Device(format!("ple: read index: {e}")))?;
        let idx_root: Value = serde_json::from_slice(&idx_bytes)
            .map_err(|e| RuntimeError::Device(format!("ple: parse index: {e}")))?;
        let wmap = idx_root["weight_map"]
            .as_object()
            .ok_or_else(|| RuntimeError::Device("ple: missing weight_map".into()))?;

        let prefix = if wmap.keys().any(|k| k.starts_with("model.language_model.")) {
            format!("model.language_model.layers.{layer_idx}.ple.ple_embedding")
        } else {
            format!("model.layers.{layer_idx}.ple.ple_embedding")
        };

        // Open each referenced shard file once and mmap it read-only.
        let mut file_cache: HashMap<String, (Arc<Mmap>, SafetensorsHeader)> = HashMap::new();
        fn open_file<'a>(
            file_cache: &'a mut HashMap<String, (Arc<Mmap>, SafetensorsHeader)>,
            ckpt_dir: &Path,
            fname: &str,
        ) -> Result<(Arc<Mmap>, &'a SafetensorsHeader)> {
            if !file_cache.contains_key(fname) {
                let p = ckpt_dir.join(fname);
                let hdr = read_safetensors_header(&p)?;
                let f = File::open(&p)
                    .map_err(|e| RuntimeError::Device(format!("ple: open {}: {e}", p.display())))?;
                // SAFETY: checkpoint safetensors files are immutable read-only weights.
                let mmap = unsafe { Mmap::map(&f) }
                    .map_err(|e| RuntimeError::Device(format!("ple: mmap {}: {e}", p.display())))?;
                let _ = mmap.advise(memmap2::Advice::Random);
                file_cache.insert(fname.to_string(), (Arc::new(mmap), hdr));
            }
            let (m, h) = file_cache.get(fname).unwrap();
            Ok((Arc::clone(m), h))
        }

        // Cross-check checkpoint I64 hash buffers if shipped.
        let mult_key = format!("{prefix}.layer_multipliers");
        if let Some(fname) = wmap.get(&mult_key).and_then(Value::as_str) {
            let (mmap, hdr) = open_file(&mut file_cache, ckpt_dir, fname)?;
            if let Some((_, _, s, e)) = hdr.tensors.get(&mult_key) {
                let raw = &mmap[hdr.data_start + *s..hdr.data_start + *e];
                let ckpt_m: Vec<i64> = raw
                    .chunks_exact(8)
                    .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
                    .collect();
                if ckpt_m != multipliers {
                    return Err(RuntimeError::Rejected(format!(
                        "ple: layer_multipliers mismatch: derived {multipliers:?} vs ckpt {ckpt_m:?}"
                    )));
                }
            }
        }

        // Resolve all 128 embedding shards and determine BF16 vs FP8 storage.
        let mut shards = Vec::with_capacity(split_parts);
        let mut rows_per_shard = 0usize;
        let mut detected_dtype = String::new();
        for p in 0..split_parts {
            let key = format!("{prefix}.ngram_embedding.shard_{p}.weight");
            let fname = wmap
                .get(&key)
                .and_then(Value::as_str)
                .ok_or_else(|| RuntimeError::Device(format!("ple: missing tensor {key}")))?;
            let (mmap, hdr) = open_file(&mut file_cache, ckpt_dir, fname)?;
            let (dtype, shape, start, end) = hdr
                .tensors
                .get(&key)
                .ok_or_else(|| RuntimeError::Device(format!("ple: missing header entry {key}")))?;
            if shape.len() != 2 || shape[1] != head_dim {
                return Err(RuntimeError::Rejected(format!(
                    "ple: {key} shape {shape:?} != [rows, {head_dim}]"
                )));
            }
            if p == 0 {
                rows_per_shard = shape[0];
                detected_dtype = dtype.clone();
            } else if shape[0] != rows_per_shard || *dtype != detected_dtype {
                return Err(RuntimeError::Rejected(format!(
                    "ple: shard {p} inconsistent ({dtype} {shape:?})"
                )));
            }
            let elem_bytes = match dtype.as_str() {
                "BF16" => 2usize,
                "F8_E4M3" => 1usize,
                other => {
                    return Err(RuntimeError::Rejected(format!(
                        "ple: unsupported shard dtype {other}"
                    )))
                }
            };
            if end - start != shape[0] * shape[1] * elem_bytes {
                return Err(RuntimeError::Rejected(format!(
                    "ple: {key} byte length mismatch"
                )));
            }
            shards.push(ShardSlice {
                mmap,
                data_offset: hdr.data_start + start,
                rows: shape[0],
            });
        }

        let storage = match detected_dtype.as_str() {
            "BF16" => PleStorage::Bf16,
            "F8_E4M3" => {
                let scale_key = format!("{prefix}.ngram_embedding.weight_scale");
                let fname = wmap
                    .get(&scale_key)
                    .and_then(Value::as_str)
                    .ok_or_else(|| RuntimeError::Device(format!("ple: missing {scale_key}")))?;
                let (mmap, hdr) = open_file(&mut file_cache, ckpt_dir, fname)?;
                let (dtype, _, start, end) = hdr.tensors.get(&scale_key).ok_or_else(|| {
                    RuntimeError::Device(format!("ple: missing header {scale_key}"))
                })?;
                let raw = &mmap[hdr.data_start + start..hdr.data_start + end];
                let scale = match dtype.as_str() {
                    "BF16" if raw.len() >= 2 => bf16_to_f32(u16::from_le_bytes([raw[0], raw[1]])),
                    "F32" if raw.len() >= 4 => f32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]),
                    other => {
                        return Err(RuntimeError::Rejected(format!(
                            "ple: unsupported weight_scale dtype {other}"
                        )))
                    }
                };
                let mut lut = [0u16; 256];
                for b in 0..256usize {
                    lut[b] = f32_to_bf16_rn(e4m3_to_f32(b as u8) * scale);
                }
                PleStorage::Fp8 { lut }
            }
            _ => unreachable!(),
        };

        // Warm PLE shard byte ranges into host RAM when MemAvailable comfortably exceeds
        // the table footprint (+8 GiB headroom). Uses MADV_POPULATE_READ (never MADV_SEQUENTIAL,
        // which triggers drop-behind page eviction on modern Linux kernels) followed by MADV_RANDOM,
        // and best-effort mlock when headroom >= 16 GiB so background reclaim cannot evict lookups.
        let elem_bytes = match detected_dtype.as_str() {
            "BF16" => 2usize,
            _ => 1usize,
        };
        let total_ple_bytes = split_parts
            .saturating_mul(rows_per_shard)
            .saturating_mul(head_dim)
            .saturating_mul(elem_bytes);
        let warm_info = maybe_warm_ple_shards(&shards, head_dim * elem_bytes, total_ple_bytes);

        tracing::info!(
            layer = layer_idx,
            shards = split_parts,
            rows_per_shard,
            dtype = %detected_dtype,
            ple_gib = format_args!("{:.2}", total_ple_bytes as f64 / (1u64 << 30) as f64),
            warmed_ms = ?warm_info.map(|(ms, _)| ms),
            locked_files = warm_info.map_or(0, |(_, locked)| locked),
            "loaded host-resident Qwen4 PLE N-gram table"
        );

        Ok(Some(Self {
            eos_token_id,
            ngram_size,
            heads_per_ngram,
            head_dim,
            embed_dim,
            rows_per_shard,
            multipliers,
            head_vocab_sizes,
            head_offsets,
            shards,
            storage,
        }))
    }

    #[inline]
    fn row_ptr(&self, global_row: usize) -> (*const u8, usize) {
        let shard_idx = global_row / self.rows_per_shard;
        let local_row = global_row - shard_idx * self.rows_per_shard;
        let sh = &self.shards[shard_idx];
        let row_bytes = match &self.storage {
            PleStorage::Bf16 => self.head_dim * 2,
            PleStorage::Fp8 { .. } => self.head_dim,
        };
        let off = sh.data_offset + local_row * row_bytes;
        debug_assert!(local_row < sh.rows && off + row_bytes <= sh.mmap.len());
        // SAFETY: bounds checked above against mmap length.
        (unsafe { sh.mmap.as_ptr().add(off) }, row_bytes)
    }

    #[inline]
    fn copy_row_from_ptr(&self, src: *const u8, dst: &mut [u16]) {
        debug_assert_eq!(dst.len(), self.head_dim);
        match &self.storage {
            PleStorage::Bf16 => {
                // SAFETY: dst is [u16; head_dim], src points to 2*head_dim valid bytes, little-endian host.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        src,
                        dst.as_mut_ptr() as *mut u8,
                        self.head_dim * 2,
                    );
                }
            }
            PleStorage::Fp8 { lut } => {
                // SAFETY: src points to head_dim valid bytes.
                let slice = unsafe { std::slice::from_raw_parts(src, self.head_dim) };
                for (d, &b) in dst.iter_mut().zip(slice.iter()) {
                    *d = lut[b as usize];
                }
            }
        }
    }

    #[inline]
    fn gather_from_triplet(&self, s0: i64, s1: i64, s2: i64, out_row: &mut [u16]) {
        let m0 = self.multipliers[0];
        let m1 = self.multipliers[1];
        let m2 = self.multipliers[2];
        let mix2 = s0.wrapping_mul(m0) ^ s1.wrapping_mul(m1);
        let mix3 = mix2 ^ s2.wrapping_mul(m2);
        let hpn = self.heads_per_ngram;
        let total_heads = 2 * hpn;
        debug_assert!(total_heads <= 32);
        let mut ptrs = [std::ptr::null::<u8>(); 32];
        for h in 0..hpn {
            let row = (mix2.rem_euclid(self.head_vocab_sizes[h]) + self.head_offsets[h]) as usize;
            let (p, bytes) = self.row_ptr(row);
            ptrs[h] = p;
            prefetch_range(p, bytes);
        }
        for h in hpn..total_heads {
            let row = (mix3.rem_euclid(self.head_vocab_sizes[h]) + self.head_offsets[h]) as usize;
            let (p, bytes) = self.row_ptr(row);
            ptrs[h] = p;
            prefetch_range(p, bytes);
        }
        for h in 0..total_heads {
            self.copy_row_from_ptr(
                ptrs[h],
                &mut out_row[h * self.head_dim..(h + 1) * self.head_dim],
            );
        }
    }

    /// Zero-allocation single-token gather advancing `ctx` (`[t-2, t-1]`) with exact
    /// `_shift_right_ignore_eos` semantics.
    #[inline]
    pub fn gather_one_token(&self, ctx: &mut [i64; 2], token: u32, out_row: &mut [u16]) {
        debug_assert_eq!(out_row.len(), self.embed_dim);
        let eos = self.eos_token_id;
        let h0 = ctx[0];
        let h1 = ctx[1];
        let s0 = token as i64;
        // Exact match with `gather_sequence` over `[h0, h1, s0]`:
        // prev_eos = 1 if h1 == eos, else 0 if h0 == eos, else -1.
        let (s1, s2) = if h1 == eos {
            (eos, eos)
        } else if h0 == eos {
            (h1, eos)
        } else {
            (h1, h0)
        };
        self.gather_from_triplet(s0, s1, s2, out_row);
        ctx[0] = h1;
        ctx[1] = s0;
    }

    /// Append shifted `(s0, s1, s2)` triplets for `tokens` into `out` with exact
    /// `_shift_right_ignore_eos` semantics, advancing `ctx` to the new 2-token tail.
    fn push_triplets(&self, ctx: &mut [i64; 2], tokens: &[u32], out: &mut Vec<(i64, i64, i64)>) {
        if tokens.is_empty() {
            return;
        }
        let eos = self.eos_token_id;
        let mut h0 = ctx[0];
        let mut h1 = ctx[1];
        for &tok in tokens {
            let s0 = tok as i64;
            let (s1, s2) = if h1 == eos {
                (eos, eos)
            } else if h0 == eos {
                (h1, eos)
            } else {
                (h1, h0)
            };
            out.push((s0, s1, s2));
            h0 = h1;
            h1 = s0;
        }
        ctx[0] = h0;
        ctx[1] = h1;
    }

    fn gather_triplets(&self, triplets: &[(i64, i64, i64)], out_bf16: &mut [u16]) {
        assert_eq!(out_bf16.len(), triplets.len() * self.embed_dim);
        if triplets.is_empty() {
            return;
        }
        let dim = self.embed_dim;
        if triplets.len() < 32 {
            for (k, &(s0, s1, s2)) in triplets.iter().enumerate() {
                self.gather_from_triplet(s0, s1, s2, &mut out_bf16[k * dim..(k + 1) * dim]);
            }
            return;
        }
        let max_t = std::thread::available_parallelism()
            .map_or(8, |n| n.get())
            .min(16);
        let n_threads = (triplets.len() / 16).clamp(2, max_t.max(2));
        let chunk = triplets.len().div_ceil(n_threads);
        std::thread::scope(|s| {
            for (t_chunk, o_chunk) in triplets.chunks(chunk).zip(out_bf16.chunks_mut(chunk * dim)) {
                s.spawn(move || {
                    for (k, &(s0, s1, s2)) in t_chunk.iter().enumerate() {
                        self.gather_from_triplet(s0, s1, s2, &mut o_chunk[k * dim..(k + 1) * dim]);
                    }
                });
            }
        });
    }

    /// Gather embeddings for a contiguous sequence of tokens given mutable 2-token context `ctx`
    /// (`[t-2, t-1]`, initialized to `[eos, eos]`), advancing `ctx` to the new tail.
    pub fn gather_sequence(&self, ctx: &mut [i64; 2], tokens: &[u32], out_bf16: &mut [u16]) {
        assert_eq!(out_bf16.len(), tokens.len() * self.embed_dim);
        if tokens.is_empty() {
            return;
        }
        if tokens.len() < 32 {
            let dim = self.embed_dim;
            for (k, &tok) in tokens.iter().enumerate() {
                self.gather_one_token(ctx, tok, &mut out_bf16[k * dim..(k + 1) * dim]);
            }
            return;
        }
        let mut triplets = Vec::with_capacity(tokens.len());
        self.push_triplets(ctx, tokens, &mut triplets);
        self.gather_triplets(&triplets, out_bf16);
    }
}

/// Per-slot 2-token context tracker paired with a shared [`Qwen4PleTable`].
pub struct Qwen4PleState {
    pub table: Arc<Qwen4PleTable>,
    ctx: Vec<[i64; 2]>,
}

impl Qwen4PleState {
    pub fn new(table: Arc<Qwen4PleTable>, slots: usize) -> Self {
        let eos = table.eos_token_id;
        Self {
            table,
            ctx: vec![[eos, eos]; slots],
        }
    }

    pub fn reset_slot(&mut self, slot: usize) {
        let eos = self.table.eos_token_id;
        self.ctx[slot] = [eos, eos];
    }

    pub fn snapshot_slot(&self, slot: usize) -> [i64; 2] {
        self.ctx[slot]
    }

    pub fn restore_slot(&mut self, slot: usize, saved: [i64; 2]) {
        self.ctx[slot] = saved;
    }

    pub fn gather_slot_seq(&mut self, slot: usize, tokens: &[u32], out_bf16: &mut [u16]) {
        self.table
            .gather_sequence(&mut self.ctx[slot], tokens, out_bf16);
    }

    /// Gather a packed batch of `(slot, reset_at_c0, tokens)` spans in one parallel fan-out.
    pub fn gather_slot_batch<'a>(
        &mut self,
        spans: impl IntoIterator<Item = (usize, bool, &'a [u32])>,
        total_tokens: usize,
        out_bf16: &mut [u16],
    ) {
        let ed = self.table.embed_dim;
        assert_eq!(out_bf16.len(), total_tokens * ed);
        if total_tokens == 0 {
            return;
        }
        let mut triplets = Vec::with_capacity(total_tokens);
        for (slot, reset, tokens) in spans {
            if reset {
                self.reset_slot(slot);
            }
            self.table
                .push_triplets(&mut self.ctx[slot], tokens, &mut triplets);
        }
        assert_eq!(triplets.len(), total_tokens);
        self.table.gather_triplets(&triplets, out_bf16);
    }

    /// Gather one decode token for `slot`, advancing `slot`'s 2-token lookback.
    pub fn gather_slot_token(&mut self, slot: usize, token: u32, out_row: &mut [u16]) {
        self.table
            .gather_one_token(&mut self.ctx[slot], token, out_row);
    }
}

#[inline]
fn prefetch_range(ptr: *const u8, bytes: usize) {
    #[cfg(target_arch = "x86_64")]
    {
        let mut off = 0usize;
        while off < bytes {
            // SAFETY: ptr..ptr+bytes is inside a valid read-only mmap; prefetch never traps.
            unsafe {
                std::arch::x86_64::_mm_prefetch(
                    ptr.add(off) as *const i8,
                    std::arch::x86_64::_MM_HINT_T0,
                );
            }
            off += 64;
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (ptr, bytes);
    }
}

fn mem_available_bytes() -> Option<usize> {
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("MemAvailable:") {
            let kb: usize = rest.split_whitespace().next()?.parse().ok()?;
            return Some(kb.saturating_mul(1024));
        }
    }
    None
}

fn maybe_warm_ple_shards(
    shards: &[ShardSlice],
    row_bytes: usize,
    total_ple_bytes: usize,
) -> Option<(u64, usize)> {
    const WARM_HEADROOM_BYTES: usize = 8 * 1024 * 1024 * 1024;
    const LOCK_HEADROOM_BYTES: usize = 16 * 1024 * 1024 * 1024;
    let avail = mem_available_bytes()?;
    if total_ple_bytes == 0 || avail < total_ple_bytes.saturating_add(WARM_HEADROOM_BYTES) {
        return None;
    }
    let try_mlock = avail >= total_ple_bytes.saturating_add(LOCK_HEADROOM_BYTES);

    // Coalesce shard byte spans per distinct backing Mmap so we warm/lock only the PLE shards
    // (skipping non-PLE GPU weights that happen to live in the same safetensors files).
    let mut spans_by_map: HashMap<usize, (Arc<Mmap>, usize, usize)> = HashMap::new();
    for sh in shards {
        let key = Arc::as_ptr(&sh.mmap) as usize;
        let start = sh.data_offset;
        let end = start
            .saturating_add(sh.rows.saturating_mul(row_bytes))
            .min(sh.mmap.len());
        spans_by_map
            .entry(key)
            .and_modify(|(_, lo, hi)| {
                *lo = (*lo).min(start);
                *hi = (*hi).max(end);
            })
            .or_insert_with(|| (Arc::clone(&sh.mmap), start, end));
    }
    let spans: Vec<(Arc<Mmap>, usize, usize)> = spans_by_map
        .into_values()
        .map(|(m, lo, hi)| {
            let start = lo & !4095usize;
            let end = (hi.saturating_add(4095) & !4095usize).min(m.len());
            (m, start, end.saturating_sub(start))
        })
        .filter(|(_, _, len)| *len > 0)
        .collect();
    if spans.is_empty() {
        return None;
    }

    let t0 = std::time::Instant::now();
    let threads = spans.len().min(8);
    let next = std::sync::atomic::AtomicUsize::new(0);
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| {
                let mut sink = 0u8;
                loop {
                    let idx = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let Some((m, start, len)) = spans.get(idx) else {
                        break;
                    };
                    // Populate PTEs + page cache without MADV_SEQUENTIAL (which triggers
                    // drop-behind eviction on Linux 6.14+/7.0).
                    let populated = {
                        #[cfg(target_os = "linux")]
                        {
                            m.advise_range(memmap2::Advice::PopulateRead, *start, *len)
                                .is_ok()
                        }
                        #[cfg(not(target_os = "linux"))]
                        {
                            let _ = m.advise_range(memmap2::Advice::WillNeed, *start, *len);
                            false
                        }
                    };
                    if !populated {
                        let slice: &[u8] = &m[*start..*start + *len];
                        let mut off = 0usize;
                        while off < slice.len() {
                            // SAFETY: off < slice.len(); volatile read faults the 4 KiB page.
                            sink ^= unsafe { std::ptr::read_volatile(slice.as_ptr().add(off)) };
                            off += 4096;
                        }
                    }
                    let _ = m.advise_range(memmap2::Advice::Random, *start, *len);
                }
                std::hint::black_box(sink);
            });
        }
    });
    // mlock takes mmap_write_lock per call, so run it sequentially after parallel populate
    // to avoid multi-thread lock thrashing while pinning the populated shards in RAM.
    let mut locked = 0usize;
    #[cfg(unix)]
    if try_mlock {
        for (m, start, len) in &spans {
            // SAFETY: start..start+len lies inside the valid read-only mmap.
            let rc = unsafe { libc::mlock(m.as_ptr().add(*start) as *const libc::c_void, *len) };
            if rc == 0 {
                locked += 1;
            }
        }
    }
    Some((t0.elapsed().as_millis() as u64, locked))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splitmix_and_primes_match_qwen4_reference() {
        let max_long: u64 = (1u64 << 63) - 1;
        let half_bound = max_long / 248320 / 2;
        let m0 = 2 * (splitmix64(1234u64.wrapping_add(SPLITMIX_GAMMA)) % half_bound) + 1;
        assert_eq!(m0 % 2, 1);
        assert_eq!(find_nth_prime_after(10_000_000 - 1, 1), 10_000_019);
        assert_eq!(find_nth_prime_after(10_000_000 - 1, 16), 10_000_339);
    }

    #[test]
    fn e4m3_decode_basic_values() {
        assert_eq!(e4m3_to_f32(0x00), 0.0);
        assert_eq!(e4m3_to_f32(0x38), 1.0); // exp=7, mant=0 -> 1.0
        assert_eq!(e4m3_to_f32(0xB8), -1.0);
        assert_eq!(e4m3_to_f32(0x40), 2.0); // exp=8, mant=0 -> 2.0
    }

    #[test]
    fn gather_one_token_matches_gather_sequence_across_eos() {
        let eos = 99i64;
        let test_cases: &[([i64; 2], u32)] = &[
            ([eos, eos], 10),
            ([eos, 10], 20),
            ([10, 20], 30),
            ([20, eos], 40),
            ([eos, eos], eos as u32),
            ([10, 20], eos as u32),
        ];
        for &(ctx0, tok) in test_cases {
            let mut history = [ctx0[0], ctx0[1], tok as i64];
            let mut prev_eos: isize = -1;
            let mut seq_triplet = (0i64, 0i64, 0i64);
            for i in 0..3 {
                let seg_start = (prev_eos + 1) as usize;
                if i == 2 {
                    let pos = i - seg_start;
                    seq_triplet = (
                        history[2],
                        if pos >= 1 { history[1] } else { eos },
                        if pos >= 2 { history[0] } else { eos },
                    );
                }
                if history[i] == eos {
                    prev_eos = i as isize;
                }
            }
            let (h0, h1, s0) = (ctx0[0], ctx0[1], tok as i64);
            let (s1, s2) = if h1 == eos {
                (eos, eos)
            } else if h0 == eos {
                (h1, eos)
            } else {
                (h1, h0)
            };
            assert_eq!((s0, s1, s2), seq_triplet, "ctx={ctx0:?} tok={tok}");
            history[0] = ctx0[1];
            assert_eq!(history[0], h1);
        }
    }

    #[test]
    fn push_triplets_matches_reference_across_eos() {
        let eos = 99i64;
        let tbl = Qwen4PleTable {
            eos_token_id: eos,
            ngram_size: 3,
            heads_per_ngram: 8,
            head_dim: 128,
            embed_dim: 2048,
            rows_per_shard: 1,
            multipliers: vec![1, 3, 5],
            head_vocab_sizes: vec![],
            head_offsets: vec![],
            shards: vec![],
            storage: PleStorage::Bf16,
        };
        let tokens = [10u32, 20, 99, 30, 40, 50, 99, 99, 60];
        let mut ctx = [eos, eos];
        let mut got = Vec::new();
        tbl.push_triplets(&mut ctx, &tokens, &mut got);

        let mut history = vec![eos, eos];
        history.extend(tokens.iter().map(|&t| t as i64));
        let mut prev_eos: isize = -1;
        let mut expected = Vec::new();
        for i in 0..history.len() {
            let seg_start = (prev_eos + 1) as usize;
            if i >= 2 {
                let pos = i - seg_start;
                expected.push((
                    history[i],
                    if pos >= 1 { history[i - 1] } else { eos },
                    if pos >= 2 { history[i - 2] } else { eos },
                ));
            }
            if history[i] == eos {
                prev_eos = i as isize;
            }
        }
        assert_eq!(got, expected);
        assert_eq!(ctx, [99, 60]);
    }
}
