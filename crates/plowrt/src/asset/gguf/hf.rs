//! Prepare GGUF weights and tokenizer under the Hugging Face names used by the packet.
//! Quantized GPU matrices keep their GGML blocks. Both layouts restore Llama Q/K row order.

use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use gguf_rs_lib::format::metadata::{Metadata, MetadataValue};
use plow_asset::gguf::PackedMatrix;
use serde_json::{json, Map, Value};

use super::{dequant, GgufFile, GgufTensor};
use crate::{Result, RuntimeError};

/// Bumped whenever a materialized directory would come out different for the same GGUF.
const LAYOUT: u32 = 2;
const STAMP: &str = "plow-gguf.json";

pub(super) fn reject(message: impl Into<String>) -> RuntimeError {
    RuntimeError::Rejected(message.into())
}

fn io(path: &Path) -> impl Fn(std::io::Error) -> RuntimeError + '_ {
    move |source| RuntimeError::Io {
        path: path.to_path_buf(),
        source,
    }
}

pub(super) fn int(value: &MetadataValue) -> Option<u64> {
    value
        .as_u64()
        .or_else(|| value.as_i64().and_then(|v| u64::try_from(v).ok()))
}

pub fn is_gguf(path: &Path) -> bool {
    path.extension().is_some_and(|e| e == "gguf") && path.is_file()
}

/// Where [`materialize`] puts a GGUF's checkpoint: `plow-gguf/<file stem>/` beside the file.
pub fn checkpoint_dir(gguf: &Path) -> PathBuf {
    let stem = gguf.file_stem().unwrap_or(gguf.as_os_str());
    gguf.with_file_name("plow-gguf").join(stem)
}

/// Convert `gguf` into [`checkpoint_dir`], or reuse the directory an earlier call left for the
/// same file. The directory appears only once it is complete: it is built beside its final
/// place and renamed into it.
pub fn materialize(gguf: &Path) -> Result<PathBuf> {
    materialize_weights(gguf, false)
}

pub fn materialize_weights(gguf: &Path, packed: bool) -> Result<PathBuf> {
    let dir = if packed {
        gguf.with_file_name("plow-gguf-packed")
            .join(gguf.file_stem().unwrap_or(gguf.as_os_str()))
    } else {
        checkpoint_dir(gguf)
    };
    let info = fs::metadata(gguf).map_err(io(gguf))?;
    let modified = info
        .modified()
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|d| (d.as_secs(), d.subsec_nanos()));
    let stamp = json!({"layout": LAYOUT, "bytes": info.len(), "modified": modified});
    let current = || {
        fs::read(dir.join(STAMP))
            .ok()
            .and_then(|b| serde_json::from_slice::<Value>(&b).ok())
            .is_some_and(|have| have == stamp)
            && [
                "config.json",
                "generation_config.json",
                "tokenizer.json",
                "tokenizer_config.json",
                "model.safetensors",
            ]
            .iter()
            .all(|name| dir.join(name).is_file())
    };
    if current() {
        return Ok(dir);
    }

    // plowc and multiple plowrt workers may open the same checkpoint at startup.
    let cache_parent = dir.parent().unwrap();
    fs::create_dir_all(cache_parent).map_err(io(cache_parent))?;
    let cache_lock = File::open(cache_parent).map_err(io(cache_parent))?;
    cache_lock.lock().map_err(io(cache_parent))?;
    if current() {
        return Ok(dir);
    }
    let file = GgufFile::open(gguf)?;
    let mut model = Model::read(&file)?;
    if packed {
        let mut matrices = Map::new();
        for t in &mut model.tensors {
            if plow_asset::gguf::block(t.source.dtype as u32).is_none() {
                continue;
            }
            let [rows, columns] = t.shape.as_slice() else {
                return Err(reject(format!(
                    "packed GGUF tensor {} must be a matrix",
                    t.name
                )));
            };
            let matrix = PackedMatrix {
                ggml_type: t.source.dtype as u32,
                rows: *rows as u64,
                columns: *columns as u64,
            };
            if matrix.bytes() != Some(t.source.bytes.len() as u64) {
                return Err(reject(format!(
                    "invalid GGUF block row geometry for {}",
                    t.name
                )));
            }
            matrices.insert(t.name.clone(), json!(matrix));
            t.packed = Some(matrix);
        }
        model.config["plow_gguf_matrices"] = Value::Object(matrices);
    }
    let (tokenizer, tokenizer_config) = super::tokenizer::files(file.metadata(), model.context)?;

    let mut staging = dir.clone().into_os_string();
    staging.push(format!(".tmp-{}", std::process::id()));
    let staging = PathBuf::from(staging);
    let build = || {
        let _ = fs::remove_dir_all(&staging);
        fs::create_dir_all(&staging).map_err(io(&staging))?;
        let write = |name: &str, value: &Value| {
            let path = staging.join(name);
            let bytes = serde_json::to_vec_pretty(value).expect("JSON values serialize");
            fs::write(&path, bytes).map_err(io(&path))
        };
        write("config.json", &model.config)?;
        write("generation_config.json", &model.generation)?;
        write("tokenizer.json", &tokenizer)?;
        write("tokenizer_config.json", &tokenizer_config)?;
        write_safetensors(&staging.join("model.safetensors"), &model.tensors)?;
        write(STAMP, &stamp)?;
        if dir.exists() {
            fs::remove_dir_all(&dir).map_err(io(&dir))?;
        }
        fs::rename(&staging, &dir).map_err(io(&dir))
    };
    if let Err(error) = build() {
        let _ = fs::remove_dir_all(&staging);
        return Err(error);
    }
    tracing::info!(
        gguf = %gguf.display(), checkpoint = %dir.display(), tensors = model.tensors.len(),
        "GGUF checkpoint prepared"
    );
    Ok(dir)
}

struct Tensor<'a> {
    name: String,
    source: GgufTensor<'a>,
    packed: Option<PackedMatrix>,
    /// Hugging Face shape (GGUF dimensions reversed).
    shape: Vec<usize>,
    /// Attention heads whose rotary pairs llama.cpp interleaved in this projection's rows.
    interleaved_heads: Option<usize>,
}

impl Tensor<'_> {
    fn stored_bytes(&self) -> usize {
        if self.packed.is_some() {
            self.source.bytes.len()
        } else {
            2 * self.elements()
        }
    }

    fn elements(&self) -> usize {
        self.shape.iter().product()
    }

    /// The GGUF row holding Hugging Face row `row`.
    ///
    /// llama.cpp's `llama` graph rotates adjacent pairs `(2i, 2i+1)`, Hugging Face rotates
    /// `(i, i + d/2)`; its converter reorders each head's q/k rows to match, and this undoes it.
    fn source_row(&self, row: usize) -> usize {
        let Some(heads) = self.interleaved_heads else {
            return row;
        };
        let head_dim = self.shape[0] / heads;
        let (head, at) = (row / head_dim, row % head_dim);
        let half = head_dim / 2;
        head * head_dim + 2 * (at % half) + at / half
    }
}

struct Model<'a> {
    config: Value,
    generation: Value,
    context: u64,
    tensors: Vec<Tensor<'a>>,
}

struct Keys<'a> {
    meta: &'a Metadata,
    arch: &'a str,
}

impl Keys<'_> {
    fn get(&self, key: &str) -> Option<&MetadataValue> {
        self.meta.get(&format!("{}.{key}", self.arch))
    }

    fn int(&self, key: &str) -> Result<u64> {
        self.get(key)
            .and_then(int)
            .ok_or_else(|| reject(format!("GGUF metadata {}.{key} is missing", self.arch)))
    }

    /// A float as the shortest decimal of the `f32` GGUF stores, not its `f64` widening.
    fn float(&self, key: &str) -> Result<f64> {
        match self.get(key) {
            Some(MetadataValue::F32(v)) => v.to_string().parse().ok(),
            Some(v) => v.as_f64(),
            None => None,
        }
        .ok_or_else(|| reject(format!("GGUF metadata {}.{key} is missing", self.arch)))
    }
}

impl<'a> Model<'a> {
    fn read(file: &'a GgufFile) -> Result<Self> {
        let meta = file.metadata();
        let arch = meta
            .get_string("general.architecture")
            .ok_or_else(|| reject("GGUF metadata general.architecture is missing"))?;
        if meta.get("split.count").and_then(int).is_some_and(|n| n > 1) {
            return Err(reject(
                "split GGUF models require all shards; supply a single-file model",
            ));
        }
        let keys = Keys { meta, arch };
        let (model_type, class) = match arch {
            "llama" => ("llama", "LlamaForCausalLM"),
            "qwen3" => ("qwen3", "Qwen3ForCausalLM"),
            other => {
                return Err(reject(format!(
                    "GGUF architecture {other:?} is not supported (supported: llama, qwen3)"
                )))
            }
        };

        let hidden = keys.int("embedding_length")?;
        let heads = keys.int("attention.head_count")?;
        let kv_heads = keys.int("attention.head_count_kv")?;
        let head_dim = match keys.get("attention.key_length").and_then(int) {
            Some(d) => d,
            None => hidden / heads.max(1),
        };
        if heads == 0 || kv_heads == 0 || heads % kv_heads != 0 || head_dim == 0 {
            return Err(reject(format!("invalid {arch} attention dimensions")));
        }
        for key in ["attention.value_length", "rope.dimension_count"] {
            if keys.get(key).and_then(int).is_some_and(|d| d != head_dim) {
                return Err(reject(format!(
                    "GGUF {arch}.{key} must match the attention head dimension"
                )));
            }
        }
        if keys
            .get("attention.sliding_window")
            .and_then(int)
            .is_some_and(|w| w != 0)
        {
            return Err(reject(format!(
                "GGUF sliding-window attention is unsupported for {arch}"
            )));
        }
        let scaling = keys
            .get("rope.scaling.type")
            .and_then(MetadataValue::as_str);
        if !matches!(scaling, None | Some("none" | "llama3")) {
            return Err(reject(format!(
                "unsupported GGUF {arch}.rope.scaling.type {scaling:?}"
            )));
        }
        let context = keys.int("context_length")?;
        let theta = keys.float("rope.freq_base")?;

        let mut tensors = Vec::with_capacity(file.tensor_count());
        let mut rope_factors = None;
        for source in file.tensors() {
            if source.name == "rope_freqs.weight" {
                rope_factors = Some(source.f32_values()?);
                continue;
            }
            let name = hf_name(source.name).ok_or_else(|| {
                reject(format!(
                    "GGUF tensor {:?} has no place in a {arch} checkpoint",
                    source.name
                ))
            })?;
            if dequant::block(source.dtype).is_none() {
                return Err(reject(format!(
                    "GGUF tensor {:?} is {}, which is not supported (supported: {})",
                    source.name,
                    source.dtype,
                    dequant::SUPPORTED
                )));
            }
            let shape: Vec<usize> = source
                .dimensions
                .iter()
                .rev()
                .map(|&d| usize::try_from(d).map_err(|_| reject("GGUF dimension overflows usize")))
                .collect::<Result<_>>()?;
            let interleaved_heads = match arch {
                "llama" if name.ends_with("self_attn.q_proj.weight") => Some(heads),
                "llama" if name.ends_with("self_attn.k_proj.weight") => Some(kv_heads),
                _ => None,
            }
            .map(|h| h as usize);
            if let Some(h) = interleaved_heads {
                if shape.len() != 2 || shape[0] % h != 0 || (shape[0] / h) % 2 != 0 {
                    return Err(reject(format!(
                        "GGUF tensor {:?} has {} rows, not an even width for each of {h} heads",
                        source.name, shape[0]
                    )));
                }
            }
            tensors.push(Tensor {
                name,
                source,
                packed: None,
                shape,
                interleaved_heads,
            });
        }
        if scaling == Some("llama3") && rope_factors.is_none() {
            return Err(reject("GGUF llama3 RoPE scaling needs rope_freqs.weight"));
        }
        tensors.sort_by(|a, b| a.name.cmp(&b.name));

        let embed = tensors
            .iter()
            .find(|t| t.name == "model.embed_tokens.weight")
            .ok_or_else(|| reject("GGUF has no token_embd.weight"))?;
        let token_id = |key: &str| {
            meta.get(&format!("tokenizer.ggml.{key}_token_id"))
                .and_then(int)
        };
        let (bos, eos, eot) = (token_id("bos"), token_id("eos"), token_id("eot"));
        let stops: Vec<u64> = eos
            .into_iter()
            .chain(eot.filter(|t| Some(*t) != eos))
            .collect();

        let mut config = Map::new();
        for (key, value) in [
            ("architectures", json!([class])),
            ("model_type", json!(model_type)),
            ("hidden_size", json!(hidden)),
            ("intermediate_size", json!(keys.int("feed_forward_length")?)),
            ("num_hidden_layers", json!(keys.int("block_count")?)),
            ("num_attention_heads", json!(heads)),
            ("num_key_value_heads", json!(kv_heads)),
            ("head_dim", json!(head_dim)),
            ("vocab_size", json!(embed.shape[0])),
            ("max_position_embeddings", json!(context)),
            (
                "rms_norm_eps",
                json!(keys.float("attention.layer_norm_rms_epsilon")?),
            ),
            ("rope_theta", json!(theta)),
            (
                "rope_scaling",
                rope_scaling(rope_factors.as_deref(), theta, head_dim)?,
            ),
            ("hidden_act", json!("silu")),
            (
                "tie_word_embeddings",
                json!(!tensors.iter().any(|t| t.name == "lm_head.weight")),
            ),
            ("torch_dtype", json!("bfloat16")),
            ("bos_token_id", json!(bos)),
            ("eos_token_id", json!(eos)),
        ] {
            config.insert(key.into(), value);
        }
        let generation = json!({
            "bos_token_id": bos,
            "eos_token_id": stops,
            "pad_token_id": token_id("padding"),
        });
        Ok(Model {
            config: Value::Object(config),
            generation,
            context,
            tensors,
        })
    }
}

fn hf_name(gguf: &str) -> Option<String> {
    let top = match gguf {
        "token_embd.weight" => Some("model.embed_tokens.weight"),
        "output_norm.weight" => Some("model.norm.weight"),
        "output.weight" => Some("lm_head.weight"),
        _ => None,
    };
    if let Some(name) = top {
        return Some(name.into());
    }
    let (layer, leaf) = gguf.strip_prefix("blk.")?.split_once('.')?;
    let layer: u32 = layer.parse().ok()?;
    let leaf = match leaf {
        "attn_norm.weight" => "input_layernorm.weight",
        "attn_q.weight" => "self_attn.q_proj.weight",
        "attn_k.weight" => "self_attn.k_proj.weight",
        "attn_v.weight" => "self_attn.v_proj.weight",
        "attn_output.weight" => "self_attn.o_proj.weight",
        "attn_q_norm.weight" => "self_attn.q_norm.weight",
        "attn_k_norm.weight" => "self_attn.k_norm.weight",
        "ffn_norm.weight" => "post_attention_layernorm.weight",
        "ffn_gate.weight" => "mlp.gate_proj.weight",
        "ffn_up.weight" => "mlp.up_proj.weight",
        "ffn_down.weight" => "mlp.down_proj.weight",
        _ => return None,
    };
    Some(format!("model.layers.{layer}.{leaf}"))
}

/// `rope_scaling` for the per-pair frequency factors llama.cpp's converter stores in
/// `rope_freqs.weight`.
///
/// GGUF keeps the factors, not the Llama-3 parameters they came from. The factor is recovered as
/// the largest entry and the three others are the constants every Llama-3 checkpoint ships; the
/// table those parameters produce must then reproduce the tensor, or the model is refused.
fn rope_scaling(factors: Option<&[f32]>, theta: f64, head_dim: u64) -> Result<Value> {
    let Some(factors) = factors.filter(|f| f.iter().any(|&x| x != 1.0)) else {
        return Ok(Value::Null);
    };
    let factor = f64::from(factors.iter().copied().fold(f32::MIN, f32::max));
    let (low, high, original) = (1.0f64, 4.0f64, 8192.0f64);
    let expected = |pair: usize| {
        let wavelength =
            2.0 * std::f64::consts::PI * theta.powf(2.0 * pair as f64 / head_dim as f64);
        if wavelength < original / high {
            1.0
        } else if wavelength > original / low {
            factor
        } else {
            let smooth = (original / wavelength - low) / (high - low);
            1.0 / ((1.0 - smooth) / factor + smooth)
        }
    };
    let matches = factors.len() as u64 == head_dim / 2
        && factors
            .iter()
            .enumerate()
            .all(|(pair, &have)| (expected(pair) - f64::from(have)).abs() <= 1e-4 * factor);
    if !matches {
        return Err(reject(
            "GGUF rope_freqs.weight is not Llama-3 frequency scaling with the standard \
             low_freq_factor=1, high_freq_factor=4, original_max_position_embeddings=8192",
        ));
    }
    Ok(json!({
        "rope_type": "llama3", "factor": factor, "low_freq_factor": low,
        "high_freq_factor": high, "original_max_position_embeddings": original as u64,
    }))
}

fn bf16(value: f32) -> u16 {
    let bits = value.to_bits();
    if value.is_nan() {
        return ((bits >> 16) | 0x40) as u16;
    }
    ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) as u16
}

fn convert(tensor: &Tensor, out: &mut [u8]) -> Result<()> {
    if let Some(matrix) = tensor.packed {
        let stride = matrix.row_bytes().unwrap() as usize;
        if tensor.interleaved_heads.is_none() {
            out.copy_from_slice(tensor.source.bytes);
        } else {
            for (row, dst) in out.chunks_exact_mut(stride).enumerate() {
                let offset = tensor.source_row(row) * stride;
                dst.copy_from_slice(&tensor.source.bytes[offset..offset + stride]);
            }
        }
        return Ok(());
    }
    let dtype = tensor.source.dtype;
    let (block, block_bytes) = dequant::block(dtype)
        .ok_or_else(|| reject(format!("unsupported GGUF tensor type {dtype}")))?;
    let row_width = tensor.source.dimensions.first().copied().unwrap_or(0) as usize;
    if row_width == 0 || row_width % block != 0 {
        return Err(reject(format!(
            "GGUF {} row width {row_width} is invalid for {dtype}",
            tensor.source.name
        )));
    }
    let src_stride = row_width / block * block_bytes;
    let mut values = vec![0f32; row_width.min(8192)];
    for (row, output) in out.chunks_exact_mut(2 * row_width).enumerate() {
        let offset = tensor.source_row(row) * src_stride;
        let source = &tensor.source.bytes[offset..offset + src_stride];
        let chunks = source.chunks(values.len() / block * block_bytes);
        for (input, output) in chunks.zip(output.chunks_mut(values.len() * 2)) {
            let values = &mut values[..output.len() / 2];
            dequant::dequantize(dtype, input, values)?;
            for (bytes, &value) in output.chunks_exact_mut(2).zip(values.iter()) {
                bytes.copy_from_slice(&bf16(value).to_le_bytes());
            }
        }
    }
    Ok(())
}

fn write_safetensors(path: &Path, tensors: &[Tensor]) -> Result<()> {
    let mut header = Map::new();
    header.insert("__metadata__".into(), json!({"format": "pt"}));
    let mut end = 0usize;
    for t in tensors {
        let start = end;
        end = end
            .checked_add(t.stored_bytes())
            .ok_or_else(|| reject("GGUF checkpoint size overflow"))?;
        let (name, dtype, shape) = match t.packed {
            Some(m) => (
                m.name(&t.name),
                "U8",
                json!([m.rows, m.row_bytes().unwrap()]),
            ),
            None => (t.name.clone(), "BF16", json!(t.shape)),
        };
        header.insert(
            name,
            json!({"dtype": dtype, "shape": shape, "data_offsets": [start, end]}),
        );
    }
    let mut header = serde_json::to_vec(&header).expect("JSON values serialize");
    header.resize(header.len().next_multiple_of(8), b' ');
    let data_at = 8 + header.len();

    let file = File::options()
        .read(true)
        .write(true)
        .create(true)
        .truncate(true)
        .open(path)
        .map_err(io(path))?;
    file.set_len((data_at + end) as u64).map_err(io(path))?;
    // SAFETY: the file was created above and nothing else maps or writes it during conversion.
    let mut map = unsafe { memmap2::MmapMut::map_mut(&file) }.map_err(io(path))?;
    map[..8].copy_from_slice(&(header.len() as u64).to_le_bytes());
    map[8..data_at].copy_from_slice(&header);

    let mut rest = &mut map[data_at..];
    let mut jobs = Vec::with_capacity(tensors.len());
    for t in tensors {
        let (out, tail) = rest.split_at_mut(t.stored_bytes());
        rest = tail;
        jobs.push((t, out));
    }
    jobs.sort_by_key(|(t, _)| t.elements());
    let jobs = Mutex::new(jobs);
    let failure = Mutex::new(None);
    let workers = std::thread::available_parallelism().map_or(1, |n| n.get().min(16));
    std::thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| loop {
                let Some((tensor, out)) = jobs.lock().unwrap().pop() else {
                    return;
                };
                if let Err(e) = convert(tensor, out) {
                    failure.lock().unwrap().get_or_insert(e);
                    return;
                }
            });
        }
    });
    if let Some(e) = failure.into_inner().unwrap() {
        return Err(e);
    }
    map.flush().map_err(io(path))
}

#[cfg(test)]
mod tests {
    use super::*;
    use gguf_rs_lib::format::types::GGUFTensorType;

    #[test]
    fn bf16_rounds_to_nearest_even() {
        assert_eq!(bf16(1.0), 0x3f80);
        assert_eq!(bf16(f32::from_bits(0x3f80_8000)), 0x3f80);
        assert_eq!(bf16(f32::from_bits(0x3f81_8000)), 0x3f82);
        assert_eq!(bf16(f32::from_bits(0x3f80_8001)), 0x3f81);
        assert_eq!(bf16(f32::INFINITY), 0x7f80);
        assert_eq!(bf16(-0.0), 0x8000);
        assert!(f32::from_bits(u32::from(bf16(f32::NAN)) << 16).is_nan());
    }

    #[test]
    fn gguf_names_map_to_checkpoint_names() {
        assert_eq!(
            hf_name("blk.11.attn_q.weight").as_deref(),
            Some("model.layers.11.self_attn.q_proj.weight")
        );
        assert_eq!(hf_name("output.weight").as_deref(), Some("lm_head.weight"));
        assert_eq!(hf_name("blk.x.attn_q.weight"), None);
        assert_eq!(hf_name("blk.0.attn_q.bias"), None);
    }

    #[test]
    fn interleaved_rows_return_to_half_split_order() {
        // 2 heads of width 4, one column: GGUF rows hold [h][pair][member], HF [h][member][pair].
        let bytes: Vec<u8> = (0..8).flat_map(|v| (v as f32).to_le_bytes()).collect();
        let tensor = Tensor {
            name: String::new(),
            packed: None,
            source: GgufTensor {
                name: "blk.0.attn_q.weight",
                dimensions: &[1, 8],
                dtype: GGUFTensorType::F32,
                bytes: &bytes,
            },
            shape: vec![8, 1],
            interleaved_heads: Some(2),
        };
        let mut out = [0u8; 16];
        convert(&tensor, &mut out).unwrap();
        let rows: Vec<f32> = out
            .chunks_exact(2)
            .map(|b| f32::from_bits(u32::from(u16::from_le_bytes([b[0], b[1]])) << 16))
            .collect();
        assert_eq!(rows, [0.0, 2.0, 1.0, 3.0, 4.0, 6.0, 5.0, 7.0]);
    }

    fn strings(values: &[&str]) -> MetadataValue {
        use gguf_rs_lib::format::metadata::MetadataArray;
        use gguf_rs_lib::format::types::GGUFValueType;
        let values: Vec<_> = values
            .iter()
            .map(|v| MetadataValue::String(v.to_string()))
            .collect();
        MetadataValue::Array(Box::new(MetadataArray {
            element_type: GGUFValueType::String,
            length: values.len() as u64,
            values,
        }))
    }

    /// One Llama block: hidden 8, 2 heads of width 4 over 1 kv head, a 6-token BPE vocabulary.
    fn tiny_llama(dir: &Path, extra: Option<(&str, MetadataValue)>) -> PathBuf {
        use gguf_rs_lib::builder::GGUFBuilder;
        use gguf_rs_lib::format::metadata::MetadataArray;
        use gguf_rs_lib::format::types::GGUFValueType;
        let ramp = |n: usize| (0..n).map(|v| v as f32).collect::<Vec<_>>();
        let kinds: Vec<_> = [1, 1, 1, 3, 3, 4].map(MetadataValue::I32).to_vec();
        let mut builder = GGUFBuilder::new()
            .add_metadata(
                "general.architecture",
                MetadataValue::String("llama".into()),
            )
            .add_metadata("llama.block_count", MetadataValue::U32(1))
            .add_metadata("llama.context_length", MetadataValue::U32(64))
            .add_metadata("llama.embedding_length", MetadataValue::U32(8))
            .add_metadata("llama.feed_forward_length", MetadataValue::U32(16))
            .add_metadata("llama.attention.head_count", MetadataValue::U32(2))
            .add_metadata("llama.attention.head_count_kv", MetadataValue::U32(1))
            .add_metadata("llama.rope.freq_base", MetadataValue::F32(10000.0))
            .add_metadata(
                "llama.attention.layer_norm_rms_epsilon",
                MetadataValue::F32(1e-5),
            )
            .add_metadata("tokenizer.ggml.model", MetadataValue::String("gpt2".into()))
            .add_metadata(
                "tokenizer.ggml.pre",
                MetadataValue::String("llama-bpe".into()),
            )
            .add_metadata(
                "tokenizer.ggml.tokens",
                strings(&["a", "b", "ab", "<s>", "</s>", "<x>"]),
            )
            .add_metadata(
                "tokenizer.ggml.token_type",
                MetadataValue::Array(Box::new(MetadataArray {
                    element_type: GGUFValueType::I32,
                    length: kinds.len() as u64,
                    values: kinds,
                })),
            )
            .add_metadata("tokenizer.ggml.merges", strings(&["a b"]))
            .add_metadata("tokenizer.ggml.bos_token_id", MetadataValue::U32(3))
            .add_metadata("tokenizer.ggml.eos_token_id", MetadataValue::U32(4))
            .add_metadata("tokenizer.ggml.add_bos_token", MetadataValue::Bool(true))
            .add_metadata(
                "tokenizer.chat_template",
                MetadataValue::String("{{ bos_token }}hi".into()),
            );
        if let Some((key, value)) = extra {
            builder = builder.add_metadata(key, value);
        }
        for (name, shape) in [
            ("token_embd.weight", vec![8, 6]),
            ("output_norm.weight", vec![8]),
            ("rope_freqs.weight", vec![2]),
            ("blk.0.attn_norm.weight", vec![8]),
            ("blk.0.attn_q.weight", vec![8, 8]),
            ("blk.0.attn_k.weight", vec![8, 4]),
            ("blk.0.attn_v.weight", vec![8, 4]),
            ("blk.0.attn_output.weight", vec![8, 8]),
            ("blk.0.ffn_norm.weight", vec![8]),
            ("blk.0.ffn_gate.weight", vec![8, 16]),
            ("blk.0.ffn_up.weight", vec![8, 16]),
            ("blk.0.ffn_down.weight", vec![16, 8]),
        ] {
            let elements = shape.iter().product::<u64>() as usize;
            let data = if name == "rope_freqs.weight" {
                vec![1.0; 2]
            } else {
                ramp(elements)
            };
            builder = builder.add_f32_tensor(name, shape, data).unwrap();
        }
        fs::create_dir_all(dir).unwrap();
        let path = dir.join("tiny.gguf");
        builder.build_to_file(&path).unwrap();
        path
    }

    fn safetensors(path: &Path) -> (Value, Vec<u8>) {
        let bytes = fs::read(path).unwrap();
        let header = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
        (
            serde_json::from_slice(&bytes[8..8 + header]).unwrap(),
            bytes[8 + header..].to_vec(),
        )
    }

    #[test]
    fn a_gguf_materializes_as_a_hugging_face_checkpoint() {
        let root = std::env::temp_dir().join(format!("plowrt-gguf-hf-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let gguf = tiny_llama(&root, None);
        let dir = std::thread::scope(|scope| {
            let concurrent = scope.spawn(|| materialize(&gguf).unwrap());
            let dir = materialize(&gguf).unwrap();
            assert_eq!(dir, concurrent.join().unwrap());
            dir
        });
        assert_eq!(dir, root.join("plow-gguf/tiny"));

        let config: Value =
            serde_json::from_slice(&fs::read(dir.join("config.json")).unwrap()).unwrap();
        for (key, want) in [
            ("model_type", json!("llama")),
            ("hidden_size", json!(8)),
            ("num_key_value_heads", json!(1)),
            ("head_dim", json!(4)),
            ("vocab_size", json!(6)),
            ("rms_norm_eps", json!(0.00001)),
            ("rope_scaling", Value::Null),
            ("tie_word_embeddings", json!(true)),
            ("eos_token_id", json!(4)),
        ] {
            assert_eq!(config[key], want, "{key}");
        }

        let (header, data) = safetensors(&dir.join("model.safetensors"));
        assert_eq!(
            header.as_object().unwrap().len(),
            12,
            "11 tensors and __metadata__"
        );
        assert!(header.get("rope_freqs.weight").is_none());
        let tensor = |name: &str| {
            let entry = &header[name];
            assert_eq!(entry["dtype"], "BF16", "{name}");
            let (start, end) = (
                entry["data_offsets"][0].as_u64().unwrap() as usize,
                entry["data_offsets"][1].as_u64().unwrap() as usize,
            );
            let values: Vec<f32> = data[start..end]
                .chunks_exact(2)
                .map(|b| f32::from_bits(u32::from(u16::from_le_bytes([b[0], b[1]])) << 16))
                .collect();
            (entry["shape"].clone(), values)
        };
        let (shape, down) = tensor("model.layers.0.mlp.down_proj.weight");
        assert_eq!(shape, json!([8, 16]));
        assert_eq!(down[17], 17.0);
        // q rows interleave per head of width 4; k has one head spanning all 4 rows.
        let (shape, q) = tensor("model.layers.0.self_attn.q_proj.weight");
        assert_eq!(shape, json!([8, 8]));
        let first_of_row: Vec<f32> = q.iter().step_by(8).copied().collect();
        assert_eq!(first_of_row, [0.0, 16.0, 8.0, 24.0, 32.0, 48.0, 40.0, 56.0]);
        let (shape, k) = tensor("model.layers.0.self_attn.k_proj.weight");
        assert_eq!(shape, json!([4, 8]));
        assert_eq!(
            k.iter().step_by(8).copied().collect::<Vec<_>>(),
            [0.0, 16.0, 8.0, 24.0]
        );

        let tokenizer: Value =
            serde_json::from_slice(&fs::read(dir.join("tokenizer.json")).unwrap()).unwrap();
        assert_eq!(tokenizer["model"]["vocab"]["ab"], 2);
        assert_eq!(tokenizer["model"]["merges"], json!([["a", "b"]]));
        assert_eq!(tokenizer["model"]["ignore_merges"], true);
        let added = tokenizer["added_tokens"].as_array().unwrap();
        assert_eq!(added.len(), 3);
        assert_eq!(
            (&added[0]["content"], &added[0]["special"]),
            (&json!("<s>"), &json!(true))
        );
        assert_eq!(
            (&added[2]["content"], &added[2]["special"]),
            (&json!("<x>"), &json!(false))
        );
        let tokenizer_config: Value =
            serde_json::from_slice(&fs::read(dir.join("tokenizer_config.json")).unwrap()).unwrap();
        assert_eq!(tokenizer_config["bos_token"], "<s>");
        assert_eq!(tokenizer_config["chat_template"], "{{ bos_token }}hi");
        #[cfg(feature = "hf-tokenizer")]
        {
            let tokenizer = tokenizers::Tokenizer::from_file(dir.join("tokenizer.json")).unwrap();
            assert_eq!(
                tokenizer.encode("ab<x>b", true).unwrap().get_ids(),
                [3, 2, 5, 1]
            );
        }

        // An unchanged GGUF reuses the directory; a changed one is converted again.
        fs::write(dir.join("config.json"), "kept").unwrap();
        materialize(&gguf).unwrap();
        assert_eq!(fs::read(dir.join("config.json")).unwrap(), b"kept");
        fs::remove_file(dir.join("model.safetensors")).unwrap();
        materialize(&gguf).unwrap();
        assert_ne!(fs::read(dir.join("config.json")).unwrap(), b"kept");
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn packed_q_rows_preserve_the_quantized_blocks_through_rope_permutation() {
        let raw: Vec<u8> = (0..8).flat_map(|row| [row; 18]).collect();
        let matrix = PackedMatrix {
            ggml_type: 2,
            rows: 8,
            columns: 32,
        };
        let tensor = Tensor {
            name: "model.layers.0.self_attn.q_proj.weight".into(),
            source: GgufTensor {
                name: "blk.0.attn_q.weight",
                dimensions: &[32, 8],
                dtype: GGUFTensorType::Q4_0,
                bytes: &raw,
            },
            shape: vec![8, 32],
            interleaved_heads: Some(2),
            packed: Some(matrix),
        };
        let dir =
            std::env::temp_dir().join(format!("plow-gguf-packed-test-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("model.safetensors");
        let key = matrix.name(&tensor.name);
        write_safetensors(&path, &[tensor]).unwrap();
        let (header, bytes) = safetensors(&path);
        assert_eq!(header[&key]["dtype"], "U8");
        assert_eq!(header[&key]["shape"], json!([8, 18]));
        let expected: Vec<u8> = [0, 2, 1, 3, 4, 6, 5, 7]
            .into_iter()
            .flat_map(|row| [row; 18])
            .collect();
        assert_eq!(bytes, expected);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn partial_models_and_unrepresentable_attention_are_rejected() {
        let root =
            std::env::temp_dir().join(format!("plowrt-gguf-metadata-{}", std::process::id()));
        for (key, value, message) in [
            ("split.count", MetadataValue::U16(2), "split GGUF"),
            (
                "llama.attention.sliding_window",
                MetadataValue::U32(16),
                "sliding-window",
            ),
            (
                "llama.rope.dimension_count",
                MetadataValue::U32(2),
                "head dimension",
            ),
            (
                "llama.rope.scaling.type",
                MetadataValue::String("yarn".into()),
                "rope.scaling.type",
            ),
        ] {
            let gguf = tiny_llama(&root.join(key), Some((key, value)));
            let error = materialize(&gguf).unwrap_err().to_string();
            assert!(error.contains(message), "{key}: {error}");
            assert!(!checkpoint_dir(&gguf).exists());
        }
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn unsupported_models_are_refused_before_anything_is_written() {
        use gguf_rs_lib::builder::GGUFBuilder;
        let root = std::env::temp_dir().join(format!("plowrt-gguf-refuse-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();
        let path = root.join("other.gguf");
        GGUFBuilder::new()
            .add_metadata(
                "general.architecture",
                MetadataValue::String("mamba".into()),
            )
            .add_f32_tensor("token_embd.weight", vec![2, 2], vec![0.0; 4])
            .unwrap()
            .build_to_file(&path)
            .unwrap();
        let error = materialize(&path).unwrap_err().to_string();
        assert!(error.contains("\"mamba\" is not supported"), "{error}");
        assert!(!checkpoint_dir(&path).exists());
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn llama3_rope_factors_recover_their_parameters() {
        let (theta, head_dim, factor) = (500000.0f64, 64u64, 32.0f64);
        let factors: Vec<f32> = (0..32)
            .map(|pair| {
                let wavelength = 2.0 * std::f64::consts::PI * theta.powf(2.0 * pair as f64 / 64.0);
                if wavelength < 2048.0 {
                    1.0
                } else if wavelength > 8192.0 {
                    factor as f32
                } else {
                    let smooth = (8192.0 / wavelength - 1.0) / 3.0;
                    (1.0 / ((1.0 - smooth) / factor + smooth)) as f32
                }
            })
            .collect();
        let scaling = rope_scaling(Some(&factors), theta, head_dim).unwrap();
        assert_eq!(scaling["rope_type"], "llama3");
        assert_eq!(scaling["factor"], 32.0);
        assert_eq!(
            rope_scaling(Some(&[1.0; 32]), theta, head_dim).unwrap(),
            Value::Null
        );
        assert_eq!(rope_scaling(None, theta, head_dim).unwrap(), Value::Null);
        let mut bent = factors;
        bent[20] = 3.0;
        assert!(rope_scaling(Some(&bent), theta, head_dim).is_err());
    }
}
