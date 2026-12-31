//! Nemotron 3.5 Streaming ASR (`nemotron_asr_streaming`) and Parakeet TDT (`parakeet_tdt`)
//! `rnnt.greedy.v1` packet compilers driven directly by `plowc --emit devblob+cubin`.

use std::fs::File;
use std::io::BufReader;
use std::path::{Path, PathBuf};

use gguf_rs_lib::format::metadata::{Metadata, MetadataValue};
use gguf_rs_lib::format::types::GGUFTensorType;
use gguf_rs_lib::reader::file_reader::GGUFFileReader;
use packet::devbuild::{Model, SectionData};
use plow_asset::packet_weights::{
    BatchNormFoldOutput, PacketWeights, WeightBinding, WeightDType, WeightSource, WeightTransform,
    SECTION as PACKET_WEIGHTS_SECTION, VERSION as PACKET_WEIGHTS_VERSION,
};
use plow_asset::speech_contract::TokenOutput;

use crate::asr::frontend::LogMelSpec;
use crate::asr_subsampling::{
    self, Conv2dStage, ConvActivation, ConvKind, ConvWeight, Projection, SubsamplingSpec,
};
use crate::conformer::{
    self, AttentionWeights, ConformerLayerWeights, ConformerSpec, ConvolutionWeights,
    FeedForwardWeights, NormWeights,
};
use crate::conv2d::ConvLayout;
use crate::pipeline::PacketPrefix;
use crate::rnnt::{self, AdaPrecision, LinearWeights, LstmWeights, RnntSpec, RnntWeights};

const LAYER_NORM_EPSILON: f32 = 1e-5;
const BATCH_NORM_EPSILON: f32 = 1e-5;
const FOLDED_WEIGHT: &str = ".bn_folded_weight";
const FOLDED_BIAS: &str = ".bn_folded_bias";

struct GgufReader {
    path: PathBuf,
    map: memmap2::Mmap,
    catalog: GGUFFileReader<BufReader<File>>,
}

struct GgufTensor<'a> {
    dimensions: &'a [u64],
    dtype: GGUFTensorType,
    bytes: &'a [u8],
}

impl GgufReader {
    fn open(path: &Path) -> Result<Self, String> {
        let file = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let catalog_file = file
            .try_clone()
            .map_err(|e| format!("{}: {e}", path.display()))?;
        let catalog = GGUFFileReader::new(BufReader::new(catalog_file))
            .map_err(|e| format!("invalid GGUF {}: {e}", path.display()))?;
        // SAFETY: mapping lives for the lifetime of GgufReader over an immutable checkpoint file.
        let map = unsafe { memmap2::Mmap::map(&file) }
            .map_err(|e| format!("mmap {}: {e}", path.display()))?;
        Ok(Self {
            path: path.to_owned(),
            map,
            catalog,
        })
    }

    fn metadata(&self) -> &Metadata {
        self.catalog.metadata()
    }

    fn tensor(&self, name: &str) -> Result<GgufTensor<'_>, String> {
        let info = self
            .catalog
            .get_tensor_info(name)
            .ok_or_else(|| format!("GGUF tensor {name:?} is missing"))?;
        let start = self
            .catalog
            .tensor_data_offset()
            .checked_add(info.data_offset())
            .and_then(|o| usize::try_from(o).ok())
            .ok_or_else(|| format!("GGUF tensor {name:?} offset overflows usize"))?;
        let len = info
            .checked_expected_data_size()
            .map_err(|e| format!("invalid GGUF tensor {name:?}: {e}"))
            .and_then(|n| {
                usize::try_from(n).map_err(|_| format!("GGUF tensor {name:?} too large"))
            })?;
        let end = start
            .checked_add(len)
            .ok_or_else(|| format!("GGUF tensor {name:?} range overflows usize"))?;
        let bytes = self
            .map
            .get(start..end)
            .ok_or_else(|| format!("GGUF tensor {name:?} exceeds {}", self.path.display()))?;
        Ok(GgufTensor {
            dimensions: info.shape().dims(),
            dtype: info.tensor_type(),
            bytes,
        })
    }
}

fn gguf_weight_dtype(name: &str, dtype: GGUFTensorType) -> Result<WeightDType, String> {
    match dtype {
        GGUFTensorType::F32 => Ok(WeightDType::F32),
        GGUFTensorType::F16 => Ok(WeightDType::F16),
        GGUFTensorType::BF16 => Ok(WeightDType::Bf16),
        GGUFTensorType::Q8_0 => Ok(WeightDType::Q8_0),
        other => Err(format!(
            "GGUF tensor {name:?} has unsupported dtype {other:?}"
        )),
    }
}

/// If `dir_or_file` is an ASR RNNT/TDT GGUF file (or a directory containing one), return its path
/// and model_type (`"nemotron_asr_streaming"` or `"parakeet_tdt"`).
pub fn detect_asr_gguf(dir_or_file: &Path) -> Option<(PathBuf, &'static str)> {
    let probe = |p: &Path| -> Option<(PathBuf, &'static str)> {
        let reader = GgufReader::open(p).ok()?;
        let meta = reader.metadata();
        if meta.get_u64("asr.encoder.d_model").is_none() {
            return None;
        }
        let mt = match meta.get_string("asr.head_type") {
            Some("tdt") => "parakeet_tdt",
            _ => "nemotron_asr_streaming",
        };
        Some((p.to_path_buf(), mt))
    };
    if dir_or_file.is_file() {
        if !dir_or_file
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
        {
            return None;
        }
        return probe(dir_or_file);
    }
    if !dir_or_file.is_dir() {
        return None;
    }
    let mut matches = Vec::new();
    for entry in std::fs::read_dir(dir_or_file).ok()?.flatten() {
        let p = entry.path();
        if !p.is_file()
            || !p
                .extension()
                .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
        {
            continue;
        }
        if p.file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.starts_with("tokenizer."))
        {
            continue;
        }
        if let Some(hit) = probe(&p) {
            matches.push(hit);
        }
    }
    if matches.len() == 1 {
        matches.pop()
    } else {
        None
    }
}

/// Synthesize a `ConformerAsrConfig` JSON document from an ASR GGUF's metadata so `plowc` runs
/// egglog whole-graph rewrite (`PLOW_EMIT_REWRITE=1`) directly over GGUF checkpoints.
pub fn synthetic_conformer_config_json(gguf_path: &Path) -> Result<String, String> {
    let reader = GgufReader::open(gguf_path)?;
    let meta = reader.metadata();
    let get = |k: &str| -> Result<u64, String> {
        meta.get_u64(k)
            .ok_or_else(|| format!("{}: missing GGUF metadata {k}", gguf_path.display()))
    };
    let model_type = match meta.get_string("asr.head_type") {
        Some("tdt") => "parakeet_tdt",
        _ => "nemotron_asr_streaming",
    };
    let v = serde_json::json!({
        "model_type": model_type,
        "encoder_config": {
            "hidden_size": get("asr.encoder.d_model")?,
            "intermediate_size": get("asr.encoder.d_ff")?,
            "num_hidden_layers": get("asr.encoder.n_layers")?,
            "num_attention_heads": get("asr.encoder.n_heads")?,
            "conv_kernel_size": meta.get_u64("asr.encoder.conv_kernel_size").unwrap_or(9),
            "num_mel_bins": meta.get_u64("asr.encoder.feat_in").unwrap_or(128),
            "layer_norm_eps": f64::from(LAYER_NORM_EPSILON),
            "attention_bias": meta.get_bool("asr.encoder.use_bias").unwrap_or(false),
            "convolution_bias": false,
        }
    });
    serde_json::to_string(&v).map_err(|e| e.to_string())
}

#[derive(Clone, Debug)]
pub struct NemotronCompileCfg {
    pub n_cu: u32,
    pub feature_frames: Vec<u32>,
    pub ada_prec: Option<AdaPrecision>,
    pub ada_kv_f16: bool,
    pub hf_dir: Option<PathBuf>,
    pub prompt: String,
    pub joint_batch: u32,
    pub trailing_encoder_frames: Option<u32>,
    pub stream_rows: Option<u32>,
    pub decode_batch: u32,
    pub stream_slots: u32,
    pub stream_batch: u32,
    pub upload_rows: u32,
    pub upload_batch: u32,
}

impl NemotronCompileCfg {
    pub fn from_emit_config(
        n_cu: u32,
        _arch: &str,
        cfg: &crate::emit_config::EmitConfig,
    ) -> Result<Self, String> {
        let (ada_prec, ada_kv_f16) = match cfg.asr_ada_precision.as_deref().map(str::trim) {
            None | Some("") => (None, true),
            Some("fp8") => (Some(AdaPrecision::Fp8Row), true),
            Some("fp8+fp32kv") => (Some(AdaPrecision::Fp8Row), false),
            Some("q8") => (Some(AdaPrecision::PlanarQ8), true),
            Some("bf16") => (Some(AdaPrecision::Bf16), true),
            Some("bf16+fp32kv") => (Some(AdaPrecision::Bf16), false),
            Some("fp32" | "f32" | "fp32+fp32kv") => (Some(AdaPrecision::Fp32), false),
            Some("fp32kv" | "q8+fp32kv") => (Some(AdaPrecision::PlanarQ8), false),
            Some(other) => {
                return Err(format!(
                    "PLOW_ASR_ADA_PRECISION={other:?}: expected fp8, q8, bf16, fp32, fp32kv, or <prec>+fp32kv"
                ))
            }
        };
        let ada_mode = ada_prec.is_some();
        let default_buckets = if ada_mode {
            vec![300, 500, 700, 1000, 1400, 2000, 3000]
        } else {
            vec![
                200, 400, 600, 800, 1000, 1200, 1400, 1600, 1800, 2000, 2200, 2400, 2600, 2800,
                3000,
            ]
        };
        let mut feature_frames = match cfg.asr_feature_frames.as_deref().map(str::trim) {
            None | Some("") => default_buckets,
            Some(s) => s
                .split(',')
                .map(|p| {
                    p.trim()
                        .parse::<u32>()
                        .map_err(|e| format!("PLOW_ASR_FEATURE_FRAMES: {e}"))
                })
                .collect::<Result<Vec<_>, _>>()?,
        };
        feature_frames.sort_unstable();
        feature_frames.dedup();
        if feature_frames.first().copied().unwrap_or(0) == 0 || n_cu == 0 {
            return Err("PLOW_ASR_FEATURE_FRAMES and n_cu must be positive".into());
        }
        // Production defaults when Ada precision lowering is selected: 8-row (640 ms) streaming
        // chunks, 6 trailing frames (480 ms), 64-way decode/upload, and VMM demand-backed stream
        // slots (0 idle VRAM). FP32 picks batch=112 (896 rows = 7x128 -> 56/58 SMs on L4) and
        // 1024 slots; FP8/Q8/BF16 pick batch=256 and 2048 slots. Every knob remains overridable.
        let (default_slots, default_batch) = if ada_mode {
            if ada_prec == Some(AdaPrecision::Fp32) {
                (1024, 112)
            } else {
                (2048, 256)
            }
        } else {
            (256, 128)
        };
        let default_decode = if ada_mode { 64 } else { 32 };
        let default_upload = if ada_mode { 64 } else { 32 };
        Ok(Self {
            n_cu,
            feature_frames,
            ada_prec,
            ada_kv_f16,
            hf_dir: cfg.asr_hf_dir.clone(),
            prompt: cfg.asr_prompt.clone().unwrap_or_else(|| "en-US".into()),
            joint_batch: cfg.asr_joint_batch.unwrap_or(16),
            trailing_encoder_frames: cfg.asr_trailing_frames.or_else(|| ada_mode.then_some(6)),
            stream_rows: cfg.asr_stream_rows.or_else(|| ada_mode.then_some(8)),
            decode_batch: cfg.asr_decode_batch.unwrap_or(default_decode),
            stream_slots: cfg.asr_stream_slots.unwrap_or(default_slots),
            stream_batch: cfg.asr_stream_batch.unwrap_or(default_batch),
            upload_rows: cfg.asr_upload_rows.unwrap_or(default_upload),
            upload_batch: cfg.asr_upload_batch.unwrap_or(default_upload),
        })
    }
}

pub fn compile_nemotron_model(
    gguf_path: &Path,
    cfg: &NemotronCompileCfg,
) -> Result<(Model, Vec<SectionData>, serde_json::Value), String> {
    if let Some(hf_dir) = &cfg.hf_dir {
        let same_as_gguf_dir = gguf_path.parent().is_some_and(|p| {
            matches!(
                (std::fs::canonicalize(p), std::fs::canonicalize(hf_dir)),
                (Ok(a), Ok(b)) if a == b
            )
        });
        if !same_as_gguf_dir {
            return Err(format!(
                "PLOW_ASR_HF_DIR ({}) is no longer read at compile time: Nemotron binds upstream \
                 HF safetensors at runtime from the checkpoint directory beside {}",
                hf_dir.display(),
                gguf_path.display()
            ));
        }
    }
    check_conformer_rewrite_approval()?;
    let gguf = GgufReader::open(gguf_path)?;
    let meta = gguf.metadata();
    let meta_u32 = |k: &str| -> Result<u32, String> {
        meta.get_u64(k)
            .and_then(|v| u32::try_from(v).ok())
            .ok_or_else(|| format!("missing or invalid {k}"))
    };
    let width = meta_u32("asr.encoder.d_model")?;
    let ff_width = meta_u32("asr.encoder.d_ff")?;
    let heads = meta_u32("asr.encoder.n_heads")?;
    let num_layers = meta_u32("asr.encoder.n_layers")? as usize;
    let conv_kernel = meta_u32("asr.encoder.conv_kernel_size")?;
    let position_center = meta_u32("asr.encoder.pos_emb_max_len")?;
    if meta.get_string("asr.encoder.conv_context") != Some("causal")
        || meta.get_string("asr.encoder.conv_norm") != Some("layer_norm")
        || meta.get_string("asr.encoder.att_context_style") != Some("chunked_limited")
        || meta.get_string("asr.encoder.q8_layout") != Some("block_q8_0")
        || meta.get_string("asr.encoder.qkv_q8_layout") != Some("block_q8_0")
        || meta.get_bool("asr.encoder.use_bias") != Some(false)
        || meta.get_bool("asr.encoder.xscaling") != Some(false)
    {
        return Err("unsupported Nemotron encoder configuration".into());
    }
    let left_context = u32::try_from(
        meta.get_i64("asr.encoder.offline_left_ctx")
            .ok_or("missing asr.encoder.offline_left_ctx")?,
    )
    .map_err(|_| "negative asr.encoder.offline_left_ctx")?;
    let right_context = u32::try_from(
        meta.get_i64("asr.encoder.offline_right_ctx")
            .ok_or("missing asr.encoder.offline_right_ctx")?,
    )
    .map_err(|_| "negative asr.encoder.offline_right_ctx")?;
    let chunk_size = right_context
        .checked_add(1)
        .ok_or("attention chunk size overflows")?;
    if !left_context.is_multiple_of(chunk_size) {
        return Err("left context is not a whole number of chunks".into());
    }
    let left_chunks = left_context / chunk_size;
    let pos_tensor = gguf.tensor("encoder.pos_enc.pe")?;
    if pos_tensor.dtype != GGUFTensorType::F32
        || pos_tensor.dimensions.len() != 2
        || pos_tensor.dimensions[0] != u64::from(width)
    {
        return Err("invalid encoder.pos_enc.pe".into());
    }
    let position_count =
        u32::try_from(pos_tensor.dimensions[1]).map_err(|_| "position count overflows u32")?;

    let prompt_index = prompt_index(&gguf, &cfg.prompt)?;

    let trailing_encoder_frames = cfg
        .trailing_encoder_frames
        .unwrap_or_else(|| right_context.saturating_mul(2));
    if trailing_encoder_frames > 32 {
        return Err("PLOW_ASR_TRAILING_FRAMES must be at most 32".into());
    }
    let ada_prec = cfg.ada_prec;
    let ada_mode = ada_prec.is_some();
    let ada_kv_f16 = cfg.ada_kv_f16;
    let n_cu = cfg.n_cu;
    let joint_batch = cfg.joint_batch;
    let feature_frames = *cfg.feature_frames.last().ok_or("empty feature frames")?;

    let subsampling_names: Vec<_> = [0, 2, 3, 5, 6]
        .into_iter()
        .map(SubsamplingNames::new)
        .collect();
    let definitions = [
        (3, 2, 1, 256, ConvKind::Standard, true),
        (3, 2, 256, 256, ConvKind::Depthwise, false),
        (1, 1, 256, 256, ConvKind::Standard, true),
        (3, 2, 256, 256, ConvKind::Depthwise, false),
        (1, 1, 256, 256, ConvKind::Standard, true),
    ];
    let mut stages: Vec<_> = subsampling_names
        .iter()
        .zip(definitions)
        .map(
            |(names, (kernel, stride, input_channels, output_channels, kind, relu))| Conv2dStage {
                weight: names.weight(),
                bias: names.bias(),
                kernel,
                stride,
                width_stride: 0,
                pad_before: if kernel == 3 { 2 } else { 0 },
                pad_after: if kernel == 3 { 1 } else { 0 },
                input_channels,
                output_channels,
                kind,
                activation: if relu {
                    ConvActivation::Relu
                } else {
                    ConvActivation::None
                },
                output_layout: ConvLayout::ChannelsLast,
                weight_type: if ada_prec == Some(AdaPrecision::Fp32) {
                    ConvWeight::F32
                } else {
                    ConvWeight::F16
                },
            },
        )
        .collect();
    if !ada_mode {
        if let Some(first) = stages.first_mut() {
            first.output_layout = ConvLayout::ChannelsFramesWidth;
        }
    }
    if let Some(last) = stages.last_mut() {
        last.output_layout = ConvLayout::FrameChannelsWidth;
    }

    let layer_names: Vec<_> = (0..num_layers).map(LayerNames::new).collect();
    let layers: Vec<_> = layer_names.iter().map(LayerNames::borrow).collect();
    let lstm = [lstm_weights(0), lstm_weights(1)];
    let rnnt_weights = RnntWeights {
        prompt_in: linear("prompt_kernel.0"),
        prompt_out: linear("prompt_kernel.2"),
        encoder: linear("joint.enc"),
        embedding: "decoder.prediction.embed.weight",
        lstm: &lstm,
        predictor: linear("joint.pred"),
        output: linear("joint.joint_net.2"),
    };
    let conformer_spec = |frames: u32| -> ConformerSpec<'static> {
        ConformerSpec {
            frames,
            width,
            feed_forward_width: ff_width,
            heads,
            convolution_kernel: conv_kernel,
            causal_convolution: true,
            chunk_size,
            left_chunks,
            position_table: "encoder.pos_enc.pe",
            position_count,
            position_center,
            epsilon: LAYER_NORM_EPSILON,
        }
    };
    let subsample = |input_frames, items| {
        let spec = SubsamplingSpec {
            input_frames,
            input_width: 128,
        };
        let proj = Projection {
            weight: "encoder.pre_encode.out.weight",
            bias: "encoder.pre_encode.out.bias",
            output_width: 1024,
        };
        if ada_mode {
            asr_subsampling::lower_items_ada(spec, &stages, proj, n_cu, items)
        } else {
            asr_subsampling::lower_items(spec, &stages, proj, n_cu, items)
        }
    };
    let compile_capacity = |input_frames| -> Result<_, String> {
        let subsampling = subsample(input_frames, 1)?;
        let frames = subsampling.output_frames;
        let conformer = match ada_prec {
            Some(AdaPrecision::Fp8Row) => conformer::append_ada_fp8(
                conformer_spec(frames),
                &layers,
                subsampling.into_prefix(),
            )?,
            Some(AdaPrecision::Bf16) => conformer::append_ada_bf16(
                conformer_spec(frames),
                &layers,
                subsampling.into_prefix(),
            )?,
            Some(AdaPrecision::Fp32) => conformer::append_ada_f32(
                conformer_spec(frames),
                &layers,
                subsampling.into_prefix(),
            )?,
            Some(AdaPrecision::PlanarQ8) => {
                conformer::append_ada(conformer_spec(frames), &layers, subsampling.into_prefix())?
            }
            None => conformer::append(conformer_spec(frames), &layers, subsampling.into_prefix())?,
        };
        let prefix: PacketPrefix = conformer.into_prefix();
        Ok((
            rnnt::append(
                RnntSpec {
                    frames,
                    encoder_width: 1024,
                    prompt_count: 128,
                    prompt_width: 2048,
                    vocabulary: 13088,
                    durations: 0,
                    predictor_width: 640,
                    joint_width: 640,
                    joint_batch,
                },
                &rnnt_weights,
                prefix,
                prompt_index,
            )?,
            frames,
        ))
    };

    let (mut packets, frames) = compile_capacity(feature_frames)?;
    for &capacity in &cfg.feature_frames[..cfg.feature_frames.len() - 1] {
        let (bucket, _) = compile_capacity(capacity)?;
        packets.merge_encoder_bucket(capacity, bucket)?;
    }
    let stream_rows = cfg.stream_rows.unwrap_or(chunk_size);
    let decode_batch = cfg.decode_batch;
    let stream_slots = cfg.stream_slots;
    let stream_batch = cfg.stream_batch;
    let upload_rows = cfg.upload_rows;
    let upload_batch = cfg.upload_batch;
    let chunk_items = if stream_rows != 0 && decode_batch != 0 && stream_slots != 0 {
        stream_batch
    } else {
        0
    };
    let upload_items = if chunk_items != 0 && upload_rows != 0 {
        upload_batch
    } else {
        0
    };
    let rungs = |max: u32| -> Vec<u32> {
        if ada_mode {
            const FINE: &[u32] = &[
                1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 40, 48, 56, 64, 72, 80, 88, 96, 104, 112, 120,
                128, 136, 144, 152, 160, 176, 192, 208, 224, 240, 256, 384, 512, 768, 1024, 1536,
                2048, 3072, 4096,
            ];
            let mut out: Vec<u32> = FINE.iter().copied().filter(|&r| r < max).collect();
            out.push(max);
            out
        } else {
            let mut rungs: Vec<_> = (0..)
                .map(|shift| 1u32 << shift)
                .take_while(|&rung| rung < max)
                .collect();
            rungs.push(max);
            rungs
        }
    };
    if stream_rows != 0 {
        const FACTOR: u32 = 8;
        const HISTORY: u32 = 16;
        let stream_prefix = |input_frames, keep_row0| -> Result<PacketPrefix, String> {
            let subsampling = subsample(input_frames, 1)?;
            let spec = conformer_spec(subsampling.output_frames);
            conformer::append_stream_step(
                spec,
                &layers,
                subsampling.into_prefix(),
                keep_row0,
                stream_rows,
            )
        };
        let spec = conformer_spec(stream_rows);
        packets.add_stream(
            rnnt::StreamGeometry {
                rows: stream_rows,
                left_rows: conformer::stream_left_rows(&spec),
                first_input_frames: FACTOR * stream_rows,
                step_input_frames: FACTOR * stream_rows + HISTORY,
                history_input_frames: HISTORY,
                step_keep_row0: HISTORY / FACTOR,
            },
            conformer::stream_init(spec, &layers, stream_rows, n_cu, conformer::STREAM_POSITION)?,
            stream_prefix(FACTOR * stream_rows, 0)?,
            stream_prefix(FACTOR * stream_rows + HISTORY, HISTORY / FACTOR)?,
            &rnnt_weights,
        )?;
        if chunk_items != 0 {
            let slots = stream_slots + 1;
            let mut add_chunks = |kind: rnnt::ChunkKind,
                                  rows: u32,
                                  max_items: u32|
             -> Result<(), String> {
                let spec = conformer_spec(rows);
                let staging_rows = 2 * max_items * rows;
                let chunk_rungs = rungs(max_items)
                    .into_iter()
                    .map(|items| -> Result<_, String> {
                        Ok(rnnt::ChunkRung {
                            items,
                            first: subsample(FACTOR * rows, items)?,
                            next: subsample(FACTOR * rows + HISTORY, items)?,
                            step: match ada_prec {
                                Some(AdaPrecision::Fp8Row) => conformer::append_chunk_step_ada_fp8(
                                    spec,
                                    &layers,
                                    n_cu,
                                    items,
                                    rows,
                                    slots,
                                    staging_rows,
                                    kind.inputs(),
                                    ada_kv_f16,
                                )?,
                                Some(AdaPrecision::Bf16) => conformer::append_chunk_step_ada_bf16(
                                    spec,
                                    &layers,
                                    n_cu,
                                    items,
                                    rows,
                                    slots,
                                    staging_rows,
                                    kind.inputs(),
                                    ada_kv_f16,
                                )?,
                                Some(AdaPrecision::Fp32) => conformer::append_chunk_step_ada_f32(
                                    spec,
                                    &layers,
                                    n_cu,
                                    items,
                                    rows,
                                    slots,
                                    staging_rows,
                                    kind.inputs(),
                                    ada_kv_f16,
                                )?,
                                Some(AdaPrecision::PlanarQ8) => conformer::append_chunk_step_ada(
                                    spec,
                                    &layers,
                                    n_cu,
                                    items,
                                    rows,
                                    slots,
                                    staging_rows,
                                    kind.inputs(),
                                    ada_kv_f16,
                                )?,
                                None => conformer::append_chunk_step(
                                    spec,
                                    &layers,
                                    n_cu,
                                    items,
                                    rows,
                                    slots,
                                    staging_rows,
                                    kind.inputs(),
                                )?,
                            },
                        })
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                let geom = rnnt::ChunkGeometry {
                    rows,
                    left_rows: conformer::stream_left_rows(&spec),
                    slots,
                    first_input_frames: FACTOR * rows,
                    step_input_frames: FACTOR * rows + HISTORY,
                    history_input_frames: HISTORY,
                    step_keep_row0: HISTORY / FACTOR,
                    encoder_row0: decode_batch * frames,
                    predictor_slot0: decode_batch,
                };
                let init =
                    conformer::stream_init(spec, &layers, rows, n_cu, kind.inputs().position)?;
                packets.add_chunk_stream(kind, geom, init, chunk_rungs, &rnnt_weights)?;
                Ok(())
            };
            add_chunks(rnnt::ChunkKind::Live, stream_rows, chunk_items)?;
            if upload_items != 0 {
                add_chunks(rnnt::ChunkKind::Upload, upload_rows, upload_items)?;
            }
        }
    }
    if decode_batch != 0 {
        let streams = if chunk_items != 0 { stream_slots } else { 0 };
        let step_rows = (chunk_items * stream_rows).max(upload_items * upload_rows);
        let total_slots = decode_batch + streams + 1;
        let encoder_rows = decode_batch * frames + step_rows;
        let max_decode_items = decode_batch.max(chunk_items).max(upload_items);
        if let Some(prec) = ada_prec {
            packets.add_batched_decode_ada(
                &rnnt_weights,
                total_slots,
                encoder_rows,
                &rungs(max_decode_items),
                &rungs((decode_batch * joint_batch).max(step_rows)),
                prec,
            )?;
            packets.add_batched_decode_loop_ada(&rnnt_weights, 13087, 10, prec)?;
            if chunk_items != 0 {
                const PACKED_MAX_ROWS: u32 = 4096;
                const PACKED_SUB_SPECS: &[(u32, &[u32])] = &[
                    (256, &[1, 2, 4, 8, 12, 16, 24, 32, 48, 64]),
                    (384, &[1, 2, 4, 8, 12, 16, 24, 32, 48, 64]),
                    (512, &[1, 2, 4, 8, 12, 16, 24, 32, 48, 64]),
                    (640, &[1, 2, 4, 8, 12, 16, 24, 32, 48]),
                    (768, &[1, 2, 4, 8, 12, 16, 24, 32]),
                    (1024, &[1, 2, 4, 8, 12, 16, 24, 32]),
                    (1536, &[1, 2, 4, 8, 12, 16]),
                    (2048, &[1, 2, 4, 8, 12, 16]),
                    (3072, &[1, 2, 4, 8]),
                ];
                let mut sub_rungs = Vec::new();
                for &(mel_t, batches) in PACKED_SUB_SPECS {
                    for &b in batches {
                        sub_rungs.push((b, mel_t, subsample(mel_t, b)?));
                    }
                }
                const PACKED_ENC_ROWS: &[u32] = &[
                    32, 48, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 384, 448, 512, 640, 768,
                    896, 1024, 1280, 1536, 1792, 2048, 2304, 2560, 2816, 3072, 3584, 4096,
                ];
                let pos_spec = conformer_spec(stream_rows);
                let pos_window = conformer::stream_left_rows(&pos_spec) + stream_rows;
                let mut enc_rungs = Vec::with_capacity(PACKED_ENC_ROWS.len());
                for &m in PACKED_ENC_ROWS {
                    let prefix = match prec {
                        AdaPrecision::Fp8Row => conformer::append_packed_ada_fp8(
                            conformer_spec(m),
                            &layers,
                            n_cu,
                            m,
                            PACKED_MAX_ROWS,
                            conformer::STREAM_POSITION,
                            pos_window,
                        )?,
                        AdaPrecision::Bf16 => conformer::append_packed_ada_bf16(
                            conformer_spec(m),
                            &layers,
                            n_cu,
                            m,
                            PACKED_MAX_ROWS,
                            conformer::STREAM_POSITION,
                            pos_window,
                        )?,
                        AdaPrecision::Fp32 => conformer::append_packed_ada_f32(
                            conformer_spec(m),
                            &layers,
                            n_cu,
                            m,
                            PACKED_MAX_ROWS,
                            conformer::STREAM_POSITION,
                            pos_window,
                        )?,
                        AdaPrecision::PlanarQ8 => conformer::append_packed_ada(
                            conformer_spec(m),
                            &layers,
                            n_cu,
                            m,
                            PACKED_MAX_ROWS,
                            conformer::STREAM_POSITION,
                            pos_window,
                        )?,
                    };
                    enc_rungs.push((m, prefix));
                }
                packets.add_packed_upload(
                    PACKED_MAX_ROWS,
                    encoder_rows,
                    sub_rungs,
                    enc_rungs,
                    &rnnt_weights,
                )?;
            }
        } else {
            packets.add_batched_decode(
                &rnnt_weights,
                total_slots,
                encoder_rows,
                &rungs(max_decode_items),
                &rungs((decode_batch * joint_batch).max(step_rows)),
            )?;
        }
    }

    let hf_reader = matches!(
        ada_prec,
        Some(AdaPrecision::Bf16 | AdaPrecision::Fp8Row | AdaPrecision::Fp32)
    )
    .then(|| {
        gguf_path
            .parent()
            .and_then(|d| crate::checkpoint::TensorReader::open(d).ok())
    })
    .flatten();
    let q8_planar_map = match ada_prec {
        Some(AdaPrecision::Fp8Row) => rnnt::optimize_for_ada_fp8(&mut packets.model),
        Some(AdaPrecision::Bf16) => rnnt::optimize_for_ada_bf16(&mut packets.model),
        Some(AdaPrecision::Fp32) => rnnt::optimize_for_ada_f32(&mut packets.model),
        Some(AdaPrecision::PlanarQ8) => rnnt::optimize_for_ada(&mut packets.model),
        None => std::collections::BTreeMap::new(),
    };
    let mut bindings = Vec::new();
    for tensor in &packets.model.tensors {
        if !packet::names::is_checkpoint_weight(&tensor.name) || tensor.init.is_some() {
            continue;
        }
        let name = tensor.name.as_str();
        if let Some(&(n_out, k_in)) = q8_planar_map.get(name) {
            let hf_keys: Vec<String> = if matches!(
                ada_prec,
                Some(AdaPrecision::Bf16 | AdaPrecision::Fp8Row | AdaPrecision::Fp32)
            ) {
                if let Some(stem) = name.strip_suffix("linear_qkv.weight") {
                    ["q_proj.weight", "k_proj.weight", "v_proj.weight"]
                        .into_iter()
                        .map(|s| format!("{stem}{s}"))
                        .collect()
                } else {
                    hf_name_for_gguf_linear(name).into_iter().collect()
                }
            } else {
                Vec::new()
            };
            let use_hf = hf_reader
                .as_ref()
                .filter(|r| !hf_keys.is_empty() && hf_keys.iter().all(|k| r.has_tensor(k)));
            let (sources, transform) = if let Some(reader) = use_hf {
                let mut raw_sources = Vec::with_capacity(hf_keys.len());
                let mut prepacked_sources = Vec::with_capacity(hf_keys.len() * 2);
                let mut all_prepacked = true;
                let part_rows = (n_out as usize) / hf_keys.len();
                for key in &hf_keys {
                    let ws = reader.weight_source(key)?;
                    if ws.dtype == WeightDType::F8E4M3 {
                        let scale =
                            reader.fp8_row_scale_source(key, part_rows).ok_or_else(|| {
                                format!("{key}: F8_E4M3 weight missing [{part_rows}] F32 scale")
                            })?;
                        prepacked_sources.push(ws.clone());
                        prepacked_sources.push(scale);
                    } else {
                        all_prepacked = false;
                    }
                    raw_sources.push(ws);
                }
                match ada_prec {
                    Some(AdaPrecision::Fp8Row) if all_prepacked => (
                        prepacked_sources,
                        WeightTransform::RowFp8Prepacked {
                            n: n_out as usize,
                            k: k_in as usize,
                            row_offset: 0,
                            transpose_inner: None,
                        },
                    ),
                    Some(AdaPrecision::Fp8Row) => (
                        raw_sources,
                        WeightTransform::RowFp8 {
                            n: n_out as usize,
                            k: k_in as usize,
                            row_offset: 0,
                            transpose_inner: None,
                        },
                    ),
                    Some(AdaPrecision::Bf16) => {
                        let all_bf16 = raw_sources.iter().all(|s| s.dtype == WeightDType::Bf16);
                        let xform = if all_bf16 && raw_sources.len() == 1 {
                            WeightTransform::Raw
                        } else if all_bf16 {
                            WeightTransform::Concat
                        } else {
                            WeightTransform::Bf16
                        };
                        (raw_sources, xform)
                    }
                    Some(AdaPrecision::Fp32) => {
                        let all_f32 = raw_sources.iter().all(|s| s.dtype == WeightDType::F32);
                        let xform = if all_f32 && raw_sources.len() == 1 {
                            WeightTransform::Raw
                        } else if all_f32 {
                            WeightTransform::Concat
                        } else {
                            WeightTransform::F32
                        };
                        (raw_sources, xform)
                    }
                    _ => unreachable!("use_hf only enabled for Bf16/Fp8Row/Fp32"),
                }
            } else {
                let src_names: Vec<String> =
                    if let Some(stem) = name.strip_suffix("linear_qkv.weight") {
                        ["linear_q.weight", "linear_k.weight", "linear_v.weight"]
                            .into_iter()
                            .map(|s| format!("{stem}{s}"))
                            .collect()
                    } else {
                        vec![name.to_string()]
                    };
                let mut sources = Vec::with_capacity(src_names.len());
                for src in &src_names {
                    let t = gguf.tensor(src)?;
                    sources.push(WeightSource::new(src, gguf_weight_dtype(src, t.dtype)?));
                }
                let transform = match ada_prec {
                    Some(AdaPrecision::Fp8Row) => WeightTransform::RowFp8 {
                        n: n_out as usize,
                        k: k_in as usize,
                        row_offset: 0,
                        transpose_inner: None,
                    },
                    Some(AdaPrecision::Bf16) => {
                        let all_bf16 = sources.iter().all(|s| s.dtype == WeightDType::Bf16);
                        if all_bf16 && sources.len() == 1 {
                            WeightTransform::Raw
                        } else if all_bf16 {
                            WeightTransform::Concat
                        } else {
                            WeightTransform::Bf16
                        }
                    }
                    Some(AdaPrecision::Fp32) => {
                        let all_f32 = sources.iter().all(|s| s.dtype == WeightDType::F32);
                        if all_f32 && sources.len() == 1 {
                            WeightTransform::Raw
                        } else if all_f32 {
                            WeightTransform::Concat
                        } else {
                            WeightTransform::F32
                        }
                    }
                    _ => WeightTransform::Q8Planar {
                        n: n_out as usize,
                        k: k_in as usize,
                    },
                };
                (sources, transform)
            };
            bindings.push(WeightBinding {
                tensor: name.to_string(),
                sources,
                transform,
            });
        } else {
            let hf_f32_key = (ada_prec == Some(AdaPrecision::Fp32))
                .then(|| hf_name_for_gguf_tensor(name))
                .flatten();
            if let (Some(reader), Some(hf_key)) = (hf_reader.as_ref(), hf_f32_key.as_deref()) {
                if reader.has_tensor(hf_key) {
                    let ws = reader.weight_source(hf_key)?;
                    let xform = if ws.dtype == WeightDType::F32 {
                        WeightTransform::Raw
                    } else {
                        WeightTransform::F32
                    };
                    bindings.push(WeightBinding {
                        tensor: name.to_string(),
                        sources: vec![ws],
                        transform: xform,
                    });
                    continue;
                }
            }
            let src = gguf.tensor(name)?;
            if src.bytes.len() as u64 != tensor.bytes {
                return Err(format!(
                    "tensor {name} has {} bytes in GGUF, expected {}",
                    src.bytes.len(),
                    tensor.bytes
                ));
            }
            let dt = gguf_weight_dtype(name, src.dtype)?;
            bindings.push(WeightBinding {
                tensor: name.to_string(),
                sources: vec![WeightSource::new(name, dt)],
                transform: WeightTransform::Raw,
            });
        }
    }
    let pw = PacketWeights {
        version: PACKET_WEIGHTS_VERSION,
        gguf_file: gguf_path
            .file_name()
            .and_then(|s| s.to_str())
            .map(str::to_string),
        bindings,
    };
    pw.validate()?;
    let pw_section = SectionData {
        kind: packet::devbuild::SECT_METADATA,
        name: PACKET_WEIGHTS_SECTION.into(),
        data: serde_json::to_vec(&pw).map_err(|e| format!("packet_weights.json: {e}"))?,
    };

    let (log_mel, filterbank) = log_mel_frontend(&gguf, feature_frames)?;
    packets.embed_log_mel_frontend(log_mel, &filterbank)?;
    let frame_transform: Vec<_> = stages
        .iter()
        .map(|s| [s.kernel, s.stride, s.pad_before, s.pad_after])
        .collect();
    // The `auto` prompt leaves the language to the model, so the packet declares none.
    let declared_prompt = (cfg.prompt != "auto").then_some(prompt_index as usize);
    packets.set_served_name("nemotron-3.5-asr");
    packets.set_output(token_output(&gguf, declared_prompt)?)?;
    let section = packets.pipeline_section_with_frame_transform(
        13087,
        10,
        prompt_index,
        feature_frames,
        &frame_transform,
        trailing_encoder_frames,
    )?;
    let vocab = packets.vocabulary_section()?;
    let summary = serde_json::json!({
        "driver": "rnnt.greedy.v1",
        "encoder_programs": packets.encoder_programs,
        "frames": frames,
        "feature_frames": feature_frames,
        "feature_frame_capacities": cfg.feature_frames,
        "joint_batch": joint_batch,
        "decode_batch": decode_batch,
        "stream_slots": if chunk_items != 0 { stream_slots } else { 0 },
        "stream_batch": chunk_items,
        "n_cu": n_cu,
        "prompt": cfg.prompt,
        "prompt_index": prompt_index,
        "trailing_encoder_frames": trailing_encoder_frames,
    });
    Ok((packets.model, vec![section, vocab, pw_section], summary))
}

#[derive(Clone, Debug)]
pub struct ParakeetCompileCfg {
    pub n_cu: u32,
    pub feature_frames: Vec<u32>,
    pub joint_batch: u32,
}

impl ParakeetCompileCfg {
    pub fn from_emit_config(
        n_cu: u32,
        cfg: &crate::emit_config::EmitConfig,
    ) -> Result<Self, String> {
        let mut feature_frames = match cfg.asr_feature_frames.as_deref().map(str::trim) {
            None | Some("") => vec![
                200, 400, 600, 800, 1000, 1200, 1400, 1600, 1800, 2000, 2200, 2400, 2600, 2800,
                3000,
            ],
            Some(s) => s
                .split(',')
                .map(|p| {
                    p.trim()
                        .parse::<u32>()
                        .map_err(|e| format!("PLOW_ASR_FEATURE_FRAMES: {e}"))
                })
                .collect::<Result<Vec<_>, _>>()?,
        };
        feature_frames.sort_unstable();
        feature_frames.dedup();
        if feature_frames.first().copied().unwrap_or(0) == 0 || n_cu == 0 {
            return Err("PLOW_ASR_FEATURE_FRAMES and n_cu must be positive".into());
        }
        Ok(Self {
            n_cu,
            feature_frames,
            joint_batch: cfg.asr_joint_batch.unwrap_or(16),
        })
    }
}

pub fn compile_parakeet_model(
    gguf_path: &Path,
    cfg: &ParakeetCompileCfg,
) -> Result<(Model, Vec<SectionData>, serde_json::Value), String> {
    check_conformer_rewrite_approval()?;
    let gguf = GgufReader::open(gguf_path)?;
    let meta = |key: &str| -> Result<u32, String> {
        gguf.metadata()
            .get_u64(key)
            .and_then(|v| u32::try_from(v).ok())
            .ok_or_else(|| format!("missing or invalid {key}"))
    };
    let text = |key: &str| {
        gguf.metadata()
            .get_string(key)
            .unwrap_or_default()
            .to_owned()
    };
    if text("asr.head_type") != "tdt"
        || text("asr.encoder.att_context_style") != "regular"
        || text("asr.encoder.conv_norm") != "batch_norm"
        || gguf.metadata().get_bool("asr.encoder.use_bias") != Some(false)
        || gguf.metadata().get_bool("asr.encoder.xscaling") != Some(false)
    {
        return Err(
            "not a Parakeet TDT checkpoint (full-context attention, batch-norm convolutions)"
                .into(),
        );
    }
    let durations = u32_array(&gguf, "asr.tdt.durations")?;
    let width = meta("asr.encoder.d_model")?;
    let layers = meta("asr.encoder.n_layers")? as usize;
    let vocabulary = meta("asr.rnnt.vocab_size")?;
    let blank_id = meta("asr.rnnt.blank_id")?;
    let joint_width = meta("asr.rnnt.joint_dim")?;
    let predictor_width = meta("asr.rnnt.pred_embed_dim")?;
    let channels = meta("asr.encoder.subsampling_conv_channels")?;
    let bins = meta("asr.encoder.feat_in")?;
    let position = gguf.tensor("encoder.pos_enc.pe")?;
    let position_count =
        u32::try_from(position.dimensions[1]).map_err(|_| "position count overflows u32")?;
    let feature_frames = *cfg.feature_frames.last().ok_or("empty feature frames")?;
    let n_cu = cfg.n_cu;
    let joint_batch = cfg.joint_batch;

    let subsampling_names: Vec<_> = [0, 2, 3, 5, 6]
        .into_iter()
        .map(SubsamplingNames::new)
        .collect();
    let definitions = [
        (3, 2, 1, channels, ConvKind::Standard, true),
        (3, 2, channels, channels, ConvKind::Depthwise, false),
        (1, 1, channels, channels, ConvKind::Standard, true),
        (3, 2, channels, channels, ConvKind::Depthwise, false),
        (1, 1, channels, channels, ConvKind::Standard, true),
    ];
    let mut stages: Vec<_> = subsampling_names
        .iter()
        .zip(definitions)
        .map(
            |(names, (kernel, stride, input_channels, output_channels, kind, relu))| Conv2dStage {
                weight: names.weight(),
                bias: names.bias(),
                kernel,
                stride,
                width_stride: 0,
                pad_before: (kernel - 1) / 2,
                pad_after: (kernel - 1) / 2,
                input_channels,
                output_channels,
                kind,
                activation: if relu {
                    ConvActivation::Relu
                } else {
                    ConvActivation::None
                },
                output_layout: ConvLayout::ChannelsLast,
                weight_type: ConvWeight::F16,
            },
        )
        .collect();
    stages.first_mut().unwrap().output_layout = ConvLayout::ChannelsFramesWidth;
    stages.last_mut().unwrap().output_layout = ConvLayout::FrameChannelsWidth;

    let layer_names: Vec<_> = (0..layers).map(LayerNames::new).collect();
    let folded: Vec<(String, String)> = (0..layers)
        .map(|layer| {
            let base = format!("encoder.layers.{layer}.conv.depthwise_conv");
            (
                format!("{base}{FOLDED_WEIGHT}"),
                format!("{base}{FOLDED_BIAS}"),
            )
        })
        .collect();
    let layer_weights: Vec<_> = layer_names
        .iter()
        .zip(&folded)
        .map(|(names, (weight, bias))| {
            let mut layer = names.borrow();
            layer.convolution.depthwise = weight;
            layer.convolution.depthwise_bias = Some(bias);
            layer
        })
        .collect();
    let lstm = [lstm_weights(0), lstm_weights(1)];
    let unused = LinearWeights {
        weight: "unused.prompt.weight",
        bias: "unused.prompt.bias",
    };
    let rnnt_weights = RnntWeights {
        prompt_in: unused,
        prompt_out: unused,
        encoder: linear("joint.enc"),
        embedding: "decoder.prediction.embed.weight",
        lstm: &lstm,
        predictor: linear("joint.pred"),
        output: linear("joint.joint_net.2"),
    };
    let d_ff = meta("asr.encoder.d_ff")?;
    let n_heads = meta("asr.encoder.n_heads")?;
    let conv_kernel = meta("asr.encoder.conv_kernel_size")?;
    let pos_center = meta("asr.encoder.pos_emb_max_len")?;
    let compile_capacity = |input_frames: u32| -> Result<_, String> {
        let subsampling = asr_subsampling::lower(
            SubsamplingSpec {
                input_frames,
                input_width: bins,
            },
            &stages,
            Projection {
                weight: "encoder.pre_encode.out.weight",
                bias: "encoder.pre_encode.out.bias",
                output_width: width,
            },
            n_cu,
        )?;
        let frames = subsampling.output_frames;
        let spec = ConformerSpec {
            frames,
            width,
            feed_forward_width: d_ff,
            heads: n_heads,
            convolution_kernel: conv_kernel,
            causal_convolution: false,
            chunk_size: frames,
            left_chunks: u32::MAX,
            position_table: "encoder.pos_enc.pe",
            position_count,
            position_center: pos_center,
            epsilon: LAYER_NORM_EPSILON,
        };
        let encoder = conformer::append(spec, &layer_weights, subsampling.into_prefix())?;
        let rnnt_spec = RnntSpec {
            frames,
            encoder_width: width,
            prompt_count: 0,
            prompt_width: 0,
            vocabulary,
            durations: u32::try_from(durations.len()).map_err(|_| "durations len overflows u32")?,
            predictor_width,
            joint_width,
            joint_batch,
        };
        Ok((
            rnnt::append(rnnt_spec, &rnnt_weights, encoder.into_prefix(), 0)?,
            frames,
        ))
    };

    let (mut packets, frames) = compile_capacity(feature_frames)?;
    for &capacity in &cfg.feature_frames[..cfg.feature_frames.len() - 1] {
        let (bucket, _) = compile_capacity(capacity)?;
        packets.merge_encoder_bucket(capacity, bucket)?;
    }
    packets.set_tdt_durations(&durations)?;
    let mut bindings = Vec::new();
    for tensor in &packets.model.tensors {
        if !packet::names::is_checkpoint_weight(&tensor.name) || tensor.init.is_some() {
            continue;
        }
        let name = tensor.name.as_str();
        if let Some(base) = name.strip_suffix(FOLDED_WEIGHT) {
            let layer = base.trim_end_matches(".depthwise_conv");
            let src_names = [
                format!("{base}.weight"),
                format!("{layer}.batch_norm.weight"),
                format!("{layer}.batch_norm.bias"),
                format!("{layer}.batch_norm.running_mean"),
                format!("{layer}.batch_norm.running_var"),
            ];
            let mut sources = Vec::with_capacity(5);
            for src in &src_names {
                let t = gguf.tensor(src)?;
                sources.push(WeightSource::new(src, gguf_weight_dtype(src, t.dtype)?));
            }
            bindings.push(WeightBinding {
                tensor: name.to_string(),
                sources,
                transform: WeightTransform::BatchNormFoldDw1d {
                    c: width as usize,
                    k: conv_kernel as usize,
                    eps_bits: f64::from(BATCH_NORM_EPSILON).to_bits(),
                    has_dw_bias: false,
                    transpose_kc: false,
                    output: BatchNormFoldOutput::Weight,
                },
            });
        } else if let Some(base) = name.strip_suffix(FOLDED_BIAS) {
            let layer = base.trim_end_matches(".depthwise_conv");
            let src_names = [
                format!("{base}.weight"),
                format!("{layer}.batch_norm.weight"),
                format!("{layer}.batch_norm.bias"),
                format!("{layer}.batch_norm.running_mean"),
                format!("{layer}.batch_norm.running_var"),
            ];
            let mut sources = Vec::with_capacity(5);
            for src in &src_names {
                let t = gguf.tensor(src)?;
                sources.push(WeightSource::new(src, gguf_weight_dtype(src, t.dtype)?));
            }
            bindings.push(WeightBinding {
                tensor: name.to_string(),
                sources,
                transform: WeightTransform::BatchNormFoldDw1d {
                    c: width as usize,
                    k: conv_kernel as usize,
                    eps_bits: f64::from(BATCH_NORM_EPSILON).to_bits(),
                    has_dw_bias: false,
                    transpose_kc: false,
                    output: BatchNormFoldOutput::Bias,
                },
            });
        } else {
            let src = gguf.tensor(name)?;
            if src.bytes.len() as u64 != tensor.bytes {
                return Err(format!(
                    "tensor {name} has {} bytes in GGUF, expected {}",
                    src.bytes.len(),
                    tensor.bytes
                ));
            }
            let dt = gguf_weight_dtype(name, src.dtype)?;
            bindings.push(WeightBinding {
                tensor: name.to_string(),
                sources: vec![WeightSource::new(name, dt)],
                transform: WeightTransform::Raw,
            });
        }
    }
    let pw = PacketWeights {
        version: PACKET_WEIGHTS_VERSION,
        gguf_file: gguf_path
            .file_name()
            .and_then(|s| s.to_str())
            .map(str::to_string),
        bindings,
    };
    pw.validate()?;
    let pw_section = SectionData {
        kind: packet::devbuild::SECT_METADATA,
        name: PACKET_WEIGHTS_SECTION.into(),
        data: serde_json::to_vec(&pw).map_err(|e| format!("packet_weights.json: {e}"))?,
    };
    let (log_mel, filterbank) = log_mel_frontend(&gguf, feature_frames)?;
    packets.embed_log_mel_frontend(log_mel, &filterbank)?;
    let frame_transform: Vec<_> = stages
        .iter()
        .map(|s| [s.kernel, s.stride, s.pad_before, s.pad_after])
        .collect();
    packets.set_served_name("parakeet-tdt");
    packets.set_output(token_output(&gguf, None)?)?;
    let section = packets.pipeline_section_with_frame_transform(
        blank_id,
        10,
        0,
        feature_frames,
        &frame_transform,
        0,
    )?;
    let vocab = packets.vocabulary_section()?;
    let summary = serde_json::json!({
        "driver": "rnnt.greedy.v1",
        "head": "tdt",
        "durations": durations,
        "frames": frames,
        "feature_frames": feature_frames,
        "feature_frame_capacities": cfg.feature_frames,
        "joint_batch": joint_batch,
        "n_cu": n_cu,
    });
    Ok((packets.model, vec![section, vocab, pw_section], summary))
}

fn check_conformer_rewrite_approval() -> Result<(), String> {
    for (lowering, anchor) in [
        (
            crate::rewrite_lower::Lowering::NormLinear,
            "encoder.layers.0.feed_forward1.linear1.weight",
        ),
        (
            crate::rewrite_lower::Lowering::AddNorm,
            "encoder.layers.0.norm_self_att.weight",
        ),
        (
            crate::rewrite_lower::Lowering::ConvOutputAct,
            "encoder.layers.0.conv.depthwise_conv.weight",
        ),
    ] {
        if crate::rewrite_lower::fused_weight(lowering, anchor) == Some(false) {
            return Err(format!(
                "PLOW_EMIT_REWRITE: egglog did not approve {lowering:?} at {anchor}"
            ));
        }
    }
    Ok(())
}

fn log_mel_frontend(
    gguf: &GgufReader,
    feature_frames: u32,
) -> Result<(LogMelSpec, Vec<f32>), String> {
    let m = gguf.metadata();
    let get_u32 = |k: &str| -> Result<u32, String> {
        m.get_u64(k)
            .and_then(|v| u32::try_from(v).ok())
            .ok_or_else(|| format!("missing or invalid {k}"))
    };
    let get_f32 = |k: &str| -> Result<f32, String> {
        m.get_f64(k)
            .map(|v| v as f32)
            .filter(|v| v.is_finite())
            .ok_or_else(|| format!("missing or invalid {k}"))
    };
    let get_bool = |k: &str| -> Result<bool, String> {
        m.get_bool(k)
            .ok_or_else(|| format!("missing or invalid {k}"))
    };
    let sample_rate = get_u32("asr.preprocessor.sample_rate")?;
    if sample_rate != 16_000 {
        return Err(format!(
            "sample rate {sample_rate} requires resampling support"
        ));
    }
    let fft = get_u32("asr.preprocessor.n_fft")?;
    let bins = get_u32("asr.preprocessor.features")?;
    let win_s = f64::from(get_f32("asr.preprocessor.window_size")?) * f64::from(sample_rate);
    let hop_s = f64::from(get_f32("asr.preprocessor.window_stride")?) * f64::from(sample_rate);
    if win_s <= 0.0 || hop_s <= 0.0 {
        return Err("invalid asr.preprocessor.window_size or window_stride".into());
    }
    let window = win_s.round() as u32;
    let hop = hop_s.round() as u32;
    let normalize = m
        .get_string("asr.preprocessor.normalize")
        .ok_or("missing or invalid asr.preprocessor.normalize")?;
    let normalize_per_feature = normalize == "per_feature";
    let filter = gguf.tensor("preprocessor.fb")?;
    let expected = [u64::from(fft / 2 + 1), u64::from(bins)];
    if filter.dimensions != expected {
        return Err(format!(
            "preprocessor.fb shape {:?}, expected {:?}",
            filter.dimensions, expected
        ));
    }
    let fb = f32_values_of(&filter, "preprocessor.fb")?;
    let max_samples = feature_frames
        .checked_mul(hop)
        .and_then(|s| s.checked_sub(1))
        .ok_or("feature capacity overflows")?;
    Ok((
        LogMelSpec {
            sample_rate,
            fft,
            window,
            hop,
            bins,
            preemphasis: get_f32("asr.preprocessor.preemph")?,
            center_window: get_bool("asr.preprocessor.stft_center_window")?,
            periodic_hann: get_bool("asr.preprocessor.hann_periodic")?,
            normalize_per_feature,
            mask_invalid_frames: get_bool("asr.preprocessor.mask_invalid_frames")?,
            log_guard: 1.0 / 16_777_216.0,
            min_samples: sample_rate / 2,
            max_samples,
        },
        fb,
    ))
}

/// The index the checkpoint's prompt dictionary gives `name`.
fn prompt_index(gguf: &GgufReader, name: &str) -> Result<u32, String> {
    string_array(gguf, "asr.rnnt.prompt_dictionary")?
        .iter()
        .filter_map(|entry| entry.rsplit_once(':'))
        .find_map(|(entry, index)| (entry == name).then(|| index.parse().ok()).flatten())
        .ok_or_else(|| format!("PLOW_ASR_PROMPT: prompt dictionary has no entry {name:?}"))
}

fn token_output(gguf: &GgufReader, prompt_index: Option<usize>) -> Result<TokenOutput, String> {
    let mut output = TokenOutput::sentencepiece(
        string_array(gguf, "asr.tokenizer.vocab")?,
        &[".", "?", "!", "\u{964}", "\u{965}"],
    );
    if let Some(index) = prompt_index {
        let language = string_array(gguf, "asr.rnnt.prompt_dictionary")?
            .iter()
            .filter_map(|entry| entry.rsplit_once(':'))
            .find_map(|(language, i)| {
                (i.parse::<usize>().ok() == Some(index)).then(|| language.to_owned())
            })
            .ok_or_else(|| format!("prompt dictionary has no index {index}"))?;
        if language.eq_ignore_ascii_case("en-US") {
            output.language_aliases = vec![
                ("en".into(), language.clone()),
                ("english".into(), language.clone()),
            ];
        }
        output.language = Some(language);
    }
    Ok(output)
}

fn string_array(gguf: &GgufReader, key: &str) -> Result<Vec<String>, String> {
    let Some(MetadataValue::Array(values)) = gguf.metadata().data.get(key) else {
        return Err(format!("missing {key}"));
    };
    values
        .values
        .iter()
        .map(|value| match value {
            MetadataValue::String(s) => Ok(s.clone()),
            _ => Err(format!("{key} contains a non-string")),
        })
        .collect()
}

fn u32_array(gguf: &GgufReader, key: &str) -> Result<Vec<u32>, String> {
    let Some(MetadataValue::Array(values)) = gguf.metadata().data.get(key) else {
        return Err(format!("missing {key}"));
    };
    values
        .values
        .iter()
        .map(|value| match value {
            MetadataValue::U32(v) => Ok(*v),
            MetadataValue::I32(v) => u32::try_from(*v).map_err(|_| format!("{key} is negative")),
            MetadataValue::U64(v) => u32::try_from(*v).map_err(|_| format!("{key} overflows")),
            MetadataValue::I64(v) => u32::try_from(*v).map_err(|_| format!("{key} out of range")),
            other => Err(format!("{key} holds {other:?}")),
        })
        .collect()
}

fn f32_values_of(tensor: &GgufTensor<'_>, name: &str) -> Result<Vec<f32>, String> {
    match tensor.dtype {
        GGUFTensorType::F32 => Ok(tensor
            .bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect()),
        GGUFTensorType::F16 => Ok(tensor
            .bytes
            .chunks_exact(2)
            .map(|b| f16_bits_to_f32(u16::from_le_bytes([b[0], b[1]])))
            .collect()),
        other => Err(format!("{name} is {other:?}, expected F32 or F16")),
    }
}

struct SubsamplingNames {
    weight: String,
    bias: String,
}

impl SubsamplingNames {
    fn new(index: usize) -> Self {
        let prefix = format!("encoder.pre_encode.conv.{index}");
        Self {
            weight: format!("{prefix}.weight"),
            bias: format!("{prefix}.bias"),
        }
    }
    fn weight(&self) -> &str {
        &self.weight
    }
    fn bias(&self) -> &str {
        &self.bias
    }
}

struct LayerNames {
    ff1_norm_weight: String,
    ff1_norm_bias: String,
    ff1_expand: String,
    ff1_contract: String,
    attention_norm_weight: String,
    attention_norm_bias: String,
    query: String,
    key: String,
    value: String,
    position: String,
    attention_output: String,
    bias_u: String,
    bias_v: String,
    convolution_norm_weight: String,
    convolution_norm_bias: String,
    pointwise_in: String,
    depthwise: String,
    channel_norm_weight: String,
    channel_norm_bias: String,
    pointwise_out: String,
    ff2_norm_weight: String,
    ff2_norm_bias: String,
    ff2_expand: String,
    ff2_contract: String,
    output_norm_weight: String,
    output_norm_bias: String,
}

impl LayerNames {
    fn new(layer: usize) -> Self {
        let prefix = format!("encoder.layers.{layer}");
        Self {
            ff1_norm_weight: format!("{prefix}.norm_feed_forward1.weight"),
            ff1_norm_bias: format!("{prefix}.norm_feed_forward1.bias"),
            ff1_expand: format!("{prefix}.feed_forward1.linear1.weight"),
            ff1_contract: format!("{prefix}.feed_forward1.linear2.weight"),
            attention_norm_weight: format!("{prefix}.norm_self_att.weight"),
            attention_norm_bias: format!("{prefix}.norm_self_att.bias"),
            query: format!("{prefix}.self_attn.linear_q.weight"),
            key: format!("{prefix}.self_attn.linear_k.weight"),
            value: format!("{prefix}.self_attn.linear_v.weight"),
            position: format!("{prefix}.self_attn.linear_pos.weight"),
            attention_output: format!("{prefix}.self_attn.linear_out.weight"),
            bias_u: format!("{prefix}.self_attn.pos_bias_u"),
            bias_v: format!("{prefix}.self_attn.pos_bias_v"),
            convolution_norm_weight: format!("{prefix}.norm_conv.weight"),
            convolution_norm_bias: format!("{prefix}.norm_conv.bias"),
            pointwise_in: format!("{prefix}.conv.pointwise_conv1.weight"),
            depthwise: format!("{prefix}.conv.depthwise_conv.weight"),
            channel_norm_weight: format!("{prefix}.conv.batch_norm.weight"),
            channel_norm_bias: format!("{prefix}.conv.batch_norm.bias"),
            pointwise_out: format!("{prefix}.conv.pointwise_conv2.weight"),
            ff2_norm_weight: format!("{prefix}.norm_feed_forward2.weight"),
            ff2_norm_bias: format!("{prefix}.norm_feed_forward2.bias"),
            ff2_expand: format!("{prefix}.feed_forward2.linear1.weight"),
            ff2_contract: format!("{prefix}.feed_forward2.linear2.weight"),
            output_norm_weight: format!("{prefix}.norm_out.weight"),
            output_norm_bias: format!("{prefix}.norm_out.bias"),
        }
    }

    fn borrow(&self) -> ConformerLayerWeights<'_> {
        let norm = |gamma, beta| NormWeights { gamma, beta };
        ConformerLayerWeights {
            feed_forward1: FeedForwardWeights {
                norm: norm(&self.ff1_norm_weight, &self.ff1_norm_bias),
                expand: &self.ff1_expand,
                contract: &self.ff1_contract,
            },
            attention: AttentionWeights {
                norm: norm(&self.attention_norm_weight, &self.attention_norm_bias),
                query: &self.query,
                key: &self.key,
                value: &self.value,
                position: &self.position,
                output: &self.attention_output,
                bias_u: &self.bias_u,
                bias_v: &self.bias_v,
            },
            convolution: ConvolutionWeights {
                norm: norm(&self.convolution_norm_weight, &self.convolution_norm_bias),
                pointwise_in: &self.pointwise_in,
                depthwise: &self.depthwise,
                channel_norm: norm(&self.channel_norm_weight, &self.channel_norm_bias),
                depthwise_bias: None,
                pointwise_out: &self.pointwise_out,
            },
            feed_forward2: FeedForwardWeights {
                norm: norm(&self.ff2_norm_weight, &self.ff2_norm_bias),
                expand: &self.ff2_expand,
                contract: &self.ff2_contract,
            },
            output_norm: norm(&self.output_norm_weight, &self.output_norm_bias),
        }
    }
}

fn linear(prefix: &'static str) -> LinearWeights<'static> {
    LinearWeights {
        weight: match prefix {
            "prompt_kernel.0" => "prompt_kernel.0.weight",
            "prompt_kernel.2" => "prompt_kernel.2.weight",
            "joint.enc" => "joint.enc.weight",
            "joint.pred" => "joint.pred.weight",
            "joint.joint_net.2" => "joint.joint_net.2.weight",
            _ => unreachable!(),
        },
        bias: match prefix {
            "prompt_kernel.0" => "prompt_kernel.0.bias",
            "prompt_kernel.2" => "prompt_kernel.2.bias",
            "joint.enc" => "joint.enc.bias",
            "joint.pred" => "joint.pred.bias",
            "joint.joint_net.2" => "joint.joint_net.2.bias",
            _ => unreachable!(),
        },
    }
}

fn lstm_weights(layer: usize) -> LstmWeights<'static> {
    match layer {
        0 => LstmWeights {
            input: LinearWeights {
                weight: "decoder.prediction.dec_rnn.lstm.ih_l0.weight",
                bias: "decoder.prediction.dec_rnn.lstm.ih_l0.bias",
            },
            recurrent: LinearWeights {
                weight: "decoder.prediction.dec_rnn.lstm.hh_l0.weight",
                bias: "decoder.prediction.dec_rnn.lstm.hh_l0.bias",
            },
        },
        1 => LstmWeights {
            input: LinearWeights {
                weight: "decoder.prediction.dec_rnn.lstm.ih_l1.weight",
                bias: "decoder.prediction.dec_rnn.lstm.ih_l1.bias",
            },
            recurrent: LinearWeights {
                weight: "decoder.prediction.dec_rnn.lstm.hh_l1.weight",
                bias: "decoder.prediction.dec_rnn.lstm.hh_l1.bias",
            },
        },
        _ => unreachable!(),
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
            let mut shift = 0u32;
            while (frac & 1024) == 0 {
                frac <<= 1;
                shift += 1;
            }
            sign | ((127 - 14 - shift) << 23) | ((frac & 1023) << 13)
        }
    } else if exp == 31 {
        sign | 0x7f80_0000 | (frac << 13)
    } else {
        sign | ((exp + 112) << 23) | (frac << 13)
    };
    f32::from_bits(bits)
}

fn hf_name_for_gguf_tensor(name: &str) -> Option<String> {
    if let Some(stem) = name.strip_suffix("conv.batch_norm.weight") {
        return Some(format!("{stem}conv.norm.weight"));
    }
    if let Some(stem) = name.strip_suffix("conv.batch_norm.bias") {
        return Some(format!("{stem}conv.norm.bias"));
    }
    if let Some(stem) = name.strip_suffix("self_attn.pos_bias_u") {
        return Some(format!("{stem}self_attn.bias_u"));
    }
    if let Some(stem) = name.strip_suffix("self_attn.pos_bias_v") {
        return Some(format!("{stem}self_attn.bias_v"));
    }
    match name {
        "encoder.pre_encode.conv.0.weight" => Some("encoder.subsampling.conv_in.weight".into()),
        "encoder.pre_encode.conv.0.bias" => Some("encoder.subsampling.conv_in.bias".into()),
        "encoder.pre_encode.conv.2.weight" => {
            Some("encoder.subsampling.layers.0.depthwise_conv.weight".into())
        }
        "encoder.pre_encode.conv.2.bias" => {
            Some("encoder.subsampling.layers.0.depthwise_conv.bias".into())
        }
        "encoder.pre_encode.conv.3.weight" => {
            Some("encoder.subsampling.layers.0.pointwise_conv.weight".into())
        }
        "encoder.pre_encode.conv.3.bias" => {
            Some("encoder.subsampling.layers.0.pointwise_conv.bias".into())
        }
        "encoder.pre_encode.conv.5.weight" => {
            Some("encoder.subsampling.layers.1.depthwise_conv.weight".into())
        }
        "encoder.pre_encode.conv.5.bias" => {
            Some("encoder.subsampling.layers.1.depthwise_conv.bias".into())
        }
        "encoder.pre_encode.conv.6.weight" => {
            Some("encoder.subsampling.layers.1.pointwise_conv.weight".into())
        }
        "encoder.pre_encode.conv.6.bias" => {
            Some("encoder.subsampling.layers.1.pointwise_conv.bias".into())
        }
        "encoder.pre_encode.out.bias" => Some("encoder.subsampling.linear.bias".into()),
        "decoder.prediction.embed.weight" => Some("decoder.embedding.weight".into()),
        "decoder.prediction.dec_rnn.lstm.ih_l0.bias" => Some("decoder.lstm.bias_ih_l0".into()),
        "decoder.prediction.dec_rnn.lstm.hh_l0.bias" => Some("decoder.lstm.bias_hh_l0".into()),
        "decoder.prediction.dec_rnn.lstm.ih_l1.bias" => Some("decoder.lstm.bias_ih_l1".into()),
        "decoder.prediction.dec_rnn.lstm.hh_l1.bias" => Some("decoder.lstm.bias_hh_l1".into()),
        "prompt_kernel.0.weight" => Some("prompt_projector.linear_1.weight".into()),
        "prompt_kernel.0.bias" => Some("prompt_projector.linear_1.bias".into()),
        "prompt_kernel.2.bias" => Some("prompt_projector.linear_2.bias".into()),
        "joint.enc.bias" => Some("encoder_projector.bias".into()),
        "joint.pred.bias" => Some("decoder.decoder_projector.bias".into()),
        "joint.joint_net.2.bias" => Some("joint.head.bias".into()),
        _ => hf_name_for_gguf_linear(name),
    }
}

fn hf_name_for_gguf_linear(name: &str) -> Option<String> {
    if let Some(stem) = name.strip_suffix("self_attn.linear_q.weight") {
        return Some(format!("{stem}self_attn.q_proj.weight"));
    }
    if let Some(stem) = name.strip_suffix("self_attn.linear_k.weight") {
        return Some(format!("{stem}self_attn.k_proj.weight"));
    }
    if let Some(stem) = name.strip_suffix("self_attn.linear_v.weight") {
        return Some(format!("{stem}self_attn.v_proj.weight"));
    }
    if let Some(stem) = name.strip_suffix("self_attn.linear_pos.weight") {
        return Some(format!("{stem}self_attn.relative_k_proj.weight"));
    }
    if let Some(stem) = name.strip_suffix("self_attn.linear_out.weight") {
        return Some(format!("{stem}self_attn.o_proj.weight"));
    }
    match name {
        "encoder.pre_encode.out.weight" => Some("encoder.subsampling.linear.weight".into()),
        "prompt_kernel.0.weight" => Some("prompt_projector.linear_1.weight".into()),
        "prompt_kernel.2.weight" => Some("prompt_projector.linear_2.weight".into()),
        "joint.enc.weight" => Some("encoder_projector.weight".into()),
        "joint.pred.weight" => Some("decoder.decoder_projector.weight".into()),
        "joint.joint_net.2.weight" => Some("joint.head.weight".into()),
        "decoder.prediction.dec_rnn.lstm.ih_l0.weight" => Some("decoder.lstm.weight_ih_l0".into()),
        "decoder.prediction.dec_rnn.lstm.hh_l0.weight" => Some("decoder.lstm.weight_hh_l0".into()),
        "decoder.prediction.dec_rnn.lstm.ih_l1.weight" => Some("decoder.lstm.weight_ih_l1".into()),
        "decoder.prediction.dec_rnn.lstm.hh_l1.weight" => Some("decoder.lstm.weight_hh_l1".into()),
        _ => Some(name.to_string()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::emit_config::EmitConfig;

    fn blank_asr_emit_config() -> EmitConfig {
        let mut cfg = EmitConfig::from_env();
        cfg.asr_feature_frames = None;
        cfg.asr_ada_precision = None;
        cfg.asr_joint_batch = None;
        cfg.asr_trailing_frames = None;
        cfg.asr_stream_rows = None;
        cfg.asr_decode_batch = None;
        cfg.asr_stream_slots = None;
        cfg.asr_stream_batch = None;
        cfg.asr_upload_rows = None;
        cfg.asr_upload_batch = None;
        cfg
    }

    #[test]
    fn ada_sm89_defaults_pick_production_fp32_and_fp8_shapes() {
        let mut fp32_emit = blank_asr_emit_config();
        fp32_emit.asr_ada_precision = Some("fp32".into());
        let fp32 = NemotronCompileCfg::from_emit_config(58, "sm_89", &fp32_emit).unwrap();
        assert_eq!(fp32.ada_prec, Some(AdaPrecision::Fp32));
        assert!(!fp32.ada_kv_f16);
        assert_eq!(
            fp32.feature_frames,
            vec![300, 500, 700, 1000, 1400, 2000, 3000]
        );
        assert_eq!(fp32.stream_slots, 1024);
        assert_eq!(fp32.stream_batch, 112);
        assert_eq!(fp32.stream_rows, Some(8));
        assert_eq!(fp32.trailing_encoder_frames, Some(6));
        assert_eq!(fp32.decode_batch, 64);
        assert_eq!(fp32.upload_rows, 64);
        assert_eq!(fp32.upload_batch, 64);
        assert_eq!(fp32.joint_batch, 16);

        let mut fp8_emit = blank_asr_emit_config();
        fp8_emit.asr_ada_precision = Some("fp8".into());
        let fp8 = NemotronCompileCfg::from_emit_config(58, "sm_89", &fp8_emit).unwrap();
        assert_eq!(fp8.stream_slots, 2048);
        assert_eq!(fp8.stream_batch, 256);
        assert_eq!(fp8.stream_rows, Some(8));
        assert_eq!(fp8.trailing_encoder_frames, Some(6));

        fp32_emit.asr_stream_slots = Some(512);
        fp32_emit.asr_stream_batch = Some(64);
        let custom = NemotronCompileCfg::from_emit_config(58, "sm_89", &fp32_emit).unwrap();
        assert_eq!(custom.stream_slots, 512);
        assert_eq!(custom.stream_batch, 64);
    }
}
