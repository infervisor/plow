//! Nemotron 3.5 Streaming ASR (`nemotron_asr_streaming`) and Parakeet TDT (`parakeet_tdt`)
//! `rnnt.greedy.v1` packet compilers driven directly by `plowc --emit devblob+cubin`.

use std::fs::File;
use std::io::BufReader;
use std::path::{Path, PathBuf};

use gguf_rs_lib::format::metadata::{Metadata, MetadataValue};
use gguf_rs_lib::format::types::GGUFTensorType;
use gguf_rs_lib::reader::file_reader::GGUFFileReader;
use packet::devbuild::{Model, SectionData};
use plow_asset::speech_contract::TokenOutput;

use crate::asr::frontend::LogMelSpec;
use crate::asr_subsampling::{
    self, Conv2dStage, ConvActivation, ConvKind, ConvWeight, Projection, SubsamplingSpec,
};
use crate::checkpoint::TensorReader;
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
        arch: &str,
        cfg: &crate::emit_config::EmitConfig,
    ) -> Result<Self, String> {
        let (ada_prec, ada_kv_f16) = match cfg.asr_ada_precision.as_deref().map(str::trim) {
            None | Some("") => (None, true),
            Some("fp8") => (Some(AdaPrecision::Fp8Row), true),
            Some("fp8+fp32kv") => (Some(AdaPrecision::Fp8Row), false),
            Some("q8") => (Some(AdaPrecision::PlanarQ8), true),
            Some("bf16") => (Some(AdaPrecision::Bf16), true),
            Some("bf16+fp32kv") => (Some(AdaPrecision::Bf16), false),
            Some("fp32kv" | "q8+fp32kv") => (Some(AdaPrecision::PlanarQ8), false),
            Some(other) => {
                return Err(format!(
                    "PLOW_ASR_ADA_PRECISION={other:?}: expected fp8, q8, bf16, fp32kv, or <prec>+fp32kv"
                ))
            }
        };
        let default_buckets = if ada_prec.is_some() && arch == "sm_89" {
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
        Ok(Self {
            n_cu,
            feature_frames,
            ada_prec,
            ada_kv_f16,
            hf_dir: cfg.asr_hf_dir.clone(),
            joint_batch: cfg.asr_joint_batch.unwrap_or(16),
            trailing_encoder_frames: cfg.asr_trailing_frames,
            stream_rows: cfg.asr_stream_rows,
            decode_batch: cfg.asr_decode_batch.unwrap_or(32),
            stream_slots: cfg.asr_stream_slots.unwrap_or(256),
            stream_batch: cfg.asr_stream_batch.unwrap_or(128),
            upload_rows: cfg.asr_upload_rows.unwrap_or(32),
            upload_batch: cfg.asr_upload_batch.unwrap_or(32),
        })
    }
}

pub fn compile_nemotron_model(
    gguf_path: &Path,
    cfg: &NemotronCompileCfg,
) -> Result<(Model, Vec<SectionData>, serde_json::Value), String> {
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
                weight_type: ConvWeight::F16,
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
                0,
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
                1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 80, 96, 112, 128, 144, 160, 176, 192,
                208, 224, 240, 256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096,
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

    let hf_reader = match &cfg.hf_dir {
        Some(dir) => Some(TensorReader::open(dir)?),
        None => None,
    };
    let q8_planar_map = match ada_prec {
        Some(AdaPrecision::Fp8Row) => rnnt::optimize_for_ada_fp8(&mut packets.model),
        Some(AdaPrecision::Bf16) => rnnt::optimize_for_ada_bf16(&mut packets.model),
        Some(AdaPrecision::PlanarQ8) => rnnt::optimize_for_ada(&mut packets.model),
        None => std::collections::BTreeMap::new(),
    };
    packets.embed_weights(|name| {
        if let Some(&(n_out, k_in)) = q8_planar_map.get(name) {
            if let Some(ck) = &hf_reader {
                if matches!(ada_prec, Some(AdaPrecision::Bf16 | AdaPrecision::Fp8Row)) {
                    if let Some(f32_vals) = load_hf_f32_linear(ck, name, n_out, k_in)? {
                        return match ada_prec {
                            Some(AdaPrecision::Bf16) => pack_f32_to_bf16(&f32_vals),
                            Some(AdaPrecision::Fp8Row) => {
                                pack_f32_to_row_fp8(&f32_vals, n_out, k_in)
                            }
                            _ => unreachable!(),
                        };
                    }
                }
            }
            let raw = if let Some(stem) = name.strip_suffix("linear_qkv.weight") {
                let mut combined = Vec::new();
                for suffix in ["linear_q.weight", "linear_k.weight", "linear_v.weight"] {
                    let part = gguf.tensor(&format!("{stem}{suffix}"))?;
                    combined.extend_from_slice(part.bytes);
                }
                combined
            } else {
                gguf.tensor(name)?.bytes.to_vec()
            };
            return match ada_prec {
                Some(AdaPrecision::Fp8Row) => repack_q8_0_to_row_fp8(&raw, n_out, k_in),
                Some(AdaPrecision::Bf16) => repack_q8_0_to_bf16(&raw, n_out, k_in),
                _ => repack_q8_0_to_planar(&raw, n_out, k_in),
            };
        }
        Ok(gguf.tensor(name)?.bytes.to_vec())
    })?;

    let (log_mel, filterbank) = log_mel_frontend(&gguf, feature_frames)?;
    packets.embed_log_mel_frontend(log_mel, &filterbank)?;
    let frame_transform: Vec<_> = stages
        .iter()
        .map(|s| [s.kernel, s.stride, s.pad_before, s.pad_after])
        .collect();
    packets.set_output(token_output(&gguf, Some(0))?)?;
    let section = packets.pipeline_section_with_frame_transform(
        13087,
        10,
        0,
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
        "trailing_encoder_frames": trailing_encoder_frames,
    });
    Ok((packets.model, vec![section, vocab], summary))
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
    packets.embed_weights(|name| resolve_parakeet_weight(&gguf, name))?;
    let (log_mel, filterbank) = log_mel_frontend(&gguf, feature_frames)?;
    packets.embed_log_mel_frontend(log_mel, &filterbank)?;
    let frame_transform: Vec<_> = stages
        .iter()
        .map(|s| [s.kernel, s.stride, s.pad_before, s.pad_after])
        .collect();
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
    Ok((packets.model, vec![section, vocab], summary))
}

fn check_conformer_rewrite_approval() -> Result<(), String> {
    for (lowering, anchor) in [
        (
            crate::rewrite_lower::Lowering::NormLinear,
            "encoder.layers.0.self_attn.linear_q.weight",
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

fn resolve_parakeet_weight(gguf: &GgufReader, name: &str) -> Result<Vec<u8>, String> {
    let fold = |base: &str| -> Result<(Vec<f32>, Vec<f32>), String> {
        let layer = base.trim_end_matches(".depthwise_conv");
        let read = |n: &str| f32_values(gguf, n);
        let (gamma, beta) = (
            read(&format!("{layer}.batch_norm.weight"))?,
            read(&format!("{layer}.batch_norm.bias"))?,
        );
        let (mean, var) = (
            read(&format!("{layer}.batch_norm.running_mean"))?,
            read(&format!("{layer}.batch_norm.running_var"))?,
        );
        let weights = f32_values(gguf, &format!("{base}.weight"))?;
        let channels = gamma.len();
        if [&beta, &mean, &var].iter().any(|v| v.len() != channels) || weights.len() % channels != 0
        {
            return Err(format!(
                "batch norm of {base} does not match its convolution"
            ));
        }
        let kernel = weights.len() / channels;
        let scale: Vec<f32> = (0..channels)
            .map(|c| gamma[c] / (var[c] + BATCH_NORM_EPSILON).sqrt())
            .collect();
        let folded = weights
            .iter()
            .enumerate()
            .map(|(i, w)| w * scale[i / kernel])
            .collect();
        let bias = (0..channels)
            .map(|c| beta[c] - mean[c] * scale[c])
            .collect();
        Ok((folded, bias))
    };
    let to_bytes = |values: Vec<f32>| values.iter().flat_map(|v| v.to_le_bytes()).collect();
    if let Some(base) = name.strip_suffix(FOLDED_WEIGHT) {
        return fold(base).map(|(w, _)| to_bytes(w));
    }
    if let Some(base) = name.strip_suffix(FOLDED_BIAS) {
        return fold(base).map(|(_, b)| to_bytes(b));
    }
    Ok(gguf.tensor(name)?.bytes.to_vec())
}

fn f32_values(gguf: &GgufReader, name: &str) -> Result<Vec<f32>, String> {
    let t = gguf.tensor(name)?;
    f32_values_of(&t, name)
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
        if q >= 8 {
            return sign | 0x08;
        }
        return sign | (q as u8);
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

fn f32_to_bf16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    if (bits >> 23) & 0xff == 0xff {
        return (bits >> 16) as u16;
    }
    let rounding = 0x7fffu32 + ((bits >> 16) & 1u32);
    ((bits.wrapping_add(rounding)) >> 16) as u16
}

fn pack_f32_to_bf16(vals: &[f32]) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
    }
    Ok(out)
}

fn pack_f32_to_row_fp8(vals: &[f32], n: u32, k: u32) -> Result<Vec<u8>, String> {
    if k % 128 != 0 {
        return Err(format!("Ada FP8 K={k} is not a multiple of 128"));
    }
    let (n, k) = (n as usize, k as usize);
    if vals.len() != n * k {
        return Err(format!("F32 weight len {} != {}x{}", vals.len(), n, k));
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

fn repack_q8_0_to_bf16(raw: &[u8], n: u32, k: u32) -> Result<Vec<u8>, String> {
    if k % 32 != 0 {
        return Err(format!("BF16 repack K={k} is not a multiple of 32"));
    }
    let (n, k) = (n as usize, k as usize);
    let nb = k / 32;
    let expected = n * nb * 34;
    if raw.len() != expected {
        return Err(format!(
            "Q8_0 bytes {} != {expected} for [{n}, {k}]",
            raw.len()
        ));
    }
    let mut out = Vec::with_capacity(n * k * 2);
    for row in 0..n {
        for b in 0..nb {
            let src = &raw[(row * nb + b) * 34..(row * nb + b + 1) * 34];
            let s = f16_bits_to_f32(u16::from_le_bytes([src[0], src[1]]));
            for i in 0..32 {
                let v = f32::from(src[2 + i] as i8) * s;
                out.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
            }
        }
    }
    Ok(out)
}

fn repack_q8_0_to_row_fp8(raw: &[u8], n: u32, k: u32) -> Result<Vec<u8>, String> {
    if k % 128 != 0 {
        return Err(format!("Ada FP8 K={k} is not a multiple of 128"));
    }
    let (n, k) = (n as usize, k as usize);
    let nb = k / 32;
    let expected = n * nb * 34;
    if raw.len() != expected {
        return Err(format!(
            "Q8_0 weight bytes mismatch: got {}, expected {} for [{n}, {k}]",
            raw.len(),
            expected
        ));
    }
    let scale_off = (n * k + 15) & !15;
    let mut out = vec![0u8; scale_off + n * 4];
    let mut row_buf = vec![0.0f32; k];
    for row in 0..n {
        let mut rmax = 0.0f32;
        for b in 0..nb {
            let src = &raw[(row * nb + b) * 34..(row * nb + b + 1) * 34];
            let s = f16_bits_to_f32(u16::from_le_bytes([src[0], src[1]]));
            for i in 0..32 {
                let v = f32::from(src[2 + i] as i8) * s;
                row_buf[b * 32 + i] = v;
                rmax = rmax.max(v.abs());
            }
        }
        let scale = rmax / 448.0;
        let inv = if scale > 0.0 { 1.0 / scale } else { 0.0 };
        let dst = &mut out[row * k..(row + 1) * k];
        for i in 0..k {
            dst[i] = f32_to_e4m3fn(row_buf[i] * inv);
        }
        out[scale_off + row * 4..scale_off + (row + 1) * 4].copy_from_slice(&scale.to_le_bytes());
    }
    Ok(out)
}

fn repack_q8_0_to_planar(raw: &[u8], n: u32, k: u32) -> Result<Vec<u8>, String> {
    if k % 32 != 0 {
        return Err(format!("Q8_0 K={k} is not a multiple of 32"));
    }
    let (n, k) = (n as usize, k as usize);
    let nb = k / 32;
    let expected = n * nb * 34;
    if raw.len() != expected {
        return Err(format!(
            "Q8_0 weight bytes mismatch: got {}, expected {} for [{n}, {k}]",
            raw.len(),
            expected
        ));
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

fn read_hf_f32_tensor(ck: &TensorReader, hf_name: &str) -> Result<Option<Vec<f32>>, String> {
    let Ok((dtype, bytes)) = ck.read(hf_name) else {
        return Ok(None);
    };
    match dtype {
        "F32" => {
            if bytes.len() % 4 != 0 {
                return Err(format!("bad F32 byte len for {hf_name}"));
            }
            Ok(Some(
                bytes
                    .chunks_exact(4)
                    .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                    .collect(),
            ))
        }
        "BF16" => {
            if bytes.len() % 2 != 0 {
                return Err(format!("bad BF16 byte len for {hf_name}"));
            }
            Ok(Some(
                bytes
                    .chunks_exact(2)
                    .map(|b| f32::from_bits(u32::from(u16::from_le_bytes([b[0], b[1]])) << 16))
                    .collect(),
            ))
        }
        "F16" => {
            if bytes.len() % 2 != 0 {
                return Err(format!("bad F16 byte len for {hf_name}"));
            }
            Ok(Some(
                bytes
                    .chunks_exact(2)
                    .map(|b| f16_bits_to_f32(u16::from_le_bytes([b[0], b[1]])))
                    .collect(),
            ))
        }
        other => Err(format!(
            "unsupported HF safetensors dtype {other:?} for {hf_name}"
        )),
    }
}

fn load_hf_f32_linear(
    ck: &TensorReader,
    gguf_name: &str,
    n_out: u32,
    k_in: u32,
) -> Result<Option<Vec<f32>>, String> {
    let vals = if let Some(stem) = gguf_name.strip_suffix("linear_qkv.weight") {
        let mut combined = Vec::with_capacity(n_out as usize * k_in as usize);
        for suffix in ["q_proj.weight", "k_proj.weight", "v_proj.weight"] {
            let hf_name = format!("{stem}{suffix}");
            let Some(part) = read_hf_f32_tensor(ck, &hf_name)? else {
                return Ok(None);
            };
            combined.extend_from_slice(&part);
        }
        combined
    } else {
        let Some(hf_name) = hf_name_for_gguf_linear(gguf_name) else {
            return Ok(None);
        };
        let Some(part) = read_hf_f32_tensor(ck, &hf_name)? else {
            return Ok(None);
        };
        part
    };
    let expected = n_out as usize * k_in as usize;
    if vals.len() != expected {
        return Err(format!(
            "HF tensor {gguf_name} elem count {} != {expected} ({n_out}x{k_in})",
            vals.len()
        ));
    }
    Ok(Some(vals))
}
