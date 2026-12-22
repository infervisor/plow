mod nemotron_packet_support;

use std::path::Path;

use devgen::asr::frontend::LogMelSpec;
use devgen::asr_subsampling::{
    self, Conv2dStage, ConvActivation, ConvKind, ConvWeight, Projection, SubsamplingSpec,
};
use devgen::conformer::{self, ConformerSpec};
use devgen::conv2d::ConvLayout;
use devgen::pipeline::PacketPrefix;
use devgen::rnnt::{self, LinearWeights, LstmWeights, RnntSpec, RnntWeights};
use nemotron_packet_support::{LayerNames, SubsamplingNames};
use plowrt::asr::conformer::AttentionMask;
use plowrt::asr::nemotron::conformer_encoder_plan;
use plowrt::asset::gguf::GgufFile;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let raw_args: Vec<_> = std::env::args().collect();
    let mut ada_prec: Option<rnnt::AdaPrecision> = None;
    let mut ada_kv_f16 = true;
    let mut hf_dir: Option<std::path::PathBuf> = None;
    let mut args = Vec::with_capacity(raw_args.len());
    let mut i = 0usize;
    while i < raw_args.len() {
        let a = &raw_args[i];
        if a == "--ada" {
            ada_prec = Some(rnnt::AdaPrecision::PlanarQ8);
        } else if a == "--ada-fp8" {
            ada_prec = Some(rnnt::AdaPrecision::Fp8Row);
        } else if a == "--ada-bf16" {
            ada_prec = Some(rnnt::AdaPrecision::Bf16);
        } else if a == "--ada-fp32kv" {
            ada_prec.get_or_insert(rnnt::AdaPrecision::PlanarQ8);
            ada_kv_f16 = false;
        } else if a == "--hf-dir" {
            i += 1;
            let dir = raw_args
                .get(i)
                .ok_or("--hf-dir requires a directory path")?;
            hf_dir = Some(std::path::PathBuf::from(dir));
        } else {
            args.push(a.clone());
        }
        i += 1;
    }
    let ada_mode = ada_prec.is_some();
    if !(4..=13).contains(&args.len()) {
        return Err(
            "usage: asr_nemotron_pipeline_compile [--ada|--ada-fp8|--ada-bf16|--ada-fp32kv] [--hf-dir DIR] MODEL_GGUF FEATURE_FRAMES OUTPUT_PACKET [JOINT_BATCH] [N_CU] [TRAILING_ENCODER_FRAMES] [STREAM_ROWS] [DECODE_BATCH] [STREAM_SLOTS] [STREAM_BATCH] [UPLOAD_ROWS] [UPLOAD_BATCH]"
                .into(),
        );
    }
    let mut feature_frame_capacities: Vec<u32> = args[2]
        .split(',')
        .map(str::parse)
        .collect::<Result<_, _>>()?;
    feature_frame_capacities.sort_unstable();
    feature_frame_capacities.dedup();
    let joint_batch = args.get(4).map_or(Ok(16), |value| value.parse::<u32>())?;
    let n_cu = args.get(5).map_or(Ok(16), |value| value.parse::<u32>())?;
    if feature_frame_capacities.first().copied().unwrap_or(0) == 0 || n_cu == 0 {
        return Err("FEATURE_FRAMES and N_CU must be positive".into());
    }
    let feature_frames = *feature_frame_capacities
        .last()
        .ok_or("FEATURE_FRAMES must contain at least one capacity")?;

    let gguf = GgufFile::open(Path::new(&args[1]))?;
    let plan = conformer_encoder_plan(&gguf)?;
    let first = plan
        .blocks()
        .first()
        .ok_or("encoder has no Conformer layers")?;
    let AttentionMask::ChunkedLimited {
        chunk_size,
        left_chunks,
    } = first.attention.mask
    else {
        return Err("packet compiler requires chunk-limited attention".into());
    };
    let attention_right_context = u32::try_from(
        chunk_size
            .checked_sub(1)
            .ok_or("attention chunk size must be positive")?,
    )?;
    // A covering capacity program sees padded encoder rows after the exact-shape
    // frontier. Two right-context windows is the measured safe RNNT flush for
    // Nemotron 3.5; the explicit argument keeps this packet policy configurable.
    let model_trailing_encoder_frames = attention_right_context
        .checked_mul(2)
        .ok_or("trailing encoder frame count overflows")?;
    let trailing_encoder_frames = args
        .get(6)
        .map_or(Ok(model_trailing_encoder_frames), |value| {
            value.parse::<u32>()
        })?;
    if trailing_encoder_frames > 32 {
        return Err("TRAILING_ENCODER_FRAMES must be at most 32".into());
    }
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
    let layer_names: Vec<_> = (0..plan.blocks().len()).map(LayerNames::new).collect();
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
    let conformer_spec = |frames| -> Result<ConformerSpec<'static>, Box<dyn std::error::Error>> {
        Ok(ConformerSpec {
            frames,
            width: plan.width().try_into()?,
            feed_forward_width: first.feed_forward1.expand.n().try_into()?,
            heads: first.attention.heads.try_into()?,
            convolution_kernel: first.convolution.kernel.try_into()?,
            causal_convolution: true,
            chunk_size: chunk_size.try_into()?,
            left_chunks: left_chunks.try_into()?,
            position_table: "encoder.pos_enc.pe",
            position_count: first.attention.position_count.try_into()?,
            position_center: first.attention.position_center.try_into()?,
            epsilon: first.output_norm.epsilon(),
        })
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
    let compile_capacity = |input_frames| -> Result<_, Box<dyn std::error::Error>> {
        let subsampling = subsample(input_frames, 1)?;
        let frames = subsampling.output_frames;
        let conformer = match ada_prec {
            Some(rnnt::AdaPrecision::Fp8Row) => conformer::append_ada_fp8(
                conformer_spec(frames)?,
                &layers,
                subsampling.into_prefix(),
            )?,
            Some(rnnt::AdaPrecision::Bf16) => conformer::append_ada_bf16(
                conformer_spec(frames)?,
                &layers,
                subsampling.into_prefix(),
            )?,
            Some(rnnt::AdaPrecision::PlanarQ8) => {
                conformer::append_ada(conformer_spec(frames)?, &layers, subsampling.into_prefix())?
            }
            None => conformer::append(conformer_spec(frames)?, &layers, subsampling.into_prefix())?,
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
    for &capacity in &feature_frame_capacities[..feature_frame_capacities.len() - 1] {
        let (bucket, _) = compile_capacity(capacity)?;
        packets.merge_encoder_bucket(capacity, bucket)?;
    }
    // Cache-aware stream: STREAM_ROWS new encoder frames (whole attention chunks; default one
    // chunk, 0 = no stream) per step. The subsampling is causal and factor 8: a later step's mel
    // window carries 16 frames already seen, enough for its first new output row.
    let stream_rows = args
        .get(7)
        .map_or(Ok(u32::try_from(chunk_size)?), |v| v.parse::<u32>())?;
    // Batched greedy decode: up to DECODE_BATCH recordings (default 32, 0 = none) per launch,
    // each with a slot (one more for padding lanes) and a full-capacity encoder-table region.
    let decode_batch = args.get(8).map_or(Ok(32), |v| v.parse::<u32>())?;
    // Batched streams (they decode through the batched decode): STREAM_SLOTS open streams
    // (default 256, 0 = none), up to STREAM_BATCH (default 128) per launch.
    let stream_slots = args.get(9).map_or(Ok(256), |v| v.parse::<u32>())?;
    let stream_batch = args.get(10).map_or(Ok(128), |v| v.parse::<u32>())?;
    // Upload streams (whole recordings, in the streams' slots): UPLOAD_ROWS new encoder frames
    // per step (default 32, 0 = none), up to UPLOAD_BATCH (default 32) per launch.
    let upload_rows = args.get(11).map_or(Ok(32), |v| v.parse::<u32>())?;
    let upload_batch = args.get(12).map_or(Ok(32), |v| v.parse::<u32>())?;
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
            // Fine-grained rungs (<=6-12% worst-case padding across 64..256 streaming batches).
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
        let stream_prefix =
            |input_frames, keep_row0| -> Result<PacketPrefix, Box<dyn std::error::Error>> {
                let subsampling = subsample(input_frames, 1)?;
                let spec = conformer_spec(subsampling.output_frames)?;
                Ok(conformer::append_stream_step(
                    spec,
                    &layers,
                    subsampling.into_prefix(),
                    keep_row0,
                    stream_rows,
                )?)
            };
        let spec = conformer_spec(stream_rows)?;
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
            // Cache rows: one per stream, then a scratch row for padding items. The decode's
            // predictor slots and encoder rows for streams follow the recordings'.
            let slots = stream_slots + 1;
            let mut add_chunks = |kind: rnnt::ChunkKind,
                                  rows: u32,
                                  max_items: u32|
             -> Result<(), Box<dyn std::error::Error>> {
                let spec = conformer_spec(rows)?;
                let staging_rows = 2 * max_items * rows;
                let chunk_rungs = rungs(max_items)
                    .into_iter()
                    .map(|items| -> Result<_, Box<dyn std::error::Error>> {
                        Ok(rnnt::ChunkRung {
                            items,
                            first: subsample(FACTOR * rows, items)?,
                            next: subsample(FACTOR * rows + HISTORY, items)?,
                            step: match ada_prec {
                                Some(rnnt::AdaPrecision::Fp8Row) => {
                                    conformer::append_chunk_step_ada_fp8(
                                        spec,
                                        &layers,
                                        n_cu,
                                        items,
                                        rows,
                                        slots,
                                        staging_rows,
                                        kind.inputs(),
                                        ada_kv_f16,
                                    )?
                                }
                                Some(rnnt::AdaPrecision::Bf16) => {
                                    conformer::append_chunk_step_ada_bf16(
                                        spec,
                                        &layers,
                                        n_cu,
                                        items,
                                        rows,
                                        slots,
                                        staging_rows,
                                        kind.inputs(),
                                        ada_kv_f16,
                                    )?
                                }
                                Some(rnnt::AdaPrecision::PlanarQ8) => {
                                    conformer::append_chunk_step_ada(
                                        spec,
                                        &layers,
                                        n_cu,
                                        items,
                                        rows,
                                        slots,
                                        staging_rows,
                                        kind.inputs(),
                                        ada_kv_f16,
                                    )?
                                }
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
        // The streams' encoder-table rows: the wider step of the two geometries.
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
                let pos_spec = conformer_spec(stream_rows)?;
                let pos_window = conformer::stream_left_rows(&pos_spec) + stream_rows;
                let mut enc_rungs = Vec::with_capacity(PACKED_ENC_ROWS.len());
                for &m in PACKED_ENC_ROWS {
                    let prefix = match prec {
                        rnnt::AdaPrecision::Fp8Row => conformer::append_packed_ada_fp8(
                            conformer_spec(m)?,
                            &layers,
                            n_cu,
                            m,
                            PACKED_MAX_ROWS,
                            conformer::STREAM_POSITION,
                            pos_window,
                        )?,
                        rnnt::AdaPrecision::Bf16 => conformer::append_packed_ada_bf16(
                            conformer_spec(m)?,
                            &layers,
                            n_cu,
                            m,
                            PACKED_MAX_ROWS,
                            conformer::STREAM_POSITION,
                            pos_window,
                        )?,
                        rnnt::AdaPrecision::PlanarQ8 => conformer::append_packed_ada(
                            conformer_spec(m)?,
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
    let hf_ck = match &hf_dir {
        Some(dir) => Some(plowrt::asset::checkpoint::Checkpoint::open(dir)?),
        None => None,
    };
    let q8_planar_map = match ada_prec {
        Some(rnnt::AdaPrecision::Fp8Row) => rnnt::optimize_for_ada_fp8(&mut packets.model),
        Some(rnnt::AdaPrecision::Bf16) => rnnt::optimize_for_ada_bf16(&mut packets.model),
        Some(rnnt::AdaPrecision::PlanarQ8) => rnnt::optimize_for_ada(&mut packets.model),
        None => std::collections::BTreeMap::new(),
    };
    packets.embed_weights(|name| {
        if let Some(&(n_out, k_in)) = q8_planar_map.get(name) {
            if let Some(ck) = &hf_ck {
                if matches!(
                    ada_prec,
                    Some(rnnt::AdaPrecision::Bf16 | rnnt::AdaPrecision::Fp8Row)
                ) {
                    if let Some(f32_vals) = load_hf_f32_linear(ck, name, n_out, k_in)? {
                        return match ada_prec {
                            Some(rnnt::AdaPrecision::Bf16) => pack_f32_to_bf16(&f32_vals),
                            Some(rnnt::AdaPrecision::Fp8Row) => {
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
                    let part = gguf
                        .tensor(&format!("{stem}{suffix}"))
                        .map_err(|e| e.to_string())?;
                    combined.extend_from_slice(part.bytes);
                }
                combined
            } else {
                gguf.tensor(name)
                    .map(|t| t.bytes.to_vec())
                    .map_err(|e| e.to_string())?
            };
            return match ada_prec {
                Some(rnnt::AdaPrecision::Fp8Row) => repack_q8_0_to_row_fp8(&raw, n_out, k_in),
                Some(rnnt::AdaPrecision::Bf16) => repack_q8_0_to_bf16(&raw, n_out, k_in),
                _ => repack_q8_0_to_planar(&raw, n_out, k_in),
            };
        }
        gguf.tensor(name)
            .map(|tensor| tensor.bytes.to_vec())
            .map_err(|error| error.to_string())
    })?;
    let (frontend, filterbank) = plowrt::asr::nemotron::NemotronFrontend::components(&gguf)?;
    packets.embed_log_mel_frontend(
        LogMelSpec {
            sample_rate: frontend.sample_rate.try_into()?,
            fft: frontend.fft.try_into()?,
            window: frontend.window.try_into()?,
            hop: frontend.hop.try_into()?,
            bins: frontend.bins.try_into()?,
            preemphasis: frontend.preemphasis,
            center_window: frontend.center_window,
            periodic_hann: frontend.periodic_hann,
            normalize_per_feature: frontend.normalize_per_feature,
            mask_invalid_frames: frontend.mask_invalid_frames,
            log_guard: frontend.log_guard,
            min_samples: (frontend.sample_rate / 2).try_into()?,
            max_samples: usize::try_from(feature_frames)?
                .checked_mul(frontend.hop)
                .and_then(|samples| samples.checked_sub(1))
                .ok_or("feature capacity overflows")?
                .try_into()?,
        },
        &filterbank,
    )?;
    let frame_transform: Vec<_> = stages
        .iter()
        .map(|stage| {
            [
                stage.kernel,
                stage.stride,
                stage.pad_before,
                stage.pad_after,
            ]
        })
        .collect();
    packets.set_output(nemotron_packet_support::token_output(&gguf, Some(0))?)?;
    let section = packets.pipeline_section_with_frame_transform(
        13087,
        10,
        0,
        feature_frames,
        &frame_transform,
        trailing_encoder_frames,
    )?;
    devgen::install_sidecar_verifier(Box::new(|requests| {
        match lean_verify::call_batch_bound(requests) {
            Ok((certs, verifier)) => Ok(Some((
                certs
                    .iter()
                    .map(serde_json::to_value)
                    .collect::<Result<_, _>>()
                    .map_err(|e| e.to_string())?,
                verifier,
            ))),
            Err(e) if e.is_binary_unusable() => {
                eprintln!("lean checks skipped: {e}");
                Ok(None)
            }
            Err(e) => Err(e.to_string()),
        }
    }));
    // The packet plus `<stem>.lean-checks.json` (logical tensor effects per program).
    devgen::write_sidecar_packet(
        Path::new(&args[3]),
        &packets.model,
        &[section, packets.vocabulary_section()?],
    );
    println!(
        "{}",
        serde_json::json!({
            "driver": "rnnt.greedy.v1",
            "encoder_programs": packets.encoder_programs,
            "frames": frames,
            "feature_frames": feature_frames,
            "feature_frame_capacities": feature_frame_capacities,
            "joint_batch": joint_batch,
            "decode_batch": decode_batch,
            "stream_slots": if chunk_items != 0 { stream_slots } else { 0 },
            "stream_batch": chunk_items,
            "n_cu": n_cu,
            "trailing_encoder_frames": trailing_encoder_frames,
            "output": args[3],
        })
    );
    Ok(())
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

/// Exact IEEE-754 f32 -> FP8 E4M3FN (round-to-nearest-even, saturate to +-448.0).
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
    // E4M3FN: bias = 7, min normal exp = -6, subnormal step = 2^-9
    if exp < -6 {
        // Subnormal: round |v| * 2^9 to nearest even in 0..=8 (8 overflows to min normal 0x08).
        let scaled = clamped.abs() * 512.0;
        let q = scaled.round_ties_even() as u32;
        if q >= 8 {
            return sign | 0x08;
        }
        return sign | (q as u8);
    }
    // Normal: 3 mantissa bits from top of 23-bit mantissa (shift 20), round-to-nearest-even.
    let e_biased = (exp + 7) as u32;
    let frac = mant >> 20;
    let rem = mant & 0xf_ffff;
    let round_up = rem > 0x8_0000 || (rem == 0x8_0000 && (frac & 1) != 0);
    let mut code = (e_biased << 3) | frac;
    if round_up {
        code += 1;
    }
    if code > 0x7e {
        code = 0x7e; // max finite 448.0 (0x7f is NaN in E4M3FN)
    }
    sign | (code as u8)
}

fn f32_to_bf16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let exp = (bits >> 23) & 0xff;
    if exp == 0xff {
        return (bits >> 16) as u16;
    }
    // Round-to-nearest-even to IEEE BF16.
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
    let n = n as usize;
    let k = k as usize;
    if vals.len() != n * k {
        return Err(format!("F32 weight len {} != {}x{}", vals.len(), n, k));
    }
    let scale_off = (n * k + 15) & !15;
    let mut out = vec![0u8; scale_off + n * 4];
    for row in 0..n {
        let src = &vals[row * k..(row + 1) * k];
        let mut rmax = 0.0f32;
        for &v in src {
            rmax = rmax.max(v.abs());
        }
        let scale = rmax / 448.0;
        let inv = if scale > 0.0 { 1.0 / scale } else { 0.0 };
        let dst = &mut out[row * k..(row + 1) * k];
        for i in 0..k {
            dst[i] = f32_to_e4m3fn(src[i] * inv);
        }
        let s_pos = scale_off + row * 4;
        out[s_pos..s_pos + 4].copy_from_slice(&scale.to_le_bytes());
    }
    Ok(out)
}

fn repack_q8_0_to_bf16(raw: &[u8], n: u32, k: u32) -> Result<Vec<u8>, String> {
    if k % 32 != 0 {
        return Err(format!("BF16 repack K={k} is not a multiple of 32"));
    }
    let n = n as usize;
    let k = k as usize;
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

fn read_hf_f32_tensor(
    ck: &plowrt::asset::checkpoint::Checkpoint,
    hf_name: &str,
) -> Result<Option<Vec<f32>>, String> {
    let Some(bytes) = ck.tensor(hf_name) else {
        return Ok(None);
    };
    let dtype = ck
        .dtype(hf_name)
        .ok_or_else(|| format!("missing dtype for {hf_name}"))?;
    match dtype {
        safetensors::Dtype::F32 => {
            if bytes.len() % 4 != 0 {
                return Err(format!("bad F32 byte len for {hf_name}"));
            }
            let vals = bytes
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect();
            Ok(Some(vals))
        }
        safetensors::Dtype::BF16 => {
            if bytes.len() % 2 != 0 {
                return Err(format!("bad BF16 byte len for {hf_name}"));
            }
            let vals = bytes
                .chunks_exact(2)
                .map(|b| f32::from_bits(u32::from(u16::from_le_bytes([b[0], b[1]])) << 16))
                .collect();
            Ok(Some(vals))
        }
        safetensors::Dtype::F16 => {
            if bytes.len() % 2 != 0 {
                return Err(format!("bad F16 byte len for {hf_name}"));
            }
            let vals = bytes
                .chunks_exact(2)
                .map(|b| f16_bits_to_f32(u16::from_le_bytes([b[0], b[1]])))
                .collect();
            Ok(Some(vals))
        }
        other => Err(format!(
            "unsupported HF safetensors dtype {other:?} for {hf_name}"
        )),
    }
}

fn load_hf_f32_linear(
    ck: &plowrt::asset::checkpoint::Checkpoint,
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

fn repack_q8_0_to_row_fp8(raw: &[u8], n: u32, k: u32) -> Result<Vec<u8>, String> {
    if k % 128 != 0 {
        return Err(format!("Ada FP8 K={k} is not a multiple of 128"));
    }
    let n = n as usize;
    let k = k as usize;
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
        let s_pos = scale_off + row * 4;
        out[s_pos..s_pos + 4].copy_from_slice(&scale.to_le_bytes());
    }
    Ok(out)
}

fn repack_q8_0_to_planar(raw: &[u8], n: u32, k: u32) -> Result<Vec<u8>, String> {
    if k % 32 != 0 {
        return Err(format!("Q8_0 K={k} is not a multiple of 32"));
    }
    let n = n as usize;
    let k = k as usize;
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
