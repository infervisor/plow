//! Time one program role of a packet on the CUDA packet runtime (inputs left zeroed):
//! `packet_bench PACKET PIPELINE ROLE [ITERS] [--sweep[=CAPS]]`. With `--sweep` every instruction
//! cap 0..=n_inst (or 0..=CAPS) is timed in this process (JSON lines `{"cap":..,"op":..,"blocks":..,
//! "us":..}`, `op` the instruction cap - 1 adds): the marginal cost of instruction i is
//! us(cap = i + 1) - us(cap = i). With `--each` and ROLE a prefix, every program
//! of the role sequence `ROLE.<n>` is timed alone (JSON lines `{"role":..,"program":..,"us":..}`);
//! with `--seq` the whole sequence is timed as one CUDA graph.
//! `PB_PRE=ROLE,..` runs those programs once first (e.g. the encoder, so a CFM program sees real
//! key lengths instead of zeroed inputs).
//! `PB_STEP_FRAMES=N` fills every `stream.n.K` with N * `lengths.K.rows_per_frame` (a stateful
//! codec step of N frames per item instead of zero-length items). `--sweep` lines carry the op.
//! `--seq --attention-prefix-padding=ROWS,SKIP` uses a dense suffix for padded joint attention.
//! `--seq --active-prefix-rows=N` times a rectangular block with a partially filled prefix.
//! `--seq --range=START..END` runs the prefix once and times only the half-open range.

#[cfg(not(feature = "cuda"))]
fn main() {
    eprintln!("packet_bench requires --features cuda");
}

#[cfg(feature = "cuda")]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use plowrt::exec::gpu::packet_exec::CudaPacketRuntime;
    use plowrt::exec::packet_runtime::{PacketAsset, PacketRuntime};
    let args: Vec<String> = std::env::args().collect();
    let sweep = args
        .iter()
        .any(|a| a == "--sweep" || a.starts_with("--sweep="));
    let caps: Option<usize> = args
        .iter()
        .find_map(|a| a.strip_prefix("--sweep="))
        .map(str::parse)
        .transpose()?;
    let each = args.iter().any(|a| a == "--each");
    let sequence = args.iter().any(|a| a == "--seq");
    let range = args.iter().find_map(|a| a.strip_prefix("--range="));
    if (each && sequence) || ((each || sequence) && sweep) {
        return Err("choose one of --each, --seq, or --sweep".into());
    }
    if range.is_some() && !sequence {
        return Err("--range requires --seq".into());
    }
    let pos: Vec<&String> = args
        .iter()
        .skip(1)
        .filter(|a| !a.starts_with("--"))
        .collect();
    if !(3..=4).contains(&pos.len()) {
        return Err(
            "usage: packet_bench PACKET PIPELINE ROLE [ITERS] [--sweep[=CAPS]|--each|--seq [--range=START..END]]".into(),
        );
    }
    let path = std::path::Path::new(pos[0]);
    let iters: usize = pos.get(3).map_or(Ok(50), |s| s.parse())?;
    if iters == 0 {
        return Err("iteration count must be positive".into());
    }
    let image = plowrt::asset::packet_image::PacketImage::open(path)?;
    let mut rt = CudaPacketRuntime::load(path, 0)?;
    let asset = PacketAsset::load(path)?;
    drop(image);
    // PIPELINE is a pipeline name or its driver (`codec.v1`).
    let pipeline = asset
        .bind(pos[1], &rt)
        .or_else(|_| asset.bind_driver(pos[1], &rt))?;
    let active = args
        .iter()
        .find_map(|a| a.strip_prefix("--active-prefix-rows="))
        .map(str::parse::<u32>)
        .transpose()?;
    let prefix = if let Some(active) = active {
        if !sequence || range.is_some() {
            return Err(
                "--active-prefix-rows requires the complete declared prefix sequence".into(),
            );
        }
        let (stage, capacity) = pipeline
            .image_prefix_stage(pos[2])
            .ok_or("no rectangular prefix sequence")?;
        Some((stage, capacity, active))
    } else {
        None
    };
    let padding = args
        .iter()
        .find_map(|a| a.strip_prefix("--attention-prefix-padding="));
    let padding = if let Some(value) = padding {
        if !sequence || prefix.is_some() || range.is_some() {
            return Err("padded attention requires the complete dense sequence".into());
        }
        let (rows, skip) = value
            .split_once(',')
            .ok_or("expected TOTAL_ROWS,SKIP_ROWS")?;
        Some((rows.parse::<u32>()?, skip.parse::<u32>()?))
    } else {
        None
    };
    if each {
        for (n, program) in pipeline.program_sequence(pos[2])?.into_iter().enumerate() {
            for _ in 0..3 {
                rt.run(program)?;
            }
            let mut us: Vec<f64> = (0..iters)
                .map(|_| rt.run(program).map(|_| rt.last_run_us()))
                .collect::<Result<_, _>>()?;
            us.sort_by(f64::total_cmp);
            println!(
                "{{\"role\":\"{}.{n}\",\"program\":{program},\"us\":{:.2}}}",
                pos[2],
                us[iters / 2]
            );
        }
        return Ok(());
    }
    if sequence {
        // The whole role sequence `ROLE.<n>` as one CUDA graph (inputs zeroed).
        let mut programs = pipeline.program_sequence(pos[2])?;
        if let Some(range) = range {
            let (start, end) = range
                .split_once("..")
                .ok_or("expected --range=START..END")?;
            let start: usize = start.parse()?;
            let end: usize = end.parse()?;
            if start >= end || end > programs.len() {
                return Err("empty or out-of-bounds program range".into());
            }
            if start > 0 {
                rt.run_sequence(&programs[..start])?;
            }
            programs = programs[start..end].to_vec();
        }
        if let Some((rows, skip)) = padding {
            rt.set_attention_prefix_padding(&programs, rows, skip)?;
        }
        let run = |rt: &mut CudaPacketRuntime| -> Result<(), Box<dyn std::error::Error>> {
            if let Some((stage, capacity, active)) = prefix {
                if !rt.try_run_image_prefix(&programs, stage, capacity, active)? {
                    return Err("unsupported compact prefix".into());
                }
            } else {
                rt.run_sequence(&programs)?;
            }
            Ok(())
        };
        for _ in 0..3 {
            run(&mut rt)?;
        }
        let mut us = Vec::with_capacity(iters);
        let mut wall_us = Vec::with_capacity(iters);
        let mut host_extra_us = Vec::with_capacity(iters);
        for _ in 0..iters {
            let start = std::time::Instant::now();
            run(&mut rt)?;
            let wall = start.elapsed().as_secs_f64() * 1e6;
            let device = rt.last_run_us();
            us.push(device);
            wall_us.push(wall);
            host_extra_us.push(wall - device);
        }
        us.sort_by(f64::total_cmp);
        wall_us.sort_by(f64::total_cmp);
        host_extra_us.sort_by(f64::total_cmp);
        let linear: Vec<_> = programs
            .iter()
            .copied()
            .filter(|&i| rt.uses_bf16_projection(i))
            .collect();
        let mut result = serde_json::json!({"role": pos[2], "programs": programs.len(), "program_indices": &programs, "us": (us[iters/2]*100.).round()/100.});
        if let Some((rows, skip)) = padding {
            result["attention_padding"] = serde_json::json!({"rows": rows, "skip": skip});
        }
        let private: Vec<_> = programs
            .iter()
            .copied()
            .filter(|&i| rt.elides_intermediates(i))
            .collect();
        if !private.is_empty() {
            result["elided_intermediate_programs"] = serde_json::json!(private);
        }
        let swiglu_consumers: Vec<_> = programs
            .iter()
            .enumerate()
            .filter(|(pos, _)| rt.uses_swiglu_packed_input(&programs, *pos))
            .map(|(_, &index)| index)
            .collect();
        if !swiglu_consumers.is_empty() {
            result["swiglu_packed_inputs"] = serde_json::json!(swiglu_consumers);
        }
        let attention_projections: Vec<_> = programs
            .iter()
            .copied()
            .enumerate()
            .filter_map(|(pos, i)| rt.uses_sdpa_projection(&programs, pos).then_some(i))
            .collect();
        if !attention_projections.is_empty() {
            result["sdpa_projection_programs"] = serde_json::json!(attention_projections);
        }
        let expansions: Vec<_> = programs
            .iter()
            .copied()
            .enumerate()
            .filter_map(|(pos, i)| rt.uses_bf16_swiglu_expansion(&programs, pos).then_some(i))
            .collect();
        if !expansions.is_empty() {
            result["bf16_swiglu_expansions"] = serde_json::json!(expansions);
        }
        let packed_only: Vec<_> = programs
            .iter()
            .enumerate()
            .filter(|(pos, _)| rt.uses_packed_only_swiglu(&programs, *pos))
            .map(|(_, &consumer)| consumer - 1)
            .collect();
        if !packed_only.is_empty() {
            result["packed_only_swiglu_programs"] = serde_json::json!(packed_only);
        }
        let only_gelu: Vec<_> = programs
            .iter()
            .enumerate()
            .filter(|(pos, _)| rt.uses_packed_only_gelu(&programs, *pos))
            .map(|(_, &consumer)| consumer - 1)
            .collect();
        if !only_gelu.is_empty() {
            result["packed_only_gelu_programs"] = serde_json::json!(only_gelu);
        }
        let gelu_consumers: Vec<_> = programs
            .iter()
            .enumerate()
            .filter(|(pos, _)| rt.uses_gelu_packed_input(&programs, *pos))
            .map(|(_, &index)| index)
            .collect();
        if !gelu_consumers.is_empty() {
            result["gelu_packed_inputs"] = serde_json::json!(gelu_consumers);
        }
        let reused: Vec<_> = programs
            .iter()
            .enumerate()
            .filter(|(pos, _)| rt.reuses_projection_input(&programs, *pos))
            .map(|(_, &index)| index)
            .collect();
        if !reused.is_empty() {
            result["reused_bf16_inputs"] = serde_json::json!(reused);
        }
        let joined: Vec<_> = programs
            .iter()
            .enumerate()
            .filter(|(pos, _)| rt.uses_joined_sdpa(&programs, *pos))
            .map(|(_, &i)| i)
            .collect();
        if !joined.is_empty() {
            result["joined_sdpa_programs"] = serde_json::json!(joined);
        }
        let narrow: Vec<_> = programs
            .iter()
            .enumerate()
            .filter(|(pos, _)| rt.uses_narrow_join(&programs, *pos))
            .map(|(_, &i)| i)
            .collect();
        if !narrow.is_empty() {
            result["narrow_join_programs"] = serde_json::json!(narrow);
        }
        let mut kv_joined: Vec<_> = programs
            .iter()
            .enumerate()
            .filter(|(pos, _)| rt.uses_kv_joined_sdpa(&programs, *pos))
            .map(|(_, &i)| i)
            .collect();
        if let Some((_, _, active)) = prefix {
            result["active_prefix_rows"] = active.into();
            result["compact_sdpa_programs"] = serde_json::json!(programs
                .iter()
                .copied()
                .filter(|&i| rt.uses_bf16_sdpa(i))
                .collect::<Vec<_>>());
            kv_joined.retain(|&i| rt.can_join_active_rows(i, active));
        }
        if !kv_joined.is_empty() {
            result["kv_joined_sdpa_programs"] = serde_json::json!(kv_joined);
        }
        let split: Vec<_> = programs
            .iter()
            .enumerate()
            .filter(|(pos, _)| rt.uses_split_sdpa(&programs, *pos))
            .map(|(_, &i)| i)
            .collect();
        if !split.is_empty() {
            result["split_sdpa_programs"] = serde_json::json!(split);
        }
        let copies: Vec<_> = programs
            .iter()
            .copied()
            .filter(|&i| {
                rt.uses_d2d_copy(i)
                    && !joined.iter().any(|&sdpa| i < sdpa && sdpa - i <= 6)
                    && !kv_joined.iter().any(|&sdpa| i < sdpa && sdpa - i <= 4)
                    && !split.iter().any(|&sdpa| i == sdpa + 2 || i == sdpa + 3)
            })
            .collect();
        if !copies.is_empty() {
            result["d2d_copy_programs"] = serde_json::json!(copies);
        }
        result["wall_us"] = serde_json::json!(wall_us[iters / 2]);
        result["wall_minus_gpu_us"] = serde_json::json!(host_extra_us[iters / 2]);
        if !linear.is_empty() {
            result["bf16_projection_programs"] = serde_json::json!(linear);
        }
        let patches: Vec<_> = programs
            .iter()
            .copied()
            .filter(|&i| rt.uses_vision_patch_conv(i))
            .collect();
        if !patches.is_empty() {
            result["vision_patch_conv_programs"] = serde_json::json!(patches);
        }
        let split_bias: Vec<_> = programs
            .iter()
            .copied()
            .filter(|&i| rt.uses_split_bias_projection(i))
            .collect();
        if !split_bias.is_empty() {
            result["split_bias_projection_programs"] = serde_json::json!(split_bias);
        }
        let language_rms: Vec<_> = programs
            .iter()
            .copied()
            .filter(|&i| rt.uses_language_rms(i))
            .collect();
        if !language_rms.is_empty() {
            result["language_rms_programs"] = serde_json::json!(language_rms);
        }
        let causal: Vec<_> = programs
            .iter()
            .copied()
            .filter(|&i| rt.uses_causal_sdpa(i))
            .collect();
        if !causal.is_empty() {
            result["causal_sdpa_programs"] = serde_json::json!(causal);
        }
        let grouped: Vec<_> = programs
            .iter()
            .copied()
            .filter(|&i| rt.uses_masked_gqa(i))
            .collect();
        if !grouped.is_empty() {
            result["masked_gqa_programs"] = serde_json::json!(grouped);
        }
        let vector_rms: Vec<_> = programs
            .iter()
            .copied()
            .filter(|&i| rt.uses_vector_rms(i))
            .collect();
        if !vector_rms.is_empty() {
            result["vector_rms_programs"] = serde_json::json!(vector_rms);
        }
        let softmax: Vec<_> = programs
            .iter()
            .copied()
            .filter(|&i| rt.uses_spatial_softmax(i))
            .collect();
        if !softmax.is_empty() {
            result["bf16_spatial_softmax_programs"] = serde_json::json!(softmax);
        }
        let shortcuts: Vec<_> = programs
            .iter()
            .copied()
            .filter(|&i| rt.uses_shortcut_add(i))
            .collect();
        if !shortcuts.is_empty() {
            result["shortcut_add_programs"] = serde_json::json!(shortcuts);
        }
        let channel_norms: Vec<_> = programs
            .iter()
            .copied()
            .filter(|&i| rt.uses_channel_norm(i))
            .collect();
        if !channel_norms.is_empty() {
            result["channel_norm_programs"] = serde_json::json!(channel_norms);
        }
        let norms: Vec<_> = programs
            .iter()
            .copied()
            .filter(|&i| rt.uses_spatial_norm(i))
            .collect();
        if !norms.is_empty() {
            result["spatial_group_norm_programs"] = serde_json::json!(norms);
        }
        let rounded: Vec<_> = programs
            .iter()
            .copied()
            .filter(|&i| rt.uses_rounded_conv(i))
            .collect();
        if !rounded.is_empty() {
            result["rounded_conv_programs"] = serde_json::json!(rounded);
        }
        let joint_residual: Vec<_> = programs
            .iter()
            .copied()
            .filter(|&i| rt.uses_joint_residual(i))
            .collect();
        if !joint_residual.is_empty() {
            result["joint_residual_programs"] = serde_json::json!(joint_residual);
        }
        let conv: Vec<_> = programs
            .iter()
            .copied()
            .filter(|&i| rt.uses_upsample_conv(i))
            .collect();
        if !conv.is_empty() {
            result["upsample_conv_programs"] = serde_json::json!(conv);
        }
        let sdpa: Vec<_> = programs
            .iter()
            .copied()
            .filter(|&i| rt.uses_bf16_sdpa(i))
            .collect();
        let lm: Vec<_> = programs
            .iter()
            .copied()
            .filter(|&i| rt.uses_layer_mod(i))
            .collect();
        if !lm.is_empty() {
            result["layer_mod_programs"] = serde_json::json!(lm);
        }
        let row_bias: Vec<_> = programs
            .iter()
            .copied()
            .filter(|&p| rt.uses_row_bias(p))
            .collect();
        if !row_bias.is_empty() {
            result["row_bias_programs"] = serde_json::json!(row_bias);
        }
        let split_mod: Vec<_> = programs
            .iter()
            .copied()
            .filter(|&i| rt.uses_split_modulation(i))
            .collect();
        if !split_mod.is_empty() {
            result["split_modulation_programs"] = serde_json::json!(split_mod);
        }
        let gated_skip: Vec<_> = programs
            .iter()
            .copied()
            .filter(|&i| rt.uses_gated_skip(i))
            .collect();
        if !gated_skip.is_empty() {
            result["gated_skip_programs"] = serde_json::json!(gated_skip);
        }
        let row_mod: Vec<_> = programs
            .iter()
            .copied()
            .filter(|&i| rt.uses_row_mod(i))
            .collect();
        if !row_mod.is_empty() {
            result["row_mod_programs"] = serde_json::json!(row_mod);
        }
        let round: Vec<_> = programs
            .iter()
            .copied()
            .filter(|&i| rt.uses_round_bf16(i) && !split.iter().any(|&sdpa| i == sdpa + 1))
            .collect();
        if !round.is_empty() {
            result["round_bf16_programs"] = serde_json::json!(round);
        }
        let direct: Vec<_> = programs
            .iter()
            .enumerate()
            .filter(|(pos, _)| rt.uses_direct_qkv(&programs, *pos))
            .map(|(_, &program)| program)
            .collect();
        if !direct.is_empty() {
            result["direct_qkv_programs"] = serde_json::json!(direct);
        }
        let block_output_only: Vec<_> = programs
            .iter()
            .enumerate()
            .filter(|(pos, _)| rt.uses_block_output_only(&programs, *pos))
            .map(|(_, &i)| i)
            .collect();
        if !block_output_only.is_empty() {
            result["block_output_only_programs"] = serde_json::json!(block_output_only);
        }
        let rms_rotary: Vec<_> = programs
            .iter()
            .enumerate()
            .filter(|(pos, _)| rt.uses_rms_rotary(&programs, *pos))
            .map(|(_, &program)| program)
            .collect();
        if !rms_rotary.is_empty() {
            result["rms_rotary_programs"] = serde_json::json!(rms_rotary);
        }
        let rotary_only: Vec<_> = programs
            .iter()
            .enumerate()
            .filter(|(pos, _)| rt.uses_rotary_only(&programs, *pos))
            .map(|(_, &program)| program)
            .collect();
        if !rotary_only.is_empty() {
            result["rotary_only_programs"] = serde_json::json!(rotary_only);
        }
        let round_rms: Vec<_> = programs
            .iter()
            .copied()
            .filter(|&i| rt.uses_round_rms(i))
            .collect();
        if !round_rms.is_empty() {
            result["round_rms_programs"] = serde_json::json!(round_rms);
        }
        let qkv: Vec<_> = programs
            .iter()
            .copied()
            .filter(|&i| rt.uses_qkv_norm(i))
            .collect();
        if !qkv.is_empty() {
            result["qkv_norm_programs"] = serde_json::json!(qkv);
        }
        let swiglu: Vec<_> = programs
            .iter()
            .copied()
            .filter(|&i| rt.uses_swiglu(i))
            .collect();
        if !swiglu.is_empty() {
            result["swiglu_programs"] = serde_json::json!(swiglu);
        }
        let f32_gate: Vec<_> = programs
            .iter()
            .copied()
            .filter(|&i| rt.uses_swiglu_f32_gate(i))
            .collect();
        if !f32_gate.is_empty() {
            result["swiglu_f32_gate_programs"] = serde_json::json!(f32_gate);
        }
        let bias_gelu: Vec<_> = programs
            .iter()
            .copied()
            .filter(|&i| rt.uses_bias_gelu(i))
            .collect();
        if !bias_gelu.is_empty() {
            result["bias_gelu_programs"] = serde_json::json!(bias_gelu);
        }
        let rotary: Vec<_> = programs
            .iter()
            .copied()
            .filter(|&i| rt.uses_rotary_pairs(i))
            .collect();
        if !rotary.is_empty() {
            result["rotary_pairs_programs"] = serde_json::json!(rotary);
        }
        let fa3: Vec<_> = sdpa
            .iter()
            .copied()
            .filter(|i| {
                let role = format!(
                    "{}{i}",
                    plow_asset::packet_pipeline::CUDA_SDPA_EDIT_FA3_BF16
                );
                pipeline.program(&role).ok() == Some(*i)
            })
            .collect();
        if !fa3.is_empty() {
            result["joint_fa3_programs"] = serde_json::json!(fa3);
        }
        if !sdpa.is_empty() {
            result["bf16_sdpa_programs"] = serde_json::json!(sdpa);
        }
        println!("{result}");
        return Ok(());
    }
    let program = pipeline.program(pos[2])?;
    if let Ok(n) = std::env::var("PB_STEP_FRAMES") {
        let n: u32 = n.parse()?;
        for k in 0..pipeline.parameter("lengths.count")? {
            let rpf = pipeline.parameter(&format!("lengths.{k}.rows_per_frame"))? as u32;
            let t = pipeline.tensor(&format!("stream.n.{k}"))?;
            rt.write_tensor(t, bytemuck::cast_slice(&vec![n * rpf; t.bytes / 4]))?;
        }
    }
    if let Ok(pre) = std::env::var("PB_PRE") {
        for role in pre.split(',') {
            rt.run(pipeline.program(role)?)?;
        }
    }
    let mut time = |rt: &mut CudaPacketRuntime| -> Result<f64, Box<dyn std::error::Error>> {
        for _ in 0..3 {
            rt.run(program)?;
        }
        let mut us = Vec::with_capacity(iters);
        for _ in 0..iters {
            rt.run(program)?;
            us.push(rt.last_run_us());
        }
        us.sort_by(f64::total_cmp);
        Ok(us[iters / 2])
    };
    if sweep {
        let raw = std::fs::read(path)?;
        let insts =
            std::mem::take(&mut plowrt::asset::devblob::DevBlob::parse(&raw)?.progs[program].insts);
        for cap in 0..=caps.map_or(insts.len(), |c| c.min(insts.len())) {
            rt.set_debug_max_inst(cap as u32)?;
            let (op, blocks, i, j) =
                cap.checked_sub(1)
                    .map_or((String::new(), 0, [0; 8], [0; 3]), |k| {
                        let op = insts[k].op;
                        let name = packet::dev::DevOp::from_u16(op).map(|o| format!("{o:?}"));
                        (
                            name.unwrap_or_else(|| op.to_string()),
                            insts[k].blocks,
                            insts[k].i,
                            insts[k].fj,
                        )
                    });
            println!(
                "{{\"cap\":{cap},\"op\":\"{op}\",\"blocks\":{blocks},\"i\":{i:?},\"fj\":{j:?},\"us\":{:.2}}}",
                time(&mut rt)?
            );
        }
        rt.set_debug_max_inst(u32::MAX)?;
    }
    let us = time(&mut rt)?;
    println!("role={} program={program} median_us={us:.1}", pos[2]);
    Ok(())
}
