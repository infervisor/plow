//! VoxCPM2 48 kHz causal AudioVAE V2 decoder lowered to `audiovae.pkt`.
//!
//! Streaming causal decoder: each `step.b{B}.f4` program decodes `B` active utterances' 4-frame
//! latent patches (`[B, 4, 64]` f32 -> `[B, 7680]` f32 @ 48 kHz = 160 ms) while carrying exact
//! per-slot causal convolution states via `StreamTailF32`.

use std::collections::BTreeMap;

use crate::codec::{fused_conv, p_handle, to_phase_major, Conv};
use crate::pipeline::{
    Activation, Emitted, PacketPrefix, StageProgram, StreamTailF32Mode, StreamTailF32Stage,
    TensorRef, UnaryF32Stage,
};
use crate::rewrite_lower::ConvFusions;

pub const PIPELINE: &str = "voxcpm.audiovae.v1";
pub const STREAM_SLOTS: u32 = 513;
pub const PATCH_FRAMES: u32 = 4;
pub const STEP_BATCHES: &[u32] = &[1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 40, 48, 64];

struct BlockCfg {
    cin: u32,
    cout: u32,
    stride: u32,
    kernel: u32,
    dilations: Vec<u32>,
    groups: u32,
}

struct EncCfg {
    sampling_rate: u32,
    frame_samples: u32,
    channels: u32,
    blocks: Vec<BlockCfg>,
}

struct VaeConfig {
    sampling_rate: u32,
    frame_samples: u32,
    patch_size: u32,
    latent_dim: u32,
    channels: u32,
    depthwise: bool,
    blocks: Vec<BlockCfg>,
    encoder: Option<EncCfg>,
}

impl VaeConfig {
    fn parse(v: &serde_json::Value) -> Result<Self, String> {
        let u = |v: &serde_json::Value, k: &str| -> Result<u32, String> {
            v[k].as_u64()
                .and_then(|x| u32::try_from(x).ok())
                .ok_or_else(|| format!("voxcpm audiovae config: {k}"))
        };
        let parse_blocks = |arr: &serde_json::Value| -> Result<Vec<BlockCfg>, String> {
            arr.as_array()
                .ok_or("voxcpm audiovae config: blocks")?
                .iter()
                .map(|b| {
                    let dilations = b["dilations"]
                        .as_array()
                        .ok_or("voxcpm audiovae config: dilations")?
                        .iter()
                        .filter_map(|x| x.as_u64().map(|x| x as u32))
                        .collect();
                    Ok(BlockCfg {
                        cin: u(b, "cin")?,
                        cout: u(b, "cout")?,
                        stride: u(b, "stride")?,
                        kernel: u(b, "kernel")?,
                        dilations,
                        groups: u(b, "groups")?,
                    })
                })
                .collect()
        };
        let blocks = parse_blocks(&v["blocks"])?;
        let encoder = if v["encoder"].is_object() {
            let ev = &v["encoder"];
            Some(EncCfg {
                sampling_rate: u(ev, "sampling_rate")?,
                frame_samples: u(ev, "frame_samples")?,
                channels: u(ev, "channels")?,
                blocks: parse_blocks(&ev["blocks"])?,
            })
        } else {
            None
        };
        Ok(Self {
            sampling_rate: u(v, "sampling_rate")?,
            frame_samples: u(v, "frame_samples")?,
            patch_size: u(v, "patch_size")?,
            latent_dim: u(v, "latent_dim")?,
            channels: u(v, "channels")?,
            depthwise: v["depthwise"].as_bool().unwrap_or(true),
            blocks,
            encoder,
        })
    }
}

struct EncIo {
    pcm: u32,
    latent: u32,
    io: StreamIo,
}

struct StreamIo {
    slot: u32,
    pos: u32,
    n: Vec<u32>,
    slots: u32,
}

fn carry(
    p: &mut StageProgram,
    io: &StreamIo,
    scale: usize,
    x: u32,
    dep: Option<u32>,
    state: &str,
    batch: u32,
    rows: u32,
    tail: u32,
    cols: u32,
) -> Result<Emitted, String> {
    let stage = |mode| StreamTailF32Stage {
        mode,
        state: TensorRef::Named(state),
        slot: io.slot,
        n: io.n[scale],
        items: batch,
        slots: io.slots,
        tail,
        rows,
        cols,
        z_cols: cols,
        z_col0: 0,
    };
    let deps: Vec<u32> = dep.into_iter().collect();
    let g = p.stream_tail_f32(
        &deps,
        stage(StreamTailF32Mode::Gather {
            output: TensorRef::Named("act.vae.z"),
            src: x,
            pos: io.pos,
            src_stride: cols,
        }),
    )?;
    let s = p.stream_tail_f32(&[g.done], stage(StreamTailF32Mode::Store { z: g.output }))?;
    Ok(Emitted {
        output: g.output,
        done: s.done,
    })
}

/// Lower prepared VoxCPM2 AudioVAE V2 (`scripts/tts/voxcpm2_prep.py` `<out>/audiovae`) to
/// `(Model, SectionData)` for `audiovae.pkt`.
pub fn lower_voxcpm_audiovae(
    dir: &std::path::Path,
    n_cu: u32,
    target: u32,
) -> Result<(packet::devbuild::Model, packet::devbuild::SectionData), String> {
    lower_voxcpm_audiovae_with_sites(dir, n_cu, target, crate::whole_graph_audio_sites().0)
}

/// The convs with a direct kernel entry, on the part that has one, when the recipe asks for them.
fn isolate_direct_convs(p: &mut StageProgram) {
    let ada = p.target() == packet::devbuild::gpu_fingerprint("sm_89");
    if ada && crate::emit_config::active().codec_conv_object.is_some() {
        p.isolate_depthwise();
    }
}

pub fn lower_voxcpm_audiovae_with_sites(
    dir: &std::path::Path,
    n_cu: u32,
    target: u32,
    rewrite: Option<&crate::RewriteSites>,
) -> Result<(packet::devbuild::Model, packet::devbuild::SectionData), String> {
    let cfg = VaeConfig::parse(
        &serde_json::from_slice(
            &std::fs::read(dir.join("config.json"))
                .map_err(|e| format!("{}: {e}", dir.display()))?,
        )
        .map_err(|e| format!("voxcpm audiovae config: {e}"))?,
    )?;
    let upsample: u32 = cfg.blocks.iter().map(|b| b.stride).product();
    if upsample != cfg.frame_samples || !cfg.depthwise {
        return Err(format!(
            "voxcpm audiovae: unsupported geometry (upsample={upsample}, frame_samples={}, depthwise={})",
            cfg.frame_samples, cfg.depthwise
        ));
    }
    let frames = PATCH_FRAMES;
    let bmax = STEP_BATCHES.iter().copied().max().unwrap_or(1);
    let stages = cfg.blocks.len() + 1;

    let mut builder = packet::devbuild::Builder::new(n_cu);
    builder.set_tensor_dedup(true);

    let latent = builder.tensor(
        "in.vae.latent",
        u64::from(bmax) * u64::from(frames) * u64::from(cfg.latent_dim) * 4,
    );
    let slot = builder.tensor("in.vae.slot", u64::from(bmax) * 4);
    let pos = builder.tensor("in.vae.pos", u64::from(bmax) * 4);
    let n_handles: Vec<u32> = (0..stages)
        .map(|k| builder.tensor(&format!("in.vae.n.{k}"), u64::from(bmax) * 4))
        .collect();

    // Size shared activation buffers from the largest batch/resolution.
    let mut rows = frames;
    let mut widest = u64::from(bmax) * u64::from(rows) * u64::from(cfg.channels);
    let mut widest_z = u64::from(bmax) * u64::from(rows + 6) * u64::from(cfg.latent_dim);
    builder.tensor(
        "st.vae.in_dw",
        u64::from(STREAM_SLOTS) * 6 * u64::from(cfg.latent_dim) * 4,
    );
    for (i, b) in cfg.blocks.iter().enumerate() {
        widest_z = widest_z.max(u64::from(bmax) * u64::from(rows + 1) * u64::from(b.cin));
        builder.tensor(
            &format!("st.vae.b{i}.up"),
            u64::from(STREAM_SLOTS) * u64::from(b.cin) * 4,
        );
        rows *= b.stride;
        widest = widest.max(u64::from(bmax) * u64::from(rows) * u64::from(b.cout));
        for (r, &d) in b.dilations.iter().enumerate() {
            let tail = 6 * d;
            widest_z = widest_z.max(u64::from(bmax) * u64::from(rows + tail) * u64::from(b.cout));
            builder.tensor(
                &format!("st.vae.b{i}.r{r}.c0"),
                u64::from(STREAM_SLOTS) * u64::from(tail) * u64::from(b.cout) * 4,
            );
        }
    }
    let out_cin = cfg.blocks.last().map(|b| b.cout).unwrap_or(32);
    widest_z = widest_z.max(u64::from(bmax) * u64::from(rows + 6) * u64::from(out_cin));
    builder.tensor(
        "st.vae.out_conv",
        u64::from(STREAM_SLOTS) * 6 * u64::from(out_cin) * 4,
    );

    // Optional streaming 1-patch 16 kHz CausalEncoder state & I/O tensors (for voice cloning).
    let enc_io = if let Some(enc) = &cfg.encoder {
        let enc_stages = enc.blocks.len() + 1;
        let enc_pcm = builder.tensor(
            "in.enc.pcm",
            u64::from(frames) * u64::from(enc.frame_samples) * 4,
        );
        let enc_latent = builder.tensor(
            "out.enc.latent",
            u64::from(frames) * u64::from(cfg.latent_dim) * 4,
        );
        let enc_slot = builder.tensor("in.enc.slot", 4);
        let enc_pos = builder.tensor("in.enc.pos", 4);
        let enc_n: Vec<u32> = (0..enc_stages)
            .map(|k| builder.tensor(&format!("in.enc.n.{k}"), 4))
            .collect();
        let mut erows = frames * enc.frame_samples;
        widest = widest.max(u64::from(erows) * u64::from(enc.channels));
        widest_z = widest_z.max(u64::from(erows + 6));
        builder.tensor("st.enc.in", 6 * 4);
        for (i, b) in enc.blocks.iter().enumerate() {
            for (r, &d) in b.dilations.iter().enumerate() {
                let tail = 6 * d;
                widest_z = widest_z.max(u64::from(erows + tail) * u64::from(b.cin));
                builder.tensor(
                    &format!("st.enc.b{i}.r{r}.c0"),
                    u64::from(tail) * u64::from(b.cin) * 4,
                );
            }
            let d_tail = b.stride;
            widest_z = widest_z.max(u64::from(erows + d_tail) * u64::from(b.cin));
            builder.tensor(
                &format!("st.enc.b{i}.down"),
                u64::from(d_tail) * u64::from(b.cin) * 4,
            );
            erows /= b.stride;
            widest = widest.max(u64::from(erows) * u64::from(b.cout));
        }
        let fc_cin = enc.blocks.last().map(|b| b.cout).unwrap_or(2048);
        widest_z = widest_z.max(u64::from(erows + 2) * u64::from(fc_cin));
        builder.tensor("st.enc.fc_mu", 2 * u64::from(fc_cin) * 4);
        Some(EncIo {
            pcm: enc_pcm,
            latent: enc_latent,
            io: StreamIo {
                slot: enc_slot,
                pos: enc_pos,
                n: enc_n,
                slots: 1,
            },
        })
    } else {
        None
    };

    for name in ["act.vae.a", "act.vae.b", "act.vae.c", "act.vae.s"] {
        builder.tensor(name, widest * 4);
    }
    builder.tensor("act.vae.z", widest_z * 4);
    let pcm = builder.tensor(
        "out.vae.pcm",
        u64::from(bmax) * u64::from(frames) * u64::from(cfg.frame_samples) * 4,
    );

    let model = packet::devbuild::Model {
        n_cu,
        target,
        tensors: builder.tensors(),
        progs: Vec::new(),
        kv_row_insts: Vec::new(),
        prog_t: Vec::new(),
        gen: Vec::new(),
    };
    let mut prefix = PacketPrefix {
        model,
        programs: Vec::new(),
        input: latent,
        output: pcm,
        input_shape: vec![
            u64::from(bmax),
            u64::from(frames),
            u64::from(cfg.latent_dim),
        ],
    };

    let io = StreamIo {
        slot,
        pos,
        n: n_handles.clone(),
        slots: STREAM_SLOTS,
    };

    let mut roles = BTreeMap::new();
    for &batch in STEP_BATCHES {
        let prog_idx = prefix.model.progs.len() as u32;
        prefix = emit_step_program(prefix, &cfg, batch, frames, latent, pcm, &io, rewrite)?;
        roles.insert(format!("step.b{batch}.f{frames}"), prog_idx);
    }
    if let (Some(enc), Some(eio)) = (&cfg.encoder, &enc_io) {
        let prog_idx = prefix.model.progs.len() as u32;
        prefix = emit_encode_program(prefix, &cfg, enc, frames, eio, rewrite)?;
        roles.insert(format!("enc.f{frames}"), prog_idx);
    }

    // Bind weights from safetensors (phase-major repack for ConvTranspose1d, concat [a0|a1] for dual Snake).
    let reader = crate::checkpoint::TensorReader::open(dir)?;
    for tensor in &mut prefix.model.tensors {
        let Some(name) = tensor.name.strip_prefix("w.") else {
            continue;
        };
        let (dtype, mut bytes) = match name.strip_suffix(".a01") {
            Some(unit) => {
                let (d0, mut a0) = reader.read(&format!("{unit}.a0"))?;
                let (d1, a1) = reader.read(&format!("{unit}.a1"))?;
                if d0 != d1 {
                    return Err(format!("{unit}: a0 {d0} and a1 {d1} differ"));
                }
                a0.extend_from_slice(&a1);
                (d0, a0)
            }
            None => match name.strip_suffix(".sr_snake") {
                Some(blk) => {
                    let (ds, mut s) = reader.read(&format!("{blk}.sr_scale"))?;
                    let (db, b) = reader.read(&format!("{blk}.sr_bias"))?;
                    let (da, a) = reader.read(&format!("{blk}.snake"))?;
                    if ds != db || ds != da {
                        return Err(format!("{blk}: sr_scale/sr_bias/snake dtypes differ"));
                    }
                    s.extend_from_slice(&b);
                    s.extend_from_slice(&a);
                    (ds, s)
                }
                None => reader.read(name)?,
            },
        };
        if let Some(b) = cfg
            .blocks
            .iter()
            .enumerate()
            .find(|(i, _)| name == format!("b{i}.up.weight"))
            .map(|(_, b)| b)
        {
            if b.cin % 4 == 0 && b.cout >= 16 {
                bytes = to_phase_major(&bytes, b.cin, b.cout, b.kernel, b.stride);
            }
        }
        if dtype != "F32" || bytes.len() as u64 != tensor.bytes {
            return Err(format!(
                "voxcpm audiovae weight {name}: {dtype} {} B, expected F32 {} B",
                bytes.len(),
                tensor.bytes
            ));
        }
        tensor.init = Some(bytes);
    }

    let section = build_pipeline_section(
        &prefix,
        &cfg,
        roles,
        &io,
        enc_io.as_ref(),
        latent,
        pcm,
        bmax,
        frames,
    )?;
    Ok((prefix.model, section))
}

#[allow(clippy::too_many_arguments)]
fn emit_step_program(
    prefix: PacketPrefix,
    cfg: &VaeConfig,
    batch: u32,
    frames: u32,
    latent: u32,
    pcm: u32,
    io: &StreamIo,
    rewrite: Option<&crate::RewriteSites>,
) -> Result<PacketPrefix, String> {
    let mut p = prefix.program();
    let fuse = ConvFusions(rewrite);
    let mut rows = frames;

    let base_conv = |output: &'static str,
                     weight: String,
                     bias: String,
                     in_rows: u32,
                     cin: u32,
                     cout: u32,
                     kernel: u32| Conv {
        output,
        weight,
        bias: Some(bias),
        alpha: None,
        batch,
        in_rows,
        cin,
        cout,
        kernel,
        stride: 1,
        dilation: 1,
        groups: 1,
        pad: 0,
        pad_after: Some(0),
        len: packet::dev::TENSOR_NONE,
        act_in: Activation::None,
        act_out: Activation::None,
        residual: None,
        transpose: false,
        input_is_temp: false,
        row_scale: None,
        alpha_out: None,
        taps_wgmma: false,
        tap_major: false,
        stream_in: None,
        wgmma_ragged: false,
    };

    // 1. Input depthwise causal conv (64 -> 64, k=7, groups=64, tail=6)
    let z = carry(
        &mut p,
        io,
        0,
        latent,
        None,
        "st.vae.in_dw",
        batch,
        rows,
        6,
        cfg.latent_dim,
    )?;
    let mut c = base_conv(
        "act.vae.b",
        "w.in_dw.weight".into(),
        "w.in_dw.bias".into(),
        rows + 6,
        cfg.latent_dim,
        cfg.latent_dim,
        7,
    );
    c.groups = cfg.latent_dim;
    let e_dw = fused_conv(&mut p, fuse, None, z.output, z.done, c)?;

    // 2. Input pointwise conv (64 -> 2048, k=1)
    let c = base_conv(
        "act.vae.a",
        "w.in_pw.weight".into(),
        "w.in_pw.bias".into(),
        rows,
        cfg.latent_dim,
        cfg.channels,
        1,
    );
    let mut cur = fused_conv(&mut p, fuse, None, e_dw.output, e_dw.done, c)?;

    // 3. Six CausalDecoderBlocks (fused sr_cond+Snake -> carry -> ConvTranspose1d -> 3x CausalResidualUnit)
    for (i, b) in cfg.blocks.iter().enumerate() {
        // Fused SampleRateConditionLayer + Snake: y = Snake(x * sr_scale + sr_bias).
        // Exact before carry because Snake(0) == 0 on fresh streams (pos == 0).
        let _w_sr_snake = p.declare(&format!("w.b{i}.sr_snake"), u64::from(b.cin) * 4 * 3);
        let e = p.unary_f32(
            cur.output,
            &[cur.done],
            UnaryF32Stage {
                output: TensorRef::Handle(cur.output),
                param: Some(TensorRef::Named(&format!("w.b{i}.sr_snake"))),
                rows: batch * rows,
                width: b.cin,
                stride: 0,
                col0: 0,
                kind: Activation::AffineSnake,
                p0: 0.0,
                p1: 0.0,
            },
        )?;

        // CausalTransposeConv1d(k=2*s, s=s): carry 1 input row, crop s each side
        let z = carry(
            &mut p,
            io,
            i,
            e.output,
            Some(e.done),
            &format!("st.vae.b{i}.up"),
            batch,
            rows,
            1,
            b.cin,
        )?;
        let mut c = base_conv(
            "act.vae.b",
            format!("w.b{i}.up.weight"),
            format!("w.b{i}.up.bias"),
            rows + 1,
            b.cin,
            b.cout,
            b.kernel,
        );
        c.transpose = true;
        c.stride = b.stride;
        c.dilation = 0; // output_padding = 0
        c.pad = b.stride;
        c.pad_after = Some(b.kernel - b.stride);
        cur = fused_conv(&mut p, fuse, None, z.output, z.done, c)?;
        rows *= b.stride;

        // Move to act.vae.a when ping-ponging residual units (cur is in act.vae.b right now)
        for (r, &d) in b.dilations.iter().enumerate() {
            let tail = 6 * d;
            let res_buf = cur.output;
            let st_name = format!("st.vae.b{i}.r{r}.c0");
            // Depthwise causal conv (k=7, d=d, groups=cout) reading state + cur.output in place (zero Gather copy!)
            let mut c0 = base_conv(
                "act.vae.c",
                format!("w.b{i}.r{r}.c0.weight"),
                format!("w.b{i}.r{r}.c0.bias"),
                rows + tail,
                b.cout,
                b.cout,
                7,
            );
            c0.dilation = d;
            c0.groups = b.groups;
            let dual_snake = fuse.snake_before_pointwise(&c0.weight, 7);
            c0.act_in = Activation::Snake;
            if dual_snake {
                c0.act_out = Activation::Snake;
                c0.alpha_out = Some(format!("w.b{i}.r{r}.a01"));
            } else {
                c0.alpha = Some(format!("w.b{i}.r{r}.a0"));
            }
            c0.stream_in = Some((st_name.clone(), io.slot, io.pos));
            let mid = fused_conv(&mut p, fuse, None, res_buf, cur.done, c0)?;
            let mid = if dual_snake {
                mid
            } else {
                p.unary_f32(
                    mid.output,
                    &[mid.done],
                    UnaryF32Stage {
                        output: TensorRef::Handle(mid.output),
                        param: Some(TensorRef::Named(&format!("w.b{i}.r{r}.a1"))),
                        rows: batch * rows,
                        width: b.cout,
                        stride: 0,
                        col0: 0,
                        kind: Activation::Snake,
                        p0: 0.0,
                        p1: 0.0,
                    },
                )?
            };
            let st_save = p.stream_tail_f32(
                &[mid.done],
                StreamTailF32Stage {
                    mode: StreamTailF32Mode::StoreSrc {
                        src: res_buf,
                        pos: io.pos,
                        src_stride: b.cout,
                    },
                    state: TensorRef::Named(&st_name),
                    slot: io.slot,
                    n: io.n[i + 1],
                    items: batch,
                    slots: io.slots,
                    tail,
                    rows,
                    cols: b.cout,
                    z_cols: b.cout,
                    z_col0: 0,
                },
            )?;

            // Pointwise conv (k=1) + fused residual add into the opposite ping-pong buffer
            let out_name = if res_buf == p_handle(&p, "act.vae.b") {
                "act.vae.a"
            } else {
                "act.vae.b"
            };
            let mut c1 = base_conv(
                out_name,
                format!("w.b{i}.r{r}.c1.weight"),
                format!("w.b{i}.r{r}.c1.bias"),
                rows,
                b.cout,
                b.cout,
                1,
            );
            c1.residual = Some(res_buf);
            cur = fused_conv(&mut p, fuse, None, mid.output, st_save.done, c1)?;
        }
    }

    // 4. Final output head: Snake -> CausalConv1d(32 -> 1, k=7, tail=6) -> Tanh -> out.vae.pcm
    let out_cin = cfg.blocks.last().map(|b| b.cout).unwrap_or(32);
    let z = carry(
        &mut p,
        io,
        cfg.blocks.len(),
        cur.output,
        Some(cur.done),
        "st.vae.out_conv",
        batch,
        rows,
        6,
        out_cin,
    )?;
    let mut c_out = base_conv(
        "out.vae.pcm",
        "w.out.conv.weight".into(),
        "w.out.conv.bias".into(),
        rows + 6,
        out_cin,
        1,
        7,
    );
    c_out.act_in = Activation::Snake;
    c_out.alpha = Some("w.out.snake".into());
    c_out.act_out = Activation::Tanh;
    let done = fused_conv(&mut p, fuse, None, z.output, z.done, c_out)?;
    debug_assert_eq!(done.output, pcm);
    let _ = done;
    isolate_direct_convs(&mut p);
    Ok(p.finish(0))
}

#[allow(clippy::too_many_arguments)]
fn emit_encode_program(
    prefix: PacketPrefix,
    cfg: &VaeConfig,
    enc: &EncCfg,
    frames: u32,
    eio: &EncIo,
    rewrite: Option<&crate::RewriteSites>,
) -> Result<PacketPrefix, String> {
    let mut p = prefix.program();
    let fuse = ConvFusions(rewrite);
    let batch = 1u32;
    let mut rows = frames * enc.frame_samples;

    let base_conv = |output: &'static str,
                     weight: String,
                     bias: String,
                     in_rows: u32,
                     cin: u32,
                     cout: u32,
                     kernel: u32| Conv {
        output,
        weight,
        bias: Some(bias),
        alpha: None,
        batch,
        in_rows,
        cin,
        cout,
        kernel,
        stride: 1,
        dilation: 1,
        groups: 1,
        pad: 0,
        pad_after: Some(0),
        len: packet::dev::TENSOR_NONE,
        act_in: Activation::None,
        act_out: Activation::None,
        residual: None,
        transpose: false,
        input_is_temp: false,
        row_scale: None,
        alpha_out: None,
        taps_wgmma: false,
        tap_major: false,
        stream_in: None,
        wgmma_ragged: false,
    };

    // 1. CausalConv1d(1 -> 128, k=7, left_pad=6)
    let z = carry(
        &mut p,
        &eio.io,
        0,
        eio.pcm,
        None,
        "st.enc.in",
        batch,
        rows,
        6,
        1,
    )?;
    let c_in = base_conv(
        "act.vae.b",
        "w.enc.in.weight".into(),
        "w.enc.in.bias".into(),
        rows + 6,
        1,
        enc.channels,
        7,
    );
    let mut cur = fused_conv(&mut p, fuse, None, z.output, z.done, c_in)?;

    // 2. Four CausalEncoderBlocks: 3x CausalResidualUnit(d=1,3,9) -> Snake -> CausalConv1d(k=2*s, s=s)
    for (i, b) in enc.blocks.iter().enumerate() {
        for (r, &d) in b.dilations.iter().enumerate() {
            let tail = 6 * d;
            let res_buf = cur.output;
            let st_name = format!("st.enc.b{i}.r{r}.c0");
            let mut c0 = base_conv(
                "act.vae.c",
                format!("w.enc.b{i}.r{r}.c0.weight"),
                format!("w.enc.b{i}.r{r}.c0.bias"),
                rows + tail,
                b.cin,
                b.cin,
                7,
            );
            c0.dilation = d;
            c0.groups = b.groups;
            c0.act_in = Activation::Snake;
            c0.alpha = Some(format!("w.enc.b{i}.r{r}.a0"));
            c0.stream_in = Some((st_name.clone(), eio.io.slot, eio.io.pos));
            let mid = fused_conv(&mut p, fuse, None, res_buf, cur.done, c0)?;
            let mid = p.unary_f32(
                mid.output,
                &[mid.done],
                UnaryF32Stage {
                    output: TensorRef::Handle(mid.output),
                    param: Some(TensorRef::Named(&format!("w.enc.b{i}.r{r}.a1"))),
                    rows: batch * rows,
                    width: b.cin,
                    stride: 0,
                    col0: 0,
                    kind: Activation::Snake,
                    p0: 0.0,
                    p1: 0.0,
                },
            )?;
            let st_save = p.stream_tail_f32(
                &[mid.done],
                StreamTailF32Stage {
                    mode: StreamTailF32Mode::StoreSrc {
                        src: res_buf,
                        pos: eio.io.pos,
                        src_stride: b.cin,
                    },
                    state: TensorRef::Named(&st_name),
                    slot: eio.io.slot,
                    n: eio.io.n[i],
                    items: batch,
                    slots: eio.io.slots,
                    tail,
                    rows,
                    cols: b.cin,
                    z_cols: b.cin,
                    z_col0: 0,
                },
            )?;
            let out_name = if res_buf == p_handle(&p, "act.vae.b") {
                "act.vae.a"
            } else {
                "act.vae.b"
            };
            let mut c1 = base_conv(
                out_name,
                format!("w.enc.b{i}.r{r}.c1.weight"),
                format!("w.enc.b{i}.r{r}.c1.bias"),
                rows,
                b.cin,
                b.cin,
                1,
            );
            c1.residual = Some(res_buf);
            cur = fused_conv(&mut p, fuse, None, mid.output, st_save.done, c1)?;
        }

        // Snake1d + causal downsample CausalConv1d(cin -> cout, k=2*stride, stride=stride, left_pad=stride)
        let e = p.unary_f32(
            cur.output,
            &[cur.done],
            UnaryF32Stage {
                output: TensorRef::Handle(cur.output),
                param: Some(TensorRef::Named(&format!("w.enc.b{i}.snake"))),
                rows: batch * rows,
                width: b.cin,
                stride: 0,
                col0: 0,
                kind: Activation::Snake,
                p0: 0.0,
                p1: 0.0,
            },
        )?;
        let z = carry(
            &mut p,
            &eio.io,
            i,
            e.output,
            Some(e.done),
            &format!("st.enc.b{i}.down"),
            batch,
            rows,
            b.stride,
            b.cin,
        )?;
        let mut c_dn = base_conv(
            "act.vae.b",
            format!("w.enc.b{i}.down.weight"),
            format!("w.enc.b{i}.down.bias"),
            rows + b.stride,
            b.cin,
            b.cout,
            b.kernel,
        );
        c_dn.stride = b.stride;
        cur = fused_conv(&mut p, fuse, None, z.output, z.done, c_dn)?;
        rows /= b.stride;
    }

    // 3. fc_mu: CausalConv1d(2048 -> 64, k=3, left_pad=2) -> out.enc.latent [4, 64]
    let fc_cin = enc.blocks.last().map(|b| b.cout).unwrap_or(2048);
    let z = carry(
        &mut p,
        &eio.io,
        enc.blocks.len(),
        cur.output,
        Some(cur.done),
        "st.enc.fc_mu",
        batch,
        rows,
        2,
        fc_cin,
    )?;
    let c_mu = base_conv(
        "out.enc.latent",
        "w.enc.fc_mu.weight".into(),
        "w.enc.fc_mu.bias".into(),
        rows + 2,
        fc_cin,
        cfg.latent_dim,
        3,
    );
    let done = fused_conv(&mut p, fuse, None, z.output, z.done, c_mu)?;
    debug_assert_eq!(done.output, eio.latent);
    let _ = done;
    isolate_direct_convs(&mut p);
    Ok(p.finish(0))
}

#[allow(clippy::too_many_arguments)]
fn build_pipeline_section(
    prefix: &PacketPrefix,
    cfg: &VaeConfig,
    roles: BTreeMap<String, u32>,
    io: &StreamIo,
    enc_io: Option<&EncIo>,
    latent: u32,
    pcm: u32,
    bmax: u32,
    frames: u32,
) -> Result<packet::devbuild::SectionData, String> {
    use plow_asset::packet_pipeline::{
        PacketPipeline, PacketPipelines, PipelineDType, PipelineTensor, SECTION, VERSION,
    };
    let t = |h: u32| prefix.model.tensors[h as usize].name.clone();
    let mut tensors = BTreeMap::from([
        (
            "latent".into(),
            PipelineTensor {
                name: t(latent),
                dtype: PipelineDType::F32,
                shape: vec![
                    u64::from(bmax),
                    u64::from(frames),
                    u64::from(cfg.latent_dim),
                ],
            },
        ),
        (
            "pcm".into(),
            PipelineTensor {
                name: t(pcm),
                dtype: PipelineDType::F32,
                shape: vec![u64::from(bmax), u64::from(frames * cfg.frame_samples)],
            },
        ),
        (
            "slot".into(),
            PipelineTensor {
                name: t(io.slot),
                dtype: PipelineDType::U32,
                shape: vec![u64::from(bmax)],
            },
        ),
        (
            "pos".into(),
            PipelineTensor {
                name: t(io.pos),
                dtype: PipelineDType::U32,
                shape: vec![u64::from(bmax)],
            },
        ),
    ]);
    for (k, &h) in io.n.iter().enumerate() {
        tensors.insert(
            format!("n.{k}"),
            PipelineTensor {
                name: t(h),
                dtype: PipelineDType::U32,
                shape: vec![u64::from(bmax)],
            },
        );
    }
    let mut parameters = BTreeMap::from([
        ("audio.sample_rate".into(), u64::from(cfg.sampling_rate)),
        ("audio.frame_samples".into(), u64::from(cfg.frame_samples)),
        ("voxcpm.patch_size".into(), u64::from(cfg.patch_size)),
        ("voxcpm.latent_dim".into(), u64::from(cfg.latent_dim)),
        ("stream.slots".into(), u64::from(io.slots)),
        ("stream.scales".into(), io.n.len() as u64),
    ]);
    if let (Some(enc), Some(eio)) = (&cfg.encoder, enc_io) {
        tensors.insert(
            "enc.pcm".into(),
            PipelineTensor {
                name: t(eio.pcm),
                dtype: PipelineDType::F32,
                shape: vec![u64::from(frames * enc.frame_samples)],
            },
        );
        tensors.insert(
            "enc.latent".into(),
            PipelineTensor {
                name: t(eio.latent),
                dtype: PipelineDType::F32,
                shape: vec![u64::from(frames), u64::from(cfg.latent_dim)],
            },
        );
        tensors.insert(
            "enc.slot".into(),
            PipelineTensor {
                name: t(eio.io.slot),
                dtype: PipelineDType::U32,
                shape: vec![1],
            },
        );
        tensors.insert(
            "enc.pos".into(),
            PipelineTensor {
                name: t(eio.io.pos),
                dtype: PipelineDType::U32,
                shape: vec![1],
            },
        );
        for (k, &h) in eio.io.n.iter().enumerate() {
            tensors.insert(
                format!("enc.n.{k}"),
                PipelineTensor {
                    name: t(h),
                    dtype: PipelineDType::U32,
                    shape: vec![1],
                },
            );
        }
        parameters.insert("enc.sample_rate".into(), u64::from(enc.sampling_rate));
        parameters.insert("enc.frame_samples".into(), u64::from(enc.frame_samples));
        parameters.insert("enc.scales".into(), eio.io.n.len() as u64);
        let mut escale = u64::from(enc.frame_samples);
        for k in 0..eio.io.n.len() {
            parameters.insert(format!("enc.n.{k}.rows_per_frame"), escale);
            if let Some(b) = enc.blocks.get(k) {
                escale /= u64::from(b.stride);
            }
        }
    }
    let mut scale = 1u64;
    for k in 0..io.n.len() {
        parameters.insert(format!("n.{k}.rows_per_frame"), scale);
        if let Some(b) = cfg.blocks.get(k) {
            scale *= u64::from(b.stride);
        }
    }
    let metadata = PacketPipelines {
        version: VERSION,
        pipelines: vec![PacketPipeline {
            name: PIPELINE.into(),
            driver: "forward.v1".into(),
            programs: roles,
            tensors,
            parameters,
            strings: Default::default(),
        }],
    };
    metadata.validate(prefix.model.progs.len(), |name| {
        prefix
            .model
            .tensors
            .iter()
            .find(|x| x.name == name)
            .map(|x| x.bytes)
    })?;
    Ok(packet::devbuild::SectionData {
        kind: packet::devbuild::SECT_METADATA,
        name: SECTION.into(),
        data: serde_json::to_vec(&metadata)
            .map_err(|e| format!("voxcpm audiovae pipeline section: {e}"))?,
    })
}
