//! Fish S2 Pro's codec decoder (modded DAC, `scripts/tts/fish_codec_export.py`) lowered to a
//! `codec.v1` packet: 10 codes per frame in, 2048 PCM samples per frame out.
//!
//! codebook tables summed -> 8-layer causal transformer (sliding window, RoPE, LayerScale folded
//! into wo / w2) -> 2 x (ConvTranspose k2 s2, ConvNeXt) -> causal conv k7 -> 4 snake decoder blocks
//! (ConvTranspose k=2s cropped right, three residual units) -> snake, conv k7, tanh. Every conv is
//! causal, so a batched item decodes exactly as it would alone; `scripts/tts/fish_codec_ref.py` is
//! the reference.
//!
//! Breeze TTS 2's Qwen3-TTS-Tokenizer-12Hz decoder (`model_type` `qwen3_tts_12hz`,
//! `scripts/tts/breeze_codec_export.py`) is the same skeleton with: projection-folded tables of
//! width `vq_dim`, a causal pre-conv to `latent`, the transformer between an input and an output
//! projection (`dim` residual, `heads * head_dim` attention width), SnakeBeta activations as their
//! own passes (`.sb` = `[exp(alpha) | 1 / (exp(beta) + 1e-9)]`), and a final clamp.
//!
//! Kyutai Mimi's decoder (`model_type` `mimi_dac`, `scripts/tts/mimi_decoder_export.py`; Maya 2
//! Native) is [`mimi_program_for`]: projection-folded tables -> causal ConvTranspose k4 s2 (the
//! depthwise upsample, exported block-diagonal) -> 8-layer causal transformer at 2 rows per frame
//! (LayerNorm, GELU MLP, LayerScale folded, window 250) -> causal conv k7 -> 4 ELU blocks
//! (ConvTranspose k=2s cropped right, one residual unit k3 -> k1 at half width) -> ELU, conv k3.

use std::collections::BTreeMap;

use packet::dev::DevOp;

use crate::codec::{fused_conv, p_handle, Conv};
use crate::pipeline::{
    Activation, AttentionF32Stage, AttentionStream, BinaryF32Stage, BinaryOp, Conv1dF32Stage,
    CopyColsF32Stage, Emitted, GatherRowsF32Stage, LayerNormRowsF32Stage, PacketPrefix, PadMode,
    RingAttentionF32Stage, StageProgram, StreamTailF32Mode, StreamTailF32Stage, TensorRef,
    UnaryF32Stage,
};
use crate::rewrite_lower::ConvFusions;

pub(crate) type Splits<'a> = Option<&'a std::cell::RefCell<BTreeMap<String, (u32, u32, u32)>>>;

/// (batch, frames): streaming windows batched across streams, long utterances alone. The smallest
/// frame count sets the stream chunk (`frames + 1 - stream.window_frames` = 17 frames): a capacity
/// under the 48-frame window would re-decode the whole window for every frame.
pub const CAPACITIES: &[(u32, u32)] = &[
    (1, 64),
    (2, 64),
    (4, 64),
    (8, 64),
    (16, 64),
    (1, 256),
    (2, 256),
    (1, 512),
];

/// (batch, new frames) of the stateful stream steps `step.b{B}.f{N}`: each decodes only its new
/// frames, carrying every causal context in per-slot state (`state.codec.*`, at least
/// [`STREAM_SLOTS`] streams, shared by all step programs).
/// Batched launches pad every stream to the launch's largest step, so short steps get their own
/// widths: a 16-stream launch of 2-frame steps on `(16, 17)` costs ~6x `(16, 1)` (H100, 12 Hz codec).
pub const STEP_CAPACITIES: &[(u32, u32)] = &[
    (1, 1),
    (4, 1),
    (8, 1),
    (16, 1),
    (32, 1),
    (64, 1),
    (128, 1),
    (256, 1),
    (4, 2),
    (16, 2),
    (32, 2),
    (64, 2),
    (1, 4),
    (4, 4),
    (16, 4),
    (32, 4),
    (64, 4),
    (1, 17),
    (4, 17),
    (8, 17),
    (16, 17),
    (32, 17),
    (64, 17),
    (128, 17),
    (256, 17),
];

pub const STREAM_SLOTS: u32 = 256;

struct Block {
    cin: u32,
    cout: u32,
    kernel: u32,
    stride: u32,
    dilations: Vec<u32>,
}

struct Cfg {
    breeze: bool,
    mimi: bool,
    ring_kv: bool,
    stream_slots: u32,
    /// Mimi: stride of the causal ConvTranspose (k = 2 * stride) before the transformer; 0 = none.
    pre_up: u32,
    /// Residual-unit first conv kernel and the output conv kernel (Fish / Breeze: 7, 7).
    res_kernel: u32,
    out_kernel: u32,
    sampling_rate: u32,
    frame_samples: u32,
    sizes: Vec<u32>,
    /// Table width (the summed frame embedding) and the conv stack's width after the transformer.
    vq_dim: u32,
    latent: u32,
    pre_kernel: u32,
    dim: u32,
    layers: u32,
    heads: u32,
    head_dim: u32,
    inter: u32,
    eps: f32,
    window: u32,
    theta: f32,
    ups: Vec<(u32, f32)>,
    channels: u32,
    blocks: Vec<Block>,
}

impl Cfg {
    fn parse(v: &serde_json::Value) -> Result<Self, String> {
        let u = |v: &serde_json::Value, k: &str| -> Result<u32, String> {
            v[k].as_u64()
                .and_then(|x| u32::try_from(x).ok())
                .ok_or(format!("fish codec config: {k}"))
        };
        let f = |v: &serde_json::Value, k: &str| -> Result<f32, String> {
            v[k].as_f64()
                .map(|x| x as f32)
                .ok_or(format!("fish codec config: {k}"))
        };
        let t = &v["transformer"];
        let d = &v["decoder"];
        let list = |v: &serde_json::Value| -> Vec<u32> {
            v.as_array()
                .map(|a| {
                    a.iter()
                        .filter_map(|x| x.as_u64().map(|x| x as u32))
                        .collect()
                })
                .unwrap_or_default()
        };
        let breeze = v["model_type"] == "qwen3_tts_12hz";
        let mimi = v["model_type"] == "mimi_dac";
        let dim = u(t, "dim")?;
        let pre_up = if mimi {
            let p = &v["pre_upsample"];
            if u(p, "kernel")? != 2 * u(p, "stride")? {
                return Err("mimi decoder: pre_upsample kernel must be 2 * stride".into());
            }
            u(p, "stride")?
        } else {
            0
        };
        let cfg = Cfg {
            breeze,
            mimi,
            ring_kv: false,
            stream_slots: STREAM_SLOTS,
            pre_up,
            res_kernel: if mimi { u(d, "residual_kernel")? } else { 7 },
            out_kernel: if mimi { u(d, "out_kernel")? } else { 7 },
            vq_dim: if breeze { u(v, "vq_dim")? } else { dim },
            latent: if breeze { u(v, "latent_dim")? } else { dim },
            pre_kernel: if breeze { u(v, "pre_kernel")? } else { 0 },
            sampling_rate: u(v, "sampling_rate")?,
            frame_samples: u(v, "frame_samples")?,
            sizes: list(&v["codebook_sizes"]),
            dim: u(t, "dim")?,
            layers: u(t, "layers")?,
            heads: u(t, "heads")?,
            head_dim: u(t, "head_dim")?,
            inter: u(t, "intermediate")?,
            eps: f(t, "eps")?,
            window: u(t, "window")?,
            theta: f(t, "rope_theta")?,
            ups: v["upsample"]
                .as_array()
                .ok_or("fish codec config: upsample")?
                .iter()
                .map(|x| Ok((u(x, "stride")?, f(x, "ln_eps")?)))
                .collect::<Result<_, String>>()?,
            channels: u(d, "channels")?,
            blocks: d["blocks"]
                .as_array()
                .ok_or("fish codec config: decoder.blocks")?
                .iter()
                .map(|b| {
                    Ok(Block {
                        cin: u(b, "cin")?,
                        cout: u(b, "cout")?,
                        kernel: u(b, "kernel")?,
                        stride: u(b, "stride")?,
                        dilations: list(&b["dilations"]),
                    })
                })
                .collect::<Result<_, String>>()?,
        };
        let up: u32 = cfg.ups.iter().map(|u| u.0).product::<u32>()
            * cfg.blocks.iter().map(|b| b.stride).product::<u32>()
            * cfg.xf_rows_per_frame();
        if (v["model_type"] != "fish_dac" && !breeze && !mimi)
            || cfg.sizes.is_empty()
            || (mimi && (!cfg.ups.is_empty() || cfg.blocks.iter().any(|b| b.cin != 2 * b.cout)))
            || (!breeze && cfg.heads * cfg.head_dim != cfg.dim)
            || up != cfg.frame_samples
            || cfg.blocks.first().map(|b| b.cin) != Some(cfg.channels)
            || cfg.blocks.iter().any(|b| b.kernel != 2 * b.stride)
        {
            return Err("unsupported fish_dac export".into());
        }
        Ok(cfg)
    }

    /// Attention width: q, k, v and the output projection's input.
    fn attn(&self) -> u32 {
        self.heads * self.head_dim
    }

    /// Transformer rows per frame: Mimi's pre-transformer upsample stride, else 1.
    fn xf_rows_per_frame(&self) -> u32 {
        self.pre_up.max(1)
    }

    fn step_capacities(
        &mut self,
        defaults: &[(u32, u32)],
        extra: Option<&str>,
        max_rows: Option<u32>,
    ) -> Result<Vec<(u32, u32)>, String> {
        let Some(extra) = extra else {
            return Ok(defaults.to_vec());
        };
        if extra.trim().is_empty() {
            return Err("extra codec steps require batch:frames pairs".into());
        }
        let mut steps = defaults.to_vec();
        for pair in extra.split(',') {
            let (batch, frames) = pair
                .trim()
                .split_once(':')
                .ok_or_else(|| format!("invalid codec step {pair}"))?;
            let batch: u32 = batch
                .trim()
                .parse()
                .map_err(|_| format!("invalid codec step {pair}"))?;
            let frames: u32 = frames
                .trim()
                .parse()
                .map_err(|_| format!("invalid codec step {pair}"))?;
            let rows = batch
                .checked_mul(frames)
                .filter(|&n| n > 0)
                .ok_or_else(|| format!("codec step {pair} overflows or is empty"))?;
            if rows.checked_mul(self.frame_samples).is_none()
                || max_rows.is_some_and(|max| rows > max)
            {
                return Err(format!("codec step {pair} exceeds the row/output capacity"));
            }
            // Only Mimi's state tensors grow past STREAM_SLOTS.
            if !self.mimi && batch > STREAM_SLOTS {
                return Err(format!(
                    "codec step {pair} exceeds {STREAM_SLOTS} stream slots"
                ));
            }
            steps.push((batch, frames));
        }
        steps.sort_unstable_by_key(|&(b, f)| (f, b));
        steps.dedup();
        self.stream_slots = STREAM_SLOTS.max(steps.iter().map(|&(b, _)| b).max().unwrap_or(1));
        Ok(steps)
    }

    /// Rows per frame after each resolution change: frames, the pre-transformer upsample (Mimi),
    /// each upsample, each decoder block.
    fn scales(&self) -> Vec<u32> {
        let mut s = vec![1u32];
        if self.pre_up > 0 {
            s.push(self.pre_up);
        }
        for &(stride, _) in &self.ups {
            s.push(s.last().unwrap() * stride);
        }
        for b in &self.blocks {
            s.push(s.last().unwrap() * b.stride);
        }
        s
    }
}

pub fn lower_fish_dac(
    dir: &std::path::Path,
    n_cu: u32,
    target: u32,
    split_bf16: bool,
    max_rows: Option<u32>,
) -> Result<(packet::devbuild::Model, packet::devbuild::SectionData), String> {
    let (model, section, _) = lower_fish_dac_inner(dir, n_cu, target, split_bf16, max_rows, None)?;
    Ok((model, section))
}

#[allow(clippy::too_many_arguments)]
pub fn lower_fish_dac_handoff(
    dir: &std::path::Path,
    n_cu: u32,
    target: u32,
    split_bf16: bool,
    max_rows: Option<u32>,
    layout: &mut crate::pipeline::handoff::SharedLayout,
    component: &str,
    live_capacity: u32,
) -> Result<
    (
        packet::devbuild::Model,
        packet::devbuild::SectionData,
        crate::pipeline::handoff::LoweredComponent,
    ),
    String,
> {
    let (model, section, facts) = lower_fish_dac_inner(
        dir,
        n_cu,
        target,
        split_bf16,
        max_rows,
        Some((layout, component, live_capacity)),
    )?;
    Ok((
        model,
        section,
        facts.ok_or("missing codec handoff lowering")?,
    ))
}

type HandoffRequest<'a> = (&'a mut crate::pipeline::handoff::SharedLayout, &'a str, u32);

fn lower_fish_dac_inner(
    dir: &std::path::Path,
    n_cu: u32,
    target: u32,
    split_bf16: bool,
    max_rows: Option<u32>,
    handoff: Option<HandoffRequest<'_>>,
) -> Result<
    (
        packet::devbuild::Model,
        packet::devbuild::SectionData,
        Option<crate::pipeline::handoff::LoweredComponent>,
    ),
    String,
> {
    let (decode, steps) = capped(max_rows)?;
    let mut cfg = read_cfg(dir)?;
    let steps = cfg.step_capacities(
        &steps,
        crate::emit_config::active()
            .codec_step_capacities
            .as_deref(),
        max_rows,
    )?;
    let splits = split_bf16.then(|| std::cell::RefCell::new(BTreeMap::new()));
    let Lowered {
        mut prefix,
        roles,
        positions,
        lengths,
        seed,
        bmax,
        max_rows,
    } = lower_programs(&cfg, n_cu, target, splits.as_ref(), &decode, &steps)?;
    let scales = cfg.scales();
    read_checkpoint_weights(&mut prefix, &cfg, &positions, splits.as_ref(), dir)?;
    let handoff = handoff
        .map(|(layout, component, capacity)| {
            step_handoff(
                &prefix, &cfg, &roles, &steps, max_rows, layout, component, capacity,
            )
        })
        .transpose()?;
    let section = section(
        &prefix, &cfg, roles, bmax, max_rows, &lengths, &scales, seed, &steps,
    )?;
    Ok((prefix.model, section, handoff))
}

#[allow(clippy::too_many_arguments)]
fn step_handoff(
    prefix: &PacketPrefix,
    cfg: &Cfg,
    roles: &BTreeMap<String, u32>,
    steps: &[(u32, u32)],
    max_rows: u32,
    layout: &mut crate::pipeline::handoff::SharedLayout,
    component: &str,
    live_capacity: u32,
) -> Result<crate::pipeline::handoff::LoweredComponent, String> {
    use plow_asset::packet_pipeline::*;
    if !cfg.mimi || live_capacity == 0 {
        return Err("handoff codec currently requires the typed Mimi one-frame lowering".into());
    }
    let batch = steps
        .iter()
        .filter(|&&(b, f)| f == 1 && b >= live_capacity)
        .map(|&(b, _)| b)
        .min()
        .ok_or("handoff codec has no one-frame capacity")?;
    let role = format!("step.b{batch}.f1");
    let program = *roles.get(&role).ok_or("handoff codec step is missing")?;
    let reference = HandoffProgramRef {
        component: component.into(),
        program: role.clone(),
    };
    let mut accesses = Vec::new();
    let mut add = |role: &str, handle: u32, dtype, rows, width, mode| -> Result<(), String> {
        let name = format!("{component}.{role}");
        let tensor = &prefix.model.tensors[handle as usize];
        layout.packet_tensor(
            &name,
            component,
            &prefix.model,
            handle,
            dtype,
            rows,
            width,
            "packed",
            false,
            tensor.init.is_some(),
        )?;
        accesses.push(HandoffAccess {
            view: name,
            mode,
            rows: HandoffRows::Fixed { rows: batch },
            mask: None,
        });
        Ok(())
    };
    add(
        "codes",
        prefix.input,
        PipelineDType::U32,
        max_rows,
        cfg.sizes.len() as u32,
        HandoffAccessMode::Read,
    )?;
    add(
        "pcm",
        prefix.output,
        PipelineDType::F32,
        max_rows,
        cfg.frame_samples,
        HandoffAccessMode::Write,
    )?;
    let scales = cfg.scales().len();
    for (role, name, elements) in step_inputs(scales, steps, cfg.xf_rows_per_frame()) {
        let handle = prefix
            .model
            .tensors
            .iter()
            .position(|t| t.name == name)
            .ok_or("handoff codec stream input is missing")? as u32;
        let width = if role == "stream.rope_pos" {
            cfg.xf_rows_per_frame()
        } else {
            1
        };
        add(
            &role,
            handle,
            PipelineDType::U32,
            elements / width,
            width,
            HandoffAccessMode::Read,
        )?;
    }
    let entry = HandoffExecutable::Packet {
        section: "packet".into(),
        program,
    };
    let declaration = HandoffComponent {
        packet: "codec.pkt".into(),
        driver: "codec.v1".into(),
        objects: BTreeMap::new(),
        programs: BTreeMap::from([(
            role,
            HandoffProgram {
                entry: entry.clone(),
                accesses: accesses.clone(),
            },
        )]),
    };
    let facts = HandoffProofCatalog {
        views: layout
            .views()
            .iter()
            .filter(|(_, v)| v.component == component)
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect(),
        extents: BTreeMap::from([("live".into(), live_capacity)]),
        programs: BTreeMap::from([(
            reference,
            HandoffProgramProof {
                entry,
                accesses,
                copies: vec![],
                private_transients_banked: false,
                persistent_stop_safe: false,
            },
        )]),
        ..Default::default()
    };
    Ok(crate::pipeline::handoff::LoweredComponent { declaration, facts })
}

fn read_cfg(dir: &std::path::Path) -> Result<Cfg, String> {
    let mut cfg = Cfg::parse(
        &serde_json::from_slice(
            &std::fs::read(dir.join("config.json"))
                .map_err(|e| format!("{}: {e}", dir.display()))?,
        )
        .map_err(|e| format!("fish codec config: {e}"))?,
    )?;
    cfg.ring_kv = crate::emit_config::active().codec_ring_kv;
    Ok(cfg)
}

/// A stateful Mimi transformer layer, with explicit activation and stream-state inputs.
#[allow(clippy::too_many_arguments)]
pub fn lower_mimi_layer_block(
    dir: &std::path::Path,
    n_cu: u32,
    target: u32,
    split_bf16: bool,
    max_rows: Option<u32>,
    layer: u32,
    batch: u32,
    frames: u32,
) -> Result<(packet::devbuild::Model, packet::devbuild::SectionData), String> {
    let mut cfg = read_cfg(dir)?;
    cfg.stream_slots = cfg.stream_slots.max(batch);
    if max_rows.is_some_and(|max| batch.checked_mul(frames).is_none_or(|n| n > max)) {
        return Err("Mimi block exceeds the requested row capacity".into());
    }
    cfg.step_capacities(
        &[(batch, frames)],
        crate::emit_config::active()
            .codec_step_capacities
            .as_deref(),
        max_rows,
    )?;
    let splits = split_bf16.then(|| std::cell::RefCell::new(BTreeMap::new()));
    let mut prefix = mimi_layer_block(&cfg, n_cu, target, splits.as_ref(), layer, batch, frames)?;
    read_checkpoint_weights(&mut prefix, &cfg, &[], splits.as_ref(), dir)?;
    let section = mimi_block_section(&prefix, &cfg, layer, batch, frames)?;
    Ok((prefix.model, section))
}

fn mimi_layer_block(
    cfg: &Cfg,
    n_cu: u32,
    target: u32,
    splits: Splits<'_>,
    layer: u32,
    batch: u32,
    frames: u32,
) -> Result<PacketPrefix, String> {
    if !cfg.mimi
        || n_cu == 0
        || layer >= cfg.layers
        || batch == 0
        || frames == 0
        || batch
            .checked_mul(frames)
            .and_then(|n| n.checked_mul(cfg.frame_samples))
            .is_none()
    {
        return Err("invalid Mimi block geometry".into());
    }
    let mut prefix = lower_programs(cfg, n_cu, target, splits, &[], &[(batch, frames)])?.prefix;
    let ops = &prefix.model.progs[0].insts;
    let name = |h: u32| {
        prefix
            .model
            .tensors
            .get(h as usize)
            .map(|t| t.name.as_str())
    };
    let first = format!("w.post.layers.{layer}.ln1.w");
    let next = format!("w.post.layers.{}.ln1.w", layer + 1);
    let start = ops
        .iter()
        .position(|d| d.op == DevOp::LayerNormF32 as u16 && name(d.t[2]) == Some(first.as_str()))
        .ok_or("Mimi layer start is missing")?;
    let end = (start + 1..ops.len())
        .find(|&i| {
            let d = &ops[i];
            (d.op == DevOp::LayerNormF32 as u16 && name(d.t[2]) == Some(next.as_str()))
                || (d.op == DevOp::StreamTailF32 as u16
                    && name(d.t[2]) == Some("state.codec.dec.in"))
        })
        .ok_or("Mimi layer end is missing")?;
    let insts = ops[start..end].to_vec();
    let input = insts[0].t[1];
    if insts.last().unwrap().t[0] != input {
        return Err("Mimi layer does not end in its residual output".into());
    }
    let rows = batch * frames * cfg.xf_rows_per_frame();
    let active = u64::from(rows) * u64::from(cfg.dim.max(cfg.inter).max(3 * cfg.attn())) * 4;
    let gathered = u64::from(batch)
        * u64::from(cfg.window - 1 + frames * cfg.xf_rows_per_frame())
        * u64::from(3 * cfg.attn())
        * 4;
    for t in &mut prefix.model.tensors {
        let bytes = match t.name.as_str() {
            "act.codec.a" | "act.codec.b" | "act.codec.c" | "act.codec.s" => Some(active),
            "act.codec.z" => Some(active.max(gathered)),
            _ => None,
        };
        if let Some(bytes) = bytes {
            t.bytes = t.bytes.min(bytes);
        }
    }
    prefix.retain_linear_program(&insts, input, input, rows)?;
    prefix.input_shape = vec![
        prefix.model.tensors[prefix.input as usize].bytes / (u64::from(cfg.dim) * 4),
        u64::from(cfg.dim),
    ];
    Ok(prefix)
}

fn mimi_block_section(
    prefix: &PacketPrefix,
    cfg: &Cfg,
    layer: u32,
    batch: u32,
    frames: u32,
) -> Result<packet::devbuild::SectionData, String> {
    use plow_asset::packet_pipeline::{PacketPipelines, PipelineDType};
    let mut section = prefix.forward_pipeline_section(
        "codec.layer.block",
        PipelineDType::F32,
        PipelineDType::F32,
        prefix.input_shape.clone(),
    )?;
    let mut metadata: PacketPipelines =
        serde_json::from_slice(&section.data).map_err(|e| e.to_string())?;
    metadata.pipelines[0].parameters.extend([
        ("block.layer".into(), u64::from(layer)),
        ("block.batch".into(), u64::from(batch)),
        ("block.frames".into(), u64::from(frames)),
        (
            "block.rows_per_item".into(),
            u64::from(frames * cfg.xf_rows_per_frame()),
        ),
        ("block.width".into(), u64::from(cfg.dim)),
        ("block.heads".into(), u64::from(cfg.heads)),
        ("block.window".into(), u64::from(cfg.window)),
        ("stream.slots".into(), u64::from(cfg.stream_slots)),
    ]);
    section.data = serde_json::to_vec(&metadata).map_err(|e| e.to_string())?;
    Ok(section)
}

fn read_checkpoint_weights(
    prefix: &mut PacketPrefix,
    cfg: &Cfg,
    positions: &[(u32, u32, u32)],
    splits: Splits<'_>,
    dir: &std::path::Path,
) -> Result<(), String> {
    let mut tap_majors: BTreeMap<String, (u32, u32, u32)> = BTreeMap::new();
    if splits.is_none() {
        for prog in &prefix.model.progs {
            for d in &prog.insts {
                if d.op == DevOp::Conv1dF32 as u16
                    && (d.j[1] >> 15) & 1 != 0
                    && (d.j[1] >> 18) & 1 == 0
                {
                    if let Some(name) = prefix.model.tensors[d.t[2] as usize]
                        .name
                        .strip_prefix("w.")
                    {
                        let shape = (d.i[3], d.i[2], d.i[4]);
                        if let Some(prev) = tap_majors.insert(name.to_string(), shape) {
                            if prev != shape {
                                return Err(format!("{name}: conflicting tap_major shapes"));
                            }
                        }
                    }
                }
            }
        }
    }
    let reader = crate::checkpoint::TensorReader::open(dir)?;
    for (h, tensor) in prefix.model.tensors.iter_mut().enumerate() {
        if let Some(&(_, batch, frames)) = positions.iter().find(|(p, _, _)| *p as usize == h) {
            let rows = frames * cfg.xf_rows_per_frame();
            let pos: Vec<u8> = (0..batch * rows)
                .flat_map(|r| (r % rows).to_le_bytes())
                .collect();
            tensor.init = Some(pos);
            continue;
        }
        let Some(name) = tensor.name.strip_prefix("w.") else {
            continue;
        };
        let rep_stride = name.strip_suffix(".b_rep").and_then(|base| {
            cfg.ups
                .iter()
                .enumerate()
                .find(|(u, _)| base == format!("up{u}.convt"))
                .map(|(_, &(stride, _))| (base, stride))
        });
        let (dtype, mut bytes) = match (name.strip_suffix(".a12"), rep_stride) {
            (Some(unit), _) => {
                let (d1, mut a) = reader.read(&format!("{unit}.a1"))?;
                let (_, b) = reader.read(&format!("{unit}.a2"))?;
                a.extend_from_slice(&b);
                (d1, a)
            }
            (None, Some((base, stride))) => {
                let (d, b) = reader.read(&format!("{base}.b"))?;
                (d, b.repeat(stride as usize))
            }
            (None, None) => reader.read(name)?,
        };
        // Every ConvT whose Conv takes phase-major weights (`codec::phase_major`): the decoder
        // blocks' upsamplers and the post-transformer ConvNeXt upsamplers (kernel = stride).
        let convt = cfg
            .blocks
            .iter()
            .enumerate()
            .find(|(i, _)| name == format!("dec.blk{i}.up.w"))
            .map(|(_, b)| (b.cin, b.cout, b.kernel, b.stride))
            .or_else(|| {
                cfg.ups
                    .iter()
                    .enumerate()
                    .find(|(u, _)| name == format!("up{u}.convt.w"))
                    .map(|(_, &(stride, _))| (cfg.latent, cfg.latent, stride, stride))
            })
            .or_else(|| {
                (name == "pre_up.w").then_some((cfg.dim, cfg.dim, 2 * cfg.pre_up, cfg.pre_up))
            });
        if let Some((cin, cout, kernel, stride)) = convt {
            if cin % 4 == 0 && cout >= 16 {
                bytes = crate::codec::to_phase_major(&bytes, cin, cout, kernel, stride);
            }
        }
        if let Some((n, k, taps)) = splits.and_then(|s| s.borrow().get(name).copied()) {
            if taps > 1 {
                bytes = crate::s3gen::to_tap_major(&bytes, n, k / taps, taps);
            }
            bytes = crate::pipeline::wgmma_weight_split(&bytes, n, k);
        } else if let Some(&(cout, cin, kernel)) = tap_majors.get(name) {
            bytes = crate::s3gen::to_tap_major(&bytes, cout, cin, kernel);
        }
        if dtype != "F32" || bytes.len() as u64 != tensor.bytes {
            return Err(format!(
                "{name}: {dtype} {} bytes, expected F32 {}",
                bytes.len(),
                tensor.bytes
            ));
        }
        tensor.init = Some(bytes);
    }
    Ok(())
}

/// [`CAPACITIES`] and [`STEP_CAPACITIES`] without the shapes over `max_rows` (batch x frames),
/// which size the activation arena. The smallest decode frame count sets the stream chunk, so it
/// has to survive.
fn capped(max_rows: Option<u32>) -> Result<(Vec<(u32, u32)>, Vec<(u32, u32)>), String> {
    let keep = |caps: &[(u32, u32)]| -> Vec<(u32, u32)> {
        caps.iter()
            .copied()
            .filter(|&(b, f)| max_rows.is_none_or(|m| b * f <= m))
            .collect()
    };
    let (decode, steps) = (keep(CAPACITIES), keep(STEP_CAPACITIES));
    let min_frames = |caps: &[(u32, u32)]| caps.iter().map(|&(_, f)| f).min();
    if min_frames(&decode) != min_frames(CAPACITIES) || steps.is_empty() {
        return Err(format!(
            "codec max rows {max_rows:?} drops the stream chunk capacity"
        ));
    }
    Ok((decode, steps))
}

struct Lowered {
    prefix: PacketPrefix,
    roles: BTreeMap<String, u32>,
    /// (RoPE positions tensor, batch, frames) of each decode program.
    positions: Vec<(u32, u32, u32)>,
    lengths: Vec<u32>,
    seed: u32,
    bmax: u32,
    max_rows: u32,
}

/// Every program, without weights: `decode.b{B}.f{F}` then the stateful `step.b{B}.f{N}` of
/// `steps`.
fn lower_programs(
    cfg: &Cfg,
    n_cu: u32,
    target: u32,
    splits: Splits<'_>,
    decode: &[(u32, u32)],
    steps: &[(u32, u32)],
) -> Result<Lowered, String> {
    let sites = crate::whole_graph_audio_sites().0;
    if cfg.stream_slots == 0 || steps.iter().any(|&(batch, _)| batch > cfg.stream_slots) {
        return Err("codec step batch exceeds stream state slots".into());
    }
    let fc = cfg.sizes.len() as u32;
    let scales = cfg.scales();
    let bmax = decode
        .iter()
        .chain(steps)
        .map(|&(b, _)| b)
        .max()
        .unwrap_or(1);
    let max_rows = decode
        .iter()
        .chain(steps)
        .map(|&(b, f)| b * f)
        .max()
        .unwrap_or(1);
    let mut builder = packet::devbuild::Builder::new(n_cu);
    builder.set_tensor_dedup(true);
    let codes = builder.tensor("in.codec.codes", u64::from(max_rows * fc) * 4);
    let seed = builder.tensor("in.codec.seed", u64::from(bmax) * 8);
    let lengths: Vec<u32> = (0..scales.len())
        .map(|k| builder.tensor(&format!("in.codec.lengths.{k}"), u64::from(bmax) * 4))
        .collect();
    let mut widest = u64::from(max_rows)
        * u64::from(
            cfg.dim
                .max(2 * cfg.inter)
                .max(3 * cfg.attn())
                .max(cfg.latent)
                .max(cfg.vq_dim),
        );
    // Mimi's transformer runs at xf_rows_per_frame rows per frame.
    let mut rows = max_rows * cfg.xf_rows_per_frame();
    widest = widest.max(u64::from(rows) * u64::from(cfg.dim.max(cfg.inter).max(3 * cfg.attn())));
    for &(stride, _) in &cfg.ups {
        rows *= stride;
        widest = widest.max(u64::from(rows) * u64::from(4 * cfg.latent));
    }
    widest = widest.max(u64::from(rows) * u64::from(cfg.channels));
    for b in &cfg.blocks {
        rows *= b.stride;
        widest = widest.max(u64::from(rows) * u64::from(b.cin.max(b.cout)));
    }
    for name in ["act.codec.a", "act.codec.b", "act.codec.c", "act.codec.s"] {
        builder.tensor(name, widest * 4);
    }
    for k in 0..fc {
        builder.tensor(&format!("act.codec.level{k}"), u64::from(max_rows) * 4);
    }
    let output = builder.tensor("act.codec.pcm", u64::from(max_rows * cfg.frame_samples) * 4);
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
        input: codes,
        output,
        input_shape: vec![u64::from(max_rows), u64::from(fc)],
    };
    let mut roles = BTreeMap::new();
    let mut positions = Vec::new();
    for &(batch, frames) in decode {
        let program = prefix.model.progs.len();
        let (p, pos) = program_for(
            prefix, cfg, batch, frames, codes, &lengths, None, splits, sites,
        )?;
        prefix = p;
        positions.push((pos, batch, frames));
        roles.insert(format!("decode.b{batch}.f{frames}"), program as u32);
    }
    for &(batch, frames) in steps {
        let program = prefix.model.progs.len();
        prefix = program_for(
            prefix,
            cfg,
            batch,
            frames,
            codes,
            &lengths,
            Some(steps),
            splits,
            sites,
        )?
        .0;
        roles.insert(format!("step.b{batch}.f{frames}"), program as u32);
    }
    prefix.output = output;
    Ok(Lowered {
        prefix,
        roles,
        positions,
        lengths,
        seed,
        bmax,
        max_rows,
    })
}

/// A transformer / ConvNeXt step chain inside one program: each op depends on the previous.
pub(crate) struct Seq {
    pub(crate) p: Option<StageProgram>,
    pub(crate) last: u32,
}

impl Seq {
    pub(crate) fn p(&mut self) -> &mut StageProgram {
        self.p.as_mut().unwrap()
    }

    pub(crate) fn done(&mut self, e: Emitted) -> u32 {
        self.last = e.done;
        e.output
    }

    /// `x @ w^T + b` as a pointwise Conv1dF32 (weights `[n][k]`), on split-bf16 wgmma with `splits`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn dense(
        &mut self,
        splits: Splits<'_>,
        x: u32,
        out: &str,
        rows: u32,
        k: u32,
        n: u32,
        w: &str,
        b: Option<&str>,
    ) -> Result<u32, String> {
        self.dense_with(
            splits,
            x,
            TensorRef::Named(out),
            None,
            rows,
            k,
            n,
            w,
            b,
            crate::pipeline::Conv1dMath::Tf32x3,
        )
    }

    /// `res += x @ w^T` in place through the conv's residual epilogue: the same bits as the dense
    /// into a scratch followed by a BinaryF32 add (`__fadd_rn(y, res)` with y the stored value),
    /// one op and one tensor pass fewer.
    pub(crate) fn dense_res(
        &mut self,
        splits: Splits<'_>,
        x: u32,
        res: u32,
        rows: u32,
        k: u32,
        n: u32,
        w: &str,
    ) -> Result<u32, String> {
        self.dense_with(
            splits,
            x,
            TensorRef::Handle(res),
            Some(res),
            rows,
            k,
            n,
            w,
            None,
            crate::pipeline::Conv1dMath::Tf32x3,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn dense_with_math(
        &mut self,
        splits: Splits<'_>,
        x: u32,
        out: &str,
        rows: u32,
        k: u32,
        n: u32,
        w: &str,
        b: Option<&str>,
        math: crate::pipeline::Conv1dMath,
    ) -> Result<u32, String> {
        self.dense_with(
            splits,
            x,
            TensorRef::Named(out),
            None,
            rows,
            k,
            n,
            w,
            b,
            math,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn dense_with(
        &mut self,
        splits: Splits<'_>,
        x: u32,
        output: TensorRef<'_>,
        residual: Option<u32>,
        rows: u32,
        k: u32,
        n: u32,
        w: &str,
        b: Option<&str>,
        math: crate::pipeline::Conv1dMath,
    ) -> Result<u32, String> {
        if math == crate::pipeline::Conv1dMath::F32 && splits.is_some() {
            return Err("FP32 dense math requires unsplit FP32 weights".into());
        }
        let split = splits.is_some_and(|s| {
            s.borrow_mut()
                .insert(w.trim_start_matches("w.").to_string(), (n, k, 1));
            true
        });
        let dep = self.last;
        let e = self.p().conv1d_f32_math(
            x,
            false,
            &[dep],
            Conv1dF32Stage {
                output,
                weight: TensorRef::Named(w),
                bias: b.map(TensorRef::Named),
                alpha: None,
                residual,
                lengths: None,
                batch: 1,
                in_rows: rows,
                in_channels: k,
                out_channels: n,
                kernel: 1,
                stride: 1,
                dilation_or_output_padding: 1,
                groups: 1,
                pad_before: 0,
                pad_after: 0,
                pad_mode: PadMode::Zero,
                input_activation: Activation::None,
                output_activation: Activation::None,
                slope: 0.0,
                weight_f16: false,
                split_bf16: split,
                weight_tap_major: false,
                wgmma: split,
                weight_split: split,
                dual_alpha: false,
                pinned: true,
                wgmma_ragged: false,
                input_split: false,
                bf16_taps: false,
                single_bf16: crate::emit_config::active().codec_bf16_1p,
                stream_in: None,
                output_split: false,
            },
            math,
        )?;
        Ok(self.done(e))
    }

    pub(crate) fn raw(
        &mut self,
        op: DevOp,
        units: u64,
        out: u32,
        fill: impl FnOnce(&mut packet::dev::DevInst),
    ) -> Result<u32, String> {
        let dep = self.last;
        let e = self.p().raw(op, units, &[dep], out, fill)?;
        Ok(self.done(e))
    }

    pub(crate) fn rms(
        &mut self,
        x: u32,
        out: u32,
        rows: u32,
        width: u32,
        gamma: &str,
        eps: f32,
    ) -> Result<u32, String> {
        let g = self.p().declare(gamma, u64::from(width) * 4);
        self.raw(DevOp::RmsNormF32, u64::from(rows).div_ceil(8), out, |d| {
            d.t[..3].copy_from_slice(&[out, x, g]);
            d.i[..6].copy_from_slice(&[rows, 1, width, 0, 1, 0]);
            d.f[0] = eps;
        })
    }

    pub(crate) fn binary(
        &mut self,
        a: u32,
        b: u32,
        op: BinaryOp,
        rows: u32,
        width: u32,
    ) -> Result<u32, String> {
        let dep = self.last;
        let e = self.p().binary_f32(
            a,
            b,
            &[dep],
            BinaryF32Stage {
                output: TensorRef::Handle(a),
                op,
                items: 1,
                rows,
                width,
                b_item_stride: 0,
                b_row_stride: width,
                b_col_stride: 1,
                scale: None,
            },
        )?;
        Ok(self.done(e))
    }

    pub(crate) fn unary(
        &mut self,
        x: u32,
        kind: Activation,
        rows: u32,
        width: u32,
    ) -> Result<u32, String> {
        let dep = self.last;
        let e = self.p().unary_f32(
            x,
            &[dep],
            UnaryF32Stage {
                output: TensorRef::Handle(x),
                param: None,
                rows,
                width,
                stride: 0,
                col0: 0,
                kind,
                p0: 0.0,
                p1: 0.0,
            },
        )?;
        Ok(self.done(e))
    }
}

/// A step program's runtime-written inputs (see [`step_inputs`]).
#[derive(Clone)]
struct StreamIo {
    slot: u32,
    slots: u32,
    pos: u32,
    rope_pos: u32,
    /// New rows per item at each resolution of [`Cfg::scales`].
    n: Vec<u32>,
}

/// The step programs' input tensors (role, name, elements); `stream.n.{k}` = new frames times
/// `lengths.{k}.rows_per_frame`.
/// With `xf_rpf` > 1 (Mimi) `rope_pos` covers the transformer rows and `stream.row_pos` is each
/// item's stream position in transformer rows (`pos * xf_rpf`).
fn step_inputs(scales: usize, steps: &[(u32, u32)], xf_rpf: u32) -> Vec<(String, String, u32)> {
    let b = steps.iter().map(|&(b, _)| b).max().unwrap_or(1);
    let rows = steps.iter().map(|&(b, n)| b * n).max().unwrap_or(1) * xf_rpf;
    let mut v: Vec<(String, String, u32)> = [("slot", b), ("pos", b), ("rope_pos", rows)]
        .into_iter()
        .map(|(r, e)| (format!("stream.{r}"), format!("in.codec.stream.{r}"), e))
        .collect();
    for k in 0..scales {
        v.push((format!("stream.n.{k}"), format!("in.codec.stream.n.{k}"), b));
    }
    if xf_rpf > 1 {
        v.push(("stream.row_pos".into(), "in.codec.stream.row_pos".into(), b));
    }
    v
}

/// Stream mode: `z = [state[slot] (tail rows); x]` into `act.codec.z`, then the state takes z's
/// last `tail` valid rows. The emitted signal is the store's: anything writing z follows it.
#[allow(clippy::too_many_arguments)]
fn carry(
    p: &mut StageProgram,
    io: &StreamIo,
    scale: usize,
    x: u32,
    dep: u32,
    state: &str,
    batch: u32,
    rows: u32,
    tail: u32,
    z_cols: u32,
    (cols, z_col0): (u32, u32),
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
        z_cols,
        z_col0,
    };
    let g = p.stream_tail_f32(
        &[dep],
        stage(StreamTailF32Mode::Gather {
            output: TensorRef::Named("act.codec.z"),
            src: x,
            pos: io.pos,
            src_stride: z_cols,
        }),
    )?;
    let s = p.stream_tail_f32(&[g.done], stage(StreamTailF32Mode::Store { z: g.output }))?;
    Ok(Emitted {
        output: g.output,
        done: s.done,
    })
}

/// A decode program, or with `step` a stateful stream step over `frames` new frames per item:
/// every causal conv with kernel > 1 and every attention layer runs over its carried tail
/// ([`carry`]); the rest is row-local.
#[allow(clippy::too_many_arguments)]
#[allow(clippy::too_many_arguments)]
fn program_for(
    prefix: PacketPrefix,
    cfg: &Cfg,
    batch: u32,
    frames: u32,
    codes: u32,
    lengths: &[u32],
    steps: Option<&[(u32, u32)]>,
    splits: Splits<'_>,
    sites: Option<&crate::RewriteSites>,
) -> Result<(PacketPrefix, u32), String> {
    if cfg.mimi {
        return mimi_program_for(
            prefix, cfg, batch, frames, codes, lengths, steps, splits, sites,
        );
    }
    let fc = cfg.sizes.len() as u32;
    let n = batch * frames;
    let dim = cfg.dim;
    let mut p = prefix.program();
    let step = steps.is_some();
    let io = steps.map(|steps| {
        let h: Vec<u32> = step_inputs(lengths.len(), steps, cfg.xf_rows_per_frame())
            .iter()
            .map(|(_, name, e)| p.declare(name, u64::from(*e) * 4))
            .collect();
        StreamIo {
            slot: h[0],
            slots: cfg.stream_slots,
            pos: h[1],
            rope_pos: h[2],
            n: h[3..].to_vec(),
        }
    });
    let pos = match &io {
        Some(io) => io.rope_pos,
        None => p.declare(&format!("c.codec.pos.b{batch}.f{frames}"), u64::from(n) * 4),
    };
    let len = |k: usize| {
        if step {
            packet::dev::TENSOR_NONE
        } else {
            lengths[k]
        }
    };
    let fuse = ConvFusions(sites);
    // Stream mode: `c` over its carried tail at resolution `k`, unpadded (a transposed conv k = 2s
    // carries one input row and crops s rows each side), so it outputs only the new rows.
    let stateful = |p: &mut StageProgram,
                    x: u32,
                    dep: u32,
                    mut c: Conv,
                    state: String,
                    k: usize|
     -> Result<Emitted, String> {
        let Some(io) = &io else {
            return fused_conv(p, fuse, splits, x, dep, c);
        };
        let tail = if c.transpose {
            1
        } else {
            (c.kernel - 1) * c.dilation
        };
        let rows = c.in_rows;
        c.in_rows += tail;
        (c.pad, c.pad_after) = if c.transpose {
            (c.stride, Some(c.kernel - c.stride))
        } else {
            (0, Some(0))
        };
        c.len = packet::dev::TENSOR_NONE;
        // The bf16 taps arm and the staged input-SnakeBeta conv read [state; x] in place (no z, no
        // separate input SnakeBeta); the state takes its new tail after the conv has read the old
        // one. Both arms exist only in the Hopper objects that split-bf16 emits target.
        if crate::codec::bf16_taps_ok(&c, splits.is_some())
            || (splits.is_some() && crate::codec::staged_beta_ok(&c))
        {
            c.stream_in = Some((state.clone(), io.slot, io.pos));
            let cin = c.cin;
            let e = fused_conv(p, fuse, splits, x, dep, c)?;
            let s = p.stream_tail_f32(
                &[e.done],
                StreamTailF32Stage {
                    mode: StreamTailF32Mode::StoreSrc {
                        src: x,
                        pos: io.pos,
                        src_stride: cin,
                    },
                    state: TensorRef::Named(&state),
                    slot: io.slot,
                    n: io.n[k],
                    items: batch,
                    slots: io.slots,
                    tail,
                    rows,
                    cols: cin,
                    z_cols: cin,
                    z_col0: 0,
                },
            )?;
            return Ok(Emitted {
                output: e.output,
                done: s.done,
            });
        }
        let z = carry(
            p,
            io,
            k,
            x,
            dep,
            &state,
            batch,
            rows,
            tail,
            c.cin,
            (c.cin, 0),
        )?;
        c.input_is_temp = true;
        fused_conv(p, fuse, splits, z.output, z.done, c)
    };

    // Codebook k's codes -> level k, then z = sum_k table_k[code_k].
    let mut deps = Vec::new();
    for k in 0..fc {
        deps.push(
            p.copy_cols_f32(
                codes,
                &[],
                CopyColsF32Stage {
                    output: TensorRef::Named(&format!("act.codec.level{k}")),
                    items: batch,
                    rows: frames,
                    cols: 1,
                    in_item_stride: frames * fc,
                    in_stride: fc,
                    in_offset: k,
                    out_item_stride: frames,
                    out_stride: 1,
                    out_offset: 0,
                },
                None,
            )?
            .done,
        );
    }
    let mut last = None;
    for k in 0..fc {
        let level = p_handle(&p, &format!("act.codec.level{k}"));
        let e = p.gather_rows_f32(
            &last.map_or(deps.clone(), |d| vec![d]),
            GatherRowsF32Stage {
                output: TensorRef::Named(if cfg.breeze {
                    "act.codec.c"
                } else {
                    "act.codec.a"
                }),
                table: TensorRef::Named(&format!("w.vq.T{k}")),
                table_rows: cfg.sizes[k as usize],
                index: Some(level),
                rows: n,
                width: cfg.vq_dim,
                vocab: cfg.sizes[k as usize],
                rows_per_item: frames,
                repeat: 1,
                index_item_stride: frames,
                table_item_stride: 0,
                table_f16: false,
                accumulate: k > 0,
                out_stride: 0,
                out_col0: 0,
            },
        )?;
        last = Some(e.done);
    }
    let mut last = last.unwrap();
    if cfg.breeze {
        // Causal pre-conv (vq_dim -> latent), then the transformer's input projection.
        let c = p_handle(&p, "act.codec.c");
        let k = cfg.pre_kernel;
        let pre = Conv {
            output: "act.codec.b",
            weight: "w.pre.w".into(),
            bias: Some("w.pre.b".into()),
            alpha: None,
            batch,
            in_rows: frames,
            cin: cfg.vq_dim,
            cout: cfg.latent,
            kernel: k,
            stride: 1,
            dilation: 1,
            groups: 1,
            pad: k - 1,
            pad_after: Some(0),
            len: len(0),
            act_in: Activation::None,
            act_out: Activation::None,
            residual: None,
            transpose: false,
            input_is_temp: false,
            row_scale: None,
            alpha_out: None,
            taps_wgmma: crate::emit_config::active().codec_dec_in_wgmma,
            tap_major: true,
            stream_in: None,
            wgmma_ragged: false,
        };
        last = stateful(&mut p, c, last, pre, "state.codec.pre".into(), 0)?.done;
    }
    let mut s = Seq { p: Some(p), last };
    let x = p_handle(s.p(), "act.codec.a");
    let h = p_handle(s.p(), "act.codec.b");
    if cfg.breeze {
        s.dense(
            splits,
            h,
            "act.codec.a",
            n,
            cfg.latent,
            dim,
            "w.post.in.w",
            Some("w.post.in.b"),
        )?;
    }
    let (hd, heads, aw) = (cfg.head_dim, cfg.heads, cfg.attn());
    // Stream mode: each layer carries the last window - 1 rotated K | V rows.
    let history = cfg.window.saturating_sub(1);
    if step && history == 0 {
        return Err("fish codec step: needs a bounded attention window".into());
    }
    let ring = step && cfg.ring_kv;
    if ring && (!cfg.breeze || hd != 64 || history > 255) {
        return Err(
            "codec ring KV needs Breeze or Mimi, 64-wide heads and a window of 2..256".into(),
        );
    }
    for l in 0..cfg.layers {
        let w = |s: &str| format!("w.post.layers.{l}.{s}");
        s.rms(x, h, n, dim, &w("attn_norm"), cfg.eps)?;
        let qkv = s.dense(splits, h, "act.codec.c", n, dim, 3 * aw, &w("wqkv"), None)?;
        // q and k are adjacent: one rotation over 2 * heads heads of the 3 * aw columns.
        s.raw(
            DevOp::RopeAxialF32,
            u64::from(n * 2 * heads * hd / 2).div_ceil(2048),
            qkv,
            |d| {
                d.t[..2].copy_from_slice(&[qkv, pos]);
                d.i[..7].copy_from_slice(&[
                    n,
                    2 * heads,
                    hd,
                    3 * aw,
                    1,
                    0,
                    if cfg.breeze { 0 } else { 2 },
                ]);
                d.f[0] = cfg.theta;
            },
        )?;
        let current_qkv = qkv;
        let ring_state = format!("state.codec.kv{l}");
        // Ring KV: the state is a per-slot ring of rotated K | V rows; a step of at most 4 rows
        // attends to it in place, a longer one gathers it first; the ring takes the new rows after.
        let (qkv, kv_rows, stream) = match &io {
            Some(_) if ring && frames <= 4 => (qkv, frames, None),
            Some(io) if ring => {
                let dep = s.last;
                let z = s.p().stream_tail_f32(
                    &[dep],
                    StreamTailF32Stage {
                        mode: StreamTailF32Mode::RingGather {
                            output: TensorRef::Named("act.codec.z"),
                            src: qkv,
                            pos: io.pos,
                            src_stride: 3 * aw,
                        },
                        state: TensorRef::Named(&ring_state),
                        slot: io.slot,
                        n: io.n[0],
                        items: batch,
                        slots: cfg.stream_slots,
                        tail: history,
                        rows: frames,
                        cols: 2 * aw,
                        z_cols: 3 * aw,
                        z_col0: aw,
                    },
                )?;
                s.last = z.done;
                (
                    z.output,
                    history + frames,
                    Some(AttentionStream {
                        pos: io.pos,
                        history,
                    }),
                )
            }
            Some(io) => {
                let dep = s.last;
                let z = carry(
                    s.p(),
                    io,
                    0,
                    qkv,
                    dep,
                    &ring_state,
                    batch,
                    frames,
                    history,
                    3 * aw,
                    (2 * aw, aw),
                )?;
                s.last = z.done;
                (
                    z.output,
                    history + frames,
                    Some(AttentionStream {
                        pos: io.pos,
                        history,
                    }),
                )
            }
            None => (qkv, frames, None),
        };
        let dep = s.last;
        let e = match &io {
            Some(io) if ring && frames <= 4 => s.p().ring_attention_f32(
                qkv,
                &[dep],
                RingAttentionF32Stage {
                    output: TensorRef::Named("act.codec.s"),
                    state: TensorRef::Named(&ring_state),
                    slot: io.slot,
                    lengths: io.n[0],
                    positions: io.pos,
                    batch,
                    rows: frames,
                    heads,
                    history,
                    slots: cfg.stream_slots,
                    scale: 1.0 / (hd as f32).sqrt(),
                },
            )?,
            _ => s.p().attention_f32(
                qkv,
                qkv,
                qkv,
                &[dep],
                AttentionF32Stage {
                    output: TensorRef::Named("act.codec.s"),
                    key_lengths: (!step).then(|| lengths[0]),
                    bias: None,
                    batch,
                    q_rows: frames,
                    kv_rows,
                    heads,
                    head_width: hd,
                    in_stride: 3 * aw,
                    k_col0: aw,
                    v_col0: 2 * aw,
                    causal: true,
                    scale: 1.0 / (hd as f32).sqrt(),
                    bias_head_stride: 0,
                    relative: false,
                    key_length_heads: 0,
                    prefix: None,
                    window: cfg.window,
                    stream,
                },
            )?,
        };
        let at = s.done(e);
        if let Some(io) = io.as_ref().filter(|_| ring) {
            let dep = s.last;
            let stored = s.p().stream_tail_f32(
                &[dep],
                StreamTailF32Stage {
                    mode: StreamTailF32Mode::RingStore {
                        src: current_qkv,
                        pos: io.pos,
                        src_stride: 3 * aw,
                    },
                    state: TensorRef::Named(&ring_state),
                    slot: io.slot,
                    n: io.n[0],
                    items: batch,
                    slots: cfg.stream_slots,
                    tail: history,
                    rows: frames,
                    cols: 2 * aw,
                    z_cols: 3 * aw,
                    z_col0: aw,
                },
            )?;
            s.last = stored.done;
        }
        s.dense_res(splits, at, x, n, aw, dim, &w("wo_s"))?;
        s.rms(x, h, n, dim, &w("ffn_norm"), cfg.eps)?;
        let g = s.dense(splits, h, "act.codec.c", n, dim, cfg.inter, &w("w1"), None)?;
        let u = s.dense(splits, h, "act.codec.s", n, dim, cfg.inter, &w("w3"), None)?;
        s.unary(g, Activation::Silu, n, cfg.inter)?;
        s.binary(g, u, BinaryOp::Mul, n, cfg.inter)?;
        s.dense_res(splits, g, x, n, cfg.inter, dim, &w("w2_s"))?;
    }
    s.rms(x, x, n, dim, "w.post.norm", cfg.eps)?;
    let stream = if cfg.breeze {
        s.dense(
            splits,
            x,
            "act.codec.b",
            n,
            dim,
            cfg.latent,
            "w.post.out.w",
            Some("w.post.out.b"),
        )?
    } else {
        x
    };
    let dim = cfg.latent;

    let ragged = cfg.breeze && crate::emit_config::active().codec_wgmma_ragged;
    let conv = |output: &'static str,
                weight: String,
                bias: Option<String>,
                in_rows: u32,
                cin: u32,
                cout: u32,
                kernel: u32| Conv {
        output,
        weight,
        bias,
        alpha: None,
        batch,
        in_rows,
        cin,
        cout,
        kernel,
        stride: 1,
        dilation: 1,
        groups: 1,
        pad: kernel - 1,
        pad_after: Some(0),
        len: len(0),
        act_in: Activation::None,
        act_out: Activation::None,
        residual: None,
        transpose: false,
        input_is_temp: false,
        row_scale: None,
        alpha_out: None,
        taps_wgmma: false,
        tap_major: true,
        stream_in: None,
        wgmma_ragged: ragged,
    };
    let other = |e: u32| if e == x { "act.codec.b" } else { "act.codec.a" };
    let snake = if cfg.breeze {
        Activation::SnakeBeta
    } else {
        Activation::Snake
    };
    let mut cur = Emitted {
        output: stream,
        done: s.last,
    };
    let mut rows = frames;
    for (u, &(stride, ln_eps)) in cfg.ups.iter().enumerate() {
        let w = |s: &str| format!("w.up{u}.{s}");
        // Breeze under split-bf16: kernel = stride, so the transposed conv is a pointwise conv to
        // stride x dim columns over the phase-major weights ([stride][dim][dim]), whose rows read
        // back as stride output rows each (bias repeated per phase, `.b_rep`). It leaves 3xTF32
        // for the split-bf16 wgmma tile, so it shares the knob of the other PCM-changing routes.
        let pointwise = cfg.breeze
            && splits.is_some()
            && crate::emit_config::active().codec_dec_in_wgmma
            && dim % 4 == 0
            && dim >= 16;
        let mut c = if pointwise {
            conv(
                other(cur.output),
                w("convt.w"),
                Some(w("convt.b_rep")),
                rows,
                dim,
                stride * dim,
                1,
            )
        } else {
            let mut c = conv(
                other(cur.output),
                w("convt.w"),
                Some(w("convt.b")),
                rows,
                dim,
                dim,
                stride,
            );
            c.transpose = true;
            c.stride = stride;
            c.dilation = 0;
            c.pad = 0;
            c
        };
        c.len = len(u);
        let mut p = s.p.take().unwrap();
        let up = fused_conv(&mut p, fuse, splits, cur.output, cur.done, c)?;
        rows *= stride;
        let mut c = conv(
            "act.codec.c",
            w("cnx.dw.w"),
            Some(w("cnx.dw.b")),
            rows,
            dim,
            dim,
            7,
        );
        c.groups = dim;
        c.len = len(u + 1);
        let dw = stateful(
            &mut p,
            up.output,
            up.done,
            c,
            format!("state.codec.up{u}.dw"),
            u + 1,
        )?;
        let e = p.layer_norm_f32(
            dw.output,
            &[dw.done],
            LayerNormRowsF32Stage {
                output: TensorRef::Handle(dw.output),
                gamma: Some(TensorRef::Named(&w("cnx.ln.w"))),
                beta: Some(TensorRef::Named(&w("cnx.ln.b"))),
                rows: batch * rows,
                width: dim,
                epsilon: ln_eps,
                activation: Activation::None,
                add_row: None,
                output_split: false,
            },
        )?;
        s = Seq {
            p: Some(p),
            last: e.done,
        };
        let y = s.dense(
            splits,
            dw.output,
            "act.codec.s",
            batch * rows,
            dim,
            4 * dim,
            &w("cnx.1.w"),
            Some(&w("cnx.1.b")),
        )?;
        s.unary(y, Activation::GeluErf, batch * rows, 4 * dim)?;
        let z = s.dense(
            splits,
            y,
            "act.codec.c",
            batch * rows,
            4 * dim,
            dim,
            &w("cnx.2.w_s"),
            Some(&w("cnx.2.b_s")),
        )?;
        s.binary(up.output, z, BinaryOp::Add, batch * rows, dim)?;
        cur = Emitted {
            output: up.output,
            done: s.last,
        };
    }
    let mut p = s.p.take().unwrap();
    let c = conv(
        other(cur.output),
        "w.dec.in.w".into(),
        Some("w.dec.in.b".into()),
        rows,
        dim,
        cfg.channels,
        7,
    );
    let mut c = c;
    c.len = len(cfg.ups.len());
    c.taps_wgmma = crate::emit_config::active().codec_dec_in_wgmma;
    cur = stateful(
        &mut p,
        cur.output,
        cur.done,
        c,
        "state.codec.dec.in".into(),
        cfg.ups.len(),
    )?;
    for (i, b) in cfg.blocks.iter().enumerate() {
        let w = |s: &str| format!("w.dec.blk{i}.{s}");
        let k_out = cfg.ups.len() + 1 + i;
        let len_out = len(k_out);
        let len_in = len(cfg.ups.len() + i);
        // Causal transposed conv: (rows - 1) * s + k outputs, the last k - s cropped.
        let mut c = conv(
            other(cur.output),
            w("up.w"),
            Some(w("up.b")),
            rows,
            b.cin,
            b.cout,
            b.kernel,
        );
        c.alpha = Some(w("snake"));
        c.act_in = snake;
        c.transpose = true;
        c.stride = b.stride;
        c.dilation = 0;
        c.pad = 0;
        c.pad_after = Some(b.kernel - b.stride);
        c.len = len_in;
        c.input_is_temp = true;
        cur = stateful(
            &mut p,
            cur.output,
            cur.done,
            c,
            format!("state.codec.blk{i}.up"),
            cfg.ups.len() + i,
        )?;
        rows *= b.stride;
        for (j, &d) in b.dilations.iter().enumerate() {
            let pre = w(&format!("ru{j}"));
            let mut c = conv(
                "act.codec.c",
                format!("{pre}.c1.w"),
                Some(format!("{pre}.c1.b")),
                rows,
                b.cout,
                b.cout,
                7,
            );
            c.taps_wgmma = true;
            c.act_in = snake;
            c.dilation = d;
            c.pad = 6 * d;
            c.len = len_out;
            // Breeze under split-bf16: the output SnakeBeta (`a2`) fuses into the taps epilogue.
            let beta_fused = cfg.breeze && splits.is_some();
            if cfg.breeze && !beta_fused {
                c.alpha = Some(format!("{pre}.a1"));
            } else {
                c.alpha_out = Some(format!("{pre}.a12"));
                c.act_out = if cfg.breeze {
                    Activation::SnakeBeta
                } else {
                    Activation::Snake
                };
            }
            let mut h = stateful(
                &mut p,
                cur.output,
                cur.done,
                c,
                format!("state.codec.blk{i}.ru{j}"),
                k_out,
            )?;
            if cfg.breeze && !beta_fused {
                h = snake_beta(&mut p, h, &format!("{pre}.a2"), batch * rows, b.cout)?;
            }
            let mut c = conv(
                other(cur.output),
                format!("{pre}.c2.w"),
                Some(format!("{pre}.c2.b")),
                rows,
                b.cout,
                b.cout,
                1,
            );
            c.residual = Some(cur.output);
            c.len = len_out;
            c.input_is_temp = true;
            cur = fused_conv(&mut p, fuse, splits, h.output, h.done, c)?;
        }
    }
    let last_c = cfg.blocks.last().map_or(cfg.channels, |b| b.cout);
    let mut c = conv(
        "act.codec.pcm",
        "w.dec.out.w".into(),
        Some("w.dec.out.b".into()),
        rows,
        last_c,
        1,
        7,
    );
    c.alpha = Some("w.dec.out.snake".into());
    c.act_in = snake;
    c.act_out = if cfg.breeze {
        Activation::None
    } else {
        Activation::Tanh
    };
    c.len = len(lengths.len() - 1);
    let pcm = stateful(
        &mut p,
        cur.output,
        cur.done,
        c,
        "state.codec.dec.out".into(),
        lengths.len() - 1,
    )?;
    if cfg.breeze {
        p.unary_f32(
            pcm.output,
            &[pcm.done],
            UnaryF32Stage {
                output: TensorRef::Handle(pcm.output),
                param: None,
                rows: batch * rows,
                width: 1,
                stride: 0,
                col0: 0,
                kind: Activation::Clamp,
                p0: -1.0,
                p1: 1.0,
            },
        )?;
    }
    Ok((p.finish(n), pos))
}

/// [`program_for`] for Kyutai Mimi (`cfg.mimi`, see the module doc). Scale 0 is the frames, scale 1
/// the transformer rows (`xf_rows_per_frame` per frame), then one per decoder block. In stream mode
/// the attention's history is counted in transformer rows (`stream.row_pos`).
#[allow(clippy::too_many_arguments)]
#[allow(clippy::too_many_arguments)]
fn mimi_program_for(
    prefix: PacketPrefix,
    cfg: &Cfg,
    batch: u32,
    frames: u32,
    codes: u32,
    lengths: &[u32],
    steps: Option<&[(u32, u32)]>,
    splits: Splits<'_>,
    sites: Option<&crate::RewriteSites>,
) -> Result<(PacketPrefix, u32), String> {
    let fc = cfg.sizes.len() as u32;
    let n = batch * frames;
    let rpf = cfg.xf_rows_per_frame();
    let t = frames * rpf;
    let nt = batch * t;
    let dim = cfg.dim;
    let scales = lengths.len();
    let mut p = prefix.program();
    let step = steps.is_some();
    let io = steps.map(|steps| {
        let h: Vec<u32> = step_inputs(scales, steps, rpf)
            .iter()
            .map(|(_, name, e)| p.declare(name, u64::from(*e) * 4))
            .collect();
        let io = StreamIo {
            slot: h[0],
            slots: cfg.stream_slots,
            pos: h[1],
            rope_pos: h[2],
            n: h[3..3 + scales].to_vec(),
        };
        (io, h[3 + scales])
    });
    let pos = match &io {
        Some((io, _)) => io.rope_pos,
        None => p.declare(
            &format!("c.codec.pos.b{batch}.f{frames}"),
            u64::from(nt) * 4,
        ),
    };
    let len = |k: usize| {
        if step {
            packet::dev::TENSOR_NONE
        } else {
            lengths[k]
        }
    };
    let fuse = ConvFusions(sites);
    let stateful = |p: &mut StageProgram,
                    x: u32,
                    dep: u32,
                    mut c: Conv,
                    state: String,
                    k: usize|
     -> Result<Emitted, String> {
        let Some((io, _)) = &io else {
            return fused_conv(p, fuse, splits, x, dep, c);
        };
        let tail = if c.transpose {
            1
        } else {
            (c.kernel - 1) * c.dilation
        };
        let z = carry(
            p,
            io,
            k,
            x,
            dep,
            &state,
            batch,
            c.in_rows,
            tail,
            c.cin,
            (c.cin, 0),
        )?;
        c.in_rows += tail;
        (c.pad, c.pad_after) = if c.transpose {
            (c.stride, Some(c.kernel - c.stride))
        } else {
            (0, Some(0))
        };
        c.len = packet::dev::TENSOR_NONE;
        c.input_is_temp = true;
        fused_conv(p, fuse, splits, z.output, z.done, c)
    };
    let conv = |output: &'static str,
                weight: &str,
                bias: Option<&str>,
                in_rows: u32,
                cin: u32,
                cout: u32,
                kernel: u32| Conv {
        output,
        weight: weight.to_string(),
        bias: bias.map(str::to_string),
        alpha: None,
        batch,
        in_rows,
        cin,
        cout,
        kernel,
        stride: 1,
        dilation: 1,
        groups: 1,
        pad: kernel - 1,
        pad_after: Some(0),
        len: len(0),
        act_in: Activation::None,
        act_out: Activation::None,
        residual: None,
        transpose: false,
        input_is_temp: false,
        row_scale: None,
        alpha_out: None,
        taps_wgmma: false,
        tap_major: true,
        stream_in: None,
        wgmma_ragged: false,
    };
    // A causal ConvTranspose k = 2s: (rows - 1) * s + k outputs, the last k - s cropped.
    let convt = |mut c: Conv, stride: u32| {
        c.transpose = true;
        c.stride = stride;
        c.dilation = 0;
        c.pad = 0;
        c.pad_after = Some(c.kernel - stride);
        c.input_is_temp = true;
        c
    };

    // Codebook k's codes -> level k, then the folded tables summed into act.codec.c.
    let mut deps = Vec::new();
    for k in 0..fc {
        deps.push(
            p.copy_cols_f32(
                codes,
                &[],
                CopyColsF32Stage {
                    output: TensorRef::Named(&format!("act.codec.level{k}")),
                    items: batch,
                    rows: frames,
                    cols: 1,
                    in_item_stride: frames * fc,
                    in_stride: fc,
                    in_offset: k,
                    out_item_stride: frames,
                    out_stride: 1,
                    out_offset: 0,
                },
                None,
            )?
            .done,
        );
    }
    let mut last = None;
    for k in 0..fc {
        let level = p_handle(&p, &format!("act.codec.level{k}"));
        let e = p.gather_rows_f32(
            &last.map_or(deps.clone(), |d| vec![d]),
            GatherRowsF32Stage {
                output: TensorRef::Named("act.codec.c"),
                table: TensorRef::Named(&format!("w.vq.T{k}")),
                table_rows: cfg.sizes[k as usize],
                index: Some(level),
                rows: n,
                width: dim,
                vocab: cfg.sizes[k as usize],
                rows_per_item: frames,
                repeat: 1,
                index_item_stride: frames,
                table_item_stride: 0,
                table_f16: false,
                accumulate: k > 0,
                out_stride: 0,
                out_col0: 0,
            },
        )?;
        last = Some(e.done);
    }
    let embed = p_handle(&p, "act.codec.c");
    let mut c = convt(
        conv("act.codec.a", "w.pre_up.w", None, frames, dim, dim, 2 * rpf),
        rpf,
    );
    c.len = len(0);
    let up = stateful(
        &mut p,
        embed,
        last.unwrap(),
        c,
        "state.codec.pre_up".into(),
        0,
    )?;

    let mut s = Seq {
        p: Some(p),
        last: up.done,
    };
    let x = up.output;
    let h = p_handle(s.p(), "act.codec.b");
    let (hd, heads, aw) = (cfg.head_dim, cfg.heads, cfg.attn());
    let history = cfg.window.saturating_sub(1);
    if step && history == 0 {
        return Err("mimi codec step: needs a bounded attention window".into());
    }
    let ring = step && cfg.ring_kv;
    if ring && (hd != 64 || history == 0 || history > 255) {
        return Err("codec ring KV needs 64-wide heads and a window of 2..256".into());
    }
    let ln = |s: &mut Seq, w: String| -> Result<(), String> {
        let dep = s.last;
        let e = s.p().layer_norm_f32(
            x,
            &[dep],
            LayerNormRowsF32Stage {
                output: TensorRef::Handle(h),
                gamma: Some(TensorRef::Named(&format!("{w}.w"))),
                beta: Some(TensorRef::Named(&format!("{w}.b"))),
                rows: nt,
                width: dim,
                epsilon: cfg.eps,
                activation: Activation::None,
                add_row: None,
                output_split: false,
            },
        )?;
        s.done(e);
        Ok(())
    };
    for l in 0..cfg.layers {
        let w = |s: &str| format!("w.post.layers.{l}.{s}");
        ln(&mut s, w("ln1"))?;
        let qkv = s.dense(splits, h, "act.codec.c", nt, dim, 3 * aw, &w("wqkv"), None)?;
        s.raw(
            DevOp::RopeAxialF32,
            u64::from(nt * 2 * heads * hd / 2).div_ceil(2048),
            qkv,
            |d| {
                d.t[..2].copy_from_slice(&[qkv, pos]);
                d.i[..7].copy_from_slice(&[nt, 2 * heads, hd, 3 * aw, 1, 0, 0]);
                d.f[0] = cfg.theta;
            },
        )?;
        let current_qkv = qkv;
        let ring_state = format!("state.codec.kv{l}");
        let (qkv, kv_rows, stream) = match &io {
            Some(_) if ring && t <= 4 => (qkv, t, None),
            Some((io, row_pos)) if ring => {
                let dep = s.last;
                let z = s.p().stream_tail_f32(
                    &[dep],
                    StreamTailF32Stage {
                        mode: StreamTailF32Mode::RingGather {
                            output: TensorRef::Named("act.codec.z"),
                            src: qkv,
                            pos: *row_pos,
                            src_stride: 3 * aw,
                        },
                        state: TensorRef::Named(&ring_state),
                        slot: io.slot,
                        n: io.n[1],
                        items: batch,
                        slots: cfg.stream_slots,
                        tail: history,
                        rows: t,
                        cols: 2 * aw,
                        z_cols: 3 * aw,
                        z_col0: aw,
                    },
                )?;
                s.last = z.done;
                (
                    z.output,
                    history + t,
                    Some(AttentionStream {
                        pos: *row_pos,
                        history,
                    }),
                )
            }
            Some((io, row_pos)) => {
                let dep = s.last;
                let z = carry(
                    s.p(),
                    io,
                    1,
                    qkv,
                    dep,
                    &ring_state,
                    batch,
                    t,
                    history,
                    3 * aw,
                    (2 * aw, aw),
                )?;
                s.last = z.done;
                (
                    z.output,
                    history + t,
                    Some(AttentionStream {
                        pos: *row_pos,
                        history,
                    }),
                )
            }
            None => (qkv, t, None),
        };
        let dep = s.last;
        let e = if ring && t <= 4 {
            let (io, row_pos) = io.as_ref().unwrap();
            s.p().ring_attention_f32(
                qkv,
                &[dep],
                RingAttentionF32Stage {
                    output: TensorRef::Named("act.codec.s"),
                    state: TensorRef::Named(&ring_state),
                    slot: io.slot,
                    lengths: io.n[1],
                    positions: *row_pos,
                    batch,
                    rows: t,
                    heads,
                    history,
                    slots: cfg.stream_slots,
                    scale: 1.0 / (hd as f32).sqrt(),
                },
            )?
        } else {
            s.p().attention_f32(
                qkv,
                qkv,
                qkv,
                &[dep],
                AttentionF32Stage {
                    output: TensorRef::Named("act.codec.s"),
                    key_lengths: (!step).then(|| lengths[1]),
                    bias: None,
                    batch,
                    q_rows: t,
                    kv_rows,
                    heads,
                    head_width: hd,
                    in_stride: 3 * aw,
                    k_col0: aw,
                    v_col0: 2 * aw,
                    causal: true,
                    scale: 1.0 / (hd as f32).sqrt(),
                    bias_head_stride: 0,
                    relative: false,
                    key_length_heads: 0,
                    prefix: None,
                    window: cfg.window,
                    stream,
                },
            )?
        };
        let at = s.done(e);
        if ring {
            let (io, row_pos) = io.as_ref().unwrap();
            let dep = s.last;
            let stored = s.p().stream_tail_f32(
                &[dep],
                StreamTailF32Stage {
                    mode: StreamTailF32Mode::RingStore {
                        src: current_qkv,
                        pos: *row_pos,
                        src_stride: 3 * aw,
                    },
                    state: TensorRef::Named(&ring_state),
                    slot: io.slot,
                    n: io.n[1],
                    items: batch,
                    slots: cfg.stream_slots,
                    tail: history,
                    rows: t,
                    cols: 2 * aw,
                    z_cols: 3 * aw,
                    z_col0: aw,
                },
            )?;
            s.last = stored.done;
        }
        s.dense_res(splits, at, x, nt, aw, dim, &w("wo_s"))?;
        ln(&mut s, w("ln2"))?;
        let g = s.dense(
            splits,
            h,
            "act.codec.c",
            nt,
            dim,
            cfg.inter,
            &w("fc1"),
            None,
        )?;
        s.unary(g, Activation::GeluErf, nt, cfg.inter)?;
        s.dense_res(splits, g, x, nt, cfg.inter, dim, &w("fc2_s"))?;
    }

    let mut p = s.p.take().unwrap();
    let other = |e: u32| if e == x { "act.codec.b" } else { "act.codec.a" };
    let mut c = conv(
        other(x),
        "w.dec.in.w",
        Some("w.dec.in.b"),
        t,
        dim,
        cfg.channels,
        7,
    );
    c.len = len(1);
    let mut cur = stateful(&mut p, x, s.last, c, "state.codec.dec.in".into(), 1)?;
    let mut rows = t;
    for (i, b) in cfg.blocks.iter().enumerate() {
        let w = |s: &str| format!("w.dec.blk{i}.{s}");
        let (k_in, k_out) = (1 + i, 2 + i);
        let mut c = convt(
            conv(
                other(cur.output),
                &w("up.w"),
                Some(&w("up.b")),
                rows,
                b.cin,
                b.cout,
                b.kernel,
            ),
            b.stride,
        );
        c.act_in = Activation::Elu;
        c.len = len(k_in);
        cur = stateful(
            &mut p,
            cur.output,
            cur.done,
            c,
            format!("state.codec.blk{i}.up"),
            k_in,
        )?;
        rows *= b.stride;
        let half = b.cout / 2;
        let mut c = conv(
            "act.codec.c",
            &w("ru0.c1.w"),
            Some(&w("ru0.c1.b")),
            rows,
            b.cout,
            half,
            cfg.res_kernel,
        );
        c.act_in = Activation::Elu;
        c.len = len(k_out);
        let r = stateful(
            &mut p,
            cur.output,
            cur.done,
            c,
            format!("state.codec.blk{i}.ru0"),
            k_out,
        )?;
        let mut c = conv(
            other(cur.output),
            &w("ru0.c2.w"),
            Some(&w("ru0.c2.b")),
            rows,
            half,
            b.cout,
            1,
        );
        c.act_in = Activation::Elu;
        c.residual = Some(cur.output);
        c.len = len(k_out);
        c.input_is_temp = true;
        cur = fused_conv(&mut p, fuse, splits, r.output, r.done, c)?;
    }
    let last_c = cfg.blocks.last().map_or(cfg.channels, |b| b.cout);
    let mut c = conv(
        "act.codec.pcm",
        "w.dec.out.w",
        Some("w.dec.out.b"),
        rows,
        last_c,
        1,
        cfg.out_kernel,
    );
    c.act_in = Activation::Elu;
    c.len = len(scales - 1);
    stateful(
        &mut p,
        cur.output,
        cur.done,
        c,
        "state.codec.dec.out".into(),
        scales - 1,
    )?;
    Ok((p.finish(n), pos))
}

/// In-place SnakeBeta over `rows x width` of `x` (parameter `[a | r]`).
fn snake_beta(
    p: &mut StageProgram,
    x: Emitted,
    param: &str,
    rows: u32,
    width: u32,
) -> Result<Emitted, String> {
    p.unary_f32(
        x.output,
        &[x.done],
        UnaryF32Stage {
            output: TensorRef::Handle(x.output),
            param: Some(TensorRef::Named(param)),
            rows,
            width,
            stride: 0,
            col0: 0,
            kind: Activation::SnakeBeta,
            p0: 0.0,
            p1: 0.0,
        },
    )
}

#[allow(clippy::too_many_arguments)]
fn section(
    prefix: &PacketPrefix,
    cfg: &Cfg,
    roles: BTreeMap<String, u32>,
    bmax: u32,
    max_rows: u32,
    lengths: &[u32],
    scales: &[u32],
    seed: u32,
    steps: &[(u32, u32)],
) -> Result<packet::devbuild::SectionData, String> {
    use plow_asset::packet_pipeline::{
        PacketPipeline, PacketPipelines, PipelineDType, PipelineTensor, SECTION, VERSION,
    };
    let t = |h: u32| prefix.model.tensors[h as usize].name.clone();
    let fc = cfg.sizes.len() as u64;
    let mut tensors = BTreeMap::from([
        (
            "codes".into(),
            PipelineTensor {
                name: t(prefix.input),
                dtype: PipelineDType::U32,
                shape: vec![u64::from(max_rows) * fc],
            },
        ),
        (
            "seed".into(),
            PipelineTensor {
                name: t(seed),
                dtype: PipelineDType::U32,
                shape: vec![u64::from(bmax) * 2],
            },
        ),
        (
            "pcm".into(),
            PipelineTensor {
                name: t(prefix.output),
                dtype: PipelineDType::F32,
                shape: vec![u64::from(max_rows * cfg.frame_samples)],
            },
        ),
    ]);
    let mut parameters = BTreeMap::from([
        ("codec.frame_codes".into(), fc),
        ("codec.frame_samples".into(), u64::from(cfg.frame_samples)),
        ("codec.codebook".into(), u64::from(cfg.sizes[0])),
        ("audio.sample_rate".into(), u64::from(cfg.sampling_rate)),
        ("lengths.count".into(), lengths.len() as u64),
        // Causal decoder: no right context; the left window bounds the replay error (the exact
        // receptive field spans every attention window).
        ("stream.window_frames".into(), 48),
        ("codec.breeze".into(), u64::from(cfg.breeze)),
        ("stream.lookahead_frames".into(), 0),
        ("stream.stateful".into(), 1),
        ("stream.slots".into(), u64::from(cfg.stream_slots)),
        (
            "stream.step_frames".into(),
            steps.iter().map(|&(_, n)| u64::from(n)).max().unwrap_or(1),
        ),
    ]);
    if cfg.xf_rows_per_frame() > 1 {
        parameters.insert(
            "stream.transformer_rows_per_frame".into(),
            u64::from(cfg.xf_rows_per_frame()),
        );
    }
    for (role, name, elements) in step_inputs(lengths.len(), steps, cfg.xf_rows_per_frame()) {
        tensors.insert(
            role,
            PipelineTensor {
                name,
                dtype: PipelineDType::U32,
                shape: vec![u64::from(elements)],
            },
        );
    }
    for (k, (&h, &scale)) in lengths.iter().zip(scales).enumerate() {
        tensors.insert(
            format!("lengths.{k}"),
            PipelineTensor {
                name: t(h),
                dtype: PipelineDType::U32,
                shape: vec![u64::from(bmax)],
            },
        );
        parameters.insert(format!("lengths.{k}.rows_per_frame"), u64::from(scale));
    }
    let metadata = PacketPipelines {
        version: VERSION,
        pipelines: vec![PacketPipeline {
            name: crate::codec::PIPELINE.into(),
            driver: "codec.v1".into(),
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
        data: serde_json::to_vec(&metadata).map_err(|e| e.to_string())?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use packet::dev::DevInst;

    fn blocks(kernels: [u32; 4]) -> serde_json::Value {
        let ch = [1536, 768, 384, 192, 96];
        serde_json::Value::Array(
            kernels
                .iter()
                .enumerate()
                .map(|(i, &k)| {
                    serde_json::json!({"cin": ch[i], "cout": ch[i + 1], "kernel": k,
                        "stride": k / 2, "dilations": [1, 3, 9]})
                })
                .collect(),
        )
    }

    fn fish() -> Cfg {
        Cfg::parse(&serde_json::json!({
            "model_type": "fish_dac", "sampling_rate": 44100, "frame_samples": 2048,
            "codebook_sizes": vec![4096; 10],
            "transformer": {"layers": 8, "dim": 1024, "heads": 16, "head_dim": 64,
                "intermediate": 3072, "eps": 1e-5, "window": 128, "rope_theta": 10000.0},
            "upsample": [{"stride": 2, "ln_eps": 1e-6}, {"stride": 2, "ln_eps": 1e-6}],
            "decoder": {"channels": 1536, "blocks": blocks([16, 16, 8, 4])}
        }))
        .unwrap()
    }

    fn breeze() -> Cfg {
        Cfg::parse(&serde_json::json!({
            "model_type": "qwen3_tts_12hz", "sampling_rate": 24000, "frame_samples": 1920,
            "codebook_sizes": vec![2048; 16], "vq_dim": 512, "latent_dim": 1024, "pre_kernel": 3,
            "transformer": {"layers": 8, "dim": 512, "heads": 16, "head_dim": 64,
                "intermediate": 1024, "eps": 1e-5, "window": 72, "rope_theta": 10000.0},
            "upsample": [{"stride": 2, "ln_eps": 1e-6}, {"stride": 2, "ln_eps": 1e-6}],
            "decoder": {"channels": 1536, "blocks": blocks([16, 10, 8, 6])}
        }))
        .unwrap()
    }

    /// kyutai/mimi as `scripts/tts/mimi_decoder_export.py` writes it.
    fn mimi() -> Cfg {
        let ch = [1024, 512, 256, 128, 64];
        let blocks: Vec<_> = [8, 6, 5, 4]
            .iter()
            .enumerate()
            .map(|(i, &r)| {
                serde_json::json!({"cin": ch[i], "cout": ch[i + 1], "kernel": 2 * r,
                    "stride": r, "dilations": [1]})
            })
            .collect();
        Cfg::parse(&serde_json::json!({
            "model_type": "mimi_dac", "sampling_rate": 24000, "frame_samples": 1920,
            "codebook_sizes": vec![2048; 32],
            "transformer": {"layers": 8, "dim": 512, "heads": 8, "head_dim": 64,
                "intermediate": 2048, "eps": 1e-5, "window": 250, "rope_theta": 10000.0},
            "pre_upsample": {"stride": 2, "kernel": 4}, "upsample": [],
            "decoder": {"channels": 1024, "blocks": blocks, "residual_kernel": 3, "out_kernel": 3}
        }))
        .unwrap()
    }

    #[test]
    fn handoff_facts_follow_actual_one_frame_lowering_without_changing_packet() {
        use crate::pipeline::handoff::SharedLayout;
        use plow_asset::packet_pipeline::*;
        let mut cfg = mimi();
        cfg.layers = 1;
        cfg.stream_slots = 320;
        let steps = [(32, 1), (64, 1), (128, 1), (200, 1), (224, 1), (320, 1)];
        let low = lower_programs(&cfg, 132, 0, None, &[(1, 8)], &steps).unwrap();
        let before = low.prefix.model.to_blob();
        for (live, selected) in [(1, 32), (64, 64), (200, 200), (300, 320)] {
            let mut layout = SharedLayout::default();
            let component = step_handoff(
                &low.prefix,
                &cfg,
                &low.roles,
                &steps,
                low.max_rows,
                &mut layout,
                "codec",
                live,
            )
            .unwrap();
            let role = format!("step.b{selected}.f1");
            let program = &component.declaration.programs[&role];
            assert_eq!(
                program.entry,
                HandoffExecutable::Packet {
                    section: "packet".into(),
                    program: low.roles[&role],
                }
            );
            let view = &component.facts.views["codec.pcm"];
            assert_eq!(
                (view.dtype, view.row_width, view.rows),
                (PipelineDType::F32, 1920, low.max_rows)
            );
            let position = &component.facts.views["codec.stream.rope_pos"];
            assert_eq!(
                (position.dtype, position.row_width, position.row_stride),
                (PipelineDType::U32, 2, 8)
            );
            assert!(program
                .accesses
                .iter()
                .all(|a| a.rows == HandoffRows::Fixed { rows: selected }));
            assert!(component
                .facts
                .programs
                .values()
                .all(|p| !p.private_transients_banked && !p.persistent_stop_safe));
            assert_eq!(low.prefix.model.to_blob(), before);
        }
        let mut layout = SharedLayout::default();
        assert!(step_handoff(
            &low.prefix,
            &cfg,
            &low.roles,
            &steps,
            low.max_rows,
            &mut layout,
            "codec",
            321
        )
        .is_err());
        assert!(step_handoff(
            &low.prefix,
            &fish(),
            &low.roles,
            &steps,
            low.max_rows,
            &mut layout,
            "codec",
            32
        )
        .is_err());
    }

    #[test]
    fn decoder_rotary_precision_matches_source_contract() {
        for (cfg, flags) in [(fish(), 2), (breeze(), 0), (mimi(), 0)] {
            let low = lower_programs(&cfg, 58, 0, None, &[(1, 8)], &[(1, 1)]).unwrap();
            for program in &low.prefix.model.progs {
                let rotary: Vec<_> = program
                    .insts
                    .iter()
                    .filter(|d| d.op == DevOp::RopeAxialF32 as u16)
                    .collect();
                assert_eq!(rotary.len(), cfg.layers as usize);
                for inst in rotary {
                    assert_eq!(inst.i[6], flags);
                }
            }
        }
    }

    #[test]
    fn extra_step_capacities_preserve_default_packets() {
        let metadata = |low: &Lowered, cfg: &Cfg, steps: &[(u32, u32)]| {
            section(
                &low.prefix,
                cfg,
                low.roles.clone(),
                low.bmax,
                low.max_rows,
                &low.lengths,
                &cfg.scales(),
                low.seed,
                steps,
            )
            .unwrap()
            .data
        };
        for make in [fish as fn() -> Cfg, breeze, mimi] {
            let base = make();
            let original =
                lower_programs(&base, 132, 90, None, &[(1, 8)], &[(1, 1), (32, 1)]).unwrap();
            let mut cfg = make();
            assert_eq!(
                cfg.step_capacities(STEP_CAPACITIES, None, None).unwrap(),
                STEP_CAPACITIES
            );
            assert_eq!(cfg.stream_slots, STREAM_SLOTS);
            let same = lower_programs(&cfg, 132, 90, None, &[(1, 8)], &[(1, 1), (32, 1)]).unwrap();
            assert_eq!(original.prefix.model.to_blob(), same.prefix.model.to_blob());
            assert_eq!(
                metadata(&original, &base, &[(1, 1), (32, 1)]),
                metadata(&same, &cfg, &[(1, 1), (32, 1)])
            );
        }
    }

    #[test]
    fn extra_mimi_steps_grow_state_slots_without_growing_frame_arena() {
        for ring in [false, true] {
            let mut cfg = mimi();
            cfg.ring_kv = ring;
            let steps = cfg
                .step_capacities(
                    &[(1, 1), (256, 17)],
                    Some("200:1,224:1,288:1,300:1,320:1,200:17,224:17,320:1"),
                    None,
                )
                .unwrap();
            assert_eq!(cfg.stream_slots, 320);
            assert_eq!(steps.len(), 9);
            let low = lower_programs(&cfg, 132, 90, None, &[(1, 8)], &steps).unwrap();
            assert_eq!((low.bmax, low.max_rows), (320, 256 * 17));
            for &(batch, frames) in &steps {
                let program = low.roles[&format!("step.b{batch}.f{frames}")];
                for d in &low.prefix.model.progs[program as usize].insts {
                    if d.op == DevOp::StreamTailF32 as u16 {
                        assert_eq!(d.j[0], 320);
                        assert_eq!(
                            low.prefix.model.tensors[d.t[2] as usize].bytes,
                            320 * u64::from(d.i[1]) * u64::from(d.i[3]) * 4
                        );
                    } else if plow_asset::speech_flag_layout::is_ring_attention(d.i[6])
                        && d.op == DevOp::AttentionF32 as u16
                    {
                        assert_eq!(d.i[7], 320);
                    }
                }
            }
            let meta = section(
                &low.prefix,
                &cfg,
                low.roles.clone(),
                low.bmax,
                low.max_rows,
                &low.lengths,
                &cfg.scales(),
                low.seed,
                &steps,
            )
            .unwrap();
            let value: serde_json::Value = serde_json::from_slice(&meta.data).unwrap();
            assert_eq!(value["pipelines"][0]["parameters"]["stream.slots"], 320);
        }
        assert!(lower_programs(&mimi(), 132, 90, None, &[(1, 8)], &[(320, 1)]).is_err());
    }

    #[test]
    fn extra_step_capacities_reject_invalid_or_dropped_shapes() {
        for bad in [
            "",
            "320",
            "0:1",
            "1:0",
            "-1:1",
            "4294967295:17",
            "4294967295:1",
            "320:1,bad",
        ] {
            let mut cfg = mimi();
            assert!(
                cfg.step_capacities(&[(1, 1)], Some(bad), None).is_err(),
                "{bad}"
            );
            assert_eq!(cfg.stream_slots, STREAM_SLOTS);
        }
        assert!(mimi()
            .step_capacities(&[(1, 1)], Some("320:1"), Some(319))
            .is_err());
        assert_eq!(
            mimi()
                .step_capacities(&[(1, 1)], Some("320:1"), Some(320))
                .unwrap(),
            [(1, 1), (320, 1)]
        );
        assert!(fish()
            .step_capacities(&[(1, 1)], Some("320:1"), None)
            .is_err());
        assert!(breeze()
            .step_capacities(&[(1, 1)], Some("320:1"), None)
            .is_err());
        assert_eq!(
            breeze()
                .step_capacities(&[(1, 1), (16, 17)], Some("16:8"), None)
                .unwrap(),
            [(1, 1), (16, 8), (16, 17)]
        );
    }

    #[test]
    fn mimi_layer_blocks_preserve_native_instructions_and_keep_only_layer_tensors() {
        for ring in [false, true] {
            let mut cfg = mimi();
            cfg.ring_kv = ring;
            cfg.stream_slots = 320;
            for (batch, frames, layer) in
                [(1, 1, 0), (32, 1, 3), (200, 1, 7), (300, 1, 0), (32, 17, 7)]
            {
                let full = lower_programs(&cfg, 132, 90, None, &[], &[(batch, frames)]).unwrap();
                let block = mimi_layer_block(&cfg, 132, 90, None, layer, batch, frames).unwrap();
                let weight = format!("w.post.layers.{layer}.");
                assert!(block
                    .model
                    .tensors
                    .iter()
                    .filter(|t| t.name.starts_with("w."))
                    .all(|t| t.name.starts_with(&weight)));
                assert_eq!(
                    block
                        .model
                        .tensors
                        .iter()
                        .filter(|t| t.name.starts_with("state.codec."))
                        .count(),
                    1
                );
                assert_eq!(block.programs, [0]);
                let ops = &block.model.progs[0].insts;
                let start = full.prefix.model.progs[0]
                    .insts
                    .iter()
                    .position(|d| {
                        d.op == DevOp::LayerNormF32 as u16
                            && full.prefix.model.tensors[d.t[2] as usize].name
                                == format!("{weight}ln1.w")
                    })
                    .unwrap();
                let signature = |d: &packet::dev::DevInst, model: &packet::devbuild::Model| {
                    (
                        d.op,
                        d.blocks,
                        d.i,
                        d.f,
                        d.j,
                        d.t.map(|h| model.tensors.get(h as usize).map(|t| t.name.clone())),
                    )
                };
                for (old, new) in full.prefix.model.progs[0].insts[start..start + ops.len()]
                    .iter()
                    .zip(ops)
                {
                    assert_eq!(
                        signature(old, &full.prefix.model),
                        signature(new, &block.model)
                    );
                }
                let selected = mimi_block_section(&block, &cfg, layer, batch, frames).unwrap();
                let metadata: serde_json::Value = serde_json::from_slice(&selected.data).unwrap();
                assert_eq!(
                    metadata["pipelines"][0]["parameters"]["block.rows_per_item"],
                    frames * 2
                );
                let activation_limit = u64::from(batch * frames * 2 * 2048) * 4;
                assert!(block
                    .model
                    .tensors
                    .iter()
                    .filter(
                        |t| ["act.codec.a", "act.codec.b", "act.codec.c", "act.codec.s"]
                            .contains(&t.name.as_str())
                    )
                    .all(|t| t.bytes <= activation_limit));
            }
        }
        assert!(mimi_layer_block(&fish(), 132, 90, None, 0, 1, 1).is_err());
        for (layer, batch, frames) in [(8, 1, 1), (0, 0, 1), (0, 1, 0), (0, u32::MAX, 1)] {
            assert!(mimi_layer_block(&mimi(), 132, 90, None, layer, batch, frames).is_err());
        }
    }

    #[test]
    fn mimi_lowers_decode_and_steps_at_two_rows_per_frame() {
        let cfg = mimi();
        assert_eq!(cfg.scales(), [1, 2, 16, 96, 480, 1920]);
        let (decode, steps) = capped(Some(256)).unwrap();
        let low = lower_programs(&cfg, 58, 0, None, &decode, &steps).unwrap();
        for &(b, f) in &decode {
            assert!(low.roles.contains_key(&format!("decode.b{b}.f{f}")));
        }
        for &(b, n) in &steps {
            assert!(low.roles.contains_key(&format!("step.b{b}.f{n}")));
        }
        let model = &low.prefix.model;
        let named = |n: &str| model.tensors.iter().find(|t| t.name == n).unwrap().bytes;
        // Steps carry the transformer at 2 rows per frame: rope over rows, history per row.
        let rows = steps.iter().map(|&(b, n)| b * n).max().unwrap();
        assert_eq!(named("in.codec.stream.rope_pos"), u64::from(2 * rows) * 4);
        assert!(model
            .tensors
            .iter()
            .any(|t| t.name == "in.codec.stream.row_pos"));
        // Each layer carries window - 1 rows of K | V.
        assert_eq!(
            named("state.codec.kv0"),
            u64::from(STREAM_SLOTS * (cfg.window - 1) * 2 * cfg.attn()) * 4
        );
        let meta = section(
            &low.prefix,
            &cfg,
            low.roles.clone(),
            low.bmax,
            low.max_rows,
            &low.lengths,
            &cfg.scales(),
            low.seed,
            &steps,
        )
        .unwrap();
        let meta: serde_json::Value = serde_json::from_slice(&meta.data).unwrap();
        let pipe = &meta["pipelines"][0];
        assert_eq!(pipe["parameters"]["stream.transformer_rows_per_frame"], 2);
        assert_eq!(pipe["parameters"]["lengths.1.rows_per_frame"], 2);
        assert!(pipe["tensors"]["stream.row_pos"].is_object());
    }

    #[test]
    fn mimi_ring_store_follows_attention_for_short_and_long_chunks() {
        let mut cfg = mimi();
        cfg.ring_kv = true;
        let steps = [(32, 1), (32, 17)];
        let low = lower_programs(&cfg, 132, 90, None, &[(1, 8)], &steps).unwrap();
        let model = &low.prefix.model;
        assert!(crate::manifest::SpeechMasks::of(model).ring_kv);
        let decode = &model.progs[low.roles["decode.b1.f8"] as usize];
        assert!(!decode
            .insts
            .iter()
            .any(|d| plow_asset::speech_flag_layout::ring_kv(d.op, &d.i)));
        for (b, n) in steps {
            let prog = &model.progs[low.roles[&format!("step.b{b}.f{n}")] as usize];
            let stores: Vec<_> = prog
                .insts
                .iter()
                .enumerate()
                .filter(|(_, d)| d.op == DevOp::StreamTailF32 as u16 && d.i[7] == 2)
                .collect();
            assert_eq!(stores.len(), cfg.layers as usize);
            for (k, store) in stores {
                let attention = &prog.insts[k - 1];
                assert_eq!(attention.op, DevOp::AttentionF32 as u16);
                assert!(after(prog, k, k - 1));
                assert!(after(prog, k + 1, k));
                assert_eq!(
                    model.tensors[store.t[5] as usize].name,
                    "in.codec.stream.row_pos"
                );
                assert_eq!(
                    plow_asset::speech_flag_layout::is_ring_attention(attention.i[6]),
                    n == 1
                );
                if n == 17 {
                    let gather = &prog.insts[k - 2];
                    assert_eq!(gather.op, DevOp::StreamTailF32 as u16);
                    assert_eq!(gather.i[7], 3);
                    assert_eq!(gather.t[2], store.t[2]);
                    assert!(after(prog, k - 1, k - 2));
                }
            }
            assert_eq!(
                plow_asset::speech_flag_layout::required_layout(
                    prog.insts.iter().map(|d| (d.op, d.j[1], d.i))
                ),
                Some(3)
            );
        }
    }

    #[test]
    fn breeze_ring_store_follows_attention_for_short_and_long_chunks() {
        let mut cfg = breeze();
        cfg.ring_kv = true;
        let steps = [(16, 2), (16, 17)];
        let low = lower_programs(&cfg, 132, 90, None, &[(1, 8)], &steps).unwrap();
        let model = &low.prefix.model;
        assert!(crate::manifest::SpeechMasks::of(model).ring_kv);
        for (b, n) in steps {
            let prog = &model.progs[low.roles[&format!("step.b{b}.f{n}")] as usize];
            let stores: Vec<_> = prog
                .insts
                .iter()
                .enumerate()
                .filter(|(_, d)| d.op == DevOp::StreamTailF32 as u16 && d.i[7] == 2)
                .collect();
            assert_eq!(stores.len(), cfg.layers as usize);
            for (k, store) in stores {
                let attention = &prog.insts[k - 1];
                assert_eq!(attention.op, DevOp::AttentionF32 as u16);
                assert!(after(prog, k, k - 1));
                assert!(after(prog, k + 1, k));
                assert_eq!(
                    plow_asset::speech_flag_layout::is_ring_attention(attention.i[6]),
                    n <= 4
                );
                if n > 4 {
                    let gather = &prog.insts[k - 2];
                    assert_eq!((gather.op, gather.i[7]), (DevOp::StreamTailF32 as u16, 3));
                    assert_eq!(gather.t[2], store.t[2]);
                }
            }
            assert_eq!(
                plow_asset::speech_flag_layout::required_layout(
                    prog.insts.iter().map(|d| (d.op, d.j[1], d.i))
                ),
                Some(3)
            );
        }
        let mut fish_ring = fish();
        fish_ring.ring_kv = true;
        assert!(lower_programs(&fish_ring, 132, 90, None, &[(1, 8)], &[(1, 1)]).is_err());
    }

    /// `state.codec.*` name -> bytes the step programs need: (tail rows, channels) per carry.
    fn expected_state(cfg: &Cfg) -> BTreeMap<String, u64> {
        let mut v = Vec::new();
        if cfg.breeze {
            v.push(("pre".to_string(), cfg.pre_kernel - 1, cfg.vq_dim));
        }
        for l in 0..cfg.layers {
            v.push((format!("kv{l}"), cfg.window - 1, 2 * cfg.attn()));
        }
        for u in 0..cfg.ups.len() {
            v.push((format!("up{u}.dw"), 6, cfg.latent));
        }
        v.push(("dec.in".into(), 6, cfg.latent));
        for (i, b) in cfg.blocks.iter().enumerate() {
            v.push((format!("blk{i}.up"), 1, b.cin));
            for (j, &d) in b.dilations.iter().enumerate() {
                v.push((format!("blk{i}.ru{j}"), 6 * d, b.cout));
            }
        }
        v.push(("dec.out".into(), 6, cfg.blocks.last().unwrap().cout));
        v.into_iter()
            .map(|(n, tail, c)| {
                (
                    format!("state.codec.{n}"),
                    u64::from(STREAM_SLOTS * tail * c) * 4,
                )
            })
            .collect()
    }

    fn writes(d: &DevInst) -> u32 {
        if DevOp::from_u16(d.op) == Some(DevOp::StreamTailF32) && d.i[7] == 1 {
            d.t[2]
        } else {
            d.t[0]
        }
    }

    /// Whether instruction `later` transitively waits on instruction `earlier`.
    fn after(prog: &packet::devbuild::Program, later: usize, earlier: usize) -> bool {
        let producer: BTreeMap<u32, usize> = prog
            .insts
            .iter()
            .enumerate()
            .flat_map(|(k, d)| {
                prog.succs[d.succ_ofs as usize..][..d.succ_len as usize]
                    .iter()
                    .map(move |&c| (c, k))
            })
            .collect();
        let mut stack = vec![later];
        let mut seen = std::collections::BTreeSet::new();
        while let Some(k) = stack.pop() {
            if k == earlier {
                return true;
            }
            let d = &prog.insts[k];
            for w in &prog.waits[d.wait_ofs as usize..][..d.wait_len as usize] {
                if let Some(&p) = producer.get(&w.id) {
                    if p >= earlier && seen.insert(p) {
                        stack.push(p);
                    }
                }
            }
        }
        false
    }

    fn check_step(cfg: &Cfg, splits: Splits<'_>) {
        let low = lower_programs(cfg, 132, 90, splits, CAPACITIES, STEP_CAPACITIES).unwrap();
        let model = &low.prefix.model;
        let name = |h: u32| model.tensors[h as usize].name.as_str();
        for &(b, f) in CAPACITIES {
            assert!(low.roles.contains_key(&format!("decode.b{b}.f{f}")));
        }
        let states = expected_state(cfg);
        for &(b, n) in STEP_CAPACITIES {
            let prog = &model.progs[low.roles[&format!("step.b{b}.f{n}")] as usize];
            let insts = &prog.insts;
            let mut carried = BTreeMap::new();
            let mut attention = 0;
            for (k, d) in insts.iter().enumerate() {
                match DevOp::from_u16(d.op) {
                    Some(DevOp::AttentionF32) => {
                        assert_eq!(d.i[6] & 8, 8, "stream attention");
                        assert_eq!(d.i[7], cfg.window - 1);
                        assert_eq!(d.i[2], cfg.window - 1 + n);
                        assert_eq!(name(d.t[1]), "act.codec.z");
                        attention += 1;
                    }
                    Some(DevOp::StreamTailF32) if d.i[7] == 0 => {
                        let z = d.t[0];
                        let st = &insts[k + 1];
                        assert_eq!(DevOp::from_u16(st.op), Some(DevOp::StreamTailF32));
                        assert_eq!(st.i[7], 1);
                        assert_eq!((st.t[1], st.t[2], st.t[3]), (z, d.t[2], d.t[3]));
                        assert!(after(prog, k + 1, k));
                        // The next write of z (an in-place activation, the next gather) follows
                        // the store.
                        if let Some(w) = (k + 2..insts.len()).find(|&x| writes(&insts[x]) == z) {
                            assert!(after(prog, w, k + 1), "z written before its store");
                        }
                        assert_eq!(insts[k + 2].t[1], z, "z consumed after its store");
                        assert_eq!(d.i[0], b);
                        assert!(
                            carried.insert(name(d.t[2]).to_string(), d.i[1]).is_none(),
                            "one carry per state"
                        );
                        assert_eq!(
                            model.tensors[d.t[2] as usize].bytes,
                            u64::from(STREAM_SLOTS * d.i[1] * d.i[3]) * 4
                        );
                    }
                    // A conv that read [state; src] in place, then the store from src.
                    Some(DevOp::StreamTailF32) if d.i[7] == 4 => {
                        let conv = &insts[k - 1];
                        assert_eq!(DevOp::from_u16(conv.op), Some(DevOp::Conv1dF32));
                        assert!(plow_asset::speech_flag_layout::conv_stream_in(
                            conv.op, conv.j[1]
                        ));
                        assert_eq!((conv.t[1], conv.t[5]), (d.t[1], d.t[2]));
                        assert_eq!((conv.t[6], conv.t[7]), (d.t[3], d.t[5]));
                        assert!(after(prog, k, k - 1));
                        assert_eq!(d.i[0], b);
                        assert!(
                            carried.insert(name(d.t[2]).to_string(), d.i[1]).is_none(),
                            "one carry per state"
                        );
                        assert_eq!(
                            model.tensors[d.t[2] as usize].bytes,
                            u64::from(STREAM_SLOTS * d.i[1] * d.i[3]) * 4
                        );
                    }
                    _ => {}
                }
            }
            assert_eq!(attention, cfg.layers);
            assert_eq!(
                carried.keys().collect::<Vec<_>>(),
                states.keys().collect::<Vec<_>>()
            );
            for (s, bytes) in &states {
                let t = model.tensors.iter().find(|t| &t.name == s).unwrap();
                assert_eq!(t.bytes, *bytes, "{s}");
            }
        }
        plow_asset::program::with_model(model, |packet| {
            for &program in low.roles.values() {
                plow_asset::logical_effects::obligation(packet, program as usize)
                    .unwrap_or_else(|e| panic!("program {program} logical effects: {e}"));
            }
        });
        let scales = cfg.scales();
        let meta = section(
            &low.prefix,
            cfg,
            low.roles.clone(),
            low.bmax,
            low.max_rows,
            &low.lengths,
            &scales,
            low.seed,
            STEP_CAPACITIES,
        )
        .unwrap();
        let meta: serde_json::Value = serde_json::from_slice(&meta.data).unwrap();
        let pipe = &meta["pipelines"][0];
        assert_eq!(pipe["parameters"]["stream.stateful"], 1);
        assert_eq!(pipe["parameters"]["stream.slots"], STREAM_SLOTS);
        assert_eq!(pipe["parameters"]["stream.window_frames"], 48);
        for role in ["stream.slot", "stream.pos", "stream.rope_pos"] {
            assert!(pipe["tensors"][role].is_object(), "{role}");
        }
        for k in 0..scales.len() {
            assert!(pipe["tensors"][format!("stream.n.{k}")].is_object());
        }
    }

    #[test]
    fn step_programs_carry_state() {
        for cfg in [fish(), breeze()] {
            check_step(&cfg, None);
            let splits = std::cell::RefCell::new(BTreeMap::new());
            check_step(&cfg, Some(&splits));
        }
    }

    #[test]
    fn max_rows_caps_both_capacity_sets() {
        assert_eq!(
            capped(None).unwrap(),
            (CAPACITIES.to_vec(), STEP_CAPACITIES.to_vec())
        );
        let (decode, steps) = capped(Some(256)).unwrap();
        assert_eq!(decode, [(1, 64), (2, 64), (4, 64), (1, 256)]);
        assert_eq!(
            steps,
            [
                (1, 1),
                (4, 1),
                (8, 1),
                (16, 1),
                (32, 1),
                (64, 1),
                (128, 1),
                (256, 1),
                (4, 2),
                (16, 2),
                (32, 2),
                (64, 2),
                (1, 4),
                (4, 4),
                (16, 4),
                (32, 4),
                (64, 4),
                (1, 17),
                (4, 17),
                (8, 17)
            ]
        );
        assert!(capped(Some(32)).is_err());
        let low = lower_programs(&fish(), 58, 89, None, &decode, &steps).unwrap();
        assert_eq!((low.bmax, low.max_rows), (256, 256));
        assert!(!low.roles.contains_key("decode.b16.f64"));
        assert!(!low.roles.contains_key("step.b16.f17"));
    }

    #[test]
    fn step_programs_leave_decode_unchanged() {
        for cfg in [fish(), breeze()] {
            for split in [false, true] {
                let s = |on: bool| on.then(|| std::cell::RefCell::new(BTreeMap::new()));
                let (sa, sb) = (s(split), s(split));
                let a = lower_programs(&cfg, 132, 90, sa.as_ref(), CAPACITIES, &[]).unwrap();
                let b = lower_programs(&cfg, 132, 90, sb.as_ref(), CAPACITIES, STEP_CAPACITIES)
                    .unwrap();
                assert_eq!(sa, sb, "same weight layouts");
                let (ma, mb) = (&a.prefix.model, &b.prefix.model);
                assert_eq!(mb.progs.len(), ma.progs.len() + STEP_CAPACITIES.len());
                for (pa, pb) in ma.progs.iter().zip(&mb.progs) {
                    assert_eq!(pa.insts, pb.insts);
                    assert_eq!(pa.waits, pb.waits);
                    assert_eq!(pa.succs, pb.succs);
                }
                for (ta, tb) in ma.tensors.iter().zip(&mb.tensors) {
                    assert_eq!(&ta.name, &tb.name);
                    assert!(tb.bytes >= ta.bytes);
                }
                assert_eq!(a.positions, b.positions);
                assert!(mb.tensors[ma.tensors.len()..].iter().all(|t| t
                    .name
                    .starts_with("in.codec.stream.")
                    || t.name.starts_with("state.codec.")
                    || t.name == "act.codec.z"));
            }
        }
    }
}
