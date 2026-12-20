//! Audio codec decoders lowered to `forward.v1` packets (`codec.pkt`): codes in, PCM out.
//!
//! SNAC (the 24 kHz multi-scale neural codec Veena/Orpheus emit tokens for): per-level codebook
//! tables (already projected by the export), a depthwise + pointwise stem, four decoder blocks
//! (snake, transposed convolution, noise injection, three dilated residual units) and a snake +
//! convolution + tanh head. Every (batch, frames) capacity is one program; per-item valid lengths
//! at each time resolution and per-item noise seeds make every item decode exactly as it would
//! alone.
//!
//! Fusions (each convolution's input activation, output activation and residual) come from the
//! rewrite's fused sites over the SNAC graph (`nn_graph` `snac`, `rewrite` conv1d rules), subject
//! to [`ConvFusions`]' cost model; without sites they are the hand choices below.

use std::cell::RefCell;
use std::collections::BTreeMap;

use crate::pipeline::{
    Activation, BinaryF32Stage, BinaryOp, Conv1dF32Stage, CopyColsF32Stage, Emitted,
    GatherRowsF32Stage, PacketPrefix, PadMode, RandCoord, RandF32Stage, StageProgram, TensorRef,
    UnaryF32Stage,
};
use crate::rewrite_lower::ConvFusions;
use crate::RewriteSites;

pub const PIPELINE: &str = "codec.decode";

struct SnacBlock {
    stride: u32,
    kernel: u32,
    padding: u32,
    output_padding: u32,
    cin: u32,
    cout: u32,
    dilations: Vec<u32>,
}

struct SnacConfig {
    model_type: String,
    sampling_rate: u32,
    codebook_size: u32,
    vq_strides: Vec<u32>,
    latent_dim: u32,
    blocks: Vec<SnacBlock>,
    frame_codes: u32,
    frame_samples: u32,
    frame_layout: Vec<(u32, u32)>,
}

impl SnacConfig {
    fn parse(v: &serde_json::Value) -> Result<Self, String> {
        let u = |v: &serde_json::Value, k: &str| -> Result<u32, String> {
            v[k].as_u64()
                .and_then(|x| u32::try_from(x).ok())
                .ok_or(format!("snac config: {k}"))
        };
        let list = |v: &serde_json::Value| -> Vec<u32> {
            v.as_array()
                .map(|a| {
                    a.iter()
                        .filter_map(|x| x.as_u64().map(|x| x as u32))
                        .collect()
                })
                .unwrap_or_default()
        };
        let blocks = v["blocks"]
            .as_array()
            .ok_or("snac config: blocks")?
            .iter()
            .map(|b| {
                Ok(SnacBlock {
                    stride: u(b, "stride")?,
                    kernel: u(b, "kernel")?,
                    padding: u(b, "padding")?,
                    output_padding: u(b, "output_padding")?,
                    cin: u(b, "cin")?,
                    cout: u(b, "cout")?,
                    dilations: list(&b["dilations"]),
                })
            })
            .collect::<Result<Vec<_>, String>>()?;
        let frame_layout = v["frame_layout"]
            .as_array()
            .ok_or("snac config: frame_layout")?
            .iter()
            .map(|p| {
                let p = list(p);
                (
                    p.first().copied().unwrap_or(u32::MAX),
                    p.get(1).copied().unwrap_or(0),
                )
            })
            .collect();
        Ok(Self {
            model_type: v["model_type"].as_str().unwrap_or_default().to_string(),
            sampling_rate: u(v, "sampling_rate")?,
            codebook_size: u(v, "codebook_size")?,
            vq_strides: list(&v["vq_strides"]),
            latent_dim: u(v, "latent_dim")?,
            blocks,
            frame_codes: u(v, "frame_codes")?,
            frame_samples: u(v, "frame_samples")?,
            frame_layout,
        })
    }
}

/// (batch, frames) capacities: streaming windows are short and batched across streams, a whole
/// utterance is long and alone. B * F stays <= 512 (activations are [B][2048 F][64] f32).
pub const SNAC_CAPACITIES: &[(u32, u32)] = &[
    (1, 8),
    (2, 8),
    (4, 8),
    (8, 8),
    (16, 8),
    (32, 8),
    (64, 8),
    (1, 16),
    (4, 16),
    (16, 16),
    (32, 16),
    (1, 32),
    (4, 32),
    (16, 32),
    (1, 64),
    (4, 64),
    (8, 64),
    (1, 128),
    (4, 128),
];

/// `codec.pkt` (model + pipeline section) for the exported SNAC decoder in `dir` (scripts/tts/snac_export.py), with the
/// rewrite's fused sites of that export's graph when plowc extracted them.
pub fn lower_snac(
    dir: &std::path::Path,
    n_cu: u32,
    target: u32,
    sites: Option<&RewriteSites>,
    split_bf16: bool,
) -> Result<(packet::devbuild::Model, packet::devbuild::SectionData), String> {
    let cfg = SnacConfig::parse(
        &serde_json::from_slice(
            &std::fs::read(dir.join("config.json"))
                .map_err(|e| format!("{}: {e}", dir.display()))?,
        )
        .map_err(|e| format!("snac config: {e}"))?,
    )?;
    if cfg.model_type != "snac"
        || cfg.frame_layout.len() != cfg.frame_codes as usize
        || cfg.vq_strides.len() != 3
    {
        return Err("unsupported SNAC export".into());
    }
    let levels = cfg.vq_strides.len() as u32;
    // Latent rows per frame: the finest level has one code per latent row.
    let latent_per_frame = cfg.vq_strides[0];
    let mut per_level = vec![0u32; levels as usize];
    for &(level, _) in &cfg.frame_layout {
        per_level[level as usize] += 1;
    }
    let upsample: u32 = cfg.blocks.iter().map(|b| b.stride).product();
    if latent_per_frame * upsample != cfg.frame_samples {
        return Err("SNAC strides do not produce the frame size".into());
    }

    let bmax = SNAC_CAPACITIES.iter().map(|&(b, _)| b).max().unwrap_or(1);
    let max_rows = SNAC_CAPACITIES
        .iter()
        .map(|&(b, f)| b * f)
        .max()
        .unwrap_or(1);
    let mut model = packet::devbuild::Model {
        n_cu,
        target,
        tensors: Vec::new(),
        progs: Vec::new(),
        kv_row_insts: Vec::new(),
        prog_t: Vec::new(),
        gen: Vec::new(),
    };
    // Largest geometry first: tensors dedup by name and keep their first size.
    let mut builder = packet::devbuild::Builder::new(n_cu);
    builder.set_tensor_dedup(true);
    let codes = builder.tensor("in.codec.codes", u64::from(max_rows * cfg.frame_codes) * 4);
    let seed = builder.tensor("in.codec.seed", u64::from(bmax) * 8);
    let stages = cfg.blocks.len() + 1;
    let lengths: Vec<u32> = (0..stages)
        .map(|k| builder.tensor(&format!("in.codec.lengths.{k}"), u64::from(bmax) * 4))
        .collect();
    let mut resolution = cfg.latent_dim.max(1024);
    let mut rows = max_rows * latent_per_frame;
    let mut widest = u64::from(rows) * u64::from(resolution);
    for b in &cfg.blocks {
        rows *= b.stride;
        resolution = b.cout;
        widest = widest.max(u64::from(rows) * u64::from(b.cin.max(b.cout)));
    }
    for name in [
        "act.codec.a",
        "act.codec.b",
        "act.codec.c",
        "act.codec.noise",
    ] {
        builder.tensor(name, widest * 4);
    }
    let output = builder.tensor("act.codec.pcm", u64::from(max_rows * cfg.frame_samples) * 4);
    for l in 0..levels {
        builder.tensor(
            &format!("act.codec.level{l}"),
            u64::from(max_rows * per_level[l as usize]) * 4,
        );
    }
    model.tensors = builder.tensors();
    let mut prefix = PacketPrefix {
        model,
        programs: Vec::new(),
        input: codes,
        output,
        input_shape: vec![u64::from(max_rows), u64::from(cfg.frame_codes)],
    };

    // Pointwise convs on split-bf16 warpgroup MMA (`PLOW_EMIT_SNAC_SPLIT_BF16`): weight -> (cout, cin * k).
    let splits = split_bf16.then(|| RefCell::new(BTreeMap::new()));
    let mut roles = BTreeMap::new();
    for &(batch, frames) in SNAC_CAPACITIES {
        let program = prefix.model.progs.len();
        prefix = snac_program(
            prefix,
            &cfg,
            ConvFusions(sites),
            batch,
            frames,
            codes,
            seed,
            &lengths,
            &per_level,
            splits.as_ref(),
        )?;
        roles.insert(format!("decode.b{batch}.f{frames}"), program as u32);
    }
    let reader = crate::checkpoint::TensorReader::open(dir)?;
    for tensor in &mut prefix.model.tensors {
        if let Some(name) = tensor.name.strip_prefix("w.") {
            let (dtype, mut bytes) = match name.strip_suffix(".a12") {
                // A depthwise conv's two snakes: a1 (input) then a2 (output).
                Some(unit) => {
                    let (d1, mut a) = reader.read(&format!("{unit}.a1"))?;
                    let (d2, b) = reader.read(&format!("{unit}.a2"))?;
                    if d1 != d2 {
                        return Err(format!("{unit}: a1 {d1} and a2 {d2} differ"));
                    }
                    a.extend_from_slice(&b);
                    (d1, a)
                }
                None => reader.read(name)?,
            };
            if let Some(b) = cfg
                .blocks
                .iter()
                .enumerate()
                .find(|(i, _)| name == format!("blk{i}.up.w"))
                .map(|(_, b)| b)
            {
                if b.cin % 4 == 0 && b.cout >= 16 {
                    bytes = to_phase_major(&bytes, b.cin, b.cout, b.kernel, b.stride);
                }
            }
            if let Some((n, k, taps)) = splits.as_ref().and_then(|s| s.borrow().get(name).copied())
            {
                if taps > 1 {
                    bytes = crate::s3gen::to_tap_major(&bytes, n, k / taps, taps);
                }
                bytes = crate::pipeline::wgmma_weight_split(&bytes, n, k);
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
    }
    let section = pipeline_section(&prefix, &cfg, roles, bmax, max_rows, &lengths, seed)?;
    Ok((prefix.model, section))
}

#[allow(clippy::too_many_arguments)]
fn snac_program(
    prefix: PacketPrefix,
    cfg: &SnacConfig,
    fuse: ConvFusions<'_>,
    batch: u32,
    frames: u32,
    codes: u32,
    seed: u32,
    lengths: &[u32],
    per_level: &[u32],
    splits: Option<&RefCell<BTreeMap<String, (u32, u32, u32)>>>,
) -> Result<PacketPrefix, String> {
    let latent = cfg.latent_dim;
    let t0 = frames * cfg.vq_strides[0];
    let mut p = prefix.program();
    let fc = cfg.frame_codes;

    // Code demux: code position c of frame f -> level L row f * per_level[L] + slot.
    let mut deps = Vec::new();
    for (c, &(level, slot)) in cfg.frame_layout.iter().enumerate() {
        let n = per_level[level as usize];
        deps.push(
            p.copy_cols_f32(
                codes,
                &[],
                CopyColsF32Stage {
                    output: TensorRef::Named(&format!("act.codec.level{level}")),
                    items: batch,
                    rows: frames,
                    cols: 1,
                    in_item_stride: frames * fc,
                    in_stride: fc,
                    in_offset: c as u32,
                    out_item_stride: frames * n,
                    out_stride: n,
                    out_offset: slot,
                },
                None,
            )?
            .done,
        );
    }
    // Latent: sum over levels (coarse first, the reference order) of the projected codebooks,
    // each code repeated over the latent rows it covers.
    let z = TensorRef::Named("act.codec.a");
    let mut last = None;
    for level in 0..per_level.len() {
        let repeat = cfg.vq_strides[0] / per_level[level];
        let level_tensor = p_handle(&p, &format!("act.codec.level{level}"));
        let e = p.gather_rows_f32(
            &last.map_or(deps.clone(), |d| vec![d]),
            GatherRowsF32Stage {
                output: z,
                table: TensorRef::Named(&format!("w.q.P{level}")),
                table_rows: cfg.codebook_size,
                index: Some(level_tensor),
                rows: batch * t0,
                width: latent,
                vocab: cfg.codebook_size,
                rows_per_item: t0,
                repeat,
                index_item_stride: frames * per_level[level],
                table_item_stride: 0,
                table_f16: false,
                accumulate: level > 0,
                out_stride: 0,
                out_col0: 0,
            },
        )?;
        last = Some(e.done);
    }
    let conv = |output: &'static str,
                weight: &str,
                bias: Option<String>,
                in_rows: u32,
                cin: u32,
                cout: u32,
                kernel: u32| Conv {
        output,
        weight: weight.to_string(),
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
        pad: 0,
        len: lengths[0],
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
        pad_after: None,
    };
    let z_h = p_handle(&p, "act.codec.a");
    let a_handle = z_h;
    let mut c = conv(
        "act.codec.b",
        "w.pre.dw.w",
        Some("w.pre.dw.b".into()),
        t0,
        latent,
        latent,
        7,
    );
    c.groups = latent;
    c.pad = 3;
    let e = fused_conv(&mut p, fuse, splits, z_h, last.unwrap(), c)?;
    let pre_out = cfg.blocks.first().map_or(latent, |b| b.cin);
    let mut x = fused_conv(
        &mut p,
        fuse,
        splits,
        e.output,
        e.done,
        conv(
            "act.codec.a",
            "w.pre.pw.w",
            Some("w.pre.pw.b".into()),
            t0,
            latent,
            pre_out,
            1,
        ),
    )?;
    let mut rows = t0;
    for (i, b) in cfg.blocks.iter().enumerate() {
        // Transposed convolution (input snake), crop `padding` on both sides.
        // The upsample and the noise conv after it alternate act.codec.a / .b with the blocks.
        let (up_to, noised_to) = if x.output == a_handle {
            ("act.codec.b", "act.codec.a")
        } else {
            ("act.codec.a", "act.codec.b")
        };
        let mut c = conv(
            up_to,
            &format!("w.blk{i}.up.w"),
            Some(format!("w.blk{i}.up.b")),
            rows,
            b.cin,
            b.cout,
            b.kernel,
        );
        c.alpha = Some(format!("w.blk{i}.snake"));
        c.act_in = Activation::Snake;
        c.transpose = true;
        c.stride = b.stride;
        c.dilation = b.output_padding;
        c.pad = b.padding;
        c.len = lengths[i];
        c.input_is_temp = true;
        let up = fused_conv(&mut p, fuse, splits, x.output, x.done, c)?;
        rows = (rows - 1) * b.stride + b.kernel + b.output_padding - 2 * b.padding;
        let len = lengths[i + 1];
        // Noise injection: x + n[b, t] * (x @ Wn^T), n ~ N(0, 1) keyed (seed, block, item, row),
        // one conv whose row-scaled residual epilogue applies the noise (the rewrite's
        // `FusedGatedResidual`). After the previous block consumed the shared noise buffer
        // (write-after-read).
        let noise = p.rand_f32(
            seed,
            &[x.done],
            RandF32Stage {
                output: TensorRef::Named("act.codec.noise"),
                items: batch,
                rows,
                width: 1,
                stream: i as u32,
                stream_shift: 58,
                // Per-item seed keyed by (block, row) only, so batching never changes a request's
                // noise; the key equals the reference decoder's at batch index 0.
                a: RandCoord::Column,
                b: RandCoord::Row,
                a_offset: 0,
                b_offset: 0,
                normal: true,
                shared_seed: false,
                scale: 1.0,
                offset: 0.0,
            },
        )?;
        let mut c = conv(
            noised_to,
            &format!("w.blk{i}.noise.w"),
            None,
            rows,
            b.cout,
            b.cout,
            1,
        );
        c.len = len;
        c.residual = Some(up.output);
        c.row_scale = Some((noise.output, noise.done));
        x = fused_conv(&mut p, fuse, splits, up.output, up.done, c)?;
        for (j, &d) in b.dilations.iter().enumerate() {
            let pre = format!("w.blk{i}.ru{j}");
            let mut c = conv(
                "act.codec.c",
                &format!("{pre}.dw.w"),
                Some(format!("{pre}.dw.b")),
                rows,
                b.cout,
                b.cout,
                7,
            );
            c.alpha = Some(format!("{pre}.a1"));
            c.act_in = Activation::Snake;
            c.dilation = d;
            c.groups = b.cout;
            c.pad = 3 * d;
            c.len = len;
            // The pointwise conv's snake runs on the depthwise conv's output (`.a12` = a1 | a2).
            let dw_snakes = fuse.snake_before_pointwise(&c.weight, 7);
            if dw_snakes {
                c.alpha_out = Some(format!("{pre}.a12"));
                c.act_out = Activation::Snake;
            }
            let h = fused_conv(&mut p, fuse, splits, x.output, x.done, c)?;
            let target = if x.output == a_handle {
                "act.codec.b"
            } else {
                "act.codec.a"
            };
            let mut c = conv(
                target,
                &format!("{pre}.pw.w"),
                Some(format!("{pre}.pw.b")),
                rows,
                b.cout,
                b.cout,
                1,
            );
            if !dw_snakes {
                c.alpha = Some(format!("{pre}.a2"));
                c.act_in = Activation::Snake;
            }
            c.residual = Some(x.output);
            c.len = len;
            c.input_is_temp = true;
            x = fused_conv(&mut p, fuse, splits, h.output, h.done, c)?;
        }
    }
    let last_c = cfg.blocks.last().map_or(latent, |b| b.cout);
    let mut c = conv(
        "act.codec.pcm",
        "w.out.w",
        Some("w.out.b".into()),
        rows,
        last_c,
        1,
        7,
    );
    c.alpha = Some("w.out.snake".into());
    c.act_in = Activation::Snake;
    c.act_out = Activation::Tanh;
    c.pad = 3;
    c.len = lengths[cfg.blocks.len()];
    let out = fused_conv(&mut p, fuse, splits, x.output, x.done, c)?;
    debug_assert_eq!(out.output, p_handle(&p, "act.codec.pcm"));
    Ok(p.finish(batch * frames))
}

/// A transposed conv's weights go phase-major (flag bit 15) when the tensor-core loader can read
/// them in 16-byte runs. Mirrors the weight permutation in [`lower_snac`].
fn phase_major(c: &Conv) -> bool {
    c.transpose && c.groups == 1 && c.cin % 4 == 0 && c.cout >= 16
}

/// ConvTranspose weights `[cin][cout][kernel]` (f32 bytes, one group) -> `[stride][cout][taps][cin]`
/// with `taps = ceil(kernel / stride)`, zero past the kernel.
pub(crate) fn to_phase_major(
    bytes: &[u8],
    cin: u32,
    cout: u32,
    kernel: u32,
    stride: u32,
) -> Vec<u8> {
    let (cin, cout, kernel, stride) = (
        cin as usize,
        cout as usize,
        kernel as usize,
        stride as usize,
    );
    let taps = kernel.div_ceil(stride);
    let mut out = vec![0u8; stride * cout * taps * cin * 4];
    for i in 0..cin {
        for o in 0..cout {
            for k in 0..kernel {
                let src = ((i * cout + o) * kernel + k) * 4;
                let dst = (((k % stride) * cout + o) * taps + k / stride) * cin + i;
                out[dst * 4..dst * 4 + 4].copy_from_slice(&bytes[src..src + 4]);
            }
        }
    }
    out
}

/// One convolution of the decoder in its unfused meaning: `residual + act_out(conv(act_in(x)))`.
pub(crate) struct Conv {
    pub(crate) output: &'static str,
    pub(crate) weight: String,
    pub(crate) bias: Option<String>,
    /// Snake alpha of `act_in`.
    pub(crate) alpha: Option<String>,
    pub(crate) batch: u32,
    pub(crate) in_rows: u32,
    pub(crate) cin: u32,
    pub(crate) cout: u32,
    pub(crate) kernel: u32,
    pub(crate) stride: u32,
    /// Output padding for a transposed convolution.
    pub(crate) dilation: u32,
    pub(crate) groups: u32,
    pub(crate) pad: u32,
    /// Right pad (a transposed conv's right crop) when it differs from `pad`: causal convs.
    pub(crate) pad_after: Option<u32>,
    /// Per-item valid input rows; `TENSOR_NONE` = every row.
    pub(crate) len: u32,
    pub(crate) act_in: Activation,
    pub(crate) act_out: Activation,
    pub(crate) residual: Option<u32>,
    pub(crate) transpose: bool,
    /// `x` is dead after this conv, so an unfused input activation may overwrite it.
    pub(crate) input_is_temp: bool,
    /// (tensor, its producer's signal): the epilogue is `residual + row_scale[b][t] * conv`.
    pub(crate) row_scale: Option<(u32, u32)>,
    /// A snake output activation with its own parameters: the `[in | out]` alpha tensor that
    /// replaces `alpha` (an input snake's `a1` then the output snake's `a2`).
    pub(crate) alpha_out: Option<String>,
    /// Under split-bf16, a k-tap conv with 64-channel runs takes the wgmma taps path (tap-major
    /// weights): its input activation runs as its own pass and a dual alpha `{unit}.a12` splits
    /// into that pass's `{unit}.a1` and the conv's output `{unit}.a2`.
    pub(crate) taps_wgmma: bool,
    /// When `splits` is `None`, emit non-transposed `k > 1` weights in tap-major layout (flag bit 15)
    /// so `cp.async` float4 loaders and 1xTF32 Ada tensor cores read contiguous `[cout][kernel][cin]`.
    pub(crate) tap_major: bool,
    /// Wgmma tiles may span taps / transposed-conv phases at widths % 4 (flag bit 3).
    pub(crate) wgmma_ragged: bool,
    /// A stream step's carried input `(state, slot, pos)`, read in place by the bf16 taps arm
    /// ([`bf16_taps_ok`]) or the staged input-SnakeBeta conv ([`staged_beta_ok`]): `x` holds the
    /// new rows, `in_rows` counts the carried ones too.
    pub(crate) stream_in: Option<(String, u32, u32)>,
}

/// `c` (unpadded, length-free) takes the bf16 taps arm under `PLOW_EMIT_CODEC_CONV_BF16`:
/// [`fused_conv`]'s taps route with a geometry `conv_bf16_geometry` fits.
pub(crate) fn bf16_taps_ok(c: &Conv, splits: bool) -> bool {
    let span = c.dilation * c.kernel.saturating_sub(1);
    splits
        && crate::emit_config::active().codec_conv_bf16
        && c.taps_wgmma
        && !c.transpose
        && c.groups == 1
        && c.kernel > 1
        && c.row_scale.is_none()
        && c.pad == 0
        && c.pad_after.unwrap_or(0) == 0
        && c.len == packet::dev::TENSOR_NONE
        && matches!(c.act_in, Activation::None | Activation::SnakeBeta)
        && matches!(c.act_out, Activation::None | Activation::SnakeBeta)
        && c.in_rows > span
        && crate::pipeline::conv_bf16_geometry(
            c.cin,
            c.cout,
            c.kernel,
            c.dilation,
            c.batch,
            c.in_rows - span,
        )
        .is_some()
}

/// `c` (unpadded, length-free) is a few-output conv whose input SnakeBeta runs in the staged arm's
/// staging over a stream input read in place (pipeline [`crate::pipeline::staged_beta_ok`]).
pub(crate) fn staged_beta_ok(c: &Conv) -> bool {
    !c.transpose
        && c.groups == 1
        && c.stride == 1
        && c.pad == 0
        && c.pad_after.unwrap_or(0) == 0
        && c.len == packet::dev::TENSOR_NONE
        && c.residual.is_none()
        && c.row_scale.is_none()
        && c.act_in == Activation::SnakeBeta
        && c.act_out == Activation::None
        && c.alpha.is_some()
        && c.alpha_out.is_none()
        && !c.taps_wgmma
        && c.in_rows > c.dilation * c.kernel.saturating_sub(1)
        && crate::pipeline::staged_beta_ok(c.cin, c.cout, c.kernel, c.dilation)
}

/// `c` with the fusions `fuse` decides; an unfused piece runs as its own `UnaryF32` /
/// `BinaryF32` pass (an input activation in place when `x` is a temporary, else into
/// `act.codec.s`).
pub(crate) fn fused_conv(
    p: &mut StageProgram,
    fuse: ConvFusions<'_>,
    splits: Option<&RefCell<BTreeMap<String, (u32, u32, u32)>>>,
    x: u32,
    dep: u32,
    c: Conv,
) -> Result<Emitted, String> {
    let act_in = c.act_in != Activation::None;
    let dual = c.alpha_out.is_some();
    // Merged-phase wgmma ConvT (pipeline `convt_wgmma_ok`): its input snake runs as its own pass.
    let ct = splits.is_some()
        && phase_major(&c)
        && c.kernel == 2 * c.stride
        && c.dilation == 0
        && c.cin % 64 == 0
        && (c.cout % 64 == 0 || (c.wgmma_ragged && c.cout % 4 == 0 && c.cout >= 64))
        && c.act_out == Activation::None
        && c.residual.is_none()
        && c.row_scale.is_none()
        && !dual;
    let taps = splits.is_some()
        && c.taps_wgmma
        && !c.transpose
        && c.groups == 1
        && c.kernel > 1
        && c.cin % 4 == 0
        && c.cout % 4 == 0
        && c.row_scale.is_none();
    let unit = c.alpha_out.as_deref().and_then(|a| a.strip_suffix(".a12"));
    let (in_alpha, out_alpha) = match unit.filter(|_| taps) {
        Some(u) => (Some(format!("{u}.a1")), Some(format!("{u}.a2"))),
        None => (c.alpha.clone(), None),
    };
    let bf16 = taps && bf16_taps_ok(&c, true);
    // The bf16 arm stages its input once: an input SnakeBeta runs there, alpha = [a1 | a2].
    let pre_bf16 = bf16
        && c.act_in == Activation::SnakeBeta
        && c.act_out == Activation::SnakeBeta
        && unit.is_some();
    // The staged arm reads a stream input in place with its input SnakeBeta in the staging;
    // depthwise causal convs also read their stream state in place inside sp_conv1d_depthwise.
    let staged_beta = c.stream_in.is_some() && !bf16 && staged_beta_ok(&c);
    let depthwise_stream = c.stream_in.is_some()
        && !c.transpose
        && c.groups == c.cin
        && c.cin == c.cout
        && c.stride == 1
        && c.pad == 0
        && c.pad_after.unwrap_or(0) == 0;
    if c.stream_in.is_some() && !bf16 && !staged_beta && !depthwise_stream {
        return Err(
            "codec conv: a stream input needs the bf16 taps arm, depthwise conv, or staged input-SnakeBeta conv"
                .into(),
        );
    }
    let dual = (dual && !taps) || pre_bf16;
    // An input SnakeBeta (two parameter arrays) only runs as its own unary pass.
    let fuse_in = act_in
        && c.act_in != Activation::SnakeBeta
        && !ct
        && !taps
        && (dual || fuse.input_act(&c.weight, c.kernel, true));
    // A SnakeBeta output fuses only with its own [a | r] tensor (the taps unit's `a2`).
    let fuse_out = c.act_out != Activation::None
        && (c.act_out != Activation::SnakeBeta || out_alpha.is_some())
        && (dual || taps || fuse.output_act(&c.weight, true));
    let fuse_res =
        c.residual.is_some() && (c.row_scale.is_some() || fuse.residual(&c.weight, true));
    let (mut x, mut dep) = (x, dep);
    if act_in && !fuse_in && !pre_bf16 && !staged_beta {
        let output = if c.input_is_temp {
            TensorRef::Handle(x)
        } else {
            TensorRef::Named("act.codec.s")
        };
        let e = p.unary_f32(
            x,
            &[dep],
            UnaryF32Stage {
                output,
                param: in_alpha.as_deref().map(TensorRef::Named),
                rows: c.batch * c.in_rows,
                width: c.cin,
                stride: 0,
                col0: 0,
                kind: c.act_in,
                p0: 0.0,
                p1: 0.0,
            },
        )?;
        (x, dep) = (e.output, e.done);
    }
    // S3Gen's rule: ungrouped pointwise convs carry the pre-split wgmma B operand.
    let split = splits.is_some_and(|s| {
        let on = ct || taps || (!c.transpose && c.groups == 1 && c.cin % 4 == 0 && c.kernel == 1);
        if on {
            let name = c.weight.trim_start_matches("w.").to_string();
            let nk = if ct {
                (c.stride * c.cout, 2 * c.cin, 1)
            } else {
                (c.cout, c.cin * c.kernel, if taps { c.kernel } else { 1 })
            };
            s.borrow_mut().insert(name, nk);
        }
        on
    });
    let deps: Vec<u32> = std::iter::once(dep)
        .chain(c.row_scale.map(|r| r.1))
        .collect();
    let plain_tap_major = splits.is_none()
        && c.tap_major
        && !c.transpose
        && c.groups == 1
        && c.kernel > 1
        && c.cin % 4 == 0
        && c.cout >= 16;
    let mut stage = Conv1dF32Stage {
        output: TensorRef::Named(c.output),
        weight: TensorRef::Named(&c.weight),
        bias: c.bias.as_deref().map(TensorRef::Named),
        alpha: if dual {
            c.alpha_out.as_deref().map(TensorRef::Named)
        } else if out_alpha.is_some() {
            out_alpha.as_deref().map(TensorRef::Named)
        } else if fuse_in || staged_beta {
            c.alpha.as_deref().map(TensorRef::Named)
        } else {
            None
        },
        residual: if fuse_res { c.residual } else { None },
        lengths: (c.len != packet::dev::TENSOR_NONE).then_some(c.len),
        batch: c.batch,
        in_rows: c.in_rows,
        in_channels: c.cin,
        out_channels: c.cout,
        kernel: c.kernel,
        stride: c.stride,
        dilation_or_output_padding: c.dilation,
        groups: c.groups,
        pad_before: c.pad,
        pad_after: c.pad_after.unwrap_or(c.pad),
        pad_mode: PadMode::Zero,
        input_activation: if fuse_in || pre_bf16 || staged_beta {
            c.act_in
        } else {
            Activation::None
        },
        output_activation: if fuse_out {
            c.act_out
        } else {
            Activation::None
        },
        slope: 0.0,
        weight_f16: false,
        split_bf16: splits.is_some() && (!c.transpose || ct),
        weight_tap_major: phase_major(&c) || taps || plain_tap_major,
        wgmma: splits.is_some(),
        weight_split: split,
        dual_alpha: dual,
        pinned: !depthwise_stream,
        wgmma_ragged: c.wgmma_ragged && (ct || taps),
        input_split: false,
        bf16_taps: false,
        single_bf16: crate::emit_config::active().codec_bf16_1p,
        stream_in: None,
        output_split: false,
    };
    stage.bf16_taps = bf16
        && split
        && stage
            .out_rows(false)
            .and_then(|rows| crate::pipeline::conv_bf16_plan(&stage, false, rows))
            .is_some();
    if bf16 && !stage.bf16_taps {
        return Err(format!(
            "codec conv {}: bf16_taps_ok but outside conv_bf16_plan",
            c.weight
        ));
    }
    stage.stream_in = c
        .stream_in
        .as_ref()
        .map(|(state, slot, pos)| (TensorRef::Named(state), *slot, *pos));
    let e = match c.row_scale {
        Some((scale, _)) => p.conv1d_f32_row_scaled(x, &deps, stage, scale)?,
        None => p.conv1d_f32(x, c.transpose, &deps, stage)?,
    };
    let pads = c.pad + c.pad_after.unwrap_or(c.pad);
    let out_rows = if c.transpose {
        (c.in_rows - 1) * c.stride + c.kernel + c.dilation - pads
    } else {
        c.in_rows + pads - c.dilation * (c.kernel - 1)
    };
    let mut e = e;
    if c.act_out != Activation::None && !fuse_out {
        e = p.unary_f32(
            e.output,
            &[e.done],
            UnaryF32Stage {
                output: TensorRef::Handle(e.output),
                param: None,
                rows: c.batch * out_rows,
                width: c.cout,
                stride: 0,
                col0: 0,
                kind: c.act_out,
                p0: 0.0,
                p1: 0.0,
            },
        )?;
    }
    if let Some(r) = c.residual.filter(|_| !fuse_res) {
        e = p.binary_f32(
            e.output,
            r,
            &[e.done],
            BinaryF32Stage {
                output: TensorRef::Handle(e.output),
                op: BinaryOp::Add,
                items: 1,
                rows: c.batch * out_rows,
                width: c.cout,
                b_item_stride: 0,
                b_row_stride: c.cout,
                b_col_stride: 1,
                scale: None,
            },
        )?;
    }
    Ok(e)
}

pub(crate) fn p_handle(p: &crate::pipeline::StageProgram, name: &str) -> u32 {
    p.handle_of(name)
        .unwrap_or_else(|| panic!("codec tensor {name} is not declared"))
}

fn pipeline_section(
    prefix: &PacketPrefix,
    cfg: &SnacConfig,
    roles: BTreeMap<String, u32>,
    bmax: u32,
    max_rows: u32,
    lengths: &[u32],
    seed: u32,
) -> Result<packet::devbuild::SectionData, String> {
    use plow_asset::packet_pipeline::{
        PacketPipeline, PacketPipelines, PipelineDType, PipelineTensor, SECTION, VERSION,
    };
    let t = |h: u32| prefix.model.tensors[h as usize].name.clone();
    let mut tensors = BTreeMap::from([
        (
            "codes".into(),
            PipelineTensor {
                name: t(prefix.input),
                dtype: PipelineDType::U32,
                shape: vec![u64::from(max_rows * cfg.frame_codes)],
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
        ("codec.frame_codes".into(), u64::from(cfg.frame_codes)),
        ("codec.frame_samples".into(), u64::from(cfg.frame_samples)),
        ("codec.codebook".into(), u64::from(cfg.codebook_size)),
        ("audio.sample_rate".into(), u64::from(cfg.sampling_rate)),
        ("lengths.count".into(), lengths.len() as u64),
        // Streaming decode: frames of left context per window and right context before a frame
        // is final (the decoder's receptive field, measured against whole-utterance decodes).
        ("stream.window_frames".into(), 6),
        ("stream.lookahead_frames".into(), 2),
    ]);
    // Valid rows per frame at each resolution: the host writes frames * scale per item.
    let mut scale = u64::from(cfg.vq_strides[0]);
    for (k, &h) in lengths.iter().enumerate() {
        tensors.insert(
            format!("lengths.{k}"),
            PipelineTensor {
                name: t(h),
                dtype: PipelineDType::U32,
                shape: vec![u64::from(bmax)],
            },
        );
        parameters.insert(format!("lengths.{k}.rows_per_frame"), scale);
        if let Some(b) = cfg.blocks.get(k) {
            scale *= u64::from(b.stride);
        }
    }
    let metadata = PacketPipelines {
        version: VERSION,
        pipelines: vec![PacketPipeline {
            name: PIPELINE.into(),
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
    use packet::dev::DevOp;
    use packet::devbuild::{Builder, Model};

    /// A SNAC upsampler under split-bf16: in-place snake pass, then the merged-phase wgmma ConvT
    /// (flags 14 | 15 | 17 | 18, no activation or alpha) whose weight carries the split image.
    #[test]
    fn convt_takes_merged_phase_wgmma_after_an_in_place_snake() {
        let mut b = Builder::new(4);
        let x = b.tensor("act.codec.a", 2 * 33 * 1024 * 4);
        let len = b.tensor("lengths", 8);
        let model = Model {
            n_cu: 4,
            target: 0,
            tensors: b.tensors(),
            progs: Vec::new(),
            kv_row_insts: Vec::new(),
            prog_t: Vec::new(),
            gen: Vec::new(),
        };
        let prefix = PacketPrefix {
            model,
            programs: Vec::new(),
            input: x,
            output: x,
            input_shape: vec![],
        };
        let mut p = prefix.program();
        let first = p
            .unary_f32(
                x,
                &[],
                UnaryF32Stage {
                    output: TensorRef::Handle(x),
                    param: None,
                    rows: 66,
                    width: 1024,
                    stride: 0,
                    col0: 0,
                    kind: Activation::Tanh,
                    p0: 0.0,
                    p1: 0.0,
                },
            )
            .unwrap();
        let splits = RefCell::new(BTreeMap::new());
        let c = Conv {
            output: "act.codec.b",
            weight: "w.blk0.up.w".into(),
            bias: Some("w.blk0.up.b".into()),
            alpha: Some("w.blk0.snake".into()),
            batch: 2,
            in_rows: 33,
            cin: 1024,
            cout: 512,
            kernel: 16,
            stride: 8,
            dilation: 0,
            groups: 1,
            pad: 4,
            pad_after: None,
            len,
            act_in: Activation::Snake,
            act_out: Activation::None,
            residual: None,
            transpose: true,
            input_is_temp: true,
            row_scale: None,
            alpha_out: None,
            taps_wgmma: false,
            tap_major: false,
            stream_in: None,
            wgmma_ragged: false,
        };
        fused_conv(&mut p, ConvFusions(None), Some(&splits), x, first.done, c).unwrap();
        assert_eq!(splits.borrow()["blk0.up.w"], (8 * 512, 2 * 1024, 1));
        let prefix = p.finish(1);
        let insts = &prefix.model.progs[0].insts;
        let ops: Vec<_> = insts
            .iter()
            .map(|i| DevOp::from_u16(i.op).unwrap())
            .collect();
        assert_eq!(
            ops,
            [DevOp::UnaryF32, DevOp::UnaryF32, DevOp::ConvTranspose1dF32]
        );
        let (snake, ct) = (&insts[1], &insts[2]);
        assert_eq!((snake.t[0], snake.t[1]), (x, x));
        assert_eq!(ct.t[1], x);
        assert_eq!(ct.t[4], packet::dev::TENSOR_NONE);
        // Pinned (bit 21); bit 23 is the tile width the class policy picks for these rows.
        assert_eq!(
            ct.j[1] & !(1 << 23),
            1 << 13 | 1 << 14 | 1 << 15 | 1 << 17 | 1 << 18 | 1 << 21
        );
        assert_eq!(
            prefix.model.tensors[ct.t[2] as usize].bytes,
            crate::pipeline::wgmma_weight_split(&vec![0u8; 512 * 1024 * 16 * 4], 8 * 512, 2 * 1024)
                .len() as u64
        );
    }

    /// A dual-snake k7 conv under split-bf16 with `taps_wgmma`: the input snake (`a1`) runs into
    /// scratch (the input stays the residual stream), the conv takes the tap-major wgmma taps path
    /// with the output snake (`a2`), and its weight carries the split image.
    #[test]
    fn k_tap_conv_takes_wgmma_taps_with_a_separate_input_snake() {
        k_tap_conv(768);
    }

    /// 96 channels (DAC's last block) take the same taps route; the runtime picks its wide tile.
    #[test]
    fn k_tap_conv_96_channels_takes_the_taps_route() {
        k_tap_conv(96);
    }

    fn k_tap_conv(ch: u32) {
        let mut b = Builder::new(4);
        let x = b.tensor("act.codec.a", 2 * 40 * u64::from(ch) * 4);
        let len = b.tensor("lengths", 8);
        let scratch = b.tensor("act.codec.s", 2 * 40 * u64::from(ch) * 4);
        let model = Model {
            n_cu: 4,
            target: 0,
            tensors: b.tensors(),
            progs: Vec::new(),
            kv_row_insts: Vec::new(),
            prog_t: Vec::new(),
            gen: Vec::new(),
        };
        let prefix = PacketPrefix {
            model,
            programs: Vec::new(),
            input: x,
            output: x,
            input_shape: vec![],
        };
        let mut p = prefix.program();
        let first = p
            .unary_f32(
                x,
                &[],
                UnaryF32Stage {
                    output: TensorRef::Handle(x),
                    param: None,
                    rows: 80,
                    width: ch,
                    stride: 0,
                    col0: 0,
                    kind: Activation::Tanh,
                    p0: 0.0,
                    p1: 0.0,
                },
            )
            .unwrap();
        let splits = RefCell::new(BTreeMap::new());
        let c = Conv {
            output: "act.codec.c",
            weight: "w.dec.blk0.ru0.c1.w".into(),
            bias: Some("w.dec.blk0.ru0.c1.b".into()),
            alpha: None,
            batch: 2,
            in_rows: 40,
            cin: ch,
            cout: ch,
            kernel: 7,
            stride: 1,
            dilation: 3,
            groups: 1,
            pad: 18,
            pad_after: Some(0),
            len,
            act_in: Activation::Snake,
            act_out: Activation::Snake,
            residual: None,
            transpose: false,
            input_is_temp: false,
            row_scale: None,
            alpha_out: Some("w.dec.blk0.ru0.a12".into()),
            taps_wgmma: true,
            tap_major: false,
            stream_in: None,
            wgmma_ragged: false,
        };
        fused_conv(&mut p, ConvFusions(None), Some(&splits), x, first.done, c).unwrap();
        assert_eq!(splits.borrow()["dec.blk0.ru0.c1.w"], (ch, 7 * ch, 7));
        let prefix = p.finish(1);
        let insts = &prefix.model.progs[0].insts;
        let (snake, conv) = (&insts[1], &insts[2]);
        assert_eq!(DevOp::from_u16(snake.op), Some(DevOp::UnaryF32));
        assert_eq!((snake.t[0], snake.t[1]), (scratch, x));
        assert_eq!(
            prefix.model.tensors[snake.t[2] as usize].name,
            "w.dec.blk0.ru0.a1"
        );
        assert_eq!(DevOp::from_u16(conv.op), Some(DevOp::Conv1dF32));
        assert_eq!(conv.t[1], scratch);
        assert_eq!(
            prefix.model.tensors[conv.t[4] as usize].name,
            "w.dec.blk0.ru0.a2"
        );
        assert_eq!(
            conv.j[1] & !(1 << 23),
            packet::dev::ACT_SNAKE << 8 | 1 << 13 | 1 << 14 | 1 << 15 | 1 << 17 | 1 << 18 | 1 << 21
        );
    }
}
