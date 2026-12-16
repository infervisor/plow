use super::*;

pub(super) struct Glm53HcWeights {
    pub(super) attn_fn: u32,
    pub(super) attn_base: u32,
    pub(super) attn_scale: u32,
    pub(super) ffn_fn: u32,
    pub(super) ffn_base: u32,
    pub(super) ffn_scale: u32,
}

pub(super) struct Glm53State {
    pub(super) hc: Vec<Glm53HcWeights>,
    pub(super) kda_w: Vec<Option<crate::kda::KdaWeights>>,
    pub(super) kda_s: Vec<Option<crate::kda::KdaState>>,
    pub(super) residual: [u32; 2],
    pub(super) layer_input: u32,
    pub(super) mixes: u32,
    pub(super) post_mix: u32,
    pub(super) comb_mix: u32,
}

pub(super) fn declare_glm53(
    b: &mut Builder,
    c: &GlmCfg,
    rows: u32,
    dbatch: u32,
    pos: u32,
) -> Glm53State {
    const N: u64 = 4;
    const MIX: u64 = 24;
    let width = c.hidden as u64;
    let r = rows.max(dbatch).max(1) as u64;
    let mut hc = Vec::with_capacity(c.layers as usize);
    let mut kda_w = Vec::with_capacity(c.layers as usize);
    let mut kda_s = Vec::with_capacity(c.layers as usize);
    let kc = crate::kda::KdaCfg {
        hidden: c.hidden,
        heads: 64 / c.tp,
        head_dim: 128,
        conv_w: 4,
        gate_lower_bound: Some(-5.0),
        eps: c.eps,
        bv: if c.tp >= 8 { 8 } else { 16 },
        full_rank_gate: false,
    };
    for l in 0..c.layers {
        let p = format!("{}layers.{l}.", c.prefix);
        let f32t = |b: &mut Builder, name: &str, e: u64| b.tensor(&format!("{p}{name}"), e * 4);
        hc.push(Glm53HcWeights {
            attn_fn: f32t(b, "hc_attn_fn", MIX * N * width),
            attn_base: f32t(b, "hc_attn_base", MIX),
            attn_scale: f32t(b, "hc_attn_scale", 3),
            ffn_fn: f32t(b, "hc_ffn_fn", MIX * N * width),
            ffn_base: f32t(b, "hc_ffn_base", MIX),
            ffn_scale: f32t(b, "hc_ffn_scale", 3),
        });
        if c.is_softmax(l) {
            kda_w.push(None);
            kda_s.push(None);
        } else {
            kda_w.push(Some(crate::kda::declare_kda_weights(
                b,
                &kc,
                &format!("{p}self_attn."),
                &p,
            )));
            // "kv." prefix, NOT "kda." -- the runtime engine (crates/plowrt/src/exec/amd.rs)
            // hardcodes the "kv." prefix to recognize carried/scratch state that must be
            // allocated rather than bound from the checkpoint (see e.g. `is_carried_state`
            // and the `dst.starts_with("kv.")` checks). A different prefix falls through to
            // checkpoint lookup and fails with "MISSING WEIGHT" -- matches k3.rs's own
            // "kv.{l}." convention for the identical declare_kda_state{,_db} call.
            // One carried state per decode SLOT (`dbatch`), as k3_build_model sizes it: a
            // batched decode program's rows are independent sequences (`seq_rows`), and a
            // single-slot state would make every row read and write the same recurrence.
            // The Conv3/state double-bank fusion is B1-only.
            let slots = u64::from(dbatch.max(1));
            let state = if crate::emit_config::active().k3_kda_conv_step_db && slots == 1 {
                crate::kda::declare_kda_state_db(b, &kc, &format!("kv.{l}."), 1, pos)
            } else {
                crate::kda::declare_kda_state(b, &kc, &format!("kv.{l}."), slots)
            };
            kda_s.push(Some(state));
        }
    }
    Glm53State {
        hc,
        kda_w,
        kda_s,
        residual: [
            b.tensor("act.hc_residual_a", r * N * width * 2),
            b.tensor("act.hc_residual_b", r * N * width * 2),
        ],
        layer_input: b.tensor("act.hc_layer_input", r * width * 2),
        mixes: b.tensor("act.hc_mixes", r * MIX * 4),
        post_mix: b.tensor("act.hc_post_mix", r * N * 4),
        comb_mix: b.tensor("act.hc_comb_mix", r * N * N * 4),
    }
}

/// mHC sequence-parallel seam (GLM-5.3-Flash prefill buckets under [`glm_sp`]): the four
/// residual streams, the mixes and the layer input live on this rank's `t/tp` row band and
/// every hyper-connection op runs on the band. The block input is all-gathered (the attention's
/// input norm or the FFN norm writes its band into peer slot 3; a KDA layer's HyperConnPre
/// writes slot 3 directly), and the block output is reduce-scattered in place into the
/// partial's own slot (`og_tp` / `dg_tp`), whose band is the HyperConnPost's raw input. The
/// ordering of a slot's next writer behind every peer's read is the existing seam argument:
/// each gather is followed by a reduce-scatter rendezvous before the slot is written again.
pub(super) struct Glm53Band {
    pub(super) rows: u32,
    pub(super) residual: [u32; 2],
    pub(super) layer_input: u32,
    pub(super) h2: u32,
    pub(super) mixes: u32,
    pub(super) post_mix: u32,
    pub(super) comb_mix: u32,
    pub(super) x: u32,
    pub(super) og: u32,
    pub(super) dg: u32,
}

impl Glm53Band {
    pub(super) fn declare(b: &mut Builder, c: &GlmCfg, n: &GlmTn, s: &Glm53State, t: u32) -> Self {
        let (tp, h) = (c.tp, c.hidden as u64);
        Self {
            rows: t / tp,
            residual: [
                glm_band(b, s.residual[0], t, tp, 4 * h * 2),
                glm_band(b, s.residual[1], t, tp, 4 * h * 2),
            ],
            layer_input: glm_band(b, s.layer_input, t, tp, h * 2),
            h2: glm_band(b, n.h2_tp, t, tp, h * 2),
            mixes: glm_band(b, s.mixes, t, tp, 24 * 4),
            post_mix: glm_band(b, s.post_mix, t, tp, 4 * 4),
            comb_mix: glm_band(b, s.comb_mix, t, tp, 16 * 4),
            x: glm_band(b, n.x, t, tp, h * 2),
            og: glm_band(b, n.og_tp, t, tp, h * 2),
            dg: glm_band(b, n.dg_tp, t, tp, h * 2),
        }
    }

    pub(super) fn res(&self, s: &Glm53State, residual: u32) -> u32 {
        if residual == s.residual[0] {
            self.residual[0]
        } else {
            self.residual[1]
        }
    }
}

/// Everything the mHC / hyper-connection pair reads and writes, as handles.
///
/// Split out from `GlmCfg`/`Glm53State` so DeepSeek-V4.1 can emit the SAME op pair against its own
/// tensors. That is not a coincidence to be papered over: V4.1's `hc_mult` is 4, its
/// `hc_sinkhorn_iters` is 20 and its `hc_eps` is 1e-6 -- the exact constants GLM-5.3 had inlined as
/// literals -- so the two families run one algorithm and this is it, with the literals promoted to
/// arguments so neither family can drift from the other by accident.
pub(crate) struct MhcHandles {
    /// `hc_{attn,ffn}_fn`, f32 `[mix][hc_mult][hidden]`.
    pub(crate) fn_w: u32,
    /// `hc_{attn,ffn}_base`, f32 `[mix]`.
    pub(crate) base: u32,
    /// `hc_{attn,ffn}_scale`, f32 `[3]`.
    pub(crate) scale: u32,
    /// The expanded residual stream, `[rows][hc_mult][hidden]`.
    pub(crate) residual: u32,
    /// Scratch: the `[rows][mix]` mix matrix, then the pre-op's two outputs.
    pub(crate) mixes: u32,
    pub(crate) post_mix: u32,
    pub(crate) comb_mix: u32,
    /// Where the collapsed sublayer input lands.
    pub(crate) layer_input: u32,
    /// Whose `pre` gates the collapse. GLM-5.3 and V4.1 disagree; see [`MhcPre`].
    pub(crate) pre: MhcPre,
}

/// Which sublayer's `pre` coefficients gate `hc_pre`'s collapse of the residual copies.
///
/// The two models this op serves differ here and the shapes do not show it: both derive `pre` from
/// `mixes[0..hc_mult)` and both collapse with an `hc_mult`-vector, so picking wrong yields a model
/// that runs and is wrong. Making it an enum rather than a bool means a new caller has to say which
/// it is.
#[derive(Clone, Copy)]
pub(crate) enum MhcPre {
    /// GLM-5.3: the `pre` this same sublayer just derived.
    Own,
    /// DeepSeek-V4.1: the PREVIOUS sublayer's, read from `pair` half `in_half`, while this
    /// sublayer publishes its own into the other half. `Block.forward` collapses attention with
    /// the previous block's `ffn_pre` and the FFN with this block's `attn_pre`
    /// (`model.py:965-996`).
    Deferred {
        /// One `[2, rows, hc_mult]` f32 tensor holding both halves -- `HyperConnPre` has already
        /// spent 7 of the descriptor's 8 tensor slots.
        pair: u32,
        in_half: u32,
    },
    /// The model's FIRST sublayer, where V4.1 has no previous `pre` and `make_identity_pre_mix`
    /// supplies a one-hot on copy 0 instead (`model.py:1159-1163`). Still publishes.
    Seed { pair: u32, in_half: u32 },
}

impl MhcPre {
    /// `(pre_pair, i4 = pre_in_half, i5 = pre_mode)`, matching `PLOW_HC_PRE_*` in
    /// `runtime/amd/op_hyperconn.h`.
    pub(super) fn operands(self) -> (u32, u32, u32) {
        match self {
            MhcPre::Own => (TENSOR_NONE, 0, 0),
            MhcPre::Seed { pair, in_half } => (pair, in_half, 1),
            MhcPre::Deferred { pair, in_half } => (pair, in_half, 2),
        }
    }
}

/// The mHC PRE half: mix the `hc_mult` residual copies down into one sublayer input.
///
/// `mix` is `(2 + hc_mult) * hc_mult` -- `pre` at `[0, hc_mult)`, `post` at `[hc_mult, 2*hc_mult)`
/// and the flattened `[hc_mult, hc_mult]` combine matrix after them (`nn-graph/src/op.rs:287`).
/// Passing a `mix` computed any other way silently reads the wrong rows of `fn_w`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_mhc_pre(
    b: &mut Builder,
    h: &MhcHandles,
    hidden: u32,
    hc_mult: u32,
    sinkhorn: u32,
    eps: f32,
    hc_eps: f32,
    rows: u32,
    deps: &[u32],
) -> u32 {
    let mix = (2 + hc_mult) * hc_mult;
    let (pre_pair, pre_in_half, pre_mode) = h.pre.operands();
    let cm = b.emit(DevOp::GemvF32, b.all(), deps, |d| {
        d.t[0] = h.mixes;
        d.t[1] = h.residual;
        d.t[2] = h.fn_w;
        d.i[0] = rows;
        d.i[1] = mix;
        d.i[2] = hc_mult * hidden;
    });
    b.emit(
        DevOp::HyperConnPre,
        (0..rows.min(b.n_cu())).collect(),
        &[cm],
        |d| {
            d.t[0] = h.post_mix;
            d.t[1] = h.comb_mix;
            d.t[2] = h.layer_input;
            d.t[3] = h.mixes;
            d.t[4] = h.residual;
            d.t[5] = h.scale;
            d.t[6] = h.base;
            d.t[7] = pre_pair;
            d.i[0] = rows;
            d.i[1] = hc_mult;
            d.i[2] = hidden;
            d.i[3] = sinkhorn;
            d.i[4] = pre_in_half;
            d.i[5] = pre_mode;
            d.f[0] = eps;
            d.f[1] = hc_eps;
        },
    )
}

/// The mHC POST half: scatter the sublayer's output back across the `hc_mult` residual copies.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_mhc_post(
    b: &mut Builder,
    out: u32,
    raw: u32,
    residual: u32,
    post_mix: u32,
    comb_mix: u32,
    hidden: u32,
    hc_mult: u32,
    rows: u32,
    deps: &[u32],
) -> u32 {
    b.emit(
        DevOp::HyperConnPost,
        (0..rows.min(b.n_cu())).collect(),
        deps,
        |d| {
            d.t[0] = out;
            d.t[1] = raw;
            d.t[2] = residual;
            d.t[3] = post_mix;
            d.t[4] = comb_mix;
            d.i[0] = rows;
            d.i[1] = hc_mult;
            d.i[2] = hidden;
        },
    )
}

/// `peer_input`: write the layer input into this rank's band of peer slot 3 (for a following
/// all-gather) instead of the local band.
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_glm53_hc_pre(
    b: &mut Builder,
    c: &GlmCfg,
    s: &Glm53State,
    residual: u32,
    ffn: bool,
    layer: usize,
    rows: u32,
    dep: u32,
    band: Option<&Glm53Band>,
    peer_input: bool,
    norm_fold: Option<(u32, u32)>,
    post_fold: Option<(u32, u32)>,
) -> u32 {
    let w = &s.hc[layer];
    let (residual, mixes, post_mix, comb_mix, layer_input, rows) = match band {
        Some(v) => (
            v.res(s, residual),
            v.mixes,
            v.post_mix,
            v.comb_mix,
            if peer_input { v.h2 } else { v.layer_input },
            v.rows,
        ),
        None => (
            residual,
            s.mixes,
            s.post_mix,
            s.comb_mix,
            s.layer_input,
            rows,
        ),
    };
    let (scale, base) = if ffn {
        (w.ffn_scale, w.ffn_base)
    } else {
        (w.attn_scale, w.attn_base)
    };
    // PLOW_GLM_HC_AITER: post + mix (split-K partials) then pre + Sinkhorn + RmsNorm, AITER's two
    // kernels in one raw segment. `layer_input` is dead under the norm fold and is not written.
    // PLOW_GLM53_PF_HC_AITER: the same pair on a prefill band (sequence-parallel seam).
    let aiter_ok = match band {
        None => {
            emit_config::active().glm_hc_aiter
                && rows <= 512
                && rows >= emit_config::active().glm_hc_aiter_min_rows.unwrap_or(1)
        }
        Some(_) => emit_config::active().glm53_pf_hc_aiter,
    };
    if let (true, Some((raw, prev)), Some((nout, gamma))) =
        (aiter_ok && c.hidden == 4096, post_fold, norm_fold)
    {
        let prev = band.map_or(prev, |v| v.res(s, prev));
        let side = if ffn { "ffn" } else { "attn" };
        let pfx = if band.is_some() {
            "act.hc_aiter_pf"
        } else {
            "act.hc_aiter"
        };
        let mul = b.tensor(&format!("{pfx}.{rows}.mul"), u64::from(rows) * 64 * 32 * 4);
        let sq = b.tensor(&format!("{pfx}.{rows}.sq"), u64::from(rows) * 64 * 4);
        let words = [
            nout,
            gamma,
            scale,
            base,
            mul,
            sq,
            c.hidden,
            20,
            c.eps.to_bits(),
            1e-6f32.to_bits(),
        ];
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let desc = b.tensor_init(&format!("{pfx}.{rows}.{layer}.{side}.desc"), bytes);
        let cm = b.emit(DevOp::GemvF32, vec![0], &[dep], |d| {
            d.i[7] = packet::dev::HC_AITER_MARK;
            d.t[0] = mixes;
            d.t[1] = residual;
            d.t[2] = if ffn { w.ffn_fn } else { w.attn_fn };
            d.t[3] = raw;
            d.t[4] = prev;
            d.t[5] = post_mix;
            d.t[6] = comb_mix;
            d.t[7] = desc;
            d.i[0] = rows;
            d.i[1] = 24;
            d.i[2] = 4 * c.hidden;
            d.i[3] = 1;
        });
        b.isolate(cm);
        return cm;
    }
    // PLOW_GLM_HC_PRE_TAIL (one-row decode): the HyperConnPre below runs on this GemvF32's
    // last-arriving workgroup, with its operands in a u32 descriptor (interp.hip
    // `exec_hc_pre_tail`). The separate pre packet was one workgroup, so this is the same call.
    let steps = 4 * c.hidden / 512;
    let split = emit_config::active()
        .glm_hc_mix_split
        .map(|sp| if rows == 1 { sp } else { 1 })
        .filter(|&sp| {
            band.is_none()
                && post_fold.is_some()
                && sp > 0
                && steps % sp == 0
                && rows * 24 * sp <= b.n_cu()
        });
    // PLOW_GLM_HC_FUSE_DEC (batched decode, post folded): the pre runs per row group on the
    // mix's last-arriving workgroup. fuse_r = 0: a workgroup per output (rows * 24 <= CUs);
    // R > 0: a workgroup per (R rows, 8 outputs) with ceil(rows / R) * 3 <= CUs.
    // PLOW_GLM_HC_FUSE_R1: the one-row program takes the same arm (24 workgroups, the 232 idle
    // ones no longer bump the tail counter) instead of the pre tail on the whole grid.
    let fuse_r = (band.is_none()
        && (rows > 1 || emit_config::active().glm_hc_fuse_r1)
        && post_fold.is_some()
        && emit_config::active().glm_hc_fuse_dec
        && c.hidden % 1024 == 0)
        .then(|| {
            if rows * 24 <= b.n_cu() {
                // Variant bit 16: narrow batched rungs keep the post fold + pre packet.
                let v = emit_config::active().glm_hc_fuse_variant.unwrap_or(0);
                (rows == 1 || v & 16 == 0).then_some(0)
            } else {
                // Variant bit 4: one row per unit even past the grid (units loop over
                // workgroups), so no tail runs two rows serially.
                if emit_config::active().glm_hc_fuse_variant.unwrap_or(0) & 4 != 0 {
                    return Some(1);
                }
                [1u32, 2, 4]
                    .into_iter()
                    .find(|&r| rows.div_ceil(r) * 3 <= b.n_cu())
            }
        })
        .flatten();
    // Variant bit 8 (rows arm only): post + mix in the fused packet, the pre as its own packet
    // (i4 = 4), so no workgroup bumps a tail counter and no tail runs rows serially.
    let no_tail = fuse_r.is_some_and(|r| r > 0)
        && emit_config::active().glm_hc_fuse_variant.unwrap_or(0) & 8 != 0;
    let tail = (band.is_none()
        && ((rows == 1 && emit_config::active().glm_hc_pre_tail) || fuse_r.is_some())
        && !no_tail)
        .then(|| {
            let side = if ffn { "ffn" } else { "attn" };
            let ctr = match fuse_r {
                None => b.tensor(&format!("act.hc_pre_tail.{layer}.{side}.ctr"), 4),
                Some(r) => b.tensor(
                    &format!("act.hc_fuse.{rows}.{layer}.{side}.ctr"),
                    u64::from(rows.div_ceil(r.max(1))) * 4,
                ),
            };
            let (fold, nout, gamma) = norm_fold.map_or((0, 0, 0), |(o, g)| (1, o, g));
            let words = [
                post_mix,
                comb_mix,
                layer_input,
                scale,
                base,
                ctr,
                fold,
                nout,
                gamma,
                c.hidden,
                20,
                c.eps.to_bits(),
                1e-6f32.to_bits(),
            ];
            let mut words = words.to_vec();
            if let Some(sp) = split {
                let k = 4 * c.hidden;
                let part = b.tensor("act.hc_mix_part", 24 * (k as u64 / 8) * 4);
                words.extend([part, sp]);
            }
            let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            let name = match fuse_r {
                None => format!("act.hc_pre_tail.{layer}.{side}.desc"),
                Some(_) => format!("act.hc_fuse.{rows}.{layer}.{side}.desc"),
            };
            b.tensor_init(&name, bytes)
        });
    // PLOW_GLM_HC_MIX_SPLIT=S: a folded mix packet runs on the workgroups that own an output
    // (rows * 24) instead of the whole grid; with the one-row pre tail each output's K steps are
    // also split over S workgroups (i4 = 2) and reduced in step order by the last one.
    let cus = match (split, tail, post_fold) {
        _ if fuse_r == Some(0) => (0..rows * 24).collect(),
        _ if fuse_r.is_some() => (0..rows.div_ceil(fuse_r.unwrap_or(1)) * 3).collect(),
        (Some(sp), Some(_), Some(_)) => (0..24 * sp).collect(),
        (Some(_), None, Some(_)) => (0..rows * 24).collect(),
        _ => b.all(),
    };
    let hc_raw = rows == 1
        && fuse_r == Some(0)
        && tail.is_some()
        && emit_config::active().glm_hc_mix_raw
        && emit_config::active().glm_hc_fuse_variant.unwrap_or(0) & 1 != 0
        && c.hidden == 4096
        && norm_fold.is_some();
    let cm = b.emit(DevOp::GemvF32, cus, &[dep], |d| {
        if hc_raw {
            d.i[7] = packet::dev::HC_MIX_RAW_MARK;
        }
        d.t[0] = mixes;
        d.t[1] = residual;
        d.t[2] = if ffn { w.ffn_fn } else { w.attn_fn };
        d.i[0] = rows;
        d.i[1] = 24;
        d.i[2] = 4 * c.hidden;
        // PLOW_GLM_HC_POST_FOLD: the HyperConnPost that writes `residual` (from x_out = raw and
        // the previous residual stream) runs in this packet.
        if let Some((raw, prev)) = post_fold {
            d.i[3] = 1;
            d.t[3] = raw;
            d.t[4] = prev;
            d.t[5] = post_mix;
            d.t[6] = comb_mix;
        }
        if no_tail {
            d.i[4] = 4;
            d.i[5] = fuse_r.unwrap_or(1);
            d.i[6] = emit_config::active().glm_hc_fuse_variant.unwrap_or(0) & 2;
        }
        if let Some(desc) = tail {
            d.i[4] = if split.is_some() && post_fold.is_some() {
                2
            } else {
                1
            };
            if let Some(r) = fuse_r {
                d.i[4] = 3;
                d.i[5] = r;
                // PLOW_GLM_HC_FUSE_VARIANT bits: 1 = register-resident pre + norm tail,
                // 2 = W walked 8 steps per batch (rows arm). Both bit-identical.
                d.i[6] = emit_config::active().glm_hc_fuse_variant.unwrap_or(0);
            }
            d.t[7] = desc;
        }
    });
    if tail.is_some() {
        // PLOW_GLM_HC_MIX_RAW: the one-row arm (24 workgroups, lean tail) as a raw segment.
        if hc_raw {
            b.isolate(cm);
        }
        return cm;
    }
    b.emit(
        DevOp::HyperConnPre,
        (0..rows.min(b.n_cu())).collect(),
        &[cm],
        |d| {
            d.t[0] = post_mix;
            d.t[1] = comb_mix;
            d.t[2] = layer_input;
            d.t[3] = mixes;
            d.t[4] = residual;
            d.t[5] = scale;
            d.t[6] = base;
            d.i[0] = rows;
            d.i[1] = 4;
            d.i[2] = c.hidden;
            d.i[3] = 20;
            d.f[0] = c.eps;
            d.f[1] = 1e-6;
            // PLOW_GLM_HC_NORM_FOLD: the layer input's RmsNorm (eps = f0) runs in this packet.
            if let Some((out, gamma)) = norm_fold {
                d.i[4] = 1;
                d.i[5] = out;
                d.t[7] = gamma;
            }
        },
    )
}

/// `raw` is the block output: the TP-summed `n.attn`, or under the band seam this rank's band
/// of the reduce-scattered partial (the caller passes the band view).
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_glm53_hc_post(
    b: &mut Builder,
    c: &GlmCfg,
    s: &Glm53State,
    out: u32,
    raw: u32,
    residual: u32,
    rows: u32,
    dep: u32,
    band: Option<&Glm53Band>,
) -> u32 {
    let (out, residual, post_mix, comb_mix, rows) = match band {
        Some(v) => (
            v.res(s, out),
            v.res(s, residual),
            v.post_mix,
            v.comb_mix,
            v.rows,
        ),
        None => (out, residual, s.post_mix, s.comb_mix, rows),
    };
    b.emit(
        DevOp::HyperConnPost,
        (0..rows.min(b.n_cu())).collect(),
        &[dep],
        |d| {
            d.t[0] = out;
            d.t[1] = raw;
            d.t[2] = residual;
            d.t[3] = post_mix;
            d.t[4] = comb_mix;
            d.i[0] = rows;
            d.i[1] = 4;
            d.i[2] = c.hidden;
        },
    )
}

/// PLOW_GLM_XR_HCPOST: fold the HyperConnPost of a batched decode block into the one-shot
/// XReduce `dep` that wrote its `raw` input (t2..t5 = the post's operands, j0 = hidden).
/// Only a plain gate one-shot qualifies (no gather, no combine fold, `rows > 1` so the message
/// outgrows the tagged slot, `rows * hidden` elements). Returns the XReduce, now the post's completion.
#[allow(clippy::too_many_arguments)]
pub(super) fn glm53_xr_hcpost(
    b: &mut Builder,
    c: &GlmCfg,
    s: &Glm53State,
    out: u32,
    raw: u32,
    residual: u32,
    rows: u32,
    dep: u32,
) -> Option<u32> {
    let d = b.inst(dep);
    let fits = d.op == DevOp::XReduce as u16
        && d.t[0] == raw
        && d.t[1] == packet::TENSOR_NONE
        && d.t[2] == packet::TENSOR_NONE
        && d.i[5] == 0
        && d.i[7] == 0
        && d.j[0] == 0
        && d.i[0] == rows * c.hidden
        && rows > 1
        && c.hidden % 8 == 0;
    if !fits {
        return None;
    }
    b.patch(dep, |d| {
        d.t[2] = out;
        d.t[3] = residual;
        d.t[4] = s.post_mix;
        d.t[5] = s.comb_mix;
        d.j[0] = c.hidden;
    });
    Some(dep)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn emit_glm53_program(
    b: &mut Builder,
    c: &GlmCfg,
    n: &GlmTn,
    s: &Glm53State,
    ctx: u32,
    rows: u32,
    dbatch: u32,
    enc: MoeEnc,
    prefill: bool,
) {
    let all = b.all();
    let xr = xr_cus_capped(b.n_cu(), &all);
    let mut xgate = 0;
    // mHC sequence-parallel seam (prefill buckets of >= GLM_SP_MIN_ROWS rows under
    // PLOW_GLM_SEQ_PAR): see `Glm53Band`.
    let band = (prefill && glm_sp(c, n, b, rows)).then(|| Glm53Band::declare(b, c, n, s, rows));
    let bv = band.as_ref();
    let rows_b = bv.map_or(rows, |v| v.rows);
    let emb = b.emit(DevOp::Embed, all.clone(), &[], |d| {
        d.t[0] = n.x;
        d.t[1] = n.emb;
        d.t[2] = n.ids;
        d.i[0] = rows;
        d.i[1] = c.hidden;
        d.f[0] = 1.0;
    });
    let mut dep = b.emit(
        DevOp::HyperConnPost,
        (0..rows_b.min(b.n_cu())).collect(),
        &[emb],
        |d| {
            d.t[0] = bv.map_or(s.residual[0], |v| v.residual[0]);
            d.t[1] = bv.map_or(n.x, |v| v.x);
            d.i[0] = rows_b;
            d.i[1] = 4;
            d.i[2] = c.hidden;
            d.i[3] = 1;
        },
    );
    let mut ri = 0usize;
    let kc = crate::kda::KdaCfg {
        hidden: c.hidden,
        heads: 64 / c.tp,
        head_dim: 128,
        conv_w: 4,
        gate_lower_bound: Some(-5.0),
        eps: c.eps,
        bv: if c.tp >= 8 { 8 } else { 16 },
        full_rank_gate: false,
    };
    // PLOW_GLM_HC_NORM_FOLD (decode): fold the RmsNorm after a KDA layer's and every FFN's
    // HyperConnPre into that packet. Bit-identical only where the RmsNorm packet would run each
    // row on the workgroup HyperConnPre gives it (row r on workgroup r, no wave-per-row arm).
    let hc_fold = !prefill
        && bv.is_none()
        && emit_config::active().glm_hc_norm_fold
        && rows <= b.n_cu()
        && pf_wide_cus(b.n_cu(), rows).len() as u32 == rows
        && crate::k3::norm_cus(&all, rows).len() as u32 >= rows;
    // PLOW_GLM_HC_POST_FOLD (decode, rows * 24 mixes <= workgroups): every HyperConnPost that a
    // HyperConnPre follows runs inside that pre's GemvF32 (d_gemv_f32_wg_hcpost). Bit-identical.
    let post_fold_on = !prefill
        && bv.is_none()
        && emit_config::active().glm_hc_post_fold
        && (rows * 24 <= b.n_cu()
            || (rows > 1
                && emit_config::active().glm_hc_fuse_dec
                && c.hidden % 1024 == 0
                && rows.div_ceil(4) * 3 <= b.n_cu()));
    // PLOW_GLM53_PF_HC_AITER (prefill band seams): a block's HyperConnPost folds into the next
    // sublayer's mix and that sublayer's input norm into its pre (AITER's pair), then the
    // gather. Taken where the next input norm is a band norm + gather: FFN, MLA, and KDA under
    // PLOW_GLM53_SP_KDA_NORM.
    let pf_hc = prefill && bv.is_some() && emit_config::active().glm53_pf_hc_aiter;
    if pf_hc {
        assert!(c.hidden == 4096, "PLOW_GLM53_PF_HC_AITER needs hidden 4096");
    }
    let pf_in_fold =
        |l: usize| pf_hc && (c.is_softmax(l as u32) || emit_config::active().glm53_sp_kda_norm);
    let mut pending_post: Option<(u32, u32)> = None;
    let xr_hcpost = !prefill && bv.is_none() && c.tp > 1 && emit_config::active().glm_xr_hcpost;
    for l in 0..c.layers as usize {
        let residual = s.residual[ri];
        let next = s.residual[ri ^ 1];
        // A KDA layer reads the full layer input: its HyperConnPre writes the band into peer
        // slot 3 and the gather below assembles it. An MLA layer gathers its own input norm.
        // PLOW_GLM53_SP_KDA_NORM: a KDA layer norms its input on the band and gathers the normed
        // rows (glm_sp_norm_gather, as the MLA and FFN seams do); the mixer takes them prenormed.
        let sp_kda_norm =
            bv.is_some() && !c.is_softmax(l as u32) && emit_config::active().glm53_sp_kda_norm;
        let peer_input = bv.is_some() && !c.is_softmax(l as u32) && !sp_kda_norm;
        let kda_x = (hc_fold && !c.is_softmax(l as u32)).then(|| {
            b.tensor(
                &format!("act.glm53.{l}.x"),
                rows as u64 * c.hidden as u64 * 2,
            )
        });
        let mla_fold = hc_fold
            && rows > 1
            && c.is_softmax(l as u32)
            && emit_config::active().glm_hc_fold_mla
            && !(emit_config::active().glm_norm_q128 && emit_config::active().glm_qkva_w8a8);
        let pf_attn_fold = pf_in_fold(l) && pending_post.is_some();
        let kda_fold = kda_x
            .map(|x| (x, s.kda_w[l].as_ref().unwrap().ln_w))
            .or(mla_fold.then(|| (n.xn, n.lw[l].gin)))
            .or(bv.filter(|_| pf_attn_fold).map(|v| {
                let gamma = if c.is_softmax(l as u32) {
                    n.lw[l].gin
                } else {
                    s.kda_w[l].as_ref().unwrap().ln_w
                };
                (v.h2, gamma)
            }));
        let c_pre = emit_glm53_hc_pre(
            b,
            c,
            s,
            residual,
            false,
            l,
            rows,
            dep,
            bv,
            peer_input,
            kda_fold,
            pending_post.take(),
        );
        let c_attn = if c.is_softmax(l as u32) {
            if prefill {
                if pf_attn_fold {
                    let g = crate::emit_xall_gather(
                        b,
                        &mut xgate,
                        &xr,
                        &[c_pre],
                        &[(n.xn, rows * c.hidden, 3 * n.slot_b)],
                        c.tp,
                    );
                    MLA_PF_PRENORMED.with(|f| f.set(Some(g)));
                }
                emit_glm_mla_prefill(
                    b,
                    c,
                    n,
                    l,
                    ctx,
                    rows,
                    enc,
                    s.layer_input,
                    &[c_pre],
                    true,
                    &mut xgate,
                    &xr,
                    None,
                )
            } else {
                emit_glm_mla_ex(
                    b,
                    c,
                    n,
                    l,
                    ctx,
                    rows,
                    dbatch,
                    enc,
                    s.layer_input,
                    &[c_pre],
                    true,
                    &mut xgate,
                    &xr,
                    mla_fold,
                )
            }
        } else {
            let dst = if c.tp > 1 { n.og_tp } else { n.attn };
            let sp_x = sp_kda_norm.then(|| {
                b.tensor(
                    &format!("act.glm53.{l}.x"),
                    rows as u64 * c.hidden as u64 * 2,
                )
            });
            let c_in = if let Some(x) = sp_x.filter(|_| pf_attn_fold) {
                crate::emit_xall_gather(
                    b,
                    &mut xgate,
                    &xr,
                    &[c_pre],
                    &[(x, rows * c.hidden, 3 * n.slot_b)],
                    c.tp,
                )
            } else if let Some(x) = sp_x {
                glm_sp_norm_gather(
                    b,
                    n,
                    rows,
                    c.tp,
                    c.hidden,
                    c.eps,
                    x,
                    s.layer_input,
                    s.kda_w[l].as_ref().unwrap().ln_w,
                    &[c_pre],
                    &mut xgate,
                    &xr,
                )
            } else if bv.is_some() {
                crate::emit_xall_gather(
                    b,
                    &mut xgate,
                    &xr,
                    &[c_pre],
                    &[(s.layer_input, rows * c.hidden, 3 * n.slot_b)],
                    c.tp,
                )
            } else {
                c_pre
            };
            let (co, _) = crate::kda::emit_kda_mixer(
                b,
                &kc,
                s.kda_w[l].as_ref().unwrap(),
                s.kda_s[l].as_ref().unwrap(),
                &format!("act.glm53.{l}."),
                rows,
                sp_x.or(kda_x).unwrap_or(s.layer_input),
                Some(dst),
                b.n_cu(),
                kda_x.is_some() || sp_x.is_some(),
                &[c_in],
                !prefill && (rows > 1 || emit_config::active().decode_ladder_on()),
            );
            if bv.is_some() {
                crate::emit_xreduce_scatter(
                    b,
                    &mut xgate,
                    &xr,
                    &[co],
                    n.og_tp,
                    rows * c.hidden,
                    c.tp,
                    0,
                    None,
                    None,
                )
            } else if c.tp > 1 {
                emit_xreduce(
                    b,
                    &mut xgate,
                    !prefill,
                    &xr,
                    co,
                    n.attn,
                    rows * c.hidden,
                    c.tp,
                    0,
                )
            } else {
                co
            }
        };
        let raw = bv.map_or(n.attn, |v| v.og);
        let (c_post, attn_post) = if post_fold_on || pf_hc {
            (c_attn, Some((raw, residual)))
        } else if let Some(x) = xr_hcpost
            .then(|| glm53_xr_hcpost(b, c, s, next, raw, residual, rows, c_attn))
            .flatten()
        {
            (x, None)
        } else {
            (
                emit_glm53_hc_post(b, c, s, next, raw, residual, rows, c_attn, bv),
                None,
            )
        };
        ri ^= 1;
        let residual = s.residual[ri];
        let next = s.residual[ri ^ 1];
        let ffn_fold = hc_fold
            .then_some((n.xn2, n.lw[l].gpost))
            .or(bv.filter(|_| pf_hc).map(|v| (v.h2, n.lw[l].gpost)));
        let c_pre_ffn = emit_glm53_hc_pre(
            b, c, s, residual, true, l, rows, c_post, bv, false, ffn_fold, attn_post,
        );
        let c_norm = if hc_fold {
            c_pre_ffn
        } else if pf_hc {
            crate::emit_xall_gather(
                b,
                &mut xgate,
                &xr,
                &[c_pre_ffn],
                &[(n.xn2, rows * c.hidden, 3 * n.slot_b)],
                c.tp,
            )
        } else if bv.is_some() {
            glm_sp_norm_gather(
                b,
                n,
                rows,
                c.tp,
                c.hidden,
                c.eps,
                n.xn2,
                s.layer_input,
                n.lw[l].gpost,
                &[c_pre_ffn],
                &mut xgate,
                &xr,
            )
        } else {
            b.emit(
                DevOp::RmsNorm,
                pf_wide_cus(b.n_cu(), rows),
                &[c_pre_ffn],
                |d| {
                    d.t[0] = n.xn2;
                    d.t[1] = s.layer_input;
                    d.t[2] = n.lw[l].gpost;
                    d.i[0] = rows;
                    d.i[1] = c.hidden;
                    d.f[0] = c.eps;
                },
            )
        };
        let c_ffn = if c.is_dense(l as u32) && prefill && rows > 1 {
            emit_glm_dense_ffn_rows(
                b, c, n, l, rows, enc, n.xnext, c_norm, &mut xgate, &xr, true, true,
            )
        } else if c.is_dense(l as u32) {
            emit_glm_dense_ffn(
                b, c, n, l, rows, enc, n.xnext, c_norm, &mut xgate, &xr, true,
            )
        } else if prefill {
            // The wide, pick_tile-based prefill MoE body GLM-5.2's own emit_glm_block_prefill
            // uses — NOT emit_glm_moe_ffn, whose rows>1 arm is the batched-decode seam
            // (emit_glm_moe_ffn_rows) and cannot serve a real prefill bucket. See
            // emit_glm_moe_ffn_prefill's doc comment for why.
            emit_glm_moe_ffn_prefill(
                b,
                c,
                n,
                l,
                rows,
                enc,
                n.xnext,
                c_norm,
                &mut xgate,
                &xr,
                true,
                None,
                GLM_ROUTER_FLAGS,
            )
        } else {
            emit_glm_moe_ffn(
                b, c, n, l, rows, enc, n.xnext, c_norm, &mut xgate, &xr, true,
            )
        };
        let raw = bv.map_or(n.attn, |v| v.dg);
        if (post_fold_on && l + 1 < c.layers as usize)
            || (l + 1 < c.layers as usize && pf_in_fold(l + 1))
        {
            pending_post = Some((raw, residual));
            dep = c_ffn;
        } else if let Some(x) = xr_hcpost
            .then(|| glm53_xr_hcpost(b, c, s, next, raw, residual, rows, c_ffn))
            .flatten()
        {
            dep = x;
        } else {
            dep = emit_glm53_hc_post(b, c, s, next, raw, residual, rows, c_ffn, bv);
        }
        ri ^= 1;
    }
    // Under the band seam `n.x` is valid on this rank's band only; the tail's final norm
    // runs on the band and gathers.
    let contract = b.emit(
        DevOp::HyperConnPost,
        (0..rows_b.min(b.n_cu())).collect(),
        &[dep],
        |d| {
            d.t[0] = bv.map_or(n.x, |v| v.x);
            d.t[2] = bv.map_or(s.residual[ri], |v| v.res(s, s.residual[ri]));
            d.i[0] = rows_b;
            d.i[1] = 4;
            d.i[2] = c.hidden;
            d.i[3] = 2;
        },
    );
    if prefill && b.packed_prefill_segments() {
        emit_glm53_packed_tail(b, c, n, &[contract], rows, dbatch, &mut xgate);
    } else {
        emit_glm_tail(b, c, n, n.x, &[contract], rows, !prefill, &mut xgate, None);
    }
}

/// Packed-prefill tail: every span's last row samples. The host writes span `s`'s last packed
/// row to `in.pf_term[s]` (unused entries repeat a live row); `RowGather` compacts those normed
/// rows, the head runs as a tiled GEMM over them (prefill objects compile a one-row GEMV), and
/// the argmax writes `in.ids[s]` and logits row `s`. `terms` is the slot count (`dbatch`): a
/// launch's spans are distinct slots, decode rows riding as one-row spans included, so it never
/// carries more, and `act.logits` / `in.ids` already have that many rows.
pub(super) fn emit_glm53_packed_tail(
    b: &mut Builder,
    c: &GlmCfg,
    n: &GlmTn,
    dep: &[u32],
    rows: u32,
    terms: u32,
    xgate: &mut u32,
) {
    let all = b.all();
    let s = terms.min(rows);
    let vocab_l = glm_vocab_l(c);
    let term = b.tensor("in.pf_term", u64::from(terms) * 4);
    let xs = b.tensor("act.pf_term_x", u64::from(terms) * u64::from(c.hidden) * 2);
    // Sequence-parallel seams: `n.x` is valid on this rank's band only.
    let c_f = if glm_sp(c, n, b, rows) {
        let xr = xr_cus_capped(b.n_cu(), &all);
        glm_sp_norm_gather(
            b, n, rows, c.tp, c.hidden, c.eps, n.xn, n.x, n.fin, dep, xgate, &xr,
        )
    } else {
        b.emit(DevOp::RmsNorm, pf_wide_cus(b.n_cu(), rows), dep, |d| {
            d.t[0] = n.xn;
            d.t[1] = n.x;
            d.t[2] = n.fin;
            d.i[0] = rows;
            d.i[1] = c.hidden;
            d.f[0] = c.eps;
        })
    };
    let c_g = b.emit(DevOp::RowGather, all.clone(), &[c_f], |d| {
        d.t[0] = xs;
        d.t[1] = n.xn;
        d.t[2] = term;
        d.i[0] = s;
        d.i[1] = c.hidden;
        d.i[2] = rows;
    });
    let op = pick_tile(
        s,
        vocab_l,
        c.hidden,
        b.n_cu(),
        kernelcaps::QuantScheme::None,
    );
    let c_lm = b.emit(op, all, &[c_g], |d| {
        d.t[0] = n.logits;
        d.t[1] = xs;
        d.t[2] = n.head;
        d.i[0] = s;
        d.i[1] = vocab_l;
        d.i[2] = c.hidden;
    });
    let c_am = b.emit(DevOp::Argmax, (0..AMAX_BLOCKS).collect(), &[c_lm], |d| {
        d.t[0] = n.amax;
        d.t[1] = n.logits;
        d.i[0] = vocab_l;
        d.i[1] = s;
    });
    if glm_shard_head(c) {
        let value_lines = packet::devbuild::xargmax_value_lines(s)
            .expect("packed tail sample count fits XARGMAX_FIN");
        let gate = *xgate;
        *xgate = xgate
            .checked_add(1 + value_lines)
            .expect("XArgmaxFin counter id overflow");
        b.emit(DevOp::XArgmaxFin, vec![0u32], &[c_am], |d| {
            d.t[0] = n.ids;
            d.t[1] = n.amax;
            d.i[0] = AMAX_BLOCKS;
            d.i[1] = s;
            d.i[2] = vocab_l;
            d.i[3] = gate;
            d.i[4] = gate + 1;
        });
    } else {
        b.emit(DevOp::ArgmaxFin, vec![0u32], &[c_am], |d| {
            d.t[0] = n.ids;
            d.t[1] = n.amax;
            d.i[0] = AMAX_BLOCKS;
            d.i[1] = s;
        });
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn glm53_emit_full(
    dir: &Path,
    ctx: u32,
    out: &str,
    n_cu: u32,
    tp: u32,
    rope_gen: bool,
    target: &str,
    verify: Option<&crate::VerifyHook>,
    l2_layout: Option<packet::devbuild::L2Layout>,
) {
    let mut c = cfg_glm(dir);
    c.tp = tp;
    assert_eq!(
        c.layers, 45,
        "GLM5-Next serving tower must contain 45 layers"
    );
    assert_eq!(c.hidden, 4096);
    assert_eq!(64 % tp, 0, "tp must divide the 64 KDA/MLA heads");
    let (_full, cap, _single) = emit_config::active().layer_cfg();
    c.layers = cap.unwrap_or(c.layers).min(c.layers);
    let enc = mla_moe_enc_env(dir);
    let (pf, scope) = glm_prefill_buckets_env(ctx);
    assert!(
        pf.is_empty() || scope == PrefillScope::Full,
        "GLM-5.3 requires full prefill buckets"
    );
    let max_rows = pf.iter().copied().max().unwrap_or(1);
    let dbatch = emit_config::active()
        .decode_rungs()
        .last()
        .copied()
        .unwrap_or(1);
    let layers: Vec<u32> = (0..c.layers).collect();
    let mut tb = Builder::new(n_cu);
    let n =
        declare_glm_rows_batched_for_prefill(&mut tb, &c, ctx, &layers, max_rows, dbatch, enc, &pf);
    let s = declare_glm53(&mut tb, &c, max_rows, dbatch, n.pos);
    let mut tensors = tb.tensors();
    let gen = tb.gen_tensors();
    let mut progs = Vec::new();
    let mut prog_t = Vec::new();
    // Every per-layer mixer call (`emit_kda_mixer_ex`) declares its OWN fresh scratch tensors
    // (`x`, `q_raw`/`k_raw`/`v_raw`, ...) on `b`, not on `tb` above — `tensor_dedup` + re-threading
    // `tensors` from each finished program (not the pre-emission `tb` snapshot) is required so the
    // blob's tensor table actually contains them, matching `k3_build_model`'s identical pattern
    // (`kimi_k3.rs`) for the same `emit_kda_mixer_ex` scratch. Without this, ops referencing those
    // handles point past the end of the serialized tensor table -> a null device address at load.
    let gfx950 = crate::emit_is_amd() && crate::amd_target::active().1 == hwspec::IsaLevel::Gfx950;
    let ec = emit_config::active();
    // Prefill placement stays opt-in here (`PLOW_L2_PLACE_PREFILL` set explicitly), like
    // the dense-GQA AMD path in `lib.rs`; the value comes from EmitConfig.
    let l2_pf = l2_layout
        .filter(|_| ec.l2_place_prefill && std::env::var_os("PLOW_L2_PLACE_PREFILL").is_some());
    for &rows in &pf {
        let mut b = Builder::new(n_cu);
        b.set_tensor_dedup(true);
        b.adopt_tensors(tensors.clone());
        // Placement keeps the ordered (raw/lean) segments only under deny_uniseg.
        b.set_l2_placement(l2_pf);
        if l2_pf.is_some() {
            b.deny_uniseg();
        }
        // The exact BT64/D128 KDA chunk objects K3 ships (bit-identical to the interpreter arms).
        b.set_kda_intra_wave_items_segments(gfx950 && ec.kda_intra_wave_items);
        b.set_lean_kda_key_factor_segments(gfx950 && ec.kda_key_factor);
        b.set_kda_carry_regstate_segments(gfx950 && ec.kda_chunk_qpre && ec.kda_carry_regstate);
        b.set_kda_wu_lean_segments(
            gfx950 && ec.kda_chunk_qpre && (ec.kda_wu_lean || ec.kda_carry_keyfeed),
        );
        b.set_kda_carry_keyfeed_segments(ec.kda_carry_keyfeed);
        b.set_lean_moe_fp8_segments(
            gfx950 && ec.moe_fp8_pf_lean && rows as u64 >= u64::from(ec.moe_fp8_pf_min_rows),
        );
        emit_glm53_program(&mut b, &c, &n, &s, ctx, rows, dbatch, enc, true);
        let prog = b.finish();
        tensors = prog.tensors.clone();
        progs.push(prog);
        prog_t.push(rows);
    }
    // PACKED-PREFILL SIBLINGS (`PLOW_EMIT_PACKED_PREFILL=1`, as GLM-5.2 and K3 emit them): the
    // same buckets with the family segment split, so several prompts' chunks share one launch
    // (per-span KDA/MLA arms on the packed family objects) and every span's last row samples.
    // The lean KDA chunk objects are single-sequence, so they are asked for only under
    // PLOW_GLM53_PACKED_LEAN_KDA, which the runtime runs once per span; the mHC seq-par
    // seams stay on (`glm_sp`). Unset ⇒ byte-identical blob.
    if crate::emit_is_amd() && ec.packed_prefill_on() {
        for &rows in &pf {
            let mut b = Builder::new(n_cu);
            b.set_tensor_dedup(true);
            b.adopt_tensors(tensors.clone());
            b.set_packed_prefill_segments(true);
            b.set_l2_placement(l2_pf);
            if l2_pf.is_some() {
                b.deny_uniseg();
            }
            b.set_lean_moe_fp8_segments(
                gfx950
                    && ec.moe_fp8_pf_packed
                    && ec.moe_fp8_pf_lean
                    && rows as u64 >= u64::from(ec.moe_fp8_pf_min_rows),
            );
            if ec.glm53_packed_lean_kda {
                b.set_kda_intra_wave_items_segments(gfx950 && ec.kda_intra_wave_items);
                b.set_lean_kda_key_factor_segments(gfx950 && ec.kda_key_factor);
                b.set_kda_carry_regstate_segments(
                    gfx950 && ec.kda_chunk_qpre && ec.kda_carry_regstate,
                );
                b.set_kda_wu_lean_segments(
                    gfx950 && ec.kda_chunk_qpre && (ec.kda_wu_lean || ec.kda_carry_keyfeed),
                );
                b.set_kda_carry_keyfeed_segments(ec.kda_carry_keyfeed);
            }
            emit_glm53_program(&mut b, &c, &n, &s, ctx, rows, dbatch, enc, true);
            let prog = b.finish();
            tensors = prog.tensors.clone();
            progs.push(prog);
            prog_t.push(packet::devbuild::packed_prefill_program_t(rows));
        }
    }
    // PLOW_GLM_DSA_PF_A2A: the 8192 rung's sparse row-split sibling (the runtime picks it per
    // full chunk past the threshold; the ordinary 8192 program stays dense).
    if crate::emit_is_amd() && ec.glm_dsa_pf_a2a && tp > 1 && pf.contains(&8192) {
        let rows = 8192;
        let mut b = Builder::new(n_cu);
        b.set_tensor_dedup(true);
        b.adopt_tensors(tensors.clone());
        b.set_l2_placement(l2_pf);
        if l2_pf.is_some() {
            b.deny_uniseg();
        }
        b.set_rowsplit_arm(Some(packet::devbuild::RowSplitArm::AllToAll));
        b.set_kda_intra_wave_items_segments(gfx950 && ec.kda_intra_wave_items);
        b.set_lean_kda_key_factor_segments(gfx950 && ec.kda_key_factor);
        b.set_kda_carry_regstate_segments(gfx950 && ec.kda_chunk_qpre && ec.kda_carry_regstate);
        b.set_kda_wu_lean_segments(
            gfx950 && ec.kda_chunk_qpre && (ec.kda_wu_lean || ec.kda_carry_keyfeed),
        );
        b.set_kda_carry_keyfeed_segments(ec.kda_carry_keyfeed);
        b.set_lean_moe_fp8_segments(
            gfx950 && ec.moe_fp8_pf_lean && rows as u64 >= u64::from(ec.moe_fp8_pf_min_rows),
        );
        emit_glm53_program(&mut b, &c, &n, &s, ctx, rows, dbatch, enc, true);
        let prog = b.finish();
        tensors = prog.tensors.clone();
        progs.push(prog);
        prog_t.push(packet::devbuild::rowsplit_prefill_program_t(rows));
    }
    // PLOW_GLM_DECODE_DENSE_EXACT: a dense twin per rung (head-packed dense flash, the indexer
    // only maintains the pool cache), served by PLOW_AMD_DECODE_DENSE_EXACT on short-context steps.
    let rungs = emit_config::active().decode_rungs();
    let twins = ec.glm_decode_dense_exact && c.dsa(ctx);
    for (rows, dense) in rungs
        .iter()
        .filter(|_| twins)
        .map(|&r| (r, true))
        .chain(rungs.iter().map(|&r| (r, false)))
    {
        let _dense_exact = dense.then(DenseExactEmit::set);
        let mut b = Builder::new(n_cu);
        b.set_tensor_dedup(true);
        b.adopt_tensors(tensors.clone());
        if rows > 1 && rows <= ec.glm_dec_splitk_max_rows.unwrap_or(u32::MAX) {
            b.set_gemm_small_splitk(ec.glm_dec_splitk.unwrap_or(0));
            b.set_gemm_small_splitk_2p(ec.glm_dec_splitk_2p);
        }
        b.set_gemm_small_group_s(ec.glm_kda_proj_group_s.unwrap_or(0));
        b.set_decode_mla_segments(if dense || !c.dsa(ctx) {
            ec.glm53_mla_hpack_rows
                .is_some_and(|min| rows >= min.max(2))
        } else {
            ec.glm53_mla_hpack_gather.is_some_and(|min| rows >= min)
        });
        b.set_decode_mla_kvw_segments(ec.glm53_mla_seg_kvw);
        b.set_l2_placement(l2_layout);
        if l2_layout.is_some() {
            b.deny_uniseg();
        }
        emit_glm53_program(&mut b, &c, &n, &s, ctx, rows, dbatch, enc, false);
        let prog = b.finish();
        tensors = prog.tensors.clone();
        progs.push(prog);
        prog_t.push(if dense {
            packet::devbuild::dense_exact_program_t(rows)
        } else {
            rows
        });
    }
    let mut m = Model {
        n_cu,
        target: 0,
        tensors,
        progs,
        kv_row_insts: Vec::new(),
        prog_t,
        gen,
    };
    if !rope_gen {
        m.bake_gen();
    }
    let lean = crate::apply_verify_gate(&m, verify);
    std::fs::write(out, m.to_blob_v6(&[crate::serve_section::section_for(dir)])).unwrap();
    eprintln!("glm53-FULL: 45 layers (34 KDA + 11 sparse MLA), ctx={ctx}, tp={tp} -> {out}");
    write_mla_manifest(&m, out, target, enc, c.quark_mixed, &lean);
}
