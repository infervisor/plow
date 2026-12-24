//! Backend-neutral typed Packet ABI specification parsers for counter-free dense Talker and
//! Depth/code-predictor graph routes (shared across CUDA/PDL and future AMD HIP/AQL runners).
//!
//! Zero GPU-backend types: operates purely on [`DevBlob`], [`DevInst64`] typed overlays
//! (`packet::inst_views`), [`Manifest`], and a slice of device base addresses (`&[u64]`).

use packet::dev::{DevInst64, DevOp, TENSOR_NONE};
use packet::inst_views::DepthAttnFoldDesc;
use plow_asset::fish_depth::{Manifest, Sampler};

use crate::asset::devblob::DevBlob;

const TENSOR_NONE16: u16 = TENSOR_NONE as u16;

/// Supported graph-capture batch rungs (aligned to `PLOW_DECODE_BATCH_LADDER` up to 256).
pub(crate) const BUCKETS: &[u32] = &[
    1, 2, 3, 4, 6, 8, 12, 16, 20, 24, 32, 40, 48, 64, 96, 128, 160, 192, 224, 256,
];

/// Smallest bucket `>= m`, or `None` if `m == 0` or `m` exceeds [`BUCKETS`].
#[inline]
pub(crate) fn bucket_for(m: u32) -> Option<u32> {
    if m == 0 {
        return None;
    }
    BUCKETS.iter().copied().find(|&b| b >= m)
}

/// Largest bucket `<= cap` (0 when `cap == 0`).
#[inline]
pub(crate) fn max_bucket_for(cap: u32) -> u32 {
    BUCKETS
        .iter()
        .copied()
        .filter(|&b| b <= cap)
        .last()
        .unwrap_or(0)
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct EmbedSpec {
    pub table: u64,
    pub cb: u64,
    pub codes: u64,
    pub nw: u64,
    pub vocab: u32,
    pub k: u32,
    pub cb_size: u32,
    pub frame_lo: u32,
    pub frame_rows: u32,
    pub mode: u32,
    pub div: f32,
    pub eps: f32,
    pub tok_scale: f32,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct TalkerLayer {
    pub fp8: bool,
    pub in_ln: u64,
    pub wq: u64,
    pub wk: u64,
    pub wv: u64,
    pub sq: u64,
    pub sk: u64,
    pub sv: u64,
    pub qn: u64,
    pub kn: u64,
    pub cos_tab: u64,
    pub sin_tab: u64,
    pub kc: u64,
    pub vc: u64,
    pub kv_stride: u32,
    pub kv_mask: u32,
    pub window: u32,
    pub attn_scale: f32,
    pub qk_eps: f32,
    pub wo: u64,
    pub so: u64,
    pub bo: u64,
    pub post_ln: u64,
    pub wgate: u64,
    pub wup: u64,
    pub sg: u64,
    pub su: u64,
    pub wdown: u64,
    pub sd: u64,
    pub bd: u64,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct TalkerHead {
    pub out: u64,
    pub w: u64,
    pub scale: u64,
    pub bias: u64,
    pub n: u32,
}

#[derive(Debug)]
pub(crate) struct TalkerSpec {
    pub hidden: u32,
    pub inter: u32,
    pub qd: u32,
    pub kd: u32,
    pub vd: u32,
    pub q_heads: u32,
    pub kv_heads: u32,
    pub eps: f32,
    pub embed: EmbedSpec,
    pub layers: Vec<TalkerLayer>,
    pub final_norm: u64,
    pub lm_head: Option<TalkerHead>,
    pub x: u64,
    pub hn: u64,
    pub qg: u64,
    pub kg: u64,
    pub vg: u64,
    pub at: u64,
    pub og: u64,
    pub fu: u64,
    pub dg: u64,
    pub max_compact_rows: u32,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct DepthLayer {
    pub fp8: bool,
    pub in_ln: u64,
    pub wq: u64,
    pub wk: u64,
    pub wv: u64,
    pub sq: u64,
    pub sk: u64,
    pub sv: u64,
    pub qn: u64,
    pub kn: u64,
    pub kc: u64,
    pub vc: u64,
    pub wo: u64,
    pub so: u64,
    pub post_ln: u64,
    pub wgate: u64,
    pub wup: u64,
    pub sg: u64,
    pub su: u64,
    pub wdown: u64,
    pub sd: u64,
}

#[derive(Debug)]
pub(crate) enum SamplerSpec {
    Breeze {
        head_cb0: u64,
        blogits: u64,
        dlogits: u64,
        heads: Vec<u64>,
        force: u64,
        ctl: u64,
        bitmap_words: u32,
        min_frames: u32,
        bf16_logits: u32,
        cb_size: u32,
    },
    Fish {
        backbone_logits: u64,
        depth_logits: u64,
        depth_head: u64,
        top_k: u64,
        step: u64,
        ras_window: u32,
        ras_limit: u32,
    },
}

#[derive(Debug)]
pub(crate) struct DepthSpec {
    pub hidden_c: u32,
    pub hidden_d: u32,
    pub inter: u32,
    pub qd: u32,
    pub kd: u32,
    pub vd: u32,
    pub q_heads: u32,
    pub kv_heads: u32,
    pub positions: u32,
    pub codebooks: u32,
    pub cb0_vocab: u32,
    pub depth_vocab: u32,
    pub max_hn_rows: u32,
    pub max_compact_rows: u32,
    pub eps: f32,
    pub pair_cfg: bool,
    pub embed_tab: u64,
    pub embed_rows: u32,
    pub proj_w: u64,
    pub proj_b: u64,
    pub cos_tab: u64,
    pub sin_tab: u64,
    pub final_norm: u64,
    pub layers: Vec<DepthLayer>,
    pub hn: u64,
    pub xin: u64,
    pub x: u64,
    pub xn: u64,
    pub qg: u64,
    pub kg: u64,
    pub vg: u64,
    pub at: u64,
    pub og: u64,
    pub fu: u64,
    pub dg: u64,
    pub out_codes: u64,
    pub params: u64,
    pub seed: u64,
    pub history: u64,
    pub hrow: u64,
    pub sampler: SamplerSpec,
}

/// Extract a uniform dense BF16/W8A16 talker decode specification strictly from `model.pkt`
/// typed instructions. Returns `None` (fail closed to interpreter) on any unsupported op, hybrid
/// layer, or scratch capacity violation.
pub(crate) fn parse_talker_spec(
    bases: &[u64],
    lens: &[u64],
    blob: &DevBlob,
    insts: &[DevInst64],
    batch: usize,
) -> Option<TalkerSpec> {
    let ptr = |h: u16| -> Option<u64> {
        if h == TENSOR_NONE16 {
            Some(0)
        } else {
            bases.get(usize::from(h)).copied()
        }
    };
    let req_ptr = |h: u16| -> Option<u64> {
        if h == TENSOR_NONE16 {
            None
        } else {
            bases.get(usize::from(h)).copied()
        }
    };

    if insts.len() < 12 {
        return None;
    }

    // 1. Entry embed: EmbedFrameBf16 or plain Embed
    let (x_h, hidden, embed) = if let Some(ef) = insts[0].as_embed_frame_bf16() {
        if ef.k > 64 {
            return None;
        }
        let nw = if (ef.mode & 2) != 0 {
            req_ptr(ef.nw)?
        } else {
            0
        };
        (
            ef.out,
            ef.width,
            EmbedSpec {
                table: req_ptr(ef.table)?,
                cb: req_ptr(ef.cb)?,
                codes: req_ptr(ef.codes)?,
                nw,
                vocab: ef.vocab,
                k: ef.k,
                cb_size: ef.cb_size,
                frame_lo: ef.frame_lo,
                frame_rows: ef.frame_rows,
                mode: ef.mode,
                div: f32::from_bits(ef.div_bits),
                eps: f32::from_bits(ef.eps_bits),
                tok_scale: 1.0,
            },
        )
    } else if let Some(em) = insts[0].as_embed() {
        let vocab =
            (blob.tensors.get(usize::from(em.table))?.bytes / (u64::from(em.hidden) * 2)) as u32;
        let scale = f32::from_bits(em.scale_bits);
        (
            em.out,
            em.hidden,
            EmbedSpec {
                table: req_ptr(em.table)?,
                cb: 0,
                codes: 0,
                nw: 0,
                vocab,
                k: 0,
                cb_size: 0,
                frame_lo: 0,
                frame_rows: 0,
                mode: 0,
                div: 1.0,
                eps: 0.0,
                tok_scale: if scale == 0.0 { 1.0 } else { scale },
            },
        )
    } else {
        return None;
    };

    // 2. Initial RmsNorm
    let rn0 = insts[1].as_rms_norm()?;
    if rn0.x != x_h || rn0.feat != hidden || rn0.flags != 0 || rn0.norm_offset != 0 {
        return None;
    }
    let hn_h = rn0.out;
    let x = req_ptr(x_h)?;
    let hn = req_ptr(hn_h)?;
    let eps = f32::from_bits(rn0.eps_bits);
    let mut cur_in_ln = req_ptr(rn0.gamma)?;
    let mut final_norm = 0u64;

    // 3. Parse uniform dense BF16/W8A16 transformer layers
    let mut layers = Vec::new();
    let mut qg_h = TENSOR_NONE16;
    let mut kg_h = TENSOR_NONE16;
    let mut vg_h = TENSOR_NONE16;
    let mut at_h = TENSOR_NONE16;
    let mut og_h = TENSOR_NONE16;
    let mut fu_h = TENSOR_NONE16;
    let mut dg_h = TENSOR_NONE16;
    let mut qg = 0u64;
    let mut kg = 0u64;
    let mut vg = 0u64;
    let mut at = 0u64;
    let mut og = 0u64;
    let mut fu = 0u64;
    let mut dg = 0u64;
    let mut qd = 0u32;
    let mut kd = 0u32;
    let mut vd = 0u32;
    let mut q_heads = 0u32;
    let mut kv_heads = 0u32;
    let mut inter = 0u32;

    let mut pc = 2usize;
    let mut kv_ok = true;
    while pc < insts.len() {
        let (fp8, l_qg_h, l_kg_h, l_vg_h, l_qd, l_kd, l_vd, wq, wk, wv, sq, sk, sv) =
            if let Some(qkv) = insts[pc].as_gemv_qkv() {
                if qkv.x != hn_h || qkv.k != hidden {
                    return None;
                }
                pc += 1;
                (
                    false,
                    qkv.qg,
                    qkv.kg,
                    qkv.vg,
                    qkv.qd,
                    qkv.kd,
                    qkv.vd,
                    req_ptr(qkv.wq)?,
                    req_ptr(qkv.wk)?,
                    req_ptr(qkv.wv)?,
                    0,
                    0,
                    0,
                )
            } else if let Some(qkv) = insts[pc].as_gemv_qkv_fp8() {
                if qkv.x != hn_h || qkv.k != hidden {
                    return None;
                }
                let (sq_h, sk_h, sv_h) = qkv.fp8_scale_handles()?;
                let sq = req_ptr(sq_h)?;
                let sk = req_ptr(sk_h)?;
                let sv = req_ptr(sv_h)?;
                pc += 1;
                (
                    true,
                    qkv.qg,
                    qkv.kg,
                    qkv.vg,
                    qkv.qd,
                    qkv.kd,
                    qkv.vd,
                    req_ptr(qkv.wq)?,
                    req_ptr(qkv.wk)?,
                    req_ptr(qkv.wv)?,
                    sq,
                    sk,
                    sv,
                )
            } else if let (Some(iq), Some(ik), Some(iv)) = (
                insts[pc].as_gemv_fp8(),
                insts.get(pc + 1).and_then(DevInst64::as_gemv_fp8),
                insts.get(pc + 2).and_then(DevInst64::as_gemv_fp8),
            ) {
                if iq.x != hn_h
                    || ik.x != hn_h
                    || iv.x != hn_h
                    || iq.k != hidden
                    || ik.k != hidden
                    || iv.k != hidden
                {
                    return None;
                }
                pc += 3;
                (
                    true,
                    iq.out,
                    ik.out,
                    iv.out,
                    iq.n,
                    ik.n,
                    iv.n,
                    req_ptr(iq.w_fp8)?,
                    req_ptr(ik.w_fp8)?,
                    req_ptr(iv.w_fp8)?,
                    req_ptr(iq.w_scale)?,
                    req_ptr(ik.w_scale)?,
                    req_ptr(iv.w_scale)?,
                )
            } else {
                break;
            };
        if layers.is_empty() {
            qg_h = l_qg_h;
            kg_h = l_kg_h;
            vg_h = l_vg_h;
            qg = req_ptr(l_qg_h)?;
            kg = req_ptr(l_kg_h)?;
            vg = req_ptr(l_vg_h)?;
            qd = l_qd;
            kd = l_kd;
            vd = l_vd;
        } else if l_qg_h != qg_h
            || l_kg_h != kg_h
            || l_vg_h != vg_h
            || l_qd != qd
            || l_kd != kd
            || l_vd != vd
        {
            return None;
        }

        let h_q = insts.get(pc)?.as_head_norm_rope()?;
        let h_k = insts.get(pc + 1)?.as_head_norm_rope()?;
        let h_v = insts.get(pc + 2)?.as_head_norm_rope()?;
        let fa = insts.get(pc + 3)?.as_flash_decode()?;
        if h_q.op != DevOp::HeadNormRope as u16
            || h_k.op != DevOp::HeadNormRope as u16
            || h_v.op != DevOp::HeadNormRope as u16
            || fa.op != DevOp::FlashDecode as u16
        {
            return None;
        }
        if fa.hd != 128
            || fa.v_scale != TENSOR_NONE16
            || h_q.hd != 128
            || h_k.hd != 128
            || h_v.hd != 128
            || h_q.x != qg_h
            || h_k.x != kg_h
            || h_v.x != vg_h
            || h_q.out != fa.q
            || h_k.out != fa.k
            || h_v.out != fa.v
            || h_k.out_stride != fa.kv_stride
            || h_k.eps_bits != h_q.eps_bits
            || h_q.pair_mode != 0
            || h_k.pair_mode != 0
            || (h_q.flags & !1) != 0
            || (h_k.flags & !1) != 0
            || (h_v.flags & 1) == 0
            || h_q.cos != h_k.cos
            || h_q.sin != h_k.sin
        {
            return None;
        }
        let qn = if (h_q.flags & 1) != 0 {
            0
        } else {
            ptr(h_q.gamma)?
        };
        let kn = if (h_k.flags & 1) != 0 {
            0
        } else {
            ptr(h_k.gamma)?
        };
        let cos_tab = req_ptr(h_q.cos)?;
        let sin_tab = req_ptr(h_q.sin)?;
        let kc = req_ptr(fa.k)?;
        let vc = req_ptr(fa.v)?;
        if layers.is_empty() {
            q_heads = fa.n_head;
            kv_heads = fa.n_kv_head;
        } else if fa.n_head != q_heads || fa.n_kv_head != kv_heads {
            return None;
        }
        let kv_stride = fa.kv_stride;
        let kv_mask = h_k.kv_mask;
        let window = fa.window;
        let attn_scale = f32::from_bits(fa.scale_bits);
        let qk_eps = f32::from_bits(h_q.eps_bits);
        let kv_need = (batch as u64)
            .checked_mul(u64::from(kv_heads))?
            .checked_mul(u64::from(kv_stride))?
            .checked_mul(128 * 2)?;
        if lens.get(usize::from(fa.k)).copied().unwrap_or(0) < kv_need
            || lens.get(usize::from(fa.v)).copied().unwrap_or(0) < kv_need
        {
            kv_ok = false;
        }
        pc += 4;
        let expected_at_h = if let Some(mg) = insts.get(pc).and_then(DevInst64::as_flash_merge) {
            pc += 1;
            mg.out
        } else {
            fa.fold_out_handle()
        };

        let o_op = insts.get(pc)?;
        let (o_a_h, o_c_h, o_a, o_c, wo, so, bo) = if let Some(g) = (o_op.op == DevOp::Gemv as u16)
            .then(|| o_op.as_gemm())
            .flatten()
        {
            if fp8 || g.n != hidden || g.k != qd {
                return None;
            }
            (
                g.a,
                g.c,
                req_ptr(g.a)?,
                req_ptr(g.c)?,
                req_ptr(g.b)?,
                0u64,
                ptr(g.bias)?,
            )
        } else if let Some(g) = o_op.as_gemv_fp8() {
            if !fp8 || g.n != hidden || g.k != qd {
                return None;
            }
            (
                g.x,
                g.out,
                req_ptr(g.x)?,
                req_ptr(g.out)?,
                req_ptr(g.w_fp8)?,
                req_ptr(g.w_scale)?,
                ptr(g.bias)?,
            )
        } else {
            return None;
        };
        if o_a_h != expected_at_h {
            return None;
        }
        let r1 = insts.get(pc + 1)?.as_add_norm()?;
        let glu_op = insts.get(pc + 2)?;
        let glu_fp8 = glu_op.op == DevOp::GemvGluFp8 as u16;
        if (glu_op.op != DevOp::GemvGlu as u16 && !glu_fp8) || glu_fp8 != fp8 {
            return None;
        }
        let glu = glu_op.as_gemv_glu()?;
        if glu.act != 1
            || glu.x != hn_h
            || glu.k != hidden
            || glu.t6 != TENSOR_NONE16
            || glu.t7 != TENSOR_NONE16
        {
            return None;
        }
        let dn_op = insts.get(pc + 3)?;
        let (dn_a_h, dn_c_h, dn_c, wdown, sd, bd) = if let Some(g) = (dn_op.op
            == DevOp::Gemv as u16)
            .then(|| dn_op.as_gemm())
            .flatten()
        {
            if fp8 || g.n != hidden || g.k != glu.inter {
                return None;
            }
            (g.a, g.c, req_ptr(g.c)?, req_ptr(g.b)?, 0u64, ptr(g.bias)?)
        } else if let Some(g) = dn_op.as_gemv_fp8() {
            if !fp8 || g.n != hidden || g.k != glu.inter {
                return None;
            }
            (
                g.x,
                g.out,
                req_ptr(g.out)?,
                req_ptr(g.w_fp8)?,
                req_ptr(g.w_scale)?,
                ptr(g.bias)?,
            )
        } else {
            return None;
        };
        let r2 = insts.get(pc + 4)?.as_add_norm()?;
        if dn_a_h != glu.fu
            || r1.out != hn_h
            || r1.resid != x_h
            || r1.a != x_h
            || r1.delta != o_c_h
            || r2.out != hn_h
            || r2.resid != x_h
            || r2.a != x_h
            || r2.delta != dn_c_h
            || r1.eps_bits != eps.to_bits()
            || r2.eps_bits != eps.to_bits()
        {
            return None;
        }

        if layers.is_empty() {
            at_h = o_a_h;
            og_h = o_c_h;
            fu_h = glu.fu;
            dg_h = dn_c_h;
            at = o_a;
            og = o_c;
            fu = req_ptr(glu.fu)?;
            inter = glu.inter;
            dg = dn_c;
        } else if o_a_h != at_h
            || o_c_h != og_h
            || glu.fu != fu_h
            || dn_c_h != dg_h
            || glu.inter != inter
        {
            return None;
        }
        let post_ln = req_ptr(r1.gamma)?;
        let wgate = req_ptr(glu.w_gate)?;
        let wup = req_ptr(glu.w_up)?;
        let sg = if fp8 { req_ptr(glu.g_scale)? } else { 0 };
        let su = if fp8 { req_ptr(glu.u_scale)? } else { 0 };
        let next_ln = req_ptr(r2.gamma)?;

        layers.push(TalkerLayer {
            fp8,
            in_ln: cur_in_ln,
            wq,
            wk,
            wv,
            sq,
            sk,
            sv,
            qn,
            kn,
            cos_tab,
            sin_tab,
            kc,
            vc,
            kv_stride,
            kv_mask,
            window,
            attn_scale,
            qk_eps,
            wo,
            so,
            bo,
            post_ln,
            wgate,
            wup,
            sg,
            su,
            wdown,
            sd,
            bd,
        });
        cur_in_ln = next_ln;
        final_norm = next_ln;
        pc += 5;
    }

    // Reject hybrid/non-uniform packets: instructions past the last dense layer must be decode-tail ops only.
    let mut head_cand: Option<(u16, TalkerHead)> = None;
    let mut head_valid = true;
    for tail in &insts[pc..] {
        let op = tail.op;
        if op == DevOp::Gemv as u16 {
            if let Some(g) = tail.as_gemm() {
                if g.a == hn_h && g.k == hidden && g.n > 0 && head_cand.is_none() {
                    if let (Some(out), Some(w), Some(bias)) =
                        (req_ptr(g.c), req_ptr(g.b), ptr(g.bias))
                    {
                        head_cand = Some((
                            g.c,
                            TalkerHead {
                                out,
                                w,
                                scale: 0,
                                bias,
                                n: g.n,
                            },
                        ));
                    } else {
                        head_valid = false;
                    }
                } else {
                    head_valid = false;
                }
            } else {
                head_valid = false;
            }
        } else if op == DevOp::GemvFp8 as u16 {
            if let Some(g) = tail.as_gemv_fp8() {
                if g.x == hn_h && g.k == hidden && g.n > 0 && head_cand.is_none() {
                    if let (Some(out), Some(w), Some(scale), Some(bias)) = (
                        req_ptr(g.out),
                        req_ptr(g.w_fp8),
                        req_ptr(g.w_scale),
                        ptr(g.bias),
                    ) {
                        head_cand = Some((
                            g.out,
                            TalkerHead {
                                out,
                                w,
                                scale,
                                bias,
                                n: g.n,
                            },
                        ));
                    } else {
                        head_valid = false;
                    }
                } else {
                    head_valid = false;
                }
            } else {
                head_valid = false;
            }
        } else if op == DevOp::SoftCap as u16
            || op == DevOp::GemvF32Out as u16
            || op == DevOp::GemvArgmax as u16
        {
            head_valid = false;
        } else if op != DevOp::Argmax as u16
            && op != DevOp::ArgmaxFin as u16
            && op != DevOp::Nop as u16
        {
            return None;
        }
    }

    let has_fp8 = layers.iter().any(|l| l.fp8);
    let q_per_kv = if kv_heads > 0 { q_heads / kv_heads } else { 0 };
    if layers.is_empty()
        || !kv_ok
        || kv_heads == 0
        || q_heads % kv_heads != 0
        || !matches!(q_per_kv, 1 | 2 | 4)
        || qd != q_heads * 128
        || kd != kv_heads * 128
        || vd != kv_heads * 128
        || (has_fp8 && (qd & 255) != 0)
        || hidden % 256 != 0
        || inter % 256 != 0
    {
        return None;
    }

    // Verify all compacted scratch buffers hold at least `max_compact_rows` rows (using runtime `lens`).
    let rows_cap = |h: u16, cols: u32| -> u32 {
        lens.get(usize::from(h))
            .map_or(0, |&len| (len / (u64::from(cols) * 2)) as u32)
    };
    let max_compact_rows = (batch as u32)
        .min(rows_cap(x_h, hidden))
        .min(rows_cap(hn_h, hidden))
        .min(rows_cap(qg_h, qd))
        .min(rows_cap(kg_h, kd))
        .min(rows_cap(vg_h, vd))
        .min(rows_cap(at_h, qd))
        .min(rows_cap(og_h, hidden))
        .min(rows_cap(fu_h, inter))
        .min(rows_cap(dg_h, hidden));
    if max_compact_rows == 0 {
        return None;
    }

    // Reuse `fu` (`[batch, inter]` BF16) for compacted lm_head logits when `n <= inter` and
    // `act.logits` fits all `batch` slot rows.
    let lm_head = if head_valid {
        head_cand.and_then(|(out_h, h)| {
            (h.n <= inter && rows_cap(out_h, h.n) >= batch as u32).then_some(h)
        })
    } else {
        None
    };

    Some(TalkerSpec {
        hidden,
        inter,
        qd,
        kd,
        vd,
        q_heads,
        kv_heads,
        eps,
        embed,
        layers,
        final_norm,
        lm_head,
        x,
        hn,
        qg,
        kg,
        vg,
        at,
        og,
        fu,
        dg,
        max_compact_rows,
    })
}

/// Extract a speech depth/code-predictor specification strictly from `model.pkt` aux-program
/// typed instructions and [`Manifest`]. Returns `None` on any unsupported op or geometry mismatch.
pub(crate) fn parse_depth_spec(
    bases: &[u64],
    lens: &[u64],
    blob: &DevBlob,
    manifest: &Manifest,
    insts: &[DevInst64],
    max_rows: usize,
) -> Option<DepthSpec> {
    let ptr = |h: u16| -> Option<u64> {
        if h == TENSOR_NONE16 {
            Some(0)
        } else {
            bases.get(usize::from(h)).copied()
        }
    };
    let req_ptr = |h: u16| -> Option<u64> {
        if h == TENSOR_NONE16 {
            None
        } else {
            bases.get(usize::from(h)).copied()
        }
    };

    // 1. RowGather: xin (Breeze) or x (Fish) = hn[hrow]
    let rg = insts.iter().find_map(DevInst64::as_row_gather)?;
    let xin_h = rg.out;
    let xin = req_ptr(xin_h)?;
    let hn = req_ptr(rg.x)?;
    let hrow = req_ptr(rg.rows)?;
    let hidden_c = rg.hidden;
    let max_hn_rows = rg.max_rows;

    // 2. First Embed gives the codebook embedding table
    let emb = insts.iter().find_map(DevInst64::as_embed)?;
    let embed_tab = req_ptr(emb.table)?;
    let embed_rows = lens
        .get(usize::from(emb.table))
        .map(|&len| (len / (u64::from(hidden_c) * 2)) as u32)
        .unwrap_or(0);

    // 3. First RmsNorm gives xn, x, hidden_d, eps, and layers[0].in_ln
    let rn0_idx = insts.iter().position(|i| i.as_rms_norm().is_some())?;
    let rn0 = insts[rn0_idx].as_rms_norm()?;
    if rn0.flags != 0 || rn0.norm_offset != 0 {
        return None;
    }
    let xn_h = rn0.out;
    let x_h = rn0.x;
    let xn = req_ptr(xn_h)?;
    let x = req_ptr(x_h)?;
    let hidden_d = rn0.feat;
    let eps = f32::from_bits(rn0.eps_bits);
    let expected_scale_bits = (1.0f32 / 128.0f32.sqrt()).to_bits();

    // 4. Optional projector (Breeze: Gemv before first RmsNorm)
    let (proj_w, proj_b) = if let Some(proj) = insts[..rn0_idx]
        .iter()
        .find_map(|i| (i.op == DevOp::Gemv as u16).then(|| i.as_gemm()).flatten())
    {
        if proj.c != rn0.x || proj.n != hidden_d || proj.k != hidden_c {
            return None;
        }
        (req_ptr(proj.b)?, ptr(proj.bias)?)
    } else {
        if xin != x || hidden_c != hidden_d {
            return None;
        }
        (0u64, 0u64)
    };

    // 5. Parse position 0's layers between rn0_idx and the next Nop / Embed / Head
    let mut layers = Vec::new();
    let mut qg_h = TENSOR_NONE16;
    let mut kg_h = TENSOR_NONE16;
    let mut vg_h = TENSOR_NONE16;
    let mut at_h = TENSOR_NONE16;
    let mut og_h = TENSOR_NONE16;
    let mut fu_h = TENSOR_NONE16;
    let mut dg_h = TENSOR_NONE16;
    let mut qg = 0u64;
    let mut kg = 0u64;
    let mut vg = 0u64;
    let mut at = 0u64;
    let mut og = 0u64;
    let mut fu = 0u64;
    let mut dg = 0u64;
    let mut cos_tab = 0u64;
    let mut sin_tab = 0u64;
    let mut qd = 0u32;
    let mut kd = 0u32;
    let mut vd = 0u32;
    let mut q_heads = 0u32;
    let mut kv_heads = 0u32;
    let mut positions = 0u32;
    let mut inter = 0u32;
    let mut cur_in_ln = req_ptr(rn0.gamma)?;
    let mut final_norm = 0u64;

    let mut pc = rn0_idx + 1;
    let mut kv_handles: Vec<(u16, u16)> = Vec::new();
    while pc < insts.len() {
        let cur = &insts[pc];
        if cur.op == DevOp::Nop as u16
            || cur.as_embed().is_some()
            || cur.as_gemv_f32_out().is_some()
        {
            break;
        }
        let (fp8, l_qg_h, l_kg_h, l_vg_h, l_qd, l_kd, l_vd, wq, wk, wv, sq, sk, sv) =
            if let Some(qkv) = cur.as_gemv_qkv() {
                if qkv.x != xn_h || qkv.k != hidden_d {
                    return None;
                }
                pc += 1;
                (
                    false,
                    qkv.qg,
                    qkv.kg,
                    qkv.vg,
                    qkv.qd,
                    qkv.kd,
                    qkv.vd,
                    req_ptr(qkv.wq)?,
                    req_ptr(qkv.wk)?,
                    req_ptr(qkv.wv)?,
                    0u64,
                    0u64,
                    0u64,
                )
            } else if let Some(qkv) = cur.as_gemv_qkv_fp8() {
                if qkv.x != xn_h || qkv.k != hidden_d {
                    return None;
                }
                let (sq_h, sk_h, sv_h) = qkv.fp8_scale_handles()?;
                let sq = req_ptr(sq_h)?;
                let sk = req_ptr(sk_h)?;
                let sv = req_ptr(sv_h)?;
                pc += 1;
                (
                    true,
                    qkv.qg,
                    qkv.kg,
                    qkv.vg,
                    qkv.qd,
                    qkv.kd,
                    qkv.vd,
                    req_ptr(qkv.wq)?,
                    req_ptr(qkv.wk)?,
                    req_ptr(qkv.wv)?,
                    sq,
                    sk,
                    sv,
                )
            } else if let (Some(iq), Some(ik), Some(iv)) = (
                cur.as_gemv_fp8(),
                insts.get(pc + 1).and_then(DevInst64::as_gemv_fp8),
                insts.get(pc + 2).and_then(DevInst64::as_gemv_fp8),
            ) {
                if iq.x != xn_h
                    || ik.x != xn_h
                    || iv.x != xn_h
                    || iq.k != hidden_d
                    || ik.k != hidden_d
                    || iv.k != hidden_d
                {
                    return None;
                }
                pc += 3;
                if insts.get(pc).is_some_and(|i| i.op == DevOp::Nop as u16) {
                    pc += 1;
                }
                (
                    true,
                    iq.out,
                    ik.out,
                    iv.out,
                    iq.n,
                    ik.n,
                    iv.n,
                    req_ptr(iq.w_fp8)?,
                    req_ptr(ik.w_fp8)?,
                    req_ptr(iv.w_fp8)?,
                    req_ptr(iq.w_scale)?,
                    req_ptr(ik.w_scale)?,
                    req_ptr(iv.w_scale)?,
                )
            } else {
                return None;
            };
        if layers.is_empty() {
            qg_h = l_qg_h;
            kg_h = l_kg_h;
            vg_h = l_vg_h;
            qg = req_ptr(l_qg_h)?;
            kg = req_ptr(l_kg_h)?;
            vg = req_ptr(l_vg_h)?;
            qd = l_qd;
            kd = l_kd;
            vd = l_vd;
        } else if l_qg_h != qg_h
            || l_kg_h != kg_h
            || l_vg_h != vg_h
            || l_qd != qd
            || l_kd != kd
            || l_vd != vd
        {
            return None;
        }

        let (qn, kn, kc_h, vc_h, kc, vc, l_cos, l_sin, l_qh, l_kvh, l_pos, l_at_h) =
            if let Some(h_q) = insts.get(pc)?.as_head_norm_rope() {
                let h_k = insts.get(pc + 1)?.as_head_norm_rope()?;
                let _h_v = insts.get(pc + 2)?.as_head_norm_rope()?;
                let fa = insts.get(pc + 3)?.as_flash_decode()?;
                let mg = insts.get(pc + 4)?.as_flash_merge()?;
                if fa.hd != 128
                    || fa.scale_bits != expected_scale_bits
                    || fa.v_scale != TENSOR_NONE16
                    || h_q.pair_mode != 0
                    || h_k.pair_mode != 0
                    || (h_q.flags & !1) != 0
                    || (h_k.flags & !1) != 0
                {
                    return None;
                }
                let qn = if (h_q.flags & 1) != 0 {
                    0
                } else {
                    ptr(h_q.gamma)?
                };
                let kn = if (h_k.flags & 1) != 0 {
                    0
                } else {
                    ptr(h_k.gamma)?
                };
                pc += 5;
                (
                    qn,
                    kn,
                    fa.k,
                    fa.v,
                    req_ptr(fa.k)?,
                    req_ptr(fa.v)?,
                    req_ptr(h_q.cos)?,
                    req_ptr(h_q.sin)?,
                    fa.n_head,
                    fa.n_kv_head,
                    fa.kv_stride,
                    mg.out,
                )
            } else if let Some(fa) = insts.get(pc)?.as_flash_decode() {
                if fa.hd != 128 || fa.scale_bits != expected_scale_bits {
                    return None;
                }
                let range = blob.tensors.get(usize::from(fa.v_scale))?.init.clone()?;
                let desc = DepthAttnFoldDesc::decode(blob.init.get(range)?)?;
                let qn = if (desc.qk_skip & 1) != 0 {
                    0
                } else {
                    ptr(desc.gamma_q)?
                };
                let kn = if (desc.qk_skip & 1) != 0 {
                    0
                } else {
                    ptr(desc.gamma_k)?
                };
                pc += 1;
                (
                    qn,
                    kn,
                    fa.k,
                    fa.v,
                    req_ptr(fa.k)?,
                    req_ptr(fa.v)?,
                    req_ptr(desc.cos)?,
                    req_ptr(desc.sin)?,
                    fa.n_head,
                    fa.n_kv_head,
                    fa.kv_stride,
                    fa.fold_out_handle(),
                )
            } else {
                return None;
            };
        if layers.is_empty() {
            cos_tab = l_cos;
            sin_tab = l_sin;
            q_heads = l_qh;
            kv_heads = l_kvh;
            positions = l_pos;
            at_h = l_at_h;
            at = req_ptr(l_at_h)?;
        } else if l_cos != cos_tab
            || l_sin != sin_tab
            || l_qh != q_heads
            || l_kvh != kv_heads
            || l_pos != positions
            || l_at_h != at_h
        {
            return None;
        }
        kv_handles.push((kc_h, vc_h));

        let o_op = insts.get(pc)?;
        let (o_a_h, o_c_h, o_c, wo, so) = if let Some(g) = (o_op.op == DevOp::Gemv as u16)
            .then(|| o_op.as_gemm())
            .flatten()
        {
            if fp8 || g.bias != TENSOR_NONE16 || g.n != hidden_d || g.k != qd {
                return None;
            }
            (g.a, g.c, req_ptr(g.c)?, req_ptr(g.b)?, 0u64)
        } else if let Some(g) = o_op.as_gemv_fp8() {
            if !fp8 || g.bias != TENSOR_NONE16 || g.n != hidden_d || g.k != qd {
                return None;
            }
            (
                g.x,
                g.out,
                req_ptr(g.out)?,
                req_ptr(g.w_fp8)?,
                req_ptr(g.w_scale)?,
            )
        } else {
            return None;
        };
        if o_a_h != at_h {
            return None;
        }
        let r1 = insts.get(pc + 1)?.as_add_norm()?;
        let glu_op = insts.get(pc + 2)?;
        let glu_fp8 = glu_op.op == DevOp::GemvGluFp8 as u16;
        if (glu_op.op != DevOp::GemvGlu as u16 && !glu_fp8) || glu_fp8 != fp8 {
            return None;
        }
        let glu = glu_op.as_gemv_glu()?;
        if glu.act != 1
            || glu.x != xn_h
            || glu.k != hidden_d
            || glu.t6 != TENSOR_NONE16
            || glu.t7 != TENSOR_NONE16
        {
            return None;
        }
        let dn_op = insts.get(pc + 3)?;
        let (dn_a_h, dn_c_h, dn_c, wdown, sd) = if let Some(g) = (dn_op.op == DevOp::Gemv as u16)
            .then(|| dn_op.as_gemm())
            .flatten()
        {
            if fp8 || g.bias != TENSOR_NONE16 || g.n != hidden_d || g.k != glu.inter {
                return None;
            }
            (g.a, g.c, req_ptr(g.c)?, req_ptr(g.b)?, 0u64)
        } else if let Some(g) = dn_op.as_gemv_fp8() {
            if !fp8 || g.bias != TENSOR_NONE16 || g.n != hidden_d || g.k != glu.inter {
                return None;
            }
            (
                g.x,
                g.out,
                req_ptr(g.out)?,
                req_ptr(g.w_fp8)?,
                req_ptr(g.w_scale)?,
            )
        } else {
            return None;
        };
        let r2 = insts.get(pc + 4)?.as_add_norm()?;
        if dn_a_h != glu.fu
            || r1.out != xn_h
            || r1.resid != x_h
            || r1.a != x_h
            || r1.delta != o_c_h
            || r2.out != xn_h
            || r2.resid != x_h
            || r2.a != x_h
            || r2.delta != dn_c_h
            || r1.eps_bits != eps.to_bits()
            || r2.eps_bits != eps.to_bits()
        {
            return None;
        }

        if layers.is_empty() {
            og_h = o_c_h;
            fu_h = glu.fu;
            dg_h = dn_c_h;
            og = o_c;
            fu = req_ptr(glu.fu)?;
            inter = glu.inter;
            dg = dn_c;
        } else if o_c_h != og_h || glu.fu != fu_h || dn_c_h != dg_h || glu.inter != inter {
            return None;
        }
        let post_ln = req_ptr(r1.gamma)?;
        let wgate = req_ptr(glu.w_gate)?;
        let wup = req_ptr(glu.w_up)?;
        let sg = if fp8 { req_ptr(glu.g_scale)? } else { 0 };
        let su = if fp8 { req_ptr(glu.u_scale)? } else { 0 };
        let next_ln = req_ptr(r2.gamma)?;
        layers.push(DepthLayer {
            fp8,
            in_ln: cur_in_ln,
            wq,
            wk,
            wv,
            sq,
            sk,
            sv,
            qn,
            kn,
            kc,
            vc,
            wo,
            so,
            post_ln,
            wgate,
            wup,
            sg,
            su,
            wdown,
            sd,
        });
        cur_in_ln = next_ln;
        final_norm = next_ln;
        pc += 5;
    }

    // 6. Sampler & head extraction (typed per-sampler family)
    let (
        out_codes_h,
        out_codes,
        params,
        seed,
        history,
        codebooks,
        cb0_vocab,
        depth_vocab,
        logits_cap,
        sampler,
    ) = match manifest.sampler {
        Sampler::Breeze => {
            let cb0_h = insts.iter().find_map(DevInst64::as_gemv_f32_out)?;
            let blogits_h = cb0_h.out;
            let blogits = req_ptr(blogits_h)?;
            let head_cb0 = req_ptr(cb0_h.w)?;
            let cb0_vocab = cb0_h.n;
            let bf16_logits = u32::from(cb0_h.flags == 2048);
            if cb0_h.k != hidden_c || cb0_vocab > 2056 {
                return None;
            }
            let mut samples = insts.iter().filter_map(DevInst64::as_sample_small_f32);
            let s0 = samples.next()?;
            let s1 = samples.next()?;
            let out_codes_h = s0.out_codes;
            let out_codes = req_ptr(out_codes_h)?;
            let params = req_ptr(s0.params)?;
            let ctl = req_ptr(s0.ctl)?;
            let seed = req_ptr(s0.seed)?;
            let history = req_ptr(s0.history)?;
            let force = ptr(s0.force)?;
            let cb_size = s1.eoff;
            let depth_vocab = s1.vocab;
            if depth_vocab > 2056 || cb_size == 0 {
                return None;
            }
            let mut heads = Vec::new();
            let mut dlogits_h = TENSOR_NONE16;
            let mut dlogits = 0u64;
            for h in insts.iter().filter_map(DevInst64::as_gemv_f32_out).skip(1) {
                if h.n != depth_vocab || h.k != hidden_d {
                    return None;
                }
                dlogits_h = h.out;
                dlogits = req_ptr(h.out)?;
                heads.push(req_ptr(h.w)?);
            }
            if heads.len() != (positions.saturating_sub(1)) as usize {
                return None;
            }
            let blog_cap = lens
                .get(usize::from(blogits_h))
                .map_or(0, |&len| (len / (u64::from(cb0_vocab) * 4)) as u32);
            let dlog_cap = lens
                .get(usize::from(dlogits_h))
                .map_or(0, |&len| (len / (u64::from(depth_vocab) * 4)) as u32);
            (
                out_codes_h,
                out_codes,
                params,
                seed,
                history,
                s0.codebooks,
                cb0_vocab,
                depth_vocab,
                blog_cap.min(dlog_cap),
                SamplerSpec::Breeze {
                    head_cb0,
                    blogits,
                    dlogits,
                    heads,
                    force,
                    ctl,
                    bitmap_words: s0.bitmap_words,
                    min_frames: s0.min_frames,
                    bf16_logits,
                    cb_size,
                },
            )
        }
        Sampler::Fish => {
            let mut samples = insts.iter().filter_map(DevInst64::as_sample_fish_bf16);
            let s0 = samples.next()?;
            let s1 = samples.next()?;
            let out_codes_h = s0.out_codes;
            let out_codes = req_ptr(out_codes_h)?;
            let backbone_logits = req_ptr(s0.logits)?;
            let params = req_ptr(s0.params)?;
            let top_k = req_ptr(s0.top_k)?;
            let seed = req_ptr(s0.seed)?;
            let step = req_ptr(s0.step)?;
            let history = req_ptr(s0.history)?;
            let cb0_vocab = s0.vocab;
            let depth_vocab = s1.vocab;
            if cb0_vocab > 4104 || depth_vocab > 4104 {
                return None;
            }
            let depth_logits_h = s1.logits;
            let dh = insts
                .iter()
                .filter(|i| i.op == DevOp::Gemv as u16)
                .filter_map(DevInst64::as_gemm)
                .find(|g| g.c == depth_logits_h && g.n == depth_vocab && g.k == hidden_d)?;
            let depth_logits = req_ptr(dh.c)?;
            let depth_head = req_ptr(dh.b)?;
            let dlog_cap = lens
                .get(usize::from(depth_logits_h))
                .map_or(0, |&len| (len / (u64::from(depth_vocab) * 2)) as u32);
            (
                out_codes_h,
                out_codes,
                params,
                seed,
                history,
                s0.codebooks,
                cb0_vocab,
                depth_vocab,
                dlog_cap,
                SamplerSpec::Fish {
                    backbone_logits,
                    depth_logits,
                    depth_head,
                    top_k,
                    step,
                    ras_window: s0.ras_window,
                    ras_limit: s0.ras_limit,
                },
            )
        }
        Sampler::Maya2 => return None,
    };

    // Verify all positions `0..positions-1` use identical attention geometry and per-layer KV caches.
    let all_fas: Vec<_> = insts
        .iter()
        .filter_map(DevInst64::as_flash_decode)
        .collect();
    if all_fas.len() != (positions as usize) * layers.len() {
        return None;
    }
    for (idx, fa) in all_fas.iter().enumerate() {
        let li = idx % layers.len();
        let (kc_h, vc_h) = kv_handles[li];
        if fa.k != kc_h
            || fa.v != vc_h
            || fa.n_head != q_heads
            || fa.n_kv_head != kv_heads
            || fa.kv_stride != positions
            || fa.hd != 128
            || fa.scale_bits != expected_scale_bits
        {
            return None;
        }
    }

    let has_fp8 = layers.iter().any(|l| l.fp8);
    let q_per_kv = if kv_heads > 0 { q_heads / kv_heads } else { 0 };
    if layers.is_empty()
        || positions < 2
        || positions > 16
        || positions != codebooks
        || kv_heads == 0
        || q_heads % kv_heads != 0
        || !(1..=8).contains(&q_per_kv)
        || qd != q_heads * 128
        || kd != kv_heads * 128
        || vd != kv_heads * 128
        || (has_fp8 && (qd & 255) != 0)
        || hidden_c % 256 != 0
        || hidden_d % 256 != 0
        || inter % 256 != 0
        || manifest.codebooks != codebooks
        || max_rows < 2
    {
        return None;
    }

    // Verify all compacted scratch, KV-cache, logits, and output buffers hold `max_compact_rows`.
    let rows_cap = |h: u16, cols: u32| -> u32 {
        lens.get(usize::from(h))
            .map_or(0, |&len| (len / (u64::from(cols) * 2)) as u32)
    };
    let kv_row_bytes = u64::from(kv_heads) * u64::from(positions) * 128 * 2;
    let mut kv_cap = u32::MAX;
    for &(kc_h, vc_h) in &kv_handles {
        let kc_r = lens
            .get(usize::from(kc_h))
            .map_or(0, |&len| (len / kv_row_bytes) as u32);
        let vc_r = lens
            .get(usize::from(vc_h))
            .map_or(0, |&len| (len / kv_row_bytes) as u32);
        kv_cap = kv_cap.min(kc_r).min(vc_r);
    }
    let out_cap = lens
        .get(usize::from(out_codes_h))
        .map_or(0, |&len| (len / (u64::from(codebooks) * 4)) as u32);
    let max_compact_rows = (max_rows as u32)
        .min(rows_cap(xin_h, hidden_c))
        .min(rows_cap(x_h, hidden_d))
        .min(rows_cap(xn_h, hidden_d))
        .min(rows_cap(qg_h, qd))
        .min(rows_cap(kg_h, kd))
        .min(rows_cap(vg_h, vd))
        .min(rows_cap(at_h, qd))
        .min(rows_cap(og_h, hidden_d))
        .min(rows_cap(fu_h, inter))
        .min(rows_cap(dg_h, hidden_d))
        .min(kv_cap)
        .min(out_cap)
        .min(logits_cap);
    if max_compact_rows == 0 {
        return None;
    }

    Some(DepthSpec {
        hidden_c,
        hidden_d,
        inter,
        qd,
        kd,
        vd,
        q_heads,
        kv_heads,
        positions,
        codebooks,
        cb0_vocab,
        depth_vocab,
        max_hn_rows,
        max_compact_rows,
        eps,
        pair_cfg: manifest.pair_cfg,
        embed_tab,
        embed_rows,
        proj_w,
        proj_b,
        cos_tab,
        sin_tab,
        final_norm,
        layers,
        hn,
        xin,
        x,
        xn,
        qg,
        kg,
        vg,
        at,
        og,
        fu,
        dg,
        out_codes,
        params,
        seed,
        history,
        hrow,
        sampler,
    })
}

pub const PDL_ROUTE_ENDPOINT: &str = "pdl_route.v1";

/// Derive the Lean `pdl_route.v1` geometry & buffer-bounds obligation for any packet eligible
/// for the counter-free Talker PDL or Depth PDL graph routes. Returns `Ok(None)` for packets
/// that do not match either route.
pub fn pdl_route_request(raw: &[u8], blob: &DevBlob) -> Result<Option<serde_json::Value>, String> {
    let bases: Vec<u64> = (1..=blob.tensors.len() as u64).collect();
    let lens: Vec<u64> = blob.tensors.iter().map(|t| t.bytes).collect();
    let cap_of = |addr: u64| -> u64 {
        addr.checked_sub(1)
            .and_then(|i| lens.get(i as usize).copied())
            .unwrap_or(0)
    };
    let mut routes = Vec::new();

    let manifest_bytes = blob
        .reserved_metadata(raw, plow_asset::fish_depth::SECTION)
        .map_err(|e| e.to_string())?;
    let prog_bytes = blob
        .reserved_metadata(raw, plow_asset::fish_depth::PROGRAMS_SECTION)
        .map_err(|e| e.to_string())?;

    if manifest_bytes.is_some() {
        if let Some(decode_prog) = blob
            .progs
            .iter()
            .filter(|p| p.role.is_decode_rung())
            .max_by_key(|p| p.t)
        {
            if let Some(spec) = parse_talker_spec(
                &bases,
                &lens,
                blob,
                &decode_prog.insts,
                decode_prog.t as usize,
            ) {
                let max_bucket = max_bucket_for(spec.max_compact_rows);
                if max_bucket > 0 {
                    let any_fp8 = spec.layers.iter().any(|l| l.fp8);
                    let max_k = u64::from(spec.hidden.max(spec.qd).max(spec.inter));
                    let (e4m3_buf_bytes, e4m3_sc_off, e4m3_sc_stride) = if any_fp8 {
                        let sc_off = (u64::from(max_bucket) * max_k).div_ceil(256) * 256;
                        let sc_stride = max_k.div_ceil(128);
                        let buf = sc_off + u64::from(max_bucket) * sc_stride * 4;
                        (buf, sc_off, sc_stride)
                    } else {
                        (0, 0, 0)
                    };
                    let kc_bytes = spec.layers.iter().map(|l| cap_of(l.kc)).min().unwrap_or(0);
                    let vc_bytes = spec.layers.iter().map(|l| cap_of(l.vc)).min().unwrap_or(0);
                    let kv_stride = spec.layers[0].kv_stride;
                    let kv_slot_bytes = u64::from(spec.kv_heads) * u64::from(kv_stride) * 128 * 2;
                    let max_batch =
                        (kc_bytes.min(vc_bytes) / kv_slot_bytes.max(1)).min(u64::from(u32::MAX));
                    routes.push(serde_json::json!({
                        "kind": "talker",
                        "hidden": spec.hidden,
                        "inter": spec.inter,
                        "qd": spec.qd,
                        "kd": spec.kd,
                        "vd": spec.vd,
                        "q_heads": spec.q_heads,
                        "kv_heads": spec.kv_heads,
                        "head_dim": 128u32,
                        "layers": spec.layers.len(),
                        "kv_stride": kv_stride,
                        "max_batch": max_batch,
                        "max_bucket": max_bucket,
                        "x_bytes": cap_of(spec.x),
                        "hn_bytes": cap_of(spec.hn),
                        "qg_bytes": cap_of(spec.qg),
                        "kg_bytes": cap_of(spec.kg),
                        "vg_bytes": cap_of(spec.vg),
                        "at_bytes": cap_of(spec.at),
                        "og_bytes": cap_of(spec.og),
                        "fu_bytes": cap_of(spec.fu),
                        "dg_bytes": cap_of(spec.dg),
                        "kc_bytes": kc_bytes,
                        "vc_bytes": vc_bytes,
                        "meta_bytes": 12u64 * u64::from(max_bucket),
                        "e4m3_buf_bytes": e4m3_buf_bytes,
                        "e4m3_sc_off": e4m3_sc_off,
                        "e4m3_sc_stride": e4m3_sc_stride,
                    }));
                }
            }
        }
    }

    if let (Some(mb), Some(pb)) = (manifest_bytes, prog_bytes) {
        let manifest: Manifest =
            serde_json::from_slice(mb).map_err(|e| format!("fish_depth.json: {e}"))?;
        let section = plow_asset::aux_program::parse(pb, blob.n_cu, blob.tensors.len())?;
        manifest.validate(section.programs.len(), blob.tensors.len())?;
        let depth_prog = section.programs.iter().max_by_key(|p| p.rows);
        if let Some(spec) = depth_prog.and_then(|p| {
            parse_depth_spec(&bases, &lens, blob, &manifest, &p.insts, p.rows as usize)
        }) {
            let max_bucket = max_bucket_for(spec.max_compact_rows);
            if max_bucket > 0 {
                let any_fp8 = spec.layers.iter().any(|l| l.fp8);
                let max_k = u64::from(spec.hidden_d.max(spec.qd).max(spec.inter));
                let (e4m3_buf_bytes, e4m3_sc_off, e4m3_sc_stride) = if any_fp8 {
                    let sc_off = (u64::from(spec.max_compact_rows) * max_k).div_ceil(256) * 256;
                    let sc_stride = max_k.div_ceil(128);
                    let buf = sc_off + u64::from(spec.max_compact_rows) * sc_stride * 4;
                    (buf, sc_off, sc_stride)
                } else {
                    (0, 0, 0)
                };
                let kc_bytes = spec.layers.iter().map(|l| cap_of(l.kc)).min().unwrap_or(0);
                let vc_bytes = spec.layers.iter().map(|l| cap_of(l.vc)).min().unwrap_or(0);
                let (preproj_rows, preproj_copy_bytes, preproj_copies) = if spec.proj_w != 0
                    && spec.embed_rows > 0
                {
                    let cb_size = match &spec.sampler {
                        SamplerSpec::Breeze { cb_size, .. } => *cb_size,
                        SamplerSpec::Fish { .. } => 0,
                    };
                    let rows = u64::from(spec.codebooks) * u64::from(cb_size);
                    let copy_bytes = rows * u64::from(spec.hidden_d) * 2;
                    let max_preproj = 256u64 * 1024 * 1024;
                    if rows > 0 && rows <= u64::from(spec.embed_rows) && copy_bytes <= max_preproj {
                        (rows, copy_bytes, 1u64)
                    } else {
                        (0, 0, 0)
                    }
                } else {
                    (0, 0, 0)
                };
                routes.push(serde_json::json!({
                    "kind": "depth",
                    "hidden": spec.hidden_d,
                    "inter": spec.inter,
                    "qd": spec.qd,
                    "kd": spec.kd,
                    "vd": spec.vd,
                    "q_heads": spec.q_heads,
                    "kv_heads": spec.kv_heads,
                    "head_dim": 128u32,
                    "layers": spec.layers.len(),
                    "positions": spec.positions,
                    "codebooks": spec.codebooks,
                    "max_rows": spec.max_compact_rows,
                    "max_bucket": max_bucket,
                    "x_bytes": cap_of(spec.x),
                    "hn_bytes": cap_of(spec.xn),
                    "qg_bytes": cap_of(spec.qg),
                    "kg_bytes": cap_of(spec.kg),
                    "vg_bytes": cap_of(spec.vg),
                    "at_bytes": cap_of(spec.at),
                    "og_bytes": cap_of(spec.og),
                    "fu_bytes": cap_of(spec.fu),
                    "dg_bytes": cap_of(spec.dg),
                    "kc_bytes": kc_bytes,
                    "vc_bytes": vc_bytes,
                    "out_codes_bytes": cap_of(spec.out_codes),
                    "meta_bytes": 40u64 * u64::from(max_bucket),
                    "preproj_rows": preproj_rows,
                    "embed_rows": spec.embed_rows,
                    "preproj_copy_bytes": preproj_copy_bytes,
                    "preproj_copies": preproj_copies,
                    "max_preproj_bytes": 256u64 * 1024 * 1024,
                    "e4m3_buf_bytes": e4m3_buf_bytes,
                    "e4m3_sc_off": e4m3_sc_off,
                    "e4m3_sc_stride": e4m3_sc_stride,
                }));
            }
        }
    }

    Ok((!routes.is_empty()).then(|| serde_json::json!({ "schema": 1, "routes": routes })))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bucket_ladder_covers_up_to_256() {
        assert_eq!(bucket_for(0), None);
        assert_eq!(bucket_for(1), Some(1));
        assert_eq!(bucket_for(17), Some(20));
        assert_eq!(bucket_for(65), Some(96));
        assert_eq!(bucket_for(129), Some(160));
        assert_eq!(bucket_for(256), Some(256));
        assert_eq!(bucket_for(257), None);
        assert_eq!(max_bucket_for(0), 0);
        assert_eq!(max_bucket_for(64), 64);
        assert_eq!(max_bucket_for(200), 192);
        assert_eq!(max_bucket_for(256), 256);
    }
}
