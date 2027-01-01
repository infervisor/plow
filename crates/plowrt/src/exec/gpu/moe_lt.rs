//! cuBLASLt grouped-GEMM route for the Gemma-4 MoE experts (`PLOW_MOE_PF_LT` prefill,
//! `PLOW_MOE_DEC_LT` decode).
//!
//! A packet emitted with `PLOW_EMIT_MOE_PF_LT` isolates each layer's `MoeGroupGluGemmaPf` +
//! `MoeGroupDownGemmaPf` pair in a `MOE_PREFILL_CUBLASLT` segment. The route serves that segment
//! with two grouped matmuls whose per-expert row counts and matrix pointers live on the device
//! (no host sync, graph-capturable), plus four glue kernels (`runtime/nvidia/moe_lt_sm90.cu`).
//! `MoeAlignGemmaPf` still runs in the interpreter and its tables are the route's input, so the
//! gate-scaled f32 `part[token*k+slot]` contract and the combine op are unchanged.
//!
//! `PLOW_EMIT_MOE_DEC_LT` does the same on the decode rungs that run the grouped arm
//! (`MoeExpertGluNormGemma` + `MoeExpertDownGemma` with the align tables, role
//! `MOE_DECODE_CUBLASLT`). That GLU fuses the RMS norm, so the decode route first stages
//! `xn2 = norm(x) * gamma` with a fifth glue kernel and then runs the prefill chain unchanged;
//! an ABI 3 object does setup + norm + gather in one launch (`plow_moe_lt_norm_gather`).

use super::*;
use crate::asset::devblob::DevTensor;
use crate::device::cuda::lt::{AttentionGemm, GroupedDims, GroupedPlan, Lt, Plan};
use packet::typed_abi::MoeSharedCombineArgs;

pub(super) const OBJECT_FILE: &str = "interp_sm90a_moe_lt.cubin";
const GLUE_THREADS: u32 = 256;

/// One validated `MOE_PREFILL_CUBLASLT` or `MOE_DECODE_CUBLASLT` segment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct MoeLtSegment {
    pub(super) glu: usize,
    pub(super) down: usize,
    hidden: u32,
    inter: u32,
    experts: u32,
    act: u32,
    /// Gathered-row capacity of the align tables and `fu_g`.
    capacity: u32,
    average_rows: u32,
    /// Tensor handles: ewt, meta, row_token, row_partidx, row_gate, xn2, fu, part.
    handles: [u16; 8],
    /// Decode only: the fused norm the route stages before the gather.
    norm: Option<Norm>,
    /// Decode only: the layer tail (`MoeCombineNormGemma` + `NormResidualNorm`) the segment
    /// carries after the pair; the route runs it from the down rows instead of scattering `part`.
    tail: Option<Tail>,
    /// Prefill only: the `MoeCombineNormGemmaPf` the segment carries after the pair.
    pf_tail: Option<PfTail>,
    shared_sum: Option<MoeSharedCombineArgs<u16>>,
    /// W8A8 prefill: the GEMMs run e4m3 in cuBLASLt, the glue applies the scales.
    fp8: Option<Fp8Ops>,
    /// Block-128 FP8 experts (`moe.est.{l}` handle; weights E4M3, scales F32 `[N/128, K/128]`).
    fp8_blk: Option<u16>,
    /// W8A8 prefill (`PLOW_EMIT_MOE_PF_LT_ROUTE`): the router prologue the segment carries.
    prologue: Option<Prologue>,
}

/// The expert-input `RmsNorm`, `MoeRouterGemmaPf`, `MoeAlignGemmaPf` and the activation
/// `QuantFp8` (instructions `norm .. norm + 4`) of a segment emitted with
/// `PLOW_EMIT_MOE_PF_LT_ROUTE`; devgen's `is_w8a8_route_prologue` emits this shape.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Prologue {
    norm: usize,
    /// x, gamma, xn2, xq, ascale, table, proj, rscale, pes.
    handles: [u16; 9],
    rows: u32,
    top_k: u32,
    norm_eps_bits: u32,
    root_bits: u32,
    router_eps_bits: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Fp8Ops {
    /// Prefill only: the QuantFp8 of `fu` between GLU and DOWN (the glue re-quantizes instead).
    quant: Option<usize>,
    /// Prefill: `[ascale, est, fs]`. Decode: `[TENSOR_NONE16, est, TENSOR_NONE16]` (`xq`, `ascale`
    /// and `fs` live in `MoeLt::fp8_dec_scratch`).
    handles: [u16; 3],
    /// Decode only: token row count of the rung (`0` on prefill).
    decode_rows: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PfTail {
    combine: usize,
    /// out, h1, gamma.
    handles: [u16; 3],
    tokens: u32,
    eps_bits: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Norm {
    x: u16,
    gamma: u16,
    rows: u32,
    eps_bits: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Tail {
    combine: usize,
    nrn: usize,
    /// Optional ABI 9 next-layer `QuantFp8` (`(inst, xq, ascale)`) fused into `combine_nrn8_quant`.
    quant: Option<(usize, u16, u16)>,
    /// Residual stream updated in place by `NormResidualNorm`.
    x: u16,
    /// hn, comb, h1, g_pf2, g_po, gn (the NRN weights may be TENSOR_NONE: weightless).
    handles: [u16; 6],
    eps_comb_bits: u32,
    eps_bits: u32,
    scale_bits: u32,
}

/// `plow_moe_lt_combine_nrn` is op70's k = 8 body: its float4 partition covers H <= 12 * 256.
const TAIL_TOP_K: u32 = 8;
const TAIL_MAX_HIDDEN: u32 = 12 * GLUE_THREADS;

/// The align op pads each expert's row segment to a tile multiple (at most `PGM_BM` = 128 rows),
/// which bounds a decode rung's gathered-row extent by `rows * k + experts * ALIGN_PAD`.
const ALIGN_PAD: u64 = 128;

/// Experts the compact decode kernel supports (`t_exp[512]`); the legacy glue prefix holds 256.
const MAX_EXPERTS: u32 = 256;
const MAX_COMPACT_EXPERTS: u32 = 512;

/// The align writes each expert's rows padded to a tile: the gathered tables and scratch see up
/// to `rows * k + experts * (ALIGN_PAD - 1)` rows, whatever the routing.
fn align_fits(rows: u64, k: u32, experts: u32, capacity: u64) -> bool {
    experts <= MAX_COMPACT_EXPERTS
        && capacity >= rows * u64::from(k) + u64::from(experts) * (ALIGN_PAD - 1)
}

/// `(segment, instruction)` pairs a set of routes executes, for `cublaslt::ordered_waits_for`.
pub(super) fn instructions(segments: &[Option<MoeLtSegment>]) -> Vec<(usize, usize)> {
    segments
        .iter()
        .enumerate()
        .filter_map(|(seg, route)| {
            route.map(|route| {
                let tail = route.tail.map(|t| [(seg, t.combine), (seg, t.nrn)]);
                let tail_q = route.tail.and_then(|t| t.quant.map(|(q, _, _)| (seg, q)));
                let pf_tail = route.pf_tail.map(|t| (seg, t.combine));
                let shared_sum = route.shared_sum.map(|_| (seg, route.down + 1));
                let quant = route.fp8.and_then(|f| f.quant).map(|q| (seg, q));
                let prologue = route
                    .prologue
                    .map(|p| (p.norm..p.norm + 4).map(move |i| (seg, i)));
                [(seg, route.glu), (seg, route.down)]
                    .into_iter()
                    .chain(tail.into_iter().flatten())
                    .chain(tail_q)
                    .chain(pf_tail)
                    .chain(shared_sum)
                    .chain(quant)
                    .chain(prologue.into_iter().flatten())
            })
        })
        .flatten()
        .collect()
}

#[cfg(test)]
pub(super) fn prologue_count(segments: &[Option<MoeLtSegment>]) -> usize {
    segments
        .iter()
        .flatten()
        .filter(|s| s.prologue.is_some())
        .count()
}

pub(super) fn segments(
    program: &DevProg,
    tensors: &[DevTensor],
    roles: &[u8],
) -> Result<Vec<Option<MoeLtSegment>>> {
    let fail = || RuntimeError::Rejected("invalid packet-declared MoE prefill segment".into());
    let count = program.gq_seg_ofs.len().checked_sub(1).ok_or_else(fail)?;
    if roles.len() != count {
        return Err(fail());
    }
    let mut routes = vec![None; count];
    for (segment, bounds) in program.gq_seg_ofs.windows(2).enumerate() {
        if roles[segment] != plow_asset::segment_roles::MOE_PREFILL_CUBLASLT {
            continue;
        }
        let entries = program
            .gq_stream
            .get(bounds[0] as usize..bounds[1] as usize)
            .ok_or_else(fail)?;
        let first = entries.first().ok_or_else(fail)?.inst as usize;
        let is_op =
            |inst: usize, op: DevOp| program.insts.get(inst).is_some_and(|d| d.op == op as u16);
        // A router prologue leads the segment four instructions before the W8A8 GLU.
        let glu = if is_op(first, DevOp::RmsNorm) && is_op(first + 4, DevOp::MoeGroupGluGemmaPfW8a8)
        {
            first + 4
        } else {
            first
        };
        if is_op(glu, DevOp::MoeGroupGluGemmaPfW8a8) {
            routes[segment] =
                Some(w8a8_segment(program, tensors, segment, entries, glu).ok_or_else(fail)?);
            continue;
        }
        let down = glu + 1;
        let (Some(align), Some(g), Some(d)) = (
            glu.checked_sub(1)
                .and_then(|i| program.insts.get(i))
                .and_then(|d| d.as_moe_align_gemma()),
            program
                .insts
                .get(glu)
                .and_then(|d| d.as_moe_group_glu_gemma_pf()),
            program
                .insts
                .get(down)
                .and_then(|d| d.as_moe_group_down_gemma_pf()),
        ) else {
            return Err(fail());
        };
        let [inter, hidden, experts] = [g.inter, g.hidden, g.n_exp];
        let bytes = |handle: u16| tensors.get(handle as usize).map_or(0, |t| t.bytes);
        let capacity = bytes(g.fu) / (u64::from(inter.max(1)) * 2);
        let none = packet::dev::TENSOR_NONE16;
        let last = entries
            .iter()
            .map(|e| e.inst as usize)
            .max()
            .ok_or_else(fail)?;
        let members = glu..=last;
        let (pf_tail, shared_sum) = match last.checked_sub(down) {
            Some(0) => (None, None),
            Some(1) => {
                match MoeSharedCombineArgs::from_wire(program.insts.get(last).ok_or_else(fail)?) {
                    Some(sum) => (None, Some(sum)),
                    None => (
                        Some(prefill_tail(program, tensors, down).ok_or_else(fail)?),
                        None,
                    ),
                }
            }
            _ => return Err(fail()),
        };
        let fp8_blk = (g.est != none && d.est == g.est).then_some(g.est);
        if g.op != DevOp::MoeGroupGluGemmaPf as u16
            || d.op != DevOp::MoeGroupDownGemmaPf as u16
            || entries
                .iter()
                .any(|e| !members.contains(&(e.inst as usize)))
            || program
                .stream
                .iter()
                .any(|e| members.contains(&(e.inst as usize)) != (e.seg as usize == segment))
            || pf_tail.is_some_and(|t| {
                align.k != TAIL_TOP_K
                    || hidden > TAIL_MAX_HIDDEN
                    || bytes(d.part) < u64::from(t.tokens) * u64::from(TAIL_TOP_K) * 4
            })
            || shared_sum.is_some_and(|c| {
                let row_bytes = (u64::from(c.rows) * u64::from(hidden)).saturating_mul(2);
                fp8_blk.is_none()
                    || c.part != d.part
                    || [c.hidden, c.k, c.rows] != [hidden, TAIL_TOP_K, program.t]
                    || [align.rows, align.k] != [c.rows, c.k]
                    || hidden > TAIL_MAX_HIDDEN
                    || hidden % 512 != 0
                    || inter % 512 != 0
                    || bytes(c.shared) < row_bytes
                    || bytes(c.out) < row_bytes
                    || bytes(c.part) < row_bytes * 2 * u64::from(c.k)
                    || program.insts[last + 1..]
                        .iter()
                        .find(|i| i.t.contains(&c.part))
                        .is_some_and(|i| {
                            i.as_moe_group_down_gemma_pf()
                                .is_none_or(|next| next.part != c.part)
                        })
            })
            || [g.ascale, g.t7, d.fscale].iter().any(|&t| t != none)
            || (g.est != d.est)
            || fp8_blk.is_some_and(|est| {
                bytes(est) < u64::from(experts) * 16 || inter % 128 != 0 || hidden % 128 != 0
            })
            || [g.meta, g.row_token] != [align.meta, align.row_token]
            || [d.fu, d.ewt, d.meta, d.row_partidx, d.row_gate]
                != [g.fu, g.ewt, align.meta, align.row_partidx, align.row_gate]
            || [d.hidden, d.inter, d.n_exp] != [hidden, inter, experts]
            || align.n_exp != experts
            || experts == 0
            || inter == 0
            || hidden == 0
            || inter % 8 != 0
            || hidden % 8 != 0
            || g.act > 1
            || capacity == 0
            || capacity > u64::from(u32::MAX)
            || !align_fits(u64::from(program.t), align.k, experts, capacity)
            || bytes(g.ewt) < u64::from(experts) * 16
            || bytes(g.meta) < (3 * u64::from(experts) + 1) * 4
            || [g.row_token, d.row_partidx, d.row_gate]
                .iter()
                .any(|&t| bytes(t) < capacity * 4)
        {
            return Err(fail());
        }
        routes[segment] = Some(MoeLtSegment {
            glu,
            down,
            hidden,
            inter,
            experts,
            act: g.act,
            capacity: capacity as u32,
            average_rows: (u64::from(program.t) * u64::from(align.k) / u64::from(experts)) as u32,
            handles: [
                g.ewt,
                g.meta,
                g.row_token,
                d.row_partidx,
                d.row_gate,
                g.x,
                g.fu,
                d.part,
            ],
            norm: None,
            tail: None,
            pf_tail,
            shared_sum,
            fp8: None,
            fp8_blk,
            prologue: None,
        });
    }
    Ok(routes)
}

/// A W8A8 prefill segment: `MoeGroupGluGemmaPfW8a8`, the `QuantFp8` of its `fu`,
/// `MoeGroupDownGemmaPfW8a8` and the combine, after the align and the activation `QuantFp8`.
/// The gather reads the quantized activation rows (`xq`, `ascale`); `fu` holds the e4m3 rows
/// of the re-quantized GLU output and the quant's scale tensor their row scales.
fn w8a8_segment(
    program: &DevProg,
    tensors: &[DevTensor],
    segment: usize,
    entries: &[packet::dev::StreamEnt],
    glu: usize,
) -> Option<MoeLtSegment> {
    let insts = &program.insts;
    let (align, aq, g) = (
        insts.get(glu.checked_sub(2)?)?.as_moe_align_gemma()?,
        insts.get(glu - 1)?.as_quant_fp8()?,
        insts.get(glu)?.as_moe_group_glu_gemma_pf()?,
    );
    let (q, d) = (
        insts.get(glu + 1)?.as_quant_fp8()?,
        insts.get(glu + 2)?.as_moe_group_down_gemma_pf()?,
    );
    let pf_tail = prefill_tail(program, tensors, glu + 2)?;
    let first = entries.first()?.inst as usize;
    let prologue = if first + 4 == glu {
        Some(route_prologue(program, tensors, glu)?)
    } else {
        None
    };
    let members = first..=glu + 3;
    let [inter, hidden, experts] = [g.inter, g.hidden, g.n_exp];
    let bytes = |handle: u16| tensors.get(handle as usize).map_or(0, |t| t.bytes);
    let capacity = bytes(g.fu) / (u64::from(inter.max(1)) * 2);
    let tokens = u64::from(program.t);
    let none = packet::dev::TENSOR_NONE16;
    // The activation quant runs in an earlier segment: the route's gather reads its output.
    let aq_segments = || {
        program
            .stream
            .iter()
            .filter(|e| e.inst as usize == glu - 1)
            .map(|e| e.seg as usize)
    };
    (g.op == DevOp::MoeGroupGluGemmaPfW8a8 as u16
        && d.op == DevOp::MoeGroupDownGemmaPfW8a8 as u16
        && [aq.xq, aq.a_scale] == [g.x, g.ascale]
        && [aq.gate, aq.up, aq.t5, aq.t6, aq.t7]
            .iter()
            .all(|&t| t == none)
        && [aq.m, aq.k] == [program.t, hidden]
        && bytes(aq.x) >= tokens * u64::from(hidden) * 2
        && (prologue.is_some()
            || (aq_segments().next().is_some() && aq_segments().all(|s| s < segment)))
        && entries.iter().all(|e| members.contains(&(e.inst as usize)))
        && entries.iter().map(|e| e.inst as usize).max() == Some(glu + 3)
        && program
            .stream
            .iter()
            .all(|e| members.contains(&(e.inst as usize)) == (e.seg as usize == segment))
        && [q.x, q.xq, q.a_scale] == [g.fu, d.fu, d.fscale]
        && q.k == inter
        && [g.meta, g.row_token] == [align.meta, align.row_token]
        && [d.ewt, d.meta, d.row_partidx, d.row_gate, d.est]
            == [g.ewt, align.meta, align.row_partidx, align.row_gate, g.est]
        && [d.hidden, d.inter, d.n_exp] == [hidden, inter, experts]
        && [align.rows, align.n_exp, align.k] == [program.t, experts, TAIL_TOP_K]
        && pf_tail.tokens == program.t
        && experts > 0
        && inter > 0
        && inter % 16 == 0
        && inter <= 96 * 8
        && hidden % 16 == 0
        && hidden <= TAIL_MAX_HIDDEN
        && g.act <= 1
        && capacity > 0
        && capacity <= u64::from(u32::MAX)
        && align_fits(tokens, TAIL_TOP_K, experts, capacity)
        && bytes(g.ewt) >= u64::from(experts) * 16
        && bytes(g.est) == u64::from(experts) * 16
        && bytes(g.meta) >= (3 * u64::from(experts) + 1) * 4
        && [g.row_token, d.row_partidx, d.row_gate, d.fscale]
            .iter()
            .all(|&t| bytes(t) >= capacity * 4)
        && bytes(g.x) >= tokens * u64::from(hidden)
        && bytes(g.ascale) >= tokens * 4
        && bytes(d.part) >= tokens * u64::from(TAIL_TOP_K) * 4)
        .then(|| MoeLtSegment {
            glu,
            down: glu + 2,
            hidden,
            inter,
            experts,
            act: g.act,
            capacity: capacity as u32,
            average_rows: (tokens * u64::from(TAIL_TOP_K) / u64::from(experts)) as u32,
            handles: [
                g.ewt,
                g.meta,
                g.row_token,
                d.row_partidx,
                d.row_gate,
                g.x,
                g.fu,
                d.part,
            ],
            norm: None,
            tail: None,
            pf_tail: Some(pf_tail),
            shared_sum: None,
            fp8: Some(Fp8Ops {
                quant: Some(glu + 1),
                handles: [g.ascale, g.est, d.fscale],
                decode_rows: 0,
            }),
            fp8_blk: None,
            prologue,
        })
}

/// The router prologue ending at the W8A8 GLU `glu`: `[RmsNorm, MoeRouterGemmaPf,
/// MoeAlignGemmaPf, QuantFp8]` over the program's rows, feeding the GLU's activation, align
/// tables and scales. The route's kernels cover at most 256 experts and top-k <= 32.
fn route_prologue(program: &DevProg, tensors: &[DevTensor], glu: usize) -> Option<Prologue> {
    let insts = &program.insts;
    let norm = glu.checked_sub(4)?;
    let (n, r, a, q, g) = (
        insts.get(norm)?.as_rms_norm()?,
        insts.get(norm + 1)?.as_moe_router_gemma_pf()?,
        insts.get(norm + 2)?.as_moe_align_gemma()?,
        insts.get(norm + 3)?.as_quant_fp8()?,
        insts.get(glu)?.as_moe_group_glu_gemma_pf()?,
    );
    let bytes = |handle: u16| tensors.get(handle as usize).map_or(0, |t| t.bytes);
    let none = packet::dev::TENSOR_NONE16;
    let rows = program.t;
    let [hidden, experts] = [g.hidden, g.n_exp];
    let top_k = a.k;
    let row_bytes = u64::from(rows) * u64::from(hidden) * 2;
    ([n.rows, n.feat, n.flags] == [rows, hidden, 0]
        // i[7] = 1 is the (1 + w) norm-weight offset, which plow_moe_lt_route_pre does not apply.
        && n.norm_offset == 0
        && n.xq == none
        && n.ascale == none
        && n.x == r.resid
        && [r.hidden, r.n_exp, r.k, r.rows] == [hidden, experts, top_k, rows]
        && [a.rows, a.n_exp] == [rows, experts]
        && a.table == r.table
        && [a.meta, a.row_token] == [g.meta, g.row_token]
        && q.x == n.out
        && [q.xq, q.a_scale] == [g.x, g.ascale]
        && [q.m, q.k] == [rows, hidden]
        && q.gate == none
        && q.up == none
        && (1..=256).contains(&experts)
        && (1..=32).contains(&top_k)
        && hidden % 8 == 0
        && [n.x, n.out].iter().all(|&t| bytes(t) >= row_bytes)
        && bytes(n.gamma) >= u64::from(hidden) * 2
        && bytes(r.table) >= u64::from(rows) * u64::from(top_k) * 8
        && bytes(r.proj) >= u64::from(experts) * u64::from(hidden) * 2
        && bytes(r.scale) >= u64::from(hidden) * 2
        && bytes(r.per_expert_scale) >= u64::from(experts) * 2)
        .then(|| Prologue {
            norm,
            handles: [
                n.x,
                n.gamma,
                n.out,
                q.xq,
                q.a_scale,
                r.table,
                r.proj,
                r.scale,
                r.per_expert_scale,
            ],
            rows,
            top_k,
            norm_eps_bits: n.eps_bits,
            root_bits: r.root_bits,
            router_eps_bits: r.eps_bits,
        })
}

/// The decode twin of [`segments`]: a `MOE_DECODE_CUBLASLT` segment holds the layer's
/// `MoeExpertGluNormGemma` + `MoeExpertDownGemma` pair on a rung at or above the grouped arm's
/// threshold, preceded by the align op whose tables the route reads.
pub(super) fn decode_segments(
    program: &DevProg,
    tensors: &[DevTensor],
    roles: &[u8],
) -> Result<Vec<Option<MoeLtSegment>>> {
    let fail = || RuntimeError::Rejected("invalid packet-declared MoE decode segment".into());
    let count = program.gq_seg_ofs.len().checked_sub(1).ok_or_else(fail)?;
    if roles.len() != count {
        return Err(fail());
    }
    let rows = packet::devbuild::program_rows(program.t);
    let mut routes = vec![None; count];
    for (segment, bounds) in program.gq_seg_ofs.windows(2).enumerate() {
        if roles[segment] != plow_asset::segment_roles::MOE_DECODE_CUBLASLT {
            continue;
        }
        let entries = program
            .gq_stream
            .get(bounds[0] as usize..bounds[1] as usize)
            .ok_or_else(fail)?;
        let glu = entries.first().ok_or_else(fail)?.inst as usize;
        let down = glu + 1;
        let (Some(align), Some(g), Some(d)) = (
            glu.checked_sub(1)
                .and_then(|i| program.insts.get(i))
                .and_then(|d| d.as_moe_align_gemma()),
            program
                .insts
                .get(glu)
                .and_then(|d| d.as_moe_expert_glu_gemma()),
            program
                .insts
                .get(down)
                .and_then(|d| d.as_moe_expert_down_gemma()),
        ) else {
            return Err(fail());
        };
        let [k, inter, hidden, experts] = [g.k, g.inter, g.hidden, g.n_exp];
        let min = g.group_min_rows;
        let bytes = |handle: u16| tensors.get(handle as usize).map_or(0, |t| t.bytes);
        let fp8 = g.op == DevOp::MoeExpertGluGemmaFp8 as u16;
        let capacity = (bytes(g.fu) / (u64::from(inter.max(1)) * 2))
            .min(u64::from(rows) * u64::from(k) + u64::from(experts) * ALIGN_PAD);
        let none = packet::dev::TENSOR_NONE16;
        let row_bytes = u64::from(rows) * u64::from(hidden) * 2;
        let last = entries
            .iter()
            .map(|e| e.inst as usize)
            .max()
            .ok_or_else(fail)?;
        let members = glu..=last;
        let tail = match last - down {
            0 => None,
            2 => Some(
                decode_tail(program, tensors, down, rows, hidden, fp8, false).ok_or_else(fail)?,
            ),
            3 if fp8 => Some(
                decode_tail(program, tensors, down, rows, hidden, true, true).ok_or_else(fail)?,
            ),
            _ => return Err(fail()),
        };
        let common_bad = entries
            .iter()
            .any(|e| !members.contains(&(e.inst as usize)))
            || program
                .stream
                .iter()
                .any(|e| members.contains(&(e.inst as usize)) != (e.seg as usize == segment))
            || tail.is_some_and(|t| {
                let c = program.insts[t.combine]
                    .as_moe_combine_gemma()
                    .expect("validated MoeCombine");
                c.part != d.part || [c.k, c.rows] != [k, g.batch_rows] || k != TAIL_TOP_K
            })
            || [align.rows, align.n_exp, align.k, align.min_rows] != [rows, experts, k, min]
            || min == 0
            || rows < min
            || [
                align.meta,
                align.row_token,
                align.row_partidx,
                align.row_gate,
            ] != [g.meta, g.row_token, d.row_partidx, d.row_gate]
            || [d.fu, d.table, d.ewt, d.meta] != [g.fu, g.table, g.ewt, g.meta]
            || [
                d.k,
                d.hidden,
                d.inter,
                d.n_exp,
                d.batch_rows,
                d.group_min_rows,
            ] != [k, hidden, inter, experts, g.batch_rows, min]
            || g.batch_rows != if rows > 1 { rows } else { 0 }
            || k == 0
            || experts == 0
            || inter == 0
            || hidden == 0
            || capacity == 0
            || capacity > u64::from(u32::MAX)
            || !align_fits(u64::from(rows), k, experts, capacity)
            || bytes(g.ewt) < u64::from(experts) * 16
            || bytes(g.meta) < (3 * u64::from(experts) + 1) * 4
            || [g.row_token, d.row_partidx, d.row_gate]
                .iter()
                .any(|&t| bytes(t) < capacity * 4)
            || bytes(g.x) < row_bytes
            || bytes(d.part) < row_bytes * u64::from(k) * 2;
        if fp8 {
            if common_bad
                || d.op != DevOp::MoeExpertDownGemmaFp8 as u16
                || [
                    g.fu,
                    g.x,
                    g.ewt,
                    g.gamma_or_est,
                    g.meta,
                    g.row_token,
                    d.part,
                    d.est,
                    d.row_partidx,
                    d.row_gate,
                ]
                .contains(&none)
                || d.est != g.gamma_or_est
                || g.act_fp8 > 1
                || inter % 16 != 0
                || inter > 96 * 8
                || hidden % 16 != 0
                || hidden > TAIL_MAX_HIDDEN
                || bytes(g.gamma_or_est) != u64::from(experts) * 16
            {
                return Err(fail());
            }
            routes[segment] = Some(MoeLtSegment {
                glu,
                down,
                hidden,
                inter,
                experts,
                act: g.act_fp8,
                capacity: capacity as u32,
                average_rows: ((u64::from(rows) * u64::from(k)) / u64::from(experts)).max(1) as u32,
                handles: [
                    g.ewt,
                    g.meta,
                    g.row_token,
                    d.row_partidx,
                    d.row_gate,
                    g.x,
                    g.fu,
                    d.part,
                ],
                norm: None,
                tail,
                pf_tail: None,
                shared_sum: None,
                fp8: Some(Fp8Ops {
                    quant: None,
                    handles: [none, g.gamma_or_est, none],
                    decode_rows: rows,
                }),
                fp8_blk: None,
                prologue: None,
            });
            continue;
        }
        let has_norm = g.op == DevOp::MoeExpertGluNormGemma as u16;
        let no_norm = g.op == DevOp::MoeExpertGluGemma as u16;
        let fp8_blk = (no_norm && g.gamma_or_est != none && d.est == g.gamma_or_est)
            .then_some(g.gamma_or_est);
        if common_bad
            || !(has_norm || no_norm)
            || d.op != DevOp::MoeExpertDownGemma as u16
            || [
                g.fu,
                g.x,
                g.ewt,
                g.meta,
                g.row_token,
                d.part,
                d.row_partidx,
                d.row_gate,
            ]
            .contains(&none)
            || (has_norm
                && ([g.gamma_or_est, g.xn_scratch].contains(&none)
                    || bytes(g.xn_scratch) < row_bytes
                    || bytes(g.gamma_or_est) < u64::from(hidden) * 2))
            || (no_norm && g.gamma_or_est != d.est)
            || fp8_blk.is_some_and(|est| {
                bytes(est) < u64::from(experts) * 16 || inter % 128 != 0 || hidden % 128 != 0
            })
            || g.act_bf16 > 1
            || inter % 8 != 0
            || hidden % 8 != 0
        {
            return Err(fail());
        }
        routes[segment] = Some(MoeLtSegment {
            glu,
            down,
            hidden,
            inter,
            experts,
            act: g.act_bf16,
            capacity: capacity as u32,
            average_rows: ((u64::from(rows) * u64::from(k)) / u64::from(experts)).max(1) as u32,
            handles: [
                g.ewt,
                g.meta,
                g.row_token,
                d.row_partidx,
                d.row_gate,
                if has_norm { g.xn_scratch } else { g.x },
                g.fu,
                d.part,
            ],
            norm: has_norm.then_some(Norm {
                x: g.x,
                gamma: g.gamma_or_est,
                rows,
                eps_bits: g.eps_bits,
            }),
            tail,
            pf_tail: None,
            shared_sum: None,
            fp8: None,
            fp8_blk,
            prologue: None,
        });
    }
    Ok(routes)
}

/// The `MoeCombineNormGemma` + in-place `NormResidualNorm` pair right after a decode down op,
/// on the residual stream `x` the GLU read (checked by the caller through the combine's `part`).
fn decode_tail(
    program: &DevProg,
    tensors: &[DevTensor],
    down: usize,
    rows: u32,
    hidden: u32,
    fp8: bool,
    with_quant: bool,
) -> Option<Tail> {
    let (c, n) = (
        program.insts.get(down + 1)?.as_moe_combine_gemma()?,
        program.insts.get(down + 2)?.as_norm_residual_norm()?,
    );
    let x = if fp8 {
        n.resid
    } else {
        program.insts[down - 1].as_moe_expert_glu_gemma()?.x
    };
    let none = packet::dev::TENSOR_NONE16;
    let bytes = |handle: u16| tensors.get(handle as usize).map_or(0, |t| t.bytes);
    let row_bytes = u64::from(rows) * u64::from(hidden) * 2;
    let weight = |handle: u16| handle == none || bytes(handle) >= u64::from(hidden) * 2;
    let quant = if with_quant {
        let q = program.insts.get(down + 3)?.as_quant_fp8()?;
        let ok = q.x == n.out
            && q.xq != none
            && q.a_scale != none
            && q.gate == none
            && q.up == none
            && [q.m, q.k] == [rows, hidden]
            && bytes(q.xq) >= u64::from(rows) * u64::from(hidden)
            && bytes(q.a_scale) >= u64::from(rows) * 4;
        if !ok {
            return None;
        }
        Some((down + 3, q.xq, q.a_scale))
    } else {
        None
    };
    (c.op == DevOp::MoeCombineNormGemma as u16
        && x != none
        && c.hidden == hidden
        && hidden <= TAIL_MAX_HIDDEN
        && [n.rows, n.feat] == [rows, hidden]
        && [n.resid, n.a, n.b] == [x, x, c.out]
        && ![c.out, c.resid, c.gamma, n.out].contains(&none)
        && [c.out, c.resid, n.out, x]
            .iter()
            .all(|&t| bytes(t) >= row_bytes)
        && bytes(c.gamma) >= u64::from(hidden) * 2
        && weight(n.gamma_b)
        && weight(n.gamma_n))
    .then(|| Tail {
        combine: down + 1,
        nrn: down + 2,
        quant,
        x,
        handles: [n.out, c.out, c.resid, c.gamma, n.gamma_b, n.gamma_n],
        eps_comb_bits: c.eps_bits,
        eps_bits: n.eps_bits,
        scale_bits: n.scale_bits,
    })
}

/// The `MoeCombineNormGemmaPf` right after a prefill down op, on that op's `part`
/// (`plow_moe_lt_combine_pf` runs it from the down rows).
fn prefill_tail(program: &DevProg, tensors: &[DevTensor], down: usize) -> Option<PfTail> {
    let (d, c) = (
        program.insts[down].as_moe_group_down_gemma_pf()?,
        program.insts.get(down + 1)?.as_moe_combine_gemma()?,
    );
    let none = packet::dev::TENSOR_NONE16;
    let bytes = |handle: u16| tensors.get(handle as usize).map_or(0, |t| t.bytes);
    let [hidden, k, tokens] = [c.hidden, c.k, c.rows];
    let row_bytes = u64::from(tokens) * u64::from(hidden) * 2;
    (c.op == DevOp::MoeCombineNormGemmaPf as u16
        && c.part == d.part
        && hidden == d.hidden
        && k == TAIL_TOP_K
        && tokens > 0
        && ![c.out, c.resid, c.gamma].contains(&none)
        && bytes(c.out) >= row_bytes
        && bytes(c.resid) >= row_bytes
        && bytes(c.gamma) >= u64::from(hidden) * 2)
        .then(|| PfTail {
            combine: down + 1,
            handles: [c.out, c.resid, c.gamma],
            tokens,
            eps_bits: c.eps_bits,
        })
}

#[derive(Clone, Copy)]
pub(super) struct PrefillRouter {
    pub(super) topk: KernelFn,
    pub(super) align: KernelFn,
    pub(super) parallel_align: bool,
}

/// Glue kernels, scratch and device-side group tables shared by every route of an engine.
pub(super) struct MoeLt {
    be: Arc<CudaBackend>,
    lt: Arc<Lt>,
    _module: Arc<DecodeModule>,
    setup: KernelFn,
    gather: KernelFn,
    glu: KernelFn,
    scatter: KernelFn,
    /// ABI 2 objects only; the decode route needs it.
    norm: Option<KernelFn>,
    /// ABI 3: the decode route's setup + norm + gather in one launch.
    norm_gather: Option<KernelFn>,
    /// ABI 4: a decode segment's layer tail in place of the scatter.
    combine_nrn: Option<KernelFn>,
    /// ABI 5: a prefill segment's combine in place of the scatter (gather + inverse row map).
    gather_inv: Option<KernelFn>,
    combine_pf: Option<KernelFn>,
    /// ABI 6, the W8A8 prefill chain: setup, gather, scaled GLU + re-quantization, combine.
    fp8_glue: Option<[KernelFn; 4]>,
    /// ABI 7, a router prologue: norm + quant + router operand, top-k, align.
    route_glue: Option<[KernelFn; 3]>,
    /// ABI 8, the W8A8 decode chain: setup + quant, combine + NRN, scatter fallback.
    fp8_dec_glue: Option<[KernelFn; 3]>,
    /// ABI 9, W8A8 decode combine + NRN + next-layer QuantFp8 fused in one launch.
    combine_nrn8_quant: Option<KernelFn>,
    /// ABI 10, compact active-expert BF16 decode GLU + DOWN (replaces 6-kernel cuBLASLt chain).
    bf16_dec_compact: Option<[KernelFn; 2]>,
    /// ABI 11, fused 1-CTA Qwen4 softmax top-k + shared-expert sigmoid gate + compact align.
    qwen4_route_align: Option<KernelFn>,
    /// ABI 12, fused Tensor-Core Qwen4 HC Down+SiLU+Inj, SiLU+Inj, and Up+Sigmoid+Mix.
    qwen4_hc_fused: Option<[KernelFn; 3]>,
    /// ABI 13, fused Qwen4 GDN decode (Conv+Step[+GatedNorm]), standalone GatedNorm, and QSA prep.
    qwen4_gdn_qsa_fused: Option<[KernelFn; 3]>,
    qwen4_gdn_fused_r4: Option<KernelFn>,
    qwen4_gdn_fused_b1_cluster: Option<KernelFn>,
    /// ABI 14, block-128 FP8 MoE compact decode/short-prefill (glu, down) + active-expert dequant.
    fp8_blk_kernels: Option<[KernelFn; 3]>,
    /// Optional CUDA 13.4 grouped BLK128x128 x VEC128 FP8 MoE prefill glue (setup, gather_quant, glu_quant).
    fp8_blk_pf_kernels: Option<[KernelFn; 3]>,
    fp8_blk_pf_sum: Option<[KernelFn; 2]>,
    /// True when `plow_moe_lt_sum_shared_pf` takes `(meta, n_exp)` for ragged live-token bounding (ABI >= 17).
    fp8_blk_pf_sum_live: bool,
    /// Optional standalone zero-spill QSA prefill TC8 kernel (`plow_qwen4_qsa_prefill_tc8`).
    qwen4_qsa_pf: Option<KernelFn>,
    qwen4_qsa_idx_pf: Option<KernelFn>,
    qwen4_qsa_topk_pf: Option<KernelFn>,
    /// Optional standalone Hopper WGMMA Qwen4Hc mode=7 (up+mix) prefill kernel (`plow_qwen4_hc_up_mix_pf`).
    qwen4_hc_up_mix_pf: Option<KernelFn>,
    /// Optional Hopper skinny BF16 GEMM kernel (`plow_bf16_skinny_gemm`) for M = 2..32 decode.
    bf16_skinny_gemm: Option<KernelFn>,
    /// Optional intra-CTA 4-warp split-K Hopper BF16 TC GEMM (`plow_bf16_intra_splitk`) for o_proj M = 2..16 & router M = 16..32.
    bf16_intra_splitk: Option<KernelFn>,
    /// Optional wide-N PDL BF16 skinny GEMM (`plow_bf16_qkv_skinny`) for qkvzab/qkvi M = 4..32.
    bf16_qkv_skinny: Option<KernelFn>,
    /// Optional zero-spill pure-FP8 MoE decode pair (`dec_glu_pure`, `dec_down_pure`) when shared runs on aux_stream.
    fp8_blk_pure: Option<[KernelFn; 2]>,
    /// Low-SMEM (`~31 KB`) pure-FP8 MoE decode GLU for `B <= 8` (+40 KB L1/SM).
    fp8_blk_glu_lo: Option<KernelFn>,
    /// Optional PDL-enabled standalone 4-CTA/SM BF16 M=1 GEMV (`plow_bf16_gemv1`).
    bf16_gemv1: Option<KernelFn>,
    /// Optional standalone PDL Qwen4 HC post-inject+norm (`mode=10`, `mode=12`).
    qwen4_hc_post: Option<[KernelFn; 2]>,
    qwen4_embed_expand: Option<KernelFn>,
    qwen4_ple_dec: Option<KernelFn>,
    pub(super) prefill_router: Option<PrefillRouter>,
    /// Optional standalone 4-CTA/SM PDL QSA decode kernels (idx_scores, idx_topk, attend8, merge_gate).
    qwen4_qsa_dec: Option<[KernelFn; 4]>,
    qwen4_qsa_dec_b1: Option<KernelFn>,
    /// Optional dual-stream aux kernels for concurrent Qwen4 E4M3 X quant, shared expert, and HcInj.
    qwen4_quant_x_e4m3: Option<KernelFn>,
    qwen4_shared_expert: Option<[KernelFn; 2]>,
    qwen4_hc_inj_only: Option<KernelFn>,
    qwen4_hc_down_silu_tc: Option<KernelFn>,
    /// Auxiliary stream and events for graph-captured multi-stream overlap (shared expert / HcInj).
    aux_stream: CudaStream,
    hc_fork_ev: CudaEvent,
    moe_fork_ev: CudaEvent,
    xq_ev: CudaEvent,
    join_ev: CudaEvent,
    /// Whether this cubin exports `plow_pdl_wait_1` (enables Hopper PDL on decode kernels).
    pdl: bool,
    /// Lazy BF16 workspace `(buf, ptr_table)` reused across layers when falling back to dequant.
    fp8_blk_ws: std::sync::OnceLock<(DeviceMem, DeviceMem)>,
    /// Lazy scratch `(mem, s_off, xs_buf, fus_buf)` for native grouped BLK128x128 FP8 prefill:
    /// `mem.base` holds `s_ptrs[4 * E]` (`[w_glu_s | x_s | w_dn_s | fu_s]`).
    fp8_blk_pf_scratch: std::sync::OnceLock<(DeviceMem, u64, u64, u64)>,
    /// W8A8 decode scratch: `[xq (rows*H) | ascale (rows*4) | fs (capacity*4)]` (16-byte aligned).
    fp8_dec_scratch: Option<(DeviceMem, u64, u64)>,
    fp8_dec_rows: u32,
    fp8_dec_capacity: u32,
    /// A router prologue's bf16 operand rows then its f32 logits, for `route_rows` rows.
    route_scratch: Option<DeviceMem>,
    route_rows: u32,
    /// e4m3 grouped matmuls (a W8A8 packet); fixed per engine.
    fp8: bool,
    blocks: u32,
    hidden: u32,
    inter: u32,
    experts: u32,
    /// `xs` (the gathered input; reused as the down output once gate|up consumed it) and `gu`.
    xs: DeviceMem,
    gu: DeviceMem,
    /// i32 `[rows | 2I | H | I] x experts`, then u64 `[xs | gu | fu | dn] x experts`.
    tables: DeviceMem,
    /// Per expert-weight table: device `[gate_up | down] x experts` matrix pointers.
    weights: std::sync::Mutex<std::collections::HashMap<u64, Arc<DeviceMem>>>,
    plans: std::sync::Mutex<std::collections::HashMap<(u32, u32, bool), [Arc<GroupedPlan>; 2]>>,
}

pub(super) struct MoeLtRoute {
    owner: Arc<MoeLt>,
    plans: Option<[Arc<GroupedPlan>; 2]>,
    weights: Arc<DeviceMem>,
    fp8_blk_scales: Option<Arc<DeviceMem>>,
    /// True when the last expert slot (`experts - 1`) is an unquantized BF16 shared expert.
    fp8_blk_shared_bf16: bool,
    /// True when `aux_stream` pre-quantizes `x` into `o.xs` (`o.xq_ev`) before `dec_glu`.
    aux_wait_xq: bool,
    /// True when `replace_qwen4_route_align` pre-quantizes `x` into `o.xs` (`xq_buf`) before `dec_glu`.
    route_align_xq: bool,
    /// True when `aux_stream` runs the shared expert concurrently (`o.join_ev`) until `dec_down`.
    aux_wait_shared: bool,
    /// True when `B <= 8` on the pure-FP8 MoE decode route (uses low-SMEM `dec_glu_pure_lo`).
    aux_lo_smem: bool,
    /// True when `plans` use native CUDA 13.4 grouped `BLK128x128_32F x VEC128_32F` FP8 matmuls.
    fp8_blk_grouped: bool,
    /// Inverse gather and shared combine, output and shared tensor, rows, capacity.
    shared_sum: Option<([KernelFn; 2], u64, u64, u32, u32)>,
    /// Decode: `(x, gamma, rows, eps)` of the staged norm.
    norm: Option<(u64, u64, u32, f32)>,
    /// Decode: the layer tail's `x`, `[hn, comb, h1, g_pf2, g_po, gn]`, optional fused
    /// next-layer `(xq, ascale)` (ABI 9), and `(eps_comb, eps, scale)`.
    tail: Option<(u64, [u64; 6], Option<(u64, u64)>, [f32; 3])>,
    /// Prefill: the combine's `[out, h1, gamma]`, tokens, gathered-row capacity and eps.
    pf_tail: Option<([u64; 3], u32, u32, f32)>,
    /// W8A8: `[ascale, est, fs]` (for decode only `est` is populated from the packet; `xq`,
    /// `ascale`, `fs` come from `owner.fp8_dec_scratch`).
    fp8: Option<[u64; 3]>,
    /// W8A8 decode only: `(rows, capacity)` of the rung.
    fp8_decode: Option<(u32, u32)>,
    prologue: Option<RoutePrologue>,
    meta: u64,
    row_token: u64,
    row_partidx: u64,
    row_gate: u64,
    xn2: u64,
    fu: u64,
    part: u64,
    act: u32,
    experts: u32,
    average_rows: u32,
}

pub(super) struct Qwen4RouteAlignRoute {
    be: Arc<CudaBackend>,
    kernel: KernelFn,
    pdl: bool,
    meta: u64,
    row_token: u64,
    row_partidx: u64,
    row_gate: u64,
    rlogit: u64,
    x: u64,
    w_sg: u64,
    batch: u32,
    n_exp: u32,
    top_k: u32,
    hidden: u32,
    has_shared: u32,
    xq_buf: u64,
}

impl Qwen4RouteAlignRoute {
    pub(super) fn glue(&self) -> KernelFn {
        self.kernel
    }

    pub(super) fn run(&self, stream: &CudaStream) -> Result<()> {
        let arg = |value: &mut u64| (value as *mut u64).cast::<std::ffi::c_void>();
        let arg32 = |value: &mut u32| (value as *mut u32).cast::<std::ffi::c_void>();
        let (mut meta, mut row_token, mut row_partidx, mut row_gate) =
            (self.meta, self.row_token, self.row_partidx, self.row_gate);
        let (mut rlogit, mut x, mut w_sg, mut xq_buf) =
            (self.rlogit, self.x, self.w_sg, self.xq_buf);
        let (mut batch, mut n_exp, mut top_k, mut hidden, mut has_shared) = (
            self.batch,
            self.n_exp,
            self.top_k,
            self.hidden,
            self.has_shared,
        );
        let mut params = [
            arg(&mut meta),
            arg(&mut row_token),
            arg(&mut row_partidx),
            arg(&mut row_gate),
            arg(&mut rlogit),
            arg(&mut x),
            arg(&mut w_sg),
            arg32(&mut batch),
            arg32(&mut n_exp),
            arg32(&mut top_k),
            arg32(&mut hidden),
            arg32(&mut has_shared),
            arg(&mut xq_buf),
        ];
        let block = if batch > 8 { 1024 } else { GLUE_THREADS };
        self.be.launch_kernel_pdl(
            self.kernel,
            1,
            block,
            0,
            &mut params,
            Some(stream),
            self.pdl,
        )
    }
}

#[derive(Clone, Copy)]
pub(super) struct Qwen4HcAuxInj {
    inj_out: u64,
    w_inj: u64,
    k: u32,
}

pub(super) struct Qwen4MoeAuxFork {
    _weights: Arc<DeviceMem>,
    w_sh_gu_slot: u64,
    w_sh_dn_slot: u64,
    w_sg: u64,
    part: u64,
    inter: u32,
    eff_k: u32,
    act: u32,
    quant_x: bool,
}

pub(super) enum Qwen4HcFusedRoute {
    DownSiluInj {
        be: Arc<CudaBackend>,
        kernel: KernelFn,
        pdl: bool,
        u_act: u64,
        inj_out: u64,
        h_norm: u64,
        w_down: u64,
        w_inj: u64,
        batch: u32,
        lr: u32,
        hc_count: u32,
        k: u32,
        inv_hc: f32,
        grid: u32,
    },
    DownSiluTc {
        be: Arc<CudaBackend>,
        kernel: KernelFn,
        pdl: bool,
        u_act: u64,
        h_norm: u64,
        w_down: u64,
        batch: u32,
        lr: u32,
        k: u32,
        inv_hc: f32,
        grid: u32,
    },
    SiluInj {
        be: Arc<CudaBackend>,
        kernel: KernelFn,
        pdl: bool,
        u_act: u64,
        inj_out: u64,
        u_raw: u64,
        h_norm: u64,
        w_inj: u64,
        batch: u32,
        lr: u32,
        hc_count: u32,
        k: u32,
        inv_hc: f32,
        grid: u32,
    },
    UpMix {
        be: Arc<CudaBackend>,
        kernel: KernelFn,
        pdl: bool,
        mixed_out: u64,
        h_norm: u64,
        u_act: u64,
        w_up: u64,
        inj_out: u64,
        w_inj: u64,
        batch: u32,
        hidden: u32,
        lr: u32,
        hc_count: u32,
        inv_hc: f32,
        grid: u32,
        owner: Option<Arc<MoeLt>>,
        aux_inj: Option<Qwen4HcAuxInj>,
        aux_moe: Option<Qwen4MoeAuxFork>,
        defer_inj_wait: bool,
    },
}

impl Qwen4HcFusedRoute {
    pub(super) fn glue(&self) -> KernelFn {
        match self {
            Self::DownSiluInj { kernel, .. }
            | Self::DownSiluTc { kernel, .. }
            | Self::SiluInj { kernel, .. }
            | Self::UpMix { kernel, .. } => *kernel,
        }
    }

    pub(super) fn run(&self, stream: &CudaStream) -> Result<()> {
        let arg = |value: &mut u64| (value as *mut u64).cast::<std::ffi::c_void>();
        let arg32 = |value: &mut u32| (value as *mut u32).cast::<std::ffi::c_void>();
        let argf = |value: &mut f32| (value as *mut f32).cast::<std::ffi::c_void>();
        match self {
            Self::DownSiluInj {
                be,
                kernel,
                pdl,
                u_act,
                inj_out,
                h_norm,
                w_down,
                w_inj,
                batch,
                lr,
                hc_count,
                k,
                inv_hc,
                grid,
            } => {
                let (mut u_act, mut inj_out, mut h_norm, mut w_down, mut w_inj) =
                    (*u_act, *inj_out, *h_norm, *w_down, *w_inj);
                let (mut batch, mut lr, mut hc_count, mut k, mut inv_hc) =
                    (*batch, *lr, *hc_count, *k, *inv_hc);
                let mut params = [
                    arg(&mut u_act),
                    arg(&mut inj_out),
                    arg(&mut h_norm),
                    arg(&mut w_down),
                    arg(&mut w_inj),
                    arg32(&mut batch),
                    arg32(&mut lr),
                    arg32(&mut hc_count),
                    arg32(&mut k),
                    argf(&mut inv_hc),
                ];
                be.launch_kernel_pdl(
                    *kernel,
                    *grid,
                    GLUE_THREADS,
                    0,
                    &mut params,
                    Some(stream),
                    *pdl,
                )
            }
            Self::DownSiluTc {
                be,
                kernel,
                pdl,
                u_act,
                h_norm,
                w_down,
                batch,
                lr,
                k,
                inv_hc,
                grid,
            } => {
                let (mut u_act, mut h_norm, mut w_down) = (*u_act, *h_norm, *w_down);
                let (mut batch, mut lr, mut k, mut inv_hc) = (*batch, *lr, *k, *inv_hc);
                let mut params = [
                    arg(&mut u_act),
                    arg(&mut h_norm),
                    arg(&mut w_down),
                    arg32(&mut batch),
                    arg32(&mut lr),
                    arg32(&mut k),
                    argf(&mut inv_hc),
                ];
                be.launch_kernel_pdl(
                    *kernel,
                    *grid,
                    GLUE_THREADS,
                    0,
                    &mut params,
                    Some(stream),
                    *pdl,
                )
            }
            Self::SiluInj {
                be,
                kernel,
                pdl,
                u_act,
                inj_out,
                u_raw,
                h_norm,
                w_inj,
                batch,
                lr,
                hc_count,
                k,
                inv_hc,
                grid,
            } => {
                let (mut u_act, mut inj_out, mut u_raw, mut h_norm, mut w_inj) =
                    (*u_act, *inj_out, *u_raw, *h_norm, *w_inj);
                let (mut batch, mut lr, mut hc_count, mut k, mut inv_hc) =
                    (*batch, *lr, *hc_count, *k, *inv_hc);
                let mut params = [
                    arg(&mut u_act),
                    arg(&mut inj_out),
                    arg(&mut u_raw),
                    arg(&mut h_norm),
                    arg(&mut w_inj),
                    arg32(&mut batch),
                    arg32(&mut lr),
                    arg32(&mut hc_count),
                    arg32(&mut k),
                    argf(&mut inv_hc),
                ];
                be.launch_kernel_pdl(
                    *kernel,
                    *grid,
                    GLUE_THREADS,
                    0,
                    &mut params,
                    Some(stream),
                    *pdl,
                )
            }
            Self::UpMix {
                be,
                kernel,
                pdl,
                mixed_out,
                h_norm,
                u_act,
                w_up,
                inj_out,
                w_inj,
                batch,
                hidden,
                lr,
                hc_count,
                inv_hc,
                grid,
                owner,
                aux_inj,
                aux_moe,
                defer_inj_wait,
            } => {
                if let (Some(o), Some(inj)) = (owner.as_ref(), *aux_inj) {
                    let k_inj = o.qwen4_hc_inj_only.expect("checked when aux_inj is Some");
                    be.event_record(&o.hc_fork_ev, stream)?;
                    be.stream_wait_event(&o.aux_stream, &o.hc_fork_ev)?;
                    let (mut inj_o, mut hn, mut wi) = (inj.inj_out, *h_norm, inj.w_inj);
                    let (mut b, mut hc, mut kv) = (*batch, *hc_count, inj.k);
                    let inj_grid = (*batch * *hc_count).div_ceil(2);
                    let mut iparams = [
                        arg(&mut inj_o),
                        arg(&mut hn),
                        arg(&mut wi),
                        arg32(&mut b),
                        arg32(&mut hc),
                        arg32(&mut kv),
                    ];
                    be.launch_kernel(
                        k_inj,
                        inj_grid,
                        GLUE_THREADS,
                        0,
                        &mut iparams,
                        Some(&o.aux_stream),
                    )?;
                }
                let (
                    mut mixed_out_v,
                    mut h_norm_v,
                    mut u_act_v,
                    mut w_up_v,
                    mut inj_out_v,
                    mut w_inj_v,
                ) = (*mixed_out, *h_norm, *u_act, *w_up, *inj_out, *w_inj);
                let (mut batch_v, mut hidden_v, mut lr_v, mut hc_count_v, mut inv_hc_v) =
                    (*batch, *hidden, *lr, *hc_count, *inv_hc);
                let mut params = [
                    arg(&mut mixed_out_v),
                    arg(&mut h_norm_v),
                    arg(&mut u_act_v),
                    arg(&mut w_up_v),
                    arg(&mut inj_out_v),
                    arg(&mut w_inj_v),
                    arg32(&mut batch_v),
                    arg32(&mut hidden_v),
                    arg32(&mut lr_v),
                    arg32(&mut hc_count_v),
                    argf(&mut inv_hc_v),
                ];
                be.launch_kernel_pdl(
                    *kernel,
                    *grid,
                    GLUE_THREADS,
                    0,
                    &mut params,
                    Some(stream),
                    *pdl,
                )?;
                if let (Some(o), Some(mf)) = (owner.as_ref(), aux_moe.as_ref()) {
                    be.event_record(&o.moe_fork_ev, stream)?;
                    be.stream_wait_event(&o.aux_stream, &o.moe_fork_ev)?;
                    if mf.quant_x {
                        let k_qx = o.qwen4_quant_x_e4m3.expect("checked when aux_moe is Some");
                        let mut x_q = o.xs.base;
                        let mut x_s = o.xs.base + 65536;
                        let mut xv = *mixed_out;
                        let mut bv = *batch;
                        let mut qparams =
                            [arg(&mut x_q), arg(&mut x_s), arg(&mut xv), arg32(&mut bv)];
                        be.launch_kernel(
                            k_qx,
                            *batch * 4,
                            128,
                            0,
                            &mut qparams,
                            Some(&o.aux_stream),
                        )?;
                        be.event_record(&o.xq_ev, &o.aux_stream)?;
                    }
                    let [sh_glu, sh_dn] =
                        o.qwen4_shared_expert.expect("checked when aux_moe is Some");
                    let mut fu_sh = o.gu.base;
                    let mut sg_gate = o.xs.base + 65536 + 4096;
                    let mut xv = *mixed_out;
                    let mut w_gu_slot = mf.w_sh_gu_slot;
                    let mut w_sg = mf.w_sg;
                    let (mut bv, mut iv, mut hv, mut av) = (*batch, mf.inter, *hidden, mf.act);
                    let mut gparams = [
                        arg(&mut fu_sh),
                        arg(&mut sg_gate),
                        arg(&mut xv),
                        arg(&mut w_gu_slot),
                        arg(&mut w_sg),
                        arg32(&mut bv),
                        arg32(&mut iv),
                        arg32(&mut hv),
                        arg32(&mut av),
                    ];
                    be.launch_kernel_pdl(
                        sh_glu,
                        65,
                        GLUE_THREADS,
                        0,
                        &mut gparams,
                        Some(&o.aux_stream),
                        o.pdl,
                    )?;
                    let mut part = mf.part;
                    let mut w_dn_slot = mf.w_sh_dn_slot;
                    let mut ek = mf.eff_k;
                    let mut dparams = [
                        arg(&mut part),
                        arg(&mut fu_sh),
                        arg(&mut sg_gate),
                        arg(&mut w_dn_slot),
                        arg32(&mut bv),
                        arg32(&mut hv),
                        arg32(&mut iv),
                        arg32(&mut ek),
                    ];
                    let sh_dn_grid = if *batch == 1 { 128 } else { 64 };
                    be.launch_kernel_pdl(
                        sh_dn,
                        sh_dn_grid,
                        GLUE_THREADS,
                        0,
                        &mut dparams,
                        Some(&o.aux_stream),
                        o.pdl,
                    )?;
                    be.event_record(&o.join_ev, &o.aux_stream)?;
                } else if let (Some(o), Some(_)) = (owner.as_ref(), *aux_inj) {
                    be.event_record(&o.join_ev, &o.aux_stream)?;
                    if !*defer_inj_wait {
                        be.stream_wait_event(stream, &o.join_ev)?;
                    }
                }
                Ok(())
            }
        }
    }
}

pub(super) enum Qwen4HcPostRoute {
    InjectNorm {
        be: Arc<CudaBackend>,
        kernel: KernelFn,
        pdl: bool,
        h: u64,
        y: u64,
        aux: u64,
        active: u64,
        h_norm: u64,
        gamma: u64,
        batch: u32,
        f0: f32,
        eps: f32,
        wait_owner: Option<Arc<MoeLt>>,
    },
    MoeSumInjectNorm {
        be: Arc<CudaBackend>,
        kernel: KernelFn,
        pdl: bool,
        h: u64,
        part: u64,
        aux: u64,
        active: u64,
        h_norm: u64,
        gamma: u64,
        batch: u32,
        top_k: u32,
        f0: f32,
        eps: f32,
    },
    EmbedExpand {
        be: Arc<CudaBackend>,
        kernel: KernelFn,
        pdl: bool,
        h: u64,
        x_embed: u64,
        table: u64,
        ids: u64,
        active: u64,
        h_norm: u64,
        gamma: u64,
        rows: u32,
        hidden: u32,
        hc_count: u32,
        scale: f32,
        eps: f32,
        offset: f32,
    },
    PleDecodeFused {
        be: Arc<CudaBackend>,
        kernel: KernelFn,
        pdl: bool,
        h: u64,
        h_norm: u64,
        history: u64,
        k_raw: u64,
        v_in: u64,
        g_k: u64,
        g_q: u64,
        g_gv: u64,
        w_conv: u64,
        g_hc: u64,
        active: u64,
        rows: u32,
        hc_count: u32,
        conv_w: u32,
        dilation: u32,
        eps_k: f32,
        off_k: f32,
        eps_q: f32,
        off_q: f32,
        ple_scale: f32,
        ple_eps: f32,
        eps_gv: f32,
        off_gv: f32,
        eps_hc: f32,
        off_hc: f32,
    },
}

impl Qwen4HcPostRoute {
    pub(super) fn glue(&self) -> KernelFn {
        match self {
            Self::InjectNorm { kernel, .. }
            | Self::MoeSumInjectNorm { kernel, .. }
            | Self::EmbedExpand { kernel, .. }
            | Self::PleDecodeFused { kernel, .. } => *kernel,
        }
    }

    pub(super) fn run(&self, stream: &CudaStream) -> Result<()> {
        let arg = |value: &mut u64| (value as *mut u64).cast::<std::ffi::c_void>();
        let arg32 = |value: &mut u32| (value as *mut u32).cast::<std::ffi::c_void>();
        let argf = |value: &mut f32| (value as *mut f32).cast::<std::ffi::c_void>();
        match *self {
            Self::InjectNorm {
                ref be,
                kernel,
                pdl,
                mut h,
                mut y,
                mut aux,
                mut active,
                mut h_norm,
                mut gamma,
                mut batch,
                mut f0,
                mut eps,
                ref wait_owner,
            } => {
                if let Some(o) = wait_owner {
                    be.stream_wait_event(stream, &o.join_ev)?;
                }
                let mut params = [
                    arg(&mut h),
                    arg(&mut y),
                    arg(&mut aux),
                    arg(&mut active),
                    arg(&mut h_norm),
                    arg(&mut gamma),
                    arg32(&mut batch),
                    argf(&mut f0),
                    argf(&mut eps),
                ];
                be.launch_kernel_pdl(
                    kernel,
                    batch * 4,
                    GLUE_THREADS,
                    0,
                    &mut params,
                    Some(stream),
                    pdl,
                )
            }
            Self::MoeSumInjectNorm {
                ref be,
                kernel,
                pdl,
                mut h,
                mut part,
                mut aux,
                mut active,
                mut h_norm,
                mut gamma,
                mut batch,
                mut top_k,
                mut f0,
                mut eps,
            } => {
                let mut params = [
                    arg(&mut h),
                    arg(&mut part),
                    arg(&mut aux),
                    arg(&mut active),
                    arg(&mut h_norm),
                    arg(&mut gamma),
                    arg32(&mut batch),
                    arg32(&mut top_k),
                    argf(&mut f0),
                    argf(&mut eps),
                ];
                be.launch_kernel_pdl(
                    kernel,
                    batch * 4,
                    GLUE_THREADS,
                    0,
                    &mut params,
                    Some(stream),
                    pdl,
                )
            }
            Self::EmbedExpand {
                ref be,
                kernel,
                pdl,
                mut h,
                mut x_embed,
                mut table,
                mut ids,
                mut active,
                mut h_norm,
                mut gamma,
                mut rows,
                mut hidden,
                mut hc_count,
                mut scale,
                mut eps,
                mut offset,
            } => {
                let mut params = [
                    arg(&mut h),
                    arg(&mut x_embed),
                    arg(&mut table),
                    arg(&mut ids),
                    arg(&mut active),
                    arg(&mut h_norm),
                    arg(&mut gamma),
                    arg32(&mut rows),
                    arg32(&mut hidden),
                    arg32(&mut hc_count),
                    argf(&mut scale),
                    argf(&mut eps),
                    argf(&mut offset),
                ];
                be.launch_kernel_pdl(
                    kernel,
                    rows,
                    GLUE_THREADS,
                    0,
                    &mut params,
                    Some(stream),
                    pdl,
                )
            }
            Self::PleDecodeFused {
                ref be,
                kernel,
                pdl,
                mut h,
                mut h_norm,
                mut history,
                mut k_raw,
                mut v_in,
                mut g_k,
                mut g_q,
                mut g_gv,
                mut w_conv,
                mut g_hc,
                mut active,
                mut rows,
                mut hc_count,
                mut conv_w,
                mut dilation,
                mut eps_k,
                mut off_k,
                mut eps_q,
                mut off_q,
                mut ple_scale,
                mut ple_eps,
                mut eps_gv,
                mut off_gv,
                mut eps_hc,
                mut off_hc,
            } => {
                let mut params = [
                    arg(&mut h),
                    arg(&mut h_norm),
                    arg(&mut history),
                    arg(&mut k_raw),
                    arg(&mut v_in),
                    arg(&mut g_k),
                    arg(&mut g_q),
                    arg(&mut g_gv),
                    arg(&mut w_conv),
                    arg(&mut g_hc),
                    arg(&mut active),
                    arg32(&mut rows),
                    arg32(&mut hc_count),
                    arg32(&mut conv_w),
                    arg32(&mut dilation),
                    argf(&mut eps_k),
                    argf(&mut off_k),
                    argf(&mut eps_q),
                    argf(&mut off_q),
                    argf(&mut ple_scale),
                    argf(&mut ple_eps),
                    argf(&mut eps_gv),
                    argf(&mut off_gv),
                    argf(&mut eps_hc),
                    argf(&mut off_hc),
                ];
                be.launch_kernel_pdl(
                    kernel,
                    rows * hc_count,
                    GLUE_THREADS,
                    0,
                    &mut params,
                    Some(stream),
                    pdl,
                )
            }
        }
    }
}

pub(super) struct Qwen4GdnFusedRoute {
    be: Arc<CudaBackend>,
    gdn_kernel: KernelFn,
    norm_kernel: KernelFn,
    pdl: bool,
    out_gated: u64,
    core: u64,
    qkvzab: u64,
    cw: u64,
    conv_hist: u64,
    a_log: u64,
    dt_bias: u64,
    state: u64,
    gamma: u64,
    active: u64,
    batch: u32,
    hk: u32,
    hv: u32,
    total_stride: u32,
    z_col: u32,
    a_col: u32,
    alog_f32: u32,
    fuse_norm: u32,
    scale: f32,
    gdn_eps: f32,
    norm_eps: f32,
}

impl Qwen4GdnFusedRoute {
    pub(super) fn glue(&self) -> Vec<KernelFn> {
        vec![self.gdn_kernel, self.norm_kernel]
    }

    pub(super) fn run(&self, stream: &CudaStream) -> Result<()> {
        let arg = |value: &mut u64| (value as *mut u64).cast::<std::ffi::c_void>();
        let arg32 = |value: &mut u32| (value as *mut u32).cast::<std::ffi::c_void>();
        let argf = |value: &mut f32| (value as *mut f32).cast::<std::ffi::c_void>();
        let mut out = if self.fuse_norm != 0 {
            self.out_gated
        } else {
            self.core
        };
        let (
            mut qkvzab,
            mut cw,
            mut conv_hist,
            mut a_log,
            mut dt_bias,
            mut state,
            mut gamma,
            mut active,
        ) = (
            self.qkvzab,
            self.cw,
            self.conv_hist,
            self.a_log,
            self.dt_bias,
            self.state,
            self.gamma,
            self.active,
        );
        let (
            mut batch,
            mut hk,
            mut hv,
            mut total_stride,
            mut z_col,
            mut a_col,
            mut alog_f32,
            mut fuse_norm,
        ) = (
            self.batch,
            self.hk,
            self.hv,
            self.total_stride,
            self.z_col,
            self.a_col,
            self.alog_f32,
            self.fuse_norm,
        );
        let (mut scale, mut gdn_eps, mut norm_eps) = (self.scale, self.gdn_eps, self.norm_eps);
        let v_split = if batch == 1 { 4 } else { 2 };
        let grid = if fuse_norm == 3 {
            hk * 8
        } else if fuse_norm == 2 {
            batch * hk
        } else if fuse_norm != 0 {
            batch * hv
        } else {
            batch * hv * v_split
        };
        let mut params = [
            arg(&mut out),
            arg(&mut qkvzab),
            arg(&mut cw),
            arg(&mut conv_hist),
            arg(&mut a_log),
            arg(&mut dt_bias),
            arg(&mut state),
            arg(&mut gamma),
            arg(&mut active),
            arg32(&mut batch),
            arg32(&mut hk),
            arg32(&mut hv),
            arg32(&mut total_stride),
            arg32(&mut z_col),
            arg32(&mut a_col),
            arg32(&mut alog_f32),
            arg32(&mut fuse_norm),
            argf(&mut scale),
            argf(&mut gdn_eps),
            argf(&mut norm_eps),
        ];
        self.be.launch_kernel_pdl(
            self.gdn_kernel,
            grid,
            GLUE_THREADS,
            0,
            &mut params,
            Some(stream),
            self.pdl,
        )?;
        if fuse_norm >= 2 {
            return Ok(());
        }
        let (mut out_g, mut core) = (self.out_gated, if fuse_norm != 0 { 0 } else { self.core });
        let norm_grid = if fuse_norm != 0 {
            (batch * 2 * hk * 128).div_ceil(GLUE_THREADS)
        } else {
            (batch * hv)
                .div_ceil(8)
                .max((batch * 2 * hk * 128).div_ceil(GLUE_THREADS))
        };
        let mut nparams = [
            arg(&mut out_g),
            arg(&mut core),
            arg(&mut qkvzab),
            arg(&mut conv_hist),
            arg(&mut gamma),
            arg(&mut active),
            arg32(&mut batch),
            arg32(&mut hk),
            arg32(&mut hv),
            arg32(&mut total_stride),
            arg32(&mut z_col),
            argf(&mut norm_eps),
        ];
        self.be.launch_kernel_pdl(
            self.norm_kernel,
            norm_grid,
            GLUE_THREADS,
            0,
            &mut nparams,
            Some(stream),
            self.pdl,
        )?;
        Ok(())
    }
}

pub(super) struct Qwen4QsaPrepTailRoute {
    be: Arc<CudaBackend>,
    prep_kernel: KernelFn,
    pdl: bool,
    q_out: u64,
    gate_out: u64,
    kc_out: u64,
    vc_out: u64,
    idx_q_out: u64,
    idx_k_out: u64,
    idx_tail: u64,
    qkvi: u64,
    q_norm: u64,
    k_norm: u64,
    idx_qn: u64,
    idx_kn: u64,
    cos_tab: u64,
    sin_tab: u64,
    pos_tab: u64,
    active: u64,
    batch: u32,
    stride: u32,
    ctx: u32,
    max_blks: u32,
    kv_ilv: u32,
    eps: f32,
    tail: super::cublaslt::LightRoute,
}

impl Qwen4QsaPrepTailRoute {
    pub(super) fn glue(&self) -> Vec<KernelFn> {
        let mut ks = Vec::with_capacity(1 + self.tail.launches.len());
        ks.push(self.prep_kernel);
        ks.extend(self.tail.launches.iter().map(|l| l.function));
        ks
    }

    pub(super) fn run(&self, stream: &CudaStream) -> Result<()> {
        let arg = |value: &mut u64| (value as *mut u64).cast::<std::ffi::c_void>();
        let arg32 = |value: &mut u32| (value as *mut u32).cast::<std::ffi::c_void>();
        let argf = |value: &mut f32| (value as *mut f32).cast::<std::ffi::c_void>();
        let (
            mut q_out,
            mut gate_out,
            mut kc_out,
            mut vc_out,
            mut idx_q_out,
            mut idx_k_out,
            mut idx_tail,
        ) = (
            self.q_out,
            self.gate_out,
            self.kc_out,
            self.vc_out,
            self.idx_q_out,
            self.idx_k_out,
            self.idx_tail,
        );
        let (mut qkvi, mut q_norm, mut k_norm, mut idx_qn, mut idx_kn) = (
            self.qkvi,
            self.q_norm,
            self.k_norm,
            self.idx_qn,
            self.idx_kn,
        );
        let (mut cos_tab, mut sin_tab, mut pos_tab, mut active) =
            (self.cos_tab, self.sin_tab, self.pos_tab, self.active);
        let (mut batch, mut stride, mut ctx, mut max_blks, mut kv_ilv) = (
            self.batch,
            self.stride,
            self.ctx,
            self.max_blks,
            self.kv_ilv,
        );
        let mut eps = self.eps;
        let grid = (batch * 25).div_ceil(8);
        let mut params = [
            arg(&mut q_out),
            arg(&mut gate_out),
            arg(&mut kc_out),
            arg(&mut vc_out),
            arg(&mut idx_q_out),
            arg(&mut idx_k_out),
            arg(&mut idx_tail),
            arg(&mut qkvi),
            arg(&mut q_norm),
            arg(&mut k_norm),
            arg(&mut idx_qn),
            arg(&mut idx_kn),
            arg(&mut cos_tab),
            arg(&mut sin_tab),
            arg(&mut pos_tab),
            arg(&mut active),
            arg32(&mut batch),
            arg32(&mut stride),
            arg32(&mut ctx),
            arg32(&mut max_blks),
            arg32(&mut kv_ilv),
            argf(&mut eps),
        ];
        self.be.launch_kernel_pdl(
            self.prep_kernel,
            grid,
            GLUE_THREADS,
            0,
            &mut params,
            Some(stream),
            self.pdl,
        )?;
        self.tail.run(stream)
    }
}

/// A router prologue's operands, its logits matmul and its scalars.
struct RoutePrologue {
    plan: Plan,
    /// x, gamma, xn2, xq, ascale, table, proj, rscale, pes, h2, logits.
    pointers: [u64; 11],
    rows: u32,
    top_k: u32,
    norm_eps: f32,
    root: f32,
    router_eps: f32,
}

impl MoeLt {
    pub(super) fn load(
        be: &Arc<CudaBackend>,
        lt: &Arc<Lt>,
        directories: &[&Path],
        profile: &str,
        shape: &MoeLtSegment,
        min_capacity: u32,
    ) -> Result<Arc<Self>> {
        let image = directories
            .iter()
            .find_map(|dir| std::fs::read(dir.join(OBJECT_FILE)).ok())
            .ok_or_else(|| {
                RuntimeError::Rejected(format!(
                    "the MoE cuBLASLt route needs {OBJECT_FILE} next to the packet objects"
                ))
            })?;
        let abi = plow_asset::cubin::global_u32(&image, "plow_moe_lt_abi");
        let fp8_decode_rows = shape.fp8.map_or(0, |f| f.decode_rows);
        let tail_quant = shape.tail.is_some_and(|t| t.quant.is_some());
        if profile != "sm90a"
            || plow_asset::cubin::inspect(&image).is_none_or(|i| i.sm != 90)
            || !matches!(abi, Some(1..=17))
            || (shape.experts > MAX_EXPERTS && abi < Some(10))
            || (shape.fp8.is_some() && abi < Some(6))
            || (shape.fp8_blk.is_some() && abi < Some(14))
            || (shape.prologue.is_some() && abi < Some(7))
            || (fp8_decode_rows > 0 && abi < Some(8))
            || (tail_quant && abi < Some(9))
        {
            return Err(RuntimeError::Rejected(format!(
                "{OBJECT_FILE}: not an sm90a MoE cuBLASLt glue object of ABI 1 to 17 \
                 (W8A8 needs 6, prologue 7, W8A8 decode 8, fused tail quant 9, block-128 FP8 14)"
            )));
        }
        let module = DecodeModule::load(be, &image)?;
        let function = |name: &str| be.get_function(&module, name);
        let (hidden, inter, experts) = (shape.hidden, shape.inter, shape.experts);
        let capacity = u64::from(shape.capacity.max(min_capacity));
        let xs = be.alloc(0, capacity * u64::from(hidden) * 2)?;
        let gu = be.alloc(0, capacity * u64::from(inter) * 4)?;
        let tables = be.alloc(0, u64::from(experts) * (4 * 4 + 4 * 8))?;
        let constants: Vec<i32> = [0, 2 * inter, hidden, inter]
            .into_iter()
            .flat_map(|value| std::iter::repeat_n(value as i32, experts as usize))
            .collect();
        be.upload(&tables, 0, bytemuck::cast_slice(&constants))?;
        let gather = function("plow_moe_lt_gather")?;
        let blocks = be.occupancy_blocks_per_sm(gather, GLUE_THREADS, 0)?.max(1) * be.sm_count();
        // The align pads each expert to a tile, so a bucket of T rows needs T * k <= capacity.
        let route_rows = shape
            .prologue
            .map_or(0, |p| (capacity / u64::from(p.top_k)) as u32);
        let route_scratch = shape
            .prologue
            .map(|_| {
                be.alloc(
                    0,
                    u64::from(route_rows) * (u64::from(hidden) * 2 + u64::from(experts) * 4),
                )
            })
            .transpose()?;
        let fp8_dec_rows = if fp8_decode_rows > 0 {
            fp8_decode_rows.max(128)
        } else {
            0
        };
        let fp8_dec_scratch = if fp8_dec_rows > 0 {
            let xq_bytes = (u64::from(fp8_dec_rows) * u64::from(hidden)).next_multiple_of(16);
            let ascale_bytes = (u64::from(fp8_dec_rows) * 4).next_multiple_of(16);
            let fs_bytes = (capacity * 4).next_multiple_of(16);
            let mem = be.alloc(0, xq_bytes + ascale_bytes + fs_bytes)?;
            Some((mem, xq_bytes, xq_bytes + ascale_bytes))
        } else {
            None
        };
        tracing::info!(
            scratch_mib = (xs.len + gu.len) >> 20,
            capacity,
            blocks,
            decode = shape.norm.is_some() || fp8_decode_rows > 0,
            fp8 = shape.fp8.is_some(),
            abi = ?abi,
            bf16_compact = (abi >= Some(10)),
            "MoE cuBLASLt grouped route loaded"
        );
        Ok(Arc::new(Self {
            be: Arc::clone(be),
            lt: Arc::clone(lt),
            setup: function("plow_moe_lt_setup")?,
            gather,
            glu: function("plow_moe_lt_glu")?,
            scatter: function("plow_moe_lt_scatter")?,
            norm: (abi >= Some(2))
                .then(|| function("plow_moe_lt_norm"))
                .transpose()?,
            norm_gather: (abi >= Some(3))
                .then(|| function("plow_moe_lt_norm_gather"))
                .transpose()?,
            combine_nrn: (abi >= Some(4))
                .then(|| function("plow_moe_lt_combine_nrn"))
                .transpose()?,
            gather_inv: (abi >= Some(5))
                .then(|| function("plow_moe_lt_gather_inv"))
                .transpose()?,
            combine_pf: (abi >= Some(5))
                .then(|| function("plow_moe_lt_combine_pf"))
                .transpose()?,
            fp8_glue: (abi >= Some(6))
                .then(|| -> Result<[KernelFn; 4]> {
                    Ok([
                        function("plow_moe_lt_setup8")?,
                        function("plow_moe_lt_gather8_inv")?,
                        function("plow_moe_lt_glu8")?,
                        function("plow_moe_lt_combine_pf8")?,
                    ])
                })
                .transpose()?,
            route_glue: (abi >= Some(7))
                .then(|| -> Result<[KernelFn; 3]> {
                    Ok([
                        function("plow_moe_lt_route_pre")?,
                        function("plow_moe_lt_route_topk")?,
                        function("plow_moe_lt_route_align")?,
                    ])
                })
                .transpose()?,
            fp8_dec_glue: (abi >= Some(8))
                .then(|| -> Result<[KernelFn; 3]> {
                    Ok([
                        function("plow_moe_lt_quant8")?,
                        function("plow_moe_lt_combine_nrn8")?,
                        function("plow_moe_lt_scatter8")?,
                    ])
                })
                .transpose()?,
            combine_nrn8_quant: (abi >= Some(9))
                .then(|| function("plow_moe_lt_combine_nrn8_quant"))
                .transpose()?,
            bf16_dec_compact: (abi >= Some(10))
                .then(|| {
                    Ok::<_, RuntimeError>([
                        function("plow_moe_lt_bf16_dec_glu")?,
                        function("plow_moe_lt_bf16_dec_down")?,
                    ])
                })
                .transpose()?,
            qwen4_route_align: (abi >= Some(11))
                .then(|| function("plow_moe_lt_qwen4_route_align"))
                .transpose()?,
            qwen4_hc_fused: (abi >= Some(12))
                .then(|| {
                    Ok::<_, RuntimeError>([
                        function("plow_qwen4_hc_down_silu_inj")?,
                        function("plow_qwen4_hc_silu_inj")?,
                        function("plow_qwen4_hc_up_mix")?,
                    ])
                })
                .transpose()?,
            qwen4_gdn_qsa_fused: (abi >= Some(13))
                .then(|| {
                    Ok::<_, RuntimeError>([
                        function("plow_qwen4_gdn_fused_dec")?,
                        function("plow_qwen4_gdn_gated_norm")?,
                        function("plow_qwen4_qsa_prep_dec")?,
                    ])
                })
                .transpose()?,
            qwen4_gdn_fused_r4: (abi >= Some(14))
                .then(|| function("plow_qwen4_gdn_fused_dec_r4").ok())
                .flatten(),
            qwen4_gdn_fused_b1_cluster: (abi >= Some(14))
                .then(|| function("plow_qwen4_gdn_fused_dec_b1_cluster").ok())
                .flatten(),
            fp8_blk_kernels: (abi >= Some(14))
                .then(|| {
                    Ok::<_, RuntimeError>([
                        function("plow_moe_lt_fp8blk_dec_glu")?,
                        function("plow_moe_lt_fp8blk_dec_down")?,
                        function("plow_moe_lt_fp8blk_dequant_experts")?,
                    ])
                })
                .transpose()?,
            fp8_blk_pf_kernels: (abi >= Some(14))
                .then(|| {
                    Some([
                        function("plow_moe_lt_fp8blk_pf_setup").ok()?,
                        function("plow_moe_lt_fp8blk_pf_gather_quant").ok()?,
                        function("plow_moe_lt_fp8blk_pf_glu_quant").ok()?,
                    ])
                })
                .flatten(),
            fp8_blk_pf_sum: (abi >= Some(15))
                .then(|| {
                    Ok::<_, RuntimeError>([
                        function("plow_moe_lt_fp8blk_pf_gather_quant_inv")?,
                        function("plow_moe_lt_sum_shared_pf")?,
                    ])
                })
                .transpose()?,
            fp8_blk_pf_sum_live: abi >= Some(17),
            qwen4_qsa_pf: (abi >= Some(14))
                .then(|| function("plow_qwen4_qsa_prefill_tc8").ok())
                .flatten(),
            qwen4_qsa_idx_pf: (abi >= Some(14))
                .then(|| function("plow_qwen4_qsa_idx_scores_pf").ok())
                .flatten(),
            qwen4_qsa_topk_pf: (abi >= Some(14))
                .then(|| function("plow_qwen4_qsa_idx_topk_pf").ok())
                .flatten(),
            qwen4_hc_up_mix_pf: (abi >= Some(17))
                .then(|| function("plow_qwen4_hc_up_mix_pf").ok())
                .flatten(),
            bf16_skinny_gemm: (abi >= Some(14))
                .then(|| function("plow_bf16_skinny_gemm").ok())
                .flatten(),
            bf16_intra_splitk: (abi >= Some(14))
                .then(|| function("plow_bf16_intra_splitk").ok())
                .flatten(),
            bf16_qkv_skinny: (abi >= Some(14))
                .then(|| function("plow_bf16_qkv_skinny").ok())
                .flatten(),
            fp8_blk_pure: (abi >= Some(14))
                .then(|| {
                    Some([
                        function("plow_moe_lt_fp8blk_dec_glu_pure").ok()?,
                        function("plow_moe_lt_fp8blk_dec_down_pure").ok()?,
                    ])
                })
                .flatten(),
            fp8_blk_glu_lo: (abi >= Some(14))
                .then(|| function("plow_moe_lt_fp8blk_dec_glu_pure_lo").ok())
                .flatten(),
            bf16_gemv1: (abi >= Some(14))
                .then(|| function("plow_bf16_gemv1").ok())
                .flatten(),
            qwen4_hc_post: (abi >= Some(14))
                .then(|| {
                    Some([
                        function("plow_qwen4_hc_inject_norm").ok()?,
                        function("plow_qwen4_hc_moe_sum_inject_norm").ok()?,
                    ])
                })
                .flatten(),
            qwen4_embed_expand: (abi >= Some(14))
                .then(|| function("plow_qwen4_embed_hc_expand").ok())
                .flatten(),
            qwen4_ple_dec: (abi >= Some(14))
                .then(|| function("plow_qwen4_ple_decode_fused").ok())
                .flatten(),
            prefill_router: (abi >= Some(14))
                .then(|| {
                    Some([
                        function("plow_qwen4_pf_route_topk").ok()?,
                        function("plow_qwen4_pf_align_1024").ok()?,
                    ])
                })
                .flatten()
                .map(|[topk, align]| PrefillRouter {
                    topk,
                    align,
                    parallel_align: abi >= Some(16),
                }),
            qwen4_qsa_dec: (abi >= Some(14))
                .then(|| {
                    Some([
                        function("plow_qwen4_qsa_idx_scores_dec").ok()?,
                        function("plow_qwen4_qsa_idx_topk_dec").ok()?,
                        function("plow_qwen4_qsa_attend8_dec").ok()?,
                        function("plow_qwen4_qsa_merge_gate_dec").ok()?,
                    ])
                })
                .flatten(),
            qwen4_qsa_dec_b1: (abi >= Some(14))
                .then(|| function("plow_qwen4_qsa_attend8_dec_b1").ok())
                .flatten(),
            qwen4_quant_x_e4m3: (abi >= Some(14))
                .then(|| function("plow_qwen4_quant_x_e4m3").ok())
                .flatten(),
            qwen4_shared_expert: (abi >= Some(14))
                .then(|| {
                    Some([
                        function("plow_qwen4_shared_expert_glu").ok()?,
                        function("plow_qwen4_shared_expert_down").ok()?,
                    ])
                })
                .flatten(),
            qwen4_hc_inj_only: (abi >= Some(14))
                .then(|| function("plow_qwen4_hc_inj_only").ok())
                .flatten(),
            qwen4_hc_down_silu_tc: (abi >= Some(14))
                .then(|| function("plow_qwen4_hc_down_silu_tc").ok())
                .flatten(),
            aux_stream: be.stream_create()?,
            hc_fork_ev: be.event_create(false)?,
            moe_fork_ev: be.event_create(false)?,
            xq_ev: be.event_create(false)?,
            join_ev: be.event_create(false)?,
            pdl: be
                .module_global_u32(&module, crate::device::cuda::PDL_WAIT_MARKER)
                .ok()
                .flatten()
                == Some(1),
            fp8_blk_ws: std::sync::OnceLock::new(),
            fp8_blk_pf_scratch: std::sync::OnceLock::new(),
            fp8_dec_scratch,
            fp8_dec_rows,
            fp8_dec_capacity: if fp8_dec_rows > 0 { capacity as u32 } else { 0 },
            route_scratch,
            route_rows,
            fp8: shape.fp8.is_some(),
            _module: module,
            blocks,
            hidden,
            inter,
            experts,
            xs,
            gu,
            tables,
            weights: Default::default(),
            plans: Default::default(),
        }))
    }

    pub(super) fn qwen4_qsa_pf(&self) -> Option<KernelFn> {
        self.qwen4_qsa_pf
    }

    pub(super) fn qwen4_qsa_idx_pf(&self) -> Option<KernelFn> {
        self.qwen4_qsa_idx_pf
    }

    pub(super) fn qwen4_qsa_topk_pf(&self) -> Option<KernelFn> {
        self.qwen4_qsa_topk_pf
    }

    pub(super) fn qwen4_hc_up_mix_pf(&self) -> Option<KernelFn> {
        self.qwen4_hc_up_mix_pf
    }

    pub(super) fn bf16_skinny_gemm(&self) -> Option<KernelFn> {
        self.bf16_skinny_gemm
    }

    pub(super) fn bf16_intra_splitk(&self) -> Option<KernelFn> {
        self.bf16_intra_splitk
    }

    pub(super) fn bf16_qkv_skinny(&self) -> Option<KernelFn> {
        self.bf16_qkv_skinny
    }

    pub(super) fn bf16_gemv1(&self) -> Option<KernelFn> {
        self.bf16_gemv1
    }

    pub(super) fn pdl(&self) -> bool {
        self.pdl
    }

    fn table(&self, index: u64) -> u64 {
        self.tables.base + index * u64::from(self.experts) * 4
    }

    fn pointers(&self, index: u64) -> u64 {
        self.table(4) + index * u64::from(self.experts) * 8
    }

    fn fp8_blk_pf_scratch(&self) -> Result<(u64, u64, u64, u64)> {
        if let Some((mem, s_off, xs_buf, fus_buf)) = self.fp8_blk_pf_scratch.get() {
            return Ok((mem.base, *s_off, *xs_buf, *fus_buf));
        }
        let e = u64::from(self.experts);
        let cap = self.xs.len / (u64::from(self.hidden) * 2);
        let cap_pad = cap + 4 * e;
        let s_ptrs_bytes = (4 * e * 8).next_multiple_of(16);
        let s_off_bytes = (e * 4).next_multiple_of(16);
        let xs_bytes = (cap_pad * u64::from(self.hidden / 128) * 4).next_multiple_of(16);
        let fus_bytes = (cap_pad * u64::from(self.inter / 128) * 4).next_multiple_of(16);
        let mem = self
            .be
            .alloc(0, s_ptrs_bytes + s_off_bytes + xs_bytes + fus_bytes)?;
        let s_off = mem.base + s_ptrs_bytes;
        let xs_buf = s_off + s_off_bytes;
        let fus_buf = xs_buf + xs_bytes;
        let _ = self.fp8_blk_pf_scratch.set((mem, s_off, xs_buf, fus_buf));
        let (m, so, xb, fb) = self.fp8_blk_pf_scratch.get().expect("just set");
        Ok((m.base, *so, *xb, *fb))
    }

    fn plans(
        self: &Arc<Self>,
        average_rows: u32,
        experts: u32,
        weights: u64,
        fu: u64,
        fp8_blk_scales: Option<&DeviceMem>,
    ) -> Result<[Arc<GroupedPlan>; 2]> {
        let is_fp8_blk = fp8_blk_scales.is_some();
        let mut plans = self.plans.lock().expect("MoE Lt plans");
        if let Some(found) = plans.get(&(average_rows, experts, is_fp8_blk)) {
            return Ok(found.clone());
        }
        let pe = u64::from(experts) * 8;
        let (glu_sc, dn_sc) = if is_fp8_blk {
            let (s_ptrs, _, _, _) = self.fp8_blk_pf_scratch()?;
            (
                Some((s_ptrs, s_ptrs + pe)),
                Some((s_ptrs + 2 * pe, s_ptrs + 3 * pe)),
            )
        } else {
            (None, None)
        };
        let plan = |n: u32, n_table: u64, k: u32, k_table: u64, fp8_blk: Option<(u64, u64)>| {
            self.lt.grouped_plan(&GroupedDims {
                groups: experts,
                n,
                k,
                rows: self.table(0),
                n_array: self.table(n_table),
                k_array: self.table(k_table),
                average_rows,
                fp8: self.fp8,
                fp8_blk,
            })
        };
        let mut pair = [
            plan(2 * self.inter, 1, self.hidden, 2, glu_sc)?,
            plan(self.hidden, 2, self.inter, 3, dn_sc)?,
        ];
        self.tune(
            &mut pair,
            average_rows,
            experts,
            weights,
            fu,
            fp8_blk_scales,
        )?;
        let pair = pair.map(Arc::new);
        plans.insert((average_rows, experts, is_fp8_blk), pair.clone());
        Ok(pair)
    }

    fn tune(
        &self,
        pair: &mut [GroupedPlan; 2],
        average_rows: u32,
        experts: u32,
        weights: u64,
        fu: u64,
        fp8_blk_scales: Option<&DeviceMem>,
    ) -> Result<()> {
        let be = &self.be;
        let (h, i, e_alloc) = (
            u64::from(self.hidden),
            u64::from(self.inter),
            u64::from(self.experts),
        );
        let e = u64::from(experts);
        let counts = skewed_rows(
            experts,
            u64::from(average_rows.max(1)),
            self.xs.len / (h * 2),
        );
        be.upload(&self.tables, 0, bytemuck::cast_slice(&counts))?;
        let (xs, gu) = (self.xs.base, self.gu.base);
        let mut offsets = Vec::with_capacity(counts.len());
        let mut s_offsets = Vec::with_capacity(counts.len());
        let mut row = 0u64;
        let mut s_row = 0u64;
        for &count in &counts {
            offsets.push(row);
            s_offsets.push(s_row);
            row += count as u64;
            s_row += (count as u64).next_multiple_of(4);
        }
        let element = if self.fp8 || fp8_blk_scales.is_some() {
            1
        } else {
            2
        };
        let pointers: Vec<u64> = [
            (xs, h * element),
            (gu, i * 4),
            (fu, i * element),
            (xs, h * 2),
        ]
        .into_iter()
        .flat_map(|(base, width)| offsets.iter().map(move |&o| base + o * width))
        .collect();
        be.upload(
            &self.tables,
            self.pointers(0) - self.tables.base,
            bytemuck::cast_slice(&pointers),
        )?;
        let stream = be.stream_create()?;
        if let Some(w_scales_mem) = fp8_blk_scales {
            let (mem, _, xs_buf, fus_buf) = self.fp8_blk_pf_scratch.get().expect("initialized");
            // Copy layer's per-expert weight scale pointers into s_ptrs[0..e] and s_ptrs[2e..3e]
            // and populate valid activation scale pointers into s_ptrs[e..2e] and s_ptrs[3e..4e].
            let mut w_sc_all = vec![0u64; (2 * e_alloc) as usize];
            be.download(w_scales_mem, 0, bytemuck::cast_slice_mut(&mut w_sc_all))?;
            let h_kb = h / 128;
            let i_kb = i / 128;
            let mut s_ptrs = Vec::with_capacity((4 * e) as usize);
            s_ptrs.extend_from_slice(&w_sc_all[..e as usize]);
            s_ptrs.extend(s_offsets.iter().map(|&o| xs_buf + o * h_kb * 4));
            s_ptrs.extend_from_slice(&w_sc_all[e_alloc as usize..(e_alloc + e) as usize]);
            s_ptrs.extend(s_offsets.iter().map(|&o| fus_buf + o * i_kb * 4));
            be.upload(mem, 0, bytemuck::cast_slice(&s_ptrs))?;
            be.memset_d8_async(*xs_buf, 0x3c, (s_row * h_kb * 4) as usize, &stream)?;
            be.memset_d8_async(*fus_buf, 0x3c, (s_row * i_kb * 4) as usize, &stream)?;
        }
        be.memset_d8_async(xs, 0x3c, self.xs.len as usize, &stream)?;
        be.memset_d8_async(gu, 0x3c, self.gu.len as usize, &stream)?;
        be.memset_d8_async(fu, 0x3c, (row * i * element) as usize, &stream)?;
        let (start, end) = (be.event_create(true)?, be.event_create(true)?);
        let p0 = self.pointers(0);
        let operands = [
            (p0, weights, p0 + e * 8),
            (p0 + 2 * e * 8, weights + e_alloc * 8, p0 + 3 * e * 8),
        ];
        for (plan, (a, w, c)) in pair.iter_mut().zip(operands) {
            let mut times = Vec::with_capacity(plan.candidates());
            let mut best: Option<(f32, usize)> = None;
            for index in 0..plan.candidates() {
                let mut ms = f32::INFINITY;
                for _ in 0..3 {
                    be.event_record(&start, &stream)?;
                    if let Err(error) = plan.run_candidate(index, a, w, c, &stream) {
                        be.stream_synchronize(&stream)?;
                        if error.is_fatal() {
                            return Err(error);
                        }
                        tracing::warn!(%error, index, "MoE grouped candidate rejected");
                        ms = f32::INFINITY;
                        break;
                    }
                    be.event_record(&end, &stream)?;
                    be.event_synchronize(&end)?;
                    ms = ms.min(be.event_elapsed_ms(&start, &end)?);
                }
                times.push(ms);
                if ms.is_finite() && best.is_none_or(|(b, _)| ms < b) {
                    best = Some((ms, index));
                }
            }
            let (ms, index) = best.ok_or_else(|| {
                RuntimeError::Device("no runnable MoE cuBLASLt grouped candidate".into())
            })?;
            plan.select(index);
            tracing::info!(
                average_rows,
                index,
                ms = format!("{ms:.3}").as_str(),
                candidates = ?times,
                "MoE cuBLASLt grouped algorithm measured"
            );
        }
        be.stream_synchronize(&stream)
    }

    /// Split an `[a, b] x experts` pointer table into two contiguous pointer arrays.
    /// When `allow_null` is set (block-FP8 scale tables), `0` marks an unquantized BF16 expert slot.
    fn split_table(&self, table: &DeviceMem, allow_null: bool) -> Result<Arc<DeviceMem>> {
        let mut cache = self.weights.lock().expect("MoE Lt weights");
        if let Some(found) = cache.get(&table.base) {
            return Ok(Arc::clone(found));
        }
        let experts = self.experts as usize;
        let mut interleaved = vec![0u64; experts * 2];
        self.be
            .download(table, 0, bytemuck::cast_slice_mut(&mut interleaved))?;
        let bad = if allow_null {
            interleaved.iter().any(|&p| p != 0 && p % 4 != 0)
        } else {
            interleaved.iter().any(|&p| p == 0 || p % 16 != 0)
        };
        if bad {
            return Err(RuntimeError::Rejected(
                "MoE cuBLASLt route needs bound, 16-byte aligned BF16 expert tensors".into(),
            ));
        }
        let split: Vec<u64> = (0..2)
            .flat_map(|which| interleaved.iter().skip(which).step_by(2).copied())
            .collect();
        let device = Arc::new(self.be.alloc(0, (experts * 16) as u64)?);
        self.be.upload(&device, 0, bytemuck::cast_slice(&split))?;
        cache.insert(table.base, Arc::clone(&device));
        Ok(device)
    }

    fn weights(&self, table: &DeviceMem) -> Result<Arc<DeviceMem>> {
        self.split_table(table, false)
    }

    /// Same expert geometry, and the scratch holds the segment's gathered rows.
    pub(super) fn fits(&self, segment: &MoeLtSegment) -> bool {
        [segment.hidden, segment.inter] == [self.hidden, self.inter]
            && segment.experts <= self.experts
            && segment.fp8.is_some() == self.fp8
            && u64::from(segment.capacity) * u64::from(self.hidden) * 2 <= self.xs.len
            && segment.fp8.is_none_or(|f| {
                f.decode_rows == 0
                    || (self.fp8_dec_glue.is_some()
                        && self.fp8_dec_scratch.is_some()
                        && f.decode_rows <= self.fp8_dec_rows
                        && segment.capacity <= self.fp8_dec_capacity)
            })
            && segment
                .tail
                .is_none_or(|t| t.quant.is_none() || self.combine_nrn8_quant.is_some())
            && segment.prologue.is_none_or(|p| {
                self.route_glue.is_some()
                    && self.route_scratch.is_some()
                    && p.rows <= self.route_rows
            })
    }

    fn fp8_blk_ws_ptrs(&self) -> Result<u64> {
        if let Some((_, ptrs)) = self.fp8_blk_ws.get() {
            return Ok(ptrs.base);
        }
        let e = u64::from(self.experts);
        let gu_stride = 2 * u64::from(self.inter) * u64::from(self.hidden) * 2;
        let dn_stride = u64::from(self.hidden) * u64::from(self.inter) * 2;
        let buf = self.be.alloc(0, e * gu_stride.max(dn_stride))?;
        let ptrs = self.be.alloc(0, 2 * e * 8)?;
        let mut table = Vec::with_capacity((2 * e) as usize);
        for i in 0..e {
            table.push(buf.base + i * gu_stride);
        }
        for i in 0..e {
            table.push(buf.base + i * dn_stride);
        }
        self.be.upload(&ptrs, 0, bytemuck::cast_slice(&table))?;
        let _ = self.fp8_blk_ws.set((buf, ptrs));
        Ok(self.fp8_blk_ws.get().expect("just set").1.base)
    }

    pub(super) fn route(
        self: &Arc<Self>,
        segment: &MoeLtSegment,
        insts: &mut [DevInst64],
        devp: &[DeviceMem],
    ) -> Result<MoeLtRoute> {
        if !self.fits(segment) {
            return Err(RuntimeError::Rejected(
                "MoE cuBLASLt segments disagree on the expert geometry".into(),
            ));
        }
        if segment.norm.is_some() && self.norm.is_none() {
            return Err(RuntimeError::Rejected(format!(
                "PLOW_MOE_DEC_LT needs an ABI 2 {OBJECT_FILE} (plow_moe_lt_norm)"
            )));
        }
        if segment.tail.is_some() && self.combine_nrn.is_none() {
            return Err(RuntimeError::Rejected(format!(
                "a decode segment with the layer tail needs an ABI 4 {OBJECT_FILE}"
            )));
        }
        if segment.pf_tail.is_some() && self.combine_pf.is_none() {
            return Err(RuntimeError::Rejected(format!(
                "a prefill segment with the combine needs an ABI 5 {OBJECT_FILE}"
            )));
        }
        let base = |handle: u16| devp[handle as usize].base;
        let weight = |handle: u16| {
            if handle == packet::dev::TENSOR_NONE16 {
                0
            } else {
                base(handle)
            }
        };
        let [ewt, meta, row_token, row_partidx, row_gate, xn2, fu, part] = segment.handles;
        let weights = self.weights(&devp[ewt as usize])?;
        let fp8_blk_scales = segment
            .fp8_blk
            .map(|est| self.split_table(&devp[est as usize], true))
            .transpose()?;
        let mut fp8_blk_all_quant = false;
        let mut fp8_blk_shared_bf16 = false;
        if let Some(scales) = &fp8_blk_scales {
            let mut host = vec![0u64; (2 * self.experts) as usize];
            self.be
                .download(scales, 0, bytemuck::cast_slice_mut(&mut host))?;
            let e = segment.experts as usize;
            let ea = self.experts as usize;
            fp8_blk_all_quant =
                host[..e].iter().all(|&p| p != 0) && host[ea..ea + e].iter().all(|&p| p != 0);
            fp8_blk_shared_bf16 = e >= 2 && host[e - 1] == 0 && host[ea + e - 1] == 0;
        }
        let prologue = segment
            .prologue
            .map(|p| -> Result<RoutePrologue> {
                let scratch = self.route_scratch.as_ref().expect("checked by fits()");
                let h2 = scratch.base;
                let logits = h2 + u64::from(self.route_rows) * u64::from(self.hidden) * 2;
                let [x, gamma, xn2, xq, ascale, table, proj, rscale, pes] = p.handles.map(base);
                // logits[T][E] = h2[T][H] . proj[E][H]^T, bf16 x bf16 -> f32.
                let plan = self.lt.attention_plan(
                    AttentionGemm::Scores,
                    true,
                    p.rows,
                    self.experts,
                    self.experts,
                    self.hidden,
                    1,
                    1,
                )?;
                Ok(RoutePrologue {
                    plan,
                    pointers: [
                        x, gamma, xn2, xq, ascale, table, proj, rscale, pes, h2, logits,
                    ],
                    rows: p.rows,
                    top_k: p.top_k,
                    norm_eps: f32::from_bits(p.norm_eps_bits),
                    root: f32::from_bits(p.root_bits),
                    router_eps: f32::from_bits(p.router_eps_bits),
                })
            })
            .transpose()?;
        let will_compact = segment.shared_sum.is_none()
            && if fp8_blk_scales.is_some() {
                self.fp8_blk_kernels.is_some()
                    && segment.average_rows <= 1
                    && segment.norm.is_none()
                    && segment.tail.is_none()
                    && segment.pf_tail.is_none()
                    && self.hidden <= 2048
                    && self.inter <= 512
                    && self.hidden % 256 == 0
                    && self.inter % 128 == 0
            } else {
                self.bf16_dec_compact.is_some()
                    && !self.fp8
                    && segment.average_rows <= 1
                    && segment.norm.is_none()
                    && segment.tail.is_none()
                    && segment.pf_tail.is_none()
                    && self.hidden <= 2048
                    && self.inter <= 512
                    && self.hidden % 256 == 0
                    && self.inter % 64 == 0
            };
        let use_fp8_blk_grouped = !will_compact
            && fp8_blk_all_quant
            && self.fp8_blk_pf_kernels.is_some()
            && segment.norm.is_none()
            && segment.tail.is_none()
            && segment.pf_tail.is_none()
            && self.hidden % 512 == 0
            && self.inter % 512 == 0;
        let shared_sum = if let Some(sum) = segment.shared_sum {
            let pair = self
                .fp8_blk_pf_sum
                .filter(|_| use_fp8_blk_grouped)
                .ok_or_else(|| {
                    RuntimeError::Rejected(format!(
                    "shared MoeCombinePf requires grouped block-128 FP8 and ABI 15 {OBJECT_FILE}"
                ))
                })?;
            Some((
                pair,
                base(sum.out),
                base(sum.shared),
                sum.rows,
                segment.capacity,
            ))
        } else {
            None
        };
        let plans = if will_compact {
            None
        } else if use_fp8_blk_grouped {
            Some(self.plans(
                segment.average_rows,
                segment.experts,
                weights.base,
                base(fu),
                fp8_blk_scales.as_deref(),
            )?)
        } else if fp8_blk_scales.is_some() {
            let ws_ptrs = self.fp8_blk_ws_ptrs()?;
            Some(self.plans(
                segment.average_rows,
                segment.experts,
                ws_ptrs,
                base(fu),
                None,
            )?)
        } else {
            Some(self.plans(
                segment.average_rows,
                segment.experts,
                weights.base,
                base(fu),
                None,
            )?)
        };
        let route = MoeLtRoute {
            owner: Arc::clone(self),
            plans,
            weights,
            fp8_blk_scales,
            fp8_blk_shared_bf16,
            aux_wait_xq: false,
            route_align_xq: false,
            aux_wait_shared: false,
            aux_lo_smem: false,
            fp8_blk_grouped: use_fp8_blk_grouped,
            shared_sum,
            norm: segment
                .norm
                .map(|n| (base(n.x), base(n.gamma), n.rows, f32::from_bits(n.eps_bits))),
            tail: segment.tail.map(|t| {
                let [hn, comb, h1, g_pf2, g_po, gn] = t.handles;
                (
                    base(t.x),
                    [
                        base(hn),
                        base(comb),
                        base(h1),
                        base(g_pf2),
                        weight(g_po),
                        weight(gn),
                    ],
                    t.quant.map(|(_, xq, ascale)| (base(xq), base(ascale))),
                    [t.eps_comb_bits, t.eps_bits, t.scale_bits].map(f32::from_bits),
                )
            }),
            pf_tail: segment.pf_tail.map(|t| {
                let [out, h1, gamma] = t.handles;
                (
                    [base(out), base(h1), base(gamma)],
                    t.tokens,
                    segment.capacity,
                    f32::from_bits(t.eps_bits),
                )
            }),
            fp8: segment.fp8.map(|f| f.handles.map(weight)),
            fp8_decode: segment
                .fp8
                .filter(|f| f.decode_rows > 0)
                .map(|f| (f.decode_rows, segment.capacity)),
            prologue,
            meta: base(meta),
            row_token: base(row_token),
            row_partidx: base(row_partidx),
            row_gate: base(row_gate),
            xn2: base(xn2),
            fu: base(fu),
            part: base(part),
            act: segment.act,
            experts: segment.experts,
            average_rows: segment.average_rows,
        };
        insts[segment.glu].op = DevOp::Nop as u16;
        insts[segment.down].op = DevOp::Nop as u16;
        if let Some(tail) = segment.tail {
            insts[tail.combine].op = DevOp::Nop as u16;
            insts[tail.nrn].op = DevOp::Nop as u16;
            if let Some((q, _, _)) = tail.quant {
                insts[q].op = DevOp::Nop as u16;
            }
        }
        if let Some(tail) = segment.pf_tail {
            insts[tail.combine].op = DevOp::Nop as u16;
        }
        if segment.shared_sum.is_some() {
            insts[segment.down + 1].op = DevOp::Nop as u16;
        }
        if let Some(fp8) = segment.fp8 {
            if let Some(quant) = fp8.quant {
                insts[quant].op = DevOp::Nop as u16;
            }
        }
        if let Some(p) = segment.prologue {
            for inst in &mut insts[p.norm..p.norm + 4] {
                inst.op = DevOp::Nop as u16;
            }
        }
        Ok(route)
    }
}

impl MoeLtRoute {
    /// The glue kernels; none touches cuBLASLt's workspace.
    pub(super) fn uses_bf16_dec_compact(&self) -> bool {
        self.plans.is_none() && self.fp8.is_none()
    }

    pub(super) fn is_fp8_blk_grouped(&self) -> bool {
        self.fp8_blk_grouped
    }

    pub(super) fn glue(&self) -> impl Iterator<Item = KernelFn> + '_ {
        let o = &*self.owner;
        [o.setup, o.gather, o.glu, o.scatter]
            .into_iter()
            .chain(o.norm)
            .chain(o.norm_gather)
            .chain(o.combine_nrn)
            .chain(o.gather_inv)
            .chain(o.combine_pf)
            .chain(o.fp8_glue.into_iter().flatten())
            .chain(o.route_glue.into_iter().flatten())
            .chain(o.fp8_dec_glue.into_iter().flatten())
            .chain(o.combine_nrn8_quant)
            .chain(o.bf16_dec_compact.into_iter().flatten())
            .chain(o.qwen4_route_align)
            .chain(o.fp8_blk_kernels.into_iter().flatten())
            .chain(o.fp8_blk_pure.into_iter().flatten())
            .chain(o.fp8_blk_glu_lo)
            .chain(o.fp8_blk_pf_kernels.into_iter().flatten())
            .chain(o.fp8_blk_pf_sum.into_iter().flatten())
            .chain(o.qwen4_quant_x_e4m3)
            .chain(o.qwen4_shared_expert.into_iter().flatten())
            .chain(o.qwen4_hc_inj_only)
            .chain(o.qwen4_hc_down_silu_tc)
    }

    pub(super) fn run(&self, stream: &CudaStream) -> Result<()> {
        if let (Some((rows, cap)), Some(fp8), Some(glue), Some(dec_glue)) = (
            self.fp8_decode,
            self.fp8,
            self.owner.fp8_glue,
            self.owner.fp8_dec_glue,
        ) {
            return self.run_fp8_decode(rows, cap, fp8[1], glue, dec_glue, stream);
        }
        if let (Some(fp8), Some(glue)) = (self.fp8, self.owner.fp8_glue) {
            return self.run_fp8(fp8, glue, stream);
        }
        let o = &*self.owner;
        let arg = |value: &mut u64| (value as *mut u64).cast::<std::ffi::c_void>();
        let arg32 = |value: &mut u32| (value as *mut u32).cast::<std::ffi::c_void>();
        let (mut meta, mut xn2, mut fu, mut part) = (self.meta, self.xn2, self.fu, self.part);
        let (mut row_token, mut row_partidx, mut row_gate) =
            (self.row_token, self.row_partidx, self.row_gate);
        let (mut xs, mut gu) = (o.xs.base, o.gu.base);
        let (mut rows, mut pointers) = (o.table(0), o.pointers(0));
        let (mut experts, mut hidden, mut inter) = (self.experts, o.hidden, o.inter);
        let (mut act, mut blocks) = (self.act, o.blocks);
        if let Some(scales) = &self.fp8_blk_scales {
            if self.plans.is_none() {
                let (dec_glu, dec_down) = if self.aux_wait_shared
                    && o.hidden == 2048
                    && o.inter == 512
                    && o.fp8_blk_pure.is_some()
                {
                    let [g_hi, d] = o.fp8_blk_pure.expect("checked");
                    let g = if self.aux_lo_smem {
                        o.fp8_blk_glu_lo.unwrap_or(g_hi)
                    } else {
                        g_hi
                    };
                    (g, d)
                } else {
                    let [g, d, _] = o.fp8_blk_kernels.expect("checked when plans is None");
                    (g, d)
                };
                if self.aux_wait_xq {
                    o.be.stream_wait_event(stream, &o.xq_ev)?;
                }
                let grid = o.be.sm_count() * 4;
                let mut w_gu = self.weights.base;
                let mut w_dn = self.weights.base + u64::from(o.experts) * 8;
                let mut s_gu = scales.base;
                let mut s_dn = scales.base + u64::from(o.experts) * 8;
                let mut xq_buf = if self.aux_wait_xq || self.route_align_xq {
                    o.xs.base
                } else {
                    0
                };
                let mut p_glu = [
                    arg(&mut fu),
                    arg(&mut xn2),
                    arg(&mut w_gu),
                    arg(&mut s_gu),
                    arg(&mut meta),
                    arg(&mut row_token),
                    arg32(&mut experts),
                    arg32(&mut inter),
                    arg32(&mut hidden),
                    arg32(&mut act),
                    arg(&mut xq_buf),
                ];
                o.be.launch_kernel_pdl(
                    dec_glu,
                    grid,
                    GLUE_THREADS,
                    0,
                    &mut p_glu,
                    Some(stream),
                    o.pdl,
                )?;
                let mut p_dn = [
                    arg(&mut part),
                    arg(&mut fu),
                    arg(&mut w_dn),
                    arg(&mut s_dn),
                    arg(&mut meta),
                    arg(&mut row_partidx),
                    arg(&mut row_gate),
                    arg32(&mut experts),
                    arg32(&mut hidden),
                    arg32(&mut inter),
                ];
                o.be.launch_kernel_pdl(
                    dec_down,
                    grid,
                    GLUE_THREADS,
                    0,
                    &mut p_dn,
                    Some(stream),
                    o.pdl,
                )?;
                if self.aux_wait_shared {
                    o.be.stream_wait_event(stream, &o.join_ev)?;
                }
                return Ok(());
            }
            if self.fp8_blk_grouped {
                let [pf_setup, pf_gather_q, pf_glu_q] =
                    o.fp8_blk_pf_kernels.expect("checked when fp8_blk_grouped");
                let (mut s_ptrs, mut s_off, mut xs_buf, mut fus_buf) = o.fp8_blk_pf_scratch()?;
                let mut w_s_glu = scales.base;
                let mut w_s_dn = scales.base + u64::from(o.experts) * 8;
                let mut dn = xs;
                let mut p_setup = [
                    arg(&mut rows),
                    arg(&mut pointers),
                    arg(&mut s_ptrs),
                    arg(&mut s_off),
                    arg(&mut meta),
                    arg(&mut w_s_glu),
                    arg(&mut w_s_dn),
                    arg(&mut xs),
                    arg(&mut gu),
                    arg(&mut fu),
                    arg(&mut dn),
                    arg(&mut xs_buf),
                    arg(&mut fus_buf),
                    arg32(&mut experts),
                    arg32(&mut hidden),
                    arg32(&mut inter),
                ];
                o.be.launch_kernel(pf_setup, 1, GLUE_THREADS, 0, &mut p_setup, Some(stream))?;
                let mut p_gq = [
                    arg(&mut xs),
                    arg(&mut xs_buf),
                    arg(&mut xn2),
                    arg(&mut row_token),
                    arg(&mut meta),
                    arg(&mut s_off),
                    arg32(&mut experts),
                    arg32(&mut hidden),
                    arg32(&mut blocks),
                    arg(&mut row_partidx),
                    arg(&mut part),
                ];
                let (gather, n_args) = self.shared_sum.map_or((pf_gather_q, 9), |s| (s.0[0], 11));
                o.be.launch_kernel(
                    gather,
                    o.blocks,
                    GLUE_THREADS,
                    0,
                    &mut p_gq[..n_args],
                    Some(stream),
                )?;
                let plans = self.plans.as_ref().expect("fp8_blk_grouped plans");
                let p0 = o.pointers(0);
                let pe = u64::from(self.experts) * 8;
                plans[0].run(p0, self.weights.base, p0 + pe, stream)?;
                let mut p_act = [
                    arg(&mut fu),
                    arg(&mut fus_buf),
                    arg(&mut gu),
                    arg(&mut meta),
                    arg(&mut s_off),
                    arg32(&mut experts),
                    arg32(&mut inter),
                    arg32(&mut act),
                    arg32(&mut blocks),
                ];
                o.be.launch_kernel(
                    pf_glu_q,
                    o.blocks,
                    GLUE_THREADS,
                    0,
                    &mut p_act,
                    Some(stream),
                )?;
                plans[1].run(
                    p0 + 2 * pe,
                    self.weights.base + u64::from(o.experts) * 8,
                    p0 + 3 * pe,
                    stream,
                )?;
                let mut epilogue = self.shared_sum;
                let mut experts_sum = o.experts;
                if let Some(([_, combine], out, shared, tokens, capacity)) = &mut epilogue {
                    if o.fp8_blk_pf_sum_live {
                        let mut params = [
                            arg(out),
                            arg(&mut dn),
                            arg(&mut part),
                            arg(&mut row_gate),
                            arg(shared),
                            arg(&mut meta),
                            arg32(&mut experts_sum),
                            arg32(&mut hidden),
                            arg32(tokens),
                            arg32(capacity),
                        ];
                        return o.be.launch_kernel(
                            *combine,
                            *tokens,
                            GLUE_THREADS,
                            0,
                            &mut params,
                            Some(stream),
                        );
                    }
                    let mut params = [
                        arg(out),
                        arg(&mut dn),
                        arg(&mut part),
                        arg(&mut row_gate),
                        arg(shared),
                        arg32(&mut hidden),
                        arg32(tokens),
                        arg32(capacity),
                    ];
                    return o.be.launch_kernel(
                        *combine,
                        *tokens,
                        GLUE_THREADS,
                        0,
                        &mut params,
                        Some(stream),
                    );
                }
                let mut params = [
                    arg(&mut part),
                    arg(&mut dn),
                    arg(&mut row_partidx),
                    arg(&mut row_gate),
                    arg(&mut meta),
                    arg32(&mut experts),
                    arg32(&mut hidden),
                    arg32(&mut blocks),
                ];
                return o.be.launch_kernel(
                    o.scatter,
                    o.blocks,
                    GLUE_THREADS,
                    0,
                    &mut params,
                    Some(stream),
                );
            }
        }
        if let Some([dec_glu, dec_down]) = o.bf16_dec_compact {
            if self.fp8_blk_scales.is_none()
                && !o.fp8
                && self.average_rows <= 1
                && self.norm.is_none()
                && self.tail.is_none()
                && self.pf_tail.is_none()
                && o.hidden <= 2048
                && o.inter <= 512
                && o.hidden % 256 == 0
                && o.inter % 64 == 0
            {
                tracing::debug!(
                    experts,
                    hidden = o.hidden,
                    inter = o.inter,
                    average_rows = self.average_rows,
                    "MoE compact BF16 decode route enqueued"
                );
                let mut w_gu = self.weights.base;
                let mut w_dn = self.weights.base + u64::from(o.experts) * 8;
                let grid = o.be.sm_count() * 4;
                let mut p_glu = [
                    arg(&mut fu),
                    arg(&mut xn2),
                    arg(&mut w_gu),
                    arg(&mut meta),
                    arg(&mut row_token),
                    arg32(&mut experts),
                    arg32(&mut inter),
                    arg32(&mut hidden),
                    arg32(&mut act),
                ];
                o.be.launch_kernel(dec_glu, grid, GLUE_THREADS, 0, &mut p_glu, Some(stream))?;
                let mut p_dn = [
                    arg(&mut part),
                    arg(&mut fu),
                    arg(&mut w_dn),
                    arg(&mut meta),
                    arg(&mut row_partidx),
                    arg(&mut row_gate),
                    arg32(&mut experts),
                    arg32(&mut hidden),
                    arg32(&mut inter),
                ];
                return o.be.launch_kernel(
                    dec_down,
                    grid,
                    GLUE_THREADS,
                    0,
                    &mut p_dn,
                    Some(stream),
                );
            }
        }
        let mut dn = xs;

        if let (Some((x, gamma, _, eps)), Some(fused)) = (self.norm, o.norm_gather) {
            let (mut x, mut gamma, mut eps) = (x, gamma, eps);
            let mut params = [
                arg(&mut xs),
                arg(&mut x),
                arg(&mut gamma),
                arg(&mut row_token),
                arg(&mut rows),
                arg(&mut pointers),
                arg(&mut meta),
                arg(&mut gu),
                arg(&mut fu),
                arg(&mut dn),
                arg32(&mut experts),
                arg32(&mut hidden),
                arg32(&mut inter),
                (&mut eps as *mut f32).cast::<std::ffi::c_void>(),
                arg32(&mut blocks),
            ];
            o.be.launch_kernel(fused, o.blocks, GLUE_THREADS, 0, &mut params, Some(stream))?;
        } else {
            if let Some((x, gamma, norm_rows, eps)) = self.norm {
                let (mut x, mut gamma, mut eps) = (x, gamma, eps);
                let mut params = [
                    arg(&mut xn2),
                    arg(&mut x),
                    arg(&mut gamma),
                    arg32(&mut hidden),
                    (&mut eps as *mut f32).cast::<std::ffi::c_void>(),
                ];
                let norm = o.norm.expect("checked by route()");
                o.be.launch_kernel(norm, norm_rows, GLUE_THREADS, 0, &mut params, Some(stream))?;
            }
            let mut params = [
                arg(&mut rows),
                arg(&mut pointers),
                arg(&mut meta),
                arg(&mut xs),
                arg(&mut gu),
                arg(&mut fu),
                arg(&mut dn),
                arg32(&mut experts),
                arg32(&mut hidden),
                arg32(&mut inter),
            ];
            o.be.launch_kernel(o.setup, 1, GLUE_THREADS, 0, &mut params, Some(stream))?;
            if let (Some(_), Some(gather_inv)) = (self.pf_tail, o.gather_inv) {
                let mut params = [
                    arg(&mut xs),
                    arg(&mut part),
                    arg(&mut xn2),
                    arg(&mut row_token),
                    arg(&mut row_partidx),
                    arg(&mut meta),
                    arg32(&mut experts),
                    arg32(&mut hidden),
                    arg32(&mut blocks),
                ];
                o.be.launch_kernel(
                    gather_inv,
                    o.blocks,
                    GLUE_THREADS,
                    0,
                    &mut params,
                    Some(stream),
                )?;
            } else {
                let mut params = [
                    arg(&mut xs),
                    arg(&mut xn2),
                    arg(&mut row_token),
                    arg(&mut meta),
                    arg32(&mut experts),
                    arg32(&mut hidden),
                    arg32(&mut blocks),
                ];
                o.be.launch_kernel(
                    o.gather,
                    o.blocks,
                    GLUE_THREADS,
                    0,
                    &mut params,
                    Some(stream),
                )?;
            }
        }
        let plans = self
            .plans
            .as_ref()
            .expect("cuBLASLt grouped plans built when not compact");
        let p0 = o.pointers(0);
        let pe = u64::from(self.experts) * 8;
        if let (Some(scales), Some([_, _, dequant])) = (&self.fp8_blk_scales, o.fp8_blk_kernels) {
            let (ws_buf, ws_ptrs) = o.fp8_blk_ws.get().expect("fp8_blk_ws initialized");
            let mut dst_all = ws_buf.base;
            let mut w_gu = self.weights.base;
            let mut s_gu = scales.base;
            let mut n_gu = 2 * inter;
            let mut k_gu = hidden;
            let mut dq_gu = [
                arg(&mut dst_all),
                arg(&mut w_gu),
                arg(&mut s_gu),
                arg(&mut meta),
                arg32(&mut experts),
                arg32(&mut n_gu),
                arg32(&mut k_gu),
            ];
            o.be.launch_kernel(
                dequant,
                experts * 8,
                GLUE_THREADS,
                0,
                &mut dq_gu,
                Some(stream),
            )?;
            plans[0].run(p0, ws_ptrs.base, p0 + pe, stream)?;
            let mut params = [
                arg(&mut fu),
                arg(&mut gu),
                arg(&mut meta),
                arg32(&mut experts),
                arg32(&mut inter),
                arg32(&mut act),
                arg32(&mut blocks),
            ];
            o.be.launch_kernel(o.glu, o.blocks, GLUE_THREADS, 0, &mut params, Some(stream))?;
            let mut w_dn = self.weights.base + u64::from(o.experts) * 8;
            let mut s_dn = scales.base + u64::from(o.experts) * 8;
            let mut n_dn = hidden;
            let mut k_dn = inter;
            let mut dq_dn = [
                arg(&mut dst_all),
                arg(&mut w_dn),
                arg(&mut s_dn),
                arg(&mut meta),
                arg32(&mut experts),
                arg32(&mut n_dn),
                arg32(&mut k_dn),
            ];
            o.be.launch_kernel(
                dequant,
                experts * 8,
                GLUE_THREADS,
                0,
                &mut dq_dn,
                Some(stream),
            )?;
            plans[1].run(
                p0 + 2 * pe,
                ws_ptrs.base + u64::from(o.experts) * 8,
                p0 + 3 * pe,
                stream,
            )?;
        } else {
            plans[0].run(p0, self.weights.base, p0 + pe, stream)?;
            let mut params = [
                arg(&mut fu),
                arg(&mut gu),
                arg(&mut meta),
                arg32(&mut experts),
                arg32(&mut inter),
                arg32(&mut act),
                arg32(&mut blocks),
            ];
            o.be.launch_kernel(o.glu, o.blocks, GLUE_THREADS, 0, &mut params, Some(stream))?;
            plans[1].run(
                p0 + 2 * pe,
                self.weights.base + u64::from(o.experts) * 8,
                p0 + 3 * pe,
                stream,
            )?;
        }
        if let (
            Some((mut x, [hn, comb, h1, g_pf2, g_po, gn], _, [eps_comb, eps, scale])),
            Some(tail),
        ) = (self.tail, o.combine_nrn)
        {
            let (_, _, rows, _) = self.norm.expect("a decode tail rides a decode route");
            let (mut hn, mut comb, mut h1, mut g_pf2, mut g_po, mut gn) =
                (hn, comb, h1, g_pf2, g_po, gn);
            let (mut eps_comb, mut eps, mut scale) = (eps_comb, eps, scale);
            let argf = |value: &mut f32| (value as *mut f32).cast::<std::ffi::c_void>();
            let mut params = [
                arg(&mut hn),
                arg(&mut x),
                arg(&mut comb),
                arg(&mut dn),
                arg(&mut row_partidx),
                arg(&mut row_gate),
                arg(&mut meta),
                arg(&mut h1),
                arg(&mut g_pf2),
                arg(&mut g_po),
                arg(&mut gn),
                arg32(&mut experts),
                arg32(&mut hidden),
                argf(&mut eps_comb),
                argf(&mut eps),
                argf(&mut scale),
            ];
            return o
                .be
                .launch_kernel(tail, rows, GLUE_THREADS, 0, &mut params, Some(stream));
        }
        if let (Some(([out, h1, gamma], tokens, capacity, eps)), Some(combine)) =
            (self.pf_tail, o.combine_pf)
        {
            let (mut out, mut h1, mut gamma) = (out, h1, gamma);
            let (mut tokens, mut capacity, mut eps) = (tokens, capacity, eps);
            let mut params = [
                arg(&mut out),
                arg(&mut dn),
                arg(&mut part),
                arg(&mut row_gate),
                arg(&mut h1),
                arg(&mut gamma),
                arg32(&mut hidden),
                arg32(&mut tokens),
                arg32(&mut capacity),
                (&mut eps as *mut f32).cast::<std::ffi::c_void>(),
            ];
            return o
                .be
                .launch_kernel(combine, tokens, GLUE_THREADS, 0, &mut params, Some(stream));
        }
        let mut params = [
            arg(&mut part),
            arg(&mut dn),
            arg(&mut row_partidx),
            arg(&mut row_gate),
            arg(&mut meta),
            arg32(&mut experts),
            arg32(&mut hidden),
            arg32(&mut blocks),
        ];
        o.be.launch_kernel(
            o.scatter,
            o.blocks,
            GLUE_THREADS,
            0,
            &mut params,
            Some(stream),
        )
    }
}

/// Per-expert row counts of a skewed routing: log-normal loads (sigma 0.6, a fixed seed)
/// scaled to `average` rows per expert, the total capped at `capacity` rows.
fn skewed_rows(experts: u32, average: u64, capacity: u64) -> Vec<i32> {
    let mut x = 0x2545_f491u32;
    let mut uniform = || {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        f64::from(x) / f64::from(u32::MAX)
    };
    let loads: Vec<f64> = (0..experts)
        .map(|_| (0.6 * ((0..12).map(|_| uniform()).sum::<f64>() - 6.0)).exp())
        .collect();
    let sum: f64 = loads.iter().sum();
    let total = (average * u64::from(experts)).min(capacity) as f64;
    loads
        .iter()
        .map(|l| (l / sum * total).floor() as i32)
        .collect()
}

impl MoeLtRoute {
    /// The router prologue: expert-input norm + quant and the router operand, the logits
    /// matmul, top-k into the routing table, align into the tables the chain reads.
    fn run_prologue(
        &self,
        p: &RoutePrologue,
        [pre, topk, align]: [KernelFn; 3],
        stream: &CudaStream,
    ) -> Result<()> {
        let o = &*self.owner;
        let arg = |value: &mut u64| (value as *mut u64).cast::<std::ffi::c_void>();
        let arg32 = |value: &mut u32| (value as *mut u32).cast::<std::ffi::c_void>();
        let argf = |value: &mut f32| (value as *mut f32).cast::<std::ffi::c_void>();
        let [mut x, mut gamma, mut xn2, mut xq, mut ascale, mut table, proj, mut rscale, mut pes, mut h2, mut logits] =
            p.pointers;
        let (mut rows, mut hidden, mut experts, mut top_k) = (p.rows, o.hidden, o.experts, p.top_k);
        let (mut norm_eps, mut root, mut router_eps) = (p.norm_eps, p.root, p.router_eps);
        let mut params = [
            arg(&mut xn2),
            arg(&mut xq),
            arg(&mut ascale),
            arg(&mut x),
            arg(&mut gamma),
            argf(&mut norm_eps),
            arg(&mut h2),
            arg(&mut rscale),
            argf(&mut root),
            argf(&mut router_eps),
            arg32(&mut rows),
            arg32(&mut hidden),
        ];
        let warps = GLUE_THREADS / 32;
        o.be.launch_kernel(
            pre,
            rows.div_ceil(warps).clamp(1, o.blocks),
            GLUE_THREADS,
            0,
            &mut params,
            Some(stream),
        )?;
        p.plan.matmul(1.0, proj, h2, logits, stream)?;
        let mut params = [
            arg(&mut table),
            arg(&mut logits),
            arg(&mut pes),
            arg32(&mut rows),
            arg32(&mut experts),
            arg32(&mut top_k),
        ];
        o.be.launch_kernel(
            topk,
            rows.div_ceil(warps),
            GLUE_THREADS,
            0,
            &mut params,
            Some(stream),
        )?;
        let (mut meta, mut row_token, mut row_partidx, mut row_gate) =
            (self.meta, self.row_token, self.row_partidx, self.row_gate);
        let mut bm = ALIGN_PAD as u32;
        let mut params = [
            arg(&mut meta),
            arg(&mut table),
            arg(&mut row_token),
            arg(&mut row_partidx),
            arg(&mut row_gate),
            arg32(&mut rows),
            arg32(&mut experts),
            arg32(&mut top_k),
            arg32(&mut bm),
        ];
        // Every block histograms all T * k slots and scatters its own range of them.
        let blocks = (rows * top_k).div_ceil(2048).clamp(1, 32);
        o.be.launch_kernel(align, blocks, GLUE_THREADS, 0, &mut params, Some(stream))
    }

    /// The W8A8 chain: setup + e4m3 gather (+ inverse row map), e4m3 gate|up matmul, scaled
    /// GLU + row re-quantization into `fu`, e4m3 down matmul, scaled combine.
    /// The matmuls round unscaled fast-accumulated sums to BF16 before the glue scales them
    /// (native W8A8 scales the FP32 accumulators). Measured on the 26B last layer vs FP32
    /// (dequantized experts, same xn2 and routing), 128-row to 4096-row rungs: library rel-L2
    /// 0.020-0.031, native 0.020-0.031, within 1.3% of each other at every rung; the
    /// activation quantization both share dominates.
    fn run_fp8(
        &self,
        [ascale, est, fs]: [u64; 3],
        [setup, gather, glu, combine]: [KernelFn; 4],
        stream: &CudaStream,
    ) -> Result<()> {
        let o = &*self.owner;
        if let (Some(p), Some(glue)) = (&self.prologue, o.route_glue) {
            self.run_prologue(p, glue, stream)?;
        }
        let arg = |value: &mut u64| (value as *mut u64).cast::<std::ffi::c_void>();
        let arg32 = |value: &mut u32| (value as *mut u32).cast::<std::ffi::c_void>();
        let ([mut out, mut h1, mut gamma], tokens, capacity, eps) =
            self.pf_tail.expect("a W8A8 segment carries the combine");
        let (mut tokens, mut capacity, mut eps) = (tokens, capacity, eps);
        let (mut ascale, mut est, mut fs) = (ascale, est, fs);
        let (mut meta, mut xq, mut fu, mut part) = (self.meta, self.xn2, self.fu, self.part);
        let (mut row_token, mut row_partidx, mut row_gate) =
            (self.row_token, self.row_partidx, self.row_gate);
        let (mut xs, mut gu, mut dn) = (o.xs.base, o.gu.base, o.xs.base);
        let (mut rows, mut pointers) = (o.table(0), o.pointers(0));
        let (mut experts, mut hidden, mut inter) = (o.experts, o.hidden, o.inter);
        let (mut act, mut blocks) = (self.act, o.blocks);
        let mut params = [
            arg(&mut rows),
            arg(&mut pointers),
            arg(&mut meta),
            arg(&mut xs),
            arg(&mut gu),
            arg(&mut fu),
            arg(&mut dn),
            arg32(&mut experts),
            arg32(&mut hidden),
            arg32(&mut inter),
        ];
        o.be.launch_kernel(setup, 1, GLUE_THREADS, 0, &mut params, Some(stream))?;
        let mut params = [
            arg(&mut xs),
            arg(&mut part),
            arg(&mut xq),
            arg(&mut row_token),
            arg(&mut row_partidx),
            arg(&mut meta),
            arg32(&mut experts),
            arg32(&mut hidden),
            arg32(&mut blocks),
        ];
        o.be.launch_kernel(gather, o.blocks, GLUE_THREADS, 0, &mut params, Some(stream))?;
        let plans = self
            .plans
            .as_ref()
            .expect("cuBLASLt grouped plans built for FP8");
        plans[0].run(o.pointers(0), self.weights.base, o.pointers(1), stream)?;
        let mut params = [
            arg(&mut fu),
            arg(&mut fs),
            arg(&mut gu),
            arg(&mut ascale),
            arg(&mut est),
            arg(&mut row_token),
            arg(&mut meta),
            arg32(&mut experts),
            arg32(&mut inter),
            arg32(&mut act),
            arg32(&mut blocks),
        ];
        o.be.launch_kernel(glu, o.blocks, GLUE_THREADS, 0, &mut params, Some(stream))?;
        plans[1].run(
            o.pointers(2),
            self.weights.base + u64::from(o.experts) * 8,
            o.pointers(3),
            stream,
        )?;
        let mut params = [
            arg(&mut out),
            arg(&mut dn),
            arg(&mut part),
            arg(&mut row_gate),
            arg(&mut fs),
            arg(&mut est),
            arg(&mut meta),
            arg(&mut h1),
            arg(&mut gamma),
            arg32(&mut experts),
            arg32(&mut hidden),
            arg32(&mut tokens),
            arg32(&mut capacity),
            (&mut eps as *mut f32).cast::<std::ffi::c_void>(),
        ];
        o.be.launch_kernel(combine, tokens, GLUE_THREADS, 0, &mut params, Some(stream))
    }

    /// W8A8 decode chain (ABI 8): setup + dynamic FP8 quant of `xn2`, e4m3 gather (+ inverse
    /// map when the tail is fused), e4m3 gate|up grouped GEMM, scaled GLU + dynamic re-quant
    /// into `fu`, e4m3 down grouped GEMM, fused scaled combine+NRN (or scatter fallback).
    fn run_fp8_decode(
        &self,
        decode_rows: u32,
        capacity: u32,
        est: u64,
        [_, gather, glu, _]: [KernelFn; 4],
        [quant8, combine_nrn8, scatter8]: [KernelFn; 3],
        stream: &CudaStream,
    ) -> Result<()> {
        let o = &*self.owner;
        let (scratch, ascale_off, fs_off) = o.fp8_dec_scratch.as_ref().expect("checked by fits()");
        let arg = |value: &mut u64| (value as *mut u64).cast::<std::ffi::c_void>();
        let arg32 = |value: &mut u32| (value as *mut u32).cast::<std::ffi::c_void>();
        let argf = |value: &mut f32| (value as *mut f32).cast::<std::ffi::c_void>();
        let mut xq = scratch.base;
        let mut ascale = scratch.base + ascale_off;
        let mut fs = scratch.base + fs_off;
        let mut est = est;
        let (mut meta, mut xn2, mut fu, mut part) = (self.meta, self.xn2, self.fu, self.part);
        let (mut row_token, mut row_partidx, mut row_gate) =
            (self.row_token, self.row_partidx, self.row_gate);
        let (mut xs, mut gu, mut dn) = (o.xs.base, o.gu.base, o.xs.base);
        let (mut rows, mut pointers) = (o.table(0), o.pointers(0));
        let (mut experts, mut hidden, mut inter) = (o.experts, o.hidden, o.inter);
        let (mut act, mut blocks) = (self.act, o.blocks);
        let mut params = [
            arg(&mut xq),
            arg(&mut ascale),
            arg(&mut xn2),
            arg(&mut rows),
            arg(&mut pointers),
            arg(&mut meta),
            arg(&mut xs),
            arg(&mut gu),
            arg(&mut fu),
            arg(&mut dn),
            arg32(&mut experts),
            arg32(&mut hidden),
            arg32(&mut inter),
        ];
        o.be.launch_kernel(
            quant8,
            decode_rows,
            GLUE_THREADS,
            0,
            &mut params,
            Some(stream),
        )?;
        let mut inv = if self.tail.is_some() { part } else { 0 };
        let mut params = [
            arg(&mut xs),
            arg(&mut inv),
            arg(&mut xq),
            arg(&mut row_token),
            arg(&mut row_partidx),
            arg(&mut meta),
            arg32(&mut experts),
            arg32(&mut hidden),
            arg32(&mut blocks),
        ];
        o.be.launch_kernel(gather, o.blocks, GLUE_THREADS, 0, &mut params, Some(stream))?;
        let plans = self
            .plans
            .as_ref()
            .expect("cuBLASLt grouped plans built for FP8 decode");
        plans[0].run(o.pointers(0), self.weights.base, o.pointers(1), stream)?;
        let mut params = [
            arg(&mut fu),
            arg(&mut fs),
            arg(&mut gu),
            arg(&mut ascale),
            arg(&mut est),
            arg(&mut row_token),
            arg(&mut meta),
            arg32(&mut experts),
            arg32(&mut inter),
            arg32(&mut act),
            arg32(&mut blocks),
        ];
        o.be.launch_kernel(glu, o.blocks, GLUE_THREADS, 0, &mut params, Some(stream))?;
        plans[1].run(
            o.pointers(2),
            self.weights.base + u64::from(o.experts) * 8,
            o.pointers(3),
            stream,
        )?;
        if let Some((mut x, [hn, comb, h1, g_pf2, g_po, gn], tail_q, [eps_comb, eps, scale])) =
            self.tail
        {
            let (mut hn, mut comb, mut h1, mut g_pf2, mut g_po, mut gn) =
                (hn, comb, h1, g_pf2, g_po, gn);
            let (mut eps_comb, mut eps, mut scale) = (eps_comb, eps, scale);
            let mut cap = capacity;
            if let (Some((mut next_xq, mut next_as)), Some(fused)) = (tail_q, o.combine_nrn8_quant)
            {
                let mut params = [
                    arg(&mut hn),
                    arg(&mut x),
                    arg(&mut comb),
                    arg(&mut next_xq),
                    arg(&mut next_as),
                    arg(&mut dn),
                    arg(&mut part),
                    arg(&mut row_gate),
                    arg(&mut fs),
                    arg(&mut est),
                    arg(&mut meta),
                    arg(&mut h1),
                    arg(&mut g_pf2),
                    arg(&mut g_po),
                    arg(&mut gn),
                    arg32(&mut experts),
                    arg32(&mut hidden),
                    arg32(&mut cap),
                    argf(&mut eps_comb),
                    argf(&mut eps),
                    argf(&mut scale),
                ];
                return o.be.launch_kernel(
                    fused,
                    decode_rows,
                    GLUE_THREADS,
                    0,
                    &mut params,
                    Some(stream),
                );
            }
            let mut params = [
                arg(&mut hn),
                arg(&mut x),
                arg(&mut comb),
                arg(&mut dn),
                arg(&mut part),
                arg(&mut row_gate),
                arg(&mut fs),
                arg(&mut est),
                arg(&mut meta),
                arg(&mut h1),
                arg(&mut g_pf2),
                arg(&mut g_po),
                arg(&mut gn),
                arg32(&mut experts),
                arg32(&mut hidden),
                arg32(&mut cap),
                argf(&mut eps_comb),
                argf(&mut eps),
                argf(&mut scale),
            ];
            return o.be.launch_kernel(
                combine_nrn8,
                decode_rows,
                GLUE_THREADS,
                0,
                &mut params,
                Some(stream),
            );
        }
        let mut params = [
            arg(&mut part),
            arg(&mut dn),
            arg(&mut row_partidx),
            arg(&mut row_gate),
            arg(&mut fs),
            arg(&mut est),
            arg(&mut meta),
            arg32(&mut experts),
            arg32(&mut hidden),
            arg32(&mut blocks),
        ];
        o.be.launch_kernel(
            scatter8,
            o.blocks,
            GLUE_THREADS,
            0,
            &mut params,
            Some(stream),
        )
    }
}

/// The widest gathered-row capacity among `segments` (0 when none routes).
pub(super) fn max_capacity(segments: &[Option<MoeLtSegment>]) -> u32 {
    segments
        .iter()
        .flatten()
        .map(|s| s.capacity)
        .max()
        .unwrap_or(0)
}

/// The routed decode object (`<decode stem>_routed.cubin`, `PLOW_NV_DECODE_ROUTED`): the decode
/// megakernel without the expert GEMV arms that a routed rung never dispatches.
pub(super) struct RoutedDecode {
    pub(super) function: KernelFn,
    pub(super) smem: u32,
    _module: Arc<DecodeModule>,
}

impl RoutedDecode {
    pub(super) fn module(&self) -> &Module {
        &self._module
    }

    const DROPPED: [DevOp; 2] = [DevOp::MoeExpertGluNormGemma, DevOp::MoeExpertDownGemma];

    /// `None` when the packet ships no routed object (`_routed_fp8kv` under FP8 KV). One whose
    /// ABI, KV dtype or pairing differs from the main decode object is refused.
    pub(super) fn load(
        be: &Arc<CudaBackend>,
        assets: &Path,
        stem: &str,
        main: &Module,
        grid: u32,
    ) -> Result<Option<Arc<Self>>> {
        let kv_abi = be.module_global_u32(main, "plow_fp8_kv_abi")?;
        let file = format!(
            "{stem}_routed{}.cubin",
            if kv_abi == Some(1) { "_fp8kv" } else { "" }
        );
        let Ok(image) = std::fs::read(assets.join(&file)) else {
            return Ok(None);
        };
        if plow_asset::cubin::global_u32(&image, "plow_fp8_kv_abi") != kv_abi {
            return Err(RuntimeError::Rejected(format!(
                "{file}: FP8 KV capability differs from the decode object"
            )));
        }
        let module = DecodeModule::load(be, &image)?;
        let function = be.get_function(
            &module,
            &format!("_Z{}{stem}_routed11PlowProgram", stem.len() + 7),
        )?;
        GpuEngine::check_packet_pairing_suffix(be, &module, assets, "_routed")?;
        for symbol in [
            "plow_block",
            "plow_dyn_kvrow",
            "plow_segment_gq_abi",
            "plow_gemv_mm_cap",
        ] {
            if be.module_global_u32(&module, &format!("{symbol}_routed"))?
                != be.module_global_u32(main, symbol)?
            {
                return Err(RuntimeError::Rejected(format!(
                    "{file}: {symbol} differs from the decode object"
                )));
            }
        }
        let smem = match crate::config::RuntimeConfig::get().nv.smem {
            Some(smem) => smem,
            None => {
                let full = be
                    .module_global_u32(&module, "plow_arena_bytes_routed")?
                    .unwrap_or(12352);
                be.module_global_u32(&module, "plow_arena_bytes_narrow_routed")?
                    .map_or(full, |narrow| narrow.min(full))
            }
        };
        if smem > 48 * 1024 {
            be.set_max_dynamic_smem(function, smem)?;
        }
        let resident = be.occupancy_blocks_per_sm(function, BLOCK, smem as usize)? * be.sm_count();
        if resident < grid {
            return Err(RuntimeError::Rejected(format!(
                "{file}: {resident} resident blocks cannot hold the decode grid {grid}"
            )));
        }
        tracing::info!(smem, "routed decode object loaded");
        Ok(Some(Arc::new(Self {
            function,
            smem,
            _module: module,
        })))
    }

    /// The routed rung's instructions reach none of the dropped arms.
    pub(super) fn serves(&self, insts: &[DevInst64]) -> bool {
        !insts
            .iter()
            .any(|d| Self::DROPPED.iter().any(|&op| d.op == op as u16))
    }
}

/// Route every segment of one decode program, loading the shared glue once with a scratch of at
/// least `min_capacity` gathered rows.
#[allow(clippy::too_many_arguments)]
/// Replace `[MoeRouterTopkPf(flags=2|16 or 2), MoeAlignGemmaPf]` light segments immediately
/// preceding a compact BF16 decode `MoeLtRoute` with a single 1-CTA fused `qwen4_route_align` launch.
pub(super) fn replace_qwen4_route_align(
    routes: &mut [Option<super::cublaslt::LibraryRoute>],
    moe: &MoeLt,
    g: &DevProg,
    qwen_light: &[(usize, Vec<usize>)],
    devp: &[DeviceMem],
) -> usize {
    let Some(kernel) = moe.qwen4_route_align else {
        return 0;
    };
    let none = packet::dev::TENSOR_NONE16;
    let mut replaced = 0usize;
    for (seg, insts) in qwen_light {
        let [ri, ai] = insts[..] else { continue };
        let next_fp8_blk = match routes.get(seg + 1).and_then(Option::as_ref) {
            Some(super::cublaslt::LibraryRoute::Moe(m)) if m.uses_bf16_dec_compact() => {
                m.fp8_blk_scales.is_some()
            }
            _ => continue,
        };
        let (rd, ad) = (&g.insts[ri], &g.insts[ai]);
        if rd.op != DevOp::MoeRouterTopkPf as u16 || ad.op != DevOp::MoeAlignGemmaPf as u16 {
            continue;
        }
        let flags = rd.i[3];
        let has_shared = u32::from((flags & 16) != 0);
        if (flags & !16) != 2 || rd.i[0] != 0 || rd.i[1] > 256 || rd.i[2] > 8 || rd.i[4] > 32 {
            continue;
        }
        let (batch, n_exp, top_k) = (rd.i[4], rd.i[1], rd.i[2]);
        let eff_e = n_exp + has_shared;
        let eff_k = top_k + has_shared;
        if ad.i[0] != batch || ad.i[1] != eff_e || ad.i[2] != eff_k || batch < ad.i[3] {
            continue;
        }
        let hidden = if has_shared != 0 { rd.i[5] } else { 0 };
        if has_shared != 0
            && (rd.t[2] == none || rd.t[3] == none || hidden == 0 || hidden % 256 != 0)
        {
            continue;
        }
        let base = |h: u16| {
            if h == none {
                0
            } else {
                devp[h as usize].base
            }
        };
        let xq_buf = if next_fp8_blk && batch >= 2 && hidden == 2048 && moe.xs.len >= 65536 + 2048 {
            if let Some(Some(super::cublaslt::LibraryRoute::Moe(m))) = routes.get_mut(seg + 1) {
                m.route_align_xq = true;
            }
            moe.xs.base
        } else {
            0
        };
        routes[*seg] = Some(super::cublaslt::LibraryRoute::Qwen4RouteAlign(
            Qwen4RouteAlignRoute {
                be: Arc::clone(&moe.be),
                kernel,
                pdl: moe.pdl,
                meta: base(ad.t[0]),
                row_token: base(ad.t[2]),
                row_partidx: base(ad.t[3]),
                row_gate: base(ad.t[4]),
                rlogit: base(rd.t[1]),
                x: base(rd.t[2]),
                w_sg: base(rd.t[3]),
                batch,
                n_exp,
                top_k,
                hidden,
                has_shared,
                xq_buf,
            },
        ));
        replaced += 1;
    }
    replaced
}

/// Replace 4-segment Qwen4 `hc_pre` chains `[Gemv(hc_down) -> Light(Qwen4Hc mode=2) ->
/// Gemv(hc_up) -> Light(Qwen4Hc mode=9|3)]` with 2 fused Tensor-Core launches (`DownSiluInj` +
/// `UpMix`) + `Skip`, eliminating `m_raw` HBM traffic and cutting 320 launches to 160 across 40L.
pub(super) fn replace_qwen4_hc_pre(
    routes: &mut [Option<super::cublaslt::LibraryRoute>],
    moe: &Arc<MoeLt>,
    segments: &[Option<super::cublaslt::DecodeSegment>],
    g: &DevProg,
    qwen_light: &[(usize, Vec<usize>)],
    devp: &[DeviceMem],
) -> usize {
    let Some([k_down, k_silu_inj, k_up]) = moe.qwen4_hc_fused else {
        return 0;
    };
    let none = packet::dev::TENSOR_NONE16;
    let light_single = |seg: usize| -> Option<usize> {
        let pos = qwen_light.binary_search_by_key(&seg, |(s, _)| *s).ok()?;
        let [inst] = qwen_light[pos].1[..] else {
            return None;
        };
        Some(inst)
    };
    let base = |h: u16| {
        if h == none {
            0
        } else {
            devp[h as usize].base
        }
    };
    let mut replaced = 0usize;
    let mut aux_moe_layers = 0usize;
    let mut aux_inj_sites = 0usize;
    let mut s = 0usize;
    while s + 3 < routes.len() {
        let Some(Some(down_seg)) = segments.get(s) else {
            s += 1;
            continue;
        };
        let Some(Some(up_seg)) = segments.get(s + 2) else {
            s += 1;
            continue;
        };
        let down_ok = matches!(
            routes[s].as_ref(),
            Some(
                super::cublaslt::LibraryRoute::Projection(_)
                    | super::cublaslt::LibraryRoute::Bf16Gemv1(_)
                    | super::cublaslt::LibraryRoute::Bf16Skinny(_)
            )
        );
        let up_ok = matches!(
            routes[s + 2].as_ref(),
            Some(
                super::cublaslt::LibraryRoute::Projection(_)
                    | super::cublaslt::LibraryRoute::Bf16Gemv1(_)
                    | super::cublaslt::LibraryRoute::Bf16Skinny(_)
            )
        );
        if !down_ok
            || !up_ok
            || !matches!(routes[s + 1], Some(super::cublaslt::LibraryRoute::Light(_)))
            || !matches!(routes[s + 3], Some(super::cublaslt::LibraryRoute::Light(_)))
        {
            s += 1;
            continue;
        }
        let (Some(i_silu), Some(i_mix)) = (light_single(s + 1), light_single(s + 3)) else {
            s += 1;
            continue;
        };
        let (d_down, d_silu, d_up, d_mix) = (
            &g.insts[down_seg.instruction],
            &g.insts[i_silu],
            &g.insts[up_seg.instruction],
            &g.insts[i_mix],
        );
        let batch = down_seg.m;
        let lr = down_seg.n;
        let k = down_seg.k;
        let hc_count = d_silu.i[3];
        let hidden = d_mix.i[1];
        let has_inj = d_mix.i[2] == 9;
        let valid = !down_seg.block
            && !up_seg.block
            && d_down.op == DevOp::Gemv as u16
            && d_up.op == DevOp::Gemv as u16
            && d_down.t[3] == none
            && d_down.t[4] == none
            && d_up.t[3] == none
            && d_up.t[4] == none
            && d_silu.op == DevOp::Qwen4Hc as u16
            && d_silu.i[2] == 2
            && d_mix.op == DevOp::Qwen4Hc as u16
            && (d_mix.i[2] == 9 || d_mix.i[2] == 3)
            && (1..=32).contains(&batch)
            && d_silu.i[0] == batch
            && up_seg.m == batch
            && d_mix.i[0] == batch
            && lr == 256
            && d_silu.i[1] == lr
            && up_seg.k == lr
            && hc_count == 4
            && d_mix.i[3] == hc_count
            && hidden > 0
            && hidden % 16 == 0
            && k == hc_count * hidden
            && k % 2048 == 0
            && up_seg.n == k
            && d_down.t[0] == d_silu.t[1]
            && d_down.t[1] == d_mix.t[1]
            && d_silu.t[0] == d_up.t[1]
            && d_up.t[0] == d_mix.t[2]
            && (!has_inj || (d_mix.t[4] != none && d_mix.t[5] != none));
        if !valid {
            s += 1;
            continue;
        }
        let mixed_out = base(d_mix.t[0]);
        let inv_hc = f32::from_bits(d_silu.fj[0]);
        let inj_out = if has_inj { base(d_mix.t[4]) } else { 0 };
        let w_inj = if has_inj { base(d_mix.t[5]) } else { 0 };
        let n_out = lr + if has_inj { hc_count } else { 0 };
        let down_grid = n_out;
        let use_down_fused = matches!(batch, 1 | 4 | 8);
        let use_down_tc = !use_down_fused && moe.qwen4_hc_down_silu_tc.is_some();
        let use_aux_inj = !use_down_fused && has_inj && moe.qwen4_hc_inj_only.is_some();
        let up_grid = if use_down_fused || use_aux_inj {
            if batch > 16 {
                (hidden / 16) * 2
            } else {
                hidden / 16
            }
        } else {
            (hidden / 16) + if has_inj { hc_count } else { 0 }
        };
        let aux_moe = if s + 6 < routes.len()
            && moe.qwen4_shared_expert.is_some()
            && moe.qwen4_quant_x_e4m3.is_some()
            && moe.xs.len >= 65536 + 4096 + 256
            && moe.gu.len >= 32 * 512 * 2
            && hidden == 2048
        {
            let can_aux_moe = match (&routes[s + 5], &routes[s + 6]) {
                (
                    Some(super::cublaslt::LibraryRoute::Qwen4RouteAlign(ra)),
                    Some(super::cublaslt::LibraryRoute::Moe(mr)),
                ) => {
                    ra.has_shared == 1
                        && ra.x == mixed_out
                        && ra.batch == batch
                        && ra.hidden == 2048
                        && ra.top_k == 8
                        && mr.uses_bf16_dec_compact()
                        && mr.fp8_blk_shared_bf16
                        && mr.xn2 == mixed_out
                        && mr.experts == ra.n_exp + 1
                        && mr.owner.inter == 512
                        && mr.owner.hidden == 2048
                }
                _ => false,
            };
            if can_aux_moe {
                let (w_sg, n_exp, eff_k) = match routes[s + 5].as_mut() {
                    Some(super::cublaslt::LibraryRoute::Qwen4RouteAlign(ra)) => {
                        ra.has_shared = 2;
                        ra.xq_buf = 0;
                        (ra.w_sg, ra.n_exp, ra.top_k + 1)
                    }
                    _ => unreachable!(),
                };
                let mf = match routes[s + 6].as_mut() {
                    Some(super::cublaslt::LibraryRoute::Moe(mr)) => {
                        mr.aux_wait_xq = batch >= 2;
                        mr.aux_wait_shared = true;
                        mr.aux_lo_smem = batch <= 8;
                        Qwen4MoeAuxFork {
                            _weights: Arc::clone(&mr.weights),
                            w_sh_gu_slot: mr.weights.base + u64::from(n_exp) * 8,
                            w_sh_dn_slot: mr.weights.base + u64::from(mr.owner.experts + n_exp) * 8,
                            w_sg,
                            part: mr.part,
                            inter: mr.owner.inter,
                            eff_k,
                            act: mr.act,
                            quant_x: batch >= 2,
                        }
                    }
                    _ => unreachable!(),
                };
                aux_moe_layers += 1;
                Some(mf)
            } else {
                None
            }
        } else {
            None
        };
        let aux_inj = if use_aux_inj {
            aux_inj_sites += 1;
            Some(Qwen4HcAuxInj { inj_out, w_inj, k })
        } else {
            None
        };
        let up_owner = (aux_inj.is_some() || aux_moe.is_some()).then(|| Arc::clone(moe));
        let _ = k_silu_inj;
        if use_down_fused {
            routes[s] = Some(super::cublaslt::LibraryRoute::Qwen4HcFused(
                Qwen4HcFusedRoute::DownSiluInj {
                    be: Arc::clone(&moe.be),
                    kernel: k_down,
                    pdl: moe.pdl,
                    u_act: base(d_silu.t[0]),
                    inj_out,
                    h_norm: base(d_down.t[1]),
                    w_down: base(d_down.t[2]),
                    w_inj,
                    batch,
                    lr,
                    hc_count,
                    k,
                    inv_hc,
                    grid: down_grid,
                },
            ));
            routes[s + 1] = Some(super::cublaslt::LibraryRoute::Skip);
            routes[s + 2] = Some(super::cublaslt::LibraryRoute::Qwen4HcFused(
                Qwen4HcFusedRoute::UpMix {
                    be: Arc::clone(&moe.be),
                    kernel: k_up,
                    pdl: moe.pdl,
                    mixed_out,
                    h_norm: base(d_down.t[1]),
                    u_act: base(d_silu.t[0]),
                    w_up: base(d_up.t[2]),
                    inj_out: 0,
                    w_inj: 0,
                    batch,
                    hidden,
                    lr,
                    hc_count,
                    inv_hc,
                    grid: up_grid,
                    owner: up_owner,
                    aux_inj: None,
                    aux_moe,
                    defer_inj_wait: false,
                },
            ));
        } else {
            // B=16,32: Hopper 4-CTA DSMEM cluster split-K HcDown+SiLU (1x w_down!) + 256-CTA M-split UpMix + aux HcInj!
            if use_down_tc {
                routes[s] = Some(super::cublaslt::LibraryRoute::Qwen4HcFused(
                    Qwen4HcFusedRoute::DownSiluTc {
                        be: Arc::clone(&moe.be),
                        kernel: moe.qwen4_hc_down_silu_tc.expect("checked"),
                        pdl: moe.pdl,
                        u_act: base(d_silu.t[0]),
                        h_norm: base(d_down.t[1]),
                        w_down: base(d_down.t[2]),
                        batch,
                        lr,
                        k,
                        inv_hc,
                        grid: 4 * (lr / 8),
                    },
                ));
            }
            routes[s + 1] = Some(super::cublaslt::LibraryRoute::Skip);
            routes[s + 2] = Some(super::cublaslt::LibraryRoute::Qwen4HcFused(
                Qwen4HcFusedRoute::UpMix {
                    be: Arc::clone(&moe.be),
                    kernel: k_up,
                    pdl: moe.pdl,
                    mixed_out,
                    h_norm: base(d_down.t[1]),
                    u_act: if use_down_tc {
                        base(d_silu.t[0])
                    } else {
                        base(d_down.t[0])
                    },
                    w_up: base(d_up.t[2]),
                    inj_out: if aux_inj.is_some() { 0 } else { inj_out },
                    w_inj: if aux_inj.is_some() { 0 } else { w_inj },
                    batch,
                    hidden,
                    lr,
                    hc_count,
                    inv_hc: if use_down_tc { inv_hc } else { -inv_hc },
                    grid: up_grid,
                    owner: up_owner,
                    aux_inj,
                    aux_moe,
                    defer_inj_wait: false,
                },
            ));
        }
        routes[s + 3] = Some(super::cublaslt::LibraryRoute::Skip);
        replaced += 1;
        s += 4;
    }
    if aux_moe_layers > 0 || aux_inj_sites > 0 {
        tracing::info!(
            aux_moe_layers,
            aux_inj_sites,
            "Qwen4 dual-stream aux_stream overlap active"
        );
    }
    replaced
}

/// Replace Qwen4 GDN `[QwenGdnConv, QwenGdnStep, QwenGatedNorm]` light segments and QSA
/// `[QGateSplit, HeadNormRope(Q,K,V), Qwen4Qsa(0), Qwen4Qsa(1), ...]` light segments with
/// ABI-13 fused Hopper kernels (`plow_qwen4_gdn_fused_dec` and `plow_qwen4_qsa_prep_dec`).
pub(super) fn replace_qwen4_gdn_qsa(
    routes: &mut [Option<super::cublaslt::LibraryRoute>],
    moe: &MoeLt,
    g: &DevProg,
    qwen_light: &[(usize, Vec<usize>)],
    devp: &[DeviceMem],
) -> (usize, usize) {
    let Some([k_gdn, k_norm, k_qsa_prep]) = moe.qwen4_gdn_qsa_fused else {
        return (0, 0);
    };
    let none = packet::dev::TENSOR_NONE16;
    let base = |h: u16| {
        if h == none {
            0
        } else {
            devp[h as usize].base
        }
    };
    let mut gdn_fused = 0usize;
    let mut qsa_fused = 0usize;
    for (seg, insts) in qwen_light {
        if !matches!(
            routes.get(*seg).and_then(Option::as_ref),
            Some(super::cublaslt::LibraryRoute::Light(_))
        ) {
            continue;
        }
        // Pattern 1: 3-op GDN light segment [QwenGdnConv, QwenGdnStep, QwenGatedNorm].
        if let [i_conv, i_step, i_norm] = insts[..] {
            let (dc, ds, dn) = (&g.insts[i_conv], &g.insts[i_step], &g.insts[i_norm]);
            let batch = dc.i[2];
            let total_stride = dc.fj[2];
            let ab_src = ds.fj[2];
            let z_src = dn.fj[2];
            let valid = dc.op == DevOp::QwenGdnConv as u16
                && ds.op == DevOp::QwenGdnStep as u16
                && dn.op == DevOp::QwenGatedNorm as u16
                && dc.i[0] == 8192
                && dc.i[1] == 4
                && (1..=32).contains(&batch)
                && ds.i[0] == 16
                && ds.i[1] == 32
                && ds.i[2] == 128
                && ds.i[3] == 128
                && ds.i[4] == batch
                && dn.i[0] == 32
                && dn.i[1] == 128
                && dn.i[2] == batch
                && dn.i[3] == 1
                && total_stride > 0
                && (ab_src & 0xFFFF) == total_stride
                && (z_src & 0xFFFF) == total_stride
                && ds.t[1] == dc.t[0]
                && ds.t[2] == dc.t[1]
                && ds.t[3] == dc.t[1]
                && dn.t[1] == ds.t[0]
                && dn.t[2] == dc.t[1];
            if valid {
                let (fuse_norm, gdn_fn) = if batch == 1
                    && ds.i[1] == ds.i[0] * 2
                    && moe.qwen4_gdn_fused_b1_cluster.is_some()
                {
                    (3, moe.qwen4_gdn_fused_b1_cluster.expect("checked"))
                } else if batch >= 4 {
                    (
                        2,
                        if batch <= 16 {
                            moe.qwen4_gdn_fused_r4.unwrap_or(k_gdn)
                        } else {
                            k_gdn
                        },
                    )
                } else {
                    (0, k_gdn)
                };
                routes[*seg] = Some(super::cublaslt::LibraryRoute::Qwen4GdnFused(
                    Qwen4GdnFusedRoute {
                        be: Arc::clone(&moe.be),
                        gdn_kernel: gdn_fn,
                        norm_kernel: k_norm,
                        pdl: moe.pdl,
                        out_gated: base(dn.t[0]),
                        core: base(ds.t[0]),
                        qkvzab: base(dc.t[1]),
                        cw: base(dc.t[2]),
                        conv_hist: base(dc.t[3]),
                        a_log: base(ds.t[4]),
                        dt_bias: base(ds.t[5]),
                        state: base(ds.t[6]),
                        gamma: base(dn.t[3]),
                        active: base(dc.t[4]),
                        batch,
                        hk: ds.i[0],
                        hv: ds.i[1],
                        total_stride,
                        z_col: z_src >> 16,
                        a_col: ab_src >> 16,
                        alog_f32: ds.i[5],
                        fuse_norm,
                        scale: f32::from_bits(ds.fj[0]),
                        gdn_eps: f32::from_bits(ds.fj[1]),
                        norm_eps: f32::from_bits(dn.fj[0]),
                    },
                ));
                gdn_fused += 1;
                continue;
            }
        }
        // Pattern 2: QSA light segment starting with [QGateSplit, HeadNormRope(Q,K,V), Qsa(0), Qsa(1)].
        if insts.len() >= 6 {
            let (d0, d1, d2, d3, d4, d5) = (
                &g.insts[insts[0]],
                &g.insts[insts[1]],
                &g.insts[insts[2]],
                &g.insts[insts[3]],
                &g.insts[insts[4]],
                &g.insts[insts[5]],
            );
            let batch = d0.i[2];
            let stride = d0.i[3];
            let ctx = d2.i[4];
            let kv_ilv = u32::from(d2.i[7] == plow_asset::live_kv::LAYOUT_ROW_INTERLEAVED);
            let valid = d0.op == DevOp::QwenQGateSplit as u16
                && d1.op == DevOp::QwenHeadNormRope as u16
                && d2.op == DevOp::QwenHeadNormRope as u16
                && d3.op == DevOp::QwenHeadNormRope as u16
                && d4.op == DevOp::Qwen4Qsa as u16
                && d5.op == DevOp::Qwen4Qsa as u16
                && d0.i[0] == 16
                && d0.i[1] == 256
                && (1..=32).contains(&batch)
                && stride == 9856
                && d1.i[0] == 16
                && d1.i[1] == 256
                && d1.i[2] == 64
                && d1.i[3] == batch
                && d1.i[4] == 0
                && d1.i[5] == 1
                && d1.t[1] == d0.t[0]
                && d2.i[0] == 2
                && d2.i[1] == 256
                && d2.i[2] == 64
                && d2.i[3] == batch
                && d2.i[4] == ctx
                && d2.i[5] == 1
                && d2.t[1] == d0.t[2]
                && d2.fj[2] == (9856 | (8192 << 16))
                && d3.i[0] == 2
                && d3.i[1] == 256
                && d3.i[2] == 0
                && d3.i[3] == batch
                && d3.i[4] == ctx
                && d3.i[5] == 0
                && d3.i[7] == d2.i[7]
                && d3.t[1] == d0.t[2]
                && d3.fj[2] == (9856 | (8704 << 16))
                && d4.i[0] == batch
                && d4.i[1] == 4
                && d4.i[2] == 128
                && d4.i[3] == 64
                && d4.i[4] == 9856
                && d4.i[5] == 0
                && d4.t[1] == d0.t[2]
                && d4.fj[2] == 9216
                && d5.i[1] == 128
                && d5.i[2] == batch
                && d5.i[3] == 64
                && d5.i[4] == 0
                && d5.i[5] == 1
                && d5.i[7] == 9856
                && d5.t[2] == d0.t[2]
                && d5.fj[2] == 9728;
            if valid {
                if let Some(super::cublaslt::LibraryRoute::Light(mut tail)) = routes[*seg].take() {
                    if tail.launches.len() >= 6 {
                        tail.launches.drain(..6);
                        if kv_ilv == 1 {
                            if let Some([k_idx, k_topk, k_att8, k_mg]) = moe.qwen4_qsa_dec {
                                let max_grid = moe.be.sm_count() * 4;
                                for launch in &mut tail.launches {
                                    let d = &g.insts[launch.instruction as usize];
                                    if d.op != DevOp::Qwen4Qsa as u16 {
                                        continue;
                                    }
                                    match d.i[5] {
                                        2 if d.i[4] == 0 => {
                                            launch.function = k_idx;
                                            launch.block = 256;
                                            launch.blocks = (batch * 256).min(max_grid);
                                            launch.pdl = moe.pdl;
                                        }
                                        3 => {
                                            launch.function = k_topk;
                                            let want_smem = 131_072u32;
                                            if moe.be.smem_optin() >= want_smem + 16_384
                                                && moe
                                                    .be
                                                    .set_max_dynamic_smem(k_topk, want_smem)
                                                    .is_ok()
                                            {
                                                launch.block = 512;
                                                launch.smem = want_smem;
                                            } else {
                                                launch.block = 256;
                                                launch.smem = 0;
                                            }
                                            launch.blocks = batch;
                                            launch.pdl = moe.pdl;
                                        }
                                        4 if d.i[1] == 16 && d.i[2] == 2 && d.i[4] == 0 => {
                                            if batch == 1 && moe.qwen4_qsa_dec_b1.is_some() {
                                                launch.function =
                                                    moe.qwen4_qsa_dec_b1.expect("checked");
                                                launch.block = 128;
                                                launch.blocks = 2 * d.fj[1].max(1) * 2;
                                            } else {
                                                launch.function = k_att8;
                                                launch.block = 128;
                                                launch.blocks = batch * 2 * d.fj[1].max(1);
                                            }
                                            launch.pdl = moe.pdl;
                                        }
                                        6 if d.i[3] == 256 => {
                                            launch.function = k_mg;
                                            launch.block = 256;
                                            launch.blocks = batch * d.i[1];
                                            launch.pdl = moe.pdl;
                                        }
                                        _ => {}
                                    }
                                }
                            }
                        }
                        routes[*seg] = Some(super::cublaslt::LibraryRoute::Qwen4QsaPrepTail(
                            Qwen4QsaPrepTailRoute {
                                be: Arc::clone(&moe.be),
                                prep_kernel: k_qsa_prep,
                                pdl: moe.pdl,
                                q_out: base(d1.t[0]),
                                gate_out: base(d0.t[1]),
                                kc_out: base(d2.t[0]),
                                vc_out: base(d3.t[0]),
                                idx_q_out: base(d4.t[0]),
                                idx_k_out: base(d5.t[0]),
                                idx_tail: base(d5.t[1]),
                                qkvi: base(d0.t[2]),
                                q_norm: base(d1.t[2]),
                                k_norm: base(d2.t[2]),
                                idx_qn: base(d4.t[2]),
                                idx_kn: base(d5.t[3]),
                                cos_tab: base(d1.t[3]),
                                sin_tab: base(d1.t[4]),
                                pos_tab: base(d1.t[5]),
                                active: base(d0.t[3]),
                                batch,
                                stride,
                                ctx,
                                max_blks: d5.i[0],
                                kv_ilv,
                                eps: f32::from_bits(d1.fj[0]),
                                tail,
                            },
                        ));
                        qsa_fused += 1;
                    } else {
                        routes[*seg] = Some(super::cublaslt::LibraryRoute::Light(tail));
                    }
                }
            }
        }
    }
    (gdn_fused, qsa_fused)
}

/// Replace single-op Qwen4Hc `mode=10` (HcInjectNorm) and `mode=12` (MoeSumInjectNorm) Light
/// segments with standalone 4-CTA/SM PDL kernels (`plow_qwen4_hc_inject_norm` &
/// `plow_qwen4_hc_moe_sum_inject_norm`, reading `part` once per row instead of 4x).
pub(super) fn replace_qwen4_hc_post(
    routes: &mut [Option<super::cublaslt::LibraryRoute>],
    moe: &MoeLt,
    g: &DevProg,
    qwen_light: &[(usize, Vec<usize>)],
    devp: &[DeviceMem],
) -> usize {
    let Some([k_inj, k_moe_sum]) = moe.qwen4_hc_post else {
        return 0;
    };
    let none = packet::dev::TENSOR_NONE16;
    let base = |h: u16| {
        if h == none {
            0
        } else {
            devp[h as usize].base
        }
    };
    let mut replaced = 0usize;
    for (seg, insts) in qwen_light {
        if !matches!(
            routes.get(*seg).and_then(Option::as_ref),
            Some(super::cublaslt::LibraryRoute::Light(_))
        ) {
            continue;
        }
        let [inst] = insts[..] else { continue };
        let d = &g.insts[inst];
        if d.op != DevOp::Qwen4Hc as u16 || d.i[1] != 2048 || d.i[3] != 4 || d.i[0] == 0 {
            continue;
        }
        let batch = d.i[0];
        let mode = d.i[2];
        if mode == 10 && d.t[4] != none && d.t[5] != none {
            let aux_ptr = base(d.t[2]);
            let mut wait_owner = None;
            for prev in routes[..*seg].iter_mut().rev() {
                match prev {
                    Some(super::cublaslt::LibraryRoute::Qwen4HcFused(
                        Qwen4HcFusedRoute::UpMix {
                            owner,
                            aux_inj: Some(inj),
                            aux_moe: None,
                            defer_inj_wait,
                            ..
                        },
                    )) if inj.inj_out == aux_ptr => {
                        if let Some(o) = owner.as_ref() {
                            *defer_inj_wait = true;
                            wait_owner = Some(Arc::clone(o));
                        }
                        break;
                    }
                    Some(super::cublaslt::LibraryRoute::Qwen4HcFused(
                        Qwen4HcFusedRoute::UpMix { .. },
                    ))
                    | Some(super::cublaslt::LibraryRoute::Qwen4HcPost(_)) => break,
                    _ => {}
                }
            }
            routes[*seg] = Some(super::cublaslt::LibraryRoute::Qwen4HcPost(
                Qwen4HcPostRoute::InjectNorm {
                    be: Arc::clone(&moe.be),
                    kernel: k_inj,
                    pdl: moe.pdl,
                    h: base(d.t[0]),
                    y: base(d.t[1]),
                    aux: aux_ptr,
                    active: base(d.t[3]),
                    h_norm: base(d.t[4]),
                    gamma: base(d.t[5]),
                    batch,
                    f0: f32::from_bits(d.fj[0]),
                    eps: f32::from_bits(d.fj[1]),
                    wait_owner,
                },
            ));
            replaced += 1;
        } else if mode == 12 && d.i[4] > 0 {
            routes[*seg] = Some(super::cublaslt::LibraryRoute::Qwen4HcPost(
                Qwen4HcPostRoute::MoeSumInjectNorm {
                    be: Arc::clone(&moe.be),
                    kernel: k_moe_sum,
                    pdl: moe.pdl,
                    h: base(d.t[0]),
                    part: base(d.t[1]),
                    aux: base(d.t[2]),
                    active: base(d.t[3]),
                    h_norm: base(d.t[4]),
                    gamma: base(d.t[5]),
                    batch,
                    top_k: d.i[4],
                    f0: f32::from_bits(d.fj[0]),
                    eps: f32::from_bits(d.fj[1]),
                },
            ));
            replaced += 1;
        }
    }
    replaced
}

/// Match an unhandled interpreter segment consisting of `[Embed, Qwen4Hc(mode=0)]` or
/// `[Embed, Qwen4Hc(mode=0), Qwen4Hc(mode=1)]` (layer-0 embed + HC expand + optional grouped norm).
pub(super) fn qwen4_embed_expand_seg(
    g: &DevProg,
    seg: usize,
) -> Option<(usize, usize, Option<usize>)> {
    let none = packet::dev::TENSOR_NONE16;
    let lo = *g.gq_seg_ofs.get(seg)? as usize;
    let hi = *g.gq_seg_ofs.get(seg + 1)? as usize;
    let entries = g.gq_stream.get(lo..hi)?;
    if entries.is_empty() {
        return None;
    }
    let mut order: Vec<usize> = Vec::new();
    for e in entries {
        let i = e.inst as usize;
        if order.last().copied() != Some(i) {
            order.push(i);
        }
    }
    let (i_emb, i_exp, i_norm) = match order[..] {
        [a, b] => (a, b, None),
        [a, b, c] => (a, b, Some(c)),
        _ => return None,
    };
    let (emb, exp) = (g.insts.get(i_emb)?, g.insts.get(i_exp)?);
    let mut ofs = 0usize;
    let mut check_whole = |inst_idx: usize| -> bool {
        let Some(d) = g.insts.get(inst_idx) else {
            return false;
        };
        let b = usize::from(d.blocks);
        if b == 0 || ofs + b > entries.len() {
            return false;
        }
        let ok = entries[ofs..ofs + b]
            .iter()
            .all(|e| e.inst as usize == inst_idx);
        ofs += b;
        ok
    };
    if !check_whole(i_emb)
        || !check_whole(i_exp)
        || i_norm.is_some_and(|n| !check_whole(n))
        || ofs != entries.len()
    {
        return None;
    }
    if emb.op != DevOp::Embed as u16
        || exp.op != DevOp::Qwen4Hc as u16
        || exp.i[2] != 0
        || emb.i[2] != 0
        || emb.i[0] == 0
        || emb.i[0] != exp.i[0]
        || emb.i[1] == 0
        || emb.i[1] != exp.i[1]
        || emb.i[1] % 8 != 0
        || exp.i[3] == 0
        || emb.t[0] == none
        || emb.t[1] == none
        || emb.t[2] == none
        || exp.t[0] == none
        || exp.t[1] != emb.t[0]
        || exp.t[2] != none
    {
        return None;
    }
    if let Some(n_idx) = i_norm {
        let norm = g.insts.get(n_idx)?;
        if norm.op != DevOp::Qwen4Hc as u16
            || norm.i[2] != 1
            || emb.i[1] != 2048
            || norm.i[0] != exp.i[0]
            || norm.i[3] != exp.i[3]
            || norm.i[1] != exp.i[3] * 2048
            || norm.i[4] != 2048
            || norm.t[0] == none
            || norm.t[1] != exp.t[0]
            || norm.t[2] == none
            || norm.t[3] != exp.t[3]
        {
            return None;
        }
    }
    Some((i_emb, i_exp, i_norm))
}

/// Replace any remaining interpreter segment consisting solely of `[Embed, Qwen4Hc(mode=0)]` or
/// `[Embed, Qwen4Hc(mode=0), Qwen4Hc(mode=1)]` (Qwen4's `s0`) with a fused Hopper PDL kernel when
/// no downstream interpreter segment depends on its counters, eliminating the last cooperative
/// `interp_sm90a` launch so the decode rung can execute with zero device counters.
pub(super) fn replace_qwen4_embed_expand(
    routes: &mut [Option<super::cublaslt::LibraryRoute>],
    moe: &MoeLt,
    g: &DevProg,
    devp: &[DeviceMem],
) -> usize {
    let Some(kernel) = moe.qwen4_embed_expand else {
        return 0;
    };
    let none = packet::dev::TENSOR_NONE16;
    let base = |h: u16| {
        if h == none {
            0
        } else {
            devp[h as usize].base
        }
    };
    let segs = g.gq_seg_ofs.len().saturating_sub(1);
    let mut replaced = 0usize;
    for seg in 0..segs.min(routes.len()) {
        if routes[seg].is_some() || routes[seg + 1..].iter().any(Option::is_none) {
            continue;
        }
        let Some((i_emb, i_exp, i_norm)) = qwen4_embed_expand_seg(g, seg) else {
            continue;
        };
        let (emb, exp) = (&g.insts[i_emb], &g.insts[i_exp]);
        let (h_norm, gamma, eps, offset) = match i_norm {
            Some(ni) => {
                let n = &g.insts[ni];
                (
                    base(n.t[0]),
                    base(n.t[2]),
                    f32::from_bits(n.fj[0]),
                    f32::from_bits(n.fj[1]),
                )
            }
            None => (0, 0, 0.0, 0.0),
        };
        routes[seg] = Some(super::cublaslt::LibraryRoute::Qwen4HcPost(
            Qwen4HcPostRoute::EmbedExpand {
                be: Arc::clone(&moe.be),
                kernel,
                pdl: moe.pdl,
                h: base(exp.t[0]),
                x_embed: base(emb.t[0]),
                table: base(emb.t[1]),
                ids: base(emb.t[2]),
                active: base(exp.t[3]),
                h_norm,
                gamma,
                rows: emb.i[0],
                hidden: emb.i[1],
                hc_count: exp.i[3],
                scale: f32::from_bits(emb.fj[0]),
                eps,
                offset,
            },
        ));
        replaced += 1;
    }
    replaced
}

/// Fuse Qwen4's 6-op layer-1 PLE decode `Light` segment (`[Hc(1) k_norm, Hc(1) q_norm, Ple(0),
/// Hc(1) gv_norm, Ple(1), Hc(1) hc_norm]`) into one register-resident Hopper PDL kernel.
pub(super) fn replace_qwen4_ple_decode(
    routes: &mut [Option<super::cublaslt::LibraryRoute>],
    moe: &MoeLt,
    g: &DevProg,
    qwen_light: &[(usize, Vec<usize>)],
    devp: &[DeviceMem],
) -> usize {
    let Some(kernel) = moe.qwen4_ple_dec else {
        return 0;
    };
    let none = packet::dev::TENSOR_NONE16;
    let base = |h: u16| {
        if h == none {
            0
        } else {
            devp[h as usize].base
        }
    };
    let mut replaced = 0usize;
    for (seg, insts) in qwen_light {
        if !matches!(
            routes.get(*seg).and_then(Option::as_ref),
            Some(super::cublaslt::LibraryRoute::Light(_))
        ) {
            continue;
        }
        let [i_kn, i_qn, i_gate, i_gvn, i_conv, i_hcn] = insts[..] else {
            continue;
        };
        let (kn, qn, gate, gvn, conv, hcn) = (
            &g.insts[i_kn],
            &g.insts[i_qn],
            &g.insts[i_gate],
            &g.insts[i_gvn],
            &g.insts[i_conv],
            &g.insts[i_hcn],
        );
        let rows = gate.i[0];
        let hc = gate.i[3];
        let full = hc * 2048;
        let ok = rows > 0
            && hc > 0
            && gate.i[1] == 2048
            && kn.op == DevOp::Qwen4Hc as u16
            && kn.i[2] == 1
            && kn.i[0] == rows
            && kn.i[1] == full
            && kn.i[3] == hc
            && kn.i[4] == 2048
            && qn.op == DevOp::Qwen4Hc as u16
            && qn.i[2] == 1
            && qn.i[0] == rows
            && qn.i[1] == full
            && qn.i[3] == hc
            && qn.i[4] == 2048
            && gate.op == DevOp::Qwen4Ple as u16
            && gate.i[5] == 0
            && gate.t[1] == kn.t[0]
            && gate.t[2] == qn.t[0]
            && gate.t[4] == kn.t[3]
            && gvn.op == DevOp::Qwen4Hc as u16
            && gvn.i[2] == 1
            && gvn.i[0] == rows
            && gvn.i[1] == full
            && gvn.i[3] == hc
            && gvn.i[4] == 2048
            && gvn.t[1] == gate.t[0]
            && gvn.t[3] == kn.t[3]
            && conv.op == DevOp::Qwen4Ple as u16
            && conv.i[5] == 1
            && conv.i[0] == full
            && conv.i[2] == rows
            && conv.i[1] >= 1
            && conv.i[1] <= 8
            && conv.i[4] >= 1
            && (conv.i[1] - 1) * conv.i[4] <= 16
            && conv.t[0] == qn.t[1]
            && conv.t[1] == gvn.t[0]
            && conv.t[4] == gate.t[0]
            && conv.t[5] == kn.t[3]
            && hcn.op == DevOp::Qwen4Hc as u16
            && hcn.i[2] == 1
            && hcn.i[0] == rows
            && hcn.i[1] == full
            && hcn.i[3] == hc
            && hcn.i[4] == 2048
            && hcn.t[1] == conv.t[0]
            && hcn.t[3] == kn.t[3];
        if !ok {
            continue;
        }
        routes[*seg] = Some(super::cublaslt::LibraryRoute::Qwen4HcPost(
            Qwen4HcPostRoute::PleDecodeFused {
                be: Arc::clone(&moe.be),
                kernel,
                pdl: moe.pdl,
                h: base(conv.t[0]),
                h_norm: base(hcn.t[0]),
                history: base(conv.t[3]),
                k_raw: base(kn.t[1]),
                v_in: base(gate.t[3]),
                g_k: base(kn.t[2]),
                g_q: base(qn.t[2]),
                g_gv: base(gvn.t[2]),
                w_conv: base(conv.t[2]),
                g_hc: base(hcn.t[2]),
                active: base(kn.t[3]),
                rows,
                hc_count: hc,
                conv_w: conv.i[1],
                dilation: conv.i[4],
                eps_k: f32::from_bits(kn.fj[0]),
                off_k: f32::from_bits(kn.fj[1]),
                eps_q: f32::from_bits(qn.fj[0]),
                off_q: f32::from_bits(qn.fj[1]),
                ple_scale: f32::from_bits(gate.fj[0]),
                ple_eps: f32::from_bits(gate.fj[1]),
                eps_gv: f32::from_bits(gvn.fj[0]),
                off_gv: f32::from_bits(gvn.fj[1]),
                eps_hc: f32::from_bits(hcn.fj[0]),
                off_hc: f32::from_bits(hcn.fj[1]),
            },
        ));
        replaced += 1;
    }
    replaced
}

pub(super) fn decode_routes(
    be: &Arc<CudaBackend>,
    owner: &mut Option<Arc<MoeLt>>,
    lt: &Arc<Lt>,
    directories: &[&Path],
    profile: &str,
    segments: &[Option<MoeLtSegment>],
    min_capacity: u32,
    insts: &mut [DevInst64],
    devp: &[DeviceMem],
) -> Result<Vec<Option<super::cublaslt::LibraryRoute>>> {
    let mut routes = Vec::with_capacity(segments.len());
    for segment in segments {
        let route = match segment {
            Some(segment) => {
                if owner.is_none() {
                    *owner = Some(MoeLt::load(
                        be,
                        lt,
                        directories,
                        profile,
                        segment,
                        min_capacity,
                    )?);
                }
                let moe = owner.as_ref().expect("loaded above");
                Some(super::cublaslt::LibraryRoute::Moe(
                    moe.route(segment, insts, devp)?,
                ))
            }
            None => None,
        };
        routes.push(route);
    }
    Ok(routes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use packet::dev::StreamEnt;

    const ROLE: u8 = plow_asset::segment_roles::MOE_PREFILL_CUBLASLT;
    const CAPACITY: u64 = 1024 * 8 + 128 * 128;

    fn fixture() -> (DevProg, Vec<DevTensor>) {
        let mut insts = vec![
            DevInst64 {
                op: DevOp::Nop as u16,
                blocks: 1,
                ..Default::default()
            };
            4
        ];
        for inst in &mut insts {
            inst.t.fill(packet::dev::TENSOR_NONE16);
        }
        // Handles: 0 fug, 1 xn2, 2 ewt, 3 meta, 4 rowtok, 5 part, 6 rowpart, 7 rowgate, 8 table.
        insts[0].op = DevOp::MoeAlignGemmaPf as u16;
        insts[0].t[..5].copy_from_slice(&[3, 8, 4, 6, 7]);
        insts[0].i[..3].copy_from_slice(&[1024, 128, 8]);
        insts[1].op = DevOp::MoeGroupGluGemmaPf as u16;
        insts[1].t[..5].copy_from_slice(&[0, 1, 2, 3, 4]);
        insts[1].i[..3].copy_from_slice(&[704, 2816, 128]);
        insts[2].op = DevOp::MoeGroupDownGemmaPf as u16;
        insts[2].t[..6].copy_from_slice(&[5, 0, 2, 3, 6, 7]);
        insts[2].i[..3].copy_from_slice(&[2816, 704, 128]);
        let stream: Vec<_> = [(0, 0), (1, 1), (2, 1), (3, 2)]
            .into_iter()
            .map(|(inst, seg)| StreamEnt {
                inst,
                seg,
                ..Default::default()
            })
            .collect();
        let tensors = [
            CAPACITY * 704 * 2,
            1024 * 2816 * 2,
            128 * 16,
            (3 * 128 + 2) * 4,
            CAPACITY * 4,
            1024 * 8 * 2816 * 4,
            CAPACITY * 4,
            CAPACITY * 4,
            1024 * 8 * 8,
        ]
        .into_iter()
        .map(|bytes| DevTensor {
            name: "act".into(),
            bytes,
            init: None,
        })
        .collect();
        (
            DevProg {
                t: 1024,
                role: packet::devbuild::ProgramRole::PrefillBucket { rows: 1024 },
                n_counter: 0,
                insts,
                stream: stream.clone(),
                stream_ofs: vec![0],
                stream_len: vec![4],
                waits: vec![],
                succs: vec![],
                gq_stream: stream,
                gq_seg_ofs: vec![0, 1, 3, 4],
                l2_domains: 0,
            },
            tensors,
        )
    }

    #[test]
    fn accepts_the_emitted_glu_down_pair() {
        let (program, tensors) = fixture();
        let routes = segments(&program, &tensors, &[0, ROLE, 0]).unwrap();
        let route = routes[1].expect("routed pair");
        assert_eq!((route.glu, route.down), (1, 2));
        assert_eq!(
            (route.hidden, route.inter, route.experts, route.average_rows),
            (2816, 704, 128, 64)
        );
        assert_eq!(u64::from(route.capacity), CAPACITY);
        assert!(routes[0].is_none() && routes[2].is_none());
        assert!(segments(&program, &tensors, &[0, 0, 0])
            .unwrap()
            .iter()
            .all(Option::is_none));
        assert!(segments(&program, &tensors, &[0, ROLE]).is_err());
    }

    #[test]
    fn grouped_shared_sum_needs_matching_fp8_operands_and_full_rows() {
        let (mut p, mut ts) = fixture();
        ts[0].bytes = CAPACITY * 512 * 2;
        p.insts[1].i[..2].copy_from_slice(&[512, 1536]);
        p.insts[2].i[..2].copy_from_slice(&[1536, 512]);
        p.insts[1].t[6] = 9;
        p.insts[2].t[6] = 9;
        let args = MoeSharedCombineArgs {
            out: 10,
            shared: 11,
            part: 5,
            hidden: 1536,
            rows: 1024,
            k: 8,
        };
        let mut d = packet::dev::DevInst {
            blocks: 1,
            ..Default::default()
        };
        args.apply(&mut d);
        p.insts[3] = d.pack();
        for bytes in [128 * 16, 1024 * 1536 * 2, 1024 * 1536 * 2] {
            ts.push(DevTensor {
                name: "act".into(),
                bytes,
                init: None,
            });
        }
        p.stream[3].seg = 1;
        p.gq_stream[3].seg = 1;
        p.gq_seg_ofs = vec![0, 1, 4];
        let roles = [0, ROLE];
        assert_eq!(packet_role_segments(&p, &roles, &ts).unwrap(), roles);
        let routes = segments(&p, &ts, &roles).unwrap();
        assert_eq!(routes[1].unwrap().shared_sum.unwrap().shared, 11);
        assert_eq!(instructions(&routes), [(1, 1), (1, 2), (1, 3)]);
        for edit in [
            |p: &mut DevProg| p.insts[3].t[3] = 1,
            |p: &mut DevProg| p.insts[3].t[1] = 2,
            |p: &mut DevProg| p.insts[3].i[2] -= 1,
            |p: &mut DevProg| p.insts[3].i[1] = 4,
            |p: &mut DevProg| p.insts[3].i[3] = 1,
            |p: &mut DevProg| p.insts[3].i[7] = 1,
            |p: &mut DevProg| p.insts[1].t[6] = packet::dev::TENSOR_NONE16,
            |p: &mut DevProg| p.insts.push(p.insts[3]),
        ] {
            let mut bad = p.clone();
            edit(&mut bad);
            assert!(segments(&bad, &ts, &roles).is_err());
        }
        ts[11].bytes -= 1;
        assert!(segments(&p, &ts, &roles).is_err());
    }

    #[test]
    fn accepts_the_pair_with_the_prefill_combine() {
        let (mut program, mut tensors) = fixture();
        let comb = &mut program.insts[3];
        comb.op = DevOp::MoeCombineNormGemmaPf as u16;
        comb.t[..4].copy_from_slice(&[9, 5, 10, 11]);
        comb.i[..3].copy_from_slice(&[2816, 8, 1024]);
        for bytes in [1024 * 2816 * 2, 1024 * 2816 * 2, 2816 * 2] {
            tensors.push(DevTensor {
                name: "act".into(),
                bytes,
                init: None,
            });
        }
        program.stream[3].seg = 1;
        program.gq_stream[3].seg = 1;
        program.gq_seg_ofs = vec![0, 1, 4];
        let roles = [0, ROLE];
        assert_eq!(
            packet_role_segments(&program, &roles, &tensors).unwrap(),
            roles
        );
        let route = segments(&program, &tensors, &roles).unwrap()[1].expect("routed tail");
        let tail = route.pf_tail.expect("prefill combine");
        assert_eq!(
            (tail.combine, tail.handles, tail.tokens),
            (3, [9, 10, 11], 1024)
        );
        assert_eq!(instructions(&[None, Some(route)]), [(1, 1), (1, 2), (1, 3)]);
        // The combine must read the down op's part, at k = 8.
        for edit in [
            |p: &mut DevProg| p.insts[3].t[1] = 1,
            |p: &mut DevProg| p.insts[3].i[1] = 4,
        ] {
            let saved = program.insts[3];
            edit(&mut program);
            assert!(segments(&program, &tensors, &roles).is_err());
            program.insts[3] = saved;
        }
    }

    #[test]
    fn accepts_the_w8a8_chain() {
        // 0 align, 1 activation quant, 2 GLU, 3 fu quant, 4 DOWN, 5 combine.
        let mut insts = vec![
            DevInst64 {
                op: DevOp::Nop as u16,
                blocks: 1,
                ..Default::default()
            };
            6
        ];
        for inst in &mut insts {
            inst.t.fill(packet::dev::TENSOR_NONE16);
        }
        // Handles: 0 fug, 1 xq, 2 ewt, 3 meta, 4 rowtok, 5 part, 6 rowpart, 7 rowgate, 8 table,
        // 9 ascale, 10 est, 11 fuq, 12 fus, 13 comb, 14 h1, 15 gamma, 16 xn2.
        insts[0].op = DevOp::MoeAlignGemmaPf as u16;
        insts[0].t[..5].copy_from_slice(&[3, 8, 4, 6, 7]);
        insts[0].i[..3].copy_from_slice(&[1024, 128, 8]);
        insts[1].op = DevOp::QuantFp8 as u16;
        insts[1].t[..3].copy_from_slice(&[1, 16, 9]);
        insts[1].i[..2].copy_from_slice(&[1024, 2816]);
        insts[2].op = DevOp::MoeGroupGluGemmaPfW8a8 as u16;
        insts[2].t[..7].copy_from_slice(&[0, 1, 2, 3, 4, 9, 10]);
        insts[2].i[..3].copy_from_slice(&[704, 2816, 128]);
        insts[3].op = DevOp::QuantFp8 as u16;
        insts[3].t[..3].copy_from_slice(&[11, 0, 12]);
        insts[3].i[..2].copy_from_slice(&[CAPACITY as u32, 704]);
        insts[4].op = DevOp::MoeGroupDownGemmaPfW8a8 as u16;
        insts[4].t[..8].copy_from_slice(&[5, 11, 2, 3, 6, 7, 10, 12]);
        insts[4].i[..3].copy_from_slice(&[2816, 704, 128]);
        insts[5].op = DevOp::MoeCombineNormGemmaPf as u16;
        insts[5].t[..4].copy_from_slice(&[13, 5, 14, 15]);
        insts[5].i[..3].copy_from_slice(&[2816, 8, 1024]);
        let segs = [0, 0, 1, 1, 1, 1];
        let stream: Vec<_> = (0..6u32)
            .map(|inst| StreamEnt {
                inst,
                seg: segs[inst as usize],
                ..Default::default()
            })
            .collect();
        let tensors = [
            CAPACITY * 704 * 2,
            1024 * 2816,
            128 * 16,
            (3 * 128 + 2) * 4,
            CAPACITY * 4,
            1024 * 8 * 2816 * 4,
            CAPACITY * 4,
            CAPACITY * 4,
            1024 * 8 * 8,
            1024 * 4,
            128 * 16,
            CAPACITY * 704,
            CAPACITY * 4,
            1024 * 2816 * 2,
            1024 * 2816 * 2,
            2816 * 2,
            1024 * 2816 * 2,
        ]
        .into_iter()
        .map(|bytes| DevTensor {
            name: "act".into(),
            bytes,
            init: None,
        })
        .collect::<Vec<_>>();
        let mut program = DevProg {
            t: 1024,
            role: packet::devbuild::ProgramRole::PrefillBucket { rows: 1024 },
            n_counter: 0,
            insts,
            stream: stream.clone(),
            stream_ofs: vec![0],
            stream_len: vec![6],
            waits: vec![],
            succs: vec![],
            gq_stream: stream,
            gq_seg_ofs: vec![0, 2, 6],
            l2_domains: 0,
        };
        let roles = [0, ROLE];
        assert_eq!(
            packet_role_segments(&program, &roles, &tensors).unwrap(),
            roles
        );
        let route = segments(&program, &tensors, &roles).unwrap()[1].expect("routed chain");
        assert_eq!((route.glu, route.down), (2, 4));
        assert_eq!(
            route.fp8.map(|f| (f.quant, f.handles)),
            Some((Some(3), [9, 10, 12]))
        );
        assert_eq!(route.pf_tail.map(|t| t.combine), Some(5));
        assert_eq!(
            instructions(&[None, Some(route)]),
            [(1, 2), (1, 4), (1, 5), (1, 3)]
        );
        // The fu quant must feed the DOWN, and the DOWN must read the GLU's scale table. The
        // activation quant must write the GLU's xq and ascale over [tokens, hidden], unfolded,
        // in an earlier segment.
        let edits: [fn(&mut DevProg); 9] = [
            |p| p.insts[3].t[0] = 1,
            |p| p.insts[4].t[6] = 9,
            |p| p.insts[1].op = DevOp::Nop as u16,
            |p| p.insts[1].t[0] = 11,
            |p| p.insts[1].t[2] = 12,
            |p| p.insts[1].t[3] = 0,
            |p| p.insts[1].i[0] = 512,
            |p| p.insts[1].i[1] = 704,
            |p| {
                p.stream.remove(1);
            },
        ];
        for edit in edits {
            let saved = (program.insts.clone(), program.stream.clone());
            edit(&mut program);
            assert!(segments(&program, &tensors, &roles).is_err());
            (program.insts, program.stream) = saved;
        }
    }

    #[test]
    fn accepts_the_w8a8_chain_with_the_router_prologue() {
        // 0 RmsNorm, 1 router, 2 align, 3 activation quant, 4 GLU, 5 fu quant, 6 DOWN, 7 combine,
        // one segment (PLOW_EMIT_MOE_PF_LT_ROUTE).
        let mut insts = vec![
            DevInst64 {
                op: DevOp::Nop as u16,
                blocks: 1,
                ..Default::default()
            };
            8
        ];
        for inst in &mut insts {
            inst.t.fill(packet::dev::TENSOR_NONE16);
        }
        // Handles as accepts_the_w8a8_chain, plus 17 x, 18 norm gamma, 19 router proj,
        // 20 router scale, 21 per-expert scale.
        insts[0].op = DevOp::RmsNorm as u16;
        insts[0].t[..3].copy_from_slice(&[16, 17, 18]);
        insts[0].i[..3].copy_from_slice(&[1024, 2816, 0]);
        insts[1].op = DevOp::MoeRouterGemmaPf as u16;
        insts[1].t[..5].copy_from_slice(&[8, 17, 19, 20, 21]);
        insts[1].i[..4].copy_from_slice(&[2816, 128, 8, 1024]);
        insts[2].op = DevOp::MoeAlignGemmaPf as u16;
        insts[2].t[..5].copy_from_slice(&[3, 8, 4, 6, 7]);
        insts[2].i[..3].copy_from_slice(&[1024, 128, 8]);
        insts[3].op = DevOp::QuantFp8 as u16;
        insts[3].t[..3].copy_from_slice(&[1, 16, 9]);
        insts[3].i[..2].copy_from_slice(&[1024, 2816]);
        insts[4].op = DevOp::MoeGroupGluGemmaPfW8a8 as u16;
        insts[4].t[..7].copy_from_slice(&[0, 1, 2, 3, 4, 9, 10]);
        insts[4].i[..3].copy_from_slice(&[704, 2816, 128]);
        insts[5].op = DevOp::QuantFp8 as u16;
        insts[5].t[..3].copy_from_slice(&[11, 0, 12]);
        insts[5].i[..2].copy_from_slice(&[CAPACITY as u32, 704]);
        insts[6].op = DevOp::MoeGroupDownGemmaPfW8a8 as u16;
        insts[6].t[..8].copy_from_slice(&[5, 11, 2, 3, 6, 7, 10, 12]);
        insts[6].i[..3].copy_from_slice(&[2816, 704, 128]);
        insts[7].op = DevOp::MoeCombineNormGemmaPf as u16;
        insts[7].t[..4].copy_from_slice(&[13, 5, 14, 15]);
        insts[7].i[..3].copy_from_slice(&[2816, 8, 1024]);
        let stream: Vec<_> = (0..8u32)
            .map(|inst| StreamEnt {
                inst,
                seg: 0,
                ..Default::default()
            })
            .collect();
        let tensors = [
            CAPACITY * 704 * 2,
            1024 * 2816,
            128 * 16,
            (3 * 128 + 2) * 4,
            CAPACITY * 4,
            1024 * 8 * 2816 * 4,
            CAPACITY * 4,
            CAPACITY * 4,
            1024 * 8 * 8,
            1024 * 4,
            128 * 16,
            CAPACITY * 704,
            CAPACITY * 4,
            1024 * 2816 * 2,
            1024 * 2816 * 2,
            2816 * 2,
            1024 * 2816 * 2,
            1024 * 2816 * 2,
            2816 * 2,
            128 * 2816 * 2,
            2816 * 2,
            128 * 2,
        ]
        .into_iter()
        .map(|bytes| DevTensor {
            name: "act".into(),
            bytes,
            init: None,
        })
        .collect::<Vec<_>>();
        let mut program = DevProg {
            t: 1024,
            role: packet::devbuild::ProgramRole::PrefillBucket { rows: 1024 },
            n_counter: 0,
            insts,
            stream: stream.clone(),
            stream_ofs: vec![0],
            stream_len: vec![8],
            waits: vec![],
            succs: vec![],
            gq_stream: stream,
            gq_seg_ofs: vec![0, 8],
            l2_domains: 0,
        };
        let roles = [ROLE];
        assert_eq!(
            packet_role_segments(&program, &roles, &tensors).unwrap(),
            roles
        );
        let route = segments(&program, &tensors, &roles).unwrap()[0].expect("routed prologue");
        assert_eq!((route.glu, route.down), (4, 6));
        assert_eq!(
            route.prologue.map(|p| (p.norm, p.top_k, p.rows)),
            Some((0, 8, 1024))
        );
        let mut covered: Vec<_> = instructions(&[Some(route)])
            .into_iter()
            .map(|(_, i)| i)
            .collect();
        covered.sort_unstable();
        assert_eq!(covered, (0..8).collect::<Vec<_>>());
        // The router must read the norm's input, the align the router's table, the quant the
        // norm's output, and the norm must not carry the weight offset; a seven-instruction
        // segment is no role.
        let edits: [fn(&mut DevProg); 4] = [
            |p| p.insts[1].t[1] = 16,
            |p| p.insts[2].t[1] = 4,
            |p| p.insts[3].t[1] = 17,
            |p| p.insts[0].i[7] = 1,
        ];
        for edit in edits {
            let saved = program.insts.clone();
            edit(&mut program);
            assert!(segments(&program, &tensors, &roles).is_err());
            program.insts = saved;
        }
        program.gq_stream.remove(0);
        program.gq_seg_ofs = vec![0, 7];
        assert!(packet_role_segments(&program, &roles, &tensors).is_err());
    }

    #[test]
    fn packet_role_validator_takes_the_two_instruction_library_segment() {
        let (program, tensors) = fixture();
        assert_eq!(
            packet_role_segments(&program, &[0, ROLE, 0], &tensors).unwrap(),
            [0, ROLE, 0]
        );
        // A segment of one instruction (or of three) is not this role.
        for (bounds, segs) in [([0, 1, 2, 4], [0, 1, 2, 2]), ([0, 1, 4, 4], [0, 1, 1, 1])] {
            let (mut split, tensors) = fixture();
            split.gq_seg_ofs = bounds.to_vec();
            for entry in split.stream.iter_mut().chain(&mut split.gq_stream) {
                entry.seg = segs[entry.inst as usize];
            }
            assert!(packet_role_segments(&split, &[0, ROLE, 0], &tensors).is_err());
        }
    }

    #[test]
    fn rejects_foreign_operands_geometry_and_short_tables() {
        let roles = [0, ROLE, 0];
        let edits: [fn(&mut DevProg, &mut Vec<DevTensor>); 6] = [
            |p, _| p.insts[2].t[1] = 1,
            |p, _| p.insts[2].i[1] = 712,
            |p, _| {
                p.insts[1].i[0] = 700;
                p.insts[2].i[1] = 700;
            },
            |p, _| p.insts[0].op = DevOp::Nop as u16,
            |p, _| {
                p.stream[3].seg = 1;
                p.gq_stream[3].seg = 1;
                p.gq_seg_ofs = vec![0, 1, 4, 4];
            },
            |_, t| t[6].bytes -= 4,
        ];
        for edit in edits {
            let (mut program, mut tensors) = fixture();
            edit(&mut program, &mut tensors);
            assert!(segments(&program, &tensors, &roles).is_err());
        }
    }

    const DECODE_ROLE: u8 = plow_asset::segment_roles::MOE_DECODE_CUBLASLT;

    /// A 16-row decode rung of the grouped arm (threshold 8): align | glu, down | nop.
    fn decode_fixture() -> (DevProg, Vec<DevTensor>) {
        let (mut program, mut tensors) = fixture();
        program.t = 16;
        program.role = packet::devbuild::ProgramRole::DecodeRung { rows: 16 };
        // Handles: 0 fug, 1 xn2, 2 ewt, 3 meta, 4 rowtok, 5 part, 6 rowpart, 7 rowgate,
        // 8 table, 9 x, 10 gamma.
        tensors.extend([16 * 2816 * 2, 2816 * 2].map(|bytes| DevTensor {
            name: "act".into(),
            bytes,
            init: None,
        }));
        program.insts[0].i[..4].copy_from_slice(&[16, 128, 8, 8]);
        let glu = &mut program.insts[1];
        glu.op = DevOp::MoeExpertGluNormGemma as u16;
        glu.t = [0, 9, 8, 2, 10, 1, 3, 4];
        glu.i = [8, 704, 2816, 128, 0, 16, 8, 0];
        glu.fj[0] = 1e-6f32.to_bits();
        let down = &mut program.insts[2];
        down.op = DevOp::MoeExpertDownGemma as u16;
        down.t = [5, 0, 8, 2, 2, 3, 6, 7];
        down.i = [8, 2816, 704, 128, 0, 16, 8, 0];
        (program, tensors)
    }

    #[test]
    fn accepts_the_grouped_decode_glu_down_pair() {
        let (program, tensors) = decode_fixture();
        let routes = decode_segments(&program, &tensors, &[0, DECODE_ROLE, 0]).unwrap();
        let route = routes[1].expect("routed pair");
        assert_eq!((route.glu, route.down), (1, 2));
        assert_eq!(
            (
                route.hidden,
                route.inter,
                route.experts,
                route.average_rows,
                route.act
            ),
            (2816, 704, 128, 1, 0)
        );
        assert_eq!(u64::from(route.capacity), 16 * 8 + 128 * ALIGN_PAD);
        assert_eq!(route.handles, [2, 3, 4, 6, 7, 1, 0, 5]);
        assert_eq!(
            route.norm,
            Some(Norm {
                x: 9,
                gamma: 10,
                rows: 16,
                eps_bits: 1e-6f32.to_bits()
            })
        );
        assert_eq!(instructions(&routes), [(1, 1), (1, 2)]);
        assert!(routes[0].is_none() && routes[2].is_none());
        assert!(decode_segments(&program, &tensors, &[0, 0, 0])
            .unwrap()
            .iter()
            .all(Option::is_none));
        // The prefill validator does not take the decode pair and vice versa.
        assert!(segments(&program, &tensors, &[0, ROLE, 0]).is_err());
        let (prefill, tensors) = fixture();
        assert!(decode_segments(&prefill, &tensors, &[0, DECODE_ROLE, 0]).is_err());
        assert_eq!(
            packet_role_segments(&program, &[0, DECODE_ROLE, 0], &tensors).unwrap(),
            [0, DECODE_ROLE, 0]
        );
    }

    /// `decode_fixture` with the layer tail in the routed segment: align | glu, down, comb, nrn | nop.
    fn decode_tail_fixture() -> (DevProg, Vec<DevTensor>) {
        let (mut program, mut tensors) = decode_fixture();
        // Handles: 11 comb, 12 h1, 13 g_pf2, 14 hn, 15 g_po, 16 gn.
        let row = 16 * 2816 * 2;
        tensors.extend(
            [row, row, 2816 * 2, row, 2816 * 2, 2816 * 2].map(|bytes| DevTensor {
                name: "act".into(),
                bytes,
                init: None,
            }),
        );
        let nop = program.insts[3];
        program.insts.splice(3..3, [nop, nop]);
        let comb = &mut program.insts[3];
        comb.op = DevOp::MoeCombineNormGemma as u16;
        comb.t[..4].copy_from_slice(&[11, 5, 12, 13]);
        comb.i[..3].copy_from_slice(&[2816, 8, 16]);
        comb.fj[0] = 1e-6f32.to_bits();
        let nrn = &mut program.insts[4];
        nrn.op = DevOp::NormResidualNorm as u16;
        nrn.t[..6].copy_from_slice(&[14, 9, 9, 11, 15, 16]);
        nrn.i[..2].copy_from_slice(&[16, 2816]);
        nrn.fj[..2].copy_from_slice(&[1e-6f32.to_bits(), 0.5f32.to_bits()]);
        let stream: Vec<_> = [(0, 0), (1, 1), (2, 1), (3, 1), (4, 1), (5, 2)]
            .into_iter()
            .map(|(inst, seg)| StreamEnt {
                inst,
                seg,
                ..Default::default()
            })
            .collect();
        program.stream = stream.clone();
        program.gq_stream = stream;
        program.stream_len = vec![6];
        program.gq_seg_ofs = vec![0, 1, 5, 6];
        (program, tensors)
    }

    #[test]
    fn accepts_the_decode_pair_with_the_layer_tail() {
        let (program, tensors) = decode_tail_fixture();
        let roles = [0, DECODE_ROLE, 0];
        let routes = decode_segments(&program, &tensors, &roles).unwrap();
        let route = routes[1].expect("routed pair");
        assert_eq!(
            route.tail,
            Some(Tail {
                combine: 3,
                nrn: 4,
                quant: None,
                x: 9,
                handles: [14, 11, 12, 13, 15, 16],
                eps_comb_bits: 1e-6f32.to_bits(),
                eps_bits: 1e-6f32.to_bits(),
                scale_bits: 0.5f32.to_bits(),
            })
        );
        assert_eq!(instructions(&routes), [(1, 1), (1, 2), (1, 3), (1, 4)]);
        assert_eq!(
            packet_role_segments(&program, &roles, &tensors).unwrap(),
            roles
        );
        // A prefill segment never carries the decode tail (four instructions pass the role
        // validator only as the W8A8 chain, which the route checks).
        assert!(segments(&program, &tensors, &[0, ROLE, 0]).is_err());

        let edits: [fn(&mut DevProg, &mut Vec<DevTensor>); 7] = [
            |p, _| p.insts[3].t[1] = 7,
            |p, _| p.insts[3].i[1] = 4,
            |p, _| p.insts[4].t[2] = 14,
            |p, _| p.insts[4].t[3] = 12,
            |p, _| p.insts[4].i[0] = 8,
            |p, _| p.insts[4].op = DevOp::RmsNorm as u16,
            |_, t| t[12].bytes -= 2,
        ];
        for edit in edits {
            let (mut program, mut tensors) = decode_tail_fixture();
            edit(&mut program, &mut tensors);
            assert!(decode_segments(&program, &tensors, &roles).is_err());
        }
        // Three instructions: the tail is all or nothing.
        let (mut program, tensors) = decode_tail_fixture();
        program.gq_seg_ofs = vec![0, 1, 4, 6];
        for entry in program.stream.iter_mut().chain(&mut program.gq_stream) {
            entry.seg = [0, 1, 1, 1, 2, 2][entry.inst as usize];
        }
        assert!(decode_segments(&program, &tensors, &roles).is_err());
    }

    #[test]
    fn accepts_w8a8_decode_pair_with_layer_tail() {
        let (mut program, mut tensors) = decode_tail_fixture();
        // Add expert scale table (handle 17) and separate residual stream x (handle 18).
        tensors.push(DevTensor {
            name: "est".into(),
            bytes: 128 * 16,
            init: None,
        });
        tensors.push(DevTensor {
            name: "x".into(),
            bytes: 16 * 2816 * 2,
            init: None,
        });
        let glu = &mut program.insts[1];
        glu.op = DevOp::MoeExpertGluGemmaFp8 as u16;
        glu.t[1] = 1; // moe_xn2
        glu.t[4] = 17; // est
        glu.t[5] = packet::dev::TENSOR_NONE16;
        glu.i[4] = 0; // soff
        glu.i[7] = 0; // mlp_act
        let down = &mut program.insts[2];
        down.op = DevOp::MoeExpertDownGemmaFp8 as u16;
        down.t[4] = 17; // est
        let nrn = &mut program.insts[4];
        nrn.t[1] = 18; // x (residual stream, distinct from moe_xn2)
        nrn.t[2] = 18;
        let roles = [0, DECODE_ROLE, 0];
        let routes = decode_segments(&program, &tensors, &roles).unwrap();
        let route = routes[1].expect("routed W8A8 decode pair");
        assert!(route.norm.is_none());
        assert_eq!(
            route.fp8,
            Some(Fp8Ops {
                quant: None,
                handles: [packet::dev::TENSOR_NONE16, 17, packet::dev::TENSOR_NONE16],
                decode_rows: 16,
            })
        );
        assert_eq!(
            route.tail.map(|t| (t.x, t.combine, t.nrn)),
            Some((18, 3, 4))
        );
        assert_eq!(instructions(&routes), [(1, 1), (1, 2), (1, 3), (1, 4)]);
        // 5-op ABI 9 tail: absorb next-layer QuantFp8(xq, hn, ascale).
        let (mut p5, mut t5) = (program.clone(), tensors.clone());
        t5.push(DevTensor {
            name: "xqh".into(),
            bytes: 16 * 2816,
            init: None,
        });
        t5.push(DevTensor {
            name: "ash".into(),
            bytes: 16 * 4,
            init: None,
        });
        let mut q = DevInst64 {
            op: DevOp::QuantFp8 as u16,
            blocks: 1,
            ..Default::default()
        };
        q.t.fill(packet::dev::TENSOR_NONE16);
        q.t[..3].copy_from_slice(&[19, 14, 20]);
        q.i[..2].copy_from_slice(&[16, 2816]);
        p5.insts.insert(5, q);
        let stream5: Vec<_> = [(0, 0), (1, 1), (2, 1), (3, 1), (4, 1), (5, 1), (6, 2)]
            .into_iter()
            .map(|(inst, seg)| StreamEnt {
                inst,
                seg,
                ..Default::default()
            })
            .collect();
        p5.stream = stream5.clone();
        p5.gq_stream = stream5;
        p5.stream_len = vec![7];
        p5.gq_seg_ofs = vec![0, 1, 6, 7];
        let routes5 = decode_segments(&p5, &t5, &roles).unwrap();
        let route5 = routes5[1].expect("5-op W8A8 decode with fused quant");
        assert_eq!(route5.tail.and_then(|t| t.quant), Some((5, 19, 20)));
        assert_eq!(
            instructions(&routes5),
            [(1, 1), (1, 2), (1, 3), (1, 4), (1, 5)]
        );
        // Reject mismatched est handle.
        program.insts[2].t[4] = 16;
        assert!(decode_segments(&program, &tensors, &roles).is_err());
    }

    #[test]
    fn decode_pair_rejects_rungs_below_the_threshold_and_foreign_operands() {
        let roles = [0, DECODE_ROLE, 0];
        let edits: [fn(&mut DevProg, &mut Vec<DevTensor>); 8] = [
            |p, _| p.insts[0].i[0] = 4,
            |p, _| p.insts[1].i[6] = 32,
            |p, _| p.insts[1].i[5] = 8,
            |p, _| p.insts[2].t[5] = 4,
            |p, _| p.insts[1].t[4] = packet::dev::TENSOR_NONE16,
            |p, _| p.insts[1].i[4] = 2,
            |_, t| t[9].bytes -= 2,
            |_, t| t[5].bytes = 16 * 8 * 2816 * 4 - 4,
        ];
        for edit in edits {
            let (mut program, mut tensors) = decode_fixture();
            edit(&mut program, &mut tensors);
            assert!(decode_segments(&program, &tensors, &roles).is_err());
        }
    }

    #[test]
    fn qwen4_embed_expand_matcher_accepts_only_whole_matching_pairs() {
        let none = packet::dev::TENSOR_NONE16;
        let make = || {
            let mut emb = DevInst64 {
                op: DevOp::Embed as u16,
                blocks: 2,
                ..Default::default()
            };
            emb.t.fill(none);
            emb.t[..3].copy_from_slice(&[1, 2, 0]);
            emb.i[..2].copy_from_slice(&[4, 2048]);
            emb.fj[0] = 1.0f32.to_bits();

            let mut exp = DevInst64 {
                op: DevOp::Qwen4Hc as u16,
                blocks: 2,
                ..Default::default()
            };
            exp.t.fill(none);
            exp.t[..4].copy_from_slice(&[3, 1, none, 4]);
            exp.i[..4].copy_from_slice(&[4, 2048, 0, 4]);

            let stream: Vec<_> = [(0, 0), (0, 1), (1, 0), (1, 1)]
                .into_iter()
                .map(|(inst, slice)| StreamEnt {
                    inst,
                    slice,
                    seg: 0,
                    ..Default::default()
                })
                .collect();
            DevProg {
                t: 4,
                role: packet::devbuild::ProgramRole::DecodeRung { rows: 4 },
                n_counter: 2,
                insts: vec![emb, exp],
                stream: stream.clone(),
                stream_ofs: vec![0, 2],
                stream_len: vec![2, 2],
                waits: vec![],
                succs: vec![],
                gq_stream: stream,
                gq_seg_ofs: vec![0, 4],
                l2_domains: 0,
            }
        };
        assert_eq!(qwen4_embed_expand_seg(&make(), 0), Some((0, 1, None)));
        // 3-op [Embed, Hc(0), Hc(1)] (layer-0 s0 with grouped RMSNorm):
        let mut g3 = make();
        let mut norm = DevInst64 {
            op: DevOp::Qwen4Hc as u16,
            blocks: 2,
            ..Default::default()
        };
        norm.t.fill(none);
        norm.t[..4].copy_from_slice(&[5, 3, 6, 4]);
        norm.i[..5].copy_from_slice(&[4, 8192, 1, 4, 2048]);
        g3.insts.push(norm);
        g3.gq_stream.push(StreamEnt {
            inst: 2,
            slice: 0,
            seg: 0,
            ..Default::default()
        });
        g3.gq_stream.push(StreamEnt {
            inst: 2,
            slice: 1,
            seg: 0,
            ..Default::default()
        });
        g3.gq_seg_ofs[1] = 6;
        assert_eq!(qwen4_embed_expand_seg(&g3, 0), Some((0, 1, Some(2))));
        g3.insts[2].i[2] = 2;
        assert_eq!(qwen4_embed_expand_seg(&g3, 0), None);
        let mutations: [fn(&mut DevProg); 7] = [
            |g| g.insts[1].i[2] = 1,    // wrong HC mode
            |g| g.insts[0].i[2] = 1,    // non-zero embed pad
            |g| g.insts[0].i[1] = 2044, // hidden not multiple of 8
            |g| g.insts[1].i[0] = 8,    // rows mismatch
            |g| g.insts[1].t[1] = 5,    // x_embed mismatch
            |g| g.insts[1].i[3] = 0,    // hc_count == 0
            |g| {
                g.gq_seg_ofs[1] = 3;
            }, // partial slice
        ];
        for mutate in mutations {
            let mut g = make();
            mutate(&mut g);
            assert_eq!(qwen4_embed_expand_seg(&g, 0), None);
        }
    }
}
