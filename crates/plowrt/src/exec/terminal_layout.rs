//! The compact terminal's tail recognition: the last instructions of a prefill program that
//! compute one token from one row (norm, head GEMM, optional softcap, argmax, fin). Shared by the
//! packed terminal (CUDA) and the offline capability inventory, so it stays device-free.
use packet::dev::{DevInst64, DevOp};

pub(crate) fn is_head(op: u16) -> bool {
    [DevOp::Gemm, DevOp::GemmSmall, DevOp::GemmMed, DevOp::Gemv]
        .iter()
        .any(|&o| o as u16 == op)
}

/// The compact tail's five slots: [norm, head, softcap, argmax, fin]. A packet whose final
/// norm is not the generic RmsNorm (its tail ends [head, argmax, fin]) keeps the norm in the
/// body and the terminal gathers the head's already-normalized input rows: norm = Nop.
pub(crate) fn layout(
    insts: &[DevInst64],
    rows: u32,
    logits: usize,
    ids: usize,
) -> Option<[DevInst64; 5]> {
    let nop = DevInst64 {
        op: DevOp::Nop as u16,
        blocks: 1,
        ..Default::default()
    };
    let last = insts.get(insts.len().checked_sub(4)?..)?;
    let tail: [DevInst64; 5] = if last[0].op == DevOp::RmsNorm as u16 {
        [last[0], last[1], nop, last[2], last[3]]
    } else if is_head(last[1].op) && last[2].op == DevOp::Argmax as u16 {
        [nop, last[1], nop, last[2], last[3]]
    } else {
        insts.get(insts.len().checked_sub(5)?..)?.try_into().ok()?
    };
    let [norm, head, cap, max, fin] = tail;
    let post_norm = norm.op == DevOp::Nop as u16;
    let norm_v = if post_norm {
        None
    } else {
        Some(norm.as_rms_norm()?)
    };
    let head_v = head.as_gemm()?;
    let cap_v = if cap.op == DevOp::Nop as u16 {
        None
    } else {
        Some(cap.as_soft_cap()?)
    };
    let max_v = max.as_argmax()?;
    let fin_v = fin.as_argmax_fin()?;
    if rows == 0
        || !(head_v.op == DevOp::Gemm as u16 || (post_norm && is_head(head_v.op)))
        || norm_v.is_some_and(|n| n.rows != rows || n.feat == 0 || head_v.k != n.feat)
        || head_v.m != 1
        || head_v.n == 0
        || head_v.k == 0
        || head_v.a_row0 != rows - 1
        || (head_v.tmap_a == 0) != (head_v.tmap_b == 0)
        || norm_v.is_some_and(|n| head_v.a != n.out)
        || (post_norm && head_v.a == head_v.c)
        || head_v.c as usize != logits
        || cap_v.is_some_and(|c| c.out != head_v.c || c.x != head_v.c || c.elements != head_v.n)
        || max_v.x != head_v.c
        || max_v.n != head_v.n
        || max_v.n_batch > 1
        || fin_v.part != max_v.part
        || fin_v.ids as usize != ids
        || fin_v.n_blocks != max_v.blocks as u32
        || fin_v.n_batch > 1
        || norm_v.is_some_and(|n| n.x == n.out || n.x == head_v.c || n.x == max_v.part)
    {
        return None;
    }
    Some(tail)
}
