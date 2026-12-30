//! The `speech_fusion.v1` obligation (lean-plow `Plow/SpeechFusion.lean`): the emitted operands of
//! every fused speech site, which `Plow.Speech`'s equivalences assume.
//!
//! * `DenseGemmF32` with the LayerNorm prologue (flag bit 5): the last writer of its `stats`
//!   tensor before it, in (program, pc) order, and every write of its A tensor or `stats` from
//!   that writer's program through the GEMM's program.
//! * `Conv1dF32` with `row_scale`: the raw geometry fields and operand sizes.
//!
//! Programs are taken to run in index order, one after another (a forward pipeline's sequence);
//! a write inside the GEMM's own program counts as intervening whatever its pc, since ops of one
//! program may overlap. An instruction whose writes are not audited (`logical_effects`) rejects.

use packet::dev::{
    DevInst64, DevOp, SPEECH_ENCDEC_FLAG_BF16, SPEECH_ENCDEC_FLAG_FUSED_QKV,
    SPEECH_ENCDEC_FLAG_IN_F16, SPEECH_ENCDEC_OP_DEC_SELF_ATTN, SPEECH_GEMM_PATH_ACT_IN,
    SPEECH_GEMM_PATH_ACT_OUT, SPEECH_GEMM_PATH_BF16, SPEECH_GEMM_PATH_DYN_M,
    SPEECH_GEMM_PATH_FUSED_LN, TENSOR_NONE16,
};
use serde_json::{json, Value};

use crate::logical_effects::{outputs, CONV1D_SPLITK};
use crate::program::Packet;

pub const ENDPOINT: &str = "speech_fusion.v1";
const LN_PROLOGUE: u32 = 1 << 5;

fn op(d: &DevInst64) -> Option<DevOp> {
    DevOp::from_u16(d.op)
}

fn writes(d: &DevInst64, handle: u16) -> Result<bool, String> {
    Ok(outputs(d)?.iter().any(|&s| d.t[s] == handle))
}

fn bytes(p: &Packet<'_>, handle: u16) -> Result<u64, String> {
    if handle == TENSOR_NONE16 {
        return Ok(0);
    }
    p.tensors
        .get(handle as usize)
        .map(|t| t.bytes)
        .ok_or_else(|| format!("tensor handle {handle} out of range"))
}

fn ln_site(p: &Packet<'_>, gp: usize, gpc: usize) -> Result<Value, String> {
    let g = &p.programs[gp].insts[gpc];
    let (a, stats) = (g.t[1], g.t[5]);
    if stats == TENSOR_NONE16 {
        return Err(format!(
            "program {gp} pc {gpc}: LayerNorm prologue without stats"
        ));
    }
    let order = p
        .programs
        .iter()
        .enumerate()
        .flat_map(|(i, prog)| (0..prog.insts.len()).map(move |pc| (i, pc)));
    let mut writer = None;
    for (i, pc) in order.take_while(|&(i, pc)| (i, pc) < (gp, gpc)) {
        if writes(&p.programs[i].insts[pc], stats)? {
            writer = Some((i, pc));
        }
    }
    let (wp, wpc) = writer.ok_or_else(|| {
        format!("program {gp} pc {gpc}: stats tensor {stats} has no earlier writer")
    })?;
    let w = &p.programs[wp].insts[wpc];
    let (mut a_writes, mut stats_writes) = (0u32, 0u32);
    for i in wp..=gp {
        for (pc, d) in p.programs[i].insts.iter().enumerate() {
            if (i, pc) == (wp, wpc) || (i, pc) == (gp, gpc) {
                continue;
            }
            a_writes += u32::from(writes(d, a)?);
            stats_writes += u32::from(writes(d, stats)?);
        }
    }
    Ok(json!({
        "kind": "ln_prologue",
        "writer_program": wp, "gemm_program": gp,
        "writer_row_stats": op(w) == Some(DevOp::RowStatsF32),
        "writer_x": w.t[1], "gemm_a": a,
        "writer_rows": w.i[0], "writer_feat": w.i[1],
        "gemm_k": g.i[2], "a_row0": g.i[4], "m": g.i[0],
        "stats_bytes": bytes(p, stats)?,
        "gamma_bytes": bytes(p, g.t[6])?, "beta_bytes": bytes(p, g.t[7])?,
        "a_writes_between": a_writes, "stats_writes_between": stats_writes,
    }))
}

fn conv_site(p: &Packet<'_>, d: &DevInst64) -> Result<Value, String> {
    let pads = d.fj[1];
    Ok(json!({
        "kind": "conv_row_scale",
        "batch": d.i[0], "in_rows": d.i[1], "out_channels": d.i[3], "kernel": d.i[4],
        "stride": d.i[5], "dilation": d.i[6] & 0x7FFF_FFFF, "pad_before": pads & 0xffff, "pad_after": pads >> 16,
        "out_bytes": bytes(p, d.t[0])?, "residual_bytes": bytes(p, d.t[5])?,
        "row_scale_bytes": bytes(p, d.t[7])?,
        "row_scale_is_out": d.t[7] == d.t[0], "row_scale_is_residual": d.t[7] == d.t[5],
    }))
}

fn bf16_fused_ln_site(p: &Packet<'_>, d: &DevInst64) -> Result<Value, String> {
    let path = d.i[7];
    let out_aliases_input = d.t[0] == d.t[1]
        || (d.t[5] != TENSOR_NONE16 && d.t[0] == d.t[5])
        || (d.t[6] != TENSOR_NONE16 && d.t[0] == d.t[6]);
    Ok(json!({
        "kind": "bf16_fused_ln",
        "m": d.i[0], "n": d.i[1], "k": d.i[2], "activation": d.i[3],
        "bf16": (path & SPEECH_GEMM_PATH_BF16) != 0,
        "act_in": (path & SPEECH_GEMM_PATH_ACT_IN) != 0,
        "act_out": (path & SPEECH_GEMM_PATH_ACT_OUT) != 0,
        "dyn_m": (path & SPEECH_GEMM_PATH_DYN_M) != 0,
        "x_bytes": bytes(p, d.t[1])?, "w_bytes": bytes(p, d.t[2])?,
        "bias_bytes": bytes(p, d.t[3])?, "res_bytes": bytes(p, d.t[4])?,
        "gamma_bytes": bytes(p, d.t[5])?, "beta_bytes": bytes(p, d.t[6])?,
        "out_bytes": bytes(p, d.t[0])?,
        "out_aliases_input": out_aliases_input,
    }))
}

fn dec_self_attn_site(p: &Packet<'_>, d: &DevInst64) -> Result<Value, String> {
    let flags = d.i[5];
    let num_layers = if d.i[6] == 0 { 8 } else { d.i[6] };
    let kv_heads = if d.i[7] == 0 { 4 } else { d.i[7] };
    let dec_meta_bytes = bytes(p, d.t[7])?;
    Ok(json!({
        "kind": "dec_self_attn",
        "batch": d.i[0], "layer_idx": d.i[1], "num_layers": num_layers,
        "max_slots": dec_meta_bytes / 16, "max_dec": d.i[2],
        "q_heads": 8, "kv_heads": kv_heads, "head_dim": 128,
        "io_bf16": (flags & SPEECH_ENCDEC_FLAG_BF16) != 0,
        "in_f16": (flags & SPEECH_ENCDEC_FLAG_IN_F16) != 0,
        "fused_qkv": (flags & SPEECH_ENCDEC_FLAG_FUSED_QKV) != 0,
        "out_bytes": bytes(p, d.t[0])?, "q_bytes": bytes(p, d.t[1])?,
        "k_bytes": bytes(p, d.t[2])?, "v_bytes": bytes(p, d.t[3])?,
        "self_kv_bytes": bytes(p, d.t[4])?, "dec_meta_bytes": dec_meta_bytes,
        "q_norm_bytes": bytes(p, d.t[5])?, "k_norm_bytes": bytes(p, d.t[6])?,
    }))
}

/// The `speech_fusion.v1` request for a packet; `None` when it has no fused speech site.
pub fn request(p: &Packet<'_>) -> Result<Option<Value>, String> {
    let mut sites = Vec::new();
    for (gp, prog) in p.programs.iter().enumerate() {
        for (pc, d) in prog.insts.iter().enumerate() {
            match op(d) {
                Some(DevOp::DenseGemmF32) if d.i[7] & LN_PROLOGUE != 0 => {
                    sites.push(ln_site(p, gp, pc)?)
                }
                Some(DevOp::Conv1dF32)
                    if d.t[7] != TENSOR_NONE16
                        && d.fj[2] & CONV1D_SPLITK == 0
                        && !crate::speech_flag_layout::conv_stream_in(d.op, d.fj[2]) =>
                {
                    sites.push(conv_site(p, d)?)
                }
                Some(DevOp::Q8GemmF32) if d.i[7] & SPEECH_GEMM_PATH_FUSED_LN != 0 => {
                    sites.push(bf16_fused_ln_site(p, d)?)
                }
                Some(DevOp::GroupedAttentionF32) if d.i[4] == SPEECH_ENCDEC_OP_DEC_SELF_ATTN => {
                    sites.push(dec_self_attn_site(p, d)?)
                }
                _ => {}
            }
        }
    }
    Ok((!sites.is_empty()).then(|| json!({"schema": 1, "sites": sites})))
}

#[cfg(test)]
mod tests {
    use super::*;
    use packet::devbuild::{Builder, Model};

    #[test]
    fn conv_stream_in_pos_is_not_a_row_scale_fusion_site() {
        let mut b = Builder::new(1);
        let out = b.tensor("act.out", 64);
        let x = b.tensor("in.x", 64);
        let w = b.tensor("w.w", 64);
        let state = b.tensor("in.state", 64);
        let slot = b.tensor("in.slot", 64);
        let pos = b.tensor("in.pos", 1024);
        b.emit(DevOp::Conv1dF32, vec![0], &[], |d| {
            d.t[..3].copy_from_slice(&[out, x, w]);
            d.t[5..8].copy_from_slice(&[state, slot, pos]);
            d.i[..8].copy_from_slice(&[1, 4, 4, 4, 1, 1, 1, 1]);
            // staged_input_beta: pre code snake (12 << 4), bits 2, 19, 22
            d.j[1] = (12 << 4) | (1 << 2) | (1 << 19) | (1 << 22);
        });
        let p = b.finish();
        let model = Model {
            n_cu: 1,
            target: 0,
            tensors: p.tensors.clone(),
            progs: vec![p],
            kv_row_insts: vec![],
            prog_t: vec![1],
            gen: vec![],
        };
        crate::program::with_model(&model, |packet| {
            assert!(request(packet).unwrap().is_none());
        });
    }

    #[test]
    fn conv_splitk_scratch_is_not_a_row_scale_fusion_site() {
        for splitk in [false, true] {
            let mut b = Builder::new(1);
            let out = b.tensor("act.out", 64);
            let x = b.tensor("in.x", 64);
            let w = b.tensor("w.w", 64);
            let residual = b.tensor("in.residual", 64);
            let arg = b.tensor("in.arg", 4096);
            b.emit(DevOp::Conv1dF32, vec![0], &[], |d| {
                d.t[..3].copy_from_slice(&[out, x, w]);
                d.t[5] = residual;
                d.t[7] = arg;
                d.i[..8].copy_from_slice(&[1, 4, 4, 4, 1, 1, 1, 1]);
                d.j[1] = if splitk { CONV1D_SPLITK } else { 0 };
            });
            let p = b.finish();
            let model = Model {
                n_cu: 1,
                target: 0,
                tensors: p.tensors.clone(),
                progs: vec![p],
                kv_row_insts: vec![],
                prog_t: vec![1],
                gen: vec![],
            };
            crate::program::with_model(&model, |packet| {
                let site = request(packet).unwrap();
                if splitk {
                    assert!(site.is_none());
                } else {
                    let site = site.unwrap();
                    let sites = site["sites"].as_array().unwrap();
                    assert_eq!(sites.len(), 1);
                    assert_eq!(sites[0]["kind"], "conv_row_scale");
                    assert_eq!(sites[0]["residual_bytes"], 64);
                }
            });
        }
    }
}
