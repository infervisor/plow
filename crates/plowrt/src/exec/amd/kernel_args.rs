use super::*;

pub(super) fn prefill_segment_specialization_allowed(dispatch: ProgramDispatch) -> bool {
    !matches!(dispatch, ProgramDispatch::L2Domains(_))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum DecodeSegmentKind {
    Interpreter,
    MlaAttention,
    KdaDecodeFused(usize),
    HcMix(usize),
    Router(usize),
    MoeW8a8Dec {
        glu: usize,
        down: usize,
    },
    MoeAiter,
    GemmLt,
    GroupedMoeMxfp4 {
        glu: usize,
        down: usize,
    },
    SparseMlaDecode(usize),
    MlaBf16,
    IndexFp8,
    XrNative(usize),
    RouterNative {
        gemm: usize,
        topk: usize,
    },
    DenseNative {
        glu: usize,
        combine: usize,
        xr: usize,
    },
}

/// `PLOW_AMD_ROUTER_NATIVE`: the decode router pair the native kernels implement — a bf16
/// GemmF32 score feeding a sigmoid/bias/normalized top-k (<= 8 of <= 320, no groups) tail.
pub(super) fn router_native_pair(g: &packet::dev::DevInst64, r: &packet::dev::DevInst64) -> bool {
    use packet::dev::TENSOR_NONE16 as NONE;
    crate::config::RuntimeConfig::get().amd.router_native
        && g.op == DevOp::GemmF32 as u16
        && r.op == DevOp::MoeRouterTopkPf as u16
        && g.t[3] == NONE
        && r.t[1] == g.t[0]
        && r.t[2] == NONE
        && r.t[3] != NONE
        && g.i[0] == r.i[4]
        && g.i[1] == r.i[1]
        && g.i[1] <= 320
        && g.i[2] % 128 == 0
        && r.i[2] <= 8
        && r.i[3] == 15
        && r.i[6] <= 1
        && r.i[5] <= 1
}

/// `PLOW_AMD_XR_NATIVE`: a decode collective the native wrapper can stand in for — no folded
/// gather, combine, residual or HyperConn operands, and at least the configured message size.
pub(super) fn xr_native_inst(inst: &packet::dev::DevInst64) -> bool {
    let Some(min) = crate::config::RuntimeConfig::get().amd.xr_native else {
        return false;
    };
    let plain = inst.t[1..].iter().all(|&t| t == packet::dev::TENSOR_NONE16);
    plain
        && inst.i[0] >= min.max(1)
        && if inst.op == DevOp::XReduce as u16 {
            inst.i[4..].iter().all(|&v| v == 0)
        } else {
            inst.op == DevOp::XReduceTwoShot as u16 && inst.i[5..].iter().all(|&v| v == 0)
        }
}

/// `PLOW_AMD_DENSE_NATIVE`: a dense FFN layer's decode segment — the one-expert grouped
/// block-FP8 GLU/DOWN pair, its BF16 combine and the plain collective that follows — as
/// `[align, glu, down, combine, xr]` instruction indices.
pub(super) fn dense_native_insts(prog: &DevProg, insts: &[usize]) -> Option<(usize, usize, usize)> {
    use packet::dev::TENSOR_NONE16 as NONE;
    if !crate::config::RuntimeConfig::get().amd.dense_native || prog.t > 128 {
        return None;
    }
    let &[a, g, d, c, x] = insts else { return None };
    let (al, gl, dn, cb, xr) = (
        &prog.insts[a],
        &prog.insts[g],
        &prog.insts[d],
        &prog.insts[c],
        &prog.insts[x],
    );
    let (i_l, h) = (gl.i[0], gl.i[1]);
    let ok = al.op == DevOp::MoeAlignPf as u16
        && al.i[..3] == [prog.t, 1, 1]
        && gl.op == DevOp::MoeGroupGluPf as u16
        && gl.i[2] == 1
        && i_l % LT_FUSE_KS == 0
        && h % LT_FUSE_KS == 0
        && gl.i[6] == 0
        // 0 = bf16 rows, 6 = bf16 rows the interpreter quantizes in staging: t1 is bf16 either way.
        && matches!(gl.i[7], 0 | 6)
        && matches!(gl.i[5], 1 | 4)
        && gl.t[2] != NONE
        && gl.t[3] != NONE
        && dn.op == DevOp::MoeGroupDownPf as u16
        && dn.t[1] == gl.t[0]
        && dn.t[2] == gl.t[2]
        && dn.t[3] == gl.t[3]
        && dn.i[..3] == [h, i_l, 1]
        && cb.op == DevOp::MoeCombinePf as u16
        && cb.t[1] == NONE
        && cb.t[2] == NONE
        && cb.t[3] == dn.t[0]
        && cb.i[..4] == [h, 1, prog.t, 0]
        && xr_native_inst(xr)
        && xr.i[0] == prog.t * h;
    ok.then_some((g, c, x))
}

pub(super) fn hc_mix_raw(inst: &packet::dev::DevInst64) -> bool {
    inst.op == DevOp::GemvF32 as u16
        && (inst.i[7] == packet::dev::HC_MIX_RAW_MARK || hc_aiter_raw(inst))
}

pub(super) fn router_raw(inst: &packet::dev::DevInst64) -> bool {
    inst.op == DevOp::GemmF32 as u16 && inst.i[7] == packet::dev::ROUTER_RAW_MARK
}

pub(super) fn hc_aiter_raw(inst: &packet::dev::DevInst64) -> bool {
    inst.op == DevOp::GemvF32 as u16 && inst.i[7] == packet::dev::HC_AITER_MARK
}

pub(super) fn decode_segment_kinds(prog: &DevProg) -> Result<Vec<DecodeSegmentKind>> {
    let n_segments = derive_segments(prog)?.len();
    let mut kinds = vec![DecodeSegmentKind::Interpreter; n_segments];
    let mut raw_segment_owner = vec![None; prog.insts.len()];
    for seg in 0..n_segments {
        if amd_mla_bf16::pair_index(prog, seg)?.is_some() {
            kinds[seg] = DecodeSegmentKind::MlaBf16;
            continue;
        }
        let mut fused_inst = None;
        let mut mla_flash_inst = None;
        let mut mla_merge_inst = None;
        let mut multiple_mla_flash = false;
        let mut multiple_mla_merge = false;
        let mut moe_glu_inst = None;
        let mut moe_down_inst = None;
        let mut multiple_moe_glu = false;
        let mut multiple_moe_down = false;
        let mut sparse_mla_inst = None;
        let mut sparse_mla_pure = true;
        let mut has_other = false;
        let mut w8_pair: Vec<(usize, bool)> = Vec::new();
        let mut xr_inst = None;
        let mut xr_pure = true;
        let mut mla_kvw = None;
        for e in prog.stream.iter().filter(|e| e.seg as usize == seg) {
            let inst = prog.insts.get(e.inst as usize).ok_or_else(|| {
                RuntimeError::Device(format!(
                    "decode segment {seg} references instruction {} of {}",
                    e.inst,
                    prog.insts.len()
                ))
            })?;
            if inst.op == DevOp::FlashMlaDecode as u16 || inst.op == DevOp::FlashGatherDecode as u16
            {
                match mla_flash_inst {
                    None => mla_flash_inst = Some(e.inst as usize),
                    Some(i) if i == e.inst as usize => {}
                    Some(_) => multiple_mla_flash = true,
                }
            } else if inst.op == DevOp::MlaMergeFold as u16 {
                match mla_merge_inst {
                    None => mla_merge_inst = Some(e.inst as usize),
                    Some(i) if i == e.inst as usize => {}
                    Some(_) => multiple_mla_merge = true,
                }
            } else if inst.op == DevOp::KdaDecodeFused as u16
                || inst.op == DevOp::MoeAiterFp8Pf as u16
                || inst.op == DevOp::GemmLtPf as u16
                || inst.op == DevOp::IndexFp8Decode as u16
                || hc_mix_raw(inst)
                || router_raw(inst)
            {
                let name = if hc_mix_raw(inst) {
                    "HcMixDecode"
                } else if router_raw(inst) {
                    "RouterDecode"
                } else if inst.op == DevOp::MoeAiterFp8Pf as u16 {
                    "MoeAiterFp8Pf"
                } else if inst.op == DevOp::GemmLtPf as u16 {
                    "GemmLtPf"
                } else if inst.op == DevOp::IndexFp8Decode as u16 {
                    "IndexFp8Decode"
                } else {
                    "KdaDecodeFused"
                };
                match fused_inst {
                    None => fused_inst = Some(e.inst as usize),
                    Some(i) if i == e.inst as usize => {}
                    Some(i) => {
                        return Err(RuntimeError::Device(format!(
                            "decode segment {seg} mixes {name} instructions {i} and {}",
                            e.inst
                        )))
                    }
                }
                match raw_segment_owner[e.inst as usize] {
                    Some(owner) if owner != seg => {
                        return Err(RuntimeError::Device(format!(
                            "raw instruction {} is referenced by segments {owner} and {seg}; a stateful raw boundary may execute exactly once",
                            e.inst
                        )))
                    }
                    None => raw_segment_owner[e.inst as usize] = Some(seg),
                    _ => {}
                }
                // A signalling router bumps its one counter itself (`router_decode.hip`).
                let signals = router_raw(inst) && inst.i[5] & packet::dev::ROUTER_RAW_SIGNAL != 0;
                if e.wait_len != 0
                    || (e.succ_len != 0 && !(signals && e.succ_len == 1))
                    || e.flags & SE_XCTR != 0
                {
                    return Err(RuntimeError::Device(format!(
                        "{name} instruction {} has counter obligations in segment {seg} (waits={}, succs={}, flags={:#x}); a raw kernel cannot service interpreter counters",
                        e.inst, e.wait_len, e.succ_len, e.flags
                    )));
                }
            } else if inst.op == DevOp::MoeGroupGluFp8Blk as u16
                || inst.op == DevOp::MoeGroupDownFp8Blk as u16
            {
                let (slot, multiple) = if inst.op == DevOp::MoeGroupGluFp8Blk as u16 {
                    (&mut moe_glu_inst, &mut multiple_moe_glu)
                } else {
                    (&mut moe_down_inst, &mut multiple_moe_down)
                };
                match *slot {
                    None => *slot = Some(e.inst as usize),
                    Some(i) if i == e.inst as usize => {}
                    Some(_) => *multiple = true,
                }
            } else if packet::dev::moe_w8a8_dec_marked(inst) {
                if e.wait_len != 0 || e.succ_len != 0 || e.flags & SE_XCTR != 0 {
                    return Err(RuntimeError::Device(format!(
                        "W8A8 decode MoE instruction {} has counter obligations in segment {seg}",
                        e.inst
                    )));
                }
                if !w8_pair.iter().any(|&(i, _)| i == e.inst as usize) {
                    w8_pair.push((e.inst as usize, inst.op == DevOp::MoeGroupGluPf as u16));
                }
            } else if amd_sparse_mla::sparse_decode_inst(inst) {
                // A native boundary only when isolated and counter-free; the ordinary emit
                // leaves this op inside an interpreter segment.
                match sparse_mla_inst {
                    None => sparse_mla_inst = Some(e.inst as usize),
                    Some(i) if i == e.inst as usize => {}
                    Some(_) => sparse_mla_pure = false,
                }
                sparse_mla_pure &= e.wait_len == 0 && e.succ_len == 0 && e.flags & SE_XCTR == 0;
            } else if xr_native_inst(inst) {
                match xr_inst {
                    None => xr_inst = Some(e.inst as usize),
                    Some(i) if i == e.inst as usize => {}
                    Some(_) => xr_pure = false,
                }
                xr_pure &= e.wait_len == 0 && e.succ_len == 0 && e.flags & SE_XCTR == 0;
            } else if inst.op == DevOp::HeadNormRope as u16 {
                match mla_kvw {
                    None => mla_kvw = Some(e.inst as usize),
                    Some(i) if i == e.inst as usize => {}
                    Some(_) => has_other = true,
                }
            } else {
                has_other = true;
            }
        }
        // `PLOW_GLM53_MLA_SEG_KVW`: one latent KV writer may lead a decode-MLA pair.
        if mla_kvw.is_some() && mla_flash_inst.is_none() {
            has_other = true;
        }
        if has_other
            && w8_pair.is_empty()
            && fused_inst.is_none()
            && xr_inst.is_none()
            && mla_flash_inst.is_none()
            && mla_merge_inst.is_none()
            && moe_glu_inst.is_none()
            && moe_down_inst.is_none()
            && sparse_mla_inst.is_none()
        {
            let mut insts: Vec<usize> = prog
                .stream
                .iter()
                .filter(|e| e.seg as usize == seg)
                .map(|e| e.inst as usize)
                .collect();
            insts.sort_unstable();
            insts.dedup();
            if let [g, r] = insts[..] {
                if router_native_pair(&prog.insts[g], &prog.insts[r])
                    && prog
                        .stream
                        .iter()
                        .filter(|e| e.seg as usize == seg)
                        .all(|e| e.flags & SE_XCTR == 0)
                {
                    kinds[seg] = DecodeSegmentKind::RouterNative { gemm: g, topk: r };
                    continue;
                }
            }
        }
        if xr_inst.is_some()
            && w8_pair.is_empty()
            && fused_inst.is_none()
            && mla_flash_inst.is_none()
            && mla_merge_inst.is_none()
            && moe_glu_inst.is_none()
            && moe_down_inst.is_none()
            && sparse_mla_inst.is_none()
        {
            let mut insts: Vec<usize> = prog
                .stream
                .iter()
                .filter(|e| e.seg as usize == seg)
                .map(|e| e.inst as usize)
                .collect();
            insts.sort_unstable();
            insts.dedup();
            if let Some((glu, combine, xr)) = dense_native_insts(prog, &insts) {
                if prog
                    .stream
                    .iter()
                    .filter(|e| e.seg as usize == seg)
                    .all(|e| e.flags & SE_XCTR == 0)
                {
                    kinds[seg] = DecodeSegmentKind::DenseNative { glu, combine, xr };
                    continue;
                }
            }
        }
        if let Some(ix) = xr_inst {
            if xr_pure
                && !has_other
                && w8_pair.is_empty()
                && fused_inst.is_none()
                && mla_flash_inst.is_none()
                && mla_merge_inst.is_none()
                && moe_glu_inst.is_none()
                && moe_down_inst.is_none()
                && sparse_mla_inst.is_none()
            {
                kinds[seg] = DecodeSegmentKind::XrNative(ix);
                continue;
            }
            has_other = true;
        }
        if !w8_pair.is_empty() {
            let pair = match w8_pair[..] {
                [(g, true), (d, false)] if d == g + 1 => Some((g, d)),
                _ => None,
            };
            let Some((glu, down)) = pair.filter(|_| {
                !has_other
                    && fused_inst.is_none()
                    && mla_flash_inst.is_none()
                    && mla_merge_inst.is_none()
                    && moe_glu_inst.is_none()
                    && moe_down_inst.is_none()
                    && sparse_mla_inst.is_none()
            }) else {
                return Err(RuntimeError::Device(format!(
                    "decode segment {seg} is not a pure adjacent W8A8 decode MoE GLU+DOWN pair"
                )));
            };
            for ix in [glu, down] {
                match raw_segment_owner[ix] {
                    Some(owner) if owner != seg => {
                        return Err(RuntimeError::Device(format!(
                            "raw instruction {ix} is referenced by segments {owner} and {seg}"
                        )))
                    }
                    _ => raw_segment_owner[ix] = Some(seg),
                }
            }
            kinds[seg] = DecodeSegmentKind::MoeW8a8Dec { glu, down };
            continue;
        }
        if let Some(inst) = fused_inst {
            let name = if hc_mix_raw(&prog.insts[inst]) {
                "HcMixDecode"
            } else if router_raw(&prog.insts[inst]) {
                "RouterDecode"
            } else if prog.insts[inst].op == DevOp::MoeAiterFp8Pf as u16 {
                "MoeAiterFp8Pf"
            } else if prog.insts[inst].op == DevOp::GemmLtPf as u16 {
                "GemmLtPf"
            } else if prog.insts[inst].op == DevOp::IndexFp8Decode as u16 {
                "IndexFp8Decode"
            } else {
                "KdaDecodeFused"
            };
            if has_other
                || mla_flash_inst.is_some()
                || mla_merge_inst.is_some()
                || moe_glu_inst.is_some()
                || moe_down_inst.is_some()
                || sparse_mla_inst.is_some()
            {
                return Err(RuntimeError::Device(format!(
                    "decode segment {seg} mixes {name} with interpreter opcodes; standalone dispatch requires a pure segment"
                )));
            }
            kinds[seg] = if hc_mix_raw(&prog.insts[inst]) {
                DecodeSegmentKind::HcMix(inst)
            } else if router_raw(&prog.insts[inst]) {
                DecodeSegmentKind::Router(inst)
            } else if prog.insts[inst].op == DevOp::MoeAiterFp8Pf as u16 {
                DecodeSegmentKind::MoeAiter
            } else if prog.insts[inst].op == DevOp::GemmLtPf as u16 {
                DecodeSegmentKind::GemmLt
            } else if prog.insts[inst].op == DevOp::IndexFp8Decode as u16 {
                DecodeSegmentKind::IndexFp8
            } else {
                DecodeSegmentKind::KdaDecodeFused(inst)
            };
        } else if !has_other
            && sparse_mla_inst.is_none()
            && moe_glu_inst.is_some()
            && moe_down_inst.is_some()
        {
            let (Some(glu), Some(down)) = (moe_glu_inst, moe_down_inst) else {
                unreachable!()
            };
            if multiple_moe_glu || multiple_moe_down || down != glu + 1 {
                return Err(RuntimeError::Device(format!(
                    "decode segment {seg} is not a pure adjacent grouped MoE GLU+DOWN pair"
                )));
            }
            for e in prog.stream.iter().filter(|e| {
                e.seg as usize == seg && matches!(e.inst as usize, i if i == glu || i == down)
            }) {
                if e.wait_len != 0 || e.succ_len != 0 || e.flags & SE_XCTR != 0 {
                    return Err(RuntimeError::Device(format!(
                        "grouped MoE instruction {} has counter obligations in segment {seg}",
                        e.inst
                    )));
                }
                match raw_segment_owner[e.inst as usize] {
                    Some(owner) if owner != seg => {
                        return Err(RuntimeError::Device(format!(
                            "raw instruction {} is referenced by segments {owner} and {seg}",
                            e.inst
                        )))
                    }
                    None => raw_segment_owner[e.inst as usize] = Some(seg),
                    _ => {}
                }
            }
            kinds[seg] = DecodeSegmentKind::GroupedMoeMxfp4 { glu, down };
        } else if !has_other
            && sparse_mla_inst.is_none()
            && (mla_flash_inst.is_some() || mla_merge_inst.is_some())
        {
            let (Some(flash), Some(merge)) = (mla_flash_inst, mla_merge_inst) else {
                return Err(RuntimeError::Device(format!(
                    "decode segment {seg} contains only half of the FlashMlaDecode+MlaMergeFold pair"
                )));
            };
            if multiple_mla_flash || multiple_mla_merge || merge != flash + 1 {
                return Err(RuntimeError::Device(format!(
                    "decode segment {seg} is not a pure adjacent FlashMlaDecode+MlaMergeFold pair"
                )));
            }
            kinds[seg] = DecodeSegmentKind::MlaAttention;
        } else if !has_other
            && moe_glu_inst.is_none()
            && moe_down_inst.is_none()
            && mla_flash_inst.is_none()
            && mla_merge_inst.is_none()
        {
            if let (Some(ix), true) = (sparse_mla_inst, sparse_mla_pure) {
                kinds[seg] = DecodeSegmentKind::SparseMlaDecode(ix);
            }
        }
    }
    for (i, inst) in prog.insts.iter().enumerate() {
        if matches!(
            DevOp::from_u16(inst.op),
            Some(DevOp::KdaDecodeFused | DevOp::MoeAiterFp8Pf | DevOp::IndexFp8Decode)
        ) && raw_segment_owner[i].is_none()
        {
            return Err(RuntimeError::Device(format!(
                "raw instruction {i} is absent from every stream segment"
            )));
        }
    }

    // Ordinary L2 placement also uses `seg`, but does not relaunch the program at those
    // boundaries. Its interpreter counters may therefore cross domains. Only the standalone
    // raw-kernel route replaces cross-segment counter ordering with ordered AQL launches.
    if kinds
        .iter()
        .all(|kind| matches!(kind, DecodeSegmentKind::Interpreter))
    {
        return Ok(kinds);
    }

    let mut producer_segments: std::collections::HashMap<u32, Vec<u16>> =
        std::collections::HashMap::new();
    for e in &prog.stream {
        if e.flags & SE_XCTR != 0 {
            continue;
        }
        // A signalling raw router (ROUTER_RAW_SIGNAL) is serviced by its kernel, which bumps the
        // counter its next segment waits on.
        if prog
            .insts
            .get(e.inst as usize)
            .is_some_and(|i| router_raw(i) && i.i[5] & packet::dev::ROUTER_RAW_SIGNAL != 0)
        {
            continue;
        }
        let end = e.succ_ofs as usize + e.succ_len as usize;
        let succs = prog.succs.get(e.succ_ofs as usize..end).ok_or_else(|| {
            RuntimeError::Device(format!(
                "decode stream successor range {}..{end} is out of bounds ({})",
                e.succ_ofs,
                prog.succs.len()
            ))
        })?;
        for &counter in succs {
            producer_segments.entry(counter).or_default().push(e.seg);
        }
    }
    for e in &prog.stream {
        if e.flags & SE_XCTR != 0 {
            continue;
        }
        let end = e.wait_ofs as usize + e.wait_len as usize;
        let waits = prog.waits.get(e.wait_ofs as usize..end).ok_or_else(|| {
            RuntimeError::Device(format!(
                "decode stream wait range {}..{end} is out of bounds ({})",
                e.wait_ofs,
                prog.waits.len()
            ))
        })?;
        for wait in waits {
            if producer_segments
                .get(&wait.id)
                .is_some_and(|segs| segs.iter().any(|&s| s != e.seg))
            {
                return Err(RuntimeError::Device(format!(
                    "decode counter {} crosses into segment {}; segmented raw/interpreter dispatch requires cross-segment waits to be removed",
                    wait.id, e.seg
                )));
            }
        }
    }
    Ok(kinds)
}

/// `progs` is the DECODE LADDER as `(program index, program)` — the caller filters by role,
/// so this never re-derives a phase boundary of its own.
pub(super) fn validate_decode_dispatch<'a>(
    progs: impl IntoIterator<Item = (usize, &'a DevProg)>,
) -> Result<()> {
    for (rung, (index, prog)) in progs.into_iter().enumerate() {
        let kinds = decode_segment_kinds(prog)?;
        let n_segments = kinds.len();
        let dispatch = ProgramDispatch::classify(
            prog.l2_domains,
            n_segments,
            prog.gq_seg_ofs.len().saturating_sub(1),
        );
        if matches!(dispatch, ProgramDispatch::L2Domains(_))
            && kinds
                .iter()
                .any(|k| !matches!(k, DecodeSegmentKind::Interpreter))
        {
            return Err(RuntimeError::Device(format!(
                "decode program {} (rung {rung}, t={}) mixes raw kernels and interpreter segments                  with L2-domain placement; raw boundaries require ordered wave segments",
                index,
                prog.t,
            )));
        }
        if prog.l2_domains == 0
            && n_segments > 1
            && !kinds
                .iter()
                .any(|k| !matches!(k, DecodeSegmentKind::Interpreter))
        {
            return Err(RuntimeError::Device(format!(
                "decode program {} (rung {rung}, t={}) has {n_segments} wave segments but no                  standalone raw boundary; ordinary AMD decode remains single-launch",
                index,
                prog.t
            )));
        }
    }
    Ok(())
}

/// `plow_glm_inproj_*` kernargs (runtime/amd/glm_inproj.hip `InprojArgs`).
#[derive(Clone, Copy, Debug, Default)]
#[repr(C)]
pub(super) struct InprojPartArgs {
    pub(super) w: u64,
    pub(super) out: u64,
    pub(super) s: u64,
    pub(super) n: u32,
    pub(super) blk0: u32,
}

#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub(super) struct InprojArgs {
    pub(super) x: u64,
    pub(super) partial: u64,
    pub(super) parts: [InprojPartArgs; LT_FUSE_PARTS],
    pub(super) m: u32,
    pub(super) k: u32,
    pub(super) nparts: u32,
    pub(super) blocks: u32,
    pub(super) act: u32,
    pub(super) limit: f32,
}

/// `plow_moe_router_gemm` kernargs (runtime/amd/moe_aiter_adapter.hip `MoeRouterGemmArgs`).
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub(super) struct RouterGemmArgs {
    pub(super) logit: u64,
    pub(super) x: u64,
    pub(super) w: u64,
    pub(super) rows: u32,
    pub(super) n_exp: u32,
    pub(super) k: u32,
    pub(super) pad: u32,
}

/// `plow_moe_router_topk` kernargs (`MoeRouterTopkArgs`).
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub(super) struct RouterTopkArgs {
    pub(super) table: u64,
    pub(super) logit: u64,
    pub(super) bias: u64,
    pub(super) rows: u32,
    pub(super) n_exp: u32,
    pub(super) k: u32,
    pub(super) norm: u32,
    pub(super) shared_tail: u32,
    pub(super) route_scale: f32,
}

/// `plow_moe_router_fused` kernargs (`MoeRouterFusedArgs`).
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub(super) struct RouterFusedArgs {
    pub(super) g: RouterGemmArgs,
    pub(super) t: RouterTopkArgs,
    pub(super) ctr: u64,
}

/// `PLOW_AMD_ROUTER_FUSED` per-16-row-tile counters (rows <= 16 * this).
pub(super) const ROUTER_FUSED_TILES: usize = 1024;

/// `plow_xr_native` kernargs (runtime/amd/xr_native.hip `XrNativeArgs`).
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub(super) struct XrNativeArgs {
    pub(super) out: u64,
    pub(super) peers: u64,
    pub(super) status: u64,
    pub(super) xoff: u64,
    pub(super) n: u32,
    pub(super) slot_bytes: u32,
    pub(super) gate_rs: u32,
    pub(super) gate_ag: u32,
    pub(super) rank: u32,
    pub(super) nranks: u32,
    pub(super) two_shot: u32,
    pub(super) ag_count: u32,
}

#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub(super) struct KdaDecodeFusedArgs {
    pub(super) y: u64,
    pub(super) q_raw: u64,
    pub(super) k_raw: u64,
    pub(super) v_raw: u64,
    pub(super) wq: u64,
    pub(super) wk: u64,
    pub(super) wv: u64,
    pub(super) csq: u64,
    pub(super) csk: u64,
    pub(super) csv: u64,
    pub(super) forget_raw: u64,
    pub(super) beta_raw: u64,
    pub(super) output_gate_raw: u64,
    pub(super) a_log: u64,
    pub(super) dt_bias: u64,
    pub(super) state: u64,
    pub(super) norm_w: u64,
    pub(super) parked: u64,
    pub(super) rows: u32,
    pub(super) heads: u32,
    pub(super) dim: u32,
    pub(super) bv: u32,
    pub(super) conv_w: u32,
    pub(super) flags: u32,
    pub(super) gate_mode: u32,
    pub(super) lower_bound: f32,
    pub(super) scale: f32,
    pub(super) norm_eps: f32,
}

pub(super) const _: () = assert!(std::mem::size_of::<KdaDecodeFusedArgs>() == 184);

/// PLOW_GLM_HC_MIX_RAW (`hc_mix_decode.hip`, grid 24): the one-row fused mHC mix packet.
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub(super) struct HcMixArgs {
    pub(super) mixes: u64,
    pub(super) new_residual: u64,
    pub(super) w: u64,
    pub(super) x_out: u64,
    pub(super) residual: u64,
    pub(super) post_mix: u64,
    pub(super) comb_mix: u64,
    pub(super) lin: u64,
    pub(super) nout: u64,
    pub(super) gamma: u64,
    pub(super) hc_scale: u64,
    pub(super) hc_base: u64,
    pub(super) ctr: u64,
    pub(super) k: u32,
    pub(super) hidden: u32,
    pub(super) sink: u32,
    pub(super) eps: u32,
    pub(super) hceps: u32,
    pub(super) norm: u32,
}

pub(super) const _: () = assert!(std::mem::size_of::<HcMixArgs>() == 128);

/// PLOW_GLM_ROUTER_RAW (`router_decode.hip`): score GEMV + top-k, `rows * per_row` workgroups.
/// `signal` holds the interpreter counter id until launch, which rebases it onto the program's
/// live counter bank.
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub(super) struct RouterDecodeArgs {
    pub(super) logit: u64,
    pub(super) x: u64,
    pub(super) w: u64,
    pub(super) table: u64,
    pub(super) bias: u64,
    pub(super) ctr: u64,
    pub(super) signal: u64,
    pub(super) rows: u32,
    pub(super) n_exp: u32,
    pub(super) k_dim: u32,
    pub(super) topk: u32,
    pub(super) flags: u32,
    pub(super) shared_tail: u32,
    pub(super) n_group: u32,
    pub(super) topk_group: u32,
    pub(super) route_scale: f32,
    pub(super) per_row: u32,
    pub(super) signal_add: u32,
    pub(super) pad: u32,
}

pub(super) const _: () = assert!(std::mem::size_of::<RouterDecodeArgs>() == 104);

pub(super) fn router_args(
    d: &packet::dev::DevInst64,
    devp: &[DeviceMem],
) -> Result<RouterDecodeArgs> {
    let bad = |m: &str| RuntimeError::Device(format!("RouterDecode: {m}"));
    let t = |slot: usize| -> Result<u64> {
        devp.get(d.t[slot] as usize)
            .map(|m| m.base)
            .filter(|&b| b != 0)
            .ok_or_else(|| bad("operand handle"))
    };
    let (rows, n_exp, k_dim, topk, flags) = (d.i[0], d.i[1], d.i[2], d.i[3], d.i[4]);
    // f32 logits (flag 8), sigmoid (1), no hash/sqrt-softplus arms; k within the LDS carve.
    let signal = d.i[5] & packet::dev::ROUTER_RAW_SIGNAL != 0;
    if rows == 0
        || rows > 256
        || n_exp == 0
        || n_exp > 512
        || k_dim % 8 != 0
        || topk == 0
        || topk > 8
        || flags & 9 != 9
        || flags & 48 != 0
        || (!signal && d.i[5] > 1)
        || (signal && (rows != 1 || d.i[5] & 1 != 0 || (d.i[5] >> 2) & 0x3ff == 0))
    {
        return Err(bad("unsupported geometry or flags"));
    }
    let per_row = n_exp.div_ceil(WG_THREADS_8 / 64);
    Ok(RouterDecodeArgs {
        logit: t(0)?,
        x: t(1)?,
        w: t(2)?,
        table: t(3)?,
        bias: t(4)?,
        ctr: t(5)?,
        signal: if signal { u64::from(d.i[5] >> 12) } else { 0 },
        rows,
        n_exp,
        k_dim,
        topk,
        flags,
        shared_tail: d.i[5] & 1,
        n_group: d.i[6] & 0xffff,
        topk_group: d.i[6] >> 16,
        route_scale: f32::from_bits(d.fj[0]),
        per_row,
        signal_add: if signal { (d.i[5] >> 2) & 0x3ff } else { 0 },
        pad: 0,
    })
}

/// PLOW_GLM_HC_AITER: `mhc_fused_post_pre_gemm_sqrsum_kernel` (bf16, 4 warps, tile_m 16|32,
/// tile_n 32, tile_k 32, split_k 64) kernargs.
#[derive(Clone, Copy, Debug)]
#[repr(C, packed(4))]
pub(super) struct HcAiterPostArgs {
    pub(super) mul: u64,
    pub(super) sq: u64,
    pub(super) next_residual: u64,
    pub(super) x: u64,
    pub(super) residual: u64,
    pub(super) w: u64,
    pub(super) post_mix: u64,
    pub(super) comb_mix: u64,
    pub(super) m: i32,
    pub(super) hidden: i32,
    pub(super) x_stride: i32,
    pub(super) out_stride: i32,
    pub(super) split_k: i32,
}

/// `mhc_pre_big_fuse_rmsnorm_kernel` (bf16, 5 warps, 1 row, hidden 4096) kernargs.
#[derive(Clone, Copy, Debug)]
#[repr(C, packed(4))]
pub(super) struct HcAiterPreArgs {
    pub(super) post_mix: u64,
    pub(super) comb_mix: u64,
    pub(super) out: u64,
    pub(super) mul: u64,
    pub(super) sq: u64,
    pub(super) hc_scale: u64,
    pub(super) hc_base: u64,
    pub(super) residual: u64,
    pub(super) gamma: u64,
    pub(super) m: i32,
    pub(super) n_splits: i32,
    pub(super) mul_stride: i32,
    pub(super) residual_stride: i32,
    pub(super) rms_eps: f32,
    pub(super) hc_pre_eps: f32,
    pub(super) sinkhorn_eps: f32,
    pub(super) norm_eps: f32,
    pub(super) post_mult: f32,
    pub(super) sinkhorn_repeat: i32,
    pub(super) res_preshuffle: i32,
}

pub(super) const _: () = assert!(std::mem::size_of::<HcAiterPostArgs>() == 84);
pub(super) const _: () = assert!(std::mem::size_of::<HcAiterPreArgs>() == 116);
pub(super) const HC_AITER_SPLIT_K: u32 = 64;

#[derive(Clone, Copy, Debug)]
pub(super) struct HcAiterRoute {
    pub(super) post: HcAiterPostArgs,
    pub(super) pre: HcAiterPreArgs,
    pub(super) tile32: bool,
}

pub(super) fn hc_aiter_args(
    d: &packet::dev::DevInst64,
    tensors: &[crate::asset::devblob::DevTensor],
    init: &[u8],
    devp: &[DeviceMem],
) -> Result<HcAiterRoute> {
    let w = hc_aiter_words(d, tensors, init)?;
    hc_aiter_build(d, &w, &|h| devp.get(h as usize).map(|m| m.base))
}

/// The 10-word descriptor of an HC_AITER `GemvF32` (operand handles and constants).
pub(super) fn hc_aiter_words(
    d: &packet::dev::DevInst64,
    tensors: &[crate::asset::devblob::DevTensor],
    init: &[u8],
) -> Result<[u32; 10]> {
    let bad = |m: &str| RuntimeError::Device(format!("HcAiter: {m}"));
    let desc = tensors
        .get(d.t[7] as usize)
        .ok_or_else(|| bad("descriptor handle"))?;
    let bytes = desc
        .init
        .clone()
        .and_then(|r| init.get(r))
        .filter(|b| b.len() == 40 && desc.bytes == 40)
        .ok_or_else(|| bad("descriptor is not an initialized 10-word table"))?;
    let mut w = [0u32; 10];
    for (o, c) in w.iter_mut().zip(bytes.chunks_exact(4)) {
        *o = u32::from_le_bytes(c.try_into().expect("4"));
    }
    Ok(w)
}

pub(super) fn hc_aiter_build(
    d: &packet::dev::DevInst64,
    w: &[u32; 10],
    resolve: &dyn Fn(u32) -> Option<u64>,
) -> Result<HcAiterRoute> {
    let bad = |m: &str| RuntimeError::Device(format!("HcAiter: {m}"));
    let addr = |h: u32| -> Result<u64> {
        resolve(h)
            .filter(|&b| b != 0)
            .ok_or_else(|| bad("operand handle"))
    };
    let t = |slot: usize| addr(d.t[slot] as u32);
    let m = d.i[0];
    if m == 0 || m > 1024 || d.i[1] != 24 || d.i[2] != 4 * 4096 || d.i[3] != 1 || w[6] != 4096 {
        return Err(bad("unsupported geometry or descriptor"));
    }
    let (mul, sq) = (addr(w[4])?, addr(w[5])?);
    let (post_mix, comb_mix, next_residual) = (t(5)?, t(6)?, t(1)?);
    let amd = &crate::config::RuntimeConfig::get().amd;
    // Diagnostic overrides; the reduce scratch holds HC_AITER_SPLIT_K partials, so never more.
    let split = amd
        .hc_split_k
        .filter(|s| matches!(s, 8 | 16 | 32 | 64))
        .unwrap_or(HC_AITER_SPLIT_K);
    // AITER's gfx950 picker: tile_m 32 once ceil(m / 32) * split_k fills the 256 CUs.
    let tile32 = match amd.hc_tile_m {
        Some(16) => false,
        Some(32) => true,
        _ => m.div_ceil(32) * split >= 256,
    };
    Ok(HcAiterRoute {
        post: HcAiterPostArgs {
            mul,
            sq,
            next_residual,
            x: t(3)?,
            residual: t(4)?,
            w: t(2)?,
            post_mix,
            comb_mix,
            m: m as i32,
            hidden: 4096,
            x_stride: 4096,
            out_stride: 32,
            split_k: split as i32,
        },
        pre: HcAiterPreArgs {
            post_mix,
            comb_mix,
            out: addr(w[0])?,
            mul,
            sq,
            hc_scale: addr(w[2])?,
            hc_base: addr(w[3])?,
            residual: next_residual,
            gamma: addr(w[1])?,
            m: m as i32,
            n_splits: split as i32,
            mul_stride: 32,
            residual_stride: 4 * 4096,
            rms_eps: f32::from_bits(w[8]),
            hc_pre_eps: f32::from_bits(w[9]),
            sinkhorn_eps: f32::from_bits(w[9]),
            norm_eps: f32::from_bits(w[8]),
            post_mult: 2.0,
            sinkhorn_repeat: w[7] as i32,
            res_preshuffle: 0,
        },
        tile32,
    })
}

pub(super) fn hc_mix_args(
    d: &packet::dev::DevInst64,
    tensors: &[crate::asset::devblob::DevTensor],
    init: &[u8],
    devp: &[DeviceMem],
) -> Result<HcMixArgs> {
    let bad = |m: &str| RuntimeError::Device(format!("HcMixDecode: {m}"));
    let desc = tensors
        .get(d.t[7] as usize)
        .ok_or_else(|| bad("descriptor handle"))?;
    let bytes = desc
        .init
        .clone()
        .and_then(|r| init.get(r))
        .filter(|b| b.len() == 52 && desc.bytes == 52)
        .ok_or_else(|| bad("descriptor is not an initialized 13-word table"))?;
    let w: Vec<u32> = bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().expect("4")))
        .collect();
    let addr = |h: u32| -> Result<u64> {
        devp.get(h as usize)
            .map(|m| m.base)
            .filter(|&b| b != 0)
            .ok_or_else(|| bad("operand handle"))
    };
    let t = |slot: usize| addr(d.t[slot] as u32);
    if d.i[..7] != [1, 24, 4 * w[9], 1, 3, 0, d.i[6]]
        || d.i[6] & 1 == 0
        || w[9] != 4096
        || w[6] != 1
        || w[0] != d.t[5] as u32
        || w[1] != d.t[6] as u32
    {
        return Err(bad("unsupported geometry or descriptor"));
    }
    Ok(HcMixArgs {
        mixes: t(0)?,
        new_residual: t(1)?,
        w: t(2)?,
        x_out: t(3)?,
        residual: t(4)?,
        post_mix: t(5)?,
        comb_mix: t(6)?,
        lin: addr(w[2])?,
        nout: addr(w[7])?,
        gamma: addr(w[8])?,
        hc_scale: addr(w[3])?,
        hc_base: addr(w[4])?,
        ctr: addr(w[5])?,
        k: d.i[2],
        hidden: w[9],
        sink: w[10],
        eps: w[11],
        hceps: w[12],
        norm: 1,
    })
}

/// Op 125 descriptor version 3 (`kda_decode_wide.hip`): version 2's operands plus the chain's
/// bf16 intermediates, which the standalone object still round-trips so it can run the
/// interpreter's bodies verbatim.
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub(super) struct KdaDecodeWideArgs {
    pub(super) base: KdaDecodeFusedArgs,
    pub(super) mix_q: u64,
    pub(super) mix_k: u64,
    pub(super) mix_v: u64,
    pub(super) o: u64,
}

// The kernel's parameter list places `mq` right after `norm_eps`, at 184.
pub(super) const _: () = assert!(std::mem::offset_of!(KdaDecodeWideArgs, mix_q) == 184);
pub(super) const _: () = assert!(std::mem::size_of::<KdaDecodeWideArgs>() == 216);

#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub(super) struct GroupedMoeGluArgs {
    pub(super) fu: u64,
    pub(super) x: u64,
    pub(super) table: u64,
    pub(super) weights: u64,
    pub(super) scales: u64,
    pub(super) topk: u32,
    pub(super) intermediate: u32,
    pub(super) hidden: u32,
    pub(super) experts: u32,
    pub(super) act: u32,
    pub(super) enc: u32,
    pub(super) beta: f32,
    pub(super) linear_beta: f32,
}

#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub(super) struct GroupedMoeDownArgs {
    pub(super) partial: u64,
    pub(super) fu: u64,
    pub(super) table: u64,
    pub(super) weights: u64,
    pub(super) scales: u64,
    pub(super) topk: u32,
    pub(super) hidden: u32,
    pub(super) intermediate: u32,
    pub(super) experts: u32,
    pub(super) enc: u32,
    pub(super) reserved: u32,
}

pub(super) const _: () = assert!(std::mem::size_of::<GroupedMoeGluArgs>() == 72);
pub(super) const _: () = assert!(std::mem::size_of::<GroupedMoeDownArgs>() == 64);

#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub(super) struct KdaChunkIntraCachedArgs {
    pub(super) aqk: u64,
    pub(super) ainv: u64,
    pub(super) q: u64,
    pub(super) k: u64,
    pub(super) g_prefix: u64,
    pub(super) beta: u64,
    pub(super) t: u32,
    pub(super) heads: u32,
    pub(super) dim: u32,
    pub(super) scale: f32,
}

pub(super) const _: () = assert!(std::mem::size_of::<KdaChunkIntraCachedArgs>() == 64);

/// Kernarg ABI of `plow_attn_res_f32mix_gfx950` (runtime/amd/attn_res_f32mix_gfx950.hip).
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub(super) struct AttnResF32MixArgs {
    pub(super) out: u64,
    pub(super) prefix: u64,
    pub(super) ring: u64,
    pub(super) score_w: u64,
    pub(super) push_src: u64,
    pub(super) gamma: u64,
    pub(super) res_a: u64,
    pub(super) res_b: u64,
    pub(super) res_pre: u64,
    pub(super) t: u32,
    pub(super) hid: u32,
    pub(super) nb: u32,
    pub(super) push_row: u32,
    pub(super) nbcap: u32,
    pub(super) eps: f32,
    pub(super) out_eps: f32,
    pub(super) reserved: u32,
}

pub(super) const _: () = assert!(std::mem::size_of::<AttnResF32MixArgs>() == 104);

/// Persistent workgroups for the f32-mix AttnRes object: three 4-wave tokens per CU on 256 CUs
/// measured 0.260 ms at T8192 against 0.279 (512) and 0.283 (1024); `PLOW_ATTNRES_F32MIX_GRID`
/// overrides for a sweep.
pub(super) fn attn_res_f32mix_grid(t: u32) -> u32 {
    let grid = crate::config::RuntimeConfig::get()
        .amd
        .attnres_f32mix_grid
        .filter(|&g| g != 0)
        .unwrap_or(768);
    grid.min(t).max(1)
}

#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub(super) struct KdaChunkKeyFactorWuArgs {
    pub(super) w: u64,
    pub(super) u: u64,
    pub(super) key_hi: u64,
    pub(super) key_lo: u64,
    pub(super) q: u64,
    pub(super) ainv: u64,
    pub(super) k: u64,
    pub(super) v: u64,
    pub(super) g: u64,
    pub(super) beta: u64,
    pub(super) t: u32,
    pub(super) heads: u32,
    pub(super) dim: u32,
    pub(super) value_dim: u32,
    pub(super) scale: f32,
    pub(super) _pad: u32,
}

pub(super) const _: () = assert!(std::mem::size_of::<KdaChunkKeyFactorWuArgs>() == 104);

#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub(super) struct KdaChunkKeyFactorCarryArgs {
    pub(super) out: u64,
    pub(super) state: u64,
    pub(super) q: u64,
    pub(super) k: u64,
    pub(super) key_hi: u64,
    pub(super) key_lo: u64,
    pub(super) w: u64,
    pub(super) u: u64,
    pub(super) aqk: u64,
    pub(super) g: u64,
    pub(super) t: u32,
    pub(super) heads: u32,
    pub(super) dim: u32,
    pub(super) value_dim: u32,
    pub(super) scale: f32,
    pub(super) _pad: u32,
}

pub(super) const _: () = assert!(std::mem::size_of::<KdaChunkKeyFactorCarryArgs>() == 104);

#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub(super) struct KdaChunkCarryRegstateArgs {
    pub(super) out: u64,
    pub(super) state: u64,
    pub(super) q: u64,
    pub(super) k: u64,
    pub(super) w: u64,
    pub(super) u: u64,
    pub(super) aqk: u64,
    pub(super) g: u64,
    pub(super) t: u32,
    pub(super) heads: u32,
    pub(super) dim: u32,
    pub(super) value_dim: u32,
    pub(super) scale: f32,
    pub(super) _pad: u32,
}

pub(super) const _: () = assert!(std::mem::size_of::<KdaChunkCarryRegstateArgs>() == 88);

#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub(super) struct KdaChunkWuLeanArgs {
    pub(super) w: u64,
    pub(super) u: u64,
    pub(super) q: u64,
    pub(super) key_hi: u64,
    pub(super) key_lo: u64,
    pub(super) ainv: u64,
    pub(super) k: u64,
    pub(super) v: u64,
    pub(super) g: u64,
    pub(super) beta: u64,
    pub(super) t: u32,
    pub(super) heads: u32,
    pub(super) dim: u32,
    pub(super) value_dim: u32,
    pub(super) scale: f32,
    pub(super) _pad: u32,
}

pub(super) const _: () = assert!(std::mem::size_of::<KdaChunkWuLeanArgs>() == 104);

/// Kernarg of `plow_gemm_group_pf_gfx950` (runtime/amd/gemm_group_pf.hip).
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub(super) struct GemmGroupArgs {
    pub(super) x: u64,
    pub(super) w: u64,
    pub(super) c: [u64; 6],
    pub(super) n: [u32; 6],
    pub(super) t: u32,
    pub(super) k: u32,
}

pub(super) const _: () = assert!(std::mem::size_of::<GemmGroupArgs>() == 96);

/// Kernarg of the `*_spans_gfx950` lean KDA entry points (`PLOW_AMD_PACKED_LEAN_KDA_BATCH`):
/// the single-span ABI followed by the device span table. Workgroup `b` serves span
/// `b / per_span`; spans under `min_rows` rows are skipped.
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub(super) struct KdaSpansArgs<A: Copy> {
    pub(super) base: A,
    pub(super) spans: u64,
    pub(super) n_spans: u32,
    pub(super) per_span: u32,
    pub(super) min_rows: u32,
    pub(super) _pad: u32,
}

/// Kernarg of `plow_kda_rider_v1` (`kda_decode_wide.hip`, `PLOW_AMD_RIDER_KDA`): one KDA
/// layer's conv + gated state step for the leading one-row spans of a packed launch.
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub(super) struct KdaRiderArgs {
    pub(super) spans: u64,
    pub(super) o: u64,
    pub(super) q_raw: u64,
    pub(super) k_raw: u64,
    pub(super) v_raw: u64,
    pub(super) wq: u64,
    pub(super) wk: u64,
    pub(super) wv: u64,
    pub(super) csq: u64,
    pub(super) csk: u64,
    pub(super) csv: u64,
    pub(super) forget_raw: u64,
    pub(super) beta_raw: u64,
    pub(super) a_log: u64,
    pub(super) dt_bias: u64,
    pub(super) state: u64,
    pub(super) mq: u64,
    pub(super) mk: u64,
    pub(super) mv: u64,
    pub(super) n_spans: u32,
    pub(super) heads: u32,
    pub(super) dim: u32,
    pub(super) conv_w: u32,
    pub(super) act: u32,
    pub(super) gate_mode: u32,
    pub(super) lower_bound: f32,
    pub(super) scale: f32,
}

pub(super) const _: () = assert!(std::mem::size_of::<KdaRiderArgs>() == 184);

/// The all-spans lean KDA objects; each is optional and its segment falls back to per-span
/// launches when absent.
#[derive(Clone, Copy, Default)]
pub(super) struct KdaSpansKernels {
    pub(super) intra_wave_items: Option<HsaKernel>,
    pub(super) wu_lean: Option<HsaKernel>,
    pub(super) wu_lean_keys: Option<HsaKernel>,
    pub(super) carry_keyfeed: Option<HsaKernel>,
    pub(super) carry_regstate: Option<HsaKernel>,
}

#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub(super) struct KdaChunkCarryKeyfeedArgs {
    pub(super) out: u64,
    pub(super) state: u64,
    pub(super) q: u64,
    pub(super) k: u64,
    pub(super) w: u64,
    pub(super) u: u64,
    pub(super) aqk: u64,
    pub(super) g: u64,
    pub(super) key_hi: u64,
    pub(super) key_lo: u64,
    pub(super) t: u32,
    pub(super) heads: u32,
    pub(super) dim: u32,
    pub(super) value_dim: u32,
    pub(super) scale: f32,
    pub(super) _pad: u32,
}

pub(super) const _: () = assert!(std::mem::size_of::<KdaChunkCarryKeyfeedArgs>() == 104);

/// Kernarg of the three `kda_chunk_carry_split.hip` kernels (`PLOW_KDA_CARRY_SPLIT`).
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub(super) struct KdaCarrySplitArgs {
    pub(super) out: u64,
    pub(super) state: u64,
    pub(super) q: u64,
    pub(super) k: u64,
    pub(super) w: u64,
    pub(super) u: u64,
    pub(super) aqk: u64,
    pub(super) g: u64,
    pub(super) key_hi: u64,
    pub(super) key_lo: u64,
    pub(super) scratch: u64,
    pub(super) t: u32,
    pub(super) heads: u32,
    pub(super) nseg: u32,
    pub(super) seg_len: u32,
}

pub(super) const _: () = assert!(std::mem::size_of::<KdaCarrySplitArgs>() == 104);

/// Kernarg of `plow_kda_chunk_carry_multi_gfx950` (`PLOW_KDA_CARRY_MULTI`).
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub(super) struct KdaCarryMultiArgs {
    pub(super) out: u64,
    pub(super) state: u64,
    pub(super) q: u64,
    pub(super) k: u64,
    pub(super) w: u64,
    pub(super) u: u64,
    pub(super) aqk: u64,
    pub(super) g: u64,
    pub(super) key_hi: u64,
    pub(super) key_lo: u64,
    pub(super) heads: u32,
    pub(super) n: u32,
    /// `[row0, rows, state slot]` per span.
    pub(super) span: [[u32; 3]; KDA_CARRY_MULTI_SPANS],
}

pub(super) const KDA_CARRY_MULTI_SPANS: usize = 16;
pub(super) const _: () = assert!(std::mem::size_of::<KdaCarryMultiArgs>() == 280);

/// Per segment, `Op*count` of the instructions its stream entries run (diagnostic).
pub(super) fn segment_op_summary(p: &DevProg) -> Vec<String> {
    let n = p
        .stream
        .iter()
        .map(|e| e.seg as usize + 1)
        .max()
        .unwrap_or(0);
    let mut sets = vec![std::collections::BTreeSet::new(); n];
    for e in &p.stream {
        sets[e.seg as usize].insert(e.inst as usize);
    }
    sets.into_iter()
        .map(|set| {
            let mut c = std::collections::BTreeMap::<String, usize>::new();
            for i in set {
                let op = p.insts[i].op;
                let name = DevOp::from_u16(op).map_or(format!("op{op}"), |o| format!("{o:?}"));
                *c.entry(name).or_default() += 1;
            }
            c.into_iter()
                .map(|(k, v)| format!("{k}*{v}"))
                .collect::<Vec<_>>()
                .join("+")
        })
        .collect()
}

/// Shortest segment of the split carry.
pub(super) const KDA_CARRY_SPLIT_MIN_SEG: u32 = 1024;

/// `(nseg, seg_len)` of a split key-fed carry over `t` rows with at most `max_seg` segments,
/// or `None` when the carry stays serial. `seg_len` is a multiple of the 64-row chunk.
pub(super) fn kda_carry_split_plan(t: u32, max_seg: u32) -> Option<(u32, u32)> {
    let nseg = max_seg.min(t / KDA_CARRY_SPLIT_MIN_SEG);
    if nseg < 2 {
        return None;
    }
    let seg_len = t.div_ceil(nseg).div_ceil(64) * 64;
    Some((t.div_ceil(seg_len), seg_len))
}

/// Bytes of the split carry's scratch: Sloc, M and Sst (`[nseg-1][H][128][128]` f32 each) then
/// Qhat (`[T][H][128]` bf16), for the widest key-fed carry of `progs`.
pub(super) fn kda_carry_split_scratch_bytes<'a>(
    progs: impl IntoIterator<Item = &'a DevProg>,
    max_seg: u32,
) -> u64 {
    let mut bytes = 0u64;
    for prog in progs {
        for d in &prog.insts {
            if !kda_carry_regstate_inst(d) {
                continue;
            }
            let (t, h) = (u64::from(d.i[0]), u64::from(d.i[1]));
            let states = 3 * u64::from(max_seg.saturating_sub(1)) * h * 128 * 128 * 4;
            bytes = bytes.max(states + t * h * 128 * 2);
        }
    }
    bytes
}

#[derive(Clone, Copy, Debug, Default)]
#[repr(C)]
pub(super) struct XReduceAttnResArgs {
    pub(super) reduced: u64,
    pub(super) prefix: u64,
    pub(super) out: u64,
    pub(super) residual: u64,
    pub(super) ring: u64,
    pub(super) score: u64,
    pub(super) gamma: u64,
    pub(super) peer_scratch: u64,
    pub(super) xctr: u64,
    pub(super) status: u64,
    pub(super) n: u32,
    pub(super) slot_bytes: u32,
    pub(super) gate_rs: u32,
    pub(super) gate_ag: u32,
    pub(super) rank: u32,
    pub(super) nranks: u32,
    pub(super) row_w: u32,
    pub(super) nb: u32,
    pub(super) nbcap: u32,
    pub(super) eps: f32,
}

pub(super) const _: () = assert!(std::mem::size_of::<XReduceAttnResArgs>() == 120);

#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub(super) struct MoeStage2Mxfp4Args {
    pub(super) part: u64,
    pub(super) activation: u64,
    pub(super) weight_table: u64,
    pub(super) activation_scale: u64,
    pub(super) weight_scale_table: u64,
    pub(super) meta: u64,
    pub(super) row_partidx: u64,
    pub(super) row_gate: u64,
    pub(super) model_dim: u32,
    pub(super) inter_dim: u32,
    pub(super) experts: u32,
    pub(super) reserved: u32,
}

pub(super) const _: () = assert!(std::mem::size_of::<MoeStage2Mxfp4Args>() == 80);

#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub(super) struct MoeStage1Mxfp4Args {
    pub(super) out: u64,
    pub(super) activation: u64,
    pub(super) weight_table: u64,
    pub(super) weight_scale_table: u64,
    pub(super) meta: u64,
    pub(super) row_token: u64,
    pub(super) row_partidx: u64,
    pub(super) out_scale: u64,
    pub(super) inter_dim: u32,
    pub(super) model_dim: u32,
    pub(super) experts: u32,
    pub(super) act: u32,
    pub(super) beta: f32,
    pub(super) linear_beta: f32,
    pub(super) reserved: u32,
    pub(super) reserved2: u32,
}

pub(super) const _: () = assert!(std::mem::size_of::<MoeStage1Mxfp4Args>() == 96);

#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub(super) struct MoeStage1A4QuantArgs {
    pub(super) out: u64,
    pub(super) out_scale: u64,
    pub(super) activation: u64,
    pub(super) row_token: u64,
    pub(super) meta: u64,
    pub(super) row_capacity: u32,
    pub(super) experts: u32,
    pub(super) hidden: u32,
    /// Token-gather objects only (`plow_moe1_a4_token_gather_1`); the old tail padding.
    pub(super) tokens: u32,
}

pub(super) const _: () = assert!(std::mem::size_of::<MoeStage1A4QuantArgs>() == 56);

#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub(super) struct MoeStage1A4ReuseArgs {
    pub(super) out: u64,
    pub(super) activation: u64,
    pub(super) weight_table: u64,
    pub(super) activation_scale: u64,
    pub(super) weight_scale_table: u64,
    pub(super) meta: u64,
    pub(super) row_partidx: u64,
    pub(super) out_scale: u64,
    pub(super) inter: u32,
    pub(super) hidden: u32,
    pub(super) experts: u32,
    pub(super) act: u32,
    pub(super) beta: f32,
    pub(super) linear_beta: f32,
    /// Token-gather objects only: A4 rows are read at `row_token[row]`. Sorted-A4 objects take
    /// the first `MOE_STAGE1_A4_SORTED_ARGS` bytes.
    pub(super) row_token: u64,
}

pub(super) const _: () = assert!(std::mem::size_of::<MoeStage1A4ReuseArgs>() == 96);
pub(super) const MOE_STAGE1_A4_SORTED_ARGS: usize = 88;

#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub(super) struct MoeCombineArgs {
    pub(super) out: u64,
    pub(super) residual: u64,
    pub(super) shared: u64,
    pub(super) part: u64,
    pub(super) hidden: u32,
    pub(super) topk: u32,
    pub(super) tokens: u32,
    pub(super) reserved: u32,
}

pub(super) const _: () = assert!(std::mem::size_of::<MoeCombineArgs>() == 48);

/// `plow_moe_fp8_glu_pf_gfx950` (runtime/amd/moe_fp8_pf.hip).
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub(super) struct MoeFp8GluArgs {
    pub(super) out: u64,
    pub(super) x: u64,
    pub(super) weight_table: u64,
    pub(super) scale_table: u64,
    pub(super) meta: u64,
    pub(super) row_token: u64,
    /// W8A8: `[H/128][x_pitch]` input scales and the `[rows][I/128]` output scales; 0 for W8A16.
    pub(super) x_scale: u64,
    pub(super) out_scale: u64,
    pub(super) inter: u32,
    pub(super) hidden: u32,
    pub(super) experts: u32,
    pub(super) act: u32,
    pub(super) beta: f32,
    pub(super) linear_beta: f32,
    pub(super) x_pitch: u32,
    pub(super) reserved: u32,
}

pub(super) const _: () = assert!(std::mem::size_of::<MoeFp8GluArgs>() == 96);

/// `plow_moe_fp8_down_pf_gfx950`.
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub(super) struct MoeFp8DownArgs {
    pub(super) part: u64,
    pub(super) fu: u64,
    pub(super) weight_table: u64,
    pub(super) scale_table: u64,
    pub(super) meta: u64,
    pub(super) row_partidx: u64,
    pub(super) row_gate: u64,
    /// W8A8: the GLU's `[rows][I/128]` scales; 0 for W8A16.
    pub(super) fu_scale: u64,
    pub(super) hidden: u32,
    pub(super) inter: u32,
    pub(super) experts: u32,
    pub(super) reserved: u32,
}

pub(super) const _: () = assert!(std::mem::size_of::<MoeFp8DownArgs>() == 80);

#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub(super) struct MoeEpAlignArgs {
    pub(super) routes: u64,
    pub(super) meta: u64,
    pub(super) partial: u64,
    pub(super) row_token: u64,
    pub(super) row_partidx: u64,
    pub(super) row_gate: u64,
    pub(super) tokens: u32,
    pub(super) topk: u32,
    pub(super) experts: u32,
    pub(super) expert_begin: u32,
    pub(super) expert_end: u32,
    pub(super) row_capacity: u32,
    pub(super) phase: u32,
    pub(super) npart: u32,
}

pub(super) const _: () = assert!(std::mem::size_of::<MoeEpAlignArgs>() == 80);

#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub(super) struct MoeEpCombineArgs {
    pub(super) out: u64,
    pub(super) part: u64,
    pub(super) routes: u64,
    pub(super) tokens: u32,
    pub(super) hidden: u32,
    pub(super) topk: u32,
    pub(super) expert_begin: u32,
    pub(super) expert_end: u32,
}

pub(super) const _: () = assert!(std::mem::size_of::<MoeEpCombineArgs>() == 48);

#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub(super) struct MlaMaterializePackArgs {
    pub(super) k: u64,
    pub(super) v: u64,
    pub(super) kv: u64,
    pub(super) k_rope: u64,
    pub(super) t: u32,
    pub(super) heads: u32,
    pub(super) qk_nope: u32,
    pub(super) qk_rope: u32,
    pub(super) v_head: u32,
}

pub(super) const _: () = assert!(std::mem::size_of::<MlaMaterializePackArgs>() == 56);

#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub(super) struct MlaMaterializedPrefillArgs {
    pub(super) q: u64,
    pub(super) k: u64,
    pub(super) v: u64,
    pub(super) o: u64,
    pub(super) b: i32,
    pub(super) n: i32,
    pub(super) n_kv: i32,
    pub(super) h: i32,
    pub(super) h_kv: i32,
    pub(super) d_qk: i32,
    pub(super) d_v: i32,
    pub(super) stride_q_b: i32,
    pub(super) stride_q_n: i32,
    pub(super) stride_q_h: i32,
    pub(super) stride_o_b: i32,
    pub(super) stride_o_n: i32,
    pub(super) stride_o_h: i32,
    pub(super) stride_k_b: i32,
    pub(super) stride_k_n: i32,
    pub(super) stride_k_h: i32,
    pub(super) stride_v_b: i32,
    pub(super) stride_v_n: i32,
    pub(super) stride_v_h: i32,
    pub(super) softmax_scale: f32,
    pub(super) seqstart_q: u64,
    pub(super) seqstart_k: u64,
    pub(super) seqstart_q_pad: u64,
    pub(super) seqstart_k_pad: u64,
    pub(super) opt: i32,
    pub(super) _pad: u32,
    pub(super) lse: u64,
    pub(super) stride_lse_b: i32,
    pub(super) stride_lse_h: i32,
}

pub(super) const _: () = assert!(std::mem::size_of::<MlaMaterializedPrefillArgs>() == 168);

#[derive(Clone, Copy, Debug)]
pub(super) struct MoeStage1Mxfp4Route {
    pub(super) args: MoeStage1Mxfp4Args,
    pub(super) grid: u32,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct MoeStage1A4ReuseRoute {
    pub(super) quant_args: MoeStage1A4QuantArgs,
    pub(super) args: MoeStage1A4ReuseArgs,
    pub(super) quant_grid: u32,
    pub(super) grid: u32,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct MoeStage2Mxfp4Route {
    pub(super) args: MoeStage2Mxfp4Args,
    pub(super) grid: u32,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct MoeCombineRoute {
    pub(super) args: MoeCombineArgs,
    pub(super) grid: u32,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct MoeEpAlignRoute {
    pub(super) args: MoeEpAlignArgs,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct MoeEpCombineRoute {
    pub(super) args: MoeEpCombineArgs,
    pub(super) grid: u32,
}

#[derive(Clone, Copy, Debug)]
pub(super) enum PrefillSegmentRoute {
    Interpreter,
    /// PLOW_GLM53_PF_HC_AITER: instruction `ix` (band rows patched per chunk) and its descriptor;
    /// operand addresses are re-read from the live tensor table at each launch.
    HcAiter {
        ix: u32,
        inst: DevInst64,
        words: [u32; 10],
    },
    SparseMla(amd_sparse_mla::Route),
    MoeAiter(amd_moe_aiter::Route),
    IndexTp(amd_index_tp::Route),
    IndexFp8(amd_index_fp8_prefill::Route),
    GemmLt(amd_gemm_lt::Route),
    GemmBlk(amd_gemm_blk::Route),
    Gemma4Glu(amd_gemma4_glu::Route),
    MlaFold(amd_mla_fold::Route),
    MlaPfDense(amd_mla_pf_dense::Route),
    XReduceWaveRs,
    GraphPhaseXReduceWaveRs,
    XReduceAttnRes {
        args: XReduceAttnResArgs,
        device_args: u64,
        grid: u32,
    },
    KdaChunkIntraCached {
        args: KdaChunkIntraCachedArgs,
        grid: u32,
    },
    KdaChunkIntraWaveItems {
        args: KdaChunkIntraCachedArgs,
        grid: u32,
    },
    AttnResF32Mix {
        args: AttnResF32MixArgs,
        grid: u32,
    },
    KdaChunkKeyFactorWu {
        args: KdaChunkKeyFactorWuArgs,
        grid: u32,
    },
    KdaChunkKeyFactorCarry {
        args: KdaChunkKeyFactorCarryArgs,
        grid: u32,
    },
    KdaChunkCarryRegstate {
        args: KdaChunkCarryRegstateArgs,
        grid: u32,
        /// Packet tensor ids of the eight operands, in args order, so a launch can rebase the
        /// KV-slot-strided ones (the recurrent `state`) to the active slot.
        tens: [u16; 8],
    },
    /// Lean four-wave Wu; `args.key_hi != 0` selects the key-emitting object.
    KdaChunkWuLean {
        args: KdaChunkWuLeanArgs,
        grid: u32,
        tens: [u16; 8],
    },
    /// [`DevOp::GemmGroupPf`]: grouped prefill projection, one workgroup per output tile.
    /// `tens`: the instruction's operand handles; their addresses are re-read from the live
    /// tensor table at each launch (band views rebind per chunk).
    GemmGroup {
        args: GemmGroupArgs,
        grid: u32,
        tens: [u16; 8],
    },
    /// The register-state carry fed with the preceding lean Wu's scaled-key pair.
    KdaChunkCarryKeyfeed {
        args: KdaChunkCarryKeyfeedArgs,
        grid: u32,
        tens: [u16; 8],
    },
    MoeStage1Mxfp4(MoeStage1Mxfp4Route),
    MoeStage1A4Reuse(MoeStage1A4ReuseRoute),
    MoeStage2Mxfp4(MoeStage2Mxfp4Route),
    MoeCombine(MoeCombineRoute),
    MoeFp8Glu {
        args: MoeFp8GluArgs,
        grid: u32,
        w8a8: bool,
    },
    MoeFp8Down {
        args: MoeFp8DownArgs,
        grid: u32,
        w8a8: bool,
    },
    MoeEpAlign(MoeEpAlignRoute),
    MoeEpStage2(MoeStage2Mxfp4Route),
    MoeEpCombine(MoeEpCombineRoute),
    MlaMaterializePack {
        args: MlaMaterializePackArgs,
        grid: u32,
        /// Packet tensor id of `K_rope` (the `kv.*.krot` cache), so a launch can rebase it to
        /// the active KV slot; the other three operands are transients.
        k_rope_ten: u16,
        /// Rows the K/V transients can hold — the bound on the per-chunk `kv_len` patch.
        kv_rows_cap: u32,
    },
    MlaMaterializedPrefill {
        args: MlaMaterializedPrefillArgs,
        grid: u32,
    },
}
