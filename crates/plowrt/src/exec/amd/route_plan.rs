use super::*;

pub(super) const MLA_MATERIALIZED_Q_BLOCK: u32 = 256;

pub(super) fn mla_materialized_flat_grid(n: u32, heads: u32, batches: u32) -> Result<u32> {
    if n == 0 || heads == 0 || batches == 0 {
        return Err(RuntimeError::Device(
            "materialized MLA grid dimensions must be nonzero".into(),
        ));
    }
    n.div_ceil(MLA_MATERIALIZED_Q_BLOCK)
        .checked_mul(heads)
        .and_then(|v| v.checked_mul(batches))
        .ok_or_else(|| RuntimeError::Device("materialized MLA grid overflows".into()))
}

pub(super) fn mla_materialized_routes(
    prog: &DevProg,
    devp: &[DeviceMem],
    routes: &mut [PrefillSegmentRoute],
) -> Result<()> {
    let mut members = vec![std::collections::BTreeSet::new(); routes.len()];
    let mut raw_segment_owner = vec![None; prog.insts.len()];
    for entry in &prog.stream {
        let seg = entry.seg as usize;
        let inst_ix = entry.inst as usize;
        let inst = prog.insts.get(inst_ix).ok_or_else(|| {
            RuntimeError::Device(format!(
                "materialized MLA stream references instruction {inst_ix} of {}",
                prog.insts.len()
            ))
        })?;
        let set = members.get_mut(seg).ok_or_else(|| {
            RuntimeError::Device(format!(
                "materialized MLA stream references segment {seg} of {}",
                routes.len()
            ))
        })?;
        set.insert(inst_ix);
        if matches!(
            DevOp::from_u16(inst.op),
            Some(DevOp::MlaMaterializePack | DevOp::FlashMlaMaterializedPrefill)
        ) {
            match raw_segment_owner[inst_ix] {
                Some(owner) if owner != seg => {
                    return Err(RuntimeError::Device(format!(
                        "materialized MLA raw instruction {inst_ix} is referenced by segments {owner} and {seg}"
                    )))
                }
                None => raw_segment_owner[inst_ix] = Some(seg),
                _ => {}
            }
            if entry.wait_len != 0 || entry.succ_len != 0 || entry.flags & SE_XCTR != 0 {
                return Err(RuntimeError::Device(format!(
                    "materialized MLA raw instruction {inst_ix} has interpreter counter obligations in segment {seg}"
                )));
            }
        }
    }
    let addr = |h: u16, what: &str| -> Result<u64> {
        if h == packet::dev::TENSOR_NONE16 {
            return Err(RuntimeError::Device(format!(
                "materialized MLA operand `{what}` is absent"
            )));
        }
        devp.get(h as usize).map(|m| m.base).ok_or_else(|| {
            RuntimeError::Device(format!(
                "materialized MLA operand `{what}` handle {h} is outside {} tensors",
                devp.len()
            ))
        })
    };
    for (seg, set) in members.into_iter().enumerate() {
        let raw = set.iter().any(|&i| {
            matches!(
                DevOp::from_u16(prog.insts[i].op),
                Some(DevOp::MlaMaterializePack | DevOp::FlashMlaMaterializedPrefill)
            )
        });
        if !raw {
            continue;
        }
        if set.len() != 1 {
            return Err(RuntimeError::Device(format!(
                "materialized MLA segment {seg} mixes a standalone opcode with interpreter work"
            )));
        }
        let d = &prog.insts[*set.first().unwrap()];
        if d.op == DevOp::MlaMaterializePack as u16 {
            if d.i[..5] != [prog.t, d.i[1], 128, 64, 128]
                || d.i[1] == 0
                || d.blocks == 0
                || d.i[5..].iter().any(|&v| v != 0)
                || d.fj.iter().any(|&v| v != 0)
            {
                return Err(RuntimeError::Device(format!(
                    "materialized MLA pack segment {seg} has unsupported geometry"
                )));
            }
            let rows_of = |h: u16, width: u64| -> u32 {
                let bytes = devp.get(h as usize).map_or(0, |m| m.len);
                u32::try_from(bytes / (u64::from(d.i[1]) * width * 2)).unwrap_or(u32::MAX)
            };
            let kv_rows_cap = rows_of(d.t[0], 192)
                .min(rows_of(d.t[1], 128))
                .min(rows_of(d.t[2], 256));
            if kv_rows_cap < prog.t {
                return Err(RuntimeError::Device(format!(
                    "materialized MLA pack segment {seg}: K/V transients hold {kv_rows_cap} rows, fewer than the bucket's {}",
                    prog.t
                )));
            }
            routes[seg] = PrefillSegmentRoute::MlaMaterializePack {
                args: MlaMaterializePackArgs {
                    k: addr(d.t[0], "K")?,
                    v: addr(d.t[1], "V")?,
                    kv: addr(d.t[2], "KV")?,
                    k_rope: addr(d.t[3], "K_rope")?,
                    t: d.i[0],
                    heads: d.i[1],
                    qk_nope: d.i[2],
                    qk_rope: d.i[3],
                    v_head: d.i[4],
                },
                grid: u32::from(d.blocks),
                k_rope_ten: d.t[3],
                kv_rows_cap,
            };
        } else if d.op == DevOp::FlashMlaMaterializedPrefill as u16 {
            let (n, h, h_kv, d_qk, d_v, abi) = (d.i[0], d.i[1], d.i[2], d.i[3], d.i[4], d.i[5]);
            let scale = f32::from_bits(d.fj[0]);
            if n != prog.t
                || h == 0
                || h_kv != h
                || d_qk != 192
                || d_v != 128
                || abi != 1
                || d.i[6..].iter().any(|&v| v != 0)
                || !scale.is_finite()
                || scale <= 0.0
            {
                return Err(RuntimeError::Device(format!(
                    "materialized MLA prefill segment {seg} has unsupported capability: T={n} H={h} H_KV={h_kv} DQK={d_qk} DV={d_v} abi={abi}"
                )));
            }
            let n = i32::try_from(n).map_err(|_| RuntimeError::Device("T exceeds i32".into()))?;
            let h = i32::try_from(h).map_err(|_| RuntimeError::Device("H exceeds i32".into()))?;
            let qn = h
                .checked_mul(192)
                .ok_or_else(|| RuntimeError::Device("Q stride overflows".into()))?;
            let on = h
                .checked_mul(128)
                .ok_or_else(|| RuntimeError::Device("O stride overflows".into()))?;
            let stride_q_b = n
                .checked_mul(qn)
                .ok_or_else(|| RuntimeError::Device("Q batch stride overflows".into()))?;
            let stride_o_b = n
                .checked_mul(on)
                .ok_or_else(|| RuntimeError::Device("O batch stride overflows".into()))?;
            let grid = mla_materialized_flat_grid(n.unsigned_abs(), h.unsigned_abs(), 1)?;
            routes[seg] = PrefillSegmentRoute::MlaMaterializedPrefill {
                args: MlaMaterializedPrefillArgs {
                    q: addr(d.t[1], "Q")?,
                    k: addr(d.t[2], "K")?,
                    v: addr(d.t[3], "V")?,
                    o: addr(d.t[0], "O")?,
                    b: 1,
                    n,
                    n_kv: n,
                    h,
                    h_kv: h,
                    d_qk: 192,
                    d_v: 128,
                    stride_q_b,
                    stride_q_n: qn,
                    stride_q_h: 192,
                    stride_o_b,
                    stride_o_n: on,
                    stride_o_h: 128,
                    stride_k_b: stride_q_b,
                    stride_k_n: qn,
                    stride_k_h: 192,
                    stride_v_b: stride_o_b,
                    stride_v_n: on,
                    stride_v_h: 128,
                    softmax_scale: scale,
                    seqstart_q: 0,
                    seqstart_k: 0,
                    seqstart_q_pad: 0,
                    seqstart_k_pad: 0,
                    opt: 0,
                    _pad: 0,
                    lse: 0,
                    stride_lse_b: 0,
                    stride_lse_h: 0,
                },
                grid,
            };
        }
    }
    for (i, inst) in prog.insts.iter().enumerate() {
        if matches!(
            DevOp::from_u16(inst.op),
            Some(DevOp::MlaMaterializePack | DevOp::FlashMlaMaterializedPrefill)
        ) && raw_segment_owner[i].is_none()
        {
            return Err(RuntimeError::Device(format!(
                "materialized MLA raw instruction {i} is absent from every stream segment"
            )));
        }
    }
    Ok(())
}

pub(super) fn xreduce_attnres_encoded(d: &DevInst64) -> bool {
    d.op == DevOp::XReduceTwoShot as u16 && d.t[3] != packet::dev::TENSOR_NONE16
}

pub(super) fn xreduce_attnres_inst(d: &DevInst64) -> bool {
    xreduce_attnres_encoded(d)
        && d.blocks != 0
        && d.i[0] != 0
        && d.i[1] > 1
        && d.i[5] != 0
        && d.i[0].is_multiple_of(d.i[5])
        && (d.i[0] / d.i[5]).is_multiple_of(d.i[1])
        && d.i[6] <= d.i[7]
        && d.t[0] != packet::dev::TENSOR_NONE16
        && d.t[2..=6].iter().all(|&t| t != packet::dev::TENSOR_NONE16)
        && d.t[7] == packet::dev::TENSOR_NONE16
        && f32::from_bits(d.fj[0]).is_finite()
        && f32::from_bits(d.fj[0]) > 0.0
        && d.fj[1] == 0
}

pub(super) fn moe_stage1_mxfp4_inst(d: &DevInst64) -> bool {
    d.op == DevOp::MoeGroupGluPf as u16
        && d.i[0] >= 256
        && d.i[0].is_multiple_of(32)
        && d.i[1] != 0
        && d.i[1].is_multiple_of(128)
        && d.i[2] != 0
        && d.i[3] == MOE_ENC_MXFP4
        && d.i[4] == 0
        && d.i[5] <= 2
        && d.i[6] == 0
        && d.i[7] == 0
        && d.t.iter().all(|&t| t != packet::dev::TENSOR_NONE16)
}

/// `gather`: the object is the token-gather pipe body (`plow_moe1_a4_token_gather_1`), which
/// also wins at one 256-wide N tile (GLM-5.3 TP8 I=256) and needs H % 512 == 0, H <= 6144.
pub(super) fn moe_stage1_a4_reuse_inst(d: &DevInst64, gather: bool) -> bool {
    moe_stage1_mxfp4_inst(d)
        && if gather {
            d.i[0].is_multiple_of(128) && d.i[1].is_multiple_of(512) && d.i[1] <= 6144
        } else {
            d.i[0].div_ceil(256) >= 2
        }
}

pub(super) fn moe_stage2_mxfp4_inst(d: &DevInst64) -> bool {
    d.op == DevOp::MoeGroupDownPf as u16
        && d.i[3] == MOE_ENC_MXFP4
        && d.i[1] == 384
        && d.i[0] != 0
        && d.i[0].is_multiple_of(16)
        && d.i[2] != 0
        && d.i[4] == 0
        && d.i[5] == 0
        && d.t[5] != packet::dev::TENSOR_NONE16
        && d.t[6] != packet::dev::TENSOR_NONE16
        && d.t[7] != packet::dev::TENSOR_NONE16
}

pub(super) fn moe_combine_inst(d: &DevInst64) -> bool {
    d.op == DevOp::MoeCombinePf as u16
        && d.t[0] != packet::dev::TENSOR_NONE16
        && d.t[3] != packet::dev::TENSOR_NONE16
        && d.i[0] != 0
        && d.i[1] == 16
        && d.i[2] != 0
        && d.i[3..].iter().all(|&v| v == 0)
        && d.fj.iter().all(|&v| v == 0)
}

pub(super) fn moe_ep_degree(d: &DevInst64) -> Option<u32> {
    let degree = match DevOp::from_u16(d.op) {
        Some(DevOp::MoeAlignPf | DevOp::MoeCombinePf) => d.i[5],
        Some(DevOp::MoeGroupGluPf | DevOp::MoeGroupDownPf) => d.i[6],
        _ => 0,
    };
    (degree > 1).then_some(degree)
}

pub(super) fn moe_ep_stage1_inst(d: &DevInst64) -> bool {
    d.op == DevOp::MoeGroupGluPf as u16
        && d.i[0] >= 256
        && d.i[0].is_multiple_of(128)
        && d.i[1].is_multiple_of(128)
        && d.i[2] >= d.i[6]
        && d.i[3] == MOE_ENC_MXFP4
        && d.i[4] == 0
        && d.i[5] <= 2
        && d.i[6] > 1
        && d.i[7] == 0
        && d.t.iter().all(|&t| t != packet::dev::TENSOR_NONE16)
}

pub(super) fn moe_ep_stage2_inst(d: &DevInst64) -> bool {
    d.op == DevOp::MoeGroupDownPf as u16
        && d.i[0].is_multiple_of(16)
        && d.i[1].is_multiple_of(128)
        && d.i[2] >= d.i[6]
        && d.i[3] == MOE_ENC_MXFP4
        && d.i[4] == 0
        && d.i[5] == 0
        && d.i[6] > 1
        && d.i[7] == 0
        && d.t[5..=7].iter().all(|&t| t != packet::dev::TENSOR_NONE16)
}

pub(super) fn moe_ep_combine_inst(d: &DevInst64) -> bool {
    d.op == DevOp::MoeCombinePf as u16
        && d.t[0] != packet::dev::TENSOR_NONE16
        && d.t[3] != packet::dev::TENSOR_NONE16
        && d.t[4] != packet::dev::TENSOR_NONE16
        && d.i[0] != 0
        && d.i[1] == 16
        && d.i[2] > 1
        && d.i[3] == 0
        && d.i[4] == 0
        && d.i[5] > 1
        && d.i[6] >= d.i[5]
        && d.i[7] == 0
        && d.fj.iter().all(|&v| v == 0)
}

pub(super) fn moe_stage2_mxfp4_pair(d: &DevInst64, c: &DevInst64) -> bool {
    moe_stage2_mxfp4_inst(d)
        && c.op == DevOp::MoeCombinePf as u16
        && c.t[1] == packet::dev::TENSOR_NONE16
        && c.t[2] == packet::dev::TENSOR_NONE16
        && c.t[3] == d.t[0]
        && c.i[0] == d.i[0]
        && c.i[1] != 0
        && c.i[2] != 0
        && c.i[3] == 0
        && c.i[4] == 0
        && c.i[7] == 0
}

pub(super) fn kda_chunk_intra_cached_inst(d: &DevInst64) -> bool {
    d.op == DevOp::KdaChunkIntra as u16
        && d.blocks != 0
        && d.i[0] >= 512
        && d.i[1] != 0
        && d.i[2] == 128
        && d.i[3..].iter().all(|&v| v == 0)
        && d.t[..6].iter().all(|&t| t != packet::dev::TENSOR_NONE16)
        && d.t[6..].iter().all(|&t| t == packet::dev::TENSOR_NONE16)
        && f32::from_bits(d.fj[0]).is_finite()
        && f32::from_bits(d.fj[0]) > 0.0
        && d.fj[1..].iter().all(|&v| v == 0)
}

pub(super) fn kda_key_factor_pair(w: &DevInst64, c: &DevInst64) -> bool {
    w.op == DevOp::KdaChunkWu as u16
        && c.op == DevOp::KdaChunkCarry as u16
        && w.blocks != 0
        && c.blocks != 0
        && w.i[0] >= 512
        && w.i[0] == c.i[0]
        && w.i[1] != 0
        && w.i[1] == c.i[1]
        && w.i[2] == 128
        && w.i[2] == c.i[2]
        && w.i[3] == 128
        && w.i[3] == c.i[3]
        && w.i[4] == 1
        && c.i[4] == 1
        && w.i[5..].iter().all(|&v| v == 0)
        && c.i[5..].iter().all(|&v| v == 0)
        && w.t.iter().all(|&t| t != packet::dev::TENSOR_NONE16)
        && c.t.iter().all(|&t| t != packet::dev::TENSOR_NONE16)
        && c.t[2] == w.t[7]
        && c.t[3] == w.t[3]
        && c.t[4] == w.t[0]
        && c.t[5] == w.t[1]
        && c.t[7] == w.t[5]
        && w.fj[0] == c.fj[0]
        && f32::from_bits(w.fj[0]).is_finite()
        && f32::from_bits(w.fj[0]) > 0.0
        && w.fj[1..].iter().all(|&v| v == 0)
        && c.fj[1..].iter().all(|&v| v == 0)
}

pub(super) fn kda_key_factor_segment_pairs(prog: &DevProg) -> Vec<(usize, usize, usize, usize)> {
    let mut members = std::collections::BTreeMap::<u16, std::collections::BTreeSet<usize>>::new();
    for entry in &prog.stream {
        members
            .entry(entry.seg)
            .or_default()
            .insert(entry.inst as usize);
    }
    let singleton_seg = |inst: usize| {
        members
            .iter()
            .find_map(|(&seg, set)| (set.len() == 1 && set.contains(&inst)).then_some(seg as usize))
    };
    prog.insts
        .windows(2)
        .enumerate()
        .filter_map(|(i, pair)| {
            if !kda_key_factor_pair(&pair[0], &pair[1]) {
                return None;
            }
            let wu_seg = singleton_seg(i)?;
            let carry_seg = singleton_seg(i + 1)?;
            (wu_seg != carry_seg).then_some((wu_seg, carry_seg, i, i + 1))
        })
        .collect()
}

pub(super) fn kda_key_factor_scratch_half_bytes<'a>(
    progs: impl IntoIterator<Item = &'a DevProg>,
) -> Result<u64> {
    let mut max_half = 0u64;
    for prog in progs {
        for (_, _, wu, _) in kda_key_factor_segment_pairs(prog) {
            let d = &prog.insts[wu];
            let bytes = u64::from(d.i[0])
                .checked_mul(u64::from(d.i[1]))
                .and_then(|v| v.checked_mul(u64::from(d.i[2])))
                .and_then(|v| v.checked_mul(2))
                .ok_or_else(|| {
                    RuntimeError::Device("KDA key-factor scratch size overflows".into())
                })?;
            max_half = max_half.max(bytes);
        }
    }
    Ok(max_half)
}

pub(super) fn add_kda_key_factor_routes(
    prog: &DevProg,
    devp: &[DeviceMem],
    routes: &mut [PrefillSegmentRoute],
    scratch: Option<(u64, u64)>,
) -> Result<()> {
    let Some((key_hi, half_bytes)) = scratch else {
        return Ok(());
    };
    let key_lo = key_hi
        .checked_add(half_bytes)
        .ok_or_else(|| RuntimeError::Device("KDA key-factor scratch address overflows".into()))?;
    let addr = |h: u16, what: &str| -> Result<u64> {
        devp.get(h as usize).map(|m| m.base).ok_or_else(|| {
            RuntimeError::Device(format!(
                "KDA key-factor operand `{what}` handle {h} is invalid"
            ))
        })
    };
    for (wu_seg, carry_seg, wi, ci) in kda_key_factor_segment_pairs(prog) {
        let w = &prog.insts[wi];
        let c = &prog.insts[ci];
        let need = u64::from(w.i[0]) * u64::from(w.i[1]) * u64::from(w.i[2]) * 2;
        if need > half_bytes {
            return Err(RuntimeError::Device(format!(
                "KDA key-factor route needs {need} bytes per half, allocation has {half_bytes}"
            )));
        }
        routes[wu_seg] = PrefillSegmentRoute::KdaChunkKeyFactorWu {
            args: KdaChunkKeyFactorWuArgs {
                w: addr(w.t[0], "W")?,
                u: addr(w.t[1], "U")?,
                key_hi,
                key_lo,
                q: addr(w.t[7], "q")?,
                ainv: addr(w.t[2], "Ainv")?,
                k: addr(w.t[3], "k")?,
                v: addr(w.t[4], "v")?,
                g: addr(w.t[5], "g")?,
                beta: addr(w.t[6], "beta")?,
                t: w.i[0],
                heads: w.i[1],
                dim: w.i[2],
                value_dim: w.i[3],
                scale: f32::from_bits(w.fj[0]),
                _pad: 0,
            },
            grid: u32::from(w.blocks),
        };
        routes[carry_seg] = PrefillSegmentRoute::KdaChunkKeyFactorCarry {
            args: KdaChunkKeyFactorCarryArgs {
                out: addr(c.t[0], "out")?,
                state: addr(c.t[1], "state")?,
                q: addr(c.t[2], "q")?,
                k: addr(c.t[3], "k")?,
                key_hi,
                key_lo,
                w: addr(c.t[4], "W")?,
                u: addr(c.t[5], "U")?,
                aqk: addr(c.t[6], "Aqk")?,
                g: addr(c.t[7], "g")?,
                t: c.i[0],
                heads: c.i[1],
                dim: c.i[2],
                value_dim: c.i[3],
                scale: f32::from_bits(c.fj[0]),
                _pad: 0,
            },
            grid: u32::from(c.blocks),
        };
    }
    Ok(())
}

pub(super) fn rebase_kda_key_factor_routes(routes: &mut [PrefillSegmentRoute], t: u32) {
    for route in routes {
        match route {
            PrefillSegmentRoute::KdaChunkKeyFactorWu { args, .. } => args.t = t,
            PrefillSegmentRoute::KdaChunkKeyFactorCarry { args, .. } => args.t = t,
            PrefillSegmentRoute::KdaChunkCarryRegstate { args, .. } => args.t = t,
            PrefillSegmentRoute::KdaChunkWuLean { args, .. } => args.t = t,
            PrefillSegmentRoute::KdaChunkCarryKeyfeed { args, .. } => args.t = t,
            // The intra objects anchor each diagonal block's gate at a row inside the chunk's
            // valid rows; at the bucket width a ragged last chunk anchors on stale rows.
            PrefillSegmentRoute::KdaChunkIntraCached { args, .. } => args.t = t,
            PrefillSegmentRoute::KdaChunkIntraWaveItems { args, .. } => args.t = t,
            _ => {}
        }
    }
}

/// Per-chunk operands of the materialized MLA route.
///
/// `rows` is the chunk's query count (the bucket width, or `clen` under RAGGED-M) and
/// `n_kv = c0 + rows` the cached rows its keys span — the same pair `in.kvlen` carries for the
/// absorbed flash. A continuation chunk has no K/V for `[0, c0)` anywhere but the latent cache,
/// so its projection (`kv.*.ckv[0, n_kv) · kv_b`, the GEMM writing `kv_materialized`), the pack
/// (rope half from `kv.*.krot`) and the attention's `N_KV` all address `[0, n_kv)`. The
/// standalone object aligns its causal mask bottom-right (`causal_offset = N_KV - N`), which puts
/// query `i` at absolute position `c0 + i` — exactly `qpos = kv_len - n_tok + t` in
/// `d_flash_mla_prefill`. Runs after [`rebase_chunk_rows`], whose RAGGED-M shrink would otherwise
/// leave the projection at `clen` rows.
pub(super) fn rebase_mla_materialized_routes(
    insts: &mut [DevInst64],
    names: &[String],
    routes: &mut [PrefillSegmentRoute],
    rows: u32,
    n_kv: u32,
) -> Result<()> {
    if !routes.iter().any(|r| {
        matches!(
            r,
            PrefillSegmentRoute::MlaMaterializePack { .. }
                | PrefillSegmentRoute::MlaMaterializedPrefill { .. }
        )
    }) {
        return Ok(());
    }
    for d in insts.iter_mut() {
        if matches!(prefill_row_field(d.op), Some(RowField::Rows(0)))
            && names
                .get(d.t[0] as usize)
                .is_some_and(|n| n.ends_with(".kv_materialized"))
        {
            d.i[0] = n_kv;
        }
    }
    for route in routes {
        match route {
            PrefillSegmentRoute::MlaMaterializePack {
                args, kv_rows_cap, ..
            } => {
                if n_kv > *kv_rows_cap {
                    return Err(RuntimeError::Device(format!(
                        "materialized MLA chunk spans {n_kv} cached rows, but the K/V transients hold {kv_rows_cap}"
                    )));
                }
                args.t = n_kv;
            }
            PrefillSegmentRoute::MlaMaterializedPrefill { args, grid } => {
                let n = i32::try_from(rows)
                    .map_err(|_| RuntimeError::Device("chunk rows exceed i32".into()))?;
                let nk = i32::try_from(n_kv)
                    .map_err(|_| RuntimeError::Device("kv_len exceeds i32".into()))?;
                args.n = n;
                args.n_kv = nk;
                args.stride_q_b = n * args.stride_q_n;
                args.stride_o_b = n * args.stride_o_n;
                args.stride_k_b = nk * args.stride_k_n;
                args.stride_v_b = nk * args.stride_v_n;
                *grid = mla_materialized_flat_grid(rows, args.h.unsigned_abs(), 1)?;
            }
            _ => {}
        }
    }
    Ok(())
}

pub(super) fn promote_kda_intra_wave_items_routes(
    prog: &DevProg,
    classes: &[u8],
    routes: &mut [PrefillSegmentRoute],
) -> Result<()> {
    for (seg, &class) in classes.iter().enumerate() {
        if class != 20 {
            continue;
        }
        if prog.stream.iter().any(|e| {
            e.seg as usize == seg
                && (e.wait_len != 0
                    || e.succ_len != 0
                    || e.flags & packet::dev::SE_KDA_INTRA_WAVE_ITEMS == 0)
        }) {
            return Err(RuntimeError::Device(format!(
                "KDA-intra wave-item segment {seg} has counter obligations or an unmarked entry"
            )));
        }
        routes[seg] = match routes[seg] {
            PrefillSegmentRoute::KdaChunkIntraCached { args, grid } => {
                PrefillSegmentRoute::KdaChunkIntraWaveItems { args, grid }
            }
            _ => {
                return Err(RuntimeError::Device(format!(
                    "KDA-intra wave-item segment {seg} is not an exact BT64/D128 singleton"
                )))
            }
        };
    }
    Ok(())
}

pub(super) fn kda_carry_regstate_inst(d: &DevInst64) -> bool {
    d.op == DevOp::KdaChunkCarry as u16
        && d.blocks != 0
        && d.i[0] >= 512
        && d.i[1] != 0
        && d.i[2] == 128
        && d.i[3] == 128
        && d.i[4] == 1
        && d.i[5..].iter().all(|&v| v == 0)
        && d.t.iter().all(|&t| t != packet::dev::TENSOR_NONE16)
        && f32::from_bits(d.fj[0]).is_finite()
        && f32::from_bits(d.fj[0]) > 0.0
        && d.fj[1..].iter().all(|&v| v == 0)
}

/// One workgroup per (head, V16) state tile.
pub(super) fn kda_carry_regstate_grid(heads: u32) -> u32 {
    heads * 8
}

pub(super) fn promote_kda_carry_regstate_routes(
    prog: &DevProg,
    classes: &[u8],
    devp: &[DeviceMem],
    routes: &mut [PrefillSegmentRoute],
) -> Result<()> {
    let addr = |h: u16, what: &str| -> Result<u64> {
        devp.get(h as usize).map(|m| m.base).ok_or_else(|| {
            RuntimeError::Device(format!(
                "KDA carry regstate operand `{what}` handle {h} is invalid"
            ))
        })
    };
    for (seg, &class) in classes.iter().enumerate() {
        if class != 23 {
            continue;
        }
        let mut inst = None;
        for e in prog.stream.iter().filter(|e| e.seg as usize == seg) {
            if e.wait_len != 0
                || e.succ_len != 0
                || e.flags & packet::dev::SE_KDA_CARRY_REGSTATE == 0
                || inst.is_some_and(|i| i != e.inst as usize)
            {
                return Err(RuntimeError::Device(format!(
                    "KDA carry regstate segment {seg} has counter obligations or is not a singleton"
                )));
            }
            inst = Some(e.inst as usize);
        }
        let d = inst
            .and_then(|i| prog.insts.get(i))
            .filter(|d| kda_carry_regstate_inst(d));
        let Some(d) = d else {
            return Err(RuntimeError::Device(format!(
                "KDA carry regstate segment {seg} is not an exact qpre BT64/D128/V128 carry"
            )));
        };
        routes[seg] = PrefillSegmentRoute::KdaChunkCarryRegstate {
            args: KdaChunkCarryRegstateArgs {
                out: addr(d.t[0], "out")?,
                state: addr(d.t[1], "state")?,
                q: addr(d.t[2], "q")?,
                k: addr(d.t[3], "k")?,
                w: addr(d.t[4], "W")?,
                u: addr(d.t[5], "U")?,
                aqk: addr(d.t[6], "Aqk")?,
                g: addr(d.t[7], "g")?,
                t: d.i[0],
                heads: d.i[1],
                dim: d.i[2],
                value_dim: d.i[3],
                scale: f32::from_bits(d.fj[0]),
                _pad: 0,
            },
            grid: kda_carry_regstate_grid(d.i[1]),
            tens: d.t,
        };
    }
    Ok(())
}

/// Workgroups of a [`DevOp::GemmGroupPf`] launch at `t` rows: one per 128x384 tile of the
/// concatenated width.
pub(super) fn gemm_group_grid(t: u32, n: &[u32; 6]) -> u32 {
    t.div_ceil(128) * n.iter().sum::<u32>().div_ceil(384)
}

pub(super) fn promote_gemm_group_routes(
    prog: &DevProg,
    segments: usize,
    devp: &[DeviceMem],
    routes: &mut [PrefillSegmentRoute],
) -> Result<()> {
    let native = |i: &DevInst64| i.op == DevOp::GemmGroupPf as u16;
    if !prog.insts.iter().any(native) {
        return Ok(());
    }
    let owners = amd_gemm_lt::segment_owners(prog, segments, native)?;
    let addr = |h: u16| -> Result<u64> {
        devp.get(h as usize).map(|m| m.base).ok_or_else(|| {
            RuntimeError::Device(format!("grouped GEMM operand handle {h} is invalid"))
        })
    };
    for (ix, d) in prog.insts.iter().enumerate() {
        if !native(d) {
            continue;
        }
        let seg = owners[ix].ok_or_else(|| {
            RuntimeError::Device(format!("grouped GEMM instruction {ix} has no segment"))
        })?;
        if !matches!(routes[seg], PrefillSegmentRoute::Interpreter) {
            return Err(RuntimeError::Device(
                "grouped GEMM overlaps another native route".into(),
            ));
        }
        let n: [u32; 6] = d.i[2..8].try_into().unwrap();
        let used = n.iter().take_while(|&&n| n != 0).count();
        if d.i[0] == 0
            || d.i[1] == 0
            || d.i[1] % 64 != 0
            || used == 0
            || n[used..].iter().any(|&n| n != 0)
            || d.t[..2 + used].contains(&packet::dev::TENSOR_NONE16)
        {
            return Err(RuntimeError::Device(format!(
                "grouped GEMM instruction {ix} has invalid geometry/operands"
            )));
        }
        let mut c = [0u64; 6];
        for g in 0..used {
            c[g] = addr(d.t[2 + g])?;
        }
        routes[seg] = PrefillSegmentRoute::GemmGroup {
            args: GemmGroupArgs {
                x: addr(d.t[0])?,
                w: addr(d.t[1])?,
                c,
                t: d.i[0],
                k: d.i[1],
                n,
            },
            grid: gemm_group_grid(d.i[0], &n),
            tens: d.t,
        };
    }
    Ok(())
}

pub(super) fn promote_hc_aiter_routes(
    prog: &DevProg,
    segments: usize,
    tensors: &[crate::asset::devblob::DevTensor],
    init: &[u8],
    devp: &[DeviceMem],
    routes: &mut [PrefillSegmentRoute],
) -> Result<()> {
    if !prog.insts.iter().any(hc_aiter_raw) {
        return Ok(());
    }
    let owners = amd_gemm_lt::segment_owners(prog, segments, hc_aiter_raw)?;
    for (ix, d) in prog.insts.iter().enumerate() {
        if !hc_aiter_raw(d) {
            continue;
        }
        let seg = owners[ix].ok_or_else(|| {
            RuntimeError::Device(format!("HcAiter instruction {ix} has no segment"))
        })?;
        if !matches!(routes[seg], PrefillSegmentRoute::Interpreter) {
            return Err(RuntimeError::Device(
                "HcAiter overlaps another native route".into(),
            ));
        }
        let words = hc_aiter_words(d, tensors, init)?;
        // Validate once against the load-time bindings.
        hc_aiter_build(d, &words, &|h| devp.get(h as usize).map(|m| m.base))?;
        routes[seg] = PrefillSegmentRoute::HcAiter {
            ix: ix as u32,
            inst: *d,
            words,
        };
    }
    Ok(())
}

pub(super) fn kda_wu_lean_inst(d: &DevInst64) -> bool {
    d.op == DevOp::KdaChunkWu as u16
        && d.blocks != 0
        && d.i[0] >= 512
        && d.i[1] != 0
        && d.i[2] == 128
        && d.i[3] == 128
        && d.i[4] == 1
        && d.i[5] <= 1
        && d.i[6..].iter().all(|&v| v == 0)
        && d.t.iter().all(|&t| t != packet::dev::TENSOR_NONE16)
        && f32::from_bits(d.fj[0]).is_finite()
        && f32::from_bits(d.fj[0]) > 0.0
        && d.fj[1..].iter().all(|&v| v == 0)
}

/// One four-wave workgroup per (chunk, head) item, at most three per CU.
pub(super) fn kda_wu_lean_grid(t: u32, heads: u32) -> u32 {
    (t.div_ceil(64) * heads).clamp(1, 768)
}

/// Widest `[T][H][D]` bf16 half of the reusable key-factor scratch pair the keyfeed Wu writes.
pub(super) fn kda_keyfeed_scratch_half_bytes<'a>(
    progs: impl IntoIterator<Item = &'a DevProg>,
) -> Result<u64> {
    let mut max_half = 0u64;
    for prog in progs {
        for d in &prog.insts {
            if !(kda_wu_lean_inst(d) && d.i[5] == 1) {
                continue;
            }
            let bytes = u64::from(d.i[0])
                .checked_mul(u64::from(d.i[1]))
                .and_then(|v| v.checked_mul(u64::from(d.i[2])))
                .and_then(|v| v.checked_mul(2))
                .ok_or_else(|| RuntimeError::Device("KDA keyfeed scratch size overflows".into()))?;
            max_half = max_half.max(bytes);
        }
    }
    Ok(max_half)
}

/// `PLOW_AMD_RIDER_KDA`: per segment, the rider-chain arguments of the KDA layer whose
/// `KdaConv3` that segment runs (its `KdaChunkPrepare` / `KdaChunkCarry` supply the gate and
/// state operands). `None` when some conv3 cannot be paired: riders then keep the chunk arms.
pub(super) fn kda_rider_routes(
    prog: &DevProg,
    families: &[u8],
    devp: &[DeviceMem],
) -> Option<Vec<Option<KdaRiderArgs>>> {
    let addr = |h: u32| {
        devp.get(h as usize)
            .map(|m| m.base)
            .filter(|_| h != packet::dev::TENSOR_NONE16 as u32)
    };
    let mut out = vec![None; families.len()];
    let mut any = false;
    for (ci, c) in prog.insts.iter().enumerate() {
        if c.op != DevOp::KdaConv3 as u16 {
            continue;
        }
        let seg = prog.stream.iter().find(|e| e.inst as usize == ci)?.seg as usize;
        if families.get(seg) != Some(&7) || out[seg].is_some() {
            return None;
        }
        let rest = || prog.insts.iter().skip(ci + 1);
        // The chunk route names the gate operands on its prepare and the state on its carry;
        // the serial route (short rungs) names them all on its gated step.
        struct Ops {
            o: u32,
            state: u32,
            g_raw: u32,
            beta_raw: u32,
            a_log: u32,
            dt_bias: u32,
            heads: u32,
            dim: u32,
            gate_mode: u32,
            lb: u32,
            scale: u32,
        }
        let ops = match rest().find(|d| {
            (d.op == DevOp::KdaChunkPrepare as u16 || d.op == DevOp::KdaStateStepG as u16)
                && d.t[if d.op == DevOp::KdaStateStepG as u16 {
                    1
                } else {
                    0
                }] == c.t[0]
        })? {
            st if st.op == DevOp::KdaStateStepG as u16 => {
                if st.i[4] != 1 {
                    return None;
                }
                Ops {
                    o: st.t[0] as u32,
                    state: st.t[6] as u32,
                    g_raw: st.t[4] as u32,
                    beta_raw: st.t[5] as u32,
                    a_log: st.t[7] as u32,
                    dt_bias: st.i[5],
                    heads: st.i[1],
                    dim: st.i[2],
                    gate_mode: st.i[6],
                    lb: st.fj[1],
                    scale: st.fj[0],
                }
            }
            prep => {
                let carry =
                    rest().find(|d| d.op == DevOp::KdaChunkCarry as u16 && d.t[2] == c.t[0])?;
                if carry.i[3] != prep.i[2] {
                    return None;
                }
                Ops {
                    o: carry.t[0] as u32,
                    state: carry.t[1] as u32,
                    g_raw: prep.t[4] as u32,
                    beta_raw: prep.t[5] as u32,
                    a_log: prep.t[6] as u32,
                    dt_bias: prep.t[7] as u32,
                    heads: prep.i[1],
                    dim: prep.i[2],
                    gate_mode: prep.i[3],
                    lb: prep.fj[0],
                    scale: carry.fj[0],
                }
            }
        };
        let (heads, dim) = (ops.heads, ops.dim);
        if dim != 128 || heads * dim != c.i[1] || c.i[2] == 0 || c.i[2] > 8 {
            return None;
        }
        out[seg] = Some(KdaRiderArgs {
            spans: 0,
            o: addr(ops.o)?,
            q_raw: addr(c.t[3] as u32)?,
            k_raw: addr(c.t[4] as u32)?,
            v_raw: addr(c.t[5] as u32)?,
            wq: addr(c.t[6] as u32)?,
            wk: addr(c.t[7] as u32)?,
            wv: addr(c.i[4])?,
            csq: addr(c.i[5])?,
            csk: addr(c.i[6])?,
            csv: addr(c.i[7])?,
            forget_raw: addr(ops.g_raw)?,
            beta_raw: addr(ops.beta_raw)?,
            a_log: addr(ops.a_log)?,
            dt_bias: addr(ops.dt_bias)?,
            state: addr(ops.state)?,
            mq: addr(c.t[0] as u32)?,
            mk: addr(c.t[1] as u32)?,
            mv: addr(c.t[2] as u32)?,
            n_spans: 0,
            heads,
            dim,
            conv_w: c.i[2],
            act: c.i[3],
            gate_mode: ops.gate_mode,
            lower_bound: f32::from_bits(ops.lb),
            scale: f32::from_bits(ops.scale),
        });
        any = true;
    }
    any.then_some(out)
}

/// Marked lean Wu segments; a key-emitting Wu (`i[5] == 1`) also converts the regstate carry
/// route of the instruction that follows it into the key-fed carry. Runs after
/// `promote_kda_carry_regstate_routes`.
pub(super) fn promote_kda_wu_lean_routes(
    prog: &DevProg,
    classes: &[u8],
    devp: &[DeviceMem],
    routes: &mut [PrefillSegmentRoute],
    scratch: Option<(u64, u64)>,
) -> Result<()> {
    let addr = |h: u16, what: &str| -> Result<u64> {
        devp.get(h as usize).map(|m| m.base).ok_or_else(|| {
            RuntimeError::Device(format!(
                "KDA Wu lean operand `{what}` handle {h} is invalid"
            ))
        })
    };
    for (seg, &class) in classes.iter().enumerate() {
        if class != 25 {
            continue;
        }
        let mut inst = None;
        for e in prog.stream.iter().filter(|e| e.seg as usize == seg) {
            if e.wait_len != 0
                || e.succ_len != 0
                || e.flags & packet::dev::SE_KDA_WU_LEAN == 0
                || inst.is_some_and(|i| i != e.inst as usize)
            {
                return Err(RuntimeError::Device(format!(
                    "KDA Wu lean segment {seg} has counter obligations or is not a singleton"
                )));
            }
            inst = Some(e.inst as usize);
        }
        let Some((wi, d)) = inst
            .and_then(|i| prog.insts.get(i).map(|d| (i, d)))
            .filter(|(_, d)| kda_wu_lean_inst(d))
        else {
            return Err(RuntimeError::Device(format!(
                "KDA Wu lean segment {seg} is not an exact qpre BT64/D128/V128 Wu"
            )));
        };
        let keys = d.i[5] == 1;
        let (key_hi, key_lo) = if keys {
            let Some((key_hi, half_bytes)) = scratch else {
                return Err(RuntimeError::Device(format!(
                    "KDA carry keyfeed segment {seg} has no key-factor scratch pair"
                )));
            };
            let need = u64::from(d.i[0]) * u64::from(d.i[1]) * u64::from(d.i[2]) * 2;
            if need > half_bytes {
                return Err(RuntimeError::Device(format!(
                    "KDA carry keyfeed route needs {need} bytes per half, allocation has {half_bytes}"
                )));
            }
            (key_hi, key_hi + half_bytes)
        } else {
            (0, 0)
        };
        routes[seg] = PrefillSegmentRoute::KdaChunkWuLean {
            args: KdaChunkWuLeanArgs {
                w: addr(d.t[0], "W")?,
                u: addr(d.t[1], "U")?,
                q: addr(d.t[7], "q")?,
                key_hi,
                key_lo,
                ainv: addr(d.t[2], "Ainv")?,
                k: addr(d.t[3], "k")?,
                v: addr(d.t[4], "v")?,
                g: addr(d.t[5], "g")?,
                beta: addr(d.t[6], "beta")?,
                t: d.i[0],
                heads: d.i[1],
                dim: d.i[2],
                value_dim: d.i[3],
                scale: f32::from_bits(d.fj[0]),
                _pad: 0,
            },
            grid: kda_wu_lean_grid(d.i[0], d.i[1]),
            tens: [
                d.t[0], d.t[1], d.t[7], d.t[2], d.t[3], d.t[4], d.t[5], d.t[6],
            ],
        };
        if !keys {
            continue;
        }
        let carry_seg = prog
            .stream
            .iter()
            .find(|e| e.inst as usize == wi + 1)
            .map(|e| e.seg as usize);
        let c = prog.insts.get(wi + 1);
        let paired = c.is_some_and(|c| {
            c.t[2] == d.t[7]
                && c.t[3] == d.t[3]
                && c.t[4] == d.t[0]
                && c.t[5] == d.t[1]
                && c.t[7] == d.t[5]
                && c.i[0] == d.i[0]
                && c.i[1] == d.i[1]
        });
        let Some((cs, PrefillSegmentRoute::KdaChunkCarryRegstate { args, grid, tens })) =
            carry_seg.filter(|_| paired).map(|cs| (cs, routes[cs]))
        else {
            return Err(RuntimeError::Device(format!(
                "KDA carry keyfeed Wu segment {seg} is not followed by its paired regstate carry"
            )));
        };
        routes[cs] = PrefillSegmentRoute::KdaChunkCarryKeyfeed {
            args: KdaChunkCarryKeyfeedArgs {
                out: args.out,
                state: args.state,
                q: args.q,
                k: args.k,
                w: args.w,
                u: args.u,
                aqk: args.aqk,
                g: args.g,
                key_hi,
                key_lo,
                t: args.t,
                heads: args.heads,
                dim: args.dim,
                value_dim: args.value_dim,
                scale: args.scale,
                _pad: 0,
            },
            grid,
            tens,
        };
    }
    Ok(())
}

pub(super) fn has_moe_stage2_mxfp4_segment(prog: &DevProg) -> bool {
    let n_seg = prog
        .stream
        .iter()
        .map(|entry| entry.seg as usize + 1)
        .max()
        .unwrap_or(1);
    let mut members = vec![std::collections::BTreeSet::new(); n_seg];
    for entry in &prog.stream {
        members[entry.seg as usize].insert(entry.inst as usize);
    }
    members.into_iter().any(|set| {
        if set.len() != 1 {
            return false;
        }
        moe_stage2_mxfp4_inst(&prog.insts[*set.first().unwrap()])
    })
}

pub(super) fn has_moe_stage1_mxfp4_segment(prog: &DevProg) -> bool {
    let mut members = std::collections::BTreeMap::<u16, std::collections::BTreeSet<usize>>::new();
    for entry in &prog.stream {
        members
            .entry(entry.seg)
            .or_default()
            .insert(entry.inst as usize);
    }
    members
        .values()
        .any(|set| set.len() == 1 && moe_stage1_mxfp4_inst(&prog.insts[*set.first().unwrap()]))
}

pub(super) fn moe_stage1_a4_scratch_bytes<'a>(
    progs: impl IntoIterator<Item = &'a DevProg>,
    tensors: &[crate::asset::devblob::DevTensor],
    a4_gather: bool,
) -> Result<(u64, u64)> {
    let mut payload = 0u64;
    let mut scales = 0u64;
    for prog in progs {
        for d in &prog.insts {
            if !moe_stage1_a4_reuse_inst(d, a4_gather) {
                continue;
            }
            let row_bytes = tensors
                .get(d.t[5] as usize)
                .ok_or_else(|| {
                    RuntimeError::Device("lean MoE stage-1 row-token handle is invalid".into())
                })?
                .bytes;
            if !row_bytes.is_multiple_of(4) {
                return Err(RuntimeError::Device(
                    "lean MoE stage-1 row-token bytes are not u32-aligned".into(),
                ));
            }
            let rows = row_bytes / 4;
            let next_payload = rows.checked_mul(u64::from(d.i[1] / 2)).ok_or_else(|| {
                RuntimeError::Device("lean MoE stage-1 A4 scratch size overflows".into())
            })?;
            let next_scales = rows.checked_mul(u64::from(d.i[1] / 32)).ok_or_else(|| {
                RuntimeError::Device("lean MoE stage-1 scale scratch size overflows".into())
            })?;
            let next_total = next_payload.checked_add(next_scales).ok_or_else(|| {
                RuntimeError::Device("lean MoE stage-1 total scratch size overflows".into())
            })?;
            if next_total > payload + scales {
                payload = next_payload;
                scales = next_scales;
            }
        }
    }
    Ok((payload, scales))
}

pub(super) fn has_moe_combine_segment(prog: &DevProg) -> bool {
    let mut members = std::collections::BTreeMap::<u16, std::collections::BTreeSet<usize>>::new();
    for entry in &prog.stream {
        members
            .entry(entry.seg)
            .or_default()
            .insert(entry.inst as usize);
    }
    members
        .values()
        .any(|set| set.len() == 1 && moe_combine_inst(&prog.insts[*set.first().unwrap()]))
}

/// Host twins of `packet::devbuild::lean_moe_fp8_{glu,down}_inst`: the packets the dedicated
/// block-fp8 grouped-MoE prefill object owns.
pub(super) fn moe_fp8_glu_inst(d: &DevInst64) -> bool {
    use packet::dev::TENSOR_NONE16 as NONE;
    d.op == DevOp::MoeGroupGluPf as u16
        && d.i[0] != 0
        && d.i[0].is_multiple_of(128)
        && d.i[1] != 0
        && d.i[1].is_multiple_of(128)
        && d.i[2] != 0
        && d.i[2] <= 512
        && d.i[3] == 1
        && d.i[6] == 0
        && d.t[..6].iter().all(|&t| t != NONE)
        && match d.i[7] {
            0 => d.i[4] == 0 && d.t[6] == NONE && d.t[7] == NONE,
            2 => d.i[4] != 0 && d.t[6] != NONE && d.t[7] != NONE,
            _ => false,
        }
}

pub(super) fn moe_fp8_down_inst(d: &DevInst64) -> bool {
    use packet::dev::TENSOR_NONE16 as NONE;
    d.op == DevOp::MoeGroupDownPf as u16
        && d.i[0] != 0
        && d.i[0].is_multiple_of(256)
        && d.i[1] >= 256
        && d.i[1].is_multiple_of(128)
        && d.i[2] != 0
        && d.i[2] <= 512
        && d.i[3] == 1
        && (d.i[4] == 0 || d.i[7] == 3)
        && d.i[5..7].iter().all(|&v| v == 0)
        && d.t[..5].iter().all(|&t| t != NONE)
        && match d.i[7] {
            0 => d.t[5] == NONE,
            2 => d.t[5] != NONE,
            3 => d.t[5] != NONE && d.i[4] != 0,
            _ => false,
        }
        && d.t[6] != NONE
        && d.t[7] != NONE
}

/// PLOW_MOE_FP8_PF_ACC's down (i7 = 3): only the dedicated object carries that arm.
pub(super) fn moe_fp8_acc_inst(d: &DevInst64) -> bool {
    d.op == DevOp::MoeGroupDownPf as u16 && d.i[7] == 3
}

pub(super) fn has_moe_fp8_segment(prog: &DevProg) -> bool {
    let mut members = std::collections::BTreeMap::<u16, std::collections::BTreeSet<usize>>::new();
    for entry in &prog.stream {
        members
            .entry(entry.seg)
            .or_default()
            .insert(entry.inst as usize);
    }
    members
        .values()
        .any(|set| set.len() == 1 && moe_fp8_glu_inst(&prog.insts[*set.first().unwrap()]))
}

/// Route single-packet block-fp8 grouped-MoE segments to the dedicated object. Anything else
/// (mixed segments, other arms) stays on the interpreter, which carries the same arms.
pub(super) fn add_moe_fp8_pf_routes(
    prog: &DevProg,
    devp: &[DeviceMem],
    routes: &mut [PrefillSegmentRoute],
) -> Result<()> {
    let mut members = vec![std::collections::BTreeSet::new(); routes.len()];
    for entry in &prog.stream {
        if let Some(set) = members.get_mut(entry.seg as usize) {
            set.insert(entry.inst as usize);
        }
    }
    let addr = |h: u16, what: &str| -> Result<u64> {
        devp.get(h as usize).map(|m| m.base).ok_or_else(|| {
            RuntimeError::Device(format!(
                "fp8 MoE prefill operand `{what}` handle {h} is invalid"
            ))
        })
    };
    let opt = |h: u16, what: &str| -> Result<u64> {
        if h == packet::dev::TENSOR_NONE16 {
            Ok(0)
        } else {
            addr(h, what)
        }
    };
    for (seg, set) in members.iter().enumerate() {
        if set.len() != 1 || !matches!(routes[seg], PrefillSegmentRoute::Interpreter) {
            if set.iter().any(|&i| moe_fp8_acc_inst(&prog.insts[i])) {
                return Err(RuntimeError::Device(format!(
                    "segment {seg} holds a fused-combine fp8 MoE down outside its own segment"
                )));
            }
            continue;
        }
        let d = &prog.insts[*set.first().unwrap()];
        let grid = u32::from(d.blocks).max(1);
        let w8a8 = d.i[7] == 2 || d.i[7] == 3;
        if moe_fp8_glu_inst(d) {
            routes[seg] = PrefillSegmentRoute::MoeFp8Glu {
                args: MoeFp8GluArgs {
                    out: addr(d.t[0], "fu")?,
                    x: addr(d.t[1], "x")?,
                    weight_table: addr(d.t[2], "weight_table")?,
                    scale_table: addr(d.t[3], "scale_table")?,
                    meta: addr(d.t[4], "meta")?,
                    row_token: addr(d.t[5], "row_token")?,
                    x_scale: opt(d.t[6], "x_scale")?,
                    out_scale: opt(d.t[7], "out_scale")?,
                    inter: d.i[0],
                    hidden: d.i[1],
                    experts: d.i[2],
                    act: d.i[5],
                    beta: f32::from_bits(d.fj[0]),
                    linear_beta: f32::from_bits(d.fj[1]),
                    x_pitch: d.i[4],
                    reserved: 0,
                },
                grid,
                w8a8,
            };
        } else if moe_fp8_down_inst(d) {
            routes[seg] = PrefillSegmentRoute::MoeFp8Down {
                args: MoeFp8DownArgs {
                    part: addr(d.t[0], "part")?,
                    fu: addr(d.t[1], "fu")?,
                    weight_table: addr(d.t[2], "weight_table")?,
                    scale_table: addr(d.t[3], "scale_table")?,
                    meta: addr(d.t[4], "meta")?,
                    row_partidx: addr(d.t[6], "row_partidx")?,
                    row_gate: addr(d.t[7], "row_gate")?,
                    fu_scale: opt(d.t[5], "fu_scale")?,
                    hidden: d.i[0],
                    inter: d.i[1],
                    experts: d.i[2],
                    // Routing slots per token: selects the fused-combine kernel.
                    reserved: if d.i[7] == 3 { d.i[4] } else { 0 },
                },
                grid,
                w8a8,
            };
        }
    }
    Ok(())
}

/// PLOW_MOE_W8A8_DEC: the marked decode GLU (i7 = 6) + DOWN (i7 = 2) pair on
/// `moe_w8a8_dec_gfx950.elf`. Grids cover every 32-row half of the j1 tile bound.
/// `plow_moe_w8a8_dec_pair`: both grids in one launch; `ctr` is the engine's zeroed u32
/// [2 * 2 * tiles] counter scratch, which the kernel leaves zeroed.
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub(super) struct MoeW8a8DecPairArgs {
    pub(super) glu: MoeFp8GluArgs,
    pub(super) down: MoeFp8DownArgs,
    pub(super) ctr: u64,
    pub(super) grid_glu: u32,
    pub(super) reserved: u32,
}

pub(super) const _: () = assert!(std::mem::size_of::<MoeW8a8DecPairArgs>() == 192);

/// Largest j1 tile bound over the marked decode pairs (sizes the pair counter scratch).
pub(super) fn moe_w8a8_dec_max_tiles<'a>(progs: impl IntoIterator<Item = &'a DevProg>) -> u32 {
    progs
        .into_iter()
        .flat_map(|p| p.insts.iter())
        .filter(|d| packet::dev::moe_w8a8_dec_marked(d))
        .map(|d| d.fj[2] & 0xffff)
        .max()
        .unwrap_or(0)
}

pub(super) fn moe_w8a8_dec_route(
    g: &packet::dev::DevInst64,
    d: &packet::dev::DevInst64,
    devp: &[DeviceMem],
    pair_ctr: u64,
) -> Result<DecodeSegmentRoute> {
    let tiles = g.fj[2] & 0xffff;
    if !packet::dev::moe_w8a8_dec_marked(g)
        || !packet::dev::moe_w8a8_dec_marked(d)
        || g.op != DevOp::MoeGroupGluPf as u16
        || d.op != DevOp::MoeGroupDownPf as u16
        || d.fj[2] != g.fj[2]
        || g.i[6] > 1
        || d.i[6] > 1
        || tiles == 0
        || g.i[0] == 0
        || g.i[0] % 256 != 0
        // The object's GLU k-pipeline depth (<= 8) must divide hidden / 128.
        || g.i[1] == 0
        || g.i[1] % 1024 != 0
        || g.i[2] == 0
        || d.i[0] != g.i[1]
        || d.i[1] != g.i[0]
        || d.i[2] != g.i[2]
        || d.t[1] != g.t[0]
        || d.t[5] != g.t[7]
        || d.t[4] != g.t[4]
        // One weight / scale table: an expert skipped by GLU is skipped by DOWN (the fused
        // pair's DOWN items would otherwise wait on it forever).
        || d.t[2] != g.t[2]
        || d.t[3] != g.t[3]
        || d.i[4] != 0
        || d.i[5] != 0
    {
        return Err(RuntimeError::Device(
            "W8A8 decode MoE pair has unsupported or inconsistent geometry".into(),
        ));
    }
    let addr = |h: u16, what: &str| -> Result<u64> {
        devp.get(h as usize)
            .map(|m| m.base)
            .filter(|&b| b != 0)
            .ok_or_else(|| {
                RuntimeError::Device(format!(
                    "W8A8 decode MoE operand `{what}` handle {h} is invalid"
                ))
            })
    };
    let route = DecodeSegmentRoute::MoeW8a8Dec {
        glu: MoeFp8GluArgs {
            out: addr(g.t[0], "fq")?,
            x: addr(g.t[1], "x")?,
            weight_table: addr(g.t[2], "weight_table")?,
            scale_table: addr(g.t[3], "scale_table")?,
            meta: addr(g.t[4], "meta")?,
            row_token: addr(g.t[5], "row_token")?,
            x_scale: 0,
            out_scale: addr(g.t[7], "fs")?,
            inter: g.i[0],
            hidden: g.i[1],
            experts: g.i[2],
            act: g.i[5],
            beta: f32::from_bits(g.fj[0]),
            linear_beta: f32::from_bits(g.fj[1]),
            x_pitch: 0,
            reserved: 0,
        },
        down: MoeFp8DownArgs {
            part: addr(d.t[0], "part")?,
            fu: addr(d.t[1], "fq")?,
            weight_table: addr(d.t[2], "weight_table")?,
            scale_table: addr(d.t[3], "scale_table")?,
            meta: addr(d.t[4], "meta")?,
            row_partidx: addr(d.t[6], "row_partidx")?,
            row_gate: addr(d.t[7], "row_gate")?,
            fu_scale: addr(d.t[5], "fs")?,
            hidden: d.i[0],
            inter: d.i[1],
            experts: d.i[2],
            reserved: 0,
        },
        grid_glu: 2 * tiles * (g.i[0] / 128),
        grid_down: 2 * tiles * d.i[0].div_ceil(256),
    };
    Ok(match route {
        DecodeSegmentRoute::MoeW8a8Dec {
            glu,
            down,
            grid_glu,
            grid_down,
        } if pair_ctr != 0 => DecodeSegmentRoute::MoeW8a8DecPair {
            args: MoeW8a8DecPairArgs {
                glu,
                down,
                ctr: pair_ctr,
                grid_glu,
                reserved: 0,
            },
            grid: grid_glu + grid_down,
        },
        r => r,
    })
}

pub(super) fn has_moe_prefill_ep(prog: &DevProg) -> bool {
    prog.insts.iter().any(|d| moe_ep_degree(d).is_some())
}

pub(super) fn moe_prefill_ep_extra_bytes<'a>(
    progs: impl IntoIterator<Item = &'a DevProg>,
    tensors: &[crate::asset::devblob::DevTensor],
    n_gpu: u32,
) -> Result<u64> {
    let mut tables = BTreeSet::new();
    let mut total = 0u64;
    for d in progs.into_iter().flat_map(|p| &p.insts) {
        if !moe_ep_stage1_inst(d) || !tables.insert(d.t[2]) {
            continue;
        }
        let degree = moe_ep_degree(d).expect("EP stage-1 carries a degree");
        if degree != n_gpu || d.i[3] != MOE_ENC_MXFP4 || d.i[0] % 32 != 0 {
            return Err(RuntimeError::Device(
                "EP memory budget has unsupported geometry".into(),
            ));
        }
        let local_experts = packet::moe_ep::balanced_expert_range(d.i[2], n_gpu, 0).len() as u64;
        let h = u64::from(d.i[1]);
        let i = u64::from(d.i[0]);
        let matrix_payload = h
            .checked_mul(i)
            .and_then(|n| n.checked_div(2))
            .ok_or_else(|| RuntimeError::Device("EP payload budget overflows".into()))?;
        let matrix_scales = h
            .checked_mul(i / 32)
            .ok_or_else(|| RuntimeError::Device("EP scale budget overflows".into()))?;
        let main = matrix_payload
            .checked_add(matrix_scales)
            .and_then(|n| n.checked_mul(3))
            .ok_or_else(|| RuntimeError::Device("EP primary expert budget overflows".into()))?;
        let has_moe2 = tensors.get(d.t[2] as usize).is_some_and(|td| {
            td.name
                .strip_suffix("expert_weight_table_ep")
                .is_some_and(|pfx| {
                    tensors
                        .iter()
                        .any(|t| t.name == format!("{pfx}expert_weight_table_moe2_ep"))
                })
        });
        let moe2 = if has_moe2 {
            let padded_scale = h.div_ceil(256) * 256 * (i.div_ceil(32).div_ceil(8) * 8);
            matrix_payload
                .checked_add(padded_scale)
                .ok_or_else(|| RuntimeError::Device("EP stage-2 budget overflows".into()))?
        } else {
            0
        };
        total = total
            .checked_add(
                local_experts
                    .checked_mul(main + moe2)
                    .ok_or_else(|| RuntimeError::Device("EP resident budget overflows".into()))?,
            )
            .ok_or_else(|| RuntimeError::Device("EP resident budget overflows".into()))?;
    }
    Ok(total)
}

pub(super) fn moe_mxfp4_routes_with_scratch(
    prog: &DevProg,
    tensors: &[crate::asset::devblob::DevTensor],
    devp: &[DeviceMem],
    stage1_a4_scratch: Option<(u64, u64)>,
    ep_bind: Option<(u32, u32)>,
    a4_gather: bool,
) -> Result<Vec<PrefillSegmentRoute>> {
    let n_seg = prog
        .stream
        .iter()
        .map(|entry| entry.seg as usize + 1)
        .max()
        .unwrap_or(1);
    let mut members = vec![std::collections::BTreeSet::new(); n_seg];
    for entry in &prog.stream {
        if let Some(set) = members.get_mut(entry.seg as usize) {
            set.insert(entry.inst as usize);
        }
    }
    let addr = |h: u16, what: &str| -> Result<u64> {
        if h == packet::dev::TENSOR_NONE16 {
            return Err(RuntimeError::Device(format!(
                "standalone lean MoE operand `{what}` is absent"
            )));
        }
        devp.get(h as usize).map(|m| m.base).ok_or_else(|| {
            RuntimeError::Device(format!(
                "standalone lean MoE operand `{what}` handle {h} is outside {} tensors",
                devp.len()
            ))
        })
    };
    let companion = |h: u16, from: &str, to: &str| -> Result<Option<u64>> {
        let td = tensors.get(h as usize).ok_or_else(|| {
            RuntimeError::Device(format!(
                "lean MoE stage-2 source table handle {h} is outside {} tensors",
                tensors.len()
            ))
        })?;
        let name = if let Some(pfx) = td.name.strip_suffix(&format!("{from}_ep")) {
            format!("{pfx}{to}_ep")
        } else if let Some(pfx) = td.name.strip_suffix(from) {
            format!("{pfx}{to}")
        } else {
            return Ok(None);
        };
        let Some(ix) = tensors.iter().position(|t| t.name == name) else {
            return Ok(None);
        };
        devp.get(ix).map(|m| Some(m.base)).ok_or_else(|| {
            RuntimeError::Device(format!(
                "lean MoE stage-2 companion table `{name}` has no device allocation"
            ))
        })
    };
    let mut routes = Vec::with_capacity(n_seg);
    for (seg, set) in members.into_iter().enumerate() {
        let ep_members: Vec<_> = set
            .iter()
            .filter_map(|&i| {
                prog.insts
                    .get(i)
                    .and_then(|d| moe_ep_degree(d).map(|n| (d, n)))
            })
            .collect();
        if !ep_members.is_empty() {
            let (rank, n_gpu) = ep_bind.ok_or_else(|| {
                RuntimeError::Device(format!(
                    "program T={} segment {seg} declares expert parallelism without a TP binding",
                    prog.t
                ))
            })?;
            if rank >= n_gpu
                || ep_members.len() != set.len()
                || ep_members.iter().any(|(_, degree)| *degree != n_gpu)
            {
                return Err(RuntimeError::Device(format!(
                    "program T={} segment {seg} has a mixed or topology-mismatched EP boundary",
                    prog.t
                )));
            }
            if ep_members
                .iter()
                .all(|(d, _)| d.op == DevOp::MoeAlignPf as u16)
            {
                let first = ep_members[0].0;
                if first.i[0] != prog.t
                    || first.i[1] == 0
                    || first.i[2] != 16
                    || ep_members.iter().any(|(d, _)| {
                        d.t[..5] != first.t[..5]
                            || d.i[0] != first.i[0]
                            || d.i[1] != first.i[1]
                            || d.i[2] != first.i[2]
                    })
                {
                    return Err(RuntimeError::Device(format!(
                        "program T={} segment {seg} has an invalid EP align packet set",
                        prog.t
                    )));
                }
                let range = packet::moe_ep::balanced_expert_range(first.i[1], n_gpu, rank);
                let row_bytes = tensors
                    .get(first.t[2] as usize)
                    .ok_or_else(|| RuntimeError::Device("EP row-token handle is invalid".into()))?
                    .bytes;
                if !row_bytes.is_multiple_of(4) {
                    return Err(RuntimeError::Device(
                        "EP row-token tensor is misaligned".into(),
                    ));
                }
                let meta = addr(first.t[0], "meta")?;
                let meta_words = u64::from(first.i[1])
                    .checked_mul(67)
                    .and_then(|n| n.checked_add(1))
                    .ok_or_else(|| RuntimeError::Device("EP metadata size overflows".into()))?;
                let meta_bytes = meta_words.checked_mul(4).ok_or_else(|| {
                    RuntimeError::Device("EP metadata byte size overflows".into())
                })?;
                let declared_meta_bytes = tensors
                    .get(first.t[0] as usize)
                    .ok_or_else(|| RuntimeError::Device("EP metadata handle is invalid".into()))?
                    .bytes;
                if declared_meta_bytes < meta_bytes {
                    return Err(RuntimeError::Device(format!(
                        "EP metadata allocation is {declared_meta_bytes} B; {meta_bytes} B required"
                    )));
                }
                let partial = meta
                    + u64::from(first.i[1])
                        .checked_mul(3)
                        .and_then(|n| n.checked_add(1))
                        .and_then(|n| n.checked_mul(4))
                        .ok_or_else(|| {
                            RuntimeError::Device("EP partial-histogram offset overflows".into())
                        })?;
                routes.push(PrefillSegmentRoute::MoeEpAlign(MoeEpAlignRoute {
                    args: MoeEpAlignArgs {
                        routes: addr(first.t[1], "routes")?,
                        meta,
                        partial,
                        row_token: addr(first.t[2], "row_token")?,
                        row_partidx: addr(first.t[3], "row_partidx")?,
                        row_gate: addr(first.t[4], "row_gate")?,
                        tokens: first.i[0],
                        topk: first.i[2],
                        experts: first.i[1],
                        expert_begin: range.start,
                        expert_end: range.end,
                        row_capacity: u32::try_from(row_bytes / 4).map_err(|_| {
                            RuntimeError::Device("EP row capacity exceeds u32".into())
                        })?,
                        phase: 0,
                        npart: 64,
                    },
                }));
                continue;
            }
            if set.len() != 1 {
                return Err(RuntimeError::Device(format!(
                    "program T={} segment {seg} mixes multiple EP specialist packets",
                    prog.t
                )));
            }
        }
        // An f32-mix AttnRes packet is only ever emitted for the object; a segment that also
        // holds other work cannot be handed to it and must not fall back to the BF16-seam arm.
        if set.len() != 1
            && set
                .iter()
                .any(|&i| prog.insts.get(i).is_some_and(lean_attn_res_f32mix_inst64))
        {
            return Err(RuntimeError::Device(format!(
                "program T={} segment {seg} carries an f32-mix AttnRes packet in a mixed segment",
                prog.t
            )));
        }
        let encoded_xreduce_attnres = set
            .iter()
            .find_map(|&i| prog.insts.get(i).filter(|d| xreduce_attnres_encoded(d)));
        if let Some(d) = encoded_xreduce_attnres {
            if set.len() == 1 && xreduce_attnres_inst(d) {
                // Routed below after resolving its tensor addresses.
            } else {
                return Err(RuntimeError::Device(format!(
                    "program T={} segment {seg} carries an invalid or mixed fused \
                     XReduceTwoShot+AttnRes packet",
                    prog.t
                )));
            }
        }
        if set.len() == 1 {
            let i = *set.first().unwrap();
            let d = &prog.insts[i];
            if moe_ep_stage1_inst(d) {
                let (a4, a4_scale) = stage1_a4_scratch.ok_or_else(|| {
                    RuntimeError::Device(
                        "EP stage-1 requires the reusable A4 quantization scratch".into(),
                    )
                })?;
                let row_bytes = tensors
                    .get(d.t[5] as usize)
                    .ok_or_else(|| RuntimeError::Device("EP row-token handle is invalid".into()))?
                    .bytes;
                let row_capacity = u32::try_from(row_bytes / 4)
                    .map_err(|_| RuntimeError::Device("EP row capacity exceeds u32".into()))?;
                let grid = row_capacity
                    .div_ceil(64)
                    .checked_mul(d.i[0].div_ceil(128))
                    .ok_or_else(|| RuntimeError::Device("EP stage-1 grid overflows".into()))?;
                routes.push(PrefillSegmentRoute::MoeStage1A4Reuse(
                    MoeStage1A4ReuseRoute {
                        quant_args: MoeStage1A4QuantArgs {
                            out: a4,
                            out_scale: a4_scale,
                            activation: addr(d.t[1], "activation")?,
                            row_token: addr(d.t[5], "row_token")?,
                            meta: addr(d.t[4], "meta")?,
                            row_capacity,
                            experts: d.i[2],
                            hidden: d.i[1],
                            tokens: prog.t,
                        },
                        args: MoeStage1A4ReuseArgs {
                            out: addr(d.t[0], "out")?,
                            activation: a4,
                            weight_table: addr(d.t[2], "weight_table")?,
                            activation_scale: a4_scale,
                            weight_scale_table: addr(d.t[3], "weight_scale_table")?,
                            meta: addr(d.t[4], "meta")?,
                            row_partidx: addr(d.t[6], "row_partidx")?,
                            out_scale: addr(d.t[7], "out_scale")?,
                            inter: d.i[0],
                            hidden: d.i[1],
                            experts: d.i[2],
                            act: d.i[5],
                            beta: f32::from_bits(d.fj[0]),
                            linear_beta: f32::from_bits(d.fj[1]),
                            row_token: addr(d.t[5], "row_token")?,
                        },
                        quant_grid: 1024,
                        grid,
                    },
                ));
                continue;
            }
            if moe_ep_combine_inst(d) {
                let (rank, n_gpu) = ep_bind.expect("EP segment binding checked above");
                let range = packet::moe_ep::balanced_expert_range(d.i[6], n_gpu, rank);
                let grid = d.i[2]
                    .checked_mul(d.i[0].div_ceil(256))
                    .ok_or_else(|| RuntimeError::Device("EP combine grid overflows".into()))?;
                routes.push(PrefillSegmentRoute::MoeEpCombine(MoeEpCombineRoute {
                    args: MoeEpCombineArgs {
                        out: addr(d.t[0], "out")?,
                        part: addr(d.t[3], "part")?,
                        routes: addr(d.t[4], "routes")?,
                        tokens: d.i[2],
                        hidden: d.i[0],
                        topk: d.i[1],
                        expert_begin: range.start,
                        expert_end: range.end,
                    },
                    grid,
                }));
                continue;
            }
            if moe_ep_stage2_inst(d) {
                let weight_table =
                    companion(d.t[2], "expert_weight_table", "expert_weight_table_moe2")?
                        .ok_or_else(|| {
                            RuntimeError::Device(
                                "EP stage-2 requires its shuffled down-weight companion table"
                                    .into(),
                            )
                        })?;
                let weight_scale_table =
                    companion(d.t[3], "expert_scale_table", "expert_scale_table_moe2")?
                        .ok_or_else(|| {
                            RuntimeError::Device(
                                "EP stage-2 requires its shuffled down-scale companion table"
                                    .into(),
                            )
                        })?;
                let rows = tensors
                    .get(d.t[6] as usize)
                    .ok_or_else(|| RuntimeError::Device("EP row-part handle is invalid".into()))?
                    .bytes
                    / 4;
                let grid = u64::from(d.i[0].div_ceil(256))
                    .checked_mul(rows.div_ceil(64) * 2)
                    .and_then(|n| u32::try_from(n).ok())
                    .ok_or_else(|| RuntimeError::Device("EP stage-2 grid overflows".into()))?;
                routes.push(PrefillSegmentRoute::MoeEpStage2(MoeStage2Mxfp4Route {
                    args: MoeStage2Mxfp4Args {
                        part: addr(d.t[0], "part")?,
                        activation: addr(d.t[1], "activation")?,
                        weight_table,
                        activation_scale: addr(d.t[5], "activation_scale")?,
                        weight_scale_table,
                        meta: addr(d.t[4], "meta")?,
                        row_partidx: addr(d.t[6], "row_partidx")?,
                        row_gate: addr(d.t[7], "row_gate")?,
                        model_dim: d.i[0],
                        inter_dim: d.i[1],
                        experts: d.i[2],
                        reserved: 0,
                    },
                    grid,
                }));
                continue;
            }
            if xreduce_attnres_inst(d) {
                routes.push(PrefillSegmentRoute::XReduceAttnRes {
                    args: XReduceAttnResArgs {
                        reduced: addr(d.t[0], "reduced")?,
                        prefix: addr(d.t[6], "prefix")?,
                        out: addr(d.t[2], "out")?,
                        residual: if d.t[1] == packet::dev::TENSOR_NONE16 {
                            0
                        } else {
                            addr(d.t[1], "residual")?
                        },
                        ring: addr(d.t[3], "ring")?,
                        score: addr(d.t[4], "score")?,
                        gamma: addr(d.t[5], "gamma")?,
                        n: d.i[0],
                        slot_bytes: d.i[2],
                        gate_rs: d.i[3],
                        gate_ag: d.i[4],
                        row_w: d.i[5],
                        nb: d.i[6],
                        nbcap: d.i[7],
                        eps: f32::from_bits(d.fj[0]),
                        status: u64::from(d.fj[2]),
                        ..Default::default()
                    },
                    device_args: 0,
                    grid: u32::from(d.blocks),
                });
                continue;
            }
            if lean_attn_res_f32mix_inst64(d) {
                let opt = |h: u16, what: &str| -> Result<u64> {
                    if h == packet::dev::TENSOR_NONE16 {
                        Ok(0)
                    } else {
                        addr(h, what)
                    }
                };
                let res_pre = if d.i[5] == packet::dev::TENSOR_NONE_I {
                    0
                } else {
                    u16::try_from(d.i[5])
                        .ok()
                        .map(|h| addr(h, "res_pre"))
                        .transpose()?
                        .ok_or_else(|| {
                            RuntimeError::Device(format!(
                                "f32-mix AttnRes res_pre handle {} is not a tensor handle",
                                d.i[5]
                            ))
                        })?
                };
                routes.push(PrefillSegmentRoute::AttnResF32Mix {
                    args: AttnResF32MixArgs {
                        out: addr(d.t[0], "out")?,
                        prefix: addr(d.t[1], "prefix")?,
                        ring: addr(d.t[2], "ring")?,
                        score_w: addr(d.t[3], "score_w")?,
                        push_src: opt(d.t[4], "push_src")?,
                        gamma: addr(d.t[5], "gamma")?,
                        res_a: opt(d.t[6], "res_a")?,
                        res_b: opt(d.t[7], "res_b")?,
                        res_pre,
                        t: d.i[0],
                        hid: d.i[1],
                        nb: d.i[2],
                        push_row: d.i[3],
                        nbcap: d.i[4],
                        eps: f32::from_bits(d.fj[0]),
                        out_eps: f32::from_bits(d.fj[1]),
                        reserved: 0,
                    },
                    grid: attn_res_f32mix_grid(d.i[0]),
                });
                continue;
            }
            if kda_chunk_intra_cached_inst(d) {
                routes.push(PrefillSegmentRoute::KdaChunkIntraCached {
                    args: KdaChunkIntraCachedArgs {
                        aqk: addr(d.t[0], "aqk")?,
                        ainv: addr(d.t[1], "ainv")?,
                        q: addr(d.t[2], "q")?,
                        k: addr(d.t[3], "k")?,
                        g_prefix: addr(d.t[4], "g_prefix")?,
                        beta: addr(d.t[5], "beta")?,
                        t: d.i[0],
                        heads: d.i[1],
                        dim: d.i[2],
                        scale: f32::from_bits(d.fj[0]),
                    },
                    grid: u32::from(d.blocks),
                });
                continue;
            }
            if moe_combine_inst(d) {
                routes.push(PrefillSegmentRoute::MoeCombine(MoeCombineRoute {
                    args: MoeCombineArgs {
                        out: addr(d.t[0], "out")?,
                        residual: if d.t[1] == packet::dev::TENSOR_NONE16 {
                            0
                        } else {
                            addr(d.t[1], "residual")?
                        },
                        shared: if d.t[2] == packet::dev::TENSOR_NONE16 {
                            0
                        } else {
                            addr(d.t[2], "shared")?
                        },
                        part: addr(d.t[3], "part")?,
                        hidden: d.i[0],
                        topk: d.i[1],
                        tokens: d.i[2],
                        reserved: 0,
                    },
                    grid: d.i[2].min(512),
                }));
                continue;
            }
            if !moe_stage1_mxfp4_inst(d) {
                if moe_stage2_mxfp4_inst(d) {
                    let Some(c) = prog.insts.get(i + 1) else {
                        routes.push(PrefillSegmentRoute::Interpreter);
                        continue;
                    };
                    if !moe_stage2_mxfp4_pair(d, c) {
                        routes.push(PrefillSegmentRoute::Interpreter);
                        continue;
                    }
                    let Some(weight_table) =
                        companion(d.t[2], "expert_weight_table", "expert_weight_table_moe2")?
                    else {
                        routes.push(PrefillSegmentRoute::Interpreter);
                        continue;
                    };
                    let Some(weight_scale_table) =
                        companion(d.t[3], "expert_scale_table", "expert_scale_table_moe2")?
                    else {
                        routes.push(PrefillSegmentRoute::Interpreter);
                        continue;
                    };
                    let half_tiles = c.i[2]
                        .checked_mul(c.i[1])
                        .and_then(|rows| rows.div_ceil(64).checked_add(d.i[2]))
                        .and_then(|tiles| tiles.checked_mul(2));
                    let grid = d.i[0].div_ceil(256).checked_mul(half_tiles.unwrap_or(0));
                    let Some(grid) = grid.filter(|&grid| grid != 0) else {
                        return Err(RuntimeError::Device(format!(
                            "lean MoE stage-2 segment {seg} launch grid overflows"
                        )));
                    };
                    routes.push(PrefillSegmentRoute::MoeStage2Mxfp4(MoeStage2Mxfp4Route {
                        args: MoeStage2Mxfp4Args {
                            part: addr(d.t[0], "part")?,
                            activation: addr(d.t[1], "activation")?,
                            weight_table,
                            activation_scale: addr(d.t[5], "activation_scale")?,
                            weight_scale_table,
                            meta: addr(d.t[4], "meta")?,
                            row_partidx: addr(d.t[6], "row_partidx")?,
                            row_gate: addr(d.t[7], "row_gate")?,
                            model_dim: d.i[0],
                            inter_dim: d.i[1],
                            experts: d.i[2],
                            reserved: 0,
                        },
                        grid,
                    }));
                    continue;
                }
                routes.push(PrefillSegmentRoute::Interpreter);
                continue;
            }
            let Some(align) = prog.insts.iter().find(|a| {
                a.op == DevOp::MoeAlignPf as u16
                    && a.t[0] == d.t[4]
                    && a.i[0] == prog.t
                    && a.i[1] == d.i[2]
                    && (a.i[2] == 16
                        || (d.i[0] == 256
                            && d.i[1] == 6144
                            // (257, 9): the shared-expert fold's extra expert and slot.
                            && matches!((d.i[2], a.i[2]), (256, 8) | (257, 9))))
            }) else {
                routes.push(PrefillSegmentRoute::Interpreter);
                continue;
            };
            if d.blocks == 0 {
                return Err(RuntimeError::Device(format!(
                    "segment {seg} has a zero-grid MoE stage-1 packet"
                )));
            }
            if moe_stage1_a4_reuse_inst(d, a4_gather)
                && crate::config::RuntimeConfig::get().amd.moe_stage1_a4_reuse
            {
                if let Some((a4, a4_scale)) = stage1_a4_scratch {
                    let row_bytes = tensors
                        .get(d.t[5] as usize)
                        .ok_or_else(|| {
                            RuntimeError::Device(
                                "lean MoE stage-1 row-token handle is invalid".into(),
                            )
                        })?
                        .bytes;
                    if !row_bytes.is_multiple_of(4) {
                        return Err(RuntimeError::Device(
                            "lean MoE stage-1 row-token bytes are not u32-aligned".into(),
                        ));
                    }
                    let row_capacity = u32::try_from(row_bytes / 4).map_err(|_| {
                        RuntimeError::Device("lean MoE stage-1 row capacity exceeds u32".into())
                    })?;
                    let weight_table = addr(d.t[2], "expert_weight_table")?;
                    let weight_scale_table = addr(d.t[3], "expert_scale_table")?;
                    let grid = row_capacity
                        .div_ceil(64)
                        .checked_mul(d.i[0].div_ceil(128))
                        .ok_or_else(|| {
                            RuntimeError::Device("lean MoE stage-1 A4 reuse grid overflows".into())
                        })?;
                    routes.push(PrefillSegmentRoute::MoeStage1A4Reuse(
                        MoeStage1A4ReuseRoute {
                            quant_args: MoeStage1A4QuantArgs {
                                out: a4,
                                out_scale: a4_scale,
                                activation: addr(d.t[1], "activation")?,
                                row_token: addr(d.t[5], "row_token")?,
                                meta: addr(d.t[4], "meta")?,
                                row_capacity,
                                experts: d.i[2],
                                hidden: d.i[1],
                                tokens: prog.t,
                            },
                            args: MoeStage1A4ReuseArgs {
                                out: addr(d.t[0], "out")?,
                                activation: a4,
                                weight_table,
                                activation_scale: a4_scale,
                                weight_scale_table,
                                meta: addr(d.t[4], "meta")?,
                                row_partidx: addr(d.t[6], "row_partidx")?,
                                out_scale: addr(d.t[7], "out_scale")?,
                                inter: d.i[0],
                                hidden: d.i[1],
                                experts: d.i[2],
                                act: d.i[5],
                                beta: f32::from_bits(d.fj[0]),
                                linear_beta: f32::from_bits(d.fj[1]),
                                row_token: addr(d.t[5], "row_token")?,
                            },
                            quant_grid: 1024,
                            grid,
                        },
                    ));
                    continue;
                }
            }
            routes.push(PrefillSegmentRoute::MoeStage1Mxfp4(MoeStage1Mxfp4Route {
                args: MoeStage1Mxfp4Args {
                    out: addr(d.t[0], "out")?,
                    activation: addr(d.t[1], "activation")?,
                    weight_table: addr(d.t[2], "weight_table")?,
                    weight_scale_table: addr(d.t[3], "weight_scale_table")?,
                    meta: addr(d.t[4], "meta")?,
                    row_token: addr(d.t[5], "row_token")?,
                    row_partidx: addr(d.t[6], "row_partidx")?,
                    out_scale: addr(d.t[7], "out_scale")?,
                    inter_dim: d.i[0],
                    model_dim: d.i[1],
                    experts: d.i[2],
                    act: d.i[5],
                    beta: f32::from_bits(d.fj[0]),
                    linear_beta: f32::from_bits(d.fj[1]),
                    reserved: 0,
                    reserved2: 0,
                },
                grid: u32::from(d.blocks),
            }));
            continue;
        }
        routes.push(PrefillSegmentRoute::Interpreter);
    }
    Ok(routes)
}

#[cfg(test)]
pub(super) fn moe_mxfp4_routes(
    prog: &DevProg,
    tensors: &[crate::asset::devblob::DevTensor],
    devp: &[DeviceMem],
) -> Result<Vec<PrefillSegmentRoute>> {
    moe_mxfp4_routes_with_scratch(prog, tensors, devp, None, None, false)
}

#[derive(Clone, Copy, Debug)]
pub(super) enum DecodeSegmentRoute {
    Interpreter,
    MlaAttention,
    KdaDecodeFused(KdaDecodeFusedArgs),
    KdaDecodeWide(KdaDecodeWideArgs),
    HcMix(HcMixArgs),
    HcAiter(HcAiterRoute),
    Router(RouterDecodeArgs),
    MoeW8a8Dec {
        glu: MoeFp8GluArgs,
        down: MoeFp8DownArgs,
        grid_glu: u32,
        grid_down: u32,
    },
    MoeW8a8DecPair {
        args: MoeW8a8DecPairArgs,
        grid: u32,
    },
    MoeAiter(amd_moe_aiter::Route),
    GemmLt(amd_gemm_lt::Route),
    XrNative(packet::dev::DevInst64),
    /// `PLOW_AMD_LT_FUSE`: native decode GEMMs of one input, as `glm_inproj_gfx950.elf`'s pair.
    LtFused(LtFusedRoute),
    /// A segment whose work an earlier `LtFused` already did.
    Skip,
    /// `PLOW_AMD_DENSE_NATIVE`: a dense FFN layer as `glm_inproj_gfx950.elf`'s FP8 passes plus
    /// the native collective.
    DenseNative(DenseRoute),
    RouterNative {
        gemm: packet::dev::DevInst64,
        topk: packet::dev::DevInst64,
    },
    SparseMlaDecode(amd_sparse_mla::DecodeRoute),
    MlaBf16(amd_mla_bf16::Route),
    IndexFp8(amd_index_fp8::Route),
    GroupedMoeMxfp4 {
        glu: GroupedMoeGluArgs,
        down: GroupedMoeDownArgs,
        grid: u32,
    },
}

/// Every decode upload is `batch` positions and kv lengths wide; a shorter slice would upload
/// stale staging bytes as the missing rows' positions.
pub(super) fn check_decode_rows(batch: usize, pos: &[u32], kvlen: &[u32]) -> Result<()> {
    if pos.len() != batch || kvlen.len() != batch {
        return Err(RuntimeError::Device(format!(
            "decode wants {batch} positions and {batch} kvlens, got {} and {}",
            pos.len(),
            kvlen.len()
        )));
    }
    Ok(())
}

pub(super) fn requires_segmented_decode(routes: &[DecodeSegmentRoute]) -> bool {
    routes
        .iter()
        .any(|route| !matches!(route, DecodeSegmentRoute::Interpreter))
}

pub(super) fn decode_segment_routes(
    prog: &DevProg,
    tensors: &[crate::asset::devblob::DevTensor],
    init: &[u8],
    devp: &[DeviceMem],
    moe_dec_pair_ctr: u64,
) -> Result<Vec<DecodeSegmentRoute>> {
    let kinds = decode_segment_kinds(prog)?;
    let aiter = amd_moe_aiter::routes(prog, tensors, kinds.len())?;
    let gemm_lt = amd_gemm_lt::routes(prog, tensors, kinds.len())?;
    let sparse_mla = amd_sparse_mla::decode_routes(prog, tensors, kinds.len())?;
    let index_fp8 = amd_index_fp8::routes(prog, tensors, devp, kinds.len())?;
    let mut routes = Vec::with_capacity(kinds.len());
    for (seg, kind) in kinds.into_iter().enumerate() {
        let inst_ix = match kind {
            DecodeSegmentKind::IndexFp8 => {
                routes.push(DecodeSegmentRoute::IndexFp8(index_fp8[seg].ok_or_else(
                    || {
                        RuntimeError::Device(
                            "native FP8 indexer segment has no validated route".into(),
                        )
                    },
                )?));
                continue;
            }
            DecodeSegmentKind::MlaBf16 => {
                routes.push(DecodeSegmentRoute::MlaBf16(
                    amd_mla_bf16::route(prog, tensors, seg)?.ok_or_else(|| {
                        RuntimeError::Device("BF16 MLA segment has no validated route".into())
                    })?,
                ));
                continue;
            }
            DecodeSegmentKind::Interpreter => {
                routes.push(DecodeSegmentRoute::Interpreter);
                continue;
            }
            DecodeSegmentKind::XrNative(ix) => {
                routes.push(DecodeSegmentRoute::XrNative(prog.insts[ix]));
                continue;
            }
            DecodeSegmentKind::DenseNative { glu, combine, xr } => {
                routes.push(dense_native_route(prog, tensors, devp, glu, combine, xr)?);
                continue;
            }
            DecodeSegmentKind::RouterNative { gemm, topk } => {
                routes.push(DecodeSegmentRoute::RouterNative {
                    gemm: prog.insts[gemm],
                    topk: prog.insts[topk],
                });
                continue;
            }
            DecodeSegmentKind::MlaAttention => {
                routes.push(DecodeSegmentRoute::MlaAttention);
                continue;
            }
            DecodeSegmentKind::MoeAiter => {
                routes.push(DecodeSegmentRoute::MoeAiter(aiter[seg].ok_or_else(
                    || RuntimeError::Device("native MoE segment has no validated route".into()),
                )?));
                continue;
            }
            DecodeSegmentKind::GemmLt => {
                routes.push(DecodeSegmentRoute::GemmLt(gemm_lt[seg].ok_or_else(
                    || RuntimeError::Device("native GEMM segment has no validated route".into()),
                )?));
                continue;
            }
            DecodeSegmentKind::SparseMlaDecode(_) => {
                routes.push(DecodeSegmentRoute::SparseMlaDecode(
                    sparse_mla[seg].ok_or_else(|| {
                        RuntimeError::Device(
                            "native sparse MLA decode segment has no validated route".into(),
                        )
                    })?,
                ));
                continue;
            }
            DecodeSegmentKind::KdaDecodeFused(inst_ix) => inst_ix,
            DecodeSegmentKind::HcMix(ix) if hc_aiter_raw(&prog.insts[ix]) => {
                routes.push(DecodeSegmentRoute::HcAiter(hc_aiter_args(
                    &prog.insts[ix],
                    tensors,
                    init,
                    devp,
                )?));
                continue;
            }
            DecodeSegmentKind::Router(ix) => {
                routes.push(DecodeSegmentRoute::Router(router_args(
                    &prog.insts[ix],
                    devp,
                )?));
                continue;
            }
            DecodeSegmentKind::HcMix(ix) => {
                routes.push(DecodeSegmentRoute::HcMix(hc_mix_args(
                    &prog.insts[ix],
                    tensors,
                    init,
                    devp,
                )?));
                continue;
            }
            DecodeSegmentKind::MoeW8a8Dec { glu, down } => {
                routes.push(moe_w8a8_dec_route(
                    &prog.insts[glu],
                    &prog.insts[down],
                    devp,
                    moe_dec_pair_ctr,
                )?);
                continue;
            }
            DecodeSegmentKind::GroupedMoeMxfp4 { glu, down } => {
                let g = &prog.insts[glu];
                let d = &prog.insts[down];
                if g.i[0] == 0
                    || g.i[1] == 0
                    || g.i[2] == 0
                    || g.i[3] == 0
                    || g.i[6] != 2
                    || d.i[6] != 2
                    || d.i[0] != g.i[0]
                    || d.i[1] != g.i[2]
                    || d.i[2] != g.i[1]
                    || d.i[3] != g.i[3]
                    || d.t[1] != g.t[0]
                    || d.t[2] != g.t[2]
                    || d.blocks == 0
                    || g.blocks == 0
                {
                    return Err(RuntimeError::Device(format!(
                        "grouped MoE instructions {glu}/{down} have unsupported or inconsistent MXFP4 geometry"
                    )));
                }
                let addr = |h: u16, what: &str| -> Result<u64> {
                    devp.get(h as usize).map(|m| m.base).ok_or_else(|| {
                        RuntimeError::Device(format!(
                            "grouped MoE operand `{what}` handle {h} is outside {} tensors",
                            devp.len()
                        ))
                    })
                };
                routes.push(DecodeSegmentRoute::GroupedMoeMxfp4 {
                    glu: GroupedMoeGluArgs {
                        fu: addr(g.t[0], "fu")?,
                        x: addr(g.t[1], "x")?,
                        table: addr(g.t[2], "table")?,
                        weights: addr(g.t[3], "weights")?,
                        scales: addr(g.t[4], "scales")?,
                        topk: g.i[0],
                        intermediate: g.i[1],
                        hidden: g.i[2],
                        experts: g.i[3],
                        act: g.i[5],
                        enc: g.i[6],
                        beta: f32::from_bits(g.fj[0]),
                        linear_beta: f32::from_bits(g.fj[1]),
                    },
                    down: GroupedMoeDownArgs {
                        partial: addr(d.t[0], "partial")?,
                        fu: addr(d.t[1], "fu")?,
                        table: addr(d.t[2], "table")?,
                        weights: addr(d.t[3], "weights")?,
                        scales: addr(d.t[4], "scales")?,
                        topk: d.i[0],
                        hidden: d.i[1],
                        intermediate: d.i[2],
                        experts: d.i[3],
                        enc: d.i[6],
                        reserved: 0,
                    },
                    grid: u32::from(g.blocks).saturating_mul(3),
                });
                continue;
            }
        };
        let d = &prog.insts[inst_ix];
        let (rows, heads, dim, bv, conv_w, flags, gate_mode, version) = (
            d.i[0], d.i[1], d.i[2], d.i[3], d.i[4], d.i[5], d.i[6], d.i[7],
        );
        let lower_bound = f32::from_bits(d.fj[1]);
        let scale = f32::from_bits(d.fj[0]);
        let norm_eps = f32::from_bits(d.fj[2]);
        if version == 3 {
            routes.push(DecodeSegmentRoute::KdaDecodeWide(kda_decode_wide_args(
                inst_ix, d, tensors, init, devp,
            )?));
            continue;
        }
        if !matches!(rows, 1 | 8)
            || heads == 0
            || dim != 128
            || bv != 8
            || conv_w != 4
            || flags & 1 == 0
            || flags & !3 != 0
            || (rows > 1 && flags & 2 == 0)
            || gate_mode != 1
            || version != 2
            || d.blocks as u32 != rows.saturating_mul(heads)
            || !lower_bound.is_finite()
            || !scale.is_finite()
            || scale <= 0.0
            || !norm_eps.is_finite()
            || norm_eps <= 0.0
        {
            return Err(RuntimeError::Device(format!(
                "KdaDecodeFused instruction {inst_ix} has unsupported ABI/geometry:                  rows={rows} H={heads} D={dim} BV={bv} W={conv_w} blocks={} flags={flags:#x}                  gate={gate_mode} version={version} lower={lower_bound} scale={scale} eps={norm_eps}",
                d.blocks
            )));
        }
        let desc_h = d.t[7] as usize;
        let desc = tensors.get(desc_h).ok_or_else(|| {
            RuntimeError::Device(format!(
                "KdaDecodeFused descriptor handle {desc_h} is outside {} tensors",
                tensors.len()
            ))
        })?;
        if desc.bytes != 44 {
            return Err(RuntimeError::Device(format!(
                "KdaDecodeFused descriptor `{}` is {} bytes, expected 44",
                desc.name, desc.bytes
            )));
        }
        let range = desc.init.clone().ok_or_else(|| {
            RuntimeError::Device(format!(
                "KdaDecodeFused descriptor `{}` has no initialized handle table",
                desc.name
            ))
        })?;
        let bytes = init.get(range).ok_or_else(|| {
            RuntimeError::Device(format!(
                "KdaDecodeFused descriptor `{}` init range is invalid",
                desc.name
            ))
        })?;
        if bytes.len() != 44 {
            return Err(RuntimeError::Device(format!(
                "KdaDecodeFused descriptor `{}` init is {} bytes, expected 44",
                desc.name,
                bytes.len()
            )));
        }
        let mut handles = [0u32; 11];
        for (slot, word) in handles.iter_mut().zip(bytes.chunks_exact(4)) {
            *slot = u32::from_le_bytes(word.try_into().expect("4"));
        }
        let addr = |h: u32, what: &str, optional: bool| -> Result<u64> {
            if h == packet::dev::TENSOR_NONE_I {
                return if optional {
                    Ok(0)
                } else {
                    Err(RuntimeError::Device(format!(
                        "KdaDecodeFused required operand `{what}` is absent"
                    )))
                };
            }
            devp.get(h as usize).map(|m| m.base).ok_or_else(|| {
                RuntimeError::Device(format!(
                    "KdaDecodeFused operand `{what}` handle {h} is outside {} tensors",
                    devp.len()
                ))
            })
        };
        let direct = |slot: usize, what: &str| addr(d.t[slot] as u32, what, false);
        let a = KdaDecodeFusedArgs {
            y: direct(0, "y")?,
            q_raw: direct(1, "q_raw")?,
            k_raw: direct(2, "k_raw")?,
            v_raw: direct(3, "v_raw")?,
            wq: addr(handles[0], "wq", false)?,
            wk: addr(handles[1], "wk", false)?,
            wv: addr(handles[2], "wv", false)?,
            csq: addr(handles[3], "csq", false)?,
            csk: addr(handles[4], "csk", false)?,
            csv: addr(handles[5], "csv", false)?,
            forget_raw: direct(4, "forget_raw")?,
            beta_raw: direct(5, "beta_raw")?,
            output_gate_raw: addr(handles[9], "output_gate_raw", false)?,
            a_log: addr(handles[6], "A_log", false)?,
            dt_bias: addr(handles[7], "dt_bias", false)?,
            state: direct(6, "state")?,
            norm_w: addr(handles[8], "norm_w", false)?,
            parked: addr(handles[10], "parked", true)?,
            rows,
            heads,
            dim,
            bv,
            conv_w,
            flags,
            gate_mode,
            lower_bound,
            scale,
            norm_eps,
        };
        routes.push(DecodeSegmentRoute::KdaDecodeFused(a));
    }
    if crate::config::RuntimeConfig::get().amd.lt_fuse {
        fuse_lt_runs(&mut routes);
    }
    Ok(routes)
}

/// `PLOW_AMD_DENSE_NATIVE` operands: `[gate, up, down]` block-FP8 weights and scale grids.
#[derive(Clone, Copy, Debug)]
pub(crate) struct DenseRoute {
    pub(super) x: u16,
    pub(super) out: u16,
    pub(super) m: u32,
    pub(super) h: u32,
    pub(super) inter: u32,
    pub(super) w: [u64; 3],
    pub(super) s: [u64; 3],
    pub(super) act: u32,
    pub(super) limit: f32,
    pub(super) xr: packet::dev::DevInst64,
}

/// Offset of the dense FFN's bf16 intermediate in the `PLOW_AMD_LT_FUSE` scratch, past the
/// largest partial set either pass writes.
pub(super) const DENSE_H_OFFSET: u64 = 24 << 20;

pub(super) fn dense_native_route(
    prog: &DevProg,
    tensors: &[crate::asset::devblob::DevTensor],
    devp: &[DeviceMem],
    glu: usize,
    combine: usize,
    xr: usize,
) -> Result<DecodeSegmentRoute> {
    let (g, cb, x) = (&prog.insts[glu], &prog.insts[combine], &prog.insts[xr]);
    let err =
        |m: String| RuntimeError::Device(format!("PLOW_AMD_DENSE_NATIVE instruction {glu}: {m}"));
    let (m, inter, h) = (prog.t, g.i[0], g.i[1]);
    let pfx = tensors
        .get(usize::from(g.t[2]))
        .and_then(|t| t.name.strip_suffix("dense_weight_table"))
        .ok_or_else(|| err("GLU weight operand is not a dense weight table".into()))?;
    let base = |name: String, bytes: u64| -> Result<u64> {
        let k = tensors
            .iter()
            .position(|t| t.name == name)
            .ok_or_else(|| err(format!("no tensor {name}")))?;
        if tensors[k].bytes != bytes || devp.get(k).is_none_or(|d| d.base == 0) {
            return Err(err(format!(
                "{name} is {} B (want {bytes}) or unbound",
                tensors[k].bytes
            )));
        }
        Ok(devp[k].base)
    };
    let (ih, sg) = (
        u64::from(inter) * u64::from(h),
        u64::from(inter / 128) * u64::from(h / 128) * 4,
    );
    let mut w = [0u64; 3];
    let mut sc = [0u64; 3];
    for (j, proj) in ["gate_proj", "up_proj", "down_proj"].iter().enumerate() {
        w[j] = base(format!("{pfx}{proj}.weight"), ih)?;
        sc[j] = base(format!("{pfx}{proj}.weight_scale_inv"), sg)?;
    }
    // The combine's output is this rank's collective slot (the interpreter segment runs the
    // same pair back to back), so the native collective reduces exactly what it wrote.
    let partial = |splits: u32, cols: u32| u64::from(splits * m * cols) * 4;
    if inter % 16 != 0
        || partial(h / LT_FUSE_KS, 2 * inter) > DENSE_H_OFFSET
        || partial(inter / LT_FUSE_KS, h) > DENSE_H_OFFSET
        || DENSE_H_OFFSET + u64::from(m * inter) * 2 > LT_FUSE_SCRATCH
    {
        return Err(err(format!(
            "shape m={m} I={inter} H={h} exceeds the scratch"
        )));
    }
    Ok(DecodeSegmentRoute::DenseNative(DenseRoute {
        x: g.t[1],
        out: cb.t[0],
        m,
        h,
        inter,
        w,
        s: sc,
        act: g.i[5],
        limit: f32::from_bits(g.fj[1]),
        xr: *x,
    }))
}

/// `PLOW_AMD_LT_FUSE` operands: `parts` share the input `x` ([m, k] bf16).
#[derive(Clone, Copy, Debug)]
pub(crate) struct LtFusedRoute {
    pub(super) x: u16,
    pub(super) m: u32,
    pub(super) k: u32,
    pub(super) n_parts: u32,
    /// (weight, output, columns) per part.
    pub(super) parts: [(u16, u16, u32); LT_FUSE_PARTS],
}

pub(super) const LT_FUSE_KS: u32 = 512;
pub(super) const LT_FUSE_WAVES: u32 = 8;
/// `glm_inproj.hip` INPROJ_PARTS: its kernargs must fit the 512-byte kernarg ring slot.
pub(super) const LT_FUSE_PARTS: usize = 6;
pub(super) const LT_FUSE_SCRATCH: u64 = 32 << 20;

pub(super) fn lt_fuse_blocks(r: &LtFusedRoute) -> u32 {
    r.parts[..r.n_parts as usize]
        .iter()
        .map(|p| p.2.div_ceil(16))
        .sum()
}

/// Group each run of adjacent native decode GEMMs that read the same `[m, k]` input into one
/// fused launch at the run's first segment. A GEMM between members may stay where it is when
/// moving the members ahead of it changes nothing it reads or writes.
pub(super) fn fuse_lt_runs(routes: &mut [DecodeSegmentRoute]) {
    let lt = |r: &DecodeSegmentRoute| match r {
        DecodeSegmentRoute::GemmLt(g) => Some(*g.inst()),
        _ => None,
    };
    let mut i = 0;
    while i < routes.len() {
        let Some(head) = lt(&routes[i]) else {
            i += 1;
            continue;
        };
        let (x, m, k) = (head.t[1], head.i[0], head.i[2]);
        let ok_shape = |d: &packet::dev::DevInst64| {
            d.t[1] == x && d.i[0] == m && d.i[2] == k && m <= 128 && k % LT_FUSE_KS == 0
        };
        if !ok_shape(&head) {
            i += 1;
            continue;
        }
        let mut members = vec![i];
        let mut others: Vec<usize> = Vec::new();
        let mut j = i + 1;
        while j < routes.len() && members.len() < LT_FUSE_PARTS {
            let Some(d) = lt(&routes[j]) else { break };
            let clash_with_others = others.iter().any(|&o| {
                let od = lt(&routes[o]).unwrap();
                // Hoisting `d` ahead of `od`: `d` must not write what `od` reads or writes.
                od.t[1] == d.t[0] || od.t[2] == d.t[0] || od.t[0] == d.t[0] || od.t[0] == x
            });
            let clash_with_members = members
                .iter()
                .any(|&o| lt(&routes[o]).unwrap().t[0] == d.t[0]);
            if ok_shape(&d) && !clash_with_others && !clash_with_members && d.t[0] != x {
                members.push(j);
            } else {
                others.push(j);
            }
            j += 1;
        }
        let blocks: u32 = members
            .iter()
            .map(|&o| lt(&routes[o]).unwrap().i[1].div_ceil(16))
            .sum();
        let scratch = u64::from(k / LT_FUSE_KS) * u64::from(m) * u64::from(blocks) * 16 * 4;
        if members.len() >= 2 && scratch <= LT_FUSE_SCRATCH {
            let mut parts = [(0u16, 0u16, 0u32); LT_FUSE_PARTS];
            for (slot, &o) in parts.iter_mut().zip(&members) {
                let d = lt(&routes[o]).unwrap();
                *slot = (d.t[2], d.t[0], d.i[1]);
            }
            let fused = LtFusedRoute {
                x,
                m,
                k,
                n_parts: members.len() as u32,
                parts,
            };
            for &o in &members[1..] {
                routes[o] = DecodeSegmentRoute::Skip;
            }
            routes[i] = DecodeSegmentRoute::LtFused(fused);
        }
        i = j.max(i + 1);
    }
}

/// Op 125 descriptor version 3: the batched-rung chain (`kda_decode_wide.hip`, grid rows*heads).
pub(super) fn kda_decode_wide_args(
    inst_ix: usize,
    d: &DevInst64,
    tensors: &[crate::asset::devblob::DevTensor],
    init: &[u8],
    devp: &[DeviceMem],
) -> Result<KdaDecodeWideArgs> {
    let (rows, heads, dim, bv, conv_w, flags, gate_mode) =
        (d.i[0], d.i[1], d.i[2], d.i[3], d.i[4], d.i[5], d.i[6]);
    let lower_bound = f32::from_bits(d.fj[1]);
    let scale = f32::from_bits(d.fj[0]);
    let norm_eps = f32::from_bits(d.fj[2]);
    if rows < 2
        || heads == 0
        || dim != 128
        || bv == 0
        || !(1..=8).contains(&conv_w)
        || flags != 3
        || rows.checked_mul(heads).is_none()
        || heads
            .checked_mul(dim)
            .and_then(|p| p.checked_mul(dim))
            .is_none()
        || gate_mode > 1
        || !lower_bound.is_finite()
        || !scale.is_finite()
        || !norm_eps.is_finite()
    {
        return Err(RuntimeError::Device(format!(
            "KdaDecodeFused v3 instruction {inst_ix} has unsupported geometry: rows={rows} H={heads} \
             D={dim} BV={bv} W={conv_w} flags={flags:#x} gate={gate_mode}"
        )));
    }
    const WORDS: usize = 15;
    let desc_h = d.t[7] as usize;
    let desc = tensors.get(desc_h).ok_or_else(|| {
        RuntimeError::Device(format!(
            "KdaDecodeFused v3 descriptor handle {desc_h} is outside {} tensors",
            tensors.len()
        ))
    })?;
    let bytes = desc
        .init
        .clone()
        .and_then(|range| init.get(range))
        .filter(|b| desc.bytes as usize == WORDS * 4 && b.len() == WORDS * 4)
        .ok_or_else(|| {
            RuntimeError::Device(format!(
                "KdaDecodeFused v3 descriptor `{}` is not an initialized {}-byte handle table",
                desc.name,
                WORDS * 4
            ))
        })?;
    let mut h = [0u32; WORDS];
    for (slot, word) in h.iter_mut().zip(bytes.chunks_exact(4)) {
        *slot = u32::from_le_bytes(word.try_into().expect("4"));
    }
    let addr = |h: u32, what: &str, optional: bool| -> Result<u64> {
        if h == packet::dev::TENSOR_NONE_I {
            return if optional {
                Ok(0)
            } else {
                Err(RuntimeError::Device(format!(
                    "KdaDecodeFused v3 required operand `{what}` is absent"
                )))
            };
        }
        devp.get(h as usize).map(|m| m.base).ok_or_else(|| {
            RuntimeError::Device(format!(
                "KdaDecodeFused v3 operand `{what}` handle {h} is outside {} tensors",
                devp.len()
            ))
        })
    };
    let direct = |slot: usize, what: &str| addr(d.t[slot] as u32, what, false);
    Ok(KdaDecodeWideArgs {
        base: KdaDecodeFusedArgs {
            y: direct(0, "y")?,
            q_raw: direct(1, "q_raw")?,
            k_raw: direct(2, "k_raw")?,
            v_raw: direct(3, "v_raw")?,
            wq: addr(h[0], "wq", false)?,
            wk: addr(h[1], "wk", false)?,
            wv: addr(h[2], "wv", false)?,
            csq: addr(h[3], "csq", false)?,
            csk: addr(h[4], "csk", false)?,
            csv: addr(h[5], "csv", false)?,
            forget_raw: direct(4, "forget_raw")?,
            beta_raw: direct(5, "beta_raw")?,
            output_gate_raw: addr(h[9], "output_gate_raw", false)?,
            a_log: addr(h[6], "A_log", false)?,
            dt_bias: addr(h[7], "dt_bias", false)?,
            state: direct(6, "state")?,
            norm_w: addr(h[8], "norm_w", false)?,
            parked: addr(h[10], "parked", true)?,
            rows,
            heads,
            dim,
            bv,
            conv_w,
            flags,
            gate_mode,
            lower_bound,
            scale,
            norm_eps,
        },
        mix_q: addr(h[11], "mix_q", false)?,
        mix_k: addr(h[12], "mix_k", false)?,
        mix_v: addr(h[13], "mix_v", false)?,
        o: addr(h[14], "o", false)?,
    })
}

/// Sanity bound on `seg`, so a corrupt stream cannot make the host allocate
/// unboundedly. Was 512 — the width of the reference driver's `seg_class[512]`.
///
/// Raised to the full `u16` range because `PLOW_SEG_PER_OP` (see
/// `packet::devbuild::Builder::finish`) emits one segment per op to measure
/// host-side AQL chaining against the counter protocol, and K3's decode program
/// alone is 2459 ops. `seg` is a `u16` in `StreamEnt`, so 65536 is the real
/// representable ceiling and anything under it is arbitrary; the allocations
/// keyed off `n_seg` are `[n_cu][n_seg+1]` window bounds and `[n_seg]` wave
/// classes, i.e. bounded and linear.
pub(super) const MAX_SEG: u32 = u16::MAX as u32 + 1;

/// Per-segment wave class, derived from the stream.
///
/// A segment is class 4 (the flash interpreter, 256 threads) iff ANY stream
/// entry in it points at a flash-prefill instruction; everything else is class
/// 8. The fp8 twin is included here and is NOT in the reference — omitting it
/// silently ran fp8-KV flash segments on the 8-wave object.
///
/// Under `PLOW_MLA_PF_V2=1`, the bf16 and fp8-KV MLA prefill ops (51 and 110) are class 4 too — but only in
/// programs whose bucket is big enough to fill the machine at the V2 kernel's BQ=64 work
/// decomposition (`t >= 2048`: 256+ items over 304 CUs). Smaller buckets keep the 8-wave
/// kernel, whose BQ=32 fills at half the tokens.
pub fn derive_segments(prog: &DevProg) -> Result<Vec<u8>> {
    derive_segments_for(prog, mla_pf_v2_enabled())
}

pub(super) fn derive_segments_for(prog: &DevProg, v2: bool) -> Result<Vec<u8>> {
    let mut n_seg: u32 = 1;
    for e in &prog.stream {
        let s = e.seg as u32 + 1;
        if s > n_seg {
            n_seg = s;
        }
    }
    if n_seg > MAX_SEG {
        return Err(RuntimeError::Device(format!(
            "program declares {n_seg} segments (max {MAX_SEG}) — corrupt stream?"
        )));
    }
    let mut class = vec![8u8; n_seg as usize];
    // MLA-V2 routing needs PURE segments: the flash object's dispatch skips every op it does
    // not carry, so a segment is only sent there if EVERY entry in it is FlashMlaPrefill —
    // which is exactly what an emit under PLOW_MLA_PF_V2=1 produces. A blob emitted without
    // the split fails the purity test and stays whole on the 8-wave object; a split blob run
    // without the env falls to the t/env guard and likewise runs 8-wave. Either mismatch
    // degrades, never corrupts.
    let mut mla_pure = vec![v2; n_seg as usize];
    let mut needs_v2: Vec<(usize, u32)> = Vec::new();
    let mut mla_any = vec![false; n_seg as usize];
    let mut mla_nope = vec![false; n_seg as usize];
    let mut xr_wave_any = vec![false; n_seg as usize];
    let mut xr_wave_pure = vec![true; n_seg as usize];
    let mut kda_wave_any = vec![false; n_seg as usize];
    let mut kda_wave_pure = vec![true; n_seg as usize];
    let mut kda_carry_pure = vec![true; n_seg as usize];
    let mut kda_wu_pure = vec![true; n_seg as usize];
    for e in &prog.stream {
        let op = prog
            .insts
            .get(e.inst as usize)
            .ok_or_else(|| {
                RuntimeError::Device(format!(
                    "stream entry references instruction {} of {}",
                    e.inst,
                    prog.insts.len()
                ))
            })?
            .op;
        let seg = e.seg as usize;
        let xr_marked = e.flags & packet::dev::SE_XR_WAVE_RS != 0;
        xr_wave_any[seg] |= xr_marked;
        xr_wave_pure[seg] &= xr_marked && op == DevOp::XReduceTwoShot as u16;
        let kda_wave_marked = e.flags & packet::dev::SE_KDA_INTRA_WAVE_ITEMS != 0;
        kda_wave_any[seg] |= kda_wave_marked;
        kda_wave_pure[seg] &= kda_wave_marked && op == DevOp::KdaChunkIntra as u16;
        kda_carry_pure[seg] &= kda_wave_marked && op == DevOp::KdaChunkCarry as u16;
        kda_wu_pure[seg] &= kda_wave_marked && op == DevOp::KdaChunkWu as u16;
        if op == DevOp::FlashPrefill as u16 || op == DevOp::FlashPrefillFp8 as u16 {
            class[e.seg as usize] = 4;
        } else if op == DevOp::FlashMlaPrefill as u16 || op == DevOp::FlashMlaPrefillFp8 as u16 {
            // A dense causal KV-split packet (i6 = ns, no union table in t7) writes ns
            // partials per (token, head) and the merge reads ns of them. The 8-wave
            // fallback kernel writes the nsplit=1 layout — so the env/routing mismatches
            // that DEGRADE for plain V2 blobs must REFUSE here instead of corrupting.
            let d = &prog.insts[e.inst as usize];
            let small_split = op == DevOp::FlashMlaPrefillFp8 as u16 && d.fj[2] != 0;
            // The expanded (MHA) form (i6 bit 9) exists only in the flash object: every rung.
            let mha = op == DevOp::FlashMlaPrefill as u16 && (d.i[6] >> 9) & 1 == 1;
            let dsa = op == DevOp::FlashMlaPrefill as u16 && d.t[7] != packet::dev::TENSOR_NONE16;
            let split = (op == DevOp::FlashMlaPrefill as u16
                || op == DevOp::FlashMlaPrefillFp8 as u16)
                && ((d.i[7] >> 8) & 0xff > 1
                    || (d.t[7] == packet::dev::TENSOR_NONE16 && d.i[6] > 1));
            mla_pure[seg] &= prog.t >= 2048 || small_split || mha || dsa || split;
            mla_nope[seg] |= d.i[3] & 0x8000_0000 != 0;
            // DEFERRED to after the class pass, and that is the whole point. This used to
            // refuse on `!v2` -- the ENV -- which misses the case that actually corrupts:
            // PLOW_MLA_PF_V2=1 SET at serve against a blob emitted WITHOUT it. `PLOW_MLA_PF_V2`
            // is read at emit too (`packet/src/devbuild.rs:1123`) and is what splits
            // FlashMlaPrefill into its own wave-class-4 segment; without it at emit the segment
            // is IMPURE, `mla_pure` stays false, `class` never becomes 4, and the ns packet runs
            // on the 8-wave kernel anyway -- while `v2` is true so the old guard stayed silent.
            // The requirement is not "the env is set", it is "THIS packet's segment was actually
            // routed to the V2 arm", which is only known once the class pass below has run.
            if (op == DevOp::FlashMlaPrefill as u16
                && ((d.i[6] > 1 && d.t[7] == packet::dev::TENSOR_NONE16)
                    || d.t[7] != packet::dev::TENSOR_NONE16
                    || (d.i[7] >> 8) & 0xff > 1))
                || sparse_fp8(d)
                || small_split
            {
                needs_v2.push((e.seg as usize, if small_split { d.fj[2] } else { d.i[6] }));
            }
            mla_any[e.seg as usize] = true;
        } else {
            mla_pure[e.seg as usize] = false;
        }
    }
    for s in 0..n_seg as usize {
        if mla_any[s] && mla_pure[s] {
            class[s] = 4;
        }
        // NoPE MLA prefill USED TO BE REFUSED HERE unconditionally: the four-wave V2 kernel had
        // no zero-rope instantiation, so a DR=0 segment routed to class 4 would have read a rope
        // half that does not exist. It now has one (`d_flash_mla_prefill_v2<512, 0>`, the same
        // body with DR=0), so the question is no longer "can this kernel family do it" but "does
        // THIS OBJECT carry the arm" — which is an object fact, not a packet fact, and cannot be
        // decided here where no symbol table is in hand.
        //
        // So the gate moved to load, keyed on `plow_mla_pf2_nope_arm` (check_mla_nope_arm), where
        // an object that predates the arm is refused by name. Deciding it here instead would
        // either refuse every object forever or trust every object blindly. `mla_nope` is still
        // computed above because the load check needs the same predicate from the manifest side.
        let _ = mla_nope[s];
        if xr_wave_any[s] {
            if !xr_wave_pure[s] {
                return Err(RuntimeError::Device(format!(
                    "segment {s} carries SE_XR_WAVE_RS but is not pure XReduceTwoShot"
                )));
            }
            class[s] = 19;
        }
        if kda_wave_any[s] {
            if kda_wave_pure[s] {
                class[s] = 20;
            } else if kda_carry_pure[s] {
                class[s] = 23;
            } else if kda_wu_pure[s] {
                class[s] = 25;
            } else {
                return Err(RuntimeError::Device(format!(
                    "segment {s} carries SE_KDA_INTRA_WAVE_ITEMS but is not pure KdaChunkIntra \
                     (nor SE_KDA_CARRY_REGSTATE / SE_KDA_WU_LEAN on pure KdaChunkCarry / \
                     KdaChunkWu)"
                )));
            }
        }
    }
    for &(seg, ns) in &needs_v2 {
        if !(v2 && class[seg] == 4) {
            return Err(RuntimeError::Device(format!(
                "this packet's FlashMlaPrefill carries a causal KV-split (ns={ns}) which only \
                 the V2 flash arm honors, and V2 routing is NOT live for it: \
                 PLOW_MLA_PF_V2={} at serve, segment {seg} routed to wave class {} (needs 4). \
                 Serving it on the 8-wave kernel would write nsplit=1 partials under an ns-wide \
                 merge -- silently wrong output, not a crash. Either the serve env is unset, or \
                 the BLOB was emitted without PLOW_MLA_PF_V2=1 (it is read at emit too, \
                 packet/src/devbuild.rs, and is what puts FlashMlaPrefill in its own \
                 wave-class-4 segment) so the segment is impure. Re-emit with \
                 PLOW_MLA_PF_V2=1, or re-emit without PLOW_GLM_PF_NS.",
                if v2 { "1" } else { "unset" },
                class[seg]
            )));
        }
    }
    Ok(class)
}

pub(super) fn derive_packed_segment_families(prog: &DevProg) -> Result<Vec<u8>> {
    let n_seg = prog
        .stream
        .iter()
        .map(|e| e.seg as usize + 1)
        .max()
        .unwrap_or(1);
    let mut family = vec![None; n_seg];
    let mut pure = vec![true; n_seg];
    let packed = prog.role.is_packed_sibling() || prog.role.is_token_batch_body();
    let band = prog.role.token_batch_band().filter(|&b| b > 0);
    let mut narrow_norm = vec![None; n_seg];
    for e in &prog.stream {
        let inst = prog.insts.get(e.inst as usize).ok_or_else(|| {
            RuntimeError::Device(format!("stream entry references instruction {}", e.inst))
        })?;
        let op = inst.op;
        let norm = op == DevOp::RmsNorm as u16
            || op == DevOp::HeadNormRope as u16
            || op == DevOp::HeadNormRopeFp8 as u16;
        if norm && packed && inst.i[0] != prog.t && Some(inst.i[0]) != band {
            narrow_norm[e.seg as usize] = Some(inst.i[0]);
            continue;
        }
        let pool_write = (op == DevOp::DsaPoolCompress as u16 && inst.i[6] == 1)
            || (op == DevOp::DsaPoolStash as u16 && inst.i[4] == 1);
        let next = if norm || pool_write {
            Some(5)
        } else if op == DevOp::FlashMlaPrefill as u16 || op == DevOp::FlashMlaPrefillFp8 as u16 {
            Some(6)
        } else if op == DevOp::KdaStateStep as u16
            || op == DevOp::KdaConv3 as u16
            || op == DevOp::KdaStateStepG as u16
            || op == DevOp::KdaChunkPrepare as u16
            || op == DevOp::KdaChunkIntra as u16
            || op == DevOp::KdaChunkWu as u16
            || op == DevOp::KdaChunkCarry as u16
        {
            Some(7)
        } else if prog.role.is_token_batch_body()
            && (op == DevOp::FlashMlaDecode as u16
                || op == DevOp::FlashMlaDecodeFp8 as u16
                || op == DevOp::FlashGatherDecode as u16
                || op == DevOp::IndexScore as u16
                || op == DevOp::IndexSelect as u16
                || (op == DevOp::MlaMergeFold as u16 && inst.i[0] != prog.t))
        {
            // The slot band's batched decode attention inside a token-batch body: the
            // prefill fold (`i0 == T`) stays with the primary segments, the band fold does not.
            Some(packet::devbuild::TOKEN_BATCH_BAND_SEGMENT_CLASS)
        } else {
            None
        };
        let s = e.seg as usize;
        match (family[s], next) {
            (None, Some(f)) => family[s] = Some(f),
            (Some(a), Some(b)) if a == b => {}
            _ => pure[s] = false,
        }
    }
    if let Some((segment, rows)) = narrow_norm.iter().enumerate().find_map(|(segment, rows)| {
        rows.filter(|_| family[segment].is_some())
            .map(|rows| (segment, rows))
    }) {
        return Err(RuntimeError::Device(format!(
            "program T={} segment {segment} mixes a {rows}-row norm (neither the batch nor the \
             decode band) with packed-family packets",
            prog.t
        )));
    }
    Ok(family
        .into_iter()
        .zip(pure)
        .map(|(f, p)| if p { f.unwrap_or(0) } else { 0 })
        .collect())
}

/// Pure sequence-parallel seam norms operate on rank-local `@band<T>` views. Their row index is
/// local to the rank, not the packed plan, so the primary interpreter must not resolve it through
/// the global packed span table.
pub(super) fn derive_packed_plain_segments(prog: &DevProg) -> Result<Vec<bool>> {
    let n_seg = prog
        .stream
        .iter()
        .map(|e| e.seg as usize + 1)
        .max()
        .unwrap_or(1);
    let packed = prog.role.is_packed_sibling() || prog.role.is_token_batch_body();
    let band = prog.role.token_batch_band().filter(|&b| b > 0);
    let mut plain = vec![packed; n_seg];
    let mut seen = vec![false; n_seg];
    for e in &prog.stream {
        let inst = prog.insts.get(e.inst as usize).ok_or_else(|| {
            RuntimeError::Device(format!("stream entry references instruction {}", e.inst))
        })?;
        let norm = inst.op == DevOp::RmsNorm as u16
            || inst.op == DevOp::HeadNormRope as u16
            || inst.op == DevOp::HeadNormRopeFp8 as u16;
        let seam = norm && inst.i[0] != prog.t && Some(inst.i[0]) != band;
        let seg = e.seg as usize;
        plain[seg] &= seam;
        seen[seg] |= seam;
    }
    Ok(plain.into_iter().zip(seen).map(|(p, s)| p && s).collect())
}

/// Segments eligible for the dedicated gfx950 MLA V2+SV object.
///
/// That object intentionally contains only the dense bf16 opcode. A gathered MLA instruction
/// uses the same opcode but selects another body through `t7`; routing it here would silently
/// execute the dense body. This predicate is deliberately independent of model names.
pub(super) fn derive_raw_mla_v2_segments(prog: &DevProg) -> Result<Vec<bool>> {
    let n_seg = prog
        .stream
        .iter()
        .map(|e| e.seg as usize + 1)
        .max()
        .unwrap_or(1);
    let mut eligible = vec![prog.t >= 2048; n_seg];
    let mut seen = vec![false; n_seg];
    for e in &prog.stream {
        let inst = prog.insts.get(e.inst as usize).ok_or_else(|| {
            RuntimeError::Device(format!("stream entry references instruction {}", e.inst))
        })?;
        let dense_bf16 = inst.op == DevOp::FlashMlaPrefill as u16
            && inst.t[7] == packet::dev::TENSOR_NONE16
            && inst.i[3] & 0x8000_0000 == 0;
        eligible[e.seg as usize] &= dense_bf16;
        seen[e.seg as usize] |= dense_bf16;
    }
    Ok(eligible
        .into_iter()
        .zip(seen)
        .map(|(eligible, seen)| eligible && seen)
        .collect())
}

pub(super) fn packed_family_segments_cover(prog: &DevProg, families: &[u8], wanted: &[u8]) -> bool {
    let mut seen = false;
    let packed = prog.role.is_packed_sibling() || prog.role.is_token_batch_body();
    let band = prog.role.token_batch_band().filter(|&b| b > 0);
    let covered = prog.stream.iter().all(|e| {
        let Some(in_) = prog.insts.get(e.inst as usize) else {
            return false;
        };
        let norm = in_.op == DevOp::RmsNorm as u16
            || in_.op == DevOp::HeadNormRope as u16
            || in_.op == DevOp::HeadNormRopeFp8 as u16;
        let expected = if norm && packed && in_.i[0] != prog.t && Some(in_.i[0]) != band {
            0
        } else if norm {
            5
        } else if in_.op == DevOp::FlashMlaPrefill as u16
            || in_.op == DevOp::FlashMlaPrefillFp8 as u16
        {
            6
        } else if in_.op == DevOp::KdaStateStep as u16
            || in_.op == DevOp::KdaConv3 as u16
            || in_.op == DevOp::KdaStateStepG as u16
            || in_.op == DevOp::KdaChunkPrepare as u16
            || in_.op == DevOp::KdaChunkIntra as u16
            || in_.op == DevOp::KdaChunkWu as u16
            || in_.op == DevOp::KdaChunkCarry as u16
        {
            7
        } else {
            0
        };
        if expected != 0 && wanted.contains(&expected) {
            seen = true;
            families.get(e.seg as usize).copied() == Some(expected)
        } else {
            true
        }
    });
    seen && covered
}

pub(super) fn native_ocp_fp8_weights(progs: &[DevProg]) -> std::collections::BTreeSet<u16> {
    let native = |op| {
        op == DevOp::GemmFp8Block128 as u16
            || op == DevOp::GemmFp8Block128Split4 as u16
            || op == DevOp::MlaBmmFp8 as u16
    };
    let mut weights = progs
        .iter()
        .flat_map(|p| &p.insts)
        .filter(|d| native(d.op))
        .map(|d| d.t[2])
        .filter(|&t| t != packet::dev::TENSOR_NONE16)
        .collect::<std::collections::BTreeSet<_>>();
    for d in progs.iter().flat_map(|p| &p.insts) {
        for (slot, handle) in d.t.iter().enumerate() {
            // A shared legacy consumer still needs the old signed-zero canonicalization.
            if !native(d.op) || slot != 2 {
                weights.remove(handle);
            }
        }
    }
    weights
}

pub(super) fn check_packed_dense_program(insts: &[DevInst64]) -> Result<()> {
    for d in insts {
        let op = DevOp::from_u16(d.op);
        if !matches!(
            op,
            Some(
                DevOp::Embed
                    | DevOp::RmsNorm
                    | DevOp::HeadNormRope
                    | DevOp::Gemv
                    | DevOp::Gemm
                    | DevOp::FlashPrefill
                    | DevOp::FlashMerge
                    | DevOp::Glu
                    | DevOp::Residual
                    | DevOp::Argmax
                    | DevOp::ArgmaxFin
                    | DevOp::SoftCap
                    | DevOp::RowRms
                    | DevOp::GemmNorm
                    | DevOp::GemmSmall
                    | DevOp::GemmMed
                    | DevOp::GemmWide
                    | DevOp::GemmGlu
                    | DevOp::QuantFp8
                    | DevOp::GemmFp8
                    | DevOp::GemmMedFp8
                    | DevOp::GemmSmallFp8
                    | DevOp::GemmWideFp8
                    | DevOp::GemmC5Fp8
                    | DevOp::GemmGluFp8
                    | DevOp::NormResidual
                    | DevOp::NormResidualNorm
            )
        ) {
            return Err(RuntimeError::Device(format!(
                "packed dense prefill does not support {op:?}"
            )));
        }
        if (d.op == DevOp::FlashPrefill as u16
            && (d.i[7] == 0 || !matches!(d.i[6], 128 | 256 | 512)))
            || (d.op == DevOp::RmsNorm as u16 && d.i[2] != 0)
        {
            return Err(RuntimeError::Device("packed dense prefill requires direct BF16 attention and row-local RMS normalization".into()));
        }
    }
    Ok(())
}

/// The class-C prefill selectors with no per-span form: they run on the primary interpreter,
/// which reads every row's position from `kv_len[0]`, so a packed program may not carry them.
pub(super) fn packed_class_c_selector(d: &DevInst64) -> bool {
    // The per-span pool writes (DsaPoolCompress `i[6] = 1`, DsaPoolStash `i[4] = 1`) run in
    // packed MLA norm family 5 with the span table, resolving rows per span:
    if d.op == DevOp::DsaPoolCompress as u16 && d.i[6] == 1 {
        return false;
    }
    if d.op == DevOp::DsaPoolStash as u16 && d.i[4] == 1 {
        return false;
    }
    matches!(
        DevOp::from_u16(d.op),
        Some(
            DevOp::IndexScorePf
                | DevOp::IndexSelectPf
                | DevOp::IndexUnionPf
                | DevOp::DsaPoolExpand
                | DevOp::DsaPoolCompress
                | DevOp::DsaPoolStash
                | DevOp::FlashGatherPrefill
        )
    )
}

/// The span-aware sparse PREFILL chain of a DSA rung: the native TP indexer (`IndexTpPf`, a
/// `PlowKvSpan` table under packing) and the sparse FP8 flash (the AITER route, one chain per
/// span). Both are host-launched natives; neither is an interpreter arm.
pub(super) fn sparse_prefill_chain(prog: &DevProg) -> bool {
    prog.insts.iter().any(|d| {
        d.op == DevOp::IndexTpPf as u16
            || (d.op == DevOp::FlashMlaPrefillFp8 as u16 && sparse_fp8(d))
            || (d.op == DevOp::DsaPoolCompress as u16 && d.i[6] != 1)
            || (d.op == DevOp::DsaPoolStash as u16 && d.i[4] != 1)
    })
}

/// A packed-prefill program runs its class-A native segments (AITER MoE, hipBLASLt
/// projections, the native fold) over the dense live rows exactly as an ordinary program does —
/// the span table changes only how the MLA family segments address KV. What the packed flash
/// arm cannot serve is gathered/sparse or FP8-KV NoPE flash, and the interpreter's class-C
/// selectors. A bf16 NoPE `FlashMlaPrefill` runs on the packed V2 flash object's NoPE arm,
/// which the loader requires by marker whenever a packed program carries one.
/// `sparse_spans`: the sparse chain (`IndexTpPf` + sparse FP8 flash) resolves rows through the
/// staged spans — the ABI-2 TP indexer adapter and the AITER sparse route are loaded and route
/// every such instruction of this program; otherwise those instructions refuse the program.
pub(super) fn packed_mla_compatible(prog: &DevProg, sparse_spans: bool) -> bool {
    !prog.insts.iter().any(|d| {
        packed_class_c_selector(d)
            || (!sparse_spans
                && (d.op == DevOp::IndexTpPf as u16
                    || (d.op == DevOp::FlashMlaPrefillFp8 as u16 && sparse_fp8(d))))
            || (d.op == DevOp::FlashMlaPrefillFp8 as u16 && d.i[3] & 0x8000_0000 != 0)
            || (d.op == DevOp::FlashMlaPrefill as u16 && d.t[7] != packet::dev::TENSOR_NONE16)
    })
}

/// A packed program whose flash family must run NoPE spans.
pub(super) fn packed_mla_nope(prog: &DevProg) -> bool {
    prog.insts
        .iter()
        .any(|d| d.op == DevOp::FlashMlaPrefill as u16 && d.i[3] & 0x8000_0000 != 0)
}

/// A token-batch body has the same admissible operator set as a packed program: the slot-band
/// descriptor changes only how the MLA family segments address KV. The band's SPARSE DECODE
/// flash is the decode program's own packet and runs on the decode object (family 27).
/// The `_tb` flash objects carry no NoPE arm.
pub(super) fn token_batch_body_compatible(prog: &DevProg, sparse_spans: bool) -> bool {
    packed_mla_compatible(prog, sparse_spans) && !packed_mla_nope(prog)
}

/// Why a packed sibling / body carrying the sparse chain cannot take the packed route, by name;
/// `None` when every `IndexTpPf` has a TP indexer route on a span-aware adapter and every
/// sparse flash has an AITER sparse-MLA route.
pub(super) fn packed_sparse_refusal(
    prog: &DevProg,
    routes: &[PrefillSegmentRoute],
    index_tp_span_aware: Option<bool>,
    sparse_mla: bool,
) -> Option<String> {
    let seg_of = |ix: usize| {
        prog.stream
            .iter()
            .chain(&prog.gq_stream)
            .find(|e| e.inst as usize == ix)
            .map(|e| e.seg as usize)
    };
    for (ix, d) in prog.insts.iter().enumerate() {
        if d.op == DevOp::DsaPoolCompress as u16 && d.i[6] != 1 {
            return Some(format!(
                "packed sparse prefill: DsaPoolCompress instruction {ix} carries non-span indexing"
            ));
        }
        if d.op == DevOp::DsaPoolStash as u16 && d.i[4] != 1 {
            return Some(format!(
                "packed sparse prefill: DsaPoolStash instruction {ix} carries non-span indexing"
            ));
        }
        if d.op == DevOp::IndexTpPf as u16 {
            match index_tp_span_aware {
                Some(true) => {}
                Some(false) => {
                    return Some(
                        "packed sparse prefill: dsa_tp_adapter_gfx942.elf lacks plow_dsa_tp_abi_2 \
                         (the span-aware TP indexer); rebuild it with scripts/build_dsa_tp.sh"
                            .into(),
                    )
                }
                None => return Some("packed sparse prefill: the TP indexer is not loaded".into()),
            }
            if !seg_of(ix)
                .is_some_and(|seg| matches!(routes.get(seg), Some(PrefillSegmentRoute::IndexTp(_))))
            {
                return Some(format!(
                    "packed sparse prefill: IndexTpPf instruction {ix} has no TP indexer route"
                ));
            }
        }
        if d.op == DevOp::FlashMlaPrefillFp8 as u16 && sparse_fp8(d) {
            if !sparse_mla {
                return Some(
                    // Names the KNOB, not an object arm. The old wording blamed "the packed flash
                    // object has no gathered arm", which sent a reader to build_gfx942.sh's
                    // -DPLOW_DSA_PF_ARM; the test here is `RuntimeConfig::get().amd.mla_pf_aiter`
                    // and nothing else, so the object was never the problem.
                    "packed sparse prefill: the sparse FP8 flash needs the AITER sparse-MLA \
                     route, which is off because PLOW_MLA_PF_AITER is not 1; every packed and \
                     token-batch program carrying the sparse chain falls back to the unpacked \
                     prefill path"
                        .into(),
                );
            }
            if !seg_of(ix).is_some_and(|seg| {
                matches!(routes.get(seg), Some(PrefillSegmentRoute::SparseMla(_)))
            }) {
                return Some(format!(
                    "packed sparse prefill: sparse flash instruction {ix} has no AITER sparse-MLA route"
                ));
            }
        }
    }
    None
}

/// A token-batch body's native-only packets (`GemmLtPf`, `MoeAiterFp8Pf`) must each sit in a
/// segment that carries their route: the interpreter has no arm for them, and its dispatch
/// `default:` writes nothing without trapping. Measured on gfx942 TP8 when the dispatch gate
/// withheld the routes under the packed binding: the residual stream went NaN from the first
/// MoE layer, every KV row the body wrote was NaN and every band row sampled token 0.
pub(super) fn token_batch_body_native_routes(
    prog: &DevProg,
    routes: &[PrefillSegmentRoute],
) -> std::result::Result<(), String> {
    for e in &prog.stream {
        let Some(inst) = prog.insts.get(e.inst as usize) else {
            continue;
        };
        let route = routes.get(e.seg as usize);
        let covered = match DevOp::from_u16(inst.op) {
            Some(DevOp::GemmLtPf) => matches!(route, Some(PrefillSegmentRoute::GemmLt(_))),
            Some(DevOp::GemmBlkPf) => matches!(route, Some(PrefillSegmentRoute::GemmBlk(_))),
            Some(DevOp::MoeAiterFp8Pf) => matches!(route, Some(PrefillSegmentRoute::MoeAiter(_))),
            _ => true,
        };
        if !covered {
            return Err(format!(
                "token-batch body segment {} carries {:?} without its native route; the \
                 interpreter has no arm for it",
                e.seg,
                DevOp::from_u16(inst.op)
            ));
        }
    }
    Ok(())
}

pub(super) fn packed_kda_compatible(prog: &DevProg) -> bool {
    if prog.insts.iter().any(|d| {
        matches!(
            DevOp::from_u16(d.op),
            Some(DevOp::KdaConv | DevOp::KdaConvStateStepG)
        )
    }) {
        return false;
    }
    let count = |op| prog.insts.iter().filter(|d| d.op == op as u16).count();
    let chunks = [
        count(DevOp::KdaChunkPrepare),
        count(DevOp::KdaChunkIntra),
        count(DevOp::KdaChunkWu),
        count(DevOp::KdaChunkCarry),
    ];
    chunks.iter().all(|&n| n == 0) || chunks.iter().all(|&n| n == chunks[0] && n != 0)
}
