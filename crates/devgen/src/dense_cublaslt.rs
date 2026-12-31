use packet::dev::{DevInst, DevOp};
use packet::devbuild::{Builder, Model, SectionData, SECT_METADATA};
use plow_asset::segment_roles::{
    ProgramRoles, SegmentRoles, CUBLASLT, INTERPRETER, MOE_DECODE_CUBLASLT, MOE_PREFILL_CUBLASLT,
    SECTION,
};
use plow_asset::speech_flag_layout::library_gemm;

pub(crate) fn apply(model: &mut Model) -> Result<SectionData, String> {
    let config = crate::emit_config::active();
    let min_rows = config.decode_cublaslt_min_rows.unwrap_or(1);
    apply_projections(model, config.decode_cublaslt_head, min_rows)
}

pub(crate) fn apply_prefill(
    model: &mut Model,
    sections: &mut Vec<SectionData>,
    profile: &str,
) -> Result<usize, String> {
    let prefill = 0..packet::devbuild::decode_rung_lo(&model.prog_t);
    isolate_segments(model, sections, CUBLASLT, prefill, |model, index| {
        let rows = model.prog_t[index];
        model.progs[index]
            .insts
            .iter()
            .enumerate()
            .map(|(inst, op)| prefill_eligible(model, op, rows, profile).then_some(inst))
            .collect()
    })
}

/// [`CUBLASLT`] segments of a speech packet: every BF16 `Q8GemmF32` a dense library GEMM computes
/// ([`library_gemm`]) whose shape measured faster there ([`cublaslt_speech_bf16`]), from `min_rows`
/// rows. A speech program's `t` is no row count, so the threshold reads the multiply's own rows.
/// The instructions stay as they are: a runtime without the route runs them on the interpreter.
///
/// [`cublaslt_speech_bf16`]: plow_asset::segment_roles::cublaslt_speech_bf16
pub(crate) fn apply_speech(
    model: &mut Model,
    sections: &mut Vec<SectionData>,
    profile: &str,
    min_rows: u32,
) -> Result<usize, String> {
    let programs = 0..model.progs.len();
    isolate_segments(model, sections, CUBLASLT, programs, |model, index| {
        model.progs[index]
            .insts
            .iter()
            .enumerate()
            .map(|(inst, op)| {
                let g = library_gemm(&op.pack())?;
                let routed = g.m >= min_rows
                    && plow_asset::segment_roles::cublaslt_speech_bf16(profile, g.m, g.n, g.k);
                routed.then_some(inst)
            })
            .collect()
    })
}

/// One `MOE_PREFILL_CUBLASLT` segment per layer: the grouped expert GLU and DOWN GEMMs, which
/// the CUDA runtime can serve with cuBLASLt grouped matmuls. Align, router and combine stay in
/// their interpreter segment, so a runtime without the route runs the packet unchanged.
pub(crate) fn apply_moe_prefill(
    model: &mut Model,
    sections: &mut Vec<SectionData>,
    profile: &str,
) -> Result<usize, String> {
    let prefill = 0..packet::devbuild::decode_rung_lo(&model.prog_t);
    isolate_segments(
        model,
        sections,
        MOE_PREFILL_CUBLASLT,
        prefill,
        |model, index| {
            let insts = &model.progs[index].insts;
            let mut groups = vec![None; insts.len()];
            if !matches!(profile, "sm90a" | "sm_90a") {
                return groups;
            }
            let route = crate::emit_config::active().moe_pf_lt_route;
            for (head, pair) in insts.windows(2).enumerate() {
                let (glu, down) = (&pair[0], &pair[1]);
                if glu.op == DevOp::MoeGroupGluGemmaPf as u16
                    && down.op == DevOp::MoeGroupDownGemmaPf as u16
                    && u32::from(glu.blocks) == model.n_cu
                    && down.blocks == glu.blocks
                    && [glu.t[0], glu.t[2], glu.t[3]] == [down.t[1], down.t[2], down.t[3]]
                    && [glu.i[0], glu.i[1], glu.i[2]] == [down.i[1], down.i[0], down.i[2]]
                    && glu.i[0] % 8 == 0
                    && glu.i[1] % 8 == 0
                {
                    groups[head] = Some(head);
                    groups[head + 1] = Some(head);
                    if let Some(comb) = insts.get(head + 2) {
                        if is_prefill_tail(glu, down, comb) {
                            groups[head + 2] = Some(head);
                        }
                    }
                }
                if let [quant, down, comb] = insts.get(head + 1..head + 4).unwrap_or_default() {
                    if is_w8a8_prefill_chain(model, glu, quant, down, comb) {
                        groups[head..head + 4].fill(Some(head));
                        if route && head >= 4 && is_w8a8_route_prologue(&insts[head - 4..=head]) {
                            let program = &model.progs[index];
                            if queue_contiguous(program, head - 4..head + 4) {
                                groups[head - 4..head].fill(Some(head));
                            } else {
                                eprintln!(
                                    "  cuBLASLt MoE prefill: T={} layer at inst {head}: router \
                                     prologue not contiguous in the queue, left in the interpreter",
                                    model.prog_t[index]
                                );
                            }
                        }
                    }
                }
            }
            groups
        },
    )
}

/// The W8A8 twin of the pair + combine: grouped e4m3 GLU, the QuantFp8 of its `fu`, the
/// grouped e4m3 DOWN on that quant and the combine of its `part`. The route runs the GEMMs
/// unscaled in cuBLASLt and the scales and the re-quantization in its glue. plowrt's
/// `moe_lt::segments` checks the same operands.
fn is_w8a8_prefill_chain(
    model: &Model,
    glu: &DevInst,
    quant: &DevInst,
    down: &DevInst,
    comb: &DevInst,
) -> bool {
    let (Some(g), Some(q), Some(d)) = (
        glu.as_moe_group_glu_gemma_pf(),
        quant.as_quant_fp8(),
        down.as_moe_group_down_gemma_pf(),
    ) else {
        return false;
    };
    g.op() == DevOp::MoeGroupGluGemmaPfW8a8 as u16
        && d.op() == DevOp::MoeGroupDownGemmaPfW8a8 as u16
        && u32::from(glu.blocks) == model.n_cu
        && down.blocks == glu.blocks
        && [q.x(), q.xq(), q.a_scale()] == [g.fu(), d.fu(), d.fscale()]
        && q.k() == g.inter()
        && [g.ewt(), g.meta(), g.est()] == [d.ewt(), d.meta(), d.est()]
        && [g.inter(), g.hidden(), g.n_exp()] == [d.inter(), d.hidden(), d.n_exp()]
        && g.inter() % 16 == 0
        && g.hidden() % 16 == 0
        && is_prefill_tail(glu, down, comb)
}

/// `[RmsNorm (expert input), MoeRouterGemmaPf, MoeAlignGemmaPf, QuantFp8 (of the norm), glu]`:
/// the W8A8 chain's inputs, which `PLOW_EMIT_MOE_PF_LT_ROUTE` moves into the library segment.
/// plowrt's `moe_lt::route_prologue` checks the same operands.
fn is_w8a8_route_prologue(insts: &[DevInst]) -> bool {
    let [norm, router, align, quant, glu] = insts else {
        return false;
    };
    let (Some(n), Some(r), Some(a), Some(q), Some(g)) = (
        norm.as_rms_norm(),
        router.as_moe_router_gemma_pf(),
        align.as_moe_align_gemma(),
        quant.as_quant_fp8(),
        glu.as_moe_group_glu_gemma_pf(),
    ) else {
        return false;
    };
    let rows = a.rows();
    g.op() == DevOp::MoeGroupGluGemmaPfW8a8 as u16
        && [n.rows(), n.feat()] == [rows, g.hidden()]
        && n.norm_offset() == 0
        && n.xq() == packet::dev::TENSOR_NONE
        && n.ascale() == packet::dev::TENSOR_NONE
        && [r.hidden(), r.n_exp(), r.k(), r.rows()] == [g.hidden(), g.n_exp(), a.k(), rows]
        && a.n_exp() == g.n_exp()
        && a.table() == r.table()
        && [a.meta(), a.row_token()] == [g.meta(), g.row_token()]
        && q.x() == n.out()
        && [q.xq(), q.a_scale()] == [g.x(), g.ascale()]
        && [q.m(), q.k()] == [rows, g.hidden()]
        && q.gate() == packet::dev::TENSOR_NONE
        && q.up() == packet::dev::TENSOR_NONE
}

/// Every queue entry of `insts` forms one contiguous run of the program's global queue.
fn queue_contiguous(program: &packet::devbuild::Program, insts: std::ops::Range<usize>) -> bool {
    let at: Vec<usize> = program
        .gq_stream
        .iter()
        .enumerate()
        .filter(|(_, e)| insts.contains(&(e.inst as usize)))
        .map(|(i, _)| i)
        .collect();
    at.first()
        .zip(at.last())
        .is_some_and(|(&lo, &hi)| hi + 1 - lo == at.len())
}

/// The `MoeCombineNormGemmaPf` right after a routed prefill pair, which the route's glue runs
/// from the down rows (`plow_moe_lt_combine_pf`): the pair's `part` at k = 8 and hidden <= 3072.
/// plowrt's `moe_lt::prefill_tail` checks the same shape.
fn is_prefill_tail(glu: &DevInst, down: &DevInst, comb: &DevInst) -> bool {
    let (Some(g), Some(d), Some(c)) = (
        glu.as_moe_group_glu_gemma_pf(),
        down.as_moe_group_down_gemma_pf(),
        comb.as_moe_combine_gemma(),
    ) else {
        return false;
    };
    c.op() == DevOp::MoeCombineNormGemmaPf as u16
        && c.part() == d.part()
        && [c.hidden(), c.k()] == [g.hidden(), 8]
        && g.hidden() <= 12 * 256
}

/// The decode twin of [`apply_moe_prefill`]: one `MOE_DECODE_CUBLASLT` segment per layer on
/// every decode rung of at least `min_rows` rows, holding the fused GLU + DOWN pair that the
/// grouped arm (`PLOW_GEMMA_MOE_DEC_GROUP`) runs through the prefill grouped GEMMs. Narrower
/// rungs keep their single segment.
pub(crate) fn apply_moe_decode(
    model: &mut Model,
    sections: &mut Vec<SectionData>,
    profile: &str,
    min_rows: u32,
) -> Result<usize, String> {
    let decode = packet::devbuild::decode_rung_lo(&model.prog_t)..model.progs.len();
    isolate_segments(
        model,
        sections,
        MOE_DECODE_CUBLASLT,
        decode,
        |model, index| {
            let insts = &model.progs[index].insts;
            let mut groups = vec![None; insts.len()];
            if !matches!(profile, "sm90a" | "sm_90a")
                || packet::devbuild::program_rows(model.prog_t[index]) < min_rows
            {
                return groups;
            }
            for (head, pair) in insts.windows(2).enumerate() {
                let (glu, down) = (&pair[0], &pair[1]);
                let (Some(g), Some(d)) = (
                    glu.as_moe_expert_glu_gemma(),
                    down.as_moe_expert_down_gemma(),
                ) else {
                    continue;
                };
                let bf16_pair = (g.op() == DevOp::MoeExpertGluNormGemma as u16
                    || g.op() == DevOp::MoeExpertGluGemma as u16)
                    && d.op() == DevOp::MoeExpertDownGemma as u16
                    && g.inter() % 8 == 0
                    && g.hidden() % 8 == 0;
                let fp8_pair = g.op() == DevOp::MoeExpertGluGemmaFp8 as u16
                    && d.op() == DevOp::MoeExpertDownGemmaFp8 as u16
                    && g.gamma_or_est() != packet::dev::TENSOR_NONE
                    && d.est() == g.gamma_or_est()
                    && g.inter() % 16 == 0
                    && g.hidden() % 16 == 0;
                if (bf16_pair || fp8_pair)
                    && d.blocks() == g.blocks()
                    && g.meta() != packet::dev::TENSOR_NONE
                    && [g.fu(), g.table(), g.ewt(), g.meta()]
                        == [d.fu(), d.table(), d.ewt(), d.meta()]
                    && [
                        g.k(),
                        g.inter(),
                        g.hidden(),
                        g.n_exp(),
                        g.batch_rows(),
                        g.group_min_rows(),
                    ] == [
                        d.k(),
                        d.inter(),
                        d.hidden(),
                        d.n_exp(),
                        d.batch_rows(),
                        d.group_min_rows(),
                    ]
                    && g.group_min_rows() == min_rows
                {
                    groups[head] = Some(head);
                    groups[head + 1] = Some(head);
                    if let [comb, nrn] = insts.get(head + 2..head + 4).unwrap_or_default() {
                        if is_decode_tail(glu, down, comb, nrn, fp8_pair) {
                            groups[head + 2] = Some(head);
                            groups[head + 3] = Some(head);
                            if fp8_pair {
                                if let Some(q) = insts.get(head + 4) {
                                    if is_decode_tail_quant(nrn, q) {
                                        groups[head + 4] = Some(head);
                                    }
                                }
                            }
                        }
                    }
                }
            }
            groups
        },
    )
}

/// Optional `QuantFp8` right after a W8A8 decode tail's `NormResidualNorm` (quantizing `hn`
/// for the next layer's QKV projections), fused into `plow_moe_lt_combine_nrn8_quant` (ABI 9).
fn is_decode_tail_quant(nrn: &DevInst, q: &DevInst) -> bool {
    let (Some(n), Some(q)) = (nrn.as_norm_residual_norm(), q.as_quant_fp8()) else {
        return false;
    };
    let none = packet::dev::TENSOR_NONE;
    q.x() == n.out()
        && q.xq() != none
        && q.a_scale() != none
        && q.gate() == none
        && q.up() == none
        && [q.m(), q.k()] == [n.rows(), n.feat()]
}

/// The layer tail right after a routed decode pair, which the route's glue runs from the down
/// rows (`plow_moe_lt_combine_nrn` / `plow_moe_lt_combine_nrn8`): `MoeCombineNormGemma` on the
/// pair's `part` at k = 8 and hidden <= 3072 (op70's k = 8 body), then `NormResidualNorm` in
/// place on the residual stream. plowrt's `moe_lt::decode_tail` checks the same shape.
fn is_decode_tail(glu: &DevInst, down: &DevInst, comb: &DevInst, nrn: &DevInst, fp8: bool) -> bool {
    let (Some(g), Some(d), Some(c), Some(n)) = (
        glu.as_moe_expert_glu_gemma(),
        down.as_moe_expert_down_gemma(),
        comb.as_moe_combine_gemma(),
        nrn.as_norm_residual_norm(),
    ) else {
        return false;
    };
    let resid_ok = if fp8 {
        n.resid() != packet::dev::TENSOR_NONE && n.resid() == n.a() && n.b() == c.out()
    } else {
        [n.resid(), n.a(), n.b()] == [g.x(), g.x(), c.out()]
    };
    c.op() == DevOp::MoeCombineNormGemma as u16
        && c.part() == d.part()
        && [c.hidden(), c.k(), c.rows()] == [g.hidden(), 8, g.batch_rows()]
        && g.hidden() <= 12 * 256
        && resid_ok
        && n.feat() == g.hidden()
}

/// Re-segment every program in `programs` so that each instruction group `select` names (by a
/// shared key) becomes its own segment with `library_role`; everything else keeps its segment
/// and role.
fn isolate_segments(
    model: &mut Model,
    sections: &mut Vec<SectionData>,
    library_role: u8,
    programs: std::ops::Range<usize>,
    select: impl Fn(&Model, usize) -> Vec<Option<usize>>,
) -> Result<usize, String> {
    let positions: Vec<_> = sections
        .iter()
        .enumerate()
        .filter(|(_, section)| section.name == SECTION)
        .map(|(index, _)| index)
        .collect();
    if positions.len() > 1
        || positions
            .first()
            .is_some_and(|&index| sections[index].kind != SECT_METADATA)
    {
        return Err("duplicate segment role metadata".into());
    }
    let mut metadata = if let Some(&index) = positions.first() {
        SegmentRoles::from_bytes(&sections[index].data)?
    } else {
        SegmentRoles {
            version: 1,
            objects: Default::default(),
            programs: Vec::new(),
        }
    };

    struct Update {
        index: usize,
        roles: Vec<u8>,
        inst_segment: Vec<Option<u16>>,
        bounds: Vec<u32>,
        prior_position: Option<usize>,
    }
    let mut updates = Vec::new();
    let mut selected = 0usize;
    for index in programs {
        let program = &model.progs[index];
        let eligible = select(model, index);
        if !eligible.iter().any(Option::is_some) {
            continue;
        }
        if program.l2_domains != 0 || program.hier_base != 0 {
            return Err("cuBLASLt prefill requires coarse single-domain packets".into());
        }
        let prior_position = metadata
            .programs
            .iter()
            .position(|program| program.index == index);
        let prior_roles = if let Some(position) = prior_position {
            let prior = &metadata.programs[position];
            if prior.roles.len() + 1 != program.gq_seg_ofs.len() {
                return Err("existing prefill role window coverage".into());
            }
            prior.roles.clone()
        } else {
            vec![INTERPRETER; program.gq_seg_ofs.len() - 1]
        };
        let mut instruction_roles = vec![None; program.insts.len()];
        for entry in program.stream.iter().chain(&program.gq_stream) {
            let role = *prior_roles
                .get(entry.seg as usize)
                .ok_or("existing prefill role segment out of bounds")?;
            let slot = instruction_roles
                .get_mut(entry.inst as usize)
                .ok_or("prefill queue instruction out of bounds")?;
            if slot.is_some_and(|prior| prior != role) {
                return Err("existing prefill instruction crosses role segments".into());
            }
            *slot = Some(role);
        }
        if !eligible
            .iter()
            .enumerate()
            .any(|(inst, group)| group.is_some() && instruction_roles[inst] == Some(INTERPRETER))
        {
            continue;
        }

        let mut roles = Vec::new();
        let mut inst_segment = vec![None; program.insts.len()];
        let mut bounds = vec![0u32];
        let mut last_key = None;
        for (queue_index, entry) in program.gq_stream.iter().enumerate() {
            let inst = entry.inst as usize;
            let prior_role = instruction_roles
                .get(inst)
                .and_then(|&role| role)
                .ok_or("prefill instruction absent from stream")?;
            let group = eligible[inst].filter(|_| prior_role == INTERPRETER);
            let role = if group.is_some() {
                library_role
            } else {
                prior_role
            };
            let key = match group {
                Some(group) => (u32::MAX, role, group),
                None => (u32::from(entry.seg), role, usize::MAX),
            };
            if last_key != Some(key) {
                if !roles.is_empty() {
                    bounds.push(queue_index as u32);
                }
                roles.push(role);
            }
            let segment =
                u16::try_from(roles.len() - 1).map_err(|_| "too many cuBLASLt prefill segments")?;
            if inst_segment[inst].is_some_and(|prior| prior != segment) {
                return Err("cuBLASLt prefill instruction is not contiguous in the queue".into());
            }
            inst_segment[inst] = Some(segment);
            last_key = Some(key);
        }
        bounds.push(program.gq_stream.len() as u32);
        selected += roles.iter().filter(|&&role| role == library_role).count();
        updates.push(Update {
            index,
            roles,
            inst_segment,
            bounds,
            prior_position,
        });
    }
    if selected == 0 {
        return Ok(0);
    }
    for update in &updates {
        let record = ProgramRoles {
            index: update.index,
            roles: update.roles.clone(),
            library: Vec::new(),
        };
        if let Some(position) = update.prior_position {
            metadata.programs[position] = record;
        } else {
            metadata.programs.push(record);
        }
    }
    metadata.validate_schema()?;
    for update in updates {
        let program = &mut model.progs[update.index];
        for entry in program.stream.iter_mut().chain(&mut program.gq_stream) {
            entry.seg = update
                .inst_segment
                .get(entry.inst as usize)
                .and_then(|&segment| segment)
                .ok_or("prefill instruction absent from global queue")?;
        }
        program.gq_seg_ofs = update.bounds;
    }
    let section = SectionData {
        kind: SECT_METADATA,
        name: SECTION.into(),
        data: serde_json::to_vec(&metadata).map_err(|error| error.to_string())?,
    };
    if let Some(&index) = positions.first() {
        sections[index] = section;
    } else {
        sections.push(section);
    }
    Ok(selected)
}

fn prefill_eligible(model: &Model, op: &packet::dev::DevInst, rows: u32, profile: &str) -> bool {
    if matches!(
        DevOp::from_u16(op.op),
        Some(DevOp::GemmFp8 | DevOp::GemmMedFp8 | DevOp::GemmSmallFp8)
    ) {
        let rows = packet::devbuild::program_rows(rows);
        // Block-scaled FP8: cuBLASLt runs the rows padded to 4 with 1x128 activation and 128x128
        // weight scales (see `packet::dev::FP8_BLOCK_GROUP`).
        let block = op.i[5] == packet::dev::FP8_BLOCK_GROUP;
        let (lt_rows, scales) = if block {
            let rows = rows.next_multiple_of(4);
            let groups = u64::from(op.i[2] / 128);
            (
                rows,
                [
                    groups * u64::from(rows) * 4,
                    u64::from(op.i[1] / 128) * groups * 4,
                ],
            )
        } else {
            (rows, [u64::from(rows) * 4, u64::from(op.i[1]) * 4])
        };
        return op.blocks > 0
            && op.i[0] == rows
            && plow_asset::segment_roles::cublaslt_prefill_fp8(profile, rows, op.i[1], op.i[2])
            && op.i[3..5].iter().all(|&value| value == 0)
            && (op.i[5] == 0
                || block && op.i[1] % 128 == 0 && op.i[2] % 512 == 0 && op.i[6..] == [0, 0])
            && op.t[5..]
                .iter()
                .all(|&tensor| tensor == packet::dev::TENSOR_NONE)
            && op.t[..5]
                .iter()
                .copied()
                .collect::<std::collections::BTreeSet<_>>()
                .len()
                == 5
            && [
                (op.t[0], u64::from(lt_rows) * u64::from(op.i[1]) * 2),
                (op.t[1], u64::from(lt_rows) * u64::from(op.i[2])),
                (op.t[2], u64::from(op.i[1]) * u64::from(op.i[2])),
                (op.t[3], scales[0]),
                (op.t[4], scales[1]),
            ]
            .into_iter()
            .all(|(handle, bytes)| {
                model
                    .tensors
                    .get(handle as usize)
                    .is_some_and(|tensor| tensor.bytes >= bytes)
            });
    }
    if !matches!(
        DevOp::from_u16(op.op),
        Some(DevOp::Gemm | DevOp::GemmMed | DevOp::GemmSmall)
    ) || op.blocks == 0
        || op.i[0] != rows
        || !plow_asset::segment_roles::cublaslt_prefill_bf16(profile, op.i[0], op.i[1], op.i[2])
        || op.i[3..6].iter().any(|&value| value != 0)
        || op.t[3..]
            .iter()
            .any(|&tensor| tensor != packet::dev::TENSOR_NONE)
        || [op.t[0], op.t[1], op.t[2]]
            .into_iter()
            .collect::<std::collections::BTreeSet<_>>()
            .len()
            != 3
    {
        return false;
    }
    let bytes = |a: u32, b: u32| {
        u64::from(a)
            .checked_mul(u64::from(b))
            .and_then(|elements| elements.checked_mul(2))
    };
    [
        (op.t[0], bytes(op.i[0], op.i[1])),
        (op.t[1], bytes(op.i[0], op.i[2])),
        (op.t[2], bytes(op.i[1], op.i[2])),
    ]
    .into_iter()
    .all(|(handle, required)| {
        required.is_some_and(|bytes| {
            model
                .tensors
                .get(handle as usize)
                .is_some_and(|tensor| tensor.bytes >= bytes)
        })
    })
}

fn apply_projections(model: &mut Model, head: bool, min_rows: u32) -> Result<SectionData, String> {
    let mut programs = Vec::new();
    for index in packet::devbuild::decode_rung_lo(&model.prog_t)..model.progs.len() {
        if packet::devbuild::program_rows(model.prog_t[index]) < min_rows {
            continue;
        }
        let roles = apply_program(model, index, head)?;
        programs.push(serde_json::json!({"index": index, "roles": roles}));
    }
    Ok(SectionData {
        kind: SECT_METADATA,
        name: SECTION.into(),
        data: serde_json::to_vec(&serde_json::json!({
            "version": 1, "objects": {}, "programs": programs
        }))
        .map_err(|e| e.to_string())?,
    })
}

pub(crate) fn apply_native(
    model: &mut Model,
    output: &std::path::Path,
) -> Result<SectionData, String> {
    let file = "gemv_sm90_transposed.cubin";
    if model.prog_t[packet::devbuild::decode_rung_lo(&model.prog_t)..]
        .iter()
        .any(|&m| ![1, 2, 4, 8, 16, 32].contains(&m))
    {
        return Err("native tensor-core decode requires measured B1/B2/B4/B8/B16/B32 rungs".into());
    }
    let path = output
        .parent()
        .unwrap_or_else(|| std::path::Path::new("."))
        .join(file);
    let image = std::fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    if plow_asset::cubin::global_u32(&image, "plow_gemv_transposed_abi") != Some(1)
        || plow_asset::cubin::global_u32(&image, "plow_gemv_transposed_block") != Some(128)
        || plow_asset::cubin::inspect(&image).is_none_or(|i| i.sm != 90)
    {
        return Err("native decode object requires transposed ABI1".into());
    }
    if model.prog_t[packet::devbuild::decode_rung_lo(&model.prog_t)..]
        .iter()
        .any(|&m| m == 32)
        && plow_asset::cubin::global_u32(&image, "plow_gemv_transposed_max_rows") != Some(32)
    {
        return Err("native decode object has no B32 capability".into());
    }
    let mut section = apply_projections(model, true, 1)?;
    let mut roles = plow_asset::segment_roles::SegmentRoles::from_bytes(&section.data)?;
    let mut plan = std::collections::BTreeSet::new();
    for p in &mut roles.programs {
        let program = &model.progs[p.index];
        for (segment, role) in p.roles.iter_mut().enumerate() {
            if *role != CUBLASLT {
                continue;
            }
            *role = plow_asset::segment_roles::NATIVE_DECODE_TC;
            let inst = program
                .stream
                .iter()
                .find(|e| e.seg as usize == segment)
                .map(|e| &program.insts[e.inst as usize])
                .ok_or("missing native decode segment")?;
            let [m, n, k] = [inst.i[0], inst.i[1], inst.i[2]];
            plan.insert(
                *plow_asset::segment_roles::NATIVE_DECODE_BF16_SHAPES
                    .iter()
                    .find(|shape| shape[..3] == [m, n, k])
                    .ok_or_else(|| {
                        format!("native decode has no measured BF16 shape M{m}/N{n}/K{k}")
                    })?,
            );
        }
    }
    roles.objects.insert(
        plow_asset::segment_roles::NATIVE_DECODE_TC,
        plow_asset::segment_roles::SegmentObject {
            abi: "gemv_transposed_sm90_bf16_v1".into(),
            file: file.into(),
            sha256: Some(plow_asset::decode_objects::image_sha256(&image)),
            promote_k512: None,
            attention: None,
            gemm: None,
            decode_plan: Some(plan.into_iter().collect()),
        },
    );
    roles.validate_schema()?;
    section.data = serde_json::to_vec(&roles).map_err(|e| e.to_string())?;
    Ok(section)
}

/// Declare the native block-scaled FP8 decode GEMM object (`gemm_fp8_block_sm90.cubin` beside
/// `output`) over the decode rungs' cuBLASLt block-FP8 projections that have a measured plan
/// ([`plow_asset::segment_roles::NATIVE_DECODE_FP8_BLOCK_SHAPES`]); returns the routed segments.
pub(crate) fn apply_fp8_block(
    model: &Model,
    sections: &mut [SectionData],
    output: &std::path::Path,
) -> Result<usize, String> {
    use plow_asset::segment_roles::{
        NATIVE_DECODE_FP8_BLOCK, NATIVE_DECODE_FP8_BLOCK_ABI, NATIVE_DECODE_FP8_BLOCK_SHAPES,
    };
    let file = "gemm_fp8_block_sm90.cubin";
    let section = sections
        .iter_mut()
        .find(|section| section.kind == SECT_METADATA && section.name == SECTION)
        .ok_or("native FP8 block decode requires cuBLASLt decode segments")?;
    let mut roles = SegmentRoles::from_bytes(&section.data)?;
    let decode_lo = packet::devbuild::decode_rung_lo(&model.prog_t);
    let mut plan = std::collections::BTreeSet::new();
    let mut routed = 0;
    for p in roles.programs.iter().filter(|p| p.index >= decode_lo) {
        let program = &model.progs[p.index];
        for (segment, _) in p.roles.iter().enumerate().filter(|(_, &r)| r == CUBLASLT) {
            let inst = program
                .stream
                .iter()
                .find(|e| e.seg as usize == segment)
                .map(|e| &program.insts[e.inst as usize])
                .ok_or("missing cuBLASLt decode segment")?;
            if inst.op != DevOp::GemmFp8 as u16 || inst.i[5] != packet::dev::FP8_BLOCK_GROUP {
                continue;
            }
            if let Some(shape) = NATIVE_DECODE_FP8_BLOCK_SHAPES
                .iter()
                .find(|shape| shape[..3] == [inst.i[0], inst.i[1], inst.i[2]])
            {
                plan.insert(*shape);
                routed += 1;
            }
        }
    }
    if routed == 0 {
        return Err("native FP8 block decode has no measured block-FP8 decode shape".into());
    }
    let path = output
        .parent()
        .unwrap_or_else(|| std::path::Path::new("."))
        .join(file);
    let image = std::fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    if plow_asset::cubin::global_u32(&image, "plow_gemm_fp8_block_abi") != Some(1)
        || plow_asset::cubin::global_u32(&image, "plow_gemm_fp8_block_max_rows")
            != Some(plow_asset::segment_roles::NATIVE_DECODE_FP8_BLOCK_MAX_ROWS)
        || plow_asset::cubin::inspect(&image).is_none_or(|i| i.sm != 90)
    {
        return Err("native FP8 block decode object requires ABI1 sm_90a".into());
    }
    roles.objects.insert(
        NATIVE_DECODE_FP8_BLOCK,
        plow_asset::segment_roles::SegmentObject {
            abi: NATIVE_DECODE_FP8_BLOCK_ABI.into(),
            file: file.into(),
            sha256: Some(plow_asset::decode_objects::image_sha256(&image)),
            promote_k512: None,
            attention: None,
            gemm: None,
            decode_plan: Some(plan.into_iter().collect()),
        },
    );
    roles.validate_schema()?;
    section.data = serde_json::to_vec(&roles).map_err(|e| e.to_string())?;
    Ok(routed)
}

fn apply_program(model: &mut Model, index: usize, head: bool) -> Result<Vec<u8>, String> {
    let dependencies = plow_asset::program::with_model(model, |packet| {
        plow_asset::splitk::dependencies(&packet.programs[index])
    })?;
    let old = &model.progs[index];
    let mut placement: Vec<_> = old
        .insts
        .iter()
        .map(|d| vec![u32::MAX; d.blocks as usize])
        .collect();
    for cu in 0..model.n_cu as usize {
        let offset = old.stream_ofs[cu] as usize;
        for entry in &old.stream[offset..offset + old.stream_len[cu] as usize] {
            placement[entry.inst as usize][entry.slice as usize] = cu as u32;
        }
    }
    let mut builder = Builder::new(model.n_cu);
    builder.force_uniseg();
    // The runtime's library segments need an instruction-major queue.
    builder.set_gq_order_asap(false);
    builder.adopt_tensors(model.tensors.clone());
    let mut projections = Vec::new();
    for (pc, inst) in old.insts.iter().enumerate() {
        let fp8 = matches!(DevOp::from_u16(inst.op), Some(DevOp::GemmFp8));
        let selected = (inst.op == DevOp::Gemv as u16 || fp8) && {
            let name = &model.tensors[inst.t[2] as usize].name;
            name.contains(".layers.")
                // The DSpark context tail's per-tap projections (dspark.rs) share the rung's M.
                || name.contains("dspark.fc.")
                || name.contains("hyper_connection_mixer.")
                || (head
                    && (name.ends_with("lm_head.weight")
                        || name.ends_with("embed_tokens.weight")
                        || name.ends_with("per_layer_model_projection.weight")))
        };
        if selected
            && (!(1..=plow_asset::segment_roles::CUBLASLT_DECODE_MAX_ROWS).contains(&inst.i[0])
                || inst.i[0] != model.prog_t[index]
                || inst.i[1] == 0
                || inst.i[2] == 0
                || inst.i[3..].iter().any(|&v| v != 0)
                || (fp8
                    && (inst.t[..5].contains(&packet::dev::TENSOR_NONE) || inst.t[3] == inst.t[4])))
        {
            return Err("cuBLASLt requires ordinary BF16 or scaled FP8 projection operands".into());
        }
        let deps: Vec<_> = dependencies[pc].iter().map(|&d| d as u32).collect();
        let counter = builder.emit(
            DevOp::from_u16(inst.op).ok_or("unknown dense opcode")?,
            placement[pc].clone(),
            &deps,
            |d| {
                d.t = inst.t;
                d.i = inst.i;
                d.f = inst.f;
                d.j = inst.j;
            },
        );
        assert_eq!(counter as usize, pc);
        if selected {
            builder.isolate(counter);
            projections.push(pc);
        }
    }
    if projections.is_empty() {
        return Err("no eligible dense decode projections".into());
    }
    let program = builder.finish();
    if !old
        .insts
        .iter()
        .zip(&program.insts)
        .all(|(a, b)| a.pack() == b.pack())
    {
        return Err("cuBLASLt segmentation changed instruction operands".into());
    }
    let mut roles = vec![INTERPRETER; program.gq_seg_ofs.len() - 1];
    for pc in projections {
        let segment = program
            .stream
            .iter()
            .find(|e| e.inst as usize == pc)
            .ok_or("missing projection stream")?
            .seg as usize;
        if !program
            .stream
            .iter()
            .all(|e| (e.inst as usize == pc) == (e.seg as usize == segment))
        {
            return Err("projection was not isolated".into());
        }
        roles[segment] = CUBLASLT;
    }
    model.progs[index] = program;
    Ok(roles)
}

/// One packet instruction the CUDA runtime serves as a cuBLASLt projection: the routed
/// instruction of a [`CUBLASLT`] segment (`projection_segments` in plowrt). Ordered and
/// deduplicated, so every layer's copy of a shape collapses to one entry per rung.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct LtShape {
    pub decode: bool,
    pub rows: u32,
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub fp8: bool,
}

impl LtShape {
    pub(crate) fn json(&self) -> serde_json::Value {
        serde_json::json!({
            "phase": if self.decode { "decode" } else { "prefill" },
            "rows": self.rows, "m": self.m, "n": self.n, "k": self.k,
            "dtype": if self.fp8 { "e4m3" } else { "bf16" },
        })
    }
}

fn final_roles(sections: &[SectionData]) -> Option<SegmentRoles> {
    sections
        .iter()
        .find(|section| section.kind == SECT_METADATA && section.name == SECTION)
        .and_then(|section| SegmentRoles::from_bytes(&section.data).ok())
}

/// The cuBLASLt projection shapes of the emitted packet, read back from its final segment roles.
pub(crate) fn lt_shapes(model: &Model, sections: &[SectionData]) -> Vec<LtShape> {
    let Some(roles) = final_roles(sections) else {
        return Vec::new();
    };
    let decode_lo = packet::devbuild::decode_rung_lo(&model.prog_t);
    let mut shapes = std::collections::BTreeSet::new();
    for program in &roles.programs {
        let Some(prog) = model.progs.get(program.index) else {
            continue;
        };
        for (segment, &role) in program.roles.iter().enumerate() {
            if role != CUBLASLT {
                continue;
            }
            let Some(op) = prog
                .gq_seg_ofs
                .get(segment)
                .and_then(|&lo| prog.gq_stream.get(lo as usize))
                .and_then(|entry| prog.insts.get(entry.inst as usize))
            else {
                continue;
            };
            if let Some(g) = library_gemm(&op.pack()) {
                shapes.insert(LtShape {
                    decode: true,
                    rows: g.m,
                    m: g.m,
                    n: g.n,
                    k: g.k,
                    fp8: false,
                });
                continue;
            }
            let fp8 = match DevOp::from_u16(op.op) {
                Some(DevOp::GemmFp8 | DevOp::GemmMedFp8 | DevOp::GemmSmallFp8) => true,
                Some(DevOp::Gemv | DevOp::Gemm | DevOp::GemmMed | DevOp::GemmSmall) => false,
                _ => continue,
            };
            shapes.insert(LtShape {
                decode: program.index >= decode_lo,
                rows: packet::devbuild::program_rows(model.prog_t[program.index]),
                m: op.i[0],
                n: op.i[1],
                k: op.i[2],
                fp8,
            });
        }
    }
    shapes.into_iter().collect()
}

/// `build.json` `runtime_requires`: the runtime contract, and the oldest cuBLASLt that serves
/// every library route the packet emits (grouped MoE 13.4, FP8 projections 12.9, BF16 12.0).
pub(crate) fn runtime_requires(model: &Model, sections: &[SectionData]) -> serde_json::Value {
    use plow_asset::segment_roles::{CUBLASLT_BF16_MIN, CUBLASLT_FP8_MIN, CUBLASLT_GROUPED_MIN};
    let grouped = final_roles(sections).is_some_and(|roles| {
        roles.programs.iter().any(|p| {
            p.roles
                .iter()
                .any(|&r| r == MOE_PREFILL_CUBLASLT || r == MOE_DECODE_CUBLASLT)
        })
    });
    let shapes = lt_shapes(model, sections);
    let cublaslt = if grouped {
        Some(CUBLASLT_GROUPED_MIN)
    } else if shapes.iter().any(|s| s.fp8) {
        Some(CUBLASLT_FP8_MIN)
    } else if !shapes.is_empty() {
        Some(CUBLASLT_BF16_MIN)
    } else {
        None
    };
    let block_fp8 = model.progs.iter().flat_map(|p| &p.insts).any(|d| {
        let gemm = [DevOp::GemmFp8, DevOp::GemmMedFp8, DevOp::GemmSmallFp8]
            .iter()
            .any(|&op| d.op == op as u16);
        (gemm && d.i[5] == packet::dev::FP8_BLOCK_GROUP)
            || (d.op == DevOp::QuantFp8 as u16 && d.i[3] == packet::dev::FP8_BLOCK_GROUP)
    });
    let concat = model
        .tensors
        .iter()
        .any(|t| t.name.starts_with(packet::names::CONCAT_PREFIX))
        || sections
            .iter()
            .any(|s| s.name == plow_asset::derived_weights::SECTION)
        || model.progs.iter().flat_map(|p| &p.insts).any(|d| {
            d.op == DevOp::GluPitched as u16
                || (d.op == DevOp::QwenQGateSplit as u16 && d.i[3] != 0)
                || (d.op == DevOp::QwenHeadNormRope as u16 && d.j[1] != 0)
                || ([
                    DevOp::QwenGdnConv,
                    DevOp::QwenGdnConvPrefill,
                    DevOp::QwenGatedNorm,
                ]
                .iter()
                .any(|&op| d.op == op as u16)
                    && d.j[1] != 0)
        });
    let native_fp8 = final_roles(sections).is_some_and(|roles| {
        roles
            .objects
            .contains_key(&plow_asset::segment_roles::NATIVE_DECODE_FP8_BLOCK)
    });
    let contract = if native_fp8 {
        plow_asset::RUNTIME_CONTRACT_FP8_BLOCK_NATIVE
    } else if concat {
        plow_asset::RUNTIME_CONTRACT_CONCAT
    } else if block_fp8 {
        plow_asset::RUNTIME_CONTRACT_FP8_BLOCK
    } else {
        plow_asset::RUNTIME_CONTRACT_BASE
    };
    let mut out = serde_json::json!({ "plowrt_contract": contract });
    if let Some(version) = cublaslt {
        out["cublaslt"] = version.into();
    }
    out
}

/// The packet shapes a stored row serves (`device::cuda::lt::StoredAlgo` in plowrt): `(m, n_i, k)`
/// for each instruction N in `ns` (default `[n]`).
fn row_shapes(row: &serde_json::Value) -> Vec<(u32, u32, u32)> {
    let field = |key: &str| row[key].as_u64().unwrap_or(0) as u32;
    let (m, n, k) = (field("m"), field("n"), field("k"));
    match row["ns"].as_array() {
        Some(ns) if !ns.is_empty() => ns
            .iter()
            .map(|v| (m, v.as_u64().unwrap_or(0) as u32, k))
            .collect(),
        _ => vec![(m, n, k)],
    }
}

/// Copy every tune-store cuBLASLt row that serves one of the packet's BF16 projection `shapes`
/// into `<out>/cublaslt_algos.jsonl`, the table plowrt pins (`PLOW_LT_ALGOS`).
///
/// The store is `<tunedb_root>/nvidia/<profile>/<sku>/cublaslt_algos.jsonl`, written by
/// `campaign.py probe` from `plowrt --lt-algos-write`. A row is keyed `(m, n, k, pair, rows)` and is
/// selected when one of its served shapes ([`row_shapes`]) is a packet shape. Over-inclusion is
/// safe: the runtime re-validates each entry with `cublasLtMatmulAlgoCheck` and falls back to its
/// heuristic, so a row from another cell of the same architecture can at worst cost the
/// load-time re-selection it would have paid anyway. FP8 projections are not stored: cuBLASLt
/// returns one heuristic candidate for their descriptor (`tuning/README.md`).
/// Returns how many rows were packetized; `Ok(0)` when the store has none for the packet.
pub(crate) fn packetize_algo_table(
    shapes: &[LtShape],
    profile: &str,
    tune_root: &std::path::Path,
    out: &std::path::Path,
) -> Result<usize, String> {
    let wanted: std::collections::BTreeSet<_> = shapes
        .iter()
        .filter(|s| !s.fp8)
        .map(|s| (s.m, s.n, s.k))
        .collect();
    if wanted.is_empty() {
        return Ok(0);
    }
    let Ok(cells) = std::fs::read_dir(tune_root.join("nvidia").join(profile)) else {
        return Ok(0);
    };
    let mut tables: Vec<_> = cells
        .flatten()
        .map(|cell| cell.path().join("cublaslt_algos.jsonl"))
        .filter(|table| table.is_file())
        .collect();
    tables.sort();
    let mut rows: std::collections::BTreeMap<(u64, u64, u64, bool, String), String> =
        Default::default();
    for table in tables {
        let text =
            std::fs::read_to_string(&table).map_err(|e| format!("{}: {e}", table.display()))?;
        for line in text.lines().filter(|l| !l.trim().is_empty()) {
            let row: serde_json::Value =
                serde_json::from_str(line).map_err(|e| format!("{}: {e}", table.display()))?;
            if row["dtype"] != "bf16" || !row_shapes(&row).iter().any(|s| wanted.contains(s)) {
                continue;
            }
            let field = |key: &str| row[key].as_u64().unwrap_or(0);
            let key = (
                field("m"),
                field("n"),
                field("k"),
                row["pair"] == true,
                row["rows"].to_string(),
            );
            // Later cells and rows override earlier ones for the same key; the runtime's
            // AlgoCheck decides whether the row applies to the GPU it runs on.
            rows.insert(key, line.to_string());
        }
    }
    if rows.is_empty() {
        return Ok(0);
    }
    let dir = if out.is_dir() {
        out
    } else {
        out.parent().unwrap_or(out)
    };
    let path = dir.join("cublaslt_algos.jsonl");
    let text: String = rows.values().map(|l| format!("{l}\n")).collect();
    std::fs::write(&path, text).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(rows.len())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn model() -> Model {
        model_rows(&[128, 8])
    }

    fn model_rows(widths: &[u32]) -> Model {
        let mut programs = Vec::new();
        let mut tensors = Vec::new();
        for &rows in widths {
            let mut b = Builder::new(2);
            b.force_uniseg();
            let input = b.tensor("act.x", 128 * 64 * 2);
            let weight = b.tensor("model.layers.0.mlp.down_proj.weight", 64 * 64 * 2);
            let output = b.tensor("act.y", 128 * 64 * 2);
            let head = b.tensor("lm_head.weight", 64 * 64 * 2);
            let ready = b.emit(DevOp::Nop, vec![0, 1], &[], |_| {});
            let projection = b.emit(DevOp::Gemv, vec![0, 1], &[ready], |d| {
                d.t[..3].copy_from_slice(&[output, input, weight]);
                d.i[..3].copy_from_slice(&[rows, 64, 64]);
            });
            b.emit(DevOp::Gemv, vec![0, 1], &[projection], |d| {
                d.t[..3].copy_from_slice(&[input, output, head]);
                d.i[..3].copy_from_slice(&[rows, 64, 64]);
            });
            tensors = b.tensors();
            programs.push(b.finish());
        }
        Model {
            n_cu: 2,
            target: 0,
            tensors,
            progs: programs,
            prog_t: widths.to_vec(),
            gen: Vec::new(),
            kv_row_insts: vec![1],
        }
    }

    /// Body and head projections at measured native decode shapes.
    fn native_model(widths: &[u32]) -> Model {
        let mut model = model_rows(widths);
        for program in &mut model.progs {
            program.insts[1].i[1..3].copy_from_slice(&[512, 3840]);
            program.insts[2].i[1..3].copy_from_slice(&[262144, 3840]);
        }
        model
    }

    fn prefill_model() -> Model {
        let widths = [1, 64, 128, 256, 512, 1024, 1];
        let mut model = model_rows(&widths);
        for program in &mut model.progs[..6] {
            let rows = program.insts[1].i[0];
            program.insts[1].op = DevOp::Gemm as u16;
            program.insts[1].i[..].copy_from_slice(&[rows, 3840, 15360, 0, 0, 0, 7, 8]);
            program.insts[2].op = DevOp::GemmMed as u16;
            program.insts[2].i[..].copy_from_slice(&[rows, 3840, 8192, 0, 0, 0, 9, 10]);
        }
        let extent = 3840u64 * 15360 * 2;
        for tensor in &mut model.tensors {
            tensor.bytes = extent;
        }
        model
    }

    #[test]
    fn route_prologue_rejects_the_norm_weight_offset() {
        let none = packet::dev::TENSOR_NONE;
        let mut insts = [
            DevOp::RmsNorm,
            DevOp::MoeRouterGemmaPf,
            DevOp::MoeAlignGemmaPf,
            DevOp::QuantFp8,
            DevOp::MoeGroupGluGemmaPfW8a8,
        ]
        .map(|op| DevInst {
            op: op as u16,
            t: [none; 8],
            ..Default::default()
        });
        let [norm, router, align, quant, glu] = &mut insts;
        glu.t[..6].copy_from_slice(&[0, 1, 2, 3, 4, 9]);
        glu.i[..3].copy_from_slice(&[704, 2816, 128]);
        norm.t[..3].copy_from_slice(&[16, 17, 18]);
        norm.i[..2].copy_from_slice(&[1024, 2816]);
        router.t[0] = 8;
        router.i[..4].copy_from_slice(&[2816, 128, 8, 1024]);
        align.t[..3].copy_from_slice(&[3, 8, 4]);
        align.i[..3].copy_from_slice(&[1024, 128, 8]);
        quant.t[..3].copy_from_slice(&[1, 16, 9]);
        quant.i[..2].copy_from_slice(&[1024, 2816]);
        assert!(is_w8a8_route_prologue(&insts));
        insts[0].i[7] = 1;
        assert!(!is_w8a8_route_prologue(&insts));
    }

    #[test]
    fn fp8_prefill_requires_both_scale_vectors_and_keeps_native_down() {
        let mut model = prefill_model();
        for _ in 0..2 {
            let mut tensor = model.tensors[0].clone();
            tensor.bytes = 15360 * 4;
            model.tensors.push(tensor);
        }
        let scale = model.tensors.len() as u32 - 2;
        let mut op = model.progs[2].insts[1].clone();
        op.op = DevOp::GemmFp8 as u16;
        op.t[3] = scale;
        op.t[4] = scale + 1;
        assert!(prefill_eligible(&model, &op, 128, "sm90a"));
        assert!(prefill_eligible(
            &model,
            &op,
            packet::devbuild::packed_prefill_program_t(128),
            "sm90a"
        ));
        op.t[3] = packet::dev::TENSOR_NONE;
        assert!(!prefill_eligible(&model, &op, 128, "sm90a"));
        op.t[3] = scale;
        op.i[0] = 2048;
        assert!(!prefill_eligible(&model, &op, 2048, "sm90a"));
        op.i[0] = 1024;
        assert!(prefill_eligible(&model, &op, 1024, "sm90a"));
        model.tensors[scale as usize].bytes = 1024 * 4 - 1;
        assert!(!prefill_eligible(&model, &op, 1024, "sm90a"));
    }

    #[test]
    fn routes_only_the_wide_rungs() {
        let mut m = model_rows(&[128, 8, 64]);
        let narrow = m.progs[1].to_blob();
        let metadata = apply_projections(&mut m, false, 16).unwrap();
        let roles = plow_asset::segment_roles::SegmentRoles::from_bytes(&metadata.data).unwrap();
        assert_eq!(roles.programs.len(), 1);
        assert_eq!(roles.programs[0].index, 2);
        assert_eq!(m.progs[1].to_blob(), narrow);
    }

    #[test]
    fn isolates_body_projection_without_changing_math_or_dependencies() {
        let mut m = model();
        let prefill = m.progs[0].to_blob();
        let insts: Vec<_> = m.progs[1].insts.iter().map(|d| d.pack()).collect();
        let deps = plow_asset::program::with_model(&m, |p| {
            plow_asset::splitk::dependencies(&p.programs[1])
        })
        .unwrap();
        let metadata = apply(&mut m).unwrap();
        let roles = plow_asset::segment_roles::SegmentRoles::from_bytes(&metadata.data).unwrap();
        assert_eq!(roles.programs[0].index, 1);
        assert_eq!(
            roles.programs[0].roles,
            [INTERPRETER, CUBLASLT, INTERPRETER]
        );
        assert_eq!(m.progs[0].to_blob(), prefill);
        assert_eq!(
            m.progs[1]
                .insts
                .iter()
                .map(|d| d.pack())
                .collect::<Vec<_>>(),
            insts
        );
        assert_eq!(m.kv_row_insts, [1]);
        // The dependency checker accepts one window; erase only the segment labels.
        let program = &mut m.progs[1];
        program.gq_seg_ofs = vec![0, program.gq_stream.len() as u32];
        for entry in program.stream.iter_mut().chain(&mut program.gq_stream) {
            entry.seg = 0;
        }
        let after = plow_asset::program::with_model(&m, |p| {
            plow_asset::splitk::dependencies(&p.programs[1])
        })
        .unwrap();
        assert_eq!(after, deps);
    }

    #[test]
    fn native_object_is_hash_bound_and_does_not_declare_library_roles() {
        let directory =
            std::env::temp_dir().join(format!("plow-native-role-{}", std::process::id()));
        std::fs::create_dir_all(&directory).unwrap();
        let image = plow_asset::cubin::synthetic_elf(
            "plow_gemv_bf16_m8_bk128_s3",
            &[
                ("plow_gemv_transposed_abi", 1),
                ("plow_gemv_transposed_block", 128),
            ],
            90,
        );
        std::fs::write(directory.join("gemv_sm90_transposed.cubin"), &image).unwrap();
        let mut unmeasured = model();
        assert!(apply_native(&mut unmeasured, &directory.join("model.pkt"))
            .err()
            .expect("unmeasured shape")
            .contains("no measured BF16 shape M8/N64/K64"));
        let mut m = native_model(&[128, 8]);
        let section = apply_native(&mut m, &directory.join("model.pkt")).unwrap();
        let metadata = plow_asset::segment_roles::SegmentRoles::from_bytes(&section.data).unwrap();
        assert_eq!(
            metadata.programs[0].roles,
            [
                0,
                plow_asset::segment_roles::NATIVE_DECODE_TC,
                plow_asset::segment_roles::NATIVE_DECODE_TC
            ]
        );
        assert_eq!(
            metadata.objects[&plow_asset::segment_roles::NATIVE_DECODE_TC].sha256,
            Some(plow_asset::decode_objects::image_sha256(&image))
        );
        assert_eq!(
            metadata.objects[&plow_asset::segment_roles::NATIVE_DECODE_TC].decode_plan,
            Some(vec![[8, 512, 3840, 256, 8], [8, 262144, 3840, 256, 1]])
        );
        let mut wide = native_model(&[128, 1, 16, 32]);
        assert!(apply_native(&mut wide, &directory.join("model.pkt"))
            .err()
            .expect("missing B32 capability")
            .contains("B32 capability"));
        let mut prefill_32 = native_model(&[32, 128, 1, 16]);
        assert!(apply_native(&mut prefill_32, &directory.join("model.pkt")).is_ok());
        let wide_image = plow_asset::cubin::synthetic_elf(
            "plow_gemv_bf16_m32_bk128_s3",
            &[
                ("plow_gemv_transposed_abi", 1),
                ("plow_gemv_transposed_block", 128),
                ("plow_gemv_transposed_max_rows", 32),
            ],
            90,
        );
        std::fs::write(directory.join("gemv_sm90_transposed.cubin"), &wide_image).unwrap();
        assert!(apply_native(&mut wide, &directory.join("model.pkt")).is_ok());
        std::fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn fp8_block_object_plans_measured_block_projections_only() {
        use plow_asset::segment_roles::NATIVE_DECODE_FP8_BLOCK;
        let directory =
            std::env::temp_dir().join(format!("plow-fp8-block-role-{}", std::process::id()));
        std::fs::create_dir_all(&directory).unwrap();
        let output = directory.join("model.pkt");
        let mut m = model();
        let section = apply_projections(&mut m, false, 1).unwrap();
        let block = |m: &mut Model, n: u32| {
            let d = &mut m.progs[1].insts[1];
            d.op = DevOp::GemmFp8 as u16;
            d.i[..3].copy_from_slice(&[8, n, 5120]);
            d.i[5] = packet::dev::FP8_BLOCK_GROUP;
        };
        block(&mut m, 16384);
        let mut sections = vec![section];
        assert!(apply_fp8_block(&m, &mut sections, &output)
            .unwrap_err()
            .contains("gemm_fp8_block_sm90.cubin"));
        let image = |abi: u32| {
            plow_asset::cubin::synthetic_elf(
                "plow_gemm_fp8_block_reduce",
                &[
                    ("plow_gemm_fp8_block_abi", abi),
                    ("plow_gemm_fp8_block_max_rows", 32),
                ],
                90,
            )
        };
        let path = directory.join("gemm_fp8_block_sm90.cubin");
        std::fs::write(&path, image(2)).unwrap();
        assert!(apply_fp8_block(&m, &mut sections, &output)
            .unwrap_err()
            .contains("ABI1"));
        std::fs::write(&path, image(1)).unwrap();
        assert_eq!(apply_fp8_block(&m, &mut sections, &output), Ok(1));
        let roles = SegmentRoles::from_bytes(&sections[0].data).unwrap();
        let object = &roles.objects[&NATIVE_DECODE_FP8_BLOCK];
        assert_eq!(object.decode_plan, Some(vec![[8, 16384, 5120, 73, 1]]));
        assert_eq!(
            object.sha256,
            Some(plow_asset::decode_objects::image_sha256(&image(1)))
        );
        assert_eq!(
            runtime_requires(&m, &sections)["plowrt_contract"],
            plow_asset::RUNTIME_CONTRACT_FP8_BLOCK_NATIVE
        );
        let mut unmeasured = model();
        let mut sections = vec![apply_projections(&mut unmeasured, false, 1).unwrap()];
        block(&mut unmeasured, 4096);
        assert!(apply_fp8_block(&unmeasured, &mut sections, &output)
            .unwrap_err()
            .contains("no measured"));
        std::fs::remove_dir_all(directory).unwrap();
    }

    /// A speech step's wide multiplies take the route, its narrow ones do not, and neither an
    /// instruction nor a counter changes: the packet still runs on the interpreter alone.
    #[test]
    fn speech_gemms_take_the_library_role_from_the_row_threshold() {
        use packet::dev::{
            SPEECH_GEMM_PATH_ACT_IN, SPEECH_GEMM_PATH_ACT_OUT, SPEECH_GEMM_PATH_BF16,
        };
        use packet::typed_abi::SpeechQ8GemmArgs;
        let mut b = Builder::new(4);
        let [x, h, wide, weight, bias] =
            ["act.x", "act.h", "act.wide", "w.w", "w.b"].map(|n| b.tensor(n, 1 << 20));
        let gemm = |b: &mut Builder, dep: Option<u32>, m, activation, residual, bias| {
            let deps: Vec<u32> = dep.into_iter().collect();
            let out = if activation == 3 { wide } else { h };
            b.emit(DevOp::Q8GemmF32, b.all(), &deps, |d| {
                SpeechQ8GemmArgs {
                    out,
                    x,
                    weight,
                    bias,
                    residual,
                    dyn_state: None,
                    m,
                    n: 64,
                    k: 128,
                    activation,
                    a_row0: 0,
                    weight_stride: 0,
                    column_offset: 0,
                    path: SPEECH_GEMM_PATH_BF16
                        | SPEECH_GEMM_PATH_ACT_IN
                        | SPEECH_GEMM_PATH_ACT_OUT,
                }
                .apply(d)
            })
        };
        let first = gemm(&mut b, None, 88, 0, None, None);
        let gated = gemm(&mut b, Some(first), 88, 3, None, None);
        let added = gemm(&mut b, Some(gated), 88, 0, Some((h, 1.0)), None);
        let biased = gemm(&mut b, Some(added), 88, 0, None, Some(bias));
        let other = gemm(&mut b, Some(biased), 88, 0, Some((x, 1.0)), None);
        gemm(&mut b, Some(other), 22, 0, None, None);
        let tensors = b.tensors();
        let mut m = Model {
            n_cu: 4,
            target: 0,
            tensors,
            progs: vec![b.finish()],
            kv_row_insts: Vec::new(),
            prog_t: vec![0],
            gen: Vec::new(),
        };
        let state = |p: &packet::devbuild::Program| {
            let insts: Vec<_> = p.insts.iter().map(|d| d.pack()).collect();
            (insts, p.waits.clone(), p.succs.clone())
        };
        let before = state(&m.progs[0]);
        let mut sections = Vec::new();
        assert_eq!(apply_speech(&mut m, &mut sections, "sm_90a", 88), Ok(0));
        assert_eq!(apply_speech(&mut m, &mut sections, "sm_89", 88), Ok(3));
        let roles = SegmentRoles::from_bytes(&sections[0].data).unwrap();
        assert_eq!(
            roles.programs[0].roles,
            [CUBLASLT, CUBLASLT, CUBLASLT, INTERPRETER]
        );
        assert!(state(&m.progs[0]) == before);
        let shapes: Vec<_> = lt_shapes(&m, &sections)
            .into_iter()
            .map(|s| (s.m, s.n, s.k))
            .collect();
        assert_eq!(shapes, [(88, 64, 128), (88, 128, 128)]);
        assert_eq!(runtime_requires(&m, &sections)["cublaslt"], "12.0");
    }

    #[test]
    fn native_decode_rejects_unmeasured_batch_before_object_loading() {
        let mut m = model_rows(&[128, 64]);
        let error = apply_native(&mut m, std::path::Path::new("missing/model.pkt"))
            .err()
            .expect("unmeasured batch");
        assert!(error.contains("measured B1/B2/B4/B8/B16"));
    }

    #[test]
    fn emits_each_decode_width_and_rejects_nonordinary_operands() {
        let mut ladder = model_rows(&[128, 1, 4, 8]);
        let metadata = apply(&mut ladder).unwrap();
        let metadata = plow_asset::segment_roles::SegmentRoles::from_bytes(&metadata.data).unwrap();
        assert_eq!(metadata.programs.len(), 3);
        for (index, program) in metadata.programs.iter().enumerate() {
            assert_eq!(program.index, index + 1);
            assert_eq!(program.roles, [INTERPRETER, CUBLASLT, INTERPRETER]);
        }
        let mut m = model();
        m.prog_t = vec![1, 8];
        assert!(apply(&mut m).err().unwrap().contains("ordinary BF16"));
        let mut m = model();
        m.progs[1].insts[1].i[4] = 1;
        assert!(apply(&mut m).err().unwrap().contains("ordinary BF16"));
    }

    #[test]
    fn lt_shapes_packetize_the_rows_that_serve_them() {
        let mut ladder = model_rows(&[128, 1, 4, 8]);
        let sections = vec![apply(&mut ladder).unwrap()];
        let shapes = lt_shapes(&ladder, &sections);
        assert_eq!(
            shapes
                .iter()
                .map(|s| (s.decode, s.rows, s.m, s.n, s.k, s.fp8))
                .collect::<Vec<_>>(),
            [
                (true, 1, 1, 64, 64, false),
                (true, 4, 4, 64, 64, false),
                (true, 8, 8, 64, 64, false)
            ]
        );
        assert_eq!(
            runtime_requires(&ladder, &sections),
            serde_json::json!({"plowrt_contract": plow_asset::RUNTIME_CONTRACT_BASE, "cublaslt": "12.0"})
        );
        assert_eq!(
            runtime_requires(&ladder, &[]),
            serde_json::json!({"plowrt_contract": plow_asset::RUNTIME_CONTRACT_BASE})
        );
        // A block-scaled activation quant alone needs the block contract.
        let saved = ladder.progs[0].insts[0].clone();
        ladder.progs[0].insts[0].op = DevOp::QuantFp8 as u16;
        ladder.progs[0].insts[0].i[3] = packet::dev::FP8_BLOCK_GROUP;
        assert_eq!(
            runtime_requires(&ladder, &[])["plowrt_contract"],
            plow_asset::RUNTIME_CONTRACT_FP8_BLOCK
        );
        // A derived-weights section, a cat/ tensor or GluPitched alone needs the concat contract.
        let derived = SectionData {
            kind: SECT_METADATA,
            name: plow_asset::derived_weights::SECTION.into(),
            data: Vec::new(),
        };
        assert_eq!(
            runtime_requires(&ladder, &[derived])["plowrt_contract"],
            plow_asset::RUNTIME_CONTRACT_CONCAT
        );
        ladder.progs[0].insts[0].op = DevOp::GluPitched as u16;
        assert_eq!(
            runtime_requires(&ladder, &[])["plowrt_contract"],
            plow_asset::RUNTIME_CONTRACT_CONCAT
        );
        // So does a pitched q|gate split or head-norm source; their legacy forms do not.
        let mut pitched = |op: DevOp, i3: u32, j1: u32| {
            ladder.progs[0].insts[0] = saved.clone();
            ladder.progs[0].insts[0].op = op as u16;
            (ladder.progs[0].insts[0].i[3], ladder.progs[0].insts[0].j[1]) = (i3, j1);
            runtime_requires(&ladder, &[])["plowrt_contract"].clone()
        };
        let concat = serde_json::json!(plow_asset::RUNTIME_CONTRACT_CONCAT);
        assert_eq!(pitched(DevOp::QwenQGateSplit, 14336, 0), concat);
        assert_eq!(
            pitched(DevOp::QwenHeadNormRope, 0, 14336 | 12288 << 16),
            concat
        );
        assert_ne!(pitched(DevOp::QwenQGateSplit, 0, 0), concat);
        assert_ne!(pitched(DevOp::QwenHeadNormRope, 0, 0), concat);
        ladder.progs[0].insts[0] = saved;
        let root = std::env::temp_dir().join(format!("devgen-lt-store-{}", std::process::id()));
        let out = root.join("out");
        let cell = root.join("nvidia/sm_90a/h100-sxm5");
        std::fs::create_dir_all(&out).unwrap();
        std::fs::create_dir_all(&cell).unwrap();
        let rows = [
            r#"{"m":8,"n":64,"k":64,"dtype":"bf16","gpu":"H100","algo":[],"workspace":0,"matmul_us":1}"#,
            r#"{"m":4,"n":96,"k":64,"dtype":"bf16","ns":[64,32],"gpu":"H100","algo":[],"workspace":0,"matmul_us":1}"#,
            r#"{"m":8,"n":64,"k":64,"dtype":"bf16","pair":true,"gpu":"H100","algo":[],"workspace":0,"matmul_us":1}"#,
            r#"{"m":2,"n":64,"k":64,"dtype":"bf16","gpu":"H100","algo":[],"workspace":0,"matmul_us":1}"#,
            r#"{"m":1,"n":64,"k":64,"dtype":"e4m3","gpu":"H100","algo":[],"workspace":0,"matmul_us":1}"#,
        ];
        std::fs::write(cell.join("cublaslt_algos.jsonl"), rows.join("\n")).unwrap();
        assert_eq!(packetize_algo_table(&shapes, "sm_90a", &root, &out), Ok(3));
        let table = std::fs::read_to_string(out.join("cublaslt_algos.jsonl")).unwrap();
        assert_eq!(
            table.lines().collect::<Vec<_>>(),
            [rows[1], rows[0], rows[2]]
        );
        assert_eq!(packetize_algo_table(&shapes, "sm_100a", &root, &out), Ok(0));
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn prefill_policy_isolates_two_exact_shapes_for_qualified_rungs() {
        let mut model = prefill_model();
        let decode = model.progs[6].to_blob();
        let insts: Vec<_> = model
            .progs
            .iter()
            .map(|program| program.insts.iter().map(|op| op.pack()).collect::<Vec<_>>())
            .collect();
        let mut sections = Vec::new();
        // 8 since cb5c0719 ("cuda gemm: route measured wide prefill cells") widened the policy
        // with CUBLASLT_PREFILL_WIDE_ROWS; 10 since CUBLASLT_PREFILL_SPEECH_ROWS added the 64 rung.
        assert_eq!(
            apply_prefill(&mut model, &mut sections, "sm_90a").unwrap(),
            10
        );
        assert_eq!(model.progs[6].to_blob(), decode);
        assert_eq!(sections.len(), 1);
        let metadata = SegmentRoles::from_bytes(&sections[0].data).unwrap();
        // Five programs: the fixture's rungs are [1, 64, 128, 256, 512, 1024, 1]; 64 qualifies
        // through CUBLASLT_PREFILL_SPEECH_ROWS, 1024 through CUBLASLT_PREFILL_WIDE_ROWS and the
        // three narrow ones through CUBLASLT_PREFILL_ROWS. Both of the fixture's shapes,
        // (3840, 15360) and (3840, 8192), are in CUBLASLT_PREFILL_GEMMA4_SHAPES.
        assert_eq!(metadata.programs.len(), 5);
        for roles in &metadata.programs {
            let index = roles.index;
            assert!(matches!(model.prog_t[index], 64 | 128 | 256 | 512 | 1024));
            assert_eq!(
                roles.roles.iter().filter(|&&role| role == CUBLASLT).count(),
                2
            );
            for (pc, op) in model.progs[index].insts.iter().enumerate() {
                assert_eq!(op.pack(), insts[index][pc]);
                let segments: std::collections::BTreeSet<_> = model.progs[index]
                    .gq_stream
                    .iter()
                    .filter(|entry| entry.inst as usize == pc)
                    .map(|entry| entry.seg as usize)
                    .collect();
                assert_eq!(segments.len(), 1);
                let role = roles.roles[*segments.iter().next().unwrap()];
                assert_eq!(role == CUBLASLT, pc == 1 || pc == 2);
            }
        }
    }

    #[test]
    fn moe_prefill_isolates_each_grouped_glu_down_pair_as_one_segment() {
        let mut b = Builder::new(2);
        b.force_uniseg();
        let [fug, xn2, ewt, meta, rowtok, part, rowpart, rowgate] = [
            "fug", "xn2", "ewt", "meta", "rowtok", "part", "rowpart", "rowgate",
        ]
        .map(|name| b.tensor(name, 1 << 20));
        let align = b.emit(DevOp::MoeAlignGemmaPf, vec![0], &[], |_| {});
        let glu = b.emit(DevOp::MoeGroupGluGemmaPf, vec![0, 1], &[align], |d| {
            d.t[..5].copy_from_slice(&[fug, xn2, ewt, meta, rowtok]);
            d.i[..3].copy_from_slice(&[704, 2816, 128]);
        });
        let down = b.emit(DevOp::MoeGroupDownGemmaPf, vec![0, 1], &[glu, align], |d| {
            d.t[..6].copy_from_slice(&[part, fug, ewt, meta, rowpart, rowgate]);
            d.i[..3].copy_from_slice(&[2816, 704, 128]);
        });
        b.emit(DevOp::Nop, vec![0, 1], &[down], |_| {});
        let tensors = b.tensors();
        let mut model = Model {
            n_cu: 2,
            target: 0,
            tensors,
            progs: vec![b.finish()],
            prog_t: vec![1024, 1],
            gen: Vec::new(),
            kv_row_insts: Vec::new(),
        };
        let packed: Vec<_> = model.progs[0].insts.iter().map(|op| op.pack()).collect();
        let mut sections = Vec::new();
        assert_eq!(
            apply_moe_prefill(&mut model, &mut sections, "gfx942").unwrap(),
            0
        );
        assert!(sections.is_empty());
        assert_eq!(
            apply_moe_prefill(&mut model, &mut sections, "sm_90a").unwrap(),
            1
        );
        let metadata = SegmentRoles::from_bytes(&sections[0].data).unwrap();
        assert_eq!(
            metadata.programs[0].roles,
            [INTERPRETER, MOE_PREFILL_CUBLASLT, INTERPRETER]
        );
        let program = &model.progs[0];
        assert_eq!(program.gq_seg_ofs, [0, 1, 5, 7]);
        for (pc, op) in program.insts.iter().enumerate() {
            assert_eq!(op.pack(), packed[pc]);
            let expected = [0, 1, 1, 2][pc];
            assert!(program
                .stream
                .iter()
                .chain(&program.gq_stream)
                .filter(|entry| entry.inst as usize == pc)
                .all(|entry| entry.seg == expected));
        }
        // A pair whose operands disagree is left to the interpreter.
        model.progs[0].insts[2].t[1] = xn2;
        assert_eq!(
            apply_moe_prefill(&mut model, &mut Vec::new(), "sm_90a").unwrap(),
            0
        );
    }

    #[test]
    fn moe_decode_takes_the_layer_tail_into_the_routed_segment() {
        // A prefill bucket and one 8-row decode rung: router | align | glu, down, comb, nrn | nop.
        let tail_model = |k: u32| {
            let mut programs = Vec::new();
            let mut tensors = Vec::new();
            for rows in [128u32, 8] {
                let mut b = Builder::new(2);
                b.force_uniseg();
                let [fug, x, tab, ewt, gamma, xn2, meta, rowtok, part, est, rowpart, rowgate] = [
                    "fug", "x", "tab", "ewt", "gamma", "xn2", "meta", "rowtok", "part", "est",
                    "rowpart", "rowgate",
                ]
                .map(|name| b.tensor(name, 1 << 20));
                let [comb, h1, g_pf2, hn, g_po, g_in] =
                    ["comb", "h1", "g_pf2", "hn", "g_po", "g_in"]
                        .map(|name| b.tensor(name, 1 << 20));
                let router = b.emit(DevOp::Nop, vec![0, 1], &[], |_| {});
                let align = b.emit(DevOp::MoeAlignGemmaPf, vec![0], &[router], |d| {
                    d.t[..5].copy_from_slice(&[meta, tab, rowtok, rowpart, rowgate]);
                    d.i[..4].copy_from_slice(&[rows, 128, 8, 8]);
                });
                let glu = b.emit(DevOp::MoeExpertGluNormGemma, vec![0, 1], &[align], |d| {
                    d.t.copy_from_slice(&[fug, x, tab, ewt, gamma, xn2, meta, rowtok]);
                    d.i.copy_from_slice(&[8, 704, 2816, 128, 0, rows, 8, 0]);
                });
                let down = b.emit(DevOp::MoeExpertDownGemma, vec![0, 1], &[glu], |d| {
                    d.t.copy_from_slice(&[part, fug, tab, ewt, est, meta, rowpart, rowgate]);
                    d.i.copy_from_slice(&[8, 2816, 704, 128, 0, rows, 8, 0]);
                });
                let c = b.emit(DevOp::MoeCombineNormGemma, vec![0, 1], &[down], |d| {
                    d.t[..4].copy_from_slice(&[comb, part, h1, g_pf2]);
                    d.i[..3].copy_from_slice(&[2816, k, rows]);
                });
                let n = b.emit(DevOp::NormResidualNorm, vec![0, 1], &[c], |d| {
                    d.t[..6].copy_from_slice(&[hn, x, x, comb, g_po, g_in]);
                    d.i[..2].copy_from_slice(&[rows, 2816]);
                });
                b.emit(DevOp::Nop, vec![0, 1], &[n], |_| {});
                tensors = b.tensors();
                programs.push(b.finish());
            }
            Model {
                n_cu: 2,
                target: 0,
                tensors,
                progs: programs,
                prog_t: vec![128, 8],
                gen: Vec::new(),
                kv_row_insts: Vec::new(),
            }
        };
        for (k, segs) in [(8, [0, 0, 1, 1, 1, 1, 2]), (4, [0, 0, 1, 1, 2, 2, 2])] {
            let mut model = tail_model(k);
            assert_eq!(
                apply_moe_decode(&mut model, &mut Vec::new(), "sm_90a", 8).unwrap(),
                1
            );
            let program = &model.progs[1];
            for (pc, expected) in segs.into_iter().enumerate() {
                assert!(program
                    .stream
                    .iter()
                    .chain(&program.gq_stream)
                    .filter(|entry| entry.inst as usize == pc)
                    .all(|entry| entry.seg == expected));
            }
        }
    }

    #[test]
    fn moe_decode_isolates_the_grouped_pair_on_rungs_at_the_threshold() {
        let widths = [128u32, 4, 8];
        let mut programs = Vec::new();
        let mut tensors = Vec::new();
        for &rows in &widths {
            let mut b = Builder::new(2);
            b.force_uniseg();
            let [fug, x, tab, ewt, gamma, xn2, meta, rowtok, part, est, rowpart, rowgate] = [
                "fug", "x", "tab", "ewt", "gamma", "xn2", "meta", "rowtok", "part", "est",
                "rowpart", "rowgate",
            ]
            .map(|name| b.tensor(name, 1 << 20));
            let router = b.emit(DevOp::Nop, vec![0, 1], &[], |_| {});
            let align = b.emit(DevOp::MoeAlignGemmaPf, vec![0], &[router], |d| {
                d.t[..5].copy_from_slice(&[meta, tab, rowtok, rowpart, rowgate]);
                d.i[..4].copy_from_slice(&[rows, 128, 8, 8]);
            });
            let gate = if rows >= 8 { align } else { router };
            let glu = b.emit(DevOp::MoeExpertGluNormGemma, vec![0, 1], &[gate], |d| {
                d.t.copy_from_slice(&[fug, x, tab, ewt, gamma, xn2, meta, rowtok]);
                d.i.copy_from_slice(&[8, 704, 2816, 128, 0, rows, 8, 0]);
            });
            let down = b.emit(DevOp::MoeExpertDownGemma, vec![0, 1], &[glu], |d| {
                d.t.copy_from_slice(&[part, fug, tab, ewt, est, meta, rowpart, rowgate]);
                d.i.copy_from_slice(&[8, 2816, 704, 128, 0, rows, 8, 0]);
            });
            b.emit(DevOp::Nop, vec![0, 1], &[down], |_| {});
            tensors = b.tensors();
            programs.push(b.finish());
        }
        let mut model = Model {
            n_cu: 2,
            target: 0,
            tensors,
            progs: programs,
            prog_t: widths.to_vec(),
            gen: Vec::new(),
            kv_row_insts: Vec::new(),
        };
        let packed: Vec<Vec<_>> = model
            .progs
            .iter()
            .map(|p| p.insts.iter().map(|op| op.pack()).collect())
            .collect();
        let mut sections = Vec::new();
        assert_eq!(
            apply_moe_decode(&mut model, &mut sections, "gfx942", 8).unwrap(),
            0
        );
        assert!(sections.is_empty());
        assert_eq!(
            apply_moe_decode(&mut model, &mut sections, "sm_90a", 8).unwrap(),
            1
        );
        let metadata = SegmentRoles::from_bytes(&sections[0].data).unwrap();
        assert_eq!(metadata.programs.len(), 1);
        assert_eq!(metadata.programs[0].index, 2);
        assert_eq!(
            metadata.programs[0].roles,
            [INTERPRETER, MOE_DECODE_CUBLASLT, INTERPRETER]
        );
        for (index, program) in model.progs.iter().enumerate() {
            let insts: Vec<_> = program.insts.iter().map(|op| op.pack()).collect();
            assert_eq!(insts, packed[index]);
            if index != 2 {
                assert_eq!(program.gq_seg_ofs, [0, program.gq_stream.len() as u32]);
                continue;
            }
            assert_eq!(program.gq_seg_ofs, [0, 3, 7, 9]);
            for (pc, expected) in [0, 0, 1, 1, 2].into_iter().enumerate() {
                assert!(program
                    .stream
                    .iter()
                    .chain(&program.gq_stream)
                    .filter(|entry| entry.inst as usize == pc)
                    .all(|entry| entry.seg == expected));
            }
        }
        // A threshold the packet was not emitted with selects nothing.
        assert_eq!(
            apply_moe_decode(&mut model, &mut Vec::new(), "sm_90a", 4).unwrap(),
            0
        );
    }

    #[test]
    fn prefill_policy_is_opt_in_exact_and_preserves_existing_roles() {
        let mut model = prefill_model();
        model.progs[2].insts[1].op = DevOp::GemmFp8 as u16;
        model.progs[3].insts[1].i[1] = 4096;
        model.progs[4].insts[1].t[7] = 0;
        let prior = ProgramRoles {
            index: 1,
            roles: vec![plow_asset::segment_roles::PREFILL_ATTENTION],
            library: Vec::new(),
        };
        let mut sections = vec![SectionData {
            kind: SECT_METADATA,
            name: SECTION.into(),
            data: serde_json::to_vec(&SegmentRoles {
                version: 1,
                objects: [(
                    plow_asset::segment_roles::PREFILL_ATTENTION,
                    plow_asset::segment_roles::SegmentObject {
                        abi: "attention_sm90_hd256_v1".into(),
                        file: "attention.cubin".into(),
                        sha256: None,
                        promote_k512: None,
                        attention: None,
                        gemm: None,
                        decode_plan: None,
                    },
                )]
                .into_iter()
                .collect(),
                programs: vec![prior],
            })
            .unwrap(),
        }];
        let selected = apply_prefill(&mut model, &mut sections, "sm90a").unwrap();
        // 5, not 3, for the same reason as above (cb5c0719 widened the qualifying cells).
        assert_eq!(selected, 5);
        let metadata = SegmentRoles::from_bytes(&sections[0].data).unwrap();
        assert_eq!(
            metadata
                .programs
                .iter()
                .find(|p| p.index == 1)
                .unwrap()
                .roles,
            [plow_asset::segment_roles::PREFILL_ATTENTION]
        );

        let mut unsupported = prefill_model();
        let mut none = Vec::new();
        assert_eq!(
            apply_prefill(&mut unsupported, &mut none, "sm120").unwrap(),
            0
        );
        assert!(none.is_empty());
    }
}
