use packet::dev::{DevInst64, StreamEnt, Wait};
use packet::devbuild::ProgramRole;
use packet::rope::GenTensor;

#[derive(Clone, Copy)]
pub struct Tensor<'a> {
    pub name: &'a str,
    pub bytes: u64,
    pub initialized: bool,
    pub init: Option<&'a [u8]>,
}

#[derive(Clone, Copy)]
pub struct Program<'a> {
    pub rows: u32,
    /// What this program is FOR (`packet::devbuild::derive_roles`). Replaces the pair of
    /// booleans that used to carve exceptions out of a positional prefill range.
    pub role: ProgramRole,
    pub n_counter: u32,
    pub insts: &'a [DevInst64],
    pub stream: &'a [StreamEnt],
    pub stream_ofs: &'a [u32],
    pub stream_len: &'a [u32],
    pub waits: &'a [Wait],
    pub succs: &'a [u32],
    pub gq_stream: &'a [StreamEnt],
    pub gq_seg_ofs: &'a [u32],
    pub l2_domains: u32,
}

pub struct Packet<'a> {
    pub n_cu: u32,
    /// The blob header's target-GPU fingerprint (`gpu_fingerprint` of the emit's `--gpu`); 0 = unknown.
    pub target: u32,
    pub tp: bool,
    pub prefill_count: usize,
    pub tensors: &'a [Tensor<'a>],
    pub programs: &'a [Program<'a>],
    pub generated: &'a [GenTensor],
    pub kv_row_insts: &'a [u32],
}

pub fn with_model<T>(model: &packet::devbuild::Model, f: impl FnOnce(&Packet<'_>) -> T) -> T {
    let packed: Vec<Vec<_>> = model
        .progs
        .iter()
        .map(|p| p.insts.iter().map(|d| d.pack()).collect())
        .collect();
    let tensors: Vec<_> = model
        .tensors
        .iter()
        .map(|t| Tensor {
            name: &t.name,
            bytes: t.bytes,
            initialized: t.init.is_some(),
            init: t.init.as_deref(),
        })
        .collect();
    // The emitter's own table is a PARENT's: `plowc extend` writes an extension through
    // `Model::to_ext_blob`, and its roles are stated (docs/arch/19, phase 4).
    let roles = packet::devbuild::derive_roles(
        &model.prog_t,
        packet::devbuild::RoleSource::Positional,
        |i| packet::devbuild::token_batch_band_of(&packed[i]),
    );
    let programs: Vec<_> = model
        .progs
        .iter()
        .zip(&roles)
        .zip(&packed)
        .map(|((p, &role), insts)| Program {
            rows: role.rows(),
            role,
            n_counter: p.n_counter,
            insts,
            stream: &p.stream,
            stream_ofs: &p.stream_ofs,
            stream_len: &p.stream_len,
            waits: &p.waits,
            succs: &p.succs,
            gq_stream: &p.gq_stream,
            gq_seg_ofs: &p.gq_seg_ofs,
            l2_domains: p.l2_domains,
        })
        .collect();
    f(&Packet {
        n_cu: model.n_cu,
        target: model.target,
        tp: model.progs.iter().any(|p| {
            p.hier_base != 0
                || p.insts.iter().any(|d| {
                    packet::dev::DevOp::from_u16(d.op)
                        .is_some_and(|op| matches!(op, packet::dev::DevOp::XReduce))
                })
        }),
        prefill_count: roles.iter().filter(|r| r.is_prefill_side()).count(),
        tensors: &tensors,
        programs: &programs,
        generated: &model.gen,
        kv_row_insts: &model.kv_row_insts,
    })
}

/// View an [`crate::aux_program::Section`] (e.g. `fish_depth.programs`) as a [`Packet`]
/// sharing the parent packet's tensor and generated-descriptor tables.
pub fn with_aux_programs<T>(
    parent: &Packet<'_>,
    section: &crate::aux_program::Section,
    f: impl FnOnce(&Packet<'_>) -> T,
) -> T {
    let programs: Vec<_> = section
        .programs
        .iter()
        .map(|p| Program {
            rows: p.rows,
            role: ProgramRole::DecodeRung { rows: p.rows },
            n_counter: p.n_counter,
            insts: &p.insts,
            stream: &p.stream,
            stream_ofs: &p.stream_ofs,
            stream_len: &p.stream_len,
            waits: &p.waits,
            succs: &p.succs,
            gq_stream: &p.gq_stream,
            gq_seg_ofs: &p.gq_seg_ofs,
            l2_domains: 0,
        })
        .collect();
    f(&Packet {
        n_cu: section.n_cu,
        target: parent.target,
        tp: parent.tp,
        prefill_count: 0,
        tensors: parent.tensors,
        programs: &programs,
        generated: parent.generated,
        kv_row_insts: &[],
    })
}
