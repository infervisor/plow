//! `build.json` — what a compiled packet REQUIRES of the object that runs it.
//!
//! The packet (what `plowc` emits) and the interpreter object (what `nvcc -D…`
//! produces) were two independent sources of truth and nothing checked they
//! agreed. Five separate measured failures came out of exactly that gap: a
//! decode asset built `GV_MM_MAX=16` and served at B=8 (−19.4% at 131k), a
//! `PLOW_NV_FA_GF_FULL=4` that reached one object and not its sibling (1.48x
//! left on the floor), an fp8-KV prefill object that hardcoded the slow staging
//! arm (5.4x on a 127k prefill), a `PLOW_W8A8=1` packet against a cubin without
//! the arm (`__trap()` → `CUDA_ERROR_LAUNCH_FAILED`, which reads as a driver
//! bug), and an all-layer fp8-KV asset benchmarked against a mixed-KV baseline.
//! This file is the shared fact both sides can be checked against.
//!
//! ## Everything here is derived from the EMITTED INSTRUCTION STREAM
//!
//! Not from the emitter's intent — not from the `PLOW_FP8_KV` env var, not from
//! the `Cfg` — from [`Model::progs`]`[..].insts`. An emitter flag says what was
//! *asked for*; the instruction stream is what a packet actually *contains*, and
//! only the second one is what the object has to be able to run. Deriving from
//! intent would reintroduce the drift this exists to kill, one level up.
//!
//! ## Arms, not opcodes
//!
//! One opcode can reach several instantiated bodies: `FlashDecode` and
//! `FlashDecodeFp8` are templated on head dim (256 vs 512), which is an
//! INSTRUCTION FIELD (`i[6]`), not an opcode. An arm set derived from opcodes
//! alone is wrong in both directions — it keeps bodies nothing dispatches to and
//! it can drop one that a runtime field selects. So the unit here is an [`Arm`]:
//! opcode plus the static shape that selects the template instantiation.
//!
//! ## Arch-agnostic
//!
//! The manifest names OPCODES, SHAPES and RULES. It never names a `-D` flag.
//! Rendering the neutral facts into a toolchain's flags is a BACKEND's job
//! ([`Backend`]) — `nvcc → .cubin` today, `hipcc → .hsaco` (runtime/amd/) later.
//! Keeping the flag vocabulary out of the schema is what makes the AMD backend a
//! backend rather than a redesign.

use std::collections::{BTreeMap, BTreeSet};

use packet::dev::{DevOp, GEMM_WIDE_C8_TAG};
use packet::devbuild::{Model, Program};
use serde_json::{json, Map, Value};

/// The packet's opcode-name → `DevOp` lookup. `DevOp` has no `from_u16`, and the
/// discriminant range has holes, so scan the hand-maintained `ALL` table — which
/// `dev_abi.rs` already gates against the enum, so it cannot go stale.
fn op_of(code: u16) -> Option<DevOp> {
    DevOp::ALL.iter().copied().find(|o| *o as u16 == code)
}

/// The Rust spelling of an opcode (`c_name` minus the `PLOW_DOP_` prefix would
/// lose the CamelCase the manifest is nicer to read in, so use `Debug`).
fn op_name(op: DevOp) -> String {
    format!("{op:?}")
}

/// One instantiated kernel body: an opcode plus the static shape that selects
/// which template instantiation the dispatch reaches.
///
/// Rendered as `"FlashDecode/hd512"` — one string, because these lists repeat
/// per program and a list of objects triples the file for no added meaning.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub struct Arm {
    pub op: String,
    /// Head dim for the flash family (`i[6]`). `None` for ops with one body.
    pub hd: Option<u32>,
    /// Normalized instruction-immediate-selected body variant. Kept separate from
    /// `hd` so schema-1 consumers retain the existing flash arm spelling.
    pub variant: Option<String>,
}

impl Arm {
    pub fn key(&self) -> String {
        let mut key = match self.hd {
            Some(hd) => format!("{}/hd{hd}", self.op),
            None => self.op.clone(),
        };
        if let Some(variant) = &self.variant {
            key.push('/');
            key.push_str(variant);
        }
        key
    }
}

/// Which shape field (if any) selects a template instantiation for this opcode.
///
/// Flash and head-normalization are templated on an instruction field today.
/// The GEMM tile variants are separate OPCODES
/// (`Gemm`/`GemmMed`/`GemmSmall`), so the opcode already carries them and adding a
/// second key would split one body into several phantom arms.
///
/// THE SLOT IS NOT UNIFORM ACROSS THE FAMILY, and reading the wrong one is silent: the
/// arm comes out `Some(0)`, matches nothing the object declares, and the coverage check
/// passes because it is comparing a constant against a constant.
///
///   * `FlashPrefill` / `FlashDecode` (and their fp8 twins) carry HD in `i[6]`
///     (`runtime/amd/interp.hip`, `exec_flash_decode`: `const unsigned hd = in->i[6];`).
///   * `FlashMerge` carries it in **`i[3]`** — kernel `runtime/amd/interp.hip:1119`/`:1315`
///     (`if (in->i[3] == 128) d_flash_merge<128>(...)`), emitters
///     `crates/devgen/src/lib.rs` (`d.i[3] = hd`) and `crates/devgen/src/mla.rs:4626`
///     (`i.i[3] = c.attn_head_dim`). `i[6]` is never assigned on a `FlashMerge` packet.
pub fn arm_of(op: DevOp, i: &[u32; 8]) -> Arm {
    let hd = match op {
        DevOp::FlashMerge => Some(i[3]),
        DevOp::HeadNormRope | DevOp::HeadNormRopeFp8 => Some(i[2]),
        DevOp::FlashPrefill
        | DevOp::FlashPrefillFp8
        | DevOp::FlashDecode
        | DevOp::FlashDecodeFp8 => Some(i[6]),
        _ => None,
    };
    let variant = match op {
        DevOp::KdaChunkPrepare | DevOp::KdaChunkIntra => Some(format!("d{}", i[2])),
        DevOp::KdaChunkWu | DevOp::KdaChunkCarry => {
            Some(format!("d{}{}", i[2], if i[4] != 0 { "_qpre" } else { "" }))
        }
        DevOp::KdaDecodeFused => Some(format!("abi{}", i[7])),
        DevOp::KdaStateStep | DevOp::KdaStateStepG | DevOp::KdaConvStateStepG => {
            Some(format!("flags{:x}", i[4]))
        }
        DevOp::GemmWide if i[7] == GEMM_WIDE_C8_TAG => Some("tile128x384x64".into()),
        // A bf16 prefill carrying a span table (encoder bidirectional rows): the PIPE=0 body.
        DevOp::FlashPrefill if i[7] >> 16 != 0 => Some("span".into()),
        _ => None,
    };
    Arm {
        op: op_name(op),
        hd,
        variant,
    }
}

/// The arm set of one program, or of one SEGMENT of one program.
///
/// `seg` is a partition key like `bucket`, not a different kind of thing: with
/// `PLOW_NV_SEGMENTS=1` the host relaunches the interpreter once per segment
/// (`prog.cur_seg`), so each segment CAN carry its own register/occupancy
/// profile — that is why `_seg` / `_gemm` / `_gemm_bn64` exist as objects at all.
/// `None` = the program is single-segment (which is every program `plowrt serve`
/// can currently reach; see the `check_coarse_single_segment` note in
/// `crates/plowrt/src/exec/gpu.rs`).
#[derive(Clone, Debug)]
pub struct ProgramArms {
    /// Stable index in `Model::progs`.  Segment rows with the same bucket are
    /// otherwise ambiguous (ordinary and packed ladders can share a width).
    pub program: usize,
    pub kind: &'static str,
    pub packed_prefill_only: bool,
    pub dense_exact: bool,
    pub rowsplit_only: bool,
    /// Prefill chunk rows, or decode batch — the `T` the program was compiled for.
    pub t: u32,
    pub seg: Option<u32>,
    pub arms: BTreeSet<Arm>,
    /// Instruction count, so the ceiling attribution below can say how big the
    /// program that owns a ceiling actually is.
    pub insts: usize,
}

/// Per-program and per-segment arm sets, plus the union the object must compile.
fn program_arms(m: &Model) -> Vec<ProgramArms> {
    let mut out = Vec::new();
    // Prefill buckets precede an ascending decode-rung suffix. Use the same canonical
    // boundary as the runtime; treating only the last program as decode makes a specialized
    // prefill object absorb every lower decode rung.
    let dec_lo = packet::devbuild::decode_rung_lo(&m.prog_t);
    for (pi, p) in m.progs.iter().enumerate() {
        let encoded_t = m.prog_t.get(pi).copied().unwrap_or(0);
        let dense_exact = packet::devbuild::is_dense_exact_program(encoded_t);
        let kind = if packet::devbuild::is_modular_block_program(encoded_t) {
            "modular"
        } else if pi >= dec_lo || dense_exact {
            "decode"
        } else if packet::devbuild::is_row_decode_program(encoded_t) {
            "row_decode"
        } else if packet::devbuild::is_token_batch_program(encoded_t) {
            "token_batch"
        } else {
            "prefill"
        };
        let t = packet::devbuild::program_rows(encoded_t);
        for (seg, arms) in segment_arms(p) {
            out.push(ProgramArms {
                program: pi,
                kind,
                packed_prefill_only: packet::devbuild::is_packed_prefill_program(encoded_t),
                dense_exact,
                rowsplit_only: packet::devbuild::is_rowsplit_prefill_program(encoded_t),
                t,
                seg,
                insts: arms.1,
                arms: arms.0,
            });
        }
    }
    out
}

fn kernel_cases(m: &Model) -> Value {
    #[derive(PartialEq, Eq, PartialOrd, Ord)]
    struct Case {
        op: u16,
        blocks: u16,
        i: [u32; 8],
        f_bits: [u32; 2],
        j: [u32; 2],
        operand_present: [bool; 8],
        tensor_bytes: [Option<u64>; 8],
    }
    let decode = packet::devbuild::decode_rung_lo(&m.prog_t);
    let programs: Vec<_> = m
        .progs
        .iter()
        .enumerate()
        .map(|(index, p)| {
            let mut cases = BTreeMap::<Case, Vec<usize>>::new();
            for (pc, d) in p.insts.iter().enumerate() {
                cases
                    .entry(Case {
                        op: d.op,
                        blocks: d.blocks,
                        i: d.i,
                        f_bits: d.f.map(f32::to_bits),
                        j: d.j,
                        operand_present: d.t.map(|t| t != packet::TENSOR_NONE),
                        tensor_bytes: d.t.map(|t| m.tensors.get(t as usize).map(|t| t.bytes)),
                    })
                    .or_default()
                    .push(pc);
            }
            let cases: Vec<_> = cases
                .into_iter()
                .map(|(c, pcs)| {
                    json!({
                        "op": c.op,
                        "arm": op_of(c.op).map(|op| arm_of(op, &c.i).key()),
                        "blocks": c.blocks, "i": c.i, "f_bits": c.f_bits, "j": c.j,
                        "operand_present": c.operand_present, "tensor_bytes": c.tensor_bytes,
                        "pcs": pcs,
                    })
                })
                .collect();
            let encoded = m.prog_t.get(index).copied().unwrap_or(0);
            json!({
                "program": index,
                "kind": if packet::devbuild::is_modular_block_program(encoded) {
                    "modular"
                } else if index >= decode || packet::devbuild::is_dense_exact_program(encoded) {
                    "decode"
                } else if packet::devbuild::is_token_batch_program(encoded) {
                    "token_batch"
                } else {
                    "prefill"
                },
                "rows": packet::devbuild::program_rows(encoded),
                "packed_only": packet::devbuild::is_packed_prefill_program(encoded),
                "token_batch_body": packet::devbuild::is_token_batch_program(encoded),
                "instruction_count": p.insts.len(), "cases": cases,
            })
        })
        .collect();
    json!({
        "programs": programs,
        "performance_evidence": null,
        "note": "All emitted ops and raw parameters, including handle-valued immediates. Operand extents are bytes, not dtypes. Cases are coverage inventory, not measured kernel selections; tensor bindings, aliasing, dependencies and runtime object overrides require separate validation.",
    })
}

/// Split one program's arms by segment. A single-segment program yields exactly
/// one entry with `seg: None`, so the unsegmented case reads as it always did.
#[allow(clippy::type_complexity)]
fn segment_arms(p: &Program) -> Vec<(Option<u32>, (BTreeSet<Arm>, usize))> {
    // `StreamEnt.seg` is always the ordered kernel-family segment. L2 placement
    // multiplies `gq_seg_ofs` by the physical-domain count, so derive the host
    // dimension from the stream rather than mistaking XCD queues for segments.
    let n_seg = p
        .stream
        .iter()
        .map(|e| e.seg as usize + 1)
        .max()
        .unwrap_or(1);
    if n_seg <= 1 || p.gq_stream.is_empty() {
        let mut arms = BTreeSet::new();
        for inst in &p.insts {
            if let Some(op) = op_of(inst.op) {
                arms.insert(arm_of(op, &inst.i));
            }
        }
        return vec![(None, (arms, p.insts.len()))];
    }
    let mut out = Vec::new();
    let domains = if p.l2_domains != 0
        && p.gq_seg_ofs.len().saturating_sub(1) == n_seg * p.l2_domains as usize
    {
        p.l2_domains as usize
    } else {
        1
    };
    for s in 0..n_seg {
        let w = s * domains;
        let (a, b) = (p.gq_seg_ofs[w] as usize, p.gq_seg_ofs[w + domains] as usize);
        let mut arms = BTreeSet::new();
        let mut seen = BTreeSet::new();
        for ent in &p.gq_stream[a.min(p.gq_stream.len())..b.min(p.gq_stream.len())] {
            let inst = &p.insts[ent.inst as usize];
            seen.insert(ent.inst);
            if let Some(op) = op_of(inst.op) {
                arms.insert(arm_of(op, &inst.i));
            }
        }
        out.push((Some(s as u32), (arms, seen.len())));
    }
    out
}

/// `next_pow2` — the `GV_MM_MAX` rule's arithmetic. `0`/`1` ⇒ 1.
fn next_pow2(n: u32) -> u32 {
    if n <= 1 {
        1
    } else {
        1u32 << (32 - (n - 1).leading_zeros())
    }
}

/// Shapes read off the instruction stream. Every field here is an instruction
/// operand of an op that is actually present — nothing is inferred from config.
#[derive(Default, Debug)]
struct Shapes {
    /// Head dims the flash family is instantiated at, ascending.
    hd: BTreeSet<u32>,
    /// KV head counts, ascending. A GQA model has one per attention regime.
    kv_heads: BTreeSet<u32>,
    /// `n_head / n_kv_head` over the FULL-attention (largest hd) decode sites.
    gqa: u32,
    /// KV heads on the full-attention sites — the `GF_FULL = gqa` rule's guard.
    full_kv_heads: u32,
    /// `n_head / n_kv_head` over the hd256 decode sites (0 = none, or they disagree).
    gqa_hd256: u32,
    /// Decode batch: `n_batch` on the decode program's flash sites.
    decode_batch: u32,
    /// `I_moe` on the Gemma decode expert-down sites (`i[2]`); 0 when the packet has none.
    moe_down_inter: u32,
    /// The decode program carries the grouped-MoE align op (`PLOW_GEMMA_MOE_DEC_GROUP`).
    moe_dec_group: bool,
    /// `K` (`i[2]`) of every dense decode GEMV site: the row kernels the decode object needs.
    decode_gemv_k: BTreeSet<u32>,
    decode_fp8_gemv_rows: BTreeSet<u32>,
    /// hd → "bf16" | "e4m3", from which flash opcode reads that hd.
    kv_dtype: BTreeMap<u32, &'static str>,
    /// Largest prefill bucket = the largest chunk the runtime can submit.
    max_chunk: u32,
    prefill_buckets: Vec<u32>,
    /// MoE weight encodings present on the expert ops. A SET, not a scalar — if a packet ever
    /// carried two, that is a mixed-precision run and the manifest is where it becomes visible
    /// rather than a number nobody can explain. NOTE the slot differs by phase: `i[3]` on the
    /// PREFILL grouped ops (85/86), `i[6]` on the DECODE expert ops (45/46/48/49), because those
    /// four already used `i[3]` for `n_exp`. Reading the wrong slot here would report `n_exp` as an
    /// encoding, so the two are collected separately and deliberately.
    moe_enc: BTreeSet<u32>,
    /// Any w4a16 MXFP4 projection opcode present (91/92/93).
    mxfp4_proj: bool,
    affine_q4_proj: bool,
    /// Any prefill DOWN/combine with `i[7]=1` — bf16 `part` scatter (PLOW_MOE_PF_PART16).
    moe_pf_part16: bool,
    /// Any prefill GLU with `i[7]=1` — fp8 gathered activations (PLOW_MOE_PF_A8).
    moe_pf_a8: bool,
    /// Any prefill GLU/DOWN with `i[7]>=2` — the W8A8 block-FP8 arm (PLOW_MOE_PF_W8A8).
    moe_pf_w8a8: bool,
    /// Any decode one-shot XReduce with `i[7]!=0` — the K3 latent MoeCombine folded into the
    /// tagged publish (PLOW_XR_COMBINE_FOLD). An object without the arm publishes the unwritten
    /// plain slot: finite, stale, wrong.
    xr_combine_fold: bool,
    /// Any XReduce with `t[2]` set — the GLM-5.3-Flash HyperConnPost folded into the batched
    /// decode one-shot (PLOW_GLM_XR_HCPOST). An object without the arm never writes the new
    /// residual stream: stale data, no trap.
    xr_hcpost: bool,
    /// Widest head dim of a merge-folded `FlashDecode` (`j2` != 0; nv_decode_merge_fold), 0 if
    /// none. The fold traps in an object without the row-group body for that width.
    flash_fold_hd: u32,
    /// Any `KdaStateStepG` with flags bit 2 — the f_b GEMV folded into the step's prologue
    /// (PLOW_KDA_FB_FOLD). An object without the arm reads `f_a` as the gate logits.
    kda_fb_fold: bool,
    /// Any `KdaStateStepG` with flags bit 3 — the Conv3+StepG+GatedNorm chain as one packet
    /// (PLOW_KDA_DECODE_FUSED_ARM). An object without the arm runs the recurrence on the RAW
    /// projections and reads the descriptor as `A_log`.
    kda_decode_fused_arm: bool,
    /// Any prefill DOWN with `i[4]!=0` — the fused 86->87 decomposition (PLOW_MOE_PF_ATOMIC):
    /// t[0] is a [T,H] f32 accumulator the DOWN epilogue atomically adds into, NOT the
    /// [T*k,H] `part` scatter. An object without the arm would overrun it k-fold.
    moe_pf_atomic: bool,
    /// Any prefill DOWN with `i[5]!=0` — the DETERMINISTIC fused decomposition (PLOW_MOE_PF_DET):
    /// t[0] is a [T,H] **f64** fixed-point accumulator. Same overrun class as `moe_pf_atomic`,
    /// and additionally op 87 would read f64 bytes as f32 without the arm.
    moe_pf_det: bool,
    moe_aiter_fp8: bool,
    moe_aiter_flat: bool,
    /// Compiler-declared replicated-input expert-parallel boundaries as
    /// `(degree, experts, full_intermediate_width)` tuples.
    moe_prefill_ep: BTreeSet<(u32, u32, u32)>,
    /// Any DENSE FlashMlaPrefill with `(i[6] & 0xff) > 1` — the causal KV-split partial
    /// layout (PLOW_MLA_PF_NS). The sparse GATHER arm reuses `i[6]` whole as `cap`,
    /// disambiguated by the union table in `t[7]`.
    mla_pf_ns: bool,
    mla_prefill_fp8_split: bool,
    /// Any dense `FlashMlaPrefill` with `i[6]` bit 8 set and no t7 — the W_ofold fusion
    /// (PLOW_GLM_OFOLD): normalized-bf16 flash epilogue + fused o-GEMM. Exclusive with the
    /// KV-split on a packet (the fold consumes the un-split l), so the two live in one
    /// bitfield: low 8 bits = ns, bit 8 = ofold.
    glm_ofold: bool,
    /// Any `FlashMlaPrefill` (op 51) carrying a `t[7]` — the DSA per-64-query-tile UNION table
    /// (PLOW_DSA_PF_ARM), with `i[6]` reused whole as its cap. The gathered V2 body is a BUILD
    /// AXIS and OFF BY DEFAULT (it raised the flash object's spill 98 -> 287 for every blob),
    /// so an object without it does not predate the arm, it cannot execute it — and the dense
    /// arm it falls to never reads `t[7]`. The result is full causal attention where the model
    /// was trained sparse: no trap, no NaN, a fluent answer to a different question.
    glm_dsa_pf: bool,
    /// Any `HeadNormRope` with pair_mode 3 (the fused DSA key prep) or dual `GemmSmall` (t4): a
    /// pre-arm object runs the plain rope on the un-normed key / never writes the second GEMM.
    /// PLOW_DSA_PREP.
    dsa_prep: bool,
    dsa_decode_batch: bool,
    dcp_index_canon: bool,
    dsa_select_local: bool,
    dsa_select_split: bool,
    mla_sparse_fp8: bool,
    /// Any `FlashMlaPrefill` (op 51) with `i[3]` bit 31 — a NoPE (zero-rope) MLA, which the
    /// four-wave V2 kernel can only run if it carries the `<512, 0>` instantiation
    /// (PLOW_MLA_PF2_NOPE_ARM). An object that predates the arm traps on the packet rather than
    /// reading a `Qrope`/`Krope` half that does not exist.
    mla_pf_nope: bool,
    /// Any dense `FlashMlaDecode` (op 50) carrying a `t[7]` — the DECODE q-rope fold
    /// (PLOW_GLM_FUSE_ROPE): t7 = cos table, i6 = sin handle, and `t[3]` is the RAW q_rope
    /// projection. A pre-arm object ignores both and stages `t[3]` verbatim, i.e. it feeds the
    /// flash an UNROPED query and returns finite, fluent, wrong tokens. Refuse at load.
    glm_fuse_rope: bool,
    /// Any `QuantFp8` carrying a `t[3]` — the T11 GLU-into-quant fold (PLOW_T11_GLUQUANT):
    /// t3=gate, t4=up, i2=act, and `t[1]` becomes an OUTPUT. The emitter DELETES the `Glu`
    /// packet when it folds, so an object whose QUANT_FP8 arm ignores t3/t4 quantizes an
    /// activation nothing produced — garbage FFN output, wrong KV cache, fluent wrong tokens.
    /// That is the shape the AMD runtime shipped in; refuse the pairing at load.
    quant_glu_fold: bool,
    /// Any `GemvQkv` (op 22) carrying a `t[7]` — the DECODE q-norm fold
    /// (PLOW_GLM_FUSE_QNORM): t7 = gamma, f0 = eps, and `t[1]` is the RAW pre-norm activation.
    /// A pre-arm object ignores both and stages `t[1]` verbatim, i.e. it runs the projection
    /// over an UNNORMED row and returns finite, fluent, wrong tokens. Refuse at load.
    glm_fuse_qnorm: bool,
    /// Any `HyperConnPre` (op 128) with `i[4] == 1` — the decode RmsNorm fold
    /// (PLOW_GLM_HC_NORM_FOLD): t7 = gamma, i5 = out handle. A pre-arm object never writes the
    /// normed row and every consumer reads stale data. Refuse at load.
    glm_hc_norm_fold: bool,
    /// Any `GemvF32` (op 135) with `i[3] == 1` — the decode HyperConnPost fold
    /// (PLOW_GLM_HC_POST_FOLD). A pre-arm object never writes the new residual stream. Refuse.
    glm_hc_post_fold: bool,
    /// Any `GemvF32` (op 135) with `i[4] == 1` — the one-row HyperConnPre tail
    /// (PLOW_GLM_HC_PRE_TAIL). A pre-arm object never runs the pre. Refuse.
    glm_hc_pre_tail: bool,
    /// Any `GemvF32` with `i[4] == 2` — the mix split over workgroups (PLOW_GLM_HC_MIX_SPLIT).
    /// A pre-arm object runs the unsplit mix on the narrowed grid and never the pre. Refuse.
    glm_hc_mix_split: bool,
    /// Any `GemvF32` with `i[4] == 3` — the batched decode post + mix + pre fold
    /// (PLOW_GLM_HC_FUSE_DEC). A pre-arm object never runs the pre. Refuse.
    glm_hc_fuse_dec: bool,
    /// Any `GemmSmall` with `i[7] >= 3` — grouped projections (PLOW_GLM_KDA_PROJ_GROUP). An
    /// object without the arm runs segment 0 only. Refuse.
    gemm_small_group: bool,
    /// Any `GemmSmall` with `i[6] > 1` — decode split-K (PLOW_GLM_DEC_SPLITK). A BUILD axis
    /// (`#if PLOW_GEMM_SMALL_SPLITK`); an object without it runs the unsplit tile (correct).
    gemm_small_splitk: bool,
    /// Any `GemmMed` (op 15) carrying a `t[5]` — the prefill q-rope fold (PLOW_GLM_FUSE_POST):
    /// t3/t4 = cos/sin, t5 = pos, i3 = the first roped column. An object without the arm stores
    /// the unroped projection and attention runs on it. Refuse at load.
    glm_fuse_post: bool,
    /// Any `AddNorm` with `i[2] == 1` — the GLM SP attention seam's band Residual + RmsNorm
    /// (PLOW_GLM_FUSE_SEAM_RN). An object without the arm norms the unrounded sum. Refuse at load.
    glm_fuse_seam_rn: bool,
    /// Optional linear biases carried by the instruction stream. Plain GEMM/GEMV use `t7`;
    /// fused QKV uses the three demoted handles in `i5/i6/i7`.
    linear_bias: bool,
    /// HD64 HeadNormRope using the explicit NeoX half-split pairing mode.
    rope_half_hd64: bool,
    /// FlashMerge carrying an attention-sink vector in `t3`.
    attention_sinks: bool,
    /// A GEMV instruction in a prefill program (currently the M=1 lm_head).
    prefill_gemv: bool,
    /// A W8A8 GEMM in a prefill program.
    prefill_fp8_gemm: bool,
    /// Opcode names present, for the encoding-aware corrections below. Kept as names because that
    /// is what `features` keys on, and the two must not disagree.
    ops_present: BTreeSet<String>,
    /// Slots of the v3 prefill split-KV workspace a fused flash prefill carries in t1 (0 = none).
    fa_ws_slots: u32,
}

/// Was this opcode emitted anywhere in the packet?
fn union_has(s: &Shapes, name: &str) -> bool {
    s.ops_present.contains(name)
}

fn shapes(m: &Model) -> Shapes {
    let mut s = Shapes::default();
    // Every program from `dec_lo` on is a DECODE RUNG, not a prefill bucket. Without a
    // ladder that is the last program alone, i.e. exactly the `pi == last` this replaced.
    let dec_lo = packet::devbuild::decode_rung_lo(&m.prog_t);
    for (pi, p) in m.progs.iter().enumerate() {
        let encoded = m.prog_t.get(pi).copied().unwrap_or(0);
        let decode = pi >= dec_lo || packet::devbuild::is_dense_exact_program(encoded);
        if !decode
            && !packet::devbuild::is_modular_block_program(encoded)
            && !packet::devbuild::is_packed_prefill_program(encoded)
            && !packet::devbuild::is_token_batch_program(encoded)
            && !packet::devbuild::is_rowsplit_prefill_program(encoded)
        {
            s.prefill_buckets.push(packet::devbuild::program_rows(
                m.prog_t.get(pi).copied().unwrap_or(0),
            ));
        }
        for inst in &p.insts {
            let Some(op) = op_of(inst.op) else { continue };
            s.ops_present.insert(op_name(op));
            if decode
                && matches!(
                    op,
                    DevOp::Gemv | DevOp::GemvQkv | DevOp::GemvGlu | DevOp::GemvArgmax
                )
            {
                s.decode_gemv_k.insert(inst.i[2]);
            }
            if decode && matches!(op, DevOp::GemvFp8 | DevOp::GemvQkvFp8 | DevOp::GemvGluFp8) {
                s.decode_fp8_gemv_rows.insert(inst.i[0]);
            }
            match op {
                DevOp::XReduce if inst.i[7] != 0 => s.xr_combine_fold = true,
                DevOp::XReduce if inst.t[2] != packet::TENSOR_NONE => s.xr_hcpost = true,
                DevOp::KdaStateStepG if inst.i[4] & 12 != 0 => {
                    s.kda_fb_fold |= inst.i[4] & 4 != 0;
                    s.kda_decode_fused_arm |= inst.i[4] & 8 != 0;
                }
                // `i0=n_batch i1=n_head i2=n_kv_head … i6=hd`
                DevOp::FlashDecode | DevOp::FlashDecodeFp8 => {
                    let (hd, nh, kvh, nb) = (inst.i[6], inst.i[1], inst.i[2], inst.i[0]);
                    s.hd.insert(hd);
                    if op == DevOp::FlashDecode
                        && inst.j[1] != 0
                        && inst.j[1] != packet::dev::FLASH_DECODE_RELATIVE
                    {
                        s.flash_fold_hd = s.flash_fold_hd.max(hd);
                    }
                    s.kv_heads.insert(kvh);
                    s.kv_dtype.insert(
                        hd,
                        if op == DevOp::FlashDecodeFp8 {
                            "e4m3"
                        } else {
                            "bf16"
                        },
                    );
                    if decode {
                        s.decode_batch = s.decode_batch.max(nb);
                        // The FULL-attention regime is the largest head dim
                        // (hd512 on Gemma-4; sliding is hd256).
                        if kvh > 0 && hd >= s.hd.iter().copied().max().unwrap_or(0) {
                            s.gqa = nh / kvh;
                            s.full_kv_heads = kvh;
                        }
                        if hd == 256 && kvh > 0 {
                            let g = nh / kvh;
                            s.gqa_hd256 = if s.gqa_hd256 == 0 || s.gqa_hd256 == g {
                                g
                            } else {
                                u32::MAX
                            };
                        }
                    }
                }
                // `… i2=n_head i3=n_kv_head … i6=hd`
                DevOp::FlashPrefill | DevOp::FlashPrefillFp8 => {
                    if m.tensors
                        .get(inst.t[1] as usize)
                        .is_some_and(|t| t.name == "act.fa_ws")
                    {
                        s.fa_ws_slots = m.n_cu;
                    }
                    s.hd.insert(inst.i[6]);
                    s.kv_heads.insert(inst.i[3]);
                    s.kv_dtype
                        .entry(inst.i[6])
                        .or_insert(if op == DevOp::FlashPrefillFp8 {
                            "e4m3"
                        } else {
                            "bf16"
                        });
                }
                // The encoding slot is PHASE-DEPENDENT. Prefill grouped ops carry `n_exp` in i[2],
                // so the encoding took i[3]; the decode expert ops predate the field and already use
                // i[3] for `n_exp`, so theirs is i[6]. Reading i[3] on a decode op would report the
                // expert COUNT as an encoding.
                DevOp::MoeGroupGluPf | DevOp::MoeGroupDownPf => {
                    s.moe_enc.insert(inst.i[3]);
                    if inst.i[6] > 1 {
                        s.moe_prefill_ep.insert((
                            inst.i[6],
                            inst.i[2],
                            if op == DevOp::MoeGroupGluPf {
                                inst.i[0]
                            } else {
                                inst.i[1]
                            },
                        ));
                    }
                    // i[7] carries the activation-side arms: a8 on GLU, part16 on DOWN.
                    if inst.i[7] >= 2 {
                        s.moe_pf_w8a8 = true;
                    } else if inst.i[7] != 0 {
                        if op == DevOp::MoeGroupGluPf {
                            s.moe_pf_a8 = true;
                        } else {
                            s.moe_pf_part16 = true;
                        }
                    }
                    // i[4] on DOWN is the fused decomposition's log2(k)+1 (PLOW_MOE_PF_ATOMIC).
                    // i7 = 3 (PLOW_MOE_FP8_PF_ACC) reuses i[4] as its slot count on the
                    // dedicated object; it never reaches the interpreter's atomic arm.
                    if op == DevOp::MoeGroupDownPf && inst.i[4] != 0 && inst.i[7] != 3 {
                        s.moe_pf_atomic = true;
                    }
                    // i[5] on DOWN is the deterministic arm's log2(k)+1 (PLOW_MOE_PF_DET).
                    if op == DevOp::MoeGroupDownPf && inst.i[5] != 0 {
                        s.moe_pf_det = true;
                    }
                }
                DevOp::MoeGluFp8Block128 | DevOp::MoeDownFp8Block128 => {
                    s.moe_enc.insert(crate::mla::MoeEnc::Fp8Blk as u32);
                }
                DevOp::MoeAiterFp8Pf => {
                    s.moe_aiter_fp8 = true;
                    s.moe_aiter_flat |= inst.i[6] == 1;
                    s.moe_enc.insert(crate::mla::MoeEnc::Fp8Blk as u32);
                }
                DevOp::QuantFp8 => {
                    if inst.t[3] != packet::TENSOR_NONE {
                        s.quant_glu_fold = true;
                    }
                }
                DevOp::MoeCombinePf => {
                    if inst.i[7] != 0 {
                        s.moe_pf_part16 = true;
                    }
                }
                // Dense V2 arm i[6] bitfield (sparse GATHER packets carry i[6]=cap but
                // always with t7 = the union table — the t7 test is the discriminator):
                // low 8 bits = causal KV-split ns, bit 8 = the W_ofold epilogue.
                // Op 50's t[7] is the q-rope fold and nothing else: the GATHER twin (54) and the
                // fp8 twin (109) are separate opcodes, and dense op 50 never had a t7 before the
                // fold. So presence IS the feature, with no bitfield to decode — unlike op 51
                // below, whose i[6] packs two.
                DevOp::FlashMlaDecode => {
                    if inst.t[7] != packet::TENSOR_NONE {
                        s.glm_fuse_rope = true;
                    }
                    // `i[0] = n_batch` on the MLA decode flash, exactly as on the dense-GQA
                    // twin above. Without this a batched GLM blob records `decode_batch: 1`
                    // and `gv_mm_max: 1`, and the object recipe built from that manifest is
                    // too narrow — `check_gemv_capacity` then refuses at load, or worse, an
                    // MM=1 object serves one correct row of B.
                    if decode {
                        s.decode_batch = s.decode_batch.max(inst.i[0]);
                    }
                }
                DevOp::FlashGatherDecode | DevOp::FlashMlaDecodeFp8 => {
                    s.mla_sparse_fp8 |= op == DevOp::FlashMlaDecodeFp8 && inst.j[0] != 0;
                    if decode {
                        s.decode_batch = s.decode_batch.max(inst.i[0]);
                    }
                }
                // Op 22's t[7] is the q-norm fold and nothing else: op 108 `GemvQkvg`'s t7 is
                // `g_out` on a DIFFERENT opcode, and ops 114/115 put their scale rows in
                // i5/i6/i7. Dense op 22 never had a t7 before the fold, so presence IS the
                // feature — no bitfield to decode.
                DevOp::GemvQkv => {
                    if inst.t[7] != packet::TENSOR_NONE {
                        s.glm_fuse_qnorm = true;
                    }
                    if inst.i[5..8].iter().any(|&h| h != 0) {
                        s.linear_bias = true;
                    }
                }
                DevOp::AddNorm if inst.i[2] == 1 => s.glm_fuse_seam_rn = true,
                DevOp::HyperConnPre if inst.i[4] == 1 => s.glm_hc_norm_fold = true,
                DevOp::GemmSmall if inst.i[7] >= 3 => {
                    s.gemm_small_splitk = true;
                    s.gemm_small_group = true;
                }
                DevOp::GemmSmall if inst.i[6] > 1 => s.gemm_small_splitk = true,
                DevOp::GemvF32 if inst.i[3] == 1 || inst.i[4] != 0 => {
                    s.glm_hc_post_fold |= inst.i[3] == 1;
                    s.glm_hc_pre_tail |= inst.i[4] != 0;
                    s.glm_hc_mix_split |= inst.i[4] == 2;
                    s.glm_hc_fuse_dec |= inst.i[4] == 3 || inst.i[4] == 4;
                }
                DevOp::Gemm | DevOp::GemmMed | DevOp::GemmSmall | DevOp::Gemv => {
                    if op == DevOp::GemmMed && inst.t[5] != packet::TENSOR_NONE {
                        s.glm_fuse_post = true;
                    }
                    if op == DevOp::GemmSmall && inst.t[4] != packet::TENSOR_NONE {
                        s.dsa_prep = true;
                    }
                    if inst.t[7] != packet::TENSOR_NONE {
                        s.linear_bias = true;
                    }
                    if op == DevOp::Gemv && !decode {
                        s.prefill_gemv = true;
                    }
                }
                DevOp::HeadNormRope => {
                    if inst.i[2] == 64 && inst.i[5] == packet::dev::ROPE_PAIR_HALF {
                        s.rope_half_hd64 = true;
                    }
                    s.dsa_prep |= inst.i[5] == packet::dev::ROPE_PAIR_DSA_KPREP;
                }
                DevOp::FlashMerge => {
                    if inst.t[3] != packet::TENSOR_NONE {
                        s.attention_sinks = true;
                    }
                }
                DevOp::IndexSelect => {
                    s.dsa_decode_batch |= inst.i[3] != 0 || inst.i[4] != 0;
                    s.dcp_index_canon |= inst.i[4] == 3;
                    s.dsa_select_local |= inst.i[4] == 1;
                    s.dsa_select_split |= inst.i[4] == 2;
                }
                DevOp::FlashMlaPrefillFp8 => {
                    s.mla_prefill_fp8_split |= inst.j[1] != 0;
                    s.mla_sparse_fp8 |= inst.j[0] != 0;
                    s.glm_dsa_pf |= op == DevOp::FlashMlaPrefillFp8 && inst.j[0] != 0;
                }
                DevOp::FlashMlaPrefill => {
                    if (inst.i[6] & 0xff) > 1 && inst.t[7] == packet::TENSOR_NONE {
                        s.mla_pf_ns = true;
                    }
                    if (inst.i[6] >> 8) & 1 == 1 && inst.t[7] == packet::TENSOR_NONE {
                        s.glm_ofold = true;
                    }
                    // The union table IS the discriminator, exactly as the two arms above use
                    // its absence: on op 51 `t[7]` has no other meaning (the fp8-KV scales ride
                    // op 109, a different opcode), so its presence is the sparse arm's presence.
                    if inst.t[7] != packet::TENSOR_NONE {
                        s.glm_dsa_pf = true;
                    }
                    // i[3] is `window` with bit 31 stolen for NoPE (the same encoding the 8-wave
                    // arm reads); a window is never that wide, so the bit is unambiguous.
                    if inst.i[3] & 0x8000_0000 != 0 {
                        s.mla_pf_nope = true;
                    }
                }
                DevOp::MoeExpertGluFp8Blk
                | DevOp::MoeExpertDownFp8Blk
                | DevOp::MoeGroupGluFp8Blk
                | DevOp::MoeGroupDownFp8Blk => {
                    s.moe_enc.insert(inst.i[6]);
                }
                DevOp::MoeExpertDownGemma if decode => s.moe_down_inter = inst.i[2],
                DevOp::MoeAlignGemmaPf if decode => s.moe_dec_group = true,
                // EVERY mxfp4 tile rung, not just the 256x256 one. This classifier decides
                // `mxfp4_weights`, which decides which OBJECT the host loads
                // (`scripts/gfx950_objects.py:150`). Before the prefill GEMM became
                // tile-selected there was exactly one fp4 prefill opcode and listing it was
                // the same as listing the family; now a packet whose only fp4 GEMM is
                // `GemmSmallMxfp4` would be classified bf16, load `interp_prefill`, and hit
                // that object's silent `default:` — an untouched output buffer read as a
                // result. §4's shape, reached by ADDING an arm rather than by forgetting one.
                DevOp::GemvAffineQ4 | DevOp::GemmAffineQ4 => {
                    s.affine_q4_proj = true;
                }
                DevOp::GemvMxfp4
                | DevOp::GemvGluMxfp4
                | DevOp::GemvQkvMxfp4
                | DevOp::GemmGluMxfp4
                | DevOp::GemmMxfp4
                | DevOp::GemmMedMxfp4
                | DevOp::GemmSmallMxfp4
                | DevOp::GemmWideMxfp4
                | DevOp::GemmC5Mxfp4 => {
                    s.mxfp4_proj = true;
                }
                DevOp::GemmFp8 if !decode => s.prefill_fp8_gemm = true,
                _ => {}
            }
        }
    }
    s.max_chunk = s.prefill_buckets.iter().copied().max().unwrap_or(0);
    s
}

// Every opcode whose presence means "this packet needs an fp8 WEIGHT arm compiled in".
//
// ONE list, used by both the provisional classification and the encoding-field correction
// below. They were two hand-maintained copies of the same six names, and the tile-inventory
// campaign added `GemmWideFp8`/`GemmC5Fp8` — an fp8 packet whose only GEMM took one of the
// new rungs would have been classified `fp8_weights: false` by BOTH copies, so the host
// would load `interp_prefill` (no fp8 arm) and the GEMM would hit its silent `default:`.
// That is the §4 shape reached by adding an arm; the single list is what makes the next
// rung a one-line edit instead of two that can disagree.
const FP8_WEIGHT_OPS: &[&str] = &[
    "MlaBmmFp8",
    "GemmFp8Block128",
    "GemmFp8Block128Split4",
    "GemvFp8",
    "GemvQkvFp8",
    "GemvGluFp8",
    "GemmFp8",
    "GemmMedFp8",
    "GemmSmallFp8",
    "GemmWideFp8",
    "GemmC5Fp8",
    "GemmGluFp8",
    "GemvFp8Blk",
    "DenseGluFp8Blk",
    // The DENSE PREFILL block-fp8 GEMM. It has to be here even though it is dispatched
    // UNCONDITIONALLY in every prefill object (so no object choice actually turns on it), because
    // this list also drives the `encoding_features` CORRECTION below: a packet whose only fp8
    // weights are dense — block-fp8 linears with no block-fp8 MoE, so `moe_enc` never sees 1 —
    // takes the branch that recomputes `fp8_weights` from THIS list alone. Omitted, such a manifest
    // would record `weight_enc: "bf16"` while the stream is fp8: a manifest that says the opposite
    // of what it contains. GLM's stacked blob is unaffected either way (its decode `GemvFp8Blk`
    // already sets the flag), which is exactly why the omission would have been invisible.
    "GemmFp8Blk",
];

/// Neutral capability facts. Presence of an ARM implies the feature — the env
/// knob that produced it is not consulted.
fn features(union: &BTreeSet<Arm>) -> Map<String, Value> {
    let has = |n: &str| union.iter().any(|a| a.op == n);
    let mut f = Map::new();
    // `FlashMlaDecodeFp8` / `FlashMlaPrefillFp8` are here for the reader-only case. An MLA
    // fp8-KV packet writes its latent with `HeadNormRopeFp8` and so already trips the clause
    // above, but a packet that only READS a pre-quantized cache (a resumed session, a prefix
    // shared between requests) has no writer in its stream, and the object it needs is exactly
    // the same one.
    f.insert(
        "prefill_span".into(),
        json!(union
            .iter()
            .any(|a| a.op == "FlashPrefill" && a.variant.as_deref() == Some("span"))),
    );
    f.insert(
        "fp8_kv".into(),
        json!(
            has("FlashDecodeFp8")
                || has("HeadNormRopeFp8")
                || has("FlashMlaDecodeFp8")
                || has("FlashMlaPrefillFp8")
        ),
    );
    // The `*Fp8Blk` family is fp8 WEIGHTS too — DeepSeek's [128,128] `weight_scale_inv` grid rather
    // than a per-channel scale, but the object still needs an fp8 weight arm compiled. Omitting them
    // reported `fp8_weights: false` for a block-fp8 Kimi/GLM/DeepSeek packet, which is the manifest
    // saying the opposite of what the stream contains.
    //
    // NOTE this is only PROVISIONAL: once the MoE ops took a runtime encoding field, their OPCODE
    // NAME stopped implying the encoding — `MoeExpertGluFp8Blk` carrying `i[6]=2` is an MXFP4 op
    // with an fp8-era name. `encoding_features` corrects this from the encoding set. The two-step
    // exists because that is exactly the drift this file was written to catch, in miniature: a name
    // that used to be a fact became a label.
    f.insert(
        "fp8_weights".into(),
        json!(
            FP8_WEIGHT_OPS.iter().any(|k| has(k)) || union.iter().any(|a| a.op.ends_with("Fp8Blk"))
        ),
    );
    // w8a8 is the per-row ACTIVATION quant: `QuantFp8` exists only on that path.
    f.insert("w8a8".into(), json!(has("QuantFp8")));
    // Weight-only fp8 decode GEMVs (W8A16): their arms are Gemma-built, so an hd<=128 packet
    // must ask for them.
    f.insert(
        "fp8_gemv".into(),
        json!(has("GemvFp8") || has("GemvGluFp8")),
    );
    f.insert("w8a8_block128".into(), json!(has("QuantFp8Block128")));
    f.insert(
        "qwen_gdn".into(),
        json!(union.iter().any(|a| a.op.starts_with("Qwen"))),
    );
    f.insert(
        "moe".into(),
        json!(union.iter().any(|a| a.op.starts_with("Moe"))),
    );
    f.insert(
        "mla".into(),
        json!(
            has("FlashMlaDecode")
                || has("FlashMlaPrefill")
                || has("FlashMlaDecodeFp8")
                || has("FlashMlaPrefillFp8")
                || has("MlaMergeFold")
        ),
    );
    f.insert("mamba".into(), json!(has("Mamba2Scan")));
    f.insert(
        "tensor_parallel".into(),
        json!(union.iter().any(|a| a.op.starts_with('X'))),
    );
    // "prefill" = the packet carries a prefill program, which for the MLA family means the LATENT
    // flash, not the dense one. Keying only on FlashPrefill reported `prefill: false` for a Kimi
    // packet whose buckets are the whole reason the object needs PLOW_MLA_PREFILL=1.
    f.insert(
        "prefill".into(),
        json!(
            has("FlashPrefill")
                || has("FlashPrefillFp8")
                || has("FlashMlaPrefill")
                || has("FlashMlaPrefillFp8")
                || has("FlashGatherPrefill")
        ),
    );
    // The FFN half of an MLA-family prefill is a SEPARATE object axis (PLOW_MOE_PREFILL): the
    // grouped-expert GEMM is a second full MFMA body in a bucket already at the register cliff, so a
    // Gemma or attention-only object must not compile it.
    f.insert(
        "moe_prefill".into(),
        json!(union.iter().any(|a| a.op.ends_with("Pf")) || has("MoeAlignPf")),
    );
    f
}

/// Encoding facts that live on an instruction FIELD rather than an opcode.
///
/// The MoE weight encoding is `i[3]` on ops 85/86 precisely so a precision change is not a re-emit —
/// which means it is invisible to an opcode-keyed arm set, and an object built from the arm set
/// alone would be missing the A4W4 body it needs. This is the same reason `Arm` carries `hd`.
/// The FOUR PRECISION AXES, carried separately.
///
/// The existing booleans (`fp8_weights`, `fp8_kv`, `w8a8`, `a4w4`, …) each answer a yes/no about
/// one arm, and a consumer that wants "what precision is this packet?" has to reconstruct the axes
/// from them — which is a JUDGEMENT, made independently in every consumer, and therefore made
/// differently. `scripts/gfx950_objects.py` carries exactly such a FEATURE→AXIS map by hand.
///
/// These four fields make it a lookup instead. Each is derived from the instruction stream like
/// everything else here, and each names ONE axis:
///
///   * `weight_enc` — what the projection weights are stored as;
///   * `act_enc`    — what the activations are fed to the matmuls as. This is the axis that had no
///     flag and was decided by PHASE, which is how a w8a16 packet reached a w8a8-only object;
///   * `kv_enc`     — the KV cache dtype, independent of the weight axis;
///   * `expert_enc` — the MoE expert weights, which the MLA family carries as a runtime field and
///     which therefore cannot be read off an opcode name at all.
fn precision_axes(
    f: &mut Map<String, Value>,
    s: &Shapes,
    union: &BTreeSet<Arm>,
    progs: &[ProgramArms],
) -> Map<String, Value> {
    let has = |n: &str| union.iter().any(|a| a.op == n);
    let on = |k: &str| f.get(k).and_then(Value::as_bool).unwrap_or(false);

    // WEIGHT. mxfp4 projections > fp8 (either flavour) > bf16.
    let weight = if s.affine_q4_proj {
        "affine_q4"
    } else if s.mxfp4_proj {
        "mxfp4"
    } else if on("fp8_weights") {
        "fp8"
    } else {
        "bf16"
    };
    // ACTIVATION. `QuantFp8` exists only on the w8a8 path — it IS the activation quant, so its
    // presence is the axis, not an inference from a flag. Everything else feeds bf16 activations,
    // including w4a16 and w8a16: narrow weights, wide activations.
    //
    // PER PHASE, because the phases can disagree and on the dense family they do: the prefill
    // GEMMs quantize while `GemvFp8`/`GemvGluFp8` take bf16 activations and widen the weight on
    // load. Reading the union alone let a packet whose decode is w8a16 report `act_enc: fp8`,
    // which is the same phase-blind judgement this axis exists to replace — one level up. A
    // packet that disagrees with itself is named `mixed` rather than resolved, as `expert_enc`
    // does; a consumer selecting an object on this axis must look at the phase it is serving.
    let quantizes = |kind: &str| {
        progs
            .iter()
            .filter(|p| p.kind == kind)
            .any(|p| p.arms.iter().any(|a| a.op == "QuantFp8"))
    };
    let phase_present = |kind: &str| progs.iter().any(|p| p.kind == kind);
    let act = if has("QuantFp8Block128") {
        "mixed"
    } else if !has("QuantFp8") {
        "bf16"
    } else if phase_present("prefill")
        && phase_present("decode")
        && quantizes("prefill") != quantizes("decode")
    {
        // Both phases exist and disagree. Naming the phase would need a schema change; naming
        // the disagreement does not, and it stops the overstatement. A blob carrying only one
        // phase cannot disagree with itself, so it keeps the plain encoding.
        "mixed"
    } else {
        "fp8"
    };
    // KV.
    let kv = if on("fp8_kv") { "fp8" } else { "bf16" };
    // EXPERTS. `moe_enc` is the runtime encoding field; absent means there are no expert ops.
    let expert = match (s.moe_enc.len(), s.moe_enc.iter().next()) {
        (0, _) => "none",
        (1, Some(0)) => "bf16",
        (1, Some(1)) => "fp8blk",
        (1, Some(2)) => "mxfp4",
        // More than one encoding on the expert ops IS the mixed case; name it rather than pick.
        _ => "mixed",
    };
    let mut ax = Map::new();
    ax.insert("weight_enc".into(), json!(weight));
    ax.insert("act_enc".into(), json!(act));
    ax.insert("kv_enc".into(), json!(kv));
    ax.insert("expert_enc".into(), json!(expert));
    ax
}

fn encoding_features(f: &mut Map<String, Value>, s: &Shapes) {
    f.insert("a4w4".into(), json!(s.moe_enc.contains(&2)));
    // Correct `fp8_weights` for the encoding field. The `*Fp8Blk` opcodes are the carrier for BOTH
    // block-fp8 and MXFP4 experts, so their presence alone says nothing; what decides it is the
    // encoding those instructions actually carry. Ops that are unconditionally block-fp8 —
    // `GemvFp8Blk` and `DenseGluFp8Blk` have no encoding field — still count on their own.
    let expert_fp8 = s.moe_enc.contains(&1);
    let hard_fp8 = |k: &str| union_has(s, k);
    if f.get("fp8_weights")
        .and_then(Value::as_bool)
        .unwrap_or(false)
        && !expert_fp8
    {
        let real = FP8_WEIGHT_OPS.iter().any(|k| hard_fp8(k));
        f.insert("fp8_weights".into(), json!(real));
    }
    // w4a16 MXFP4 on the plain [N,K] projections — a different question from the experts' A4W4,
    // and both have to be true for a packet to be all-MXFP4.
    f.insert("mxfp4_weights".into(), json!(s.mxfp4_proj));
    if s.affine_q4_proj {
        f.insert("affine_q4_weights".into(), json!(true));
    }
    // A packet is meant to be ALL of one encoding. Two on the grouped ops means a mixed run, which
    // is a thing to see in the manifest rather than to discover in a benchmark number.
    f.insert("moe_enc_mixed".into(), json!(s.moe_enc.len() > 1));
    // Activation-side prefill arms — instruction FIELDS, so they must be surfaced here for the
    // object `requires` derivation (an old object silently heap-overruns on a part16 packet).
    f.insert("moe_pf_part16".into(), json!(s.moe_pf_part16));
    f.insert("moe_pf_atomic".into(), json!(s.moe_pf_atomic));
    f.insert("moe_pf_det".into(), json!(s.moe_pf_det));
    f.insert("moe_aiter_fp8".into(), json!(s.moe_aiter_fp8));
    f.insert("moe_aiter_flat".into(), json!(s.moe_aiter_flat));
    f.insert("moe_pf_a8".into(), json!(s.moe_pf_a8));
    f.insert("moe_pf_w8a8".into(), json!(s.moe_pf_w8a8));
    f.insert("xr_combine_fold".into(), json!(s.xr_combine_fold));
    if s.xr_hcpost {
        f.insert("xr_hcpost".into(), json!(true));
    }
    f.insert("kda_fb_fold".into(), json!(s.kda_fb_fold));
    f.insert("kda_decode_fused_arm".into(), json!(s.kda_decode_fused_arm));
    // L8 is packet-inert (loads only), so it is an EMIT setting surfaced here for the paired
    // `plow_config.h`, not an instruction signature.
    f.insert(
        "gemv_prefetch".into(),
        json!(crate::emit_config::active().gemv_prefetch),
    );
    // PLOW_DEC_STAGE_HALVES states the decode object's GEMV staging arena so the fused
    // QKV/GLU eligibility test stops using `hwspec`'s OCC4 re-cut. Surfaced because it makes
    // the blob object-PAIRED: the fused bodies stage M*K halves with no global fallback.
    f.insert(
        "dec_stage_halves".into(),
        json!(crate::emit_config::active().dec_stage_halves.is_some()),
    );
    f.insert("moe_prefill_ep".into(), json!(!s.moe_prefill_ep.is_empty()));
    f.insert("quant_glu_fold".into(), json!(s.quant_glu_fold));
    f.insert("mla_pf_ns".into(), json!(s.mla_pf_ns));
    f.insert(
        "mla_prefill_fp8_split".into(),
        json!(s.mla_prefill_fp8_split),
    );
    f.insert("glm_ofold".into(), json!(s.glm_ofold));
    f.insert("glm_dsa_pf".into(), json!(s.glm_dsa_pf));
    if s.dsa_prep {
        f.insert("dsa_prep".into(), json!(true));
    }
    f.insert("dsa_decode_batch".into(), json!(s.dsa_decode_batch));
    f.insert("dcp_index_canon".into(), json!(s.dcp_index_canon));
    f.insert("dsa_select_local".into(), json!(s.dsa_select_local));
    f.insert("dsa_select_split".into(), json!(s.dsa_select_split));
    f.insert("mla_sparse_fp8".into(), json!(s.mla_sparse_fp8));
    f.insert("mla_pf_nope".into(), json!(s.mla_pf_nope));
    f.insert("glm_fuse_rope".into(), json!(s.glm_fuse_rope));
    f.insert("glm_fuse_qnorm".into(), json!(s.glm_fuse_qnorm));
    f.insert("glm_hc_norm_fold".into(), json!(s.glm_hc_norm_fold));
    f.insert("glm_hc_post_fold".into(), json!(s.glm_hc_post_fold));
    if s.glm_hc_pre_tail {
        f.insert("glm_hc_pre_tail".into(), json!(true));
    }
    if s.glm_hc_mix_split {
        f.insert("glm_hc_mix_split".into(), json!(true));
    }
    if s.glm_hc_fuse_dec {
        f.insert("glm_hc_fuse_dec".into(), json!(true));
    }
    if s.gemm_small_group {
        f.insert("gemm_small_group".into(), json!(true));
    }
    if s.gemm_small_splitk {
        f.insert("gemm_small_splitk".into(), json!(true));
    }
    if s.glm_fuse_post {
        f.insert("glm_fuse_post".into(), json!(true));
    }
    if s.glm_fuse_seam_rn {
        f.insert("glm_fuse_seam_rn".into(), json!(true));
    }
}

/// Performance constants derived by RULE from the shapes, never hardcoded. Both
/// rules below are measured, and both correspond to a failure that has happened:
///
/// * `gv_mm_max = next_pow2(decode_batch)` — `op_gemm.cuh`'s `GV_MM_MAX=16` arm
///   is for B>=16 only. An asset built at 16 and served at B=8 measured −19.4%
///   at 131k and −33.8% at 1k (perf-data/px10-batched-decode.md).
/// * `gf_full = gqa`, but ONLY when the full-attention layers have
///   `kv_heads == 1` — with one KV head the whole GQA group shares a K/V stream
///   and fusing the group re-reads it once instead of `gqa` times. Measured
///   1.48x (perf-data/px11-flash-decode.md). `GF_FULL` must also divide `gqa`
///   or the interpreter traps (`interp_sm120.cu`: `if ((gqa % GF_FULL) != 0)
///   __trap()`), which the `1|2|4|8` clamp below keeps true.
/// * `moe_down_sg = 8` — the Gemma decode expert-down lane split. Measured on h100-sxm5
///   (step_bench, ms at B=1/4/16): sg4 5.905 / 11.034 / 26.786, sg8 5.833 / 10.648 / 26.387. The
///   arm needs `I_moe % (32 / sg * 8) == 0` and silently falls back otherwise, hence the guard.
fn tuning(s: &Shapes, arch: &str) -> Map<String, Value> {
    let mut t = Map::new();
    // Capped at 32: wider arms exceed the 48 KiB static shared memory of the interpreter entry
    // (GV_MM_MAX=128 is 0x19610 bytes); rungs above it walk ceil(B / 32) weight passes.
    // AMD objects size their GEMV walk from PLOW_GEMV_MM, not GV_MM_MAX: uncapped there.
    let gv_mm_max = next_pow2(s.decode_batch.max(1));
    let gv_mm_max = if arch.starts_with("gfx") {
        gv_mm_max
    } else {
        gv_mm_max.min(32)
    };
    t.insert("gv_mm_max".into(), json!(gv_mm_max));
    // * `fa_rg`: hd128 decode on the row-group flash body, which the merge fold requires
    //   (nv_decode_merge_fold; PLOW_NV_FA_FOLD opt-in).
    if arch.starts_with("sm_")
        && s.hd.contains(&128)
        && s.hd.iter().all(|&h| h <= 128)
        && crate::emit_config::active().nv_fa_fold
    {
        t.insert("fa_rg".into(), json!(1));
    }
    // * `fa_rg_wide`: an hd256/512 merge fold needs the row-group body on every NVIDIA object
    //   (sm_90a also selects it below as a tuning; sm_89 relies on this).
    if arch.starts_with("sm_") && s.flash_fold_hd > 128 {
        t.insert("fa_rg".into(), json!(1));
        t.insert("fa_rg_wide".into(), json!(1));
    }
    // * `gemv_pf_ops`: the decode object's pre-gate prefetch op set (PLOW_NV_GEMV_PF_OPS opt-in).
    if arch.starts_with("sm_") && crate::emit_config::active().gemv_prefetch {
        if let Some(v) = crate::emit_config::active().nv_gemv_pf_ops {
            t.insert("gemv_pf_ops".into(), json!(v));
        }
    }
    // * `fa_v3_splitkv`: the fused v3 flash prefill carries the split-KV workspace (`fa_ws`).
    if s.fa_ws_slots > 0 {
        t.insert("fa_v3_splitkv".into(), json!(s.fa_ws_slots));
    }
    // TILE PROVENANCE. Written because its absence made a real regression unauditable: for
    // several days every AMD compile selected GEMM tiles from the ANALYTICAL MODEL (both tuning
    // cells were wholly stale against the current build digest) and nothing in the emitted
    // artifact said so -- `pick_tile` reports tier `portable` when it falls back, which is
    // exactly what it reports when no campaign has ever run. A blob has to be able to answer
    // "were my tiles measured?" long after the tree that built it moved on.
    crate::tune_demand::report();
    let (hits, lookups) = crate::tune_demand::tally();
    if lookups > 0 {
        t.insert("tile_lookups".into(), json!(lookups));
        t.insert("tile_measured".into(), json!(hits));
        t.insert(
            "tile_source".into(),
            json!(if hits == 0 {
                "analytical"
            } else if hits == lookups {
                "measured"
            } else {
                "mixed"
            }),
        );
    }
    // The keys below drive NVIDIA-only defines (config_header), so other targets keep main's
    // pairing hash.
    let sm90a = arch == "sm_90a";
    if sm90a && s.moe_down_inter > 0 && s.moe_down_inter % 32 == 0 {
        t.insert("moe_down_sg".into(), json!(8));
    }
    // The decode object compiles the grouped MoE arm (and claims its ring) only for a packet
    // whose decode program asks for it.
    if arch.starts_with("sm_") && s.moe_dec_group {
        t.insert("moe_dec_group".into(), json!(1));
    }
    // The decode entry is ONE function at the 255-register cap, so every kernel compiled into it
    // taxes every rung. Measured on h100-sxm5 (step_bench ms at B=1/2/4/8/16):
    // * `xreg_k`: the B=1 xreg kernels exist for ten K sizes and a packet uses two. Compiling only
    //   its own: 26B 5.98/8.07/10.41/16.13/26.31 -> 5.66/8.01/10.31/15.94/25.94, 12B B=1 13.12 -> 12.60.
    // * `gemv_mma_b1`: a DENSE packet also walks its B=1 GEMVs on the tensor cores, which drops the
    //   classic B=1 kernels altogether: 12B 12.60/13.01/13.59 -> 11.93/12.60/13.16. The MoE 26B
    //   keeps its xreg kernels (B=1 5.66 vs 6.10 on the walk: its dense GEMVs are small).
    // PLOW_NV_DENSE_TUNE: the hd <= 128 dense decode arms below (MoE packets, GPT-OSS included,
    // never take them).
    let dense_tune = sm90a
        && crate::emit_config::active().nv_dense_tune
        && s.hd.iter().all(|&h| h <= 128)
        && !s.ops_present.iter().any(|op| op.starts_with("Moe"));
    if sm90a && !s.decode_gemv_k.is_empty() {
        t.insert(
            "xreg_k".into(),
            json!(s.decode_gemv_k.iter().collect::<Vec<_>>()),
        );
        if s.moe_down_inter == 0
            && s.decode_batch >= 2
            && s.decode_gemv_k.iter().all(|k| k % 32 == 0)
        {
            // Small dense GEMVs keep the classic B=1 kernels, as the MoE 26B does: Veena
            // (Llama-3.2-3B, K 3072/8192) on h200 B=1 3.106 -> 2.979 ms with the walk off.
            // The E-series (`GluStrided`) measured the same way.
            let classic_b1 = dense_tune || s.ops_present.contains(&op_name(DevOp::GluStrided));
            if !classic_b1 || s.decode_gemv_k.iter().min().is_some_and(|&k| k >= 3840) {
                t.insert("gemv_mma_b1".into(), json!(1));
            }
            // * `gemv_mma_pair`: its single-stream walks (down, o_proj, lm_head) take two row blocks
            //   per k-step (op_gemv_mma.cuh): 12B B=1/4/16 10.99/11.70/14.25 -> 10.92/11.60/13.94.
            t.insert("gemv_mma_pair".into(), json!(1));
            // * `gemv_rem_split` (PLOW_NV_GEMV_REM_SPLIT, recipe opt-in): the walks' last wave splits its
            //   leftover row blocks over K (27B B1/8/16 23.75/27.47/31.50 -> 22.94/26.96/31.20 ms). It
            //   reorders those sums: the 27B c1 FP32 gate's p99 tail moved 0.0153 -> 0.0166 against its
            //   0.0162 limit with the trimmed KL unchanged, so it stays off until that tail is judged
            //   on a robust statistic.
            if crate::emit_config::active().nv_gemv_rem_split {
                t.insert("gemv_rem_split".into(), json!(1));
            }
        }
        // * `gemv_k8`: rungs 2..32 run the tensor-core K-split walk (op_gemv_k8_sm90.cuh), weight
        //   rows as the mma M. Veena (Llama-3.2-3B) ctx 1024 B=1/2/4/8/16/32 3.44/3.86/3.96/4.09/
        //   4.45/5.83 -> 3.47/3.46/3.53/3.75/4.18/5.49 ms; Qwen3-ASR 1.7B 2.22/2.51/2.69/2.85/3.15/
        //   4.29 -> 2.24/2.32/2.41/2.57/2.90/3.96. Measured on hd <= 128 dense packets, and on the
        //   Gemma-4 E-series (per-layer inputs: `GluStrided`, hd256/512): E4B h100 ctx 1024
        //   B=1/2/8/16/32 6.87/6.82/7.40/8.50/10.22 -> 6.93/6.25/6.82/7.97/9.65 ms, B>=48 unchanged.
        //   The other hd256/512 packets are unmeasured and keep the classic walk.
        let k8_small_hd = dense_tune;
        let k8_ple =
            s.ops_present.contains(&op_name(DevOp::GluStrided)) && s.hd.iter().all(|&h| h <= 512);
        // The Qwen3.5 hybrid (GDN + GQA hd256) takes the walk in its _gw object only
        // (`gemv_k8_gw_only`, rungs 8..32): 27B h100 ctx 1K B=8/16/32 28.91/33.40/41.56 ->
        // 27.49/31.49/40.30 ms, greedy tokens unchanged, and at B=1 (where the walk's f32 order
        // moved the FP32-reference gate's knife-edge tail: kl_p99 0.0186 vs the 0.0162 limit, bulk
        // KL at parity) the ordinary object keeps the mma.sync walk.
        let k8_qwen = s.ops_present.contains(&op_name(DevOp::QwenGdnStep));
        if s.moe_down_inter == 0
            && !s.moe_dec_group
            && s.decode_batch >= 2
            && (k8_small_hd || k8_ple || k8_qwen)
            && s.decode_gemv_k.iter().all(|k| k % 32 == 0)
        {
            t.insert("gemv_k8".into(), json!(1));
            // E4B B=1 takes the walk too (M=1 is in its contract): 6.93 -> 6.22 ms.
            // `gemv_k8_unb1`: two k32 steps in flight on the one-tile (M <= 8) arm instead of
            // 12 / (1|2): E4B B=1/4/8 6.14/6.30/6.62 -> 5.82/6.02/6.36 ms (3 and 6: +0.2-0.3).
            // `gemv_k8_max_gw`: the _gw object's walk takes M <= 64 (8 tiles) instead of the
            // two-pass mma walk: B=48/64 11.66/11.98 -> 10.99/11.79 ms, B=32/128 unchanged.
            // `gemv_k8_unb`: 16 k32 load batches (not 12) on the 2..8-tile arms: B=16/32
            // 6.95/8.67 -> 6.77/8.60 ms; 24 loses (8.82 at B=32).
            if k8_ple && !k8_small_hd {
                t.insert("gemv_k8_min".into(), json!(1));
                t.insert("gemv_k8_unb1".into(), json!(2));
                t.insert("gemv_k8_unb".into(), json!(16));
                t.insert("gemv_k8_max_gw".into(), json!(64));
            }
            // Cap 32: the walk beat the wgmma wide arm at B=32 (40.30 vs 41.56 ms); B=48 stays on
            // the wide arm (`gw_min_rows`). Cap 8 lost 2.5 ms at B=16 against cap 16.
            if k8_qwen && !k8_small_hd && !k8_ple {
                // PLOW_NV_GEMV_K8_B1: rungs 1..4 take the walk too (27B B1/8 23.64/28.58 ->
                // 22.74/27.51 ms); its f32 order moved only the knife-edge p99 tail.
                if crate::emit_config::active().nv_gemv_k8_b1 {
                    t.insert("gemv_k8_min".into(), json!(1));
                } else {
                    t.insert("gemv_k8_gw_only".into(), json!(1));
                }
                t.insert("gemv_k8_unb1".into(), json!(2));
                t.insert("gemv_k8_unb".into(), json!(16));
                t.insert("gemv_k8_max_gw".into(), json!(32));
            }
            // PLOW_NV_GEMV_K8_B1 (hd <= 128): Qwen3-ASR 1.7B ctx 128 B=1/2/4/8/16 2.105/2.086/2.100/
            // 2.204/2.327 -> 2.005/2.042/2.042/2.188/2.325 ms, token digests unchanged.
            if k8_small_hd && crate::emit_config::active().nv_gemv_k8_b1 {
                t.insert("gemv_k8_min".into(), json!(1));
                t.insert("gemv_k8_unb1".into(), json!(2));
            }
        }
        // * `fa_rg_wide`: hd256/512 flash decode on the row-group body (a warp per row, K and V
        //   of 4 rows in flight) instead of the tile body. E4B h100 ctx 1024 B=1/8/32/64/128
        //   6.22/6.83/9.61/12.63/17.75 -> 6.15/6.63/9.05/11.98/16.42 ms. E-series only (measured).
        //   The Qwen3.5 hybrid gains 0.8/2.0/2.8 ms at B=16/32/48 (ctx 1K); its bulk KL is at
        //   parity and only the knife-edge p99 tail moved, so other hd256/512 packets take it by
        //   recipe opt-in (PLOW_NV_FA_RG_WIDE).
        let rg_wide_opt_in = crate::emit_config::active().nv_fa_rg_wide
            && s.hd.iter().any(|&h| h == 256 || h == 512);
        if (k8_ple && !k8_small_hd) || rg_wide_opt_in {
            t.insert("fa_rg".into(), json!(1));
            t.insert("fa_rg_wide".into(), json!(1));
        }
        // * `kv_ilv` (PLOW_QWEN_KV_INTERLEAVE): head-interleaved KV rows on every object (the
        //   cache writer and the row-group decode body; other attention arms trap under it).
        if crate::emit_config::active().qwen_kv_interleave {
            assert!(
                t.contains_key("fa_rg")
                    && (crate::emit_config::active().gen_kernels.is_some()
                        || crate::emit_config::active().attn_library),
                "PLOW_QWEN_KV_INTERLEAVE=1 requires the row-group decode body (PLOW_NV_FA_RG_WIDE=1) \
                 and generated or library prefill attention (PLOW_EMIT_GEN_KERNELS / PLOW_EMIT_ATTN_LIBRARY): \
                 the other attention arms trap under interleaved KV"
            );
            t.insert("kv_ilv".into(), json!(1));
        }
        // Row-group body candidates (PLOW_NV_FA_RG_U / PLOW_NV_FA_RGT): defines on the objects that
        // take the body; a recipe opts in after its gate.
        if t.contains_key("fa_rg") {
            if let Some(u) = crate::emit_config::active().nv_fa_rg_u.filter(|&u| u > 0) {
                t.insert("fa_rg_u".into(), json!(u));
            }
            if crate::emit_config::active().nv_fa_rgt {
                t.insert("fa_rgt".into(), json!(1));
            }
        }
        // * `fa_rgm`: hd128 row-group flash decode on the mma.sync item fed by per-warp bulk-copy
        //   rings (PLOW_NV_FA_RGM).
        if s.hd.iter().all(|&h| h <= 128)
            && s.hd.contains(&128)
            && crate::emit_config::active().nv_fa_mma_hd128
        {
            t.insert("fa_rg".into(), json!(1));
            t.insert("fa_rgm".into(), json!(1));
        }
        if t.contains_key("gemv_k8") && k8_small_hd {
            // * `gemv_l2pf`: a decode GEMV block waiting on its gate first has the TMA unit pull
            //   64 KiB of its weight share into L2 (interp_sm120.cu PLOW_NV_GEMV_L2PF_BYTES). Veena
            //   B=1/2/4/8/16/32 3.46/3.44/3.52/3.74/4.14/5.48 -> 3.42/3.27/3.36/3.58/4.02/5.41 ms;
            //   32 KiB 3.40/3.32/3.41/3.63, 128 KiB 3.48/3.31/3.40/3.58, 256 KiB 3.68/3.40/3.42/3.60.
            //   E4B: B=1 +0.25 ms and B>=64 +0.2 ms, so hd <= 128 only.
            t.insert("gemv_l2pf".into(), json!(65536));
        }
        // * `row_slot_twin`: a span-verify packet (PLOW_EMIT_SPAN_VERIFY) gets `_rs` twins of its
        //   decode objects built with PLOW_NV_ROW_SLOT; plain launches keep the objects without the
        //   slot map (it measured +0.6..1.5% on every plain rung).
        if crate::emit_config::active().span_verify {
            t.insert("row_slot_twin".into(), json!(1));
        }
        // * `gemv_wide`: rungs past GV_MM_MAX stream the weights once on wgmma
        //   (op_gemv_wide_sm90.cuh) instead of ceil(B / 32) mma.sync passes. Its split-K tiles are
        //   written by other blocks than their owner, so only dense packets (coarse gates) take it.
        if s.moe_down_inter == 0
            && !s.moe_dec_group
            && s.decode_batch > 32
            && s.decode_gemv_k.iter().all(|k| k % 64 == 0)
        {
            t.insert("gemv_wide".into(), json!(1));
            // * `gw_min_rows`: the first rung the wide arm takes (PLOW_NV_GW_MIN_ROWS; plowrt
            //   launches the full claim from it). Qwen3.8-27B h100 ctx 1K step ms at B16/32/48:
            //   32.98/46.32/49.84 at the GV_MM_MAX+1 default, 33.04/41.51/50.01 from 32,
            //   34.02/41.43/49.86 from 16. Recurrent packets only; dense models are unmeasured.
            if s.ops_present.contains(&op_name(DevOp::QwenGdnStep)) {
                t.insert("gw_min_rows".into(), json!(32));
            }
        }
    }
    // A packet without a decode GEMV (a W8A8 block, no lm_head) still writes interleaved KV, so
    // its objects need the same layout and row-group body.
    // (The runtime refuses a packet whose objects disagree with its cache writers.)
    if sm90a
        && crate::emit_config::active().qwen_kv_interleave
        && crate::emit_config::active().nv_fa_rg_wide
        && crate::emit_config::active().gen_kernels.is_some()
        && !t.contains_key("kv_ilv")
    {
        t.insert("fa_rg".into(), json!(1));
        t.insert("fa_rg_wide".into(), json!(1));
        if let Some(u) = crate::emit_config::active().nv_fa_rg_u.filter(|&u| u > 0) {
            t.insert("fa_rg_u".into(), json!(u));
        }
        t.insert("kv_ilv".into(), json!(1));
    }
    // GB202 (sm_120a): a dense hd <= 128 packet walks its B=1 GEMVs on the tensor cores too.
    // Qwen3-ASR rtx-5090 step_bench ctx 512 B=1/8/16/32, PLOW_GEMV_PREFETCH on, token digests
    // unchanged: 1.7B 2.722/3.091/3.469/4.270 -> 2.630/3.091/3.470/4.268 ms; 0.6B
    // 1.433/1.662/2.038/2.917 -> 1.301/1.660/2.033/2.907.
    if arch == "sm_120a"
        && s.moe_down_inter == 0
        && s.decode_batch >= 2
        && !s.decode_gemv_k.is_empty()
        && s.decode_gemv_k.iter().all(|k| k % 32 == 0)
        && s.hd.iter().all(|&h| h <= 128)
        && !s.ops_present.iter().any(|op| op.starts_with("Moe"))
        && !s.ops_present.contains(&op_name(DevOp::GluStrided))
    {
        t.insert("gemv_mma_b1".into(), json!(1));
    }
    // * `gemv_k8_ops` (PLOW_NV_GEMV_K8_OPS opt-in): rungs 2..16 of those walks take the K-split
    //   walk (op_gemv_k8_sm90.cuh, mma.sync only), which streams on ceil(N / 170) rows per block
    //   where gvmma_partition leaves 42 blocks idle. Qwen3-ASR 1.7B rtx-5090 ctx 1024 B=1/4/16/32,
    //   Gemv + GemvQkv (5): 2.707/3.022/4.026/5.394 -> 2.733/2.893/3.819/5.399 ms, token digests
    //   unchanged; the 0.6B loses (B=16 +2.3%: N=1024 is 7 rows a block, the mma half empty).
    if arch == "sm_120a"
        && s.moe_down_inter == 0
        && s.decode_batch >= 2
        && s.decode_gemv_k.iter().all(|k| k % 32 == 0)
    {
        if let Some(v) = crate::emit_config::active().nv_gemv_k8_ops {
            t.insert("gemv_k8_ops".into(), json!(v));
        }
    }
    // * `norm_fold` (PLOW_DECODE_NORM_FOLD opt-in): the decode object carries the AddNorm fold
    //   arms the packet's o_proj / down / GemvGlu / GemvQkv use.
    if arch.starts_with("sm_") && crate::emit_config::active().decode_norm_fold {
        assert_eq!(
            arch, "sm_120a",
            "PLOW_DECODE_NORM_FOLD: sm_120a decode objects only"
        );
        t.insert("norm_fold".into(), json!(1));
    }
    // * `hnr_fold` (PLOW_DECODE_HNR_FOLD opt-in): the decode object's FlashDecode carries the
    //   HeadNormRope fold arm the packet's flash packets use. PLOW_DEPTH_ATTN_FOLD: the depth
    //   programs' FlashDecode uses it (any sm_ object; the backbone's flash packets stay unfolded).
    let ec = crate::emit_config::active();
    if arch.starts_with("sm_") && ec.decode_hnr_fold.unwrap_or(0) > 0 {
        assert_eq!(
            arch, "sm_120a",
            "PLOW_DECODE_HNR_FOLD: sm_120a decode objects only"
        );
        t.insert("hnr_fold".into(), json!(1));
    }
    if arch.starts_with("sm_") && ec.depth_attn_fold {
        // The fold arm is the hd128 row-group body's, without its bulk-copy rings or KV interleave.
        assert!(
            !["fa_rgt", "fa_rgm", "kv_ilv"]
                .iter()
                .any(|k| t.contains_key(*k)),
            "PLOW_DEPTH_ATTN_FOLD: the row-group body without RGT / RGM / KV interleave"
        );
        t.insert("fa_rg".into(), json!(1));
        t.insert("hnr_fold".into(), json!(1));
    }
    // * `gemv_xk` (PLOW_DECODE_GEMV_XK opt-in): the first rung whose Gemv walk splits K over blocks.
    if let Some(rows) = crate::emit_config::active()
        .decode_gemv_xk
        .filter(|&r| r > 0)
    {
        if arch.starts_with("sm_") {
            assert_eq!(
                arch, "sm_120a",
                "PLOW_DECODE_GEMV_XK: sm_120a decode objects only"
            );
            t.insert("gemv_xk".into(), json!(rows));
            if crate::emit_config::active().decode_gemv_xk_qkv {
                t.insert("gemv_xk_qkv".into(), json!(1));
            }
        }
    }
    // * `gemv_w_cs` (PLOW_DECODE_GEMV_W_CS opt-in): the GEMV walks load weights evict-first.
    if arch.starts_with("sm_") && crate::emit_config::active().decode_gemv_w_cs {
        assert_eq!(
            arch, "sm_120a",
            "PLOW_DECODE_GEMV_W_CS: sm_120a decode objects only"
        );
        t.insert("gemv_w_cs".into(), json!(1));
    }
    if sm90a && crate::emit_config::active().w8a8 && crate::emit_config::active().decode_cublaslt {
        t.insert("fp8_lt_decode".into(), json!(true));
    }
    if crate::emit_config::active().fp8_decode_tc64 {
        let config = crate::emit_config::active();
        let routed_wider = s.decode_batch > 64
            && config.decode_cublaslt_at(s.decode_batch)
            && !config.decode_cublaslt_at(64)
            && s.decode_fp8_gemv_rows.last() == Some(&64);
        assert!(sm90a && (s.decode_batch == 64 || routed_wider) && t.contains_key("gemv_wide")
            && s.ops_present.contains(&op_name(DevOp::GemvFp8)),
            "FP8 TC64 requires an SM90 FP8 64-row decode ladder, optionally with wider cuBLASLt rungs");
        t.insert("fp8_decode_tc64".into(), json!(true));
    }
    // * `fa_spart`: decode attention parks its score partials in smem (op_attention.cuh,
    //   PLOW_NV_FA_SPART) and holds 8 hd256 rows in flight. 12B 11.03/11.45/11.98/13.04/15.24 ->
    //   10.99/11.30/11.67/12.59/14.35. Of that, 0.10/0.17/0.10 ms at B=1/4/16 is the larger smem
    //   claim by itself (same kernels with a 40-128 KiB arena floor: 10.93/11.81/15.14; cliff at
    //   208 KiB). DENSE only: on the 26B every extra KiB of claim costs the per-slot MoE rung
    //   (B=4 9.55 -> 9.71 at 24-40 KiB, 9.99 at 57) more than attention gains.
    // * `fa_tc_hd512`: the hd512/GQA8 layers score and accumulate on the tensor cores
    //   (PLOW_NV_FA_TC_GQA8_HD512). Neutral at ctx 1024 (10.99/11.67/14.35 -> 11.02/11.66/14.29),
    //   and the long-context term: ctx 8192 B=1/4 11.30/12.99 -> 11.14/12.19.
    // * A MoE packet takes the hd256 depth alone (chosen per tile, no partials, no extra claim):
    //   26B B=8/16 12.76/15.52 -> 12.69/15.29 at depth 4 with B<=4 unchanged (depth 8: 15.24, but
    //   +0.06 at B=2/4).
    if sm90a && s.moe_down_inter == 0 && s.decode_batch >= 2 {
        t.insert("fa_spart".into(), json!(8));
        t.insert("fa_tc_hd512".into(), json!(1));
    } else if sm90a && s.moe_down_inter > 0 && s.decode_batch >= 8 {
        t.insert("fa_rb256".into(), json!(4));
    }
    // * `gf256`: sliding (hd256) decode reads each KV row once for 4 query heads instead of twice
    //   at GF 2 when every hd256 site has a GQA-4 group (Gemma-4 E4B: 8 q / 2 kv heads).
    if sm90a && s.gqa_hd256 != u32::MAX && s.gqa_hd256 % 4 == 0 && s.gqa_hd256 > 0 {
        t.insert("gf256".into(), json!(4));
    }
    let cfg = crate::emit_config::active();
    let explicit_gf_full = cfg.attention_decode_balance_gf.is_some() || cfg.fa_gf_full.is_some();
    if s.gqa > 0 && (s.full_kv_heads == 1 || (explicit_gf_full && s.hd.contains(&512))) {
        // The template is instantiated at 1|2|4|8; 16 (the whole Gemma-4-12B group, one K/V
        // stream for all 16 heads) only when the emit asks for it, on the wide-reduction arm.
        // An emit that names the group (PLOW_ATTENTION_DECODE_BALANCE_GF or PLOW_FA_GF_FULL) gets
        // the object it sized the full-layer nsplit for (`fa_gf_full`), regardless of full_kv_heads.
        let gf = if explicit_gf_full {
            let v = crate::fa_gf_full();
            assert!(
                s.gqa % v == 0,
                "full-layer decode GF {v} must divide the GQA group {}",
                s.gqa
            );
            v
        } else {
            let g = next_pow2(s.gqa).min(8);
            if s.gqa % g == 0 {
                g
            } else {
                1
            }
        };
        t.insert("gf_full".into(), json!(gf));
        // The routed rungs' light hd512 attention may carry a wider group than the interpreter.
        if let Some(light) = crate::emit_config::active().fa_gf_light512 {
            assert!(
                matches!(light, 8 | 16),
                "PLOW_FA_GF_LIGHT512 must be 8 or 16, got {light}"
            );
            if light != gf && s.gqa % light == 0 {
                t.insert("gf_light512".into(), json!(light));
            }
        }
    }
    // * `fa_mmaqk`: the emit's PLOW_FA_MMAQK, opt-in. Object-paired (the score arm and its smem
    //   claim change), so it rides in `tuning` and the pairing hash.
    // An explicit PLOW_FA_MMAQK=0 is off, not "unset".
    if let Some(v) = crate::emit_config::active().fa_mmaqk {
        if v != 0 {
            t.insert("fa_mmaqk".into(), json!(v));
        }
    } else if dense_tune && s.gqa >= 2 {
        // * `fa_mmaqk` bit 2: hd64/hd128 decode scores on the tensor cores. h100 step_bench ms at
        //   B=1/8/32 ctx 1024, Veena (hd128, GQA 3): 3.648/4.858/6.881 -> 3.514/4.513/6.405;
        //   ctx 1900: 3.770/5.415/8.171 -> 3.615/4.978/7.518.
        t.insert("fa_mmaqk".into(), json!(4));
    }
    t
}

/// `emit_config` — the RESOLVED knob configuration that produced this blob.
///
/// The deliberate exception to this module's "derive from the instruction stream, never from
/// intent" rule, and it has to be one: the point of the section is precisely to record the
/// intent, because a rebuild cannot reconstruct it from the packet. A knob that changed nothing
/// about this model still has to appear — "PLOW_GLM_GF was unset" is what makes the next emit's
/// diff mean something.
///
/// It is a SEPARATE top-level key, outside `pairing_hash`'s `union`/`objects`/`tuning`: the
/// knobs describe how the packet was built, not what the object must compile, and a knob that
/// changed no arm must not invalidate an otherwise-good packet/object pair.
///
/// `replay` is the actionable half — the env assignments a rebuild needs, which is every knob
/// whose value came from a flag or an env var. Defaults are omitted deliberately, because
/// writing them down would PIN them: a default that is later promoted should reach a replayed
/// build, and a replay that froze today's defaults would silently opt out of every such
/// promotion. Production defaults are omitted for the same reason — they are derived from arch
/// and capabilities, so a replay reproduces them by re-deriving them.
/// Emit-affecting env vars read OUTSIDE [`crate::emit_config::EmitConfig`], so `build.json` can
/// at least say they were set.
///
/// These are read straight from the environment in `packet::devbuild`, where there is no field to
/// carry a value, a source and a default — several were fields once and were deliberately deleted
/// (see `every_field_has_a_reader`'s message). So they cannot appear in `replay`. A replay from
/// that section reproduces the blob byte-for-byte EXCEPT where one of these was set, which is a
/// silent difference and was measured as one: `PLOW_MLA_PF_V2` on a GLM-5.3 TP4 replay.
///
/// Naming them is not a fix — promoting a read to a field is — but it turns "the replay does not
/// match and nobody knows why" into "the replay does not match and here is the variable".
///
/// `emit_config::tests::unrecorded_env_list_is_complete` keeps this honest against the source.
pub(crate) const UNRECORDED_ENV: &[&str] = &[
    "PLOW_BLOCK",
    // BOTH a field and a raw read, which is the worst case rather than a duplicate entry.
    // `EmitConfig` declares `uniseg`, so `build.json` records a value for it under `knobs` — but
    // `packet::devbuild`, where `uniseg` is computed, consults the ENVIRONMENT rather than the
    // field. Set the field programmatically without the variable and the
    // packet ignores it; the manifest still reports the field. Listing it here means the manifest
    // carries what the builder actually saw alongside what the field claimed.
    "PLOW_UNISEG",
    "PLOW_CHAIN_BYPASS",
    "PLOW_FUSE_XR_ATTNRES",
    "PLOW_GQ_ORDER",
    "PLOW_MLA_PF_V2",
    "PLOW_MLA_PF_AITER",
    "PLOW_MOE_DECODE_STANDALONE",
    "PLOW_PHASE_OBJECTS",
    "PLOW_SEG_CLASS_SLICE",
    // SEG_FA256_GQA2, SEG_FA512 and SEG_PURE_GEMM: the packet crate retains an env fallback for
    // direct callers, while plowc carries the resolved EmitConfig field into its SegKnobs snapshot.
    "PLOW_SEG_FA256_GQA2",
    "PLOW_SEG_FA512",
    "PLOW_SEG_PER_OP",
    "PLOW_SEG_PURE_GEMM",
    "PLOW_SEG_SLICE_ALL",
    "PLOW_SEG_V2",
    "PLOW_XR_WAVE_RS",
];

fn emit_config_section() -> Value {
    let knobs = crate::emit_config::knobs_or_env();
    let mut replay: BTreeMap<String, Value> = BTreeMap::new();
    for k in &knobs {
        if matches!(k.source, "cli" | "env") {
            if let Some(env) = &k.env {
                replay.insert(env.clone(), json!(k.value));
            }
        }
    }
    json!({
        "note": "every knob EmitConfig declares, its resolved value, and where that value came \
                 from (clap's own ValueSource, not inferred). `replay` is the env assignments \
                 that reproduce this configuration; defaults are omitted so a replayed build \
                 follows the tree's defaults rather than pinning today's.",
        // The boundary is stated because it is not obvious and it is load-bearing: this covers
        // the knobs `EmitConfig` DECLARES, which is what `no_raw_env_reads` keeps devgen's own
        // emit knobs to. An emit-affecting env var read outside `EmitConfig` is invisible here
        // exactly as it is invisible everywhere else — measured: a GLM-5.3 TP4 replay from this
        // section reproduces the blob byte-for-byte except for `PLOW_MLA_PF_V2`, which is read
        // in `crates/packet/src/devbuild.rs` and is not a field. Promoting such a read to a
        // field is what makes it recordable; nothing here can record what it cannot see.
        "covers": "knobs declared by EmitConfig; env vars read outside it are named under \
                   `unrecorded_env`, which reports their value but cannot describe them",
        "knob_count": knobs.len(),
        "replay": replay,
        // The gap the note above describes, made VISIBLE rather than merely admitted. Only vars
        // actually present are listed, so an ordinary build emits `{}`.
        "unrecorded_env": UNRECORDED_ENV
            .iter()
            .filter_map(|k| std::env::var(k).ok().map(|v| (k.to_string(), json!(v))))
            .collect::<Map<_, _>>(),
        "knobs": knobs.iter().map(|k| json!({
            "id": k.id,
            "env": k.env,
            "value": k.value,
            "source": k.source,
        })).collect::<Vec<_>>(),
    })
}

/// Render the neutral facts into ONE toolchain's flags. This is the only place
/// in the manifest pipeline that knows `-D` spellings exist.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Backend {
    /// `nvcc` → `.cubin` (sm_120a, sm_90a).
    Nvcc,
}

/// `requires` = CORRECTNESS. A mismatch traps today: the interpreter's dispatch
/// `switch` has a `default: __trap()`, so a packet carrying an opcode the object
/// was not built with is a `CUDA_ERROR_LAUNCH_FAILED` at first launch that reads
/// like a driver bug.
///
/// `recommends` = PERFORMANCE. Wrong here costs throughput, not correctness.
fn backend_nvcc(f: &Map<String, Value>, t: &Map<String, Value>, s: &Shapes) -> Value {
    let on = |k: &str| f.get(k).and_then(Value::as_bool).unwrap_or(false);
    // PLOW_NV_GEMMA=1 only when the packet uses head dims > 128 (Gemma-family
    // hd256/512). A Qwen-only (hd=128) packet must NOT carry this flag — the
    // Gemma build drops the hd=128 arm entirely.
    let mut req = Vec::new();
    if on("norm_weight_offset") {
        req.push("PLOW_NV_GEMMA3=1".into());
    }
    if s.hd.iter().any(|&h| h > 128) || s.moe_down_inter > 0 {
        req.push("PLOW_NV_GEMMA=1".to_string());
    } else if on("fp8_gemv") {
        req.push("PLOW_NV_W8A16=1".to_string());
    }
    if on("qwen_gdn") {
        req.push("PLOW_NV_QWEN_GDN=1".into());
    }
    if on("qwen_gdn") && s.gqa % 2 == 0 {
        req.push("PLOW_NV_FA_GF=2".into());
    } else if s.hd.iter().all(|&h| h <= 128) && s.gqa > 1 && s.gqa % 4 != 0 {
        // The hd128 flash-decode arm defaults to GF 4 and traps unless GF | gqa.
        let gf = if s.gqa % 2 == 0 {
            2
        } else {
            crate::odd_group_gf(s.gqa)
        };
        req.push(format!("PLOW_NV_FA_GF={gf}"));
    }
    if on("w8a8") {
        req.push("PLOW_NV_W8A8=1".into());
        if on("qwen_gdn") {
            req.push("PLOW_NV_FP8_M1=1".into());
            req.push("PLOW_NV_QUANT_FP8_VLLM=1".into());
            // `plow_w8a8_vllm_prefill_abi` is 1 only for the qualified prefill epilogue.
            if s.prefill_fp8_gemm {
                req.push("PLOW_NV_FP8_PF_SCALE_WFIRST=1".into());
            }
            if s.prefill_fp8_gemm || on("qwen_fp8_m1_tma") {
                req.push("PLOW_NV_TMA_GEMM=1".into());
            }
            if on("qwen_fp8_m1_tma") {
                req.push("PLOW_NV_FP8_M1_TMA=1".into());
                req.push("PLOW_NV_FP8_M1_XCACHE=1".into());
                req.push("PLOW_NV_FP8_M1_FAST_ACCUM=1".into());
                req.push("PLOW_NV_FP8_M1_BK1024=1".into());
            }
        }
    }
    if on("fp8_kv") {
        req.push("PLOW_FP8_KV=1".into());
    }
    if on("prefill_span") {
        req.push("PLOW_NV_FA_PIPE=0".into());
    }
    if on("prefill") {
        req.push("PLOW_NV_PREFILL=1".into());
        if s.prefill_gemv {
            req.push("PLOW_NV_PF_GEMV_HEAD=1".into());
        }
    }
    if on("dsa_decode_batch") {
        req.push("PLOW_DSA_DECODE_BATCH=1".into());
    }
    if on("dcp_index_canon") {
        req.push("PLOW_DCP_INDEX_CANON=1".into());
    }
    let mut rec = Vec::new();
    if let Some(v) = t.get("gv_mm_max").and_then(Value::as_u64) {
        rec.push(format!("GV_MM_MAX={v}"));
    }
    if let Some(v) = t.get("gf_full").and_then(Value::as_u64) {
        rec.push(format!("PLOW_NV_FA_GF_FULL={v}"));
    }
    if let Some(v) = t.get("gf_light512").and_then(Value::as_u64) {
        rec.push(format!("PLOW_NV_FA_GF_LIGHT512={v}"));
    }
    json!({ "requires": req, "recommends": rec })
}

/// The `backends` block: one entry per backend that could serve this packet.
///
/// The AMD entry is keyed by the TARGET arch, not by the literal `gfx950`. A manifest that says
/// `"arch": "gfx942"` beside a `"gfx950"` backend describes an object nobody should build: a
/// consumer following the key compiles for the wrong ISA, and one following `arch` gets a define
/// set tuned for 160 KiB of LDS it does not have. A non-AMD compile keeps the `gfx950` key so the
/// manifest still answers "what would an AMD object need?" for the target this tree has always
/// described, and the NV-side artifacts are unchanged.
fn backends(
    arch: &str,
    f: &Map<String, Value>,
    s: &Shapes,
    union: &BTreeSet<Arm>,
    t: &Map<String, Value>,
) -> Value {
    let amd_key = if arch.starts_with("gfx") {
        arch
    } else {
        "gfx950"
    };
    let gf_full = t.get("gf_full").and_then(Value::as_u64);
    json!({
        "nvcc": backend_nvcc(f, t, s),
        amd_key: backend_amd(amd_key, f, s, union, gf_full),
    })
}

/// Render the neutral facts into the AMD (`hipcc` → `.hsaco`) define set for `arch`.
///
/// `backend_nvcc` was the only renderer, so an AMD build had to be derived by hand from the
/// features — and `scripts/gfx950_objects.py` grew a FEATURE→AXIS map to do exactly that. This is
/// that map, in the file that owns the facts.
///
/// TWO LISTS, and the split is the same one `backend_nvcc` makes: `requires` is CORRECTNESS —
/// leave one out and an opcode has no arm. On AMD that is worse than on NVIDIA, because the
/// dispatch `default:` does not `__trap()`, it writes NOTHING: the packet runs, the buffer keeps
/// whatever was in it, and the failure surfaces as an accuracy bug. Three separate instances of
/// exactly that shape were found in one week (`GEMM_SMALL` missing from the fp8 prefill object,
/// the flash object chosen without following the KV axis, and the KV axis silently dragging the
/// weight axis), which is why this belongs in the manifest rather than in a script.
///
/// NOT rendered here: which OBJECT to build. That is a function of the cmake table
/// (`runtime/CMakeLists.txt`), which pairs define-sets with kernel symbols and register budgets,
/// and restating it here is precisely the drift this file exists to prevent —
/// `scripts/gfx950_objects.py` PARSES that table, which is the right relationship. This renders the
/// defines a covering object must have been built with; matching them to a row is the script's job.
///
/// ARCH-KEYED, not gfx950-only. The two CDNA levels do not take the same define set: CDNA3 has
/// 64 KiB of workgroup LDS against CDNA4's 160 KiB, so gfx950's default GEMM stage arena does not
/// fit and the object silently gets a different tile. Those tile/stage defines therefore belong in
/// `requires` on gfx942 for the same reason every other entry here does — leave them out and the
/// build is wrong rather than merely slow. The authority for the set is
/// `kernelcaps::targets::prefill_recipe`, which is what actually builds the object; this renders
/// the same facts into the manifest so a consumer reading the artifact and a consumer running the
/// recipe cannot disagree.
fn backend_amd(
    arch: &str,
    f: &Map<String, Value>,
    s: &Shapes,
    union: &BTreeSet<Arm>,
    t_gf_full: Option<u64>,
) -> Value {
    let on = |k: &str| f.get(k).and_then(Value::as_bool).unwrap_or(false);
    let has = |n: &str| union.iter().any(|a| a.op == n);

    let mut req: Vec<String> = Vec::new();
    // CDNA3 LDS budget. `GM_DBUF=1` single-buffers the GEMM stage, which is what makes the
    // 192x256 tile fit 64 KiB at eight waves; on CDNA4 the double-buffered default fits and is
    // faster, so this is genuinely arch-conditional and not a tuning preference.
    //
    // Spelled from `hwspec`'s per-arch geometry rather than as literals: this manifest is what a
    // consumer CHECKS an object against, so a stale copy here reports a mismatch on a correctly
    // built object (or, worse, passes a wrongly built one).
    // gfx1201 builds wave64 on the same 64 KiB tile arm, so it takes the same set.
    if matches!(arch, "gfx942" | "gfx1201") && !s.prefill_buckets.is_empty() {
        let g = hwspec::IsaLevel::Gfx942
            .geometry()
            .expect("gfx942 geometry");
        req.push("PLOW_WG_WAVES=8".into());
        req.push(format!("GM_DBUF={}", g.gemm_stage_buffers));
        req.push(format!("GM_BM={}", g.gemm_tile.bm));
        req.push(format!("GM_BN={}", g.gemm_tile.bn));
    }
    // Phase. A packet with prefill buckets needs the prefill object; the decode object is always
    // needed because every packet has a decode program.
    if !s.prefill_buckets.is_empty() {
        req.push("PLOW_BUCKET_DECODE=0".into());
    }
    // Weight/activation axis. Both fp8 profiles compile under PLOW_FP8; w8a8 additionally needs
    // the activation-quant arm, and emitting w8a16 for this target is refused upstream anyway.
    if on("fp8_weights") {
        req.push("PLOW_FP8=1".into());
    }
    if has("QuantFp8Block128") {
        req.push("PLOW_HAS_QUANT_FP8_BLOCK128=1".into());
    }
    if has("GemmFp8Block128") {
        req.push("PLOW_HAS_GEMM_FP8_BLOCK128=1".into());
    }
    if has("MlaBmmFp8") {
        req.push("PLOW_HAS_MLA_BMM_FP8=1".into());
    }
    if has("GemmFp8Block128Split4") {
        req.push("PLOW_HAS_GEMM_FP8_BLOCK128_SPLIT4=1".into());
    }
    if has("Sum4Bf16") {
        req.push("PLOW_HAS_SUM4_BF16=1".into());
    }
    for (op, define) in [
        ("MoeGluFp8Block128", "PLOW_HAS_MOE_GLU_FP8_BLOCK128=1"),
        ("MoeQuantFp8Block128", "PLOW_HAS_MOE_QUANT_FP8_BLOCK128=1"),
        ("MoeDownFp8Block128", "PLOW_HAS_MOE_DOWN_FP8_BLOCK128=1"),
    ] {
        if has(op) {
            req.push(define.into());
        }
    }
    if on("w8a8") {
        req.push("PLOW_W8A8=1".into());
    }
    if on("fp8_kv") {
        req.push("PLOW_FP8_KV=1".into());
    }
    if on("mxfp4_weights") {
        req.push("PLOW_MXFP4=1".into());
    }
    // MLA family. The attention prefill and the MoE prefill are SEPARATE axes: the grouped expert
    // GEMM is a second full MFMA body in a bucket already at the register cliff, so an
    // attention-only object must not carry it.
    if has("FlashMlaPrefill") || has("FlashMlaPrefillFp8") || has("FlashGatherPrefill") {
        req.push("PLOW_MLA_PREFILL=1".into());
    }
    if on("moe_prefill") {
        req.push("PLOW_MOE_PREFILL=1".into());
    }
    // DeepSeek-V4 CSA2 (ops 212/213/217). Its own axis for the same reason PLOW_MOE_PREFILL has one:
    // the compressor is a second pooling body with its own LDS staging, and only a V4 object can
    // reach it. An object without the axis has no case for either op, so a CSA2 packet would fall
    // through the interpreter's switch -- which is what `plow_dsv4_csa2_arm` lets the loader
    // refuse instead.
    if has("CompressPool") || has("CompressRopeQuant") || has("RopeInverseO") {
        req.push("PLOW_DSV4_CSA2=1".into());
    }
    // Engram (ops 214/215). Separate from CSA2 above: V4 has the compressor without the tables, and
    // only two V4.1 layers carry one. An object without the axis has no case for the op, so the
    // packet would run as a no-op and the stream would simply lose its memory contribution.
    if has("EngramGate") || has("EngramEmbed") {
        req.push("PLOW_DSV41_ENGRAM=1".into());
    }
    // V4.1's [32,32] ue8m0 block-fp8 GEMM (op 216). Its own axis, not folded into the Engram one:
    // the projections need it on EVERY layer where Engram is on two, and a V4.1 object could in
    // principle want one without the other. Without the axis there is no case for op 216 and the
    // packet would fall through the switch, leaving every projection's output untouched.
    if has("GemmFp8Mx") {
        req.push("PLOW_DSV41_BLKFP8=1".into());
    }
    // Op 142, the per-head norm + interior-range rotary. Qwen's name, but DeepSeek-V4.1 dispatches
    // it for its own RoPE: `head_dim` 512 contains the 64 rope dims as a SUFFIX, which is what the
    // op's `rot_offset` expresses. The arm is behind `PLOW_QWEN_GDN` and an object without it
    // leaves `q`/`kv` unrotated -- every position attends as if it were position zero, which reads
    // as a long-context regression rather than as a missing kernel.
    // Muse Spark's block ops are compiled with the same axis (`op_muse.h`).
    if has("QwenHeadNormRope")
        || has("MuseRmsNorm")
        || has("MuseResidualGate")
        || has("MuseMoeCombineNorm")
        || has("MuseNormGateNorm")
    {
        req.push("PLOW_QWEN_GDN=1".into());
    }
    if on("a4w4") {
        req.push("PLOW_MOE_PF_A4W4=1".into());
    }
    if has("KdaConvStateStepG") {
        req.push("PLOW_KDA_CONV_STEP_DB=1".into());
    }
    if on("materialized_residual_input") {
        req.push("PLOW_MATERIALIZED_RESIDUAL_INPUT=1".into());
    }
    if on("attnres_decode_mwg") {
        req.push("PLOW_ATTNRES_DECODE_MWG=1".into());
    }
    if has("KdaChunkPrepare") || has("KdaChunkIntra") || has("KdaChunkWu") || has("KdaChunkCarry") {
        req.push("PLOW_KDA_CHUNK=1".into());
    }
    // Sequence-parallel seams: the split collective arms (ops 25/26) and the host's band-view
    // binding. An object without them would run the packet as a silent no-op.
    if has("XReduceScatter") || has("XAllGather") {
        req.push("PLOW_SEQ_PAR_SEAMS=1".into());
    }
    // Row-split sparse attention's cross-GPU head/row transpose (op 160). An object without
    // the arm would run the packet as a silent no-op — the AMD dispatch's `default:` neither
    // writes nor traps.
    if has("XAllToAllHeads") {
        req.push("PLOW_ROWSPLIT_A2A=1".into());
    }
    // Decode context parallelism's owner gather (ops 181/182): same silent-no-op hazard.
    if has("DcpKvPack") || has("XDcpGather") || has("DcpKvScatter") {
        req.push("PLOW_DCP_GATHER=1".into());
    }
    if union.iter().any(|a| {
        matches!(a.op.as_str(), "KdaChunkWu" | "KdaChunkCarry")
            && a.variant.as_deref().is_some_and(|v| v.ends_with("_qpre"))
    }) {
        req.push("PLOW_KDA_CHUNK_QPRE=1".into());
    }
    // Runtime-flag arms (packet i[7] on ops 85/86/87): every object built since the arms landed
    // carries them (unconditional plow_moe_pf_*_arm markers in op_moe.h); an OLDER object would
    // store f32 into a half-sized part buffer / matmul fp8 bytes as bf16 — refuse at load.
    if on("moe_pf_part16") {
        req.push("PLOW_MOE_PF_PART16=1".into());
    }
    if on("moe_pf_a8") {
        req.push("PLOW_MOE_PF_A8=1".into());
    }
    // W8A8 grouped MoE prefill: a BUILD axis (`#if PLOW_MOE_PF_W8A8`), set by plow_config.h.
    if on("moe_pf_w8a8") {
        req.push("PLOW_MOE_PF_W8A8=1".into());
    }
    // L4 combine fold: a BUILD axis of the tagged decode object (`#if PLOW_XR_COMBINE_FOLD`).
    if on("xr_combine_fold") {
        req.push("PLOW_XR_COMBINE_FOLD=1".into());
    }
    if on("xr_hcpost") {
        req.push("PLOW_XR_HCPOST=1".into());
    }
    // L3 f_b fold: a BUILD axis of the decode object (`#if PLOW_KDA_FB_FOLD`).
    if on("kda_fb_fold") {
        req.push("PLOW_KDA_FB_FOLD=1".into());
    }
    // L7 fused decode arm: a BUILD axis of the decode object (`#if PLOW_KDA_DECODE_FUSED_ARM`).
    if on("kda_decode_fused_arm") {
        req.push("PLOW_KDA_DECODE_FUSED_ARM=1".into());
    }
    // The fused 86->87 decomposition. Unlike the two above this is a BUILD axis (the atomic
    // branch is `#if PLOW_MOE_PF_ATOMIC`), so an object may genuinely not have it.
    if on("moe_pf_atomic") {
        req.push("PLOW_MOE_PF_ATOMIC=1".into());
    }
    // The DETERMINISTIC twin — a BUILD axis for the same reason, and mutually exclusive with it.
    if on("moe_pf_det") {
        req.push("PLOW_MOE_PF_DET=1".into());
    }
    // T11 GLU-into-quant fold (QuantFp8 t3/t4/i2). Same class as the two above and the reason
    // this entry exists at all: the fold deletes the `Glu` packet, and the AMD dispatch ignored
    // t3/t4 for its whole life — so the packet quantized an `fu` nothing had written and the
    // model answered fluently and wrongly. Unconditional arm, so the marker is the whole test.
    if on("quant_glu_fold") {
        req.push("PLOW_T11_GLUQUANT=1".into());
    }
    // Dense causal KV-split partial layout (op 51 i[6] low bits): an older object's V2 arm
    // writes nsplit=1 partials while the merge reads ns of them — refuse at load.
    if on("mla_pf_ns") {
        req.push("PLOW_MLA_PF_NS=1".into());
    }
    if on("mla_prefill_fp8_split") {
        req.push("PLOW_MLA_PREFILL_FP8_SPLIT=1".into());
    }
    // The W_ofold fusion (op 51 i[6] bit 8): the FLASH object must carry the ofold-aware V2
    // arm AND the serve must route MLA prefill there (PLOW_MLA_PF_V2=1) — the 8-wave kernel
    // ignores i[6] and the fused GEMM would read unnormalized f32 partials as bf16. plowrt
    // enforces both.
    if on("glm_ofold") {
        req.push("PLOW_GLM_OFOLD=1".into());
    }
    if on("dsa_select_local") {
        req.push("PLOW_DSA_SELECT_LOCAL=1".into());
    }
    if on("dsa_select_split") {
        req.push("PLOW_DSA_SELECT_SPLIT=1".into());
    }
    if on("dsa_decode_batch") {
        req.push("PLOW_DSA_DECODE_BATCH=1".into());
    }
    if on("dcp_index_canon") {
        req.push("PLOW_DCP_INDEX_CANON=1".into());
    }
    if on("mla_sparse_fp8") {
        req.push("PLOW_MLA_SPARSE_FP8=1".into());
    }
    // The DSA sparse V2 prefill arm (op 51 t[7] = union table). A BUILD AXIS that is OFF by
    // default, so this is the strongest entry in the list after PLOW_K3: absence does not mean
    // "older object", it means "no gathered body was compiled". The dense arm it falls back to
    // does not read t[7] and does not trap — it runs full causal attention on a model trained
    // sparse. plowrt additionally requires the V2 ROUTING itself (PLOW_MLA_PF_V2=1), for the
    // same reason PLOW_GLM_OFOLD does: without it the MLA segments land on the 8-wave kernel,
    // which has no gathered arm for op 51 at all.
    if on("glm_dsa_pf") {
        req.push("PLOW_DSA_PF_ARM=1".into());
    }
    if on("dsa_prep") {
        req.push("PLOW_DSA_PREP=1".into());
    }
    // A NoPE (zero-rope) MLA prefill needs the `d_flash_mla_prefill_v2<512, 0>` instantiation.
    // The arm is default-ON and costs nothing (same body at DR=0: identical VGPR/AGPR/LDS/spill,
    // measured), so unlike PLOW_DSA_PF_ARM absence here means "object predates the arm" rather
    // than "object chose not to pay for it" — but the remedy is the same rebuild either way, and
    // the object traps rather than reading a rope half that is not there.
    if on("mla_pf_nope") {
        req.push("PLOW_MLA_PF2_NOPE_ARM=1".into());
    }
    // The DECODE q-rope fold (op 50 t[7]). The arm is a runtime branch inside
    // `d_flash_mla_decode`, so every object built since it landed carries the marker and every
    // older one does not. Getting this wrong is silent in the worst way: an old object stages
    // `t[3]` as if it were already roped, so the query is UNROPED, attention still runs, and the
    // model answers fluently and wrongly. plowrt refuses the pairing at load.
    if on("glm_fuse_rope") {
        req.push("PLOW_GLM_FUSE_ROPE=1".into());
    }
    // The DECODE q-norm fold (op 22 t[7]). Unlike the rope fold this arm is a BUILD AXIS, not an
    // unconditional runtime branch — an object built without `-DPLOW_GLM_FUSE_QNORM=1` has no
    // fold body at all — so the marker is conditional and its absence means the object cannot
    // run the packet, not merely that it predates it. The failure is the same silent class: the
    // raw pre-norm q_a row goes straight into the projection, attention still runs, and the model
    // answers fluently and wrongly.
    if on("glm_fuse_qnorm") {
        req.push("PLOW_GLM_FUSE_QNORM=1".into());
    }
    if on("glm_fuse_post") {
        req.push("PLOW_GLM_FUSE_POST=1".into());
    }
    if on("glm_hc_norm_fold") {
        req.push("PLOW_GLM_HC_NORM_FOLD=1".into());
    }
    if on("glm_hc_post_fold") {
        req.push("PLOW_GLM_HC_POST_FOLD=1".into());
    }
    if on("glm_hc_pre_tail") {
        req.push("PLOW_GLM_HC_PRE_TAIL=1".into());
    }
    if on("glm_hc_mix_split") {
        req.push("PLOW_GLM_HC_MIX_SPLIT=1".into());
    }
    if on("glm_hc_fuse_dec") {
        req.push("PLOW_GLM_HC_FUSE_DEC=1".into());
    }
    if on("gemm_small_group") {
        req.push("PLOW_GLM_KDA_PROJ_GROUP=1".into());
    }
    if on("glm_fuse_seam_rn") {
        req.push("PLOW_GLM_FUSE_SEAM_RN=1".into());
    }
    // The fused decode QKV/GLU emitted against a STATED arena (PLOW_DEC_STAGE_HALVES). The
    // object must publish the arena it was built at so plowrt can compare M*K against it —
    // an object that predates the marker cannot be checked, and the fused bodies stage past
    // the end of LDS rather than trapping.
    if on("dec_stage_halves") {
        req.push("PLOW_DEC_STAGE_HALVES=1".into());
    }
    // KIMI-K3's BLOCK ops. Not a prefill axis and not a precision one — a model axis, and the only
    // arm flag here that both buckets need. Its absence is the most completely silent failure this
    // list can describe: AttnRes replaces the residual ADD twice in every layer, `situ` is the
    // activation on every GLU, and the KDA recurrence is 69 of 93 mixers. An object without
    // PLOW_K3 skips all of it through the non-trapping `default:` and returns fluent output from
    // a model that is missing most of itself.
    if has("AttnRes")
        // DeepSeek-V4.1's mHC. Not Kimi ops and not KDA, but they live inside the same
        // `#if PLOW_K3` block (interp.hip:3485-3887), so the axis that compiles them is the same
        // one -- and the failure is the one this rule's header describes, on a model where the
        // hyper-connection IS the residual stream. Without the arm, `HyperConnPost` writes
        // nothing, every layer's residual stays whatever the seed left, and the run completes.
        || has("HyperConnPre")
        || has("HyperConnPost")
        || has("GemvF32")
        || has("SituGlu")
        || has("MlaOutGate")
        || has("KdaStateStep")
        || has("KdaStateStepG")
        || has("KdaConvStateStepG")
        || has("KdaConv")
        || has("KdaConv3")
        || has("KdaGatedNorm")
        || has("KdaChunkPrepare")
        || has("KdaChunkIntra")
        || has("KdaChunkWu")
        || has("KdaChunkCarry")
    {
        req.push("PLOW_K3=1".into());
    }
    // A prefill lm_head emitted as GEMV needs `case PLOW_DOP_GEMV` in the prefill object. It is
    // unconditional there today, so this is documentation of a dependency rather than a flag —
    // recorded in `recommends` so a future object that compiles it out is caught by the pairing
    // hash rather than by a silent no-op.
    let mut rec: Vec<String> = Vec::new();
    // FA_GF_FULL is a PAIRED value: the packet's nsplit is derived from it and the kernel decides
    // how many query heads a work item carries from it, so the two MUST agree or they disagree
    // about the same number. `backend_nvcc` renders the sm_120 spelling; without the AMD spelling
    // here, setting the env var moved only the packet half and the gfx950 kernel kept its built-in
    // default. Same value, both backends, so the pair cannot drift.
    if let Some(v) = t_gf_full {
        rec.push(format!("PLOW_FA_GF_FULL={v}"));
    }
    if !s.prefill_buckets.is_empty() && has("Gemv") {
        rec.push("prefill object must dispatch PLOW_DOP_GEMV (lm_head at M=1)".into());
    }
    json!({ "requires": req, "recommends": rec })
}

/// Which program owns each ceiling, and whether one program forces a ceiling the
/// others do not.
///
/// The object's register/smem footprint is the WORST CASE over every arm compiled
/// into it, and today every prefill bucket lives in one object — so the ceiling is
/// guessed, not attributed. This does not measure registers (that needs `ptxas`);
/// it reports the arm sets that DETERMINE them, which is the part nobody can
/// currently state. A program whose arm set is a strict superset of every other
/// program's of the same kind is a SPLIT CANDIDATE: giving it its own object is
/// the same trick the tree already uses at whole-object granularity (decode vs
/// prefill vs seg-GEMM exist precisely so prefill's hungry arms do not stack onto
/// decode's budget).
///
/// Emitting the recommendation is the whole job here. Actually splitting needs
/// `plowrt` to load and select among several prefill modules, which is a separate
/// and larger piece of work.
fn analysis(progs: &[ProgramArms]) -> Value {
    let mut widest: BTreeMap<&str, (u32, usize)> = BTreeMap::new();
    for p in progs {
        let e = widest.entry(p.kind).or_insert((p.t, p.arms.len()));
        if p.arms.len() > e.1 {
            *e = (p.t, p.arms.len());
        }
    }
    let owns: Vec<Value> = widest
        .iter()
        .map(|(k, (t, n))| json!({ "kind": k, "t": t, "arms": n }))
        .collect();

    // A split candidate carries arms no other program of its kind carries.
    let mut split = Vec::new();
    for p in progs {
        let others: BTreeSet<&Arm> = progs
            .iter()
            .filter(|q| {
                q.kind == p.kind
                    && (q.t != p.t
                        || q.seg != p.seg
                        || q.packed_prefill_only != p.packed_prefill_only
                        || q.rowsplit_only != p.rowsplit_only)
            })
            .flat_map(|q| q.arms.iter())
            .collect();
        let uniq: Vec<String> = p
            .arms
            .iter()
            .filter(|a| !others.contains(a))
            .map(Arm::key)
            .collect();
        if !uniq.is_empty() && progs.iter().filter(|q| q.kind == p.kind).count() > 1 {
            split.push(json!({
                "kind": p.kind, "t": p.t, "segment": p.seg, "exclusive_arms": uniq,
            }));
        }
    }
    json!({
        "ceiling_owner": owns,
        "split_candidates": split,
        "note": "arm-set attribution only; register/smem numbers need `ptxas -v` on the built \
                 object. A per-program object split is deliberately NOT implemented here — it \
                 needs plowrt to load and select among several prefill modules.",
    })
}

/// Build the manifest for an emitted [`Model`].
///
/// `arch` is the target triple-ish name (`"sm_120a"`), carried through so the
/// backend that renders flags knows what it is rendering for; it is metadata,
/// not something this module interprets.
pub fn build(m: &Model, arch: &str, lean: &crate::LeanReport) -> Value {
    build_with_packed_prefill(m, arch, lean, false)
}

/// [`build`] for the emitters whose packets never carry depth programs: `PLOW_NV_DEPTH_STAGE` 0.
pub fn build_without_depth(m: &Model, arch: &str, lean: &crate::LeanReport) -> Value {
    let mut manifest = build(m, arch, lean);
    manifest["depth_stage"] = json!(false);
    manifest
}

pub fn build_for_packet(
    m: &Model,
    arch: &str,
    lean: &crate::LeanReport,
    sections: &[packet::devbuild::SectionData],
) -> Value {
    let packed_prefill = sections.iter().find(|section| {
        section.kind == packet::devbuild::SECT_METADATA
            && section.name == plow_asset::packed_prefill::SECTION
    });
    let mut manifest = build_with_packed_prefill(m, arch, lean, packed_prefill.is_some());
    manifest["runtime_requires"] = crate::dense_cublaslt::runtime_requires(m, sections);
    // Only depth programs sample in-program (ops 219 / 221) and run the staged head GEMV:
    // `PLOW_NV_SAMPLE_RADIX`, `PLOW_NV_DEPTH_STAGE`.
    let depth = sections.iter().any(|section| {
        section.kind == packet::devbuild::SECT_METADATA
            && section.name == plow_asset::fish_depth::SECTION
    });
    manifest["sample_radix"] = json!(depth);
    manifest["depth_stage"] = json!(depth);
    if depth {
        let pdl_file = match arch {
            "sm_90a" => Some("interp_sm90a_depth_pdl.cubin"),
            "sm_120" | "sm_120a" => Some("interp_sm120_depth_pdl.cubin"),
            "sm_89" => Some("interp_sm89_depth_pdl.cubin"),
            _ => None,
        };
        if let Some(file) = pdl_file {
            manifest["objects"]["depth_pdl"] = json!({
                "required": true,
                "file": file,
            });
        }
    }
    if let Some(section) = packed_prefill {
        let packed: plow_asset::packed_prefill::Manifest =
            serde_json::from_slice(&section.data).expect("emitted packed request manifest");
        if let Some(rows) = packed.stage_rows {
            manifest["objects"]["packed_prefill"]["stage_rows"] = json!(rows);
            manifest["objects"]["packed_prefill"]["stages"] = json!(packed.stages.len());
        }
        if let Some(rows) = packed.max_request_rows {
            manifest["objects"]["packed_prefill"]["max_request_rows"] = json!(rows);
            manifest["objects"]["packed_prefill"]["masked_padding_capability"] = json!({
                "symbol": plow_asset::packed_prefill::MASKED_PADDING_CAPABILITY,
                "value": 1,
            });
            if packed.version == 2 {
                manifest["objects"]["packed_prefill"]["fp8_masked_padding_capability"] = json!({
                    "symbol": plow_asset::packed_prefill::FP8_MASKED_PADDING_CAPABILITY,
                    "value": 1,
                });
            }
            manifest["pairing"]["hash"] = json!(format!("0x{:016x}", pairing_hash(&manifest)));
        }
    }
    // cuBLASLt-routed MoE decode rungs run a second decode object without the expert GEMV arms.
    let routed_decode = sections
        .iter()
        .filter(|section| {
            section.kind == packet::devbuild::SECT_METADATA
                && section.name == plow_asset::segment_roles::SECTION
        })
        .filter_map(|section| {
            plow_asset::segment_roles::SegmentRoles::from_bytes(&section.data).ok()
        })
        .any(|roles| {
            roles.programs.iter().any(|program| {
                program
                    .roles
                    .contains(&plow_asset::segment_roles::MOE_DECODE_CUBLASLT)
            })
        });
    if routed_decode {
        manifest["objects"]["routed_decode"] = json!({ "required": true });
        manifest["pairing"]["hash"] = json!(format!("0x{:016x}", pairing_hash(&manifest)));
    }
    let modular_section = sections.iter().find(|section| {
        section.kind == packet::devbuild::SECT_METADATA
            && section.name == plow_asset::MODULAR_MANIFEST_SECTION
    });
    if let Some(section) = modular_section {
        if let Ok(mod_manifest) = serde_json::from_slice::<serde_json::Value>(&section.data) {
            manifest["modular_pipeline"] = mod_manifest;
            manifest["pairing"]["hash"] = json!(format!("0x{:016x}", pairing_hash(&manifest)));
        }
    }
    manifest
}

fn build_with_packed_prefill(
    m: &Model,
    arch: &str,
    lean: &crate::LeanReport,
    packed_prefill: bool,
) -> Value {
    let mut v = build_inner(m, arch, lean, packed_prefill);
    // Stamped last: it is a hash OF the manifest's compiled-set fields, so it
    // cannot be one of them.
    let h = pairing_hash(&v);
    v["pairing"] = json!({
        "hash": format!("0x{h:016x}"),
        "algo": "fnv1a64 over `union`, `objects`, then `tuning`",
        "note": "A cubin built from this manifest stamps this value as \
                 plow_packet_hash_{lo,hi}; plowrt refuses a module whose stamp \
                 disagrees. A GENERAL object (every arm compiled) carries no stamp \
                 and pairs with any packet.",
    });
    v
}

/// The `lean` block: WAS THIS BLOB VERIFIED, and if not, why not.
///
/// The gate is on by default and DEGRADES — no `plow_verify` on the machine
/// means warn-and-skip, not a failed compile. That is the right behaviour and
/// it creates the exact hazard this repo keeps getting caught by: a skipped
/// gate and a passing gate look identical from the outside. `tuning.tier`
/// already burned us this way (`portable` meant both "analytical model chosen"
/// and "nothing was ever measured"), and the GLM prefill numbers taken on top
/// of it were meaningless for weeks.
///
/// So a downstream consumer — a benchmark harness, a reviewer, a bisect — must
/// be able to ask the ARTIFACT, not a build log it no longer has.
///
/// `verified: false` NEVER means "rejected": a rejection panics before the blob
/// is written, so no manifest can describe a rejected program.
fn lean_block(lean: &crate::LeanReport) -> Value {
    let mut v = json!({
        "verified": lean.verified,
        "oracle": lean.oracle,
        "rewrite_verified": lean.rewrite_verified,
        "rewrite_scope": if !lean.rewrite_verified { "not_checked" }
            else if lean.compile_checks.iter().any(|check|
                check.scope == plow_asset::certificates::SemanticScope::RewriteBodyExpansion) {
                "full_arity_rule_body_syntax_expansion"
            } else { "name_catalog_only" },
        "logical_effect_gaps": lean.logical_effect_gaps,
        "dependency_binding_gaps": lean.dependency_binding_gaps,
        "qualification": {
            "floating_point_implementation": false,
            "memory_effect_completeness": false,
            "empirical_performance": false,
        },
        "reason": lean.reason,
        "note": "`verified` = a Lean ordering certificate (plow_verify checkpoint D) was \
                 obtained for EVERY program in this blob; `rewrite_verified` = checkpoint A \
                 checked at the stated `rewrite_scope`, not floating-point kernel implementation \
                 correctness; `oracle` = a conditional Lean lower-bound query ran, not empirical \
                 performance qualification. false means NOT CHECKED (see `reason`), never \
                 `checked and rejected` — a rejection aborts emission, so a blob with a \
                 rejected program never reaches disk and has no manifest.",
    });
    if let Some(ref modular) = lean.modular_summary {
        v["modular_summary"] = serde_json::to_value(modular).unwrap_or(Value::Null);
    }
    v
}

fn object_inventory(progs: &[ProgramArms], arch: &str, packed_metadata: bool) -> Value {
    let phase = |kind: &str| -> BTreeSet<Arm> {
        progs
            .iter()
            .filter(|p| p.kind == kind)
            .flat_map(|p| p.arms.iter().cloned())
            .collect()
    };
    let prefill = phase("prefill");
    let mut packed_prefill: BTreeSet<Arm> = progs
        .iter()
        .filter(|p| p.kind == "prefill" && p.packed_prefill_only)
        .flat_map(|p| p.arms.iter().cloned())
        .collect();
    if packed_metadata && packed_prefill.is_empty() {
        packed_prefill = prefill.clone();
    }
    // The pair, optionally led by its latent KV writer (`PLOW_GLM53_MLA_SEG_KVW`).
    let decode_mla_segment = |p: &&ProgramArms| {
        let kvw = p.arms.iter().any(|a| a.op == "HeadNormRope");
        p.kind == "decode"
            && p.seg.is_some()
            && p.insts == 2 + usize::from(kvw)
            && p.arms.len() == 2 + usize::from(kvw)
            && p.arms
                .iter()
                .any(|a| a.op == "FlashMlaDecode" || a.op == "FlashGatherDecode")
            && p.arms.iter().any(|a| a.op == "MlaMergeFold")
            && p.arms.iter().all(|a| {
                a.op == "FlashMlaDecode"
                    || a.op == "FlashGatherDecode"
                    || a.op == "MlaMergeFold"
                    || a.op == "HeadNormRope"
            })
    };
    let decode_mla: BTreeSet<Arm> = progs
        .iter()
        .filter(decode_mla_segment)
        .flat_map(|p| p.arms.iter().cloned())
        .collect();
    let decode: BTreeSet<Arm> = progs
        .iter()
        .filter(|p| p.kind == "decode" && !decode_mla_segment(p))
        .flat_map(|p| p.arms.iter().cloned())
        .collect();
    // Single-GPU unified token batches are synthesized by plowrt from an ordinary prefill
    // body plus the dense decode attention pair.  Give that object its own conservative
    // inventory: using the ordinary prefill set alone silently prunes the injected decode
    // attention and the Gemv -> Gemm conversion.  Explicit token-batch bodies already carry
    // their exact arm set and win when present.
    let mut token_batch = phase("token_batch");
    if token_batch.is_empty() {
        token_batch = prefill.clone();
        token_batch.extend(
            decode
                .iter()
                .filter(|a| matches!(a.op.as_str(), "FlashDecode" | "FlashMerge"))
                .cloned(),
        );
        let plain = |op| Arm {
            op: op_name(op),
            hd: None,
            variant: None,
        };
        let bf16_gemm = prefill.iter().any(|a| {
            matches!(
                a.op.as_str(),
                "Gemm" | "GemmSmall" | "GemmMed" | "GemmWide" | "GemmC5"
            )
        });
        if prefill.iter().any(|a| a.op == "Gemv") || bf16_gemm {
            token_batch.insert(plain(DevOp::Gemm));
        }
        if prefill.iter().any(|a| a.op == "NormResidualNorm") {
            token_batch.insert(plain(DevOp::NormResidual));
            token_batch.insert(plain(DevOp::RmsNorm));
        }
        if prefill.iter().any(|a| a.op == "Glu") && bf16_gemm {
            token_batch.insert(plain(DevOp::GemmGlu));
        }
    }
    token_batch.insert(Arm {
        op: op_name(DevOp::RowGather),
        hd: None,
        variant: None,
    });
    let flash_family = |arm: &&Arm| arm.op.starts_with("Flash") || arm.op == "MlaMergeFold";
    let keys = |arms: &BTreeSet<Arm>| arms.iter().map(Arm::key).collect::<Vec<_>>();
    let families = |arms: &BTreeSet<Arm>| {
        arms.iter()
            .map(|a| opcode_family(&a.op))
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect::<Vec<_>>()
    };
    let excluded = |arms: &BTreeSet<Arm>| {
        DevOp::ALL
            .iter()
            .map(|op| op_name(*op))
            .filter(|name| !arms.iter().any(|a| a.op == *name))
            .collect::<Vec<_>>()
    };
    let resource_contract = |flash: bool| {
        if arch.starts_with("gfx") {
            json!({
                "max_total_registers": if flash { 512 } else { 256 },
                "min_occupancy_waves_per_simd": if flash { 1 } else { 2 },
                "wavefront_size": 64,
                "policy": "refuse",
            })
        } else {
            Value::Null
        }
    };
    let flash: BTreeSet<Arm> = prefill.iter().filter(flash_family).cloned().collect();
    let packed_kda_names = ["KdaStateStep", "KdaConv3", "KdaStateStepG"];
    let packed_kda: BTreeSet<Arm> = prefill
        .iter()
        .filter(|a| packed_kda_names.contains(&a.op.as_str()))
        .cloned()
        .collect();
    let fused: BTreeSet<Arm> = decode
        .iter()
        .filter(|a| a.op == "KdaDecodeFused")
        .cloned()
        .collect();
    let singleton_arm = |name: &str| -> BTreeSet<Arm> {
        progs
            .iter()
            .filter(|p| p.kind == "prefill" && p.seg.is_some() && p.insts == 1)
            .filter_map(|p| {
                (p.arms.len() == 1)
                    .then(|| p.arms.iter().next().unwrap())
                    .filter(|a| a.op == name && a.variant.as_deref() == Some("d128_qpre"))
                    .cloned()
            })
            .collect()
    };
    let key_factor_wu = singleton_arm("KdaChunkWu");
    let key_factor_carry = singleton_arm("KdaChunkCarry");
    let key_factor_pair = !key_factor_wu.is_empty() && !key_factor_carry.is_empty();
    let mut objects = json!({
        "packed_prefill": {
            "required": !packed_prefill.is_empty(),
            "topology": "packed",
            "arms": keys(&packed_prefill),
            "families": families(&packed_prefill),
            "capability": {
                "symbol": plow_asset::packed_prefill::CAPABILITY,
                "value": plow_asset::packed_prefill::CAPABILITY_VALUE,
            },
        },
        "ordinary": {
            "prefill": {
                "arms": keys(&prefill),
                "families": families(&prefill),
                "excluded_opcodes": excluded(&prefill),
                "resource_contract": resource_contract(false),
                "inventory_prune_capable": true,
            },
            "token_batch": {
                "arms": keys(&token_batch),
                "families": families(&token_batch),
                "excluded_opcodes": excluded(&token_batch),
                "resource_contract": resource_contract(true),
                "inventory_prune_capable": true,
            },
            "decode": {
                "arms": keys(&decode),
                "families": families(&decode),
                "excluded_opcodes": excluded(&decode),
                "resource_contract": resource_contract(false),
                "inventory_prune_capable": true,
            },
            "decode_mla": {
                "required": !decode_mla.is_empty(),
                "arms": keys(&decode_mla),
                "families": families(&decode_mla),
                "resource_contract": resource_contract(false),
            },
            "flash": {
                "arms": keys(&flash),
                "families": families(&flash),
                "resource_contract": resource_contract(true),
            },
        },
        "lean": {
            "packed_kda_prefill": { "required": !packed_kda.is_empty(), "arms": keys(&packed_kda) },
            "kda_decode_fused": { "required": !fused.is_empty(), "arms": keys(&fused) },
            "kda_key_factor_pair": {
                "required": key_factor_pair,
                "wu_arms": keys(&key_factor_wu),
                "carry_arms": keys(&key_factor_carry),
            },
        },
    });
    let row_decode = phase("row_decode");
    if !row_decode.is_empty() {
        objects["ordinary"]["row_decode"] = json!({
            "arms": keys(&row_decode),
            "families": families(&row_decode),
            "excluded_opcodes": excluded(&row_decode),
            "resource_contract": resource_contract(false),
            "inventory_prune_capable": true,
            "capability": { "symbol": plow_asset::row_decode::CAPABILITY, "value": 1 },
        });
    }
    if packed_prefill.iter().any(|a| a.op == "FlashPrefillFp8") {
        objects["packed_prefill"]["fp8_capability"] = json!({
            "symbol": plow_asset::packed_prefill::FP8_CAPABILITY,
            "value": plow_asset::packed_prefill::FP8_CAPABILITY_VALUE,
        });
    }
    objects
}

/// Stable, model-neutral family labels for object partitioning and reports.
/// They are derived only from emitted opcodes. They do not decide correctness;
/// the exact arm list above remains the executable inventory.
fn opcode_family(op: &str) -> &'static str {
    if op.starts_with("Kda") {
        "kda"
    } else if op.starts_with("Moe") {
        "moe"
    } else if op.starts_with("FlashMla")
        || op.starts_with("FlashGather")
        || matches!(op, "MlaMergeFold" | "MlaOutGate" | "MlaMaterializePack")
    {
        "mla"
    } else if op.starts_with("Flash") || op == "AttnSelect" {
        "attention"
    } else if op.starts_with("Gemm") || op.starts_with("Gemv") {
        "linear"
    } else if op.contains("Norm") || matches!(op, "Residual" | "AttnRes") {
        "norm_residual"
    } else if matches!(
        op,
        "XReduce" | "XReduceTwoShot" | "XReduceScatter" | "XAllGather"
    ) {
        "collective"
    } else {
        "elementwise"
    }
}

/// Ordered, graph-derived launch chains.  This is deliberately descriptive:
/// the object builder consumes each segment's exact arm inventory and must
/// attach measured code-object resources before the runtime may select it.
/// Keeping the boundary in the compiler manifest prevents a model-name table
/// from becoming a second, drifting scheduler.
fn dispatch_chains(progs: &[ProgramArms], arch: &str) -> Vec<Value> {
    let resource_contract = |flash: bool| {
        if arch.starts_with("gfx") {
            json!({
                "max_total_registers": if flash { 512 } else { 256 },
                "min_occupancy_waves_per_simd": if flash { 1 } else { 2 },
                "wavefront_size": 64,
                "max_private_segment_bytes_delta": 0,
                "max_vgpr_spill_delta": 0,
                "max_sgpr_spill_delta": 0,
                "policy": "refuse",
            })
        } else {
            Value::Null
        }
    };
    let mut out = Vec::new();
    for program in progs.iter().map(|p| p.program).collect::<BTreeSet<_>>() {
        let rows: Vec<&ProgramArms> = progs.iter().filter(|p| p.program == program).collect();
        let Some(first) = rows.first() else { continue };
        let segment_values: Vec<Value> = rows
            .iter()
            .map(|p| {
                let families: BTreeSet<_> = p.arms.iter().map(|a| opcode_family(&a.op)).collect();
                let flash = p
                    .arms
                    .iter()
                    .any(|a| a.op.starts_with("Flash") || a.op == "MlaMergeFold");
                json!({
                    "segment": p.seg.unwrap_or(0),
                    "insts": p.insts,
                    "arms": p.arms.iter().map(Arm::key).collect::<Vec<_>>(),
                    "families": families,
                    "object_class": if flash { "flash" } else { "ordinary" },
                    "resource_contract": resource_contract(flash),
                })
            })
            .collect();
        let mut phases = Vec::new();
        let mut lo = 0usize;
        while lo < rows.len() {
            let families: BTreeSet<_> =
                rows[lo].arms.iter().map(|a| opcode_family(&a.op)).collect();
            let flash = rows[lo]
                .arms
                .iter()
                .any(|a| a.op.starts_with("Flash") || a.op == "MlaMergeFold");
            let mut hi = lo + 1;
            while hi < rows.len() {
                let next_families: BTreeSet<_> =
                    rows[hi].arms.iter().map(|a| opcode_family(&a.op)).collect();
                let next_flash = rows[hi]
                    .arms
                    .iter()
                    .any(|a| a.op.starts_with("Flash") || a.op == "MlaMergeFold");
                if next_families != families || next_flash != flash {
                    break;
                }
                hi += 1;
            }
            let arms: BTreeSet<_> = rows[lo..hi]
                .iter()
                .flat_map(|p| p.arms.iter().map(Arm::key))
                .collect();
            phases.push(json!({
                "first_segment": rows[lo].seg.unwrap_or(0),
                "last_segment": rows[hi - 1].seg.unwrap_or(0),
                "segments": hi - lo,
                "arms": arms,
                "families": families,
                "object_class": if flash { "flash" } else { "ordinary" },
                "resource_contract": resource_contract(flash),
            }));
            lo = hi;
        }
        out.push(json!({
            "program": program,
            "kind": first.kind,
            "topology": if first.packed_prefill_only {
                "packed"
            } else if first.dense_exact {
                "dense_exact"
            } else if first.rowsplit_only {
                "rowsplit"
            } else {
                "ordinary"
            },
            if first.kind == "prefill" { "bucket" } else { "batch" }: first.t,
            "segments": segment_values,
            "phases": phases,
            "aql_replay": {
                "packets": rows.len(),
                "ordering": "barrier_agent_scope",
                "rank_commit": "prepare_all_ranks_then_ring_all",
                "host_drains": 1,
            },
        }));
    }
    out
}

/// Opcodes whose interpreter arms compile only under their `PLOW_PACKET_HAS_*` define
/// (`runtime/nvidia/op_elementwise.cuh` GLU_PITCHED_ARMS): derived from the arm union, so a
/// program instruction the union misses would build objects without its case.
const PACKET_GATED_OPS: [DevOp; 1] = [DevOp::GluPitched];

/// The packet-gated opcodes some program instruction uses that `union` (which sets their
/// `PLOW_PACKET_HAS_*` defines) does not hold.
fn ungated_packet_ops(m: &Model, union: &BTreeSet<Arm>) -> Vec<DevOp> {
    PACKET_GATED_OPS
        .into_iter()
        .filter(|&op| {
            m.progs
                .iter()
                .any(|p| p.insts.iter().any(|d| d.op == op as u16))
                && !union.iter().any(|a| a.op == op_name(op))
        })
        .collect()
}

fn build_inner(m: &Model, arch: &str, lean: &crate::LeanReport, packed_prefill: bool) -> Value {
    let progs = program_arms(m);
    let union: BTreeSet<Arm> = progs.iter().flat_map(|p| p.arms.iter().cloned()).collect();
    // A gated-out case traps at its first launch: refuse the packet here instead.
    let missing = ungated_packet_ops(m, &union);
    assert!(
        missing.is_empty(),
        "packet programs use {missing:?} but the object arm set does not: its \
         PLOW_PACKET_HAS_* define would compile the case out"
    );
    let mut objects = object_inventory(&progs, arch, packed_prefill);
    if m.progs
        .iter()
        .flat_map(|p| &p.insts)
        .any(|d| packet::dev::uses_residual_f32(d.op, d.i[6]))
    {
        objects["residual_f32"] = json!({ "required": true });
    }
    if m.progs
        .iter()
        .flat_map(|p| &p.insts)
        .any(|d| packet::dev::xreduce_partial_f32(d.op, d.f[0].to_bits()))
    {
        objects["xr_partial_f32"] = json!({ "required": true });
    }
    let kda_intra_wave_items_required = m.progs.iter().any(|p| {
        p.stream.iter().any(|e| {
            e.flags & packet::dev::SE_KDA_INTRA_WAVE_ITEMS != 0
                && p.insts.get(e.inst as usize).map(|d| d.op) == Some(DevOp::KdaChunkIntra as u16)
        })
    });
    objects["lean"]["kda_intra_wave_items"] = json!({
        "required": kda_intra_wave_items_required,
    });
    let attn_res_f32mix_required = m
        .progs
        .iter()
        .flat_map(|p| &p.insts)
        .any(packet::devbuild::lean_attn_res_f32mix_inst);
    objects["lean"]["attn_res_f32mix"] = json!({
        "required": attn_res_f32mix_required,
    });
    let kda_carry_regstate_required = m.progs.iter().any(|p| {
        p.stream.iter().any(|e| {
            e.flags & packet::dev::SE_KDA_CARRY_REGSTATE != 0
                && p.insts.get(e.inst as usize).map(|d| d.op) == Some(DevOp::KdaChunkCarry as u16)
        })
    });
    objects["lean"]["kda_carry_regstate"] = json!({
        "required": kda_carry_regstate_required,
    });
    let marked_wu = |keys: bool| {
        m.progs.iter().any(|p| {
            p.stream.iter().any(|e| {
                e.flags & packet::dev::SE_KDA_WU_LEAN != 0
                    && p.insts
                        .get(e.inst as usize)
                        .is_some_and(|d| d.op == DevOp::KdaChunkWu as u16 && (d.i[5] == 1) == keys)
            })
        })
    };
    objects["lean"]["kda_wu_lean"] = json!({ "required": marked_wu(false) });
    objects["lean"]["kda_carry_keyfeed"] = json!({ "required": marked_wu(true) });
    // PLOW_MOE_PF_W8A8: ops 85/86 with i[7] >= 2 need the W8A8 arm in the prefill object.
    let moe_pf_w8a8 = m.progs.iter().flat_map(|p| &p.insts).any(|d| {
        (d.op == DevOp::MoeGroupGluPf as u16 || d.op == DevOp::MoeGroupDownPf as u16) && d.i[7] >= 2
    });
    objects["lean"]["moe_pf_w8a8"] = json!({ "required": moe_pf_w8a8 });
    let s = shapes(m);
    let mut ep_tables = BTreeSet::new();
    let ep_extra_resident_bytes_per_rank = m
        .progs
        .iter()
        .flat_map(|p| &p.insts)
        .filter(|d| d.op == DevOp::MoeGroupGluPf as u16 && d.i[6] > 1 && ep_tables.insert(d.t[2]))
        .map(|d| {
            let degree = u64::from(d.i[6]);
            let local_experts = u64::from(d.i[2]).div_ceil(degree);
            let h = u64::from(d.i[1]);
            let i = u64::from(d.i[0]);
            let matrix_payload = h * i / 2;
            let matrix_scales = h * (i / 32);
            let has_moe2 = m
                .tensors
                .get(d.t[2] as usize)
                .and_then(|t| t.name.strip_suffix("expert_weight_table_ep"))
                .is_some_and(|pfx| {
                    m.tensors
                        .iter()
                        .any(|t| t.name == format!("{pfx}expert_weight_table_moe2_ep"))
                });
            let moe2 = if has_moe2 {
                matrix_payload + h.div_ceil(256) * 256 * ((i / 32).div_ceil(8) * 8)
            } else {
                0
            };
            local_experts * (3 * (matrix_payload + matrix_scales) + moe2)
        })
        .sum::<u64>();
    objects["lean"]["moe_prefill_ep"] = json!({
        "required": !s.moe_prefill_ep.is_empty(),
        "boundaries": s.moe_prefill_ep.iter().map(|(degree, experts, full_i)| json!({
            "degree": degree,
            "experts": experts,
            "full_intermediate_width": full_i,
            "ownership": "balanced_contiguous_whole_experts",
        })).collect::<Vec<_>>(),
        "objects": ["moe_ep_align", "moe_stage1_mxfp4", "moe_ep_stage2", "moe_ep_combine"],
        "additional_resident_bytes_per_rank": ep_extra_resident_bytes_per_rank,
        "capacity_ack_env": "PLOW_MOE_PREFILL_EP_MAX_EXTRA_BYTES",
        "resource_contract": {
            "wavefront_size": 64,
            "private_segment_bytes": 0,
            "policy": "refuse",
        },
    });
    // Opt-in lean MoE body variants: keys exist only when requested so the default
    // manifest, pairing hash, and config header are unchanged.
    let cfg = crate::emit_config::active();
    if cfg.moe_stage1_body {
        objects["lean"]["moe_stage1_body"] =
            json!({ "required": true, "define": "PLOW_MOE1_BODY" });
    }
    if cfg.moe_stage2_body {
        objects["lean"]["moe_stage2_body"] =
            json!({ "required": true, "define": "PLOW_MOE2_BODY" });
    }
    let mut f = features(&union);
    if m.gen
        .iter()
        .any(|g| g.kind == packet::rope::GEN_TMAP_E4M3 && g.scale == 64)
        || crate::emit_config::active().qwen_fp8_m1_tma
    {
        f.insert("qwen_fp8_m1_tma".into(), json!(true));
    }
    if m.progs
        .iter()
        .flat_map(|p| &p.insts)
        .any(|d| d.op == DevOp::RmsNorm as u16 && d.i[7] == 1)
    {
        f.insert("norm_weight_offset".into(), json!(true));
    }
    let materialized_residual_input = m.progs.iter().flat_map(|p| &p.insts).any(|inst| {
        inst.op == DevOp::AttnRes as u16
            && inst.i[7] != 1
            && (inst.t[6] != packet::TENSOR_NONE
                || inst.t[7] != packet::TENSOR_NONE
                || inst.i[5] != packet::dev::TENSOR_NONE_I)
    });
    f.insert(
        "materialized_residual_input".into(),
        json!(materialized_residual_input),
    );
    let attnres_decode_mwg = m
        .progs
        .iter()
        .flat_map(|p| &p.insts)
        .any(|inst| inst.op == DevOp::AttnRes as u16 && inst.i[6] != 0);
    f.insert("attnres_decode_mwg".into(), json!(attnres_decode_mwg));
    encoding_features(&mut f, &s);
    f.insert("linear_bias".into(), json!(s.linear_bias));
    f.insert("rope_half_hd64".into(), json!(s.rope_half_hd64));
    f.insert("attention_sinks".into(), json!(s.attention_sinks));
    let axes = precision_axes(&mut f, &s, &union, &progs);
    let t = tuning(&s, arch);
    let attention: Vec<Value> = crate::attention_decisions()
        .into_iter()
        .map(|d| {
            json!({
                "cell": {
                    "hardware": d.hardware,
                    "n_cu": d.n_cu,
                    "decode_rung": d.decode_rung,
                    "kv_bucket": d.kv_bucket,
                    "shape": d.shape,
                },
                "compiled": {
                    "algorithms": ["split_reduce"],
                    "max_nsplit": d.compiled_max_nsplit,
                    "persistent": d.compiled_persistent,
                },
                "qualified": d.selected_source == "qualified",
                "measured_policy_obligation": d.measured_policy,
                "selected": {
                    "algorithm": d.selected_algorithm,
                    "nsplit": d.selected_nsplit,
                    "source": d.selected_source,
                },
            })
        })
        .collect();

    let opcodes: BTreeSet<&str> = union.iter().map(|a| a.op.as_str()).collect();
    let programs: Vec<Value> = progs
        .iter()
        .map(|p| {
            let mut o = Map::new();
            o.insert("kind".into(), json!(p.kind));
            o.insert(
                "topology".into(),
                json!(if p.packed_prefill_only {
                    "packed"
                } else if p.dense_exact {
                    "dense_exact"
                } else if p.rowsplit_only {
                    "rowsplit"
                } else {
                    "ordinary"
                }),
            );
            // `bucket` for prefill (chunk rows), `batch` for decode — same field,
            // different meaning, so name it for what it is on each side.
            o.insert(
                if p.kind == "prefill" {
                    "bucket".into()
                } else {
                    "batch".to_string()
                },
                json!(p.t),
            );
            o.insert("segment".into(), json!(p.seg));
            o.insert("insts".into(), json!(p.insts));
            o.insert(
                "arms".into(),
                json!(p.arms.iter().map(Arm::key).collect::<Vec<_>>()),
            );
            Value::Object(o)
        })
        .collect();

    let mut kv_dtype = Map::new();
    for (hd, d) in &s.kv_dtype {
        kv_dtype.insert(format!("hd{hd}"), json!(d));
    }

    // The audit reads `gv_mm_max` back out of `tuning` rather than recomputing
    // `next_pow2(decode_batch)`: the whole finding is "the object's compiled ceiling against
    // the program's live rows", so it has to be the SAME constant the backend section asks
    // the object to be built with, not a second derivation that could drift from it.
    let acfg = crate::emit_config::active();
    let dispatch_audit = crate::dispatch_audit::section(
        m,
        t.get("gv_mm_max").and_then(Value::as_u64).unwrap_or(1) as u32,
        acfg.audit_occ_floor
            .unwrap_or(crate::dispatch_audit::DEFAULT_OCCUPANCY_FLOOR_PCT),
        acfg.audit_gemv_waste_max
            .unwrap_or(crate::dispatch_audit::DEFAULT_GEMV_WASTE_MAX_PCT),
    );

    let backends = backends(arch, &f, &s, &union, &t);
    json!({
        "schema": 1,
        "arch": arch,
        "n_cu": m.n_cu,
        // Before the large sections: plowrt's load check stops reading here.
        "knobs": crate::knob_spec::manifest_section(arch, m.n_cu, &backends),
        "structural_cost_inputs": m.progs.iter().map(|p| crate::cost_inputs::program(m, p)).collect::<Vec<_>>(),
        "input_contract": {
            "kind": "token_ids",
            "modalities": ["text"],
            "vision": false,
        },
        "opcodes": opcodes,
        "shapes": {
            "hd": s.hd,
            "kv_heads": s.kv_heads,
            "gqa": s.gqa,
            "decode_batch": s.decode_batch,
            "kv_dtype": kv_dtype,
            "max_chunk": s.max_chunk,
            "prefill_buckets": s.prefill_buckets,
            "moe_enc": s.moe_enc,
            "moe_prefill_ep": s.moe_prefill_ep,
        },
        "features": f,
        // The four precision axes, so "what precision is this packet?" is a lookup rather than a
        // judgement reconstructed from the feature booleans by every consumer separately.
        "precision": axes,
        "tuning": t,
        // Beside `tuning` because the two answer one question from opposite sides:
        // `tuning` is what the packet's shapes DEMAND of the object, `emit_config` is what
        // the operator ASKED FOR to get those shapes. Reproducing a measured configuration
        // needs both, and only the first was ever written down.
        "emit_config": emit_config_section(),
        "rung_knobs": crate::emit_config::rung::manifest_section(&m.prog_t),
        "attention_policy": {
            "entries": attention,
            "runtime_kv_reselection": false,
            "note": "selection is exact-cell and offline; runtime KV-bucket reselection remains disabled until calibrated records and packet immediate patching are available",
        },
        // Sits beside `tuning` on purpose: both answer "how much do I trust this
        // artifact?", and both have a value that means "not established".
        "lean": lean_block(lean),
        "programs": programs,
        "kernel_cases": kernel_cases(m),
        "dispatch_chains": dispatch_chains(&progs, arch),
        "objects": objects,
        // What a specialised object must compile: the union over every program
        // and segment. Anything narrower and some bucket hits `default: __trap()`.
        "union": union.iter().map(Arm::key).collect::<Vec<_>>(),
        "analysis": analysis(&progs),
        // What machine each matmul was actually handed, and how much of it the work fills.
        // A SEPARATE top-level key on purpose: `pairing_hash` covers `union`/`objects`/
        // `tuning` because those are what `plow_config.h` compiles, and an occupancy number
        // must never invalidate an otherwise-good packet/object pair.
        "dispatch_audit": dispatch_audit,
        "segment_resource": crate::segment_resource::section(m, arch),
        // WHICH PROGRAMS ARE L2-PLACED, so a regression moves in a diff of `build.json`.
        //
        // Placement is invisible everywhere else in this manifest: a placed and an unplaced
        // emit of the same model produce byte-identical `build.json`, which is how the shipped
        // Gemma-4-31B blob came to be unplaced (`PLOWDEV\x09`) with nothing recording it and
        // every number in `docs/amd/gemma4-31b-mi300x.md` measured with `PLOW_GATE_HIER` inert.
        // Outside `pairing_hash` deliberately, like `dispatch_audit`: placement does not change
        // what `plow_config.h` compiles, and stamping it would invalidate every existing pair.
        "l2_placement": l2_placement(m),
        "backends": backends,
    })
}

/// Which program kinds carry per-L2-domain queue windows (`PLOW_L2_PLACE`), and how many
/// domains. A placed program needs objects built with `-DPLOW_L2_PLACE_DISPATCH`; plowrt
/// refuses the mismatch, and this is where a reader sees which half moved.
fn l2_placement(m: &Model) -> Value {
    let dec_lo = packet::devbuild::decode_rung_lo(&m.prog_t);
    let domains = m.progs.iter().map(|p| p.l2_domains).max().unwrap_or(0);
    // Dense-exact twins sit below the ladder index but are decode programs.
    let decode = |i: usize| i >= dec_lo || packet::devbuild::is_dense_exact_program(m.prog_t[i]);
    let placed = |want: bool| {
        m.progs
            .iter()
            .enumerate()
            .any(|(i, p)| decode(i) == want && p.l2_domains != 0)
    };
    json!({
        "domains": domains,
        "decode": placed(true),
        "prefill": placed(false),
        "requires_object_define": "PLOW_L2_PLACE_DISPATCH",
    })
}

/// The pairing hash: identifies the (packet, object-set) pair.
///
/// A specialised object is no longer interchangeable — it carries exactly the
/// arms one packet needs — so pairing it with a different packet must be
/// IMPOSSIBLE, not merely discouraged. Without this check, specialisation turns
/// today's loud first-launch `__trap()` into something strictly worse: an object
/// that is missing the arm some later bucket needs and traps mid-serve.
///
/// Hashed over the `union`, per-object inventory, and tuning constants, i.e. exactly what the
/// generated `plow_config.h` compiles — NOT the whole manifest, so a cosmetic
/// field (a comment, a reordered analysis note) does not invalidate a good pair.
/// FNV-1a 64: the runtime already uses FNV for `gpu_fingerprint`, and this is an
/// identity check, not a security boundary.
pub fn pairing_hash(manifest: &Value) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut feed = |s: &str| {
        for b in s.as_bytes() {
            h ^= *b as u64;
            h = h.wrapping_mul(0x1000_0000_01b3);
        }
    };
    if let Some(a) = manifest.get("union").and_then(Value::as_array) {
        for v in a {
            feed(v.as_str().unwrap_or(""));
            feed("\x1f");
        }
    }
    feed("\x1e");
    if let Some(objects) = manifest.get("objects") {
        feed(&objects.to_string());
    }
    // The split-image arm (PLOW_SPEECH_SPLIT_A) is compiled into the speech object only for a
    // packet that uses it; an object without it would trap on the packet's bit-21 convs.
    if manifest.get("speech_split_a").and_then(Value::as_bool) == Some(true) {
        feed("\x1espeech_split_a");
    }
    if manifest.get("speech_ring_kv").and_then(Value::as_bool) == Some(true) {
        feed("\x1espeech_ring_kv");
    }
    if manifest.get("speech_conv_bf16").and_then(Value::as_bool) == Some(true) {
        feed("\x1espeech_conv_bf16");
    }
    feed("\x1e");
    if let Some(o) = manifest.get("tuning").and_then(Value::as_object) {
        for (k, v) in o {
            feed(k);
            feed("=");
            feed(&v.to_string());
            feed("\x1f");
        }
    }
    // A backend's `requires` are the -D set its objects must be compiled with, so a change to
    // them must re-stamp the packet; `recommends` are advisory and stay out.
    feed("\x1e");
    if let Some(b) = manifest.get("backends").and_then(Value::as_object) {
        for (arch, v) in b {
            if let Some(req) = v.get("requires").and_then(Value::as_array) {
                feed(arch);
                feed("=");
                for r in req {
                    feed(r.as_str().unwrap_or(""));
                    feed("\x1f");
                }
                feed("\x1e");
            }
        }
    }
    h
}

/// The FP32 speech ops (163..=204, `op_speech_f32.cuh`) a sidecar packet runs, bit `op - 163`:
/// `PLOW_SPEECH_OPS`, which compiles only those arms into the speech interpreter object.
pub fn speech_ops(model: &packet::devbuild::Model) -> u64 {
    model
        .progs
        .iter()
        .flat_map(|p| &p.insts)
        .filter(|i| (163..=204).contains(&i.op))
        .fold(0, |mask, i| mask | 1 << (i.op - 163))
}

/// The post activations (flags bits 8..11) of convs that can reach the wide-tile or wgmma
/// epilogues, bit `post`: `PLOW_SPEECH_CONV_POSTS`.
pub fn speech_conv_posts(model: &packet::devbuild::Model) -> u64 {
    model
        .progs
        .iter()
        .flat_map(|p| &p.insts)
        .filter(|i| {
            let flags = i.j[1]; // Packed as fj[2], as read by sp_w_conv_width / sp_wg_conv1d.
            if i.op == DevOp::Conv1dF32 as u16 {
                flags & ((1 << 14) | (1 << 17)) != 0
            } else {
                // ConvT only reaches wgmma with both flags and post 0 (spg_ct_eligible).
                i.op == DevOp::ConvTranspose1dF32 as u16
                    && (flags >> 17) & 3 == 3
                    && (flags >> 8) & 15 == 0
            }
        })
        .fold(0, |mask, i| {
            let post = (i.j[1] >> 8) & 15;
            // A SnakeBeta output (snake with flags bit 2) has its own epilogue: bit 19.
            let beta = if post == 12 && (i.j[1] >> 2) & 1 == 1 {
                1 << 19
            } else {
                0
            };
            mask | 1 << post | beta
        })
}

/// The conv arms of every conv a packet runs: `PLOW_SPEECH_CONV_ARMS`.
pub fn speech_conv_arms(model: &packet::devbuild::Model) -> u64 {
    model.progs.iter().flat_map(|p| &p.insts).fold(0, |m, i| {
        m | plow_asset::speech_flag_layout::conv_arms(i.op, &i.i, i.j[0], i.j[1])
    })
}

/// Whether every instruction in `model` dispatches inside `d_speech_f32` (or is `Nop`), allowing
/// `PLOW_SPEECH_PURE=1` to exclude all LLM headers, dispatch arms, and light/rider kernels.
pub fn is_pure_speech_model(model: &packet::devbuild::Model) -> bool {
    let mut saw_speech = false;
    for inst in model.progs.iter().flat_map(|p| &p.insts) {
        let op = inst.op;
        if op == DevOp::Nop as u16 {
            continue;
        }
        if (163..=178).contains(&op)
            || op == DevOp::GemmF32 as u16
            || (195..=204).contains(&op)
            || (206..=208).contains(&op)
            || (222..=225).contains(&op)
        {
            saw_speech = true;
            continue;
        }
        return false;
    }
    saw_speech
}

const SPEECH_ADA_Q8: u32 = 1 << 0;
const SPEECH_ADA_FP8: u32 = 1 << 1;
const SPEECH_ADA_BF16: u32 = 1 << 2;
const SPEECH_ADA_ENCDEC: u32 = 1 << 3;
const SPEECH_ADA_RNNT: u32 = 1 << 4;
const SPEECH_ADA_VOXCPM: u32 = 1 << 5;
const SPEECH_ADA_F32: u32 = 1 << 6;

const SPEECH_ADA_DEFS: [(u32, &str); 7] = [
    (SPEECH_ADA_Q8, "PLOW_SPEECH_ADA_Q8"),
    (SPEECH_ADA_FP8, "PLOW_SPEECH_ADA_FP8"),
    (SPEECH_ADA_BF16, "PLOW_SPEECH_ADA_BF16"),
    (SPEECH_ADA_ENCDEC, "PLOW_SPEECH_ADA_ENCDEC"),
    (SPEECH_ADA_RNNT, "PLOW_SPEECH_ADA_RNNT"),
    (SPEECH_ADA_VOXCPM, "PLOW_SPEECH_ADA_VOXCPM"),
    (SPEECH_ADA_F32, "PLOW_SPEECH_ADA_F32"),
];

/// Bitmask of Ada (`sm_89`) speech sub-families reached by `model`'s emitted instructions.
pub fn speech_ada_families(model: &packet::devbuild::Model) -> u32 {
    use packet::dev::{
        SPEECH_DWCONV_CACHED_GLU_FLAG, SPEECH_DWCONV_MODE_PACKED_GLU,
        SPEECH_DWCONV_MODE_PACKED_MOD, SPEECH_ENCDEC_OP_BIDIR_ATTN, SPEECH_ENCDEC_OP_BIDIR_ATTN_TC,
        SPEECH_ENCDEC_OP_CROSS_KV_PACK, SPEECH_ENCDEC_OP_DEC_CROSS_ATTN,
        SPEECH_ENCDEC_OP_DEC_SELF_ATTN, SPEECH_ENCDEC_OP_QKV_NORM_ROPE_F16,
        SPEECH_ENCDEC_OP_QK_NORM_ROPE, SPEECH_ENCDEC_OP_REL_BIDIR_ATTN_TC,
        SPEECH_ENCDEC_OP_SUB_PACK_FP8, SPEECH_GEMM_PATH_BF16, SPEECH_GEMM_PATH_F32,
        SPEECH_GEMM_PATH_FP8_ROW, SPEECH_GLU_SWIGLU_FP8, SPEECH_GLU_SWIGLU_GEMM_FP8,
        SPEECH_GLU_SWIGLU_GEMM_FP8_ROW, SPEECH_LM_HEAD_ARGMAX_PART,
        SPEECH_LM_HEAD_ARGMAX_PART_BF16, SPEECH_REL_ATTN_MODE_PACKED_TC, SPEECH_RMSNORM_OUT_FP8,
        SPEECH_RMSNORM_OUT_FP8_ROW, SPEECH_RNNT_DECODE_ADVANCE, SPEECH_RNNT_JOINT_ARGMAX_PART,
        SPEECH_RNNT_JOINT_ARGMAX_REDUCE,
    };

    let mut mask = 0u32;
    let mut ada_core_helper = false;

    for inst in model.progs.iter().flat_map(|p| &p.insts) {
        let op = inst.op;
        if op == DevOp::Q8GemmF32 as u16 {
            let path = inst.i[7];
            if (path & SPEECH_GEMM_PATH_FP8_ROW) != 0 {
                mask |= SPEECH_ADA_FP8;
            } else if (path & SPEECH_GEMM_PATH_BF16) != 0 {
                mask |= SPEECH_ADA_BF16;
            } else if (path & SPEECH_GEMM_PATH_F32) != 0 {
                mask |= SPEECH_ADA_F32;
            } else {
                mask |= SPEECH_ADA_Q8;
            }
        } else if op == DevOp::LayerNormF32 as u16 {
            if (inst.i[2] & 0xF00) != 0 {
                ada_core_helper = true;
            }
        } else if op == DevOp::GluF32 as u16 {
            if matches!(
                inst.i[2],
                SPEECH_GLU_SWIGLU_FP8 | SPEECH_GLU_SWIGLU_GEMM_FP8 | SPEECH_GLU_SWIGLU_GEMM_FP8_ROW
            ) {
                mask |= SPEECH_ADA_ENCDEC | SPEECH_ADA_FP8;
            }
        } else if op == DevOp::CausalDepthwiseConv1dF32 as u16 {
            if inst.i[6] == SPEECH_DWCONV_MODE_PACKED_MOD {
                mask |= SPEECH_ADA_ENCDEC;
            } else if inst.i[6] == SPEECH_DWCONV_MODE_PACKED_GLU
                || (inst.i[6] > 0 && (inst.i[4] & SPEECH_DWCONV_CACHED_GLU_FLAG) != 0)
            {
                mask |= SPEECH_ADA_RNNT;
            } else if inst.i[6] > 0 {
                ada_core_helper = true;
            }
        } else if op == DevOp::RelativeAttentionF32 as u16 {
            if inst.i[7] == SPEECH_REL_ATTN_MODE_PACKED_TC {
                mask |= SPEECH_ADA_RNNT;
            } else if inst.i[7] > 0 {
                ada_core_helper = true;
            }
        } else if op == DevOp::SiluF32 as u16 {
            if inst.i[1] > 0 {
                mask |= SPEECH_ADA_ENCDEC;
            }
        } else if op == DevOp::EmbedF16F32 as u16 {
            if inst.i[2] > 0 {
                mask |= SPEECH_ADA_ENCDEC;
            }
        } else if op == DevOp::ArgmaxF32 as u16 {
            if matches!(
                inst.i[4],
                SPEECH_RNNT_JOINT_ARGMAX_PART
                    | SPEECH_RNNT_JOINT_ARGMAX_REDUCE
                    | SPEECH_RNNT_DECODE_ADVANCE
            ) {
                mask |= SPEECH_ADA_RNNT;
            } else if inst.i[4] == SPEECH_LM_HEAD_ARGMAX_PART {
                mask |= SPEECH_ADA_ENCDEC | SPEECH_ADA_FP8;
            } else if inst.i[4] == SPEECH_LM_HEAD_ARGMAX_PART_BF16 {
                mask |= SPEECH_ADA_ENCDEC;
            }
        } else if op == DevOp::Conv2dF32 as u16 {
            if (inst.j[0] & 4096) != 0 {
                mask |= SPEECH_ADA_RNNT;
            }
        } else if op == DevOp::GroupedAttentionF32 as u16 {
            if matches!(
                inst.i[4],
                SPEECH_ENCDEC_OP_QK_NORM_ROPE
                    | SPEECH_ENCDEC_OP_BIDIR_ATTN
                    | SPEECH_ENCDEC_OP_QKV_NORM_ROPE_F16
                    | SPEECH_ENCDEC_OP_BIDIR_ATTN_TC
                    | SPEECH_ENCDEC_OP_REL_BIDIR_ATTN_TC
                    | SPEECH_ENCDEC_OP_CROSS_KV_PACK
                    | SPEECH_ENCDEC_OP_DEC_SELF_ATTN
                    | SPEECH_ENCDEC_OP_DEC_CROSS_ATTN
                    | SPEECH_ENCDEC_OP_SUB_PACK_FP8
            ) {
                mask |= SPEECH_ADA_ENCDEC;
            }
        } else if op == DevOp::AttentionF32 as u16 {
            if inst.i[7] == 0x564F_5800 {
                mask |= SPEECH_ADA_VOXCPM;
            }
        } else if op == DevOp::UnaryF32 as u16 {
            if inst.i[2] >= 100 {
                mask |= SPEECH_ADA_VOXCPM;
            }
        } else if op == DevOp::RmsNormF32 as u16 {
            if (inst.i[4] & (SPEECH_RMSNORM_OUT_FP8 | SPEECH_RMSNORM_OUT_FP8_ROW)) != 0 {
                mask |= SPEECH_ADA_ENCDEC;
            }
            if (inst.i[4] & (256 | 512)) != 0 {
                mask |= SPEECH_ADA_VOXCPM;
            }
        }
    }
    // Core Ada helpers (`op_speech_ada_q8.cuh`) are included when `PLOW_SPEECH_ADA_CORE != 0`.
    if ada_core_helper
        && (mask
            & (SPEECH_ADA_Q8
                | SPEECH_ADA_FP8
                | SPEECH_ADA_BF16
                | SPEECH_ADA_ENCDEC
                | SPEECH_ADA_RNNT))
            == 0
    {
        mask |= SPEECH_ADA_Q8;
    }
    mask
}

/// Auto-derive minimal semicolon-separated `-DPLOW_*` defines for a speech interpreter cubin from
/// the emitted instruction stream of `model`.
pub fn speech_cubin_defines(model: &packet::devbuild::Model, arch: &str, extra: &[&str]) -> String {
    let ops = speech_ops(model);
    let conv_arms = speech_conv_arms(model);
    let mut defs = vec![
        format!("-DPLOW_SPEECH_OPS=0x{ops:x}ull"),
        format!("-DPLOW_SPEECH_CONV_ARMS=0x{conv_arms:x}ull"),
    ];
    if is_pure_speech_model(model) {
        defs.push("-DPLOW_SPEECH_PURE=1".into());
    }
    if arch == "sm_89" || arch == "sm_90a" {
        let families = speech_ada_families(model);
        for (bit, name) in SPEECH_ADA_DEFS {
            if (families & bit) == 0 {
                defs.push(format!("-D{name}=0"));
            }
        }
    }
    for e in extra {
        if !e.is_empty() {
            defs.push((*e).to_string());
        }
    }
    defs.join(";")
}

/// Whether a conv that can reach the wide tile (flags bit 14) pads with other than zeros:
/// `PLOW_SPEECH_CONV_WIDE_PADDED`.
pub fn speech_conv_wide_padded(model: &packet::devbuild::Model) -> bool {
    model
        .progs
        .iter()
        .flat_map(|p| &p.insts)
        .any(|i| i.op == DevOp::Conv1dF32 as u16 && i.j[1] & (1 << 14) != 0 && i.j[1] & 3 != 0)
}

/// The speech object's arm masks, accumulated together so every sidecar path feeds all of them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SpeechMasks {
    pub has_any: bool,
    /// True iff every accumulated sidecar runs exclusively inside `d_speech_f32`.
    pub pure_speech: bool,
    /// Bitmask of Ada (`sm_89`) speech sub-families reached across sidecars.
    pub ada_families: u32,
    pub ops: u64,
    pub conv_posts: u64,
    /// A conv reads a split-image activation (Conv1dF32 flags bit 30): `PLOW_SPEECH_SPLIT_A`
    /// compiles the image GEMM arm and its larger launch arena into the speech object.
    pub split_a: bool,
    pub conv_wide_padded: bool,
    pub ring_kv: bool,
    /// A conv takes the bf16 taps arm (Conv1dF32 flag bit 17 without bit 14):
    /// `PLOW_SPEECH_CONV_BF16` compiles it and its larger launch arena into the speech object.
    pub conv_bf16: bool,
    /// `PLOW_SPEECH_CONV_ARMS`: the generic conv arms compiled into the speech object.
    pub conv_arms: u64,
    /// `PLOW_SPEECH_CONV_BF16_VARIANTS`: the bf16 taps conv bodies (plan kind x fused input).
    pub conv_bf16_variants: u64,
    /// A segment is one wgmma conv (`PLOW_EMIT_CODEC_CONV_OBJECT`): the conv-only `_speechconv`
    /// object runs it (`objects.speech_conv.required`).
    pub conv_object: bool,
}

impl SpeechMasks {
    pub fn of(model: &packet::devbuild::Model) -> Self {
        Self {
            has_any: true,
            pure_speech: is_pure_speech_model(model),
            ada_families: speech_ada_families(model),
            ops: speech_ops(model),
            conv_posts: speech_conv_posts(model),
            split_a: model
                .progs
                .iter()
                .flat_map(|p| &p.insts)
                .any(|i| i.op == DevOp::Conv1dF32 as u16 && i.j[1] & (1 << 30) != 0),
            conv_wide_padded: speech_conv_wide_padded(model),
            ring_kv: model
                .progs
                .iter()
                .flat_map(|p| &p.insts)
                .any(|d| plow_asset::speech_flag_layout::ring_kv(d.op, &d.i)),
            conv_bf16: model.progs.iter().flat_map(|p| &p.insts).any(|i| {
                i.op == DevOp::Conv1dF32 as u16
                    && i.j[1] & (1 << 17) != 0
                    && i.j[1] & (1 << 14) == 0
            }),
            conv_arms: speech_conv_arms(model),
            conv_bf16_variants: model.progs.iter().flat_map(|p| &p.insts).fold(0, |m, i| {
                m | plow_asset::speech_flag_layout::conv_bf16_variants(i.op, &i.i, i.j[1])
            }),
            conv_object: model.progs.iter().any(|p| {
                plow_asset::speech_flag_layout::conv_object_segments(
                    &p.gq_seg_ofs,
                    &p.gq_stream,
                    |i| {
                        let d = &p.insts[i as usize];
                        plow_asset::speech_flag_layout::conv_object_inst(d.op, d.j[1])
                    },
                )
                .iter()
                .any(Option::is_some)
            }),
        }
    }
    pub fn add(&mut self, other: Self) {
        if other.has_any {
            if !self.has_any {
                self.pure_speech = other.pure_speech;
            } else {
                self.pure_speech &= other.pure_speech;
            }
            self.has_any = true;
        }
        self.ada_families |= other.ada_families;
        self.ops |= other.ops;
        self.conv_posts |= other.conv_posts;
        self.split_a |= other.split_a;
        self.conv_wide_padded |= other.conv_wide_padded;
        self.ring_kv |= other.ring_kv;
        self.conv_bf16 |= other.conv_bf16;
        self.conv_arms |= other.conv_arms;
        self.conv_bf16_variants |= other.conv_bf16_variants;
        self.conv_object |= other.conv_object;
    }
}

/// Generate the header a specialised object compiles against.
///
/// Two halves, and both matter:
///  * PRESENCE macros (`PLOW_HAS_FLASH_DECODE_FP8`, `PLOW_HAS_MLA`), so an op arm
///    can be gated on what the packet contains instead of on the hand-maintained
///    `#if` maze;
///  * the SHAPE CONSTANTS the rules produced (`PLOW_GF_FULL`, `GV_MM_MAX`), so the
///    two measured performance rules are applied by construction.
///
/// The existing knobs are NOT replaced — every macro here is emitted `#ifndef`-
/// guarded, so an explicit `-D` on the command line still wins and the A/B
/// controls keep working. The header only supplies values nothing else set.
pub fn write_config_header(path: &std::path::Path, manifest: &Value) -> std::io::Result<()> {
    let tmp = path.with_extension(format!("h.tmp.{}", std::process::id()));
    if let Err(error) = std::fs::write(&tmp, config_header(manifest)) {
        let _ = std::fs::remove_file(path);
        return Err(error);
    }
    if let Err(error) = std::fs::rename(&tmp, path) {
        let _ = std::fs::remove_file(&tmp);
        let _ = std::fs::remove_file(path);
        return Err(error);
    }
    Ok(())
}

pub fn config_header(manifest: &Value) -> String {
    let mut out = String::new();
    out.push_str(
        "/* GENERATED by devgen::manifest — do not edit.\n\
         *\n\
         * The arm set and shape constants of ONE packet. Every macro is #ifndef-\n\
         * guarded: an explicit -D still wins, so the hand-maintained knobs stay\n\
         * usable as A/B controls and this header only supplies what nothing else\n\
         * set. Pair it with the packet whose PLOW_PACKET_HASH it carries — the\n\
         * loader refuses a mismatch. */\n#pragma once\n\n",
    );
    out.push_str(&format!(
        "#define PLOW_PACKET_HASH 0x{:016x}ull\n\n",
        pairing_hash(manifest)
    ));
    if let Some(mask) = manifest.get("speech_ops").and_then(Value::as_u64) {
        out.push_str(&format!(
            "/* FP32 speech ops of the sidecar packets: the speech object's arm set. */\n\
             #ifndef PLOW_SPEECH_OPS\n#define PLOW_SPEECH_OPS 0x{mask:x}ull\n#endif\n\n"
        ));
    }
    if let Some(mask) = manifest.get("speech_conv_posts").and_then(Value::as_u64) {
        out.push_str(&format!(
            "#ifndef PLOW_SPEECH_CONV_POSTS\n#define PLOW_SPEECH_CONV_POSTS 0x{mask:x}ull\n#endif\n\n"
        ));
    }
    if manifest.get("speech_split_a").and_then(Value::as_bool) == Some(true) {
        out.push_str(
            "/* A conv reads split-image activations: the image GEMM arm and its launch arena. */\n\
             #ifndef PLOW_SPEECH_SPLIT_A\n#define PLOW_SPEECH_SPLIT_A 1\n#endif\n\n",
        );
    }
    if manifest.get("speech_conv_bf16").and_then(Value::as_bool) == Some(true) {
        out.push_str(
            "/* A conv takes the bf16 taps arm: compiled with its launch arena. */\n\
             #ifndef PLOW_SPEECH_CONV_BF16\n#define PLOW_SPEECH_CONV_BF16 1\n#endif\n\n",
        );
    }
    if let Some(arms) = manifest.get("speech_conv_arms").and_then(Value::as_u64) {
        out.push_str(&format!(
            "/* Generic conv arms the packet's convs reach; the rest are not compiled. */\n\
             #ifndef PLOW_SPEECH_CONV_ARMS\n#define PLOW_SPEECH_CONV_ARMS 0x{arms:x}ull\n#endif\n\n"
        ));
    }
    if let Some(v) = manifest
        .get("speech_conv_bf16_variants")
        .and_then(Value::as_u64)
    {
        out.push_str(&format!(
            "/* bf16 taps conv bodies (plan kind x fused input) the packet's convs use. */\n\
             #ifndef PLOW_SPEECH_CONV_BF16_VARIANTS\n#define PLOW_SPEECH_CONV_BF16_VARIANTS 0x{v:x}ull\n#endif\n\n"
        ));
    }
    if let Some(radix) = manifest.get("sample_radix").and_then(Value::as_bool) {
        out.push_str(&format!(
            "#ifndef PLOW_NV_SAMPLE_RADIX\n#define PLOW_NV_SAMPLE_RADIX {}\n#endif\n\n",
            u8::from(radix)
        ));
    }
    if let Some(depth) = manifest.get("depth_stage").and_then(Value::as_bool) {
        out.push_str(&format!(
            "#ifndef PLOW_NV_DEPTH_STAGE\n#define PLOW_NV_DEPTH_STAGE {}\n#endif\n\n",
            u8::from(depth)
        ));
    }
    if let Some(padded) = manifest
        .get("speech_conv_wide_padded")
        .and_then(Value::as_bool)
    {
        out.push_str(&format!(
            "#ifndef PLOW_SPEECH_CONV_WIDE_PADDED\n#define PLOW_SPEECH_CONV_WIDE_PADDED {}\n#endif\n\n",
            u8::from(padded)
        ));
    }

    if manifest.get("speech_ring_kv").and_then(Value::as_bool) == Some(true) {
        out.push_str("#define PLOW_SPEECH_RING_KV 1\n\n");
    }
    let speech_pure = manifest.get("speech_pure").and_then(Value::as_bool) == Some(true);
    let speech_ada = manifest
        .get("speech_ada_families")
        .and_then(Value::as_u64)
        .map(|v| v as u32);
    if speech_pure || speech_ada.is_some() {
        out.push_str("#if defined(PLOW_NV_SPEECH) && PLOW_NV_SPEECH\n");
        if speech_pure {
            out.push_str(
                "#if !(defined(PLOW_SPEECH_CONV_OBJECT) && PLOW_SPEECH_CONV_OBJECT)\n\
                 #ifndef PLOW_SPEECH_PURE\n#define PLOW_SPEECH_PURE 1\n#endif\n\
                 #endif\n",
            );
        }
        if let Some(families) = speech_ada {
            for (bit, name) in SPEECH_ADA_DEFS {
                if (families & bit) == 0 {
                    out.push_str(&format!("#ifndef {name}\n#define {name} 0\n#endif\n"));
                }
            }
        }
        out.push_str("#endif\n\n");
    }

    // Presence macros, one per opcode in the union. Named from the `dev_isa.h`
    // spelling so a reader can grep the macro straight to the dispatch case.
    let union: Vec<&str> = manifest
        .get("union")
        .and_then(Value::as_array)
        .map(|a| a.iter().filter_map(Value::as_str).collect())
        .unwrap_or_default();
    let mut ops: BTreeSet<String> = BTreeSet::new();
    for k in &union {
        ops.insert(k.split('/').next().unwrap_or(k).to_string());
    }
    let object_ops = |phase: &str| -> BTreeSet<String> {
        manifest
            .pointer(&format!("/objects/ordinary/{phase}/arms"))
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
            .map(|key| key.split('/').next().unwrap_or(key).to_string())
            .collect()
    };
    let prefill_ops = object_ops("prefill");
    let token_batch_ops = object_ops("token_batch");
    let decode_ops = object_ops("decode");
    let row_decode_ops = object_ops("row_decode");
    let flash_ops = object_ops("flash");
    let decode_mla_ops = object_ops("decode_mla");
    let decode_mla_required = manifest
        .pointer("/objects/ordinary/decode_mla/required")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let packed_prefill_required = manifest
        .pointer("/objects/packed_prefill/required")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let kda_intra_wave_items_required = manifest
        .pointer("/objects/lean/kda_intra_wave_items/required")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let kda_carry_regstate_required = manifest
        .pointer("/objects/lean/kda_carry_regstate/required")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let kda_wu_lean_required = manifest
        .pointer("/objects/lean/kda_wu_lean/required")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let kda_carry_keyfeed_required = manifest
        .pointer("/objects/lean/kda_carry_keyfeed/required")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let moe_prefill_ep_required = manifest
        .pointer("/objects/lean/moe_prefill_ep/required")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let moe_pf_w8a8_required = manifest
        .pointer("/objects/lean/moe_pf_w8a8/required")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let attn_res_f32mix_required = manifest
        .pointer("/objects/lean/attn_res_f32mix/required")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let kda_chunk_qpre = union
        .iter()
        .any(|arm| arm.starts_with("KdaChunk") && arm.ends_with("_qpre"));
    out.push_str("/* --- packet and per-object opcode inventory --- */\n");
    // Written only when required: an unset define reads as 0 in `#if`, and a packet without the
    // requirement keeps its pre-existing header bytes.
    if manifest
        .pointer("/objects/residual_f32/required")
        .and_then(Value::as_bool)
        .unwrap_or(false)
    {
        out.push_str("#define PLOW_PACKET_REQUIRES_RESIDUAL_F32 1\n");
    }
    out.push_str("#define PLOW_PACKET_HAS_TOKEN_BATCH_INVENTORY 1\n");
    if manifest
        .pointer("/objects/xr_partial_f32/required")
        .and_then(Value::as_bool)
        .unwrap_or(false)
    {
        out.push_str("#define PLOW_PACKET_REQUIRES_XR_PARTIAL_F32 1\n");
    }
    if manifest
        .pointer("/objects/packed_prefill/max_request_rows")
        .is_some()
    {
        out.push_str("#ifndef PLOW_NV_MASKED_PADDING\n#define PLOW_NV_MASKED_PADDING 1\n#endif\n");
    }
    out.push_str(&format!(
        "#define PLOW_PACKET_HAS_DECODE_MLA_SEGMENTS {}\n",
        if decode_mla_required { 1 } else { 0 }
    ));
    out.push_str(&format!(
        "#define PLOW_PACKET_HAS_PACKED_PREFILL_TOPOLOGY {}\n",
        if packed_prefill_required { 1 } else { 0 }
    ));
    out.push_str(&format!(
        "#define PLOW_PACKET_REQUIRES_KDA_INTRA_WAVE_ITEMS {}\n",
        if kda_intra_wave_items_required { 1 } else { 0 }
    ));
    out.push_str(&format!(
        "#define PLOW_PACKET_REQUIRES_ATTN_RES_F32MIX {}\n",
        if attn_res_f32mix_required { 1 } else { 0 }
    ));
    out.push_str(&format!(
        "#define PLOW_PACKET_REQUIRES_KDA_CARRY_REGSTATE {}\n",
        if kda_carry_regstate_required { 1 } else { 0 }
    ));
    out.push_str(&format!(
        "#define PLOW_PACKET_REQUIRES_KDA_WU_LEAN {}\n",
        if kda_wu_lean_required { 1 } else { 0 }
    ));
    out.push_str(&format!(
        "#define PLOW_PACKET_REQUIRES_GEMM_GROUP_PF {}\n",
        u8::from(ops.contains("GemmGroupPf"))
    ));
    out.push_str(&format!(
        "#define PLOW_PACKET_REQUIRES_KDA_CARRY_KEYFEED {}\n",
        if kda_carry_keyfeed_required { 1 } else { 0 }
    ));
    out.push_str(&format!(
        "#define PLOW_PACKET_REQUIRES_MOE_PREFILL_EP {}\n",
        if moe_prefill_ep_required { 1 } else { 0 }
    ));
    if moe_pf_w8a8_required {
        out.push_str(
            "#define PLOW_PACKET_REQUIRES_MOE_PF_W8A8 1\n#ifndef PLOW_MOE_PF_W8A8\n#define PLOW_MOE_PF_W8A8 1\n#endif\n",
        );
    }
    let prefill_gemv_head = prefill_ops.contains("Gemv");
    out.push_str(&format!(
        "#define PLOW_PACKET_REQUIRES_PF_GEMV_HEAD {0}\n#ifndef PLOW_NV_PF_GEMV_HEAD\n#define PLOW_NV_PF_GEMV_HEAD {0}\n#endif\n",
        if prefill_gemv_head { 1 } else { 0 }
    ));
    for (key, macro_name) in [
        ("moe_stage1_body", "PLOW_OBJECT_MOE_STAGE1_BODY"),
        ("moe_stage2_body", "PLOW_OBJECT_MOE_STAGE2_BODY"),
    ] {
        if manifest
            .pointer(&format!("/objects/lean/{key}/required"))
            .and_then(Value::as_bool)
            .unwrap_or(false)
        {
            out.push_str(&format!("#define {macro_name} 1\n"));
        }
    }
    for o in DevOp::ALL {
        let name = op_name(*o);
        let present = ops.contains(&name);
        let m = o.c_name().replace("PLOW_DOP_", "PLOW_HAS_");
        let packet_m = o.c_name().replace("PLOW_DOP_", "PLOW_PACKET_HAS_");
        out.push_str(&format!(
            "#define {packet_m} {}\n",
            if present { 1 } else { 0 }
        ));
        out.push_str(&format!("#ifndef {m}\n"));
        if !row_decode_ops.is_empty() {
            out.push_str(&format!(
                "#if PLOW_NV_TOKEN_BATCH_BF16\n#define {m} {}\n#elif defined(PLOW_BUCKET_FLASH)\n",
                u8::from(row_decode_ops.contains(&name))
            ));
        } else {
            out.push_str("#if defined(PLOW_BUCKET_FLASH)\n");
        }
        out.push_str(&format!(
            "#define {m} {}\n#elif defined(PLOW_BUCKET_DECODE_MLA)\n#define {m} {}\n#elif PLOW_TOKEN_BATCH\n#define {m} {}\n#elif PLOW_BUCKET_DECODE\n#define {m} {}\n#else\n#define {m} {}\n#endif\n#endif\n",
            if flash_ops.contains(&name) { 1 } else { 0 },
            if decode_mla_ops.contains(&name) { 1 } else { 0 },
            if token_batch_ops.contains(&name) { 1 } else { 0 },
            if decode_ops.contains(&name) { 1 } else { 0 },
            if prefill_ops.contains(&name) { 1 } else { 0 },
        ));
    }

    out.push_str(
        "\n/* --- model-neutral family switches derived from object opcode presence --- */\n\
#ifndef PLOW_K3\n\
#define PLOW_K3 (PLOW_HAS_KDA_CONV || PLOW_HAS_KDA_GATE || PLOW_HAS_KDA_STATE_STEP || \\\n PLOW_HAS_KDA_GATED_NORM || PLOW_HAS_ATTN_RES || PLOW_HAS_SITU_GLU || \\\n PLOW_HAS_MLA_OUT_GATE || PLOW_HAS_KDA_CONV3 || PLOW_HAS_KDA_STATE_STEP_G || \\\n PLOW_HAS_KDA_CONV_STATE_STEP_G || PLOW_HAS_KDA_CHUNK_PREPARE || \\\n PLOW_HAS_KDA_CHUNK_INTRA || PLOW_HAS_KDA_CHUNK_WU || PLOW_HAS_KDA_CHUNK_CARRY)\n\
#endif\n\
#ifndef PLOW_KDA_CHUNK\n\
#define PLOW_KDA_CHUNK (PLOW_HAS_KDA_CHUNK_PREPARE || PLOW_HAS_KDA_CHUNK_INTRA || \\\n PLOW_HAS_KDA_CHUNK_WU || PLOW_HAS_KDA_CHUNK_CARRY)\n\
#endif\n\
#ifndef PLOW_KDA_CONV_STEP_DB\n\
#define PLOW_KDA_CONV_STEP_DB PLOW_HAS_KDA_CONV_STATE_STEP_G\n\
#endif\n",
    );
    out.push_str(&format!(
        "#ifndef PLOW_KDA_CHUNK_QPRE\n#define PLOW_KDA_CHUNK_QPRE {}\n#endif\n",
        if kda_chunk_qpre { 1 } else { 0 }
    ));
    let materialized_residual_input = manifest
        .pointer("/features/materialized_residual_input")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    out.push_str(&format!(
        "#ifndef PLOW_MATERIALIZED_RESIDUAL_INPUT\n#define PLOW_MATERIALIZED_RESIDUAL_INPUT {}\n#endif\n",
        if materialized_residual_input { 1 } else { 0 }
    ));
    let xr_combine_fold = manifest
        .pointer("/features/xr_combine_fold")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    out.push_str(&format!(
        "#define PLOW_PACKET_REQUIRES_XR_COMBINE_FOLD {0}\n#ifndef PLOW_XR_COMBINE_FOLD\n#define PLOW_XR_COMBINE_FOLD {0}\n#endif\n",
        if xr_combine_fold { 1 } else { 0 }
    ));
    let xr_hcpost = manifest
        .pointer("/features/xr_hcpost")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    if xr_hcpost {
        out.push_str("#ifndef PLOW_XR_HCPOST\n#define PLOW_XR_HCPOST 1\n#endif\n");
    }
    let attnres_decode_mwg = manifest
        .pointer("/features/attnres_decode_mwg")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    out.push_str(&format!(
        "#ifndef PLOW_ATTNRES_DECODE_MWG\n#define PLOW_ATTNRES_DECODE_MWG {}\n#endif\n",
        if attnres_decode_mwg { 1 } else { 0 }
    ));
    if manifest
        .pointer("/features/gemm_small_splitk")
        .and_then(Value::as_bool)
        .unwrap_or(false)
    {
        out.push_str("#ifndef PLOW_GEMM_SMALL_SPLITK\n#define PLOW_GEMM_SMALL_SPLITK 1\n#endif\n");
    }
    let kda_fb_fold = manifest
        .pointer("/features/kda_fb_fold")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    out.push_str(&format!(
        "#define PLOW_PACKET_REQUIRES_KDA_FB_FOLD {0}\n#ifndef PLOW_KDA_FB_FOLD\n#define PLOW_KDA_FB_FOLD {0}\n#endif\n",
        if kda_fb_fold { 1 } else { 0 }
    ));
    let kda_decode_fused_arm = manifest
        .pointer("/features/kda_decode_fused_arm")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    out.push_str(&format!(
        "#define PLOW_PACKET_REQUIRES_KDA_DECODE_FUSED_ARM {0}\n#ifndef PLOW_KDA_DECODE_FUSED_ARM\n#define PLOW_KDA_DECODE_FUSED_ARM {0}\n#endif\n",
        if kda_decode_fused_arm { 1 } else { 0 }
    ));
    let dsa_decode_batch = manifest
        .pointer("/features/dsa_decode_batch")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    out.push_str(&format!(
        "#define PLOW_PACKET_REQUIRES_DSA_DECODE_BATCH {0}\n#ifndef PLOW_DSA_DECODE_BATCH\n#define PLOW_DSA_DECODE_BATCH {0}\n#endif\n",
        if dsa_decode_batch { 1 } else { 0 }
    ));
    let gemv_prefetch = manifest
        .pointer("/features/gemv_prefetch")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    out.push_str(&format!(
        "#ifndef PLOW_GEMV_PREFETCH\n#define PLOW_GEMV_PREFETCH {}\n#endif\n",
        if gemv_prefetch { 1 } else { 0 }
    ));

    // Head dims the flash family is instantiated at.
    out.push_str("\n/* --- flash head dims present --- */\n");
    for hd in [64u32, 128, 256, 512] {
        let present = union.iter().any(|k| k.ends_with(&format!("/hd{hd}")));
        out.push_str(&format!(
            "#ifndef PLOW_HAS_FLASH_HD{hd}\n#define PLOW_HAS_FLASH_HD{hd} {}\n#endif\n",
            if present { 1 } else { 0 }
        ));
    }
    for (feature, define) in [
        ("linear_bias", "PLOW_PACKET_LINEAR_BIAS"),
        ("rope_half_hd64", "PLOW_PACKET_ROPE_HALF_HD64"),
        ("attention_sinks", "PLOW_PACKET_ATTENTION_SINKS"),
    ] {
        let present = manifest
            .pointer(&format!("/features/{feature}"))
            .and_then(Value::as_bool)
            .unwrap_or(false);
        out.push_str(&format!(
            "#define {define} {}\n",
            if present { 1 } else { 0 }
        ));
    }
    out.push_str("\n/* --- decode head-normalization dimensions present --- */\n");
    for hd in [64u32, 128, 256, 512] {
        let present = decode_ops.contains("HeadNormRope")
            && manifest
                .pointer("/objects/ordinary/decode/arms")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
                .filter_map(Value::as_str)
                .any(|k| k == format!("HeadNormRope/hd{hd}"));
        out.push_str(&format!(
            "#ifndef PLOW_HAS_HEADNORM_HD{hd}\n#define PLOW_HAS_HEADNORM_HD{hd} {}\n#endif\n",
            if present { 1 } else { 0 }
        ));
    }

    out.push_str("\n/* --- rule-derived shape constants --- */\n");
    if let Some(t) = manifest.get("tuning").and_then(Value::as_object) {
        if let Some(v) = t.get("gv_mm_max").and_then(Value::as_u64) {
            out.push_str(&format!(
                "#ifndef GV_MM_MAX\n#define GV_MM_MAX {v}\n#endif\n"
            ));
            // sm_90a: BATCH>=2 decode rungs walk the weights on the tensor cores
            // (op_gemv_mma.cuh). The dot8 walk is compute-bound above MM=1 — 100–366 GB/s at
            // M=16 vs 1.4–2.6 TB/s (experiments/gemv_mma_batch_h100.cu) — and the B=1 rung is
            // untouched, so a packet whose ladder reaches 2 turns it on for its objects. The walk is
            // mma.sync m16n8k16 + 16-byte loads, so Ada (sm_89) and GB202 (sm_120a) take it too,
            // except in the speech object: its static reduction smem on top of the 96 KiB speech
            // arena passes their 99 KiB block limit, and speech packets run no batched decode GEMVs.
            let arch = manifest.get("arch").and_then(Value::as_str);
            if v >= 2 && arch == Some("sm_90a") {
                out.push_str("#ifndef PLOW_NV_GEMV_MMA\n#define PLOW_NV_GEMV_MMA 1\n#endif\n");
            } else if v >= 2 && matches!(arch, Some("sm_89" | "sm_120a")) {
                out.push_str(
                    "#if !PLOW_NV_SPEECH\n#ifndef PLOW_NV_GEMV_MMA\n#define PLOW_NV_GEMV_MMA 1\n#endif\n#endif\n",
                );
            }
        }
        if let Some(v) = t.get("gf256").and_then(Value::as_u64) {
            out.push_str(&format!(
                "#ifndef PLOW_NV_FA_GF_HD256\n#define PLOW_NV_FA_GF_HD256 {v}\n#endif\n"
            ));
        }
        if let Some(v) = t.get("gf64").and_then(Value::as_u64) {
            out.push_str(&format!(
                "#ifndef PLOW_FA_GF_64\n#define PLOW_FA_GF_64 {v}\n#endif\n"
            ));
        }
        if let Some(v) = t.get("gf_full").and_then(Value::as_u64) {
            out.push_str(&format!(
                "#ifndef PLOW_NV_FA_GF_FULL\n#define PLOW_NV_FA_GF_FULL {v}\n#endif\n\
                 #ifndef PLOW_FA_GF_FULL\n#define PLOW_FA_GF_FULL {v}\n#endif\n"
            ));
        }
        // A 16-head full-attention group needs the wide softmax reductions (op_attention.cuh);
        // sm_90a writes it in its own block below, other qualified targets keep their headers.
        if manifest.get("arch").and_then(Value::as_str) == Some("sm_120a")
            && (t.get("gf_full").and_then(Value::as_u64) == Some(16)
                || t.get("gf_light512").and_then(Value::as_u64) == Some(16))
        {
            out.push_str(
                "#ifndef PLOW_NV_FA_GF16_BENCH\n#define PLOW_NV_FA_GF16_BENCH 1\n#endif\n",
            );
        }
        // Measured on sm_90a only; every other target keeps the kernel's own default.
        if let Some(v) = t.get("moe_down_sg").and_then(Value::as_u64) {
            if manifest.get("arch").and_then(Value::as_str) == Some("sm_90a") {
                out.push_str(&format!(
                    "#ifndef PLOW_MOE_DOWN_SG\n#define PLOW_MOE_DOWN_SG {v}u\n#endif\n"
                ));
            }
        }
        if t.get("moe_dec_group").is_some() {
            out.push_str("#ifndef PLOW_MOE_DEC_GROUP\n#define PLOW_MOE_DEC_GROUP 1\n#endif\n");
        }
        // The merge fold's row-group body (tuning sets these on NVIDIA targets only): every arch.
        if t.get("fa_rg").is_some() {
            out.push_str("#ifndef PLOW_NV_FA_RG\n#define PLOW_NV_FA_RG 1\n#endif\n");
        }
        if t.get("fa_rg_wide").is_some() {
            out.push_str("#ifndef PLOW_NV_FA_RG_WIDE\n#define PLOW_NV_FA_RG_WIDE 1\n#endif\n");
        }
        if let Some(u) = t.get("fa_rg_u").and_then(Value::as_u64) {
            out.push_str(&format!(
                "#ifndef PLOW_NV_FA_RG_U\n#define PLOW_NV_FA_RG_U {u}\n#endif\n"
            ));
        }
        if t.get("fa_rgt").is_some() {
            out.push_str("#ifndef PLOW_NV_FA_RGT\n#define PLOW_NV_FA_RGT 1\n#endif\n");
        }
        if t.get("kv_ilv").is_some() {
            out.push_str("#ifndef PLOW_NV_KV_ILV\n#define PLOW_NV_KV_ILV 1\n#endif\n");
        }
        // Measured in the decode object only; the speech and prefill objects keep their walks.
        if manifest.get("arch").and_then(Value::as_str) == Some("sm_120a")
            && t.get("gemv_mma_b1").is_some()
        {
            out.push_str(
                "#if !PLOW_NV_SPEECH && !PLOW_NV_PREFILL\n#ifndef PLOW_NV_GEMV_MMA_B1\n#define PLOW_NV_GEMV_MMA_B1 1\n#endif\n#endif\n",
            );
        }
        if let Some(v) = t.get("gemv_pf_ops").and_then(Value::as_u64) {
            out.push_str(&format!(
                "#ifndef PLOW_NV_GEMV_PF_OPS\n#define PLOW_NV_GEMV_PF_OPS {v}u\n#endif\n"
            ));
        }
        // sm_120a (PLOW_DECODE_HNR_FOLD) or any sm_ object (PLOW_DEPTH_ATTN_FOLD).
        if t.get("hnr_fold").is_some() {
            out.push_str(
                "#if !PLOW_NV_SPEECH && !PLOW_NV_PREFILL\n#ifndef PLOW_NV_HNR_FOLD\n#define PLOW_NV_HNR_FOLD 1\n#endif\n#endif\n",
            );
        }
        if manifest.get("arch").and_then(Value::as_str) == Some("sm_120a") {
            if let Some(v) = t.get("gemv_k8_ops").and_then(Value::as_u64) {
                out.push_str(&format!(
                    "#if !PLOW_NV_SPEECH && !PLOW_NV_PREFILL\n#ifndef PLOW_NV_GEMV_K8\n#define PLOW_NV_GEMV_K8 1\n#endif\n\
                     #ifndef PLOW_NV_GEMV_K8_OPS\n#define PLOW_NV_GEMV_K8_OPS {v}u\n#endif\n\
                     #ifndef PLOW_NV_GEMV_K8_MAX\n#define PLOW_NV_GEMV_K8_MAX 16\n#endif\n#endif\n"
                ));
            }
            if t.get("norm_fold").is_some() {
                out.push_str(
                    "#if !PLOW_NV_SPEECH && !PLOW_NV_PREFILL\n#ifndef PLOW_NV_NORM_FOLD\n#define PLOW_NV_NORM_FOLD 1\n#endif\n#endif\n",
                );
            }
            if let Some(v) = t.get("gemv_xk").and_then(Value::as_u64) {
                out.push_str(&format!(
                    "#if !PLOW_NV_SPEECH && !PLOW_NV_PREFILL\n#ifndef PLOW_NV_GEMV_XK\n#define PLOW_NV_GEMV_XK {v}u\n#endif\n#endif\n"
                ));
            }
            if t.get("gemv_xk_qkv").is_some() {
                out.push_str(
                    "#if !PLOW_NV_SPEECH && !PLOW_NV_PREFILL\n#ifndef PLOW_NV_GEMV_XK_QKV\n#define PLOW_NV_GEMV_XK_QKV 1\n#endif\n#endif\n",
                );
            }
            if t.get("gemv_w_cs").is_some() {
                out.push_str(
                    "#if !PLOW_NV_SPEECH && !PLOW_NV_PREFILL\n#ifndef PLOW_NV_GEMV_W_CS\n#define PLOW_NV_GEMV_W_CS 1\n#endif\n#endif\n",
                );
            }
        }
        if manifest.get("arch").and_then(Value::as_str) == Some("sm_90a") {
            if let Some(ks) = t.get("xreg_k").and_then(Value::as_array) {
                let any = ks
                    .iter()
                    .filter_map(Value::as_u64)
                    .map(|k| format!("(k) == {k}u"))
                    .collect::<Vec<_>>()
                    .join(" || ");
                out.push_str(&format!(
                    "#ifndef PLOW_NV_XREG_K\n#define PLOW_NV_XREG_K(k) ({any})\n#endif\n"
                ));
            }
            if t.get("gemv_mma_b1").is_some() {
                out.push_str(
                    "#ifndef PLOW_NV_GEMV_MMA_B1\n#define PLOW_NV_GEMV_MMA_B1 1\n#endif\n",
                );
            }
            if t.get("gemv_mma_pair").is_some() {
                out.push_str(
                    "#ifndef PLOW_NV_GEMV_MMA_PAIR\n#define PLOW_NV_GEMV_MMA_PAIR 1\n#endif\n",
                );
            }
            if t.get("gemv_rem_split").is_some() {
                out.push_str(
                    "#ifndef PLOW_NV_GEMV_REM_SPLIT\n#define PLOW_NV_GEMV_REM_SPLIT 1\n#endif\n",
                );
            }
            if t.get("gemv_wide").is_some() {
                out.push_str("#ifndef PLOW_NV_GEMV_WIDE\n#define PLOW_NV_GEMV_WIDE 1\n#endif\n");
            }
            if let Some(v) = t.get("gw_min_rows").and_then(Value::as_u64) {
                out.push_str(&format!(
                    "#ifndef PLOW_NV_GW_MIN_ROWS\n#define PLOW_NV_GW_MIN_ROWS {v}\n#endif\n"
                ));
            }
            if t.get("fp8_lt_decode").and_then(Value::as_bool) == Some(true) {
                out.push_str(
                    "#ifndef PLOW_NV_FP8_LT_DECODE\n#define PLOW_NV_FP8_LT_DECODE 1\n#endif\n",
                );
            }
            if t.get("fp8_decode_tc64").and_then(Value::as_bool) == Some(true) {
                out.push_str("#if defined(PLOW_NV_GW_OBJECT) && PLOW_NV_GW_OBJECT\n#ifndef PLOW_NV_FP8_DECODE_TC64\n#define PLOW_NV_FP8_DECODE_TC64 1\n#endif\n#endif\n");
            }
            if t.get("gemv_k8").is_some() {
                if t.get("gemv_k8_gw_only").is_some() {
                    out.push_str("#if defined(PLOW_NV_GW_OBJECT) && PLOW_NV_GW_OBJECT\n#ifndef PLOW_NV_GEMV_K8\n#define PLOW_NV_GEMV_K8 1\n#endif\n#endif\n");
                } else {
                    out.push_str("#ifndef PLOW_NV_GEMV_K8\n#define PLOW_NV_GEMV_K8 1\n#endif\n");
                }
            }
            if let Some(v) = t.get("fa_v3_splitkv").and_then(Value::as_u64) {
                out.push_str(&format!(
                    "#ifndef PLOW_NV_FA_V3_SPLITKV\n#define PLOW_NV_FA_V3_SPLITKV {v}\n#endif\n"
                ));
            }
            if t.get("fa_rgm").is_some() {
                out.push_str("#ifndef PLOW_NV_FA_RGM\n#define PLOW_NV_FA_RGM 1\n#endif\n");
            }
            if let Some(v) = t.get("gemv_k8_min").and_then(Value::as_u64) {
                out.push_str(&format!(
                    "#ifndef PLOW_NV_GEMV_K8_MIN\n#define PLOW_NV_GEMV_K8_MIN {v}\n#endif\n"
                ));
            }
            if let Some(v) = t.get("gemv_k8_unb").and_then(Value::as_u64) {
                out.push_str(&format!(
                    "#ifndef PLOW_NV_GEMV_K8_UNB\n#define PLOW_NV_GEMV_K8_UNB {v}\n#endif\n"
                ));
            }
            if let Some(v) = t.get("gemv_k8_unb1").and_then(Value::as_u64) {
                out.push_str(&format!(
                    "#ifndef PLOW_NV_GEMV_K8_UNB1\n#define PLOW_NV_GEMV_K8_UNB1 {v}\n#endif\n"
                ));
            }
            if let Some(v) = t.get("gemv_k8_max_gw").and_then(Value::as_u64) {
                out.push_str(&format!(
                    "#ifndef PLOW_NV_GEMV_K8_MAX_GW\n#define PLOW_NV_GEMV_K8_MAX_GW {v}\n#endif\n"
                ));
            }
            if let Some(v) = t.get("gemv_l2pf").and_then(Value::as_u64) {
                out.push_str(&format!(
                    "#ifndef PLOW_NV_GEMV_L2PF_BYTES\n#define PLOW_NV_GEMV_L2PF_BYTES {v}u\n#endif\n"
                ));
            }
            if t.get("fa_tc_hd512").is_some() {
                out.push_str(
                    "#ifndef PLOW_NV_FA_TC_GQA8_HD512\n#define PLOW_NV_FA_TC_GQA8_HD512 1\n#endif\n",
                );
            }
            if let Some(v) = t.get("fa_spart").and_then(Value::as_u64) {
                out.push_str(&format!(
                    "#ifndef PLOW_NV_FA_SPART\n#define PLOW_NV_FA_SPART 1\n#endif\n\
                     #ifndef PLOW_NV_FA_WPR_RB256\n#define PLOW_NV_FA_WPR_RB256 {v}\n#endif\n"
                ));
            }
            if let Some(v) = t.get("fa_rb256").and_then(Value::as_u64) {
                out.push_str(&format!(
                    "#ifndef PLOW_NV_FA_WPR_RB256\n#define PLOW_NV_FA_WPR_RB256 {v}\n#endif\n"
                ));
            }
            if let Some(v) = t.get("fa_mmaqk").and_then(Value::as_u64) {
                out.push_str(&format!(
                    "#ifndef PLOW_NV_FA_MMAQK\n#define PLOW_NV_FA_MMAQK {v}\n#endif\n"
                ));
            }
            if let Some(v) = t.get("gf_light512").and_then(Value::as_u64) {
                out.push_str(&format!(
                    "#ifndef PLOW_NV_FA_GF_LIGHT512\n#define PLOW_NV_FA_GF_LIGHT512 {v}\n#endif\n"
                ));
            }
            if t.get("gf_full").and_then(Value::as_u64) == Some(16)
                || t.get("gf_light512").and_then(Value::as_u64) == Some(16)
            {
                out.push_str(
                    "#ifndef PLOW_NV_FA_GF16_BENCH\n#define PLOW_NV_FA_GF16_BENCH 1\n#endif\n",
                );
            }
        }
    }
    if let Some(gqa) = manifest.pointer("/shapes/gqa").and_then(Value::as_u64) {
        out.push_str(&format!("#define PLOW_PACKET_GQA {gqa}\n"));
    }
    let nvcc_req: Vec<&str> = manifest
        .pointer("/backends/nvcc/requires")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .collect();
    if !nvcc_req.is_empty() {
        let nv_gemma = nvcc_req.iter().any(|v| *v == "PLOW_NV_GEMMA=1");
        out.push_str(&format!(
            "#ifndef PLOW_NV_GEMMA\n#define PLOW_NV_GEMMA {}\n#endif\n",
            if nv_gemma { 1 } else { 0 }
        ));
        for r in &nvcc_req {
            if let Some(val) = r.strip_prefix("PLOW_NV_FA_GF=") {
                out.push_str(&format!(
                    "#ifndef PLOW_NV_FA_GF\n#define PLOW_NV_FA_GF {val}\n#endif\n"
                ));
            }
        }
    }

    // What `scripts/build_gfx942.sh` reads under PLOW_HSACO_CONFIG: the AMD `requires` list,
    // the decode batch and ladder, and whether token-batch BODY programs (the `_tb` object
    // twins) are present, so the object set is derived from the packet instead of hand-set
    // env. Strings and integers no kernel consumes — they move neither the pairing hash nor
    // the compiled object.
    out.push_str(
        "\n/* --- object recipe inputs (scripts/build_gfx942.sh PLOW_HSACO_CONFIG) --- */\n",
    );
    let amd_key = manifest
        .get("backends")
        .and_then(Value::as_object)
        .and_then(|b| b.keys().find(|k| k.starts_with("gfx")).cloned());
    if let Some(k) = &amd_key {
        out.push_str(&format!("#define PLOW_PACKET_OBJECT_ARCH \"{k}\"\n"));
        let req: Vec<&str> = manifest
            .pointer(&format!("/backends/{k}/requires"))
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
            .collect();
        out.push_str(&format!(
            "#define PLOW_PACKET_OBJECT_REQUIRES \"{}\"\n",
            req.join(" ")
        ));
    }
    if let Some(b) = manifest
        .pointer("/shapes/decode_batch")
        .and_then(Value::as_u64)
    {
        out.push_str(&format!("#define PLOW_PACKET_DECODE_BATCH {b}\n"));
    }
    let ladder = manifest
        .pointer("/emit_config/knobs")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .find(|k| k.get("id").and_then(Value::as_str) == Some("decode_ladder"))
        .and_then(|k| k.get("value").and_then(Value::as_str))
        .filter(|v| !v.is_empty());
    if let Some(l) = ladder {
        out.push_str(&format!("#define PLOW_PACKET_DECODE_LADDER \"{l}\"\n"));
    }
    let token_batch_bodies = manifest
        .get("programs")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .any(|p| p.get("kind").and_then(Value::as_str) == Some("token_batch"));
    out.push_str(&format!(
        "#define PLOW_PACKET_HAS_TOKEN_BATCH_BODIES {}\n",
        if token_batch_bodies { 1 } else { 0 }
    ));
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use packet::dev::DevInst;
    use packet::devbuild::Program;

    #[test]
    fn fp8_tc64_is_an_explicit_wide_object_request() {
        let _guard = held_env();
        let mut shapes = Shapes::default();
        shapes.decode_batch = 64;
        shapes.decode_gemv_k.insert(3840);
        shapes.ops_present.insert(op_name(DevOp::GemvFp8));
        let _off = crate::test_env::EnvScope::set(&[("PLOW_FP8_DECODE_TC64", "0")]);
        assert!(!tuning(&shapes, "sm_90a").contains_key("fp8_decode_tc64"));
        let _on = crate::test_env::EnvScope::set(&[("PLOW_FP8_DECODE_TC64", "1")]);
        let tune = tuning(&shapes, "sm_90a");
        assert_eq!(tune["fp8_decode_tc64"], true);
        assert_eq!(tune["gemv_wide"], 1);
        let header = config_header(&json!({"arch": "sm_90a", "tuning": tune}));
        assert!(header.contains("#if defined(PLOW_NV_GW_OBJECT) && PLOW_NV_GW_OBJECT\n#ifndef PLOW_NV_FP8_DECODE_TC64\n#define PLOW_NV_FP8_DECODE_TC64 1\n#endif\n#endif"));
        shapes.decode_batch = 32;
        assert!(std::panic::catch_unwind(|| tuning(&shapes, "sm_90a")).is_err());
        shapes.decode_batch = 128;
        assert!(std::panic::catch_unwind(|| tuning(&shapes, "sm_90a")).is_err());
        let _routed = crate::test_env::EnvScope::set(&[
            ("PLOW_EMIT_DECODE_CUBLASLT", "1"),
            ("PLOW_EMIT_DECODE_CUBLASLT_MIN_ROWS", "128"),
        ]);
        assert!(std::panic::catch_unwind(|| tuning(&shapes, "sm_90a")).is_err());
        shapes.decode_fp8_gemv_rows.insert(64);
        assert_eq!(tuning(&shapes, "sm_90a")["fp8_decode_tc64"], true);
        shapes.decode_fp8_gemv_rows.insert(96);
        assert!(std::panic::catch_unwind(|| tuning(&shapes, "sm_90a")).is_err());
        shapes.decode_fp8_gemv_rows.remove(&96);
        let _all_routed =
            crate::test_env::EnvScope::set(&[("PLOW_EMIT_DECODE_CUBLASLT_MIN_ROWS", "64")]);
        assert!(std::panic::catch_unwind(|| tuning(&shapes, "sm_90a")).is_err());
    }

    /// Shadows [`super::build`]: most assertions here are about arms/shapes and
    /// do not care about the lean block, which has its own tests below.
    thread_local! {
        static HOLDS_ENV: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }

    fn held_env() -> std::sync::MutexGuard<'static, ()> {
        let guard = crate::test_env::env_guard();
        HOLDS_ENV.set(true);
        guard
    }

    /// `super::build` reads the process-wide emit config: a sibling's `EnvScope` live during the
    /// call changes the manifest (or trips a config assert), so every call holds the env lock.
    fn build(m: &Model, arch: &str) -> Value {
        let _env = (!HOLDS_ENV.get()).then(crate::test_env::env_guard);
        super::build(m, arch, &crate::LeanReport::skipped("test: gate not run"))
    }

    fn inst(op: DevOp, i: [u32; 8]) -> DevInst {
        DevInst {
            op: op as u16,
            blocks: 1,
            i,
            ..Default::default()
        }
    }

    fn prog(insts: Vec<DevInst>) -> Program {
        Program {
            hier_base: 0,
            n_cu: 4,
            n_counter: 0,
            insts,
            stream: vec![],
            stream_ofs: vec![],
            stream_len: vec![],
            waits: vec![],
            succs: vec![],
            tensors: vec![],
            gq_stream: vec![],
            gq_seg_ofs: vec![],
            reduction_witness: None,
            l2_sms: 0,
            l2_domains: 0,
        }
    }

    /// Gemma-4-shaped: a prefill bucket + a B=8 decode, sliding hd256 bf16 and
    /// full hd512 fp8 with one KV head.
    fn model() -> Model {
        let pf = prog(vec![
            inst(DevOp::FlashPrefill, [0, 0, 8, 4, 0, 0, 256, 0]),
            inst(DevOp::Gemm, [0; 8]),
        ]);
        let dec = prog(vec![
            // i0=n_batch i1=n_head i2=n_kv_head … i6=hd
            inst(DevOp::FlashDecode, [8, 8, 4, 0, 0, 0, 256, 0]),
            inst(DevOp::FlashDecodeFp8, [8, 8, 1, 0, 0, 0, 512, 0]),
            inst(DevOp::Gemv, [0; 8]),
        ]);
        Model {
            n_cu: 170,
            target: 0,
            tensors: vec![],
            progs: vec![pf, dec],
            kv_row_insts: vec![],
            prog_t: vec![1024, 8],
            gen: vec![],
        }
    }

    #[test]
    fn kernel_cases_cover_every_op_and_preserve_variant_parameters() {
        let mut m = model();
        m.progs[0].insts = DevOp::ALL.iter().map(|&op| inst(op, [0; 8])).collect();
        let cases = kernel_cases(&m);
        let rows = cases["programs"][0]["cases"].as_array().unwrap();
        assert_eq!(rows.len(), DevOp::ALL.len());
        assert_eq!(
            rows.iter()
                .map(|c| c["pcs"].as_array().unwrap().len())
                .sum::<usize>(),
            m.progs[0].insts.len()
        );
        assert!(rows.iter().all(|c| c["arm"].is_string()));

        let base = inst(DevOp::RmsNorm, [128, 3840, 0, 0, 0, 0, 0, 0]);
        let mut width = base;
        width.i[1] = 4096;
        let mut epsilon = base;
        epsilon.f[0] = f32::from_bits(0x7fc00001);
        let mut stride = base;
        stride.j[0] = 16384;
        let mut operand = base;
        operand.t[3] = packet::TENSOR_NONE;
        m.progs[0].insts = vec![base, base, width, epsilon, stride, operand];
        let cases = kernel_cases(&m);
        let rows = cases["programs"][0]["cases"].as_array().unwrap();
        assert_eq!(rows.len(), 5);
        assert!(rows.iter().any(|c| c["pcs"] == json!([0, 1])));
        assert!(rows.iter().any(|c| c["f_bits"][0] == 0x7fc00001u32));
        assert_eq!(cases["programs"][1]["kind"], "decode");
        assert_eq!(cases["programs"][1]["rows"], 8);
        assert!(cases["performance_evidence"].is_null());
    }

    #[test]
    fn glu_pitched_compiles_only_for_a_packet_that_emits_it() {
        let plain = config_header(&build(&model(), "sm_90a"));
        assert!(plain.contains("#define PLOW_PACKET_HAS_GLU_PITCHED 0\n"));
        let mut m = model();
        m.progs[1]
            .insts
            .push(inst(DevOp::GluPitched, [64, 0, 32, 64, 32, 0, 0, 0]));
        let pitched = config_header(&build(&m, "sm_90a"));
        assert!(pitched.contains("#define PLOW_PACKET_HAS_GLU_PITCHED 1\n"));
    }

    #[test]
    fn a_gated_op_the_object_arm_set_misses_is_refused() {
        let mut m = model();
        m.progs[1].insts.push(inst(DevOp::GluPitched, [0; 8]));
        assert_eq!(
            ungated_packet_ops(&m, &BTreeSet::new()),
            vec![DevOp::GluPitched]
        );
        let union: BTreeSet<Arm> = program_arms(&m)
            .iter()
            .flat_map(|p| p.arms.iter().cloned())
            .collect();
        assert!(ungated_packet_ops(&m, &union).is_empty());
        assert!(ungated_packet_ops(&model(), &BTreeSet::new()).is_empty());

        // Segmented: the GQ stream covers segment 0 only, so its arm set misses the GluPitched
        // instruction (a light-segment-only op) and the build refuses the packet.
        let mut m = model();
        let p = &mut m.progs[1];
        p.insts = vec![inst(DevOp::Gemv, [0; 8]), inst(DevOp::GluPitched, [0; 8])];
        let ent = |inst: u32, seg: u16| packet::dev::StreamEnt {
            inst,
            seg,
            ..Default::default()
        };
        p.stream = vec![ent(0, 0), ent(1, 1)];
        p.gq_stream = vec![ent(0, 0)];
        p.gq_seg_ofs = vec![0, 1, 1];
        assert!(std::panic::catch_unwind(|| build(&m, "sm_90a")).is_err());
    }

    /// The manifest must reflect the STREAM. An op nothing emitted must not
    /// appear just because the emitter could have emitted it.
    #[test]
    fn opcodes_come_from_the_stream() {
        let man = build(&model(), "sm_120a");
        let ops: Vec<&str> = man["opcodes"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|v| v.as_str())
            .collect();
        assert!(ops.contains(&"FlashDecodeFp8"));
        assert!(ops.contains(&"Gemv"));
        assert!(!ops.contains(&"FlashMlaDecode"));
    }

    #[test]
    fn devblob_input_scope_is_explicitly_text_only() {
        let man = build(&model(), "gfx950");
        assert_eq!(man["input_contract"]["kind"], "token_ids");
        assert_eq!(man["input_contract"]["modalities"], json!(["text"]));
        assert_eq!(man["input_contract"]["vision"], false);
    }

    #[test]
    fn expert_parallel_objects_and_geometry_come_from_packet_immediates() {
        let mut m = model();
        m.progs[0].insts.extend([
            inst(DevOp::MoeGroupGluPf, [3072, 3584, 896, 2, 0, 1, 8, 0]),
            inst(DevOp::MoeGroupDownPf, [3584, 3072, 896, 2, 0, 0, 8, 0]),
        ]);
        let man = build(&m, "gfx950");
        let ep = &man["objects"]["lean"]["moe_prefill_ep"];
        assert_eq!(ep["required"], true);
        assert_eq!(ep["boundaries"][0]["degree"], 8);
        assert_eq!(ep["boundaries"][0]["experts"], 896);
        assert_eq!(ep["boundaries"][0]["full_intermediate_width"], 3072);
        assert_eq!(ep["resource_contract"]["wavefront_size"], 64);
        assert_eq!(ep["resource_contract"]["private_segment_bytes"], 0);
        assert_eq!(
            ep["additional_resident_bytes_per_rank"],
            112u64 * 3 * (3584u64 * 3072 / 2 + 3584u64 * (3072 / 32))
        );
        assert_eq!(
            ep["capacity_ack_env"],
            "PLOW_MOE_PREFILL_EP_MAX_EXTRA_BYTES"
        );
        assert!(config_header(&man).contains("#define PLOW_PACKET_REQUIRES_MOE_PREFILL_EP 1"));

        let ordinary = build(&model(), "gfx950");
        assert_eq!(
            ordinary["objects"]["lean"]["moe_prefill_ep"]["required"],
            false
        );
        assert!(config_header(&ordinary).contains("#define PLOW_PACKET_REQUIRES_MOE_PREFILL_EP 0"));
    }

    #[test]
    fn speech_ops_select_the_speech_arms_without_moving_the_pairing_hash() {
        let mut sidecar = model();
        sidecar.progs = vec![prog(vec![
            inst(DevOp::LayerNormF32, [0; 8]),
            inst(DevOp::AttentionF32, [0; 8]),
            inst(DevOp::Gemv, [0; 8]),
        ])];
        let mask = speech_ops(&sidecar);
        assert_eq!(
            mask,
            1 << (DevOp::LayerNormF32 as u16 - 163) | 1 << (DevOp::AttentionF32 as u16 - 163)
        );
        let plain = build(&model(), "sm_90a");
        let mut man = plain.clone();
        man["speech_ops"] = mask.into();
        assert_eq!(pairing_hash(&man), pairing_hash(&plain));
        assert!(config_header(&man).contains(&format!(
            "#ifndef PLOW_SPEECH_OPS\n#define PLOW_SPEECH_OPS 0x{mask:x}ull\n#endif\n"
        )));
        assert!(!config_header(&plain).contains("PLOW_SPEECH_OPS"));
    }

    #[test]
    fn speech_conv_posts_select_epilogues_without_moving_the_pairing_hash() {
        let conv = |op, post: u32, flags: u32| {
            let mut i = inst(op, [0; 8]);
            i.j = [u32::MAX, flags | (post << 8)];
            assert_eq!(i.pack().fj[2], i.j[1]);
            assert_eq!((i.pack().fj[2] >> 8) & 15, post);
            i
        };
        let mut sidecar = model();
        assert_eq!(speech_conv_posts(&sidecar), 0);
        for (op, post, flags, expected) in [
            (DevOp::Conv1dF32, 9, 0, 0),
            (DevOp::Conv1dF32, 9, 1 << 13, 0),
            (DevOp::Conv1dF32, 9, 1 << 14, 1 << 9),
            (DevOp::Conv1dF32, 11, 1 << 17, 1 << 11),
            (DevOp::Conv1dF32, 12, 1 << 17, 1 << 12),
            (
                DevOp::Conv1dF32,
                12,
                (1 << 17) | (1 << 2),
                1 << 12 | 1 << 19,
            ),
            (DevOp::ConvTranspose1dF32, 0, 0, 0),
            (DevOp::ConvTranspose1dF32, 0, 1 << 14, 0),
            (DevOp::ConvTranspose1dF32, 0, 1 << 17, 0),
            (DevOp::ConvTranspose1dF32, 0, 1 << 18, 0),
            (DevOp::ConvTranspose1dF32, 0, 3 << 17, 1),
            (DevOp::ConvTranspose1dF32, 11, 3 << 17, 0),
            (DevOp::UnaryF32, 5, (1 << 14) | (1 << 17), 0),
        ] {
            sidecar.progs = vec![prog(vec![conv(op, post, flags)])];
            assert_eq!(speech_conv_posts(&sidecar), expected);
        }
        sidecar.progs = vec![
            prog(vec![
                conv(DevOp::Conv1dF32, 9, 1 << 14),
                conv(DevOp::Conv1dF32, 9, 1 << 17),
                conv(DevOp::Conv1dF32, 11, 1 << 17),
                conv(DevOp::Conv1dF32, 15, 0),
            ]),
            prog(vec![
                conv(DevOp::ConvTranspose1dF32, 0, 3 << 17),
                conv(DevOp::ConvTranspose1dF32, 15, 3 << 17),
            ]),
        ];
        let mask = speech_conv_posts(&sidecar);
        assert_eq!(mask, 1 | 1 << 9 | 1 << 11);
        let plain = build(&model(), "sm_90a");
        let mut man = plain.clone();
        man["speech_conv_posts"] = mask.into();
        assert_eq!(pairing_hash(&man), pairing_hash(&plain));
        assert!(config_header(&man).contains(&format!(
            "#ifndef PLOW_SPEECH_CONV_POSTS\n#define PLOW_SPEECH_CONV_POSTS 0x{mask:x}ull\n#endif\n"
        )));
        assert!(!config_header(&plain).contains("PLOW_SPEECH_CONV_POSTS"));
        man["speech_conv_posts"] = 0.into();
        assert!(config_header(&man).contains("#define PLOW_SPEECH_CONV_POSTS 0x0ull\n"));
    }

    #[test]
    fn speech_conv_wide_padded_and_sample_radix_reach_the_header_only_when_known() {
        let conv = |flags: u32| {
            let mut i = inst(DevOp::Conv1dF32, [0; 8]);
            i.j = [u32::MAX, flags];
            i
        };
        let mut sidecar = model();
        for (flags, padded) in [
            (0, false),
            (1 << 14, false),
            (1, false),
            ((1 << 14) | 1, true),
            ((1 << 14) | 2, true),
        ] {
            sidecar.progs = vec![prog(vec![conv(flags)])];
            assert_eq!(speech_conv_wide_padded(&sidecar), padded);
        }
        let plain = build(&model(), "sm_90a");
        assert!(!config_header(&plain).contains("PLOW_SPEECH_CONV_WIDE_PADDED"));
        assert!(!config_header(&plain).contains("PLOW_NV_SAMPLE_RADIX"));
        assert!(!config_header(&plain).contains("PLOW_NV_DEPTH_STAGE"));
        for (key, define) in [
            ("speech_conv_wide_padded", "PLOW_SPEECH_CONV_WIDE_PADDED"),
            ("sample_radix", "PLOW_NV_SAMPLE_RADIX"),
            ("depth_stage", "PLOW_NV_DEPTH_STAGE"),
        ] {
            for on in [false, true] {
                let mut man = plain.clone();
                man[key] = on.into();
                assert_eq!(pairing_hash(&man), pairing_hash(&plain));
                assert!(config_header(&man).contains(&format!(
                    "#ifndef {define}\n#define {define} {}\n#endif\n",
                    u8::from(on)
                )));
            }
        }
    }

    /// The opt-in lean MoE body variants are object requests carried by the config header;
    /// the default manifest carries neither key nor macro, so its pairing hash is unchanged.
    #[test]
    fn moe_body_variants_are_opt_in_object_requests() {
        let _guard = held_env();
        let ordinary = build(&model(), "gfx950");
        assert!(ordinary["objects"]["lean"].get("moe_stage1_body").is_none());
        assert!(ordinary["objects"]["lean"].get("moe_stage2_body").is_none());
        assert!(!config_header(&ordinary).contains("PLOW_OBJECT_MOE_STAGE"));
        let _scope = crate::test_env::EnvScope::set(&[
            ("PLOW_MOE_STAGE1_BODY", "1"),
            ("PLOW_MOE_STAGE2_BODY", "1"),
        ]);
        let man = build(&model(), "gfx950");
        assert_eq!(man["objects"]["lean"]["moe_stage1_body"]["required"], true);
        assert_eq!(man["objects"]["lean"]["moe_stage2_body"]["required"], true);
        let header = config_header(&man);
        assert!(header.contains("#define PLOW_OBJECT_MOE_STAGE1_BODY 1\n"));
        assert!(header.contains("#define PLOW_OBJECT_MOE_STAGE2_BODY 1\n"));
        assert_ne!(man["pairing"]["hash"], ordinary["pairing"]["hash"]);
    }

    /// L4: a decode XReduce with `i7 != 0` (the folded latent combine) is a build axis of the
    /// tagged decode object; the ordinary model must not carry it.
    #[test]
    fn xr_combine_fold_is_a_decode_object_requirement() {
        let mut m = model();
        m.progs[1]
            .insts
            .push(inst(DevOp::XReduce, [3584, 8, 0, 5, 0, 0, 0, 16]));
        let man = build(&m, "gfx950");
        assert_eq!(man["features"]["xr_combine_fold"], true);
        let req: Vec<&str> = man["backends"]["gfx950"]["requires"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(Value::as_str)
            .collect();
        assert!(req.contains(&"PLOW_XR_COMBINE_FOLD=1"), "{req:?}");
        let hdr = config_header(&man);
        assert!(hdr.contains("#define PLOW_PACKET_REQUIRES_XR_COMBINE_FOLD 1\n#ifndef PLOW_XR_COMBINE_FOLD\n#define PLOW_XR_COMBINE_FOLD 1\n#endif\n"));

        let ordinary = build(&model(), "gfx950");
        assert_eq!(ordinary["features"]["xr_combine_fold"], false);
        let req: Vec<&str> = ordinary["backends"]["gfx950"]["requires"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(Value::as_str)
            .collect();
        assert!(!req.contains(&"PLOW_XR_COMBINE_FOLD=1"));
        assert!(config_header(&ordinary).contains("#define PLOW_PACKET_REQUIRES_XR_COMBINE_FOLD 0\n#ifndef PLOW_XR_COMBINE_FOLD\n#define PLOW_XR_COMBINE_FOLD 0\n#endif\n"));
    }

    /// L3: a `KdaStateStepG` with flags bit 2 (the folded f_b GEMV) is a build axis of the
    /// decode object; the ordinary model must not carry it.
    #[test]
    fn kda_fb_fold_is_a_decode_object_requirement() {
        let mut m = model();
        m.progs[1]
            .insts
            .push(inst(DevOp::KdaStateStepG, [1, 12, 128, 16, 5, 0, 1, 0]));
        let man = build(&m, "gfx950");
        assert_eq!(man["features"]["kda_fb_fold"], true);
        let req: Vec<&str> = man["backends"]["gfx950"]["requires"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(Value::as_str)
            .collect();
        assert!(req.contains(&"PLOW_KDA_FB_FOLD=1"), "{req:?}");
        assert!(config_header(&man).contains("#define PLOW_PACKET_REQUIRES_KDA_FB_FOLD 1\n#ifndef PLOW_KDA_FB_FOLD\n#define PLOW_KDA_FB_FOLD 1\n#endif\n"));

        let mut plain = model();
        plain.progs[1]
            .insts
            .push(inst(DevOp::KdaStateStepG, [1, 12, 128, 16, 1, 0, 1, 0]));
        let man = build(&plain, "gfx950");
        assert_eq!(man["features"]["kda_fb_fold"], false);
        let req: Vec<&str> = man["backends"]["gfx950"]["requires"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(Value::as_str)
            .collect();
        assert!(!req.contains(&"PLOW_KDA_FB_FOLD=1"));
        assert!(config_header(&man).contains("#define PLOW_PACKET_REQUIRES_KDA_FB_FOLD 0\n#ifndef PLOW_KDA_FB_FOLD\n#define PLOW_KDA_FB_FOLD 0\n#endif\n"));
    }

    #[test]
    fn kda_decode_fused_arm_is_a_decode_object_requirement() {
        let mut m = model();
        m.progs[1]
            .insts
            .push(inst(DevOp::KdaStateStepG, [1, 12, 128, 8, 9, 0, 1, 0]));
        let man = build(&m, "gfx950");
        assert_eq!(man["features"]["kda_decode_fused_arm"], true);
        assert_eq!(man["features"]["kda_fb_fold"], false);
        let req: Vec<&str> = man["backends"]["gfx950"]["requires"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(Value::as_str)
            .collect();
        assert!(req.contains(&"PLOW_KDA_DECODE_FUSED_ARM=1"), "{req:?}");
        assert!(!req.contains(&"PLOW_KDA_FB_FOLD=1"));
        let h = config_header(&man);
        assert!(h.contains("#define PLOW_PACKET_REQUIRES_KDA_DECODE_FUSED_ARM 1\n#ifndef PLOW_KDA_DECODE_FUSED_ARM\n#define PLOW_KDA_DECODE_FUSED_ARM 1\n#endif\n"));
        // L8 is packet-inert and defaults off in the header unless the emit asked for it.
        assert_eq!(man["features"]["gemv_prefetch"], false);
        assert!(h.contains("#ifndef PLOW_GEMV_PREFETCH\n#define PLOW_GEMV_PREFETCH 0\n#endif\n"));

        let mut both = model();
        both.progs[1]
            .insts
            .push(inst(DevOp::KdaStateStepG, [1, 12, 128, 8, 13, 0, 1, 0]));
        let man = build(&both, "gfx950");
        assert_eq!(man["features"]["kda_decode_fused_arm"], true);
        assert_eq!(man["features"]["kda_fb_fold"], true);

        let plain = model();
        let man = build(&plain, "gfx950");
        assert_eq!(man["features"]["kda_decode_fused_arm"], false);
        assert!(config_header(&man).contains("#define PLOW_PACKET_REQUIRES_KDA_DECODE_FUSED_ARM 0\n#ifndef PLOW_KDA_DECODE_FUSED_ARM\n#define PLOW_KDA_DECODE_FUSED_ARM 0\n#endif\n"));
    }

    /// One opcode, two bodies: hd is an instruction field, so hd256 and hd512
    /// must be SEPARATE arms or a specialised object drops one of them.
    #[test]
    fn flash_arms_split_by_head_dim() {
        let man = build(&model(), "sm_120a");
        let union: Vec<&str> = man["union"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|v| v.as_str())
            .collect();
        assert!(union.contains(&"FlashDecode/hd256"));
        assert!(union.contains(&"FlashDecodeFp8/hd512"));
    }

    /// `GV_MM_MAX = next_pow2(decode_batch)` — the −19.4% bug. B=8 must not
    /// produce 16.
    #[test]
    fn gv_mm_max_follows_decode_batch() {
        let man = build(&model(), "sm_120a");
        assert_eq!(man["shapes"]["decode_batch"], 8);
        assert_eq!(man["tuning"]["gv_mm_max"], 8);
        assert_eq!(next_pow2(1), 1);
        assert_eq!(next_pow2(5), 8);
        assert_eq!(next_pow2(16), 16);
    }

    /// `GF_FULL = gqa` only when the full layers have one KV head — the 1.48x.
    #[test]
    fn gf_full_follows_gqa_when_one_kv_head() {
        let man = build(&model(), "sm_120a");
        assert_eq!(man["shapes"]["gqa"], 8);
        assert_eq!(man["tuning"]["gf_full"], 8);
    }

    /// Full layers with >1 KV head: the rule does not apply and must stay silent
    /// rather than guess.
    #[test]
    fn gf_full_absent_when_kv_heads_gt_one() {
        let dec = prog(vec![inst(DevOp::FlashDecode, [8, 8, 2, 0, 0, 0, 512, 0])]);
        let m = Model {
            n_cu: 170,
            target: 0,
            tensors: vec![],
            progs: vec![dec],
            kv_row_insts: vec![],
            prog_t: vec![8],
            gen: vec![],
        };
        assert!(build(&m, "sm_120a")["tuning"].get("gf_full").is_none());
    }

    /// Explicit PLOW_ATTENTION_DECODE_BALANCE_GF on multi-KV-head hd512 models
    /// (e.g. Gemma-4-26B kvh=2 gqa=8, Gemma-4-31B kvh=4 gqa=8) propagates gf_full
    /// without auto-enabling opt-in PLOW_NV_FA_TC16.
    #[test]
    fn gf_full_explicit_propagates_multi_kv_head_and_keeps_tc16_opt_in() {
        let _guard = held_env();
        let _scope = crate::test_env::EnvScope::set(&[("PLOW_ATTENTION_DECODE_BALANCE_GF", "8")]);
        let dec = prog(vec![inst(
            DevOp::FlashDecodeFp8,
            [8, 16, 2, 0, 0, 0, 512, 0],
        )]);
        let m = Model {
            n_cu: 132,
            target: 0,
            tensors: vec![],
            progs: vec![dec],
            kv_row_insts: vec![],
            prog_t: vec![8],
            gen: vec![],
        };
        let man = build(&m, "sm_90a");
        assert_eq!(man["tuning"]["gf_full"], 8);
        let h = config_header(&man);
        assert!(h.contains("#define PLOW_NV_FA_GF_FULL 8"));
        assert!(!h.contains("#define PLOW_NV_FA_TC16 1"));
    }

    /// PLACEMENT MUST BE VISIBLE IN THE ARTIFACT. A placed and an unplaced emit of the same
    /// model were otherwise byte-identical here, which is how a whole document of Gemma-4-31B
    /// numbers came to be taken with `PLOW_GATE_HIER` inert and nothing disagreeing.
    #[test]
    fn l2_placement_is_recorded_per_phase() {
        let unplaced = build(&model(), "gfx942")["l2_placement"].clone();
        assert_eq!(unplaced["domains"], 0);
        assert_eq!(unplaced["decode"], false);
        assert_eq!(unplaced["prefill"], false);
        assert_eq!(unplaced["requires_object_define"], "PLOW_L2_PLACE_DISPATCH");

        // The shipping gfx942 shape: decode placed, prefill not.
        let mut m = model();
        m.progs[1].l2_domains = 8;
        let dec_only = build(&m, "gfx942")["l2_placement"].clone();
        assert_eq!(dec_only["domains"], 8);
        assert_eq!(dec_only["decode"], true);
        assert_eq!(dec_only["prefill"], false);

        m.progs[0].l2_domains = 8;
        assert_eq!(build(&m, "gfx942")["l2_placement"]["prefill"], true);

        let mut m = model();
        m.progs.insert(
            1,
            prog(vec![inst(
                DevOp::FlashDecodeFp8,
                [8, 8, 1, 0, 0, 0, 512, 0],
            )]),
        );
        m.prog_t = vec![1024, packet::devbuild::dense_exact_program_t(8), 8];
        m.progs[1].l2_domains = 8;
        m.progs[2].l2_domains = 8;
        let twin = build(&m, "gfx942")["l2_placement"].clone();
        assert_eq!(twin["decode"], true);
        assert_eq!(
            twin["prefill"], false,
            "a placed dense-exact twin is decode-side"
        );
    }

    /// Per-program arm sets, keyed on (kind, bucket|batch, segment).
    #[test]
    fn programs_are_listed_per_bucket() {
        let man = build(&model(), "sm_120a");
        let p = man["programs"].as_array().unwrap();
        assert_eq!(p.len(), 2);
        assert_eq!(p[0]["kind"], "prefill");
        assert_eq!(p[0]["bucket"], 1024);
        assert_eq!(p[1]["kind"], "decode");
        assert_eq!(p[1]["batch"], 8);
        assert!(p[0]["segment"].is_null());
    }

    #[test]
    fn packed_prefill_topology_gets_a_dedicated_object_contract() {
        let mut m = model();
        m.progs.insert(
            1,
            prog(vec![
                inst(DevOp::FlashPrefill, [0, 0, 8, 4, 0, 0, 256, 0]),
                inst(DevOp::Gemm, [0; 8]),
            ]),
        );
        m.prog_t
            .insert(1, packet::devbuild::packed_prefill_program_t(1024));

        let man = build(&m, "sm_90a");
        let object = &man["objects"]["packed_prefill"];
        assert_eq!(object["required"], true);
        assert_eq!(object["topology"], "packed");
        assert_eq!(
            object["capability"]["symbol"],
            plow_asset::packed_prefill::CAPABILITY
        );
        assert_eq!(
            object["capability"]["value"],
            plow_asset::packed_prefill::CAPABILITY_VALUE
        );
        assert_eq!(man["programs"][1]["topology"], "packed");
        assert!(config_header(&man).contains("#define PLOW_PACKET_HAS_PACKED_PREFILL_TOPOLOGY 1\n"));

        let ordinary = build(&model(), "sm_90a");
        assert_eq!(ordinary["objects"]["packed_prefill"]["required"], false);
        assert!(config_header(&ordinary)
            .contains("#define PLOW_PACKET_HAS_PACKED_PREFILL_TOPOLOGY 0\n"));

        let section = packet::devbuild::SectionData {
            kind: packet::devbuild::SECT_METADATA,
            name: plow_asset::packed_prefill::SECTION.into(),
            data: br#"{"version":1,"slot":0,"request":1,"maps":[],"programs":[]}"#.to_vec(),
        };
        let dense = build_for_packet(
            &model(),
            "sm_90a",
            &crate::LeanReport::skipped("test: gate not run"),
            &[section],
        );
        assert_eq!(dense["objects"]["packed_prefill"]["required"], true);
        assert_eq!(
            dense["objects"]["packed_prefill"]["arms"],
            dense["objects"]["ordinary"]["prefill"]["arms"]
        );
    }

    #[test]
    fn row_decode_has_an_independent_object_inventory() {
        let mut m = model();
        m.progs.insert(
            1,
            prog(vec![inst(DevOp::FlashMerge, [8, 8, 1, 128, 0, 0, 0, 0])]),
        );
        m.prog_t
            .insert(1, packet::devbuild::row_decode_program_t(8));
        let manifest = build(&m, "sm_90a");
        assert_eq!(manifest["programs"][1]["kind"], "row_decode");
        assert!(manifest["objects"]["ordinary"]["row_decode"]["arms"]
            .as_array()
            .unwrap()
            .contains(&json!("FlashMerge/hd128")));
        assert!(!manifest["objects"]["ordinary"]["decode"]["arms"]
            .as_array()
            .unwrap()
            .contains(&json!("FlashMerge/hd128")));
        let header = config_header(&manifest);
        assert!(header.contains("#if PLOW_NV_TOKEN_BATCH_BF16\n#define PLOW_HAS_FLASH_MERGE 1\n"));
        assert!(!config_header(&build(&model(), "sm_90a")).contains("PLOW_NV_TOKEN_BATCH_BF16"));
    }

    /// cuBLASLt-routed decode rungs ask the object build for the routed decode object, and the
    /// request is part of the pairing.
    #[test]
    fn routed_decode_object_follows_the_decode_lt_roles() {
        let lean = crate::LeanReport::skipped("test: gate not run");
        let roles = |role: u8| packet::devbuild::SectionData {
            kind: packet::devbuild::SECT_METADATA,
            name: plow_asset::segment_roles::SECTION.into(),
            data: format!(
                r#"{{"version":1,"objects":{{}},"programs":[{{"index":0,"roles":[0,{role},0]}}]}}"#
            )
            .into_bytes(),
        };
        let plain = build_for_packet(&model(), "sm_90a", &lean, &[]);
        assert!(plain["objects"].get("routed_decode").is_none());
        let prefill = build_for_packet(
            &model(),
            "sm_90a",
            &lean,
            &[roles(plow_asset::segment_roles::MOE_PREFILL_CUBLASLT)],
        );
        assert!(prefill["objects"].get("routed_decode").is_none());
        let routed = build_for_packet(
            &model(),
            "sm_90a",
            &lean,
            &[roles(plow_asset::segment_roles::MOE_DECODE_CUBLASLT)],
        );
        assert_eq!(routed["objects"]["routed_decode"]["required"], true);
        assert_ne!(routed["pairing"]["hash"], plain["pairing"]["hash"]);
        assert_eq!(
            routed["pairing"]["hash"],
            json!(format!("0x{:016x}", pairing_hash(&routed)))
        );
    }

    /// `segment_resource` rides beside `dispatch_audit`, and — being a pure function of the
    /// emitted `Model` — is byte-identical across two builds of one blob. That stability is
    /// what makes a diff of this section mean something.
    #[test]
    fn segment_resource_section_is_present_and_stable() {
        let man = build(&model(), "sm_90a");
        let section = &man["segment_resource"];
        assert!(section["segments"].is_array(), "{section}");
        assert!(section["findings"].is_array(), "{section}");
        assert_eq!(*section, build(&model(), "sm_90a")["segment_resource"]);
    }

    /// The nvcc rendering is a BACKEND of the neutral facts, and `requires` is
    /// the correctness half.
    #[test]
    fn nvcc_backend_renders_required_flags() {
        let man = build(&model(), "sm_120a");
        let req: Vec<&str> = man["backends"]["nvcc"]["requires"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|v| v.as_str())
            .collect();
        assert!(req.contains(&"PLOW_FP8_KV=1"));
        assert!(req.contains(&"PLOW_NV_PREFILL=1"));
        assert!(!req.contains(&"PLOW_NV_PF_GEMV_HEAD=1"));
        assert!(!req.contains(&"PLOW_NV_W8A8=1"));
        let rec: Vec<&str> = man["backends"]["nvcc"]["recommends"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|v| v.as_str())
            .collect();
        assert!(rec.contains(&"GV_MM_MAX=8"));
        assert!(rec.contains(&"PLOW_NV_FA_GF_FULL=8"));
    }

    #[test]
    fn nvcc_prefill_gemv_requirement_follows_program_phase() {
        let mut m = model();
        m.progs[0].insts.push(inst(DevOp::Gemv, [0; 8]));
        let man = build(&m, "sm_120a");
        let req = man["backends"]["nvcc"]["requires"].as_array().unwrap();
        assert!(req.iter().any(|v| v == "PLOW_NV_PF_GEMV_HEAD=1"));
        let header = config_header(&man);
        assert!(header.contains(
            "#define PLOW_PACKET_REQUIRES_PF_GEMV_HEAD 1\n#ifndef PLOW_NV_PF_GEMV_HEAD\n#define PLOW_NV_PF_GEMV_HEAD 1\n#endif\n"
        ));

        let ordinary = config_header(&build(&model(), "sm_120a"));
        assert!(ordinary.contains(
            "#define PLOW_PACKET_REQUIRES_PF_GEMV_HEAD 0\n#ifndef PLOW_NV_PF_GEMV_HEAD\n#define PLOW_NV_PF_GEMV_HEAD 0\n#endif\n"
        ));
    }

    /// The pairing hash must move when the compiled arm set moves, and must NOT
    /// move for a cosmetic manifest change.
    #[test]
    fn pairing_hash_tracks_the_compiled_set() {
        let a = build(&model(), "sm_120a");
        let mut b = a.clone();
        assert_eq!(pairing_hash(&a), pairing_hash(&b));
        b["analysis"] = json!("something else entirely");
        assert_eq!(pairing_hash(&a), pairing_hash(&b));
        b["union"] = json!(["Gemv"]);
        assert_ne!(pairing_hash(&a), pairing_hash(&b));
        let mut c = a.clone();
        c["speech_split_a"] = json!(false);
        assert_eq!(pairing_hash(&a), pairing_hash(&c));
        c["speech_split_a"] = json!(true);
        assert_ne!(pairing_hash(&a), pairing_hash(&c));
        let mut d = a.clone();
        d["speech_conv_bf16"] = json!(true);
        assert_ne!(pairing_hash(&a), pairing_hash(&d));
        // Like the op mask, the conv arm mask is checked by the loader, not paired.
        let mut e = a.clone();
        e["speech_conv_arms"] = json!(0x18e);
        assert_eq!(pairing_hash(&a), pairing_hash(&e));
    }

    #[test]
    fn residual_f32_requirement_preserves_default_pairing() {
        for arch in ["gfx1201", "gfx942", "gfx950"] {
            let mut m = model();
            let mut norm = inst(DevOp::RmsNorm, [0; 8]);
            norm.i[7] = 8194;
            m.progs[0].insts.push(norm);
            let plain = build(&m, arch);
            assert!(plain["objects"].get("residual_f32").is_none());
            assert!(!config_header(&plain).contains("PLOW_PACKET_REQUIRES_RESIDUAL_F32"));
            m.progs[0].insts.last_mut().unwrap().i[6] = packet::dev::RESIDUAL_F32_FLAG;
            let required = build(&m, arch);
            assert_eq!(required["objects"]["residual_f32"]["required"], true);
            assert_ne!(pairing_hash(&plain), pairing_hash(&required));
            assert!(
                config_header(&required).contains("#define PLOW_PACKET_REQUIRES_RESIDUAL_F32 1\n")
            );
        }
    }

    #[test]
    fn tp_partial_f32_requirement_preserves_default_pairing() {
        let mut m = model();
        m.progs[0].insts.push(inst(DevOp::XReduce, [0; 8]));
        let plain = build(&m, "gfx1201");
        assert!(plain["objects"].get("xr_partial_f32").is_none());
        m.progs[0].insts.last_mut().unwrap().f[0] =
            f32::from_bits(packet::dev::XREDUCE_PARTIAL_F32_MARK);
        let required = build(&m, "gfx1201");
        assert_eq!(required["objects"]["xr_partial_f32"]["required"], true);
        assert_ne!(pairing_hash(&plain), pairing_hash(&required));
        assert!(
            config_header(&required).contains("#define PLOW_PACKET_REQUIRES_XR_PARTIAL_F32 1\n")
        );
    }

    /// A packet whose object requirements changed must not keep its stamp: a same-recipe
    /// re-emit that added PLOW_DSA_DECODE_BATCH=1 to `requires` once kept the old hash, so
    /// objects built without it paired and loaded silently.
    #[test]
    fn pairing_hash_tracks_backend_requires_but_not_recommends() {
        let a = build(&model(), "gfx950");
        let arch = a["backends"]
            .as_object()
            .and_then(|b| b.iter().find(|(_, v)| v["requires"].is_array()))
            .map(|(k, _)| k.clone())
            .expect("a backend with a requires list");
        let mut req = a.clone();
        req["backends"][&arch]["requires"]
            .as_array_mut()
            .unwrap()
            .push(json!("PLOW_TEST_EXTRA=1"));
        assert_ne!(pairing_hash(&a), pairing_hash(&req));
        let mut rec = a.clone();
        rec["backends"][&arch]["recommends"] = json!(["PLOW_TEST_ADVISORY=1"]);
        assert_eq!(pairing_hash(&a), pairing_hash(&rec));
    }

    /// The four axes must be readable WITHOUT reconstructing them from the feature booleans —
    /// that reconstruction is a judgement, and it was being made separately in every consumer.
    #[test]
    fn precision_axes_are_a_lookup_not_a_judgement() {
        let man = build(&model(), "gfx950");
        let p = &man["precision"];
        // The fixture is bf16 weights, bf16 activations, fp8 KV (FlashDecodeFp8), no experts.
        assert_eq!(p["weight_enc"], "bf16");
        assert_eq!(p["act_enc"], "bf16", "no QuantFp8 => wide activations");
        assert_eq!(
            p["kv_enc"], "fp8",
            "the KV axis is INDEPENDENT of the weight axis"
        );
        assert_eq!(p["expert_enc"], "none");
    }

    /// The activation axis is `QuantFp8`'s presence — the op that IS the activation quant — and
    /// not an inference from the weight flag. That distinction is the whole point: the axis had no
    /// flag and was decided by phase, which is how a w8a16 packet reached a w8a8-only object.
    #[test]
    fn activation_axis_follows_quant_fp8_not_the_weight_flag() {
        let w8a16 = prog(vec![inst(DevOp::GemmFp8, [0; 8])]);
        let m = Model {
            n_cu: 256,
            target: 0,
            tensors: vec![],
            progs: vec![w8a16],
            kv_row_insts: vec![],
            prog_t: vec![128],
            gen: vec![],
        };
        let man = build(&m, "gfx950");
        assert_eq!(man["precision"]["weight_enc"], "fp8");
        assert_eq!(
            man["precision"]["act_enc"], "bf16",
            "fp8 weights, bf16 activations = w8a16"
        );

        let w8a8 = prog(vec![
            inst(DevOp::QuantFp8, [0; 8]),
            inst(DevOp::GemmFp8, [0; 8]),
        ]);
        let m2 = Model {
            n_cu: 256,
            target: 0,
            tensors: vec![],
            progs: vec![w8a8],
            kv_row_insts: vec![],
            prog_t: vec![128],
            gen: vec![],
        };
        let man2 = build(&m2, "gfx950");
        assert_eq!(man2["precision"]["act_enc"], "fp8");
        assert_eq!(man2["features"]["w8a8"], true);
    }

    #[test]
    fn block128_projection_does_not_claim_whole_packet_w8a8() {
        let m = Model {
            n_cu: 256,
            target: 0,
            tensors: vec![],
            progs: vec![prog(vec![
                inst(DevOp::QuantFp8Block128, [0; 8]),
                inst(DevOp::GemmFp8Block128, [0; 8]),
            ])],
            kv_row_insts: vec![],
            prog_t: vec![16],
            gen: vec![],
        };
        let man = build(&m, "gfx950");
        assert_eq!(man["precision"]["weight_enc"], "fp8");
        assert_eq!(man["precision"]["act_enc"], "mixed");
        assert_eq!(man["features"]["w8a8"], false);
        assert_eq!(man["features"]["w8a8_block128"], true);
        assert!(man["backends"]["gfx950"]["requires"]
            .as_array()
            .unwrap()
            .iter()
            .any(|v| v == "PLOW_FP8=1"));
    }

    /// The gfx950 backend renders the defines a covering object must carry. On AMD a missing arm
    /// does not trap — it writes nothing — so `requires` is the correctness half in a stronger
    /// sense than on NVIDIA.
    #[test]
    fn gfx950_backend_renders_the_axis_defines() {
        let man = build(&model(), "gfx950");
        let req: Vec<&str> = man["backends"]["gfx950"]["requires"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|v| v.as_str())
            .collect();
        assert!(
            req.contains(&"PLOW_BUCKET_DECODE=0"),
            "the packet has a prefill bucket"
        );
        assert!(req.contains(&"PLOW_FP8_KV=1"));
        assert!(
            !req.contains(&"PLOW_FP8=1"),
            "bf16 weights must not ask for the fp8 object"
        );
        assert!(
            !req.contains(&"PLOW_MLA_PREFILL=1"),
            "no MLA ops in this packet"
        );
        assert!(
            !req.contains(&"PLOW_K3=1"),
            "no K3 block ops in this packet either"
        );
        // nvcc is still rendered — adding a backend must not remove one.
        assert!(man["backends"]["nvcc"]["requires"].is_array());
    }

    /// A `QuantFp8` carrying `t[3]` must ask for `PLOW_T11_GLUQUANT=1`, and a plain one must not.
    ///
    /// THE REGRESSION THIS PINS. The GLU-quant fold puts the GLU producer in the quant packet
    /// (t3=gate, t4=up, i2=act) and DELETES the `Glu` packet that used to compute `fu`. The AMD
    /// dispatch ignored t3/t4 for its whole life, so the packet quantized an `fu` nothing had
    /// written: no fault, no NaN, just a garbage FFN output, a wrong KV cache, and fluent wrong
    /// tokens. `gfx950_coverage_tests::dispatched_list_matches_the_amd_interpreter` could not see
    /// it — the OPCODE was dispatched, only its operands were dropped — which is why the pairing
    /// is stated here, at the field, and refused by `PREFILL_ARM_MARKERS` at load.
    #[test]
    fn a_folded_quant_packet_requires_the_glu_arm() {
        let req = |t3: u32| -> Vec<String> {
            let mut q = inst(DevOp::QuantFp8, [0; 8]);
            q.t = [0, 1, 2, t3, 4, 0, 0, 0];
            let m = Model {
                n_cu: 256,
                target: 0,
                tensors: vec![],
                progs: vec![prog(vec![q, inst(DevOp::GemmFp8, [0; 8])])],
                kv_row_insts: vec![],
                prog_t: vec![128],
                gen: vec![],
            };
            build(&m, "gfx942")["backends"]["gfx942"]["requires"]
                .as_array()
                .unwrap()
                .iter()
                .filter_map(|v| v.as_str().map(str::to_string))
                .collect()
        };
        assert!(req(3).contains(&"PLOW_T11_GLUQUANT=1".to_string()));
        assert!(!req(packet::TENSOR_NONE).contains(&"PLOW_T11_GLUQUANT=1".to_string()));
    }

    /// A packet carrying Kimi-K3's BLOCK ops must ask for `PLOW_K3=1`.
    ///
    /// It is a MODEL axis, not a prefill or precision one, and it is the arm flag whose absence is
    /// most completely silent. `AttnRes` (104) replaces the residual ADD twice in every layer,
    /// `SituGlu` (105) is the activation on every GLU, `MlaOutGate` (106) gates 24 of 93 layers and
    /// the KDA recurrence (99-103) is the other 69 mixers. An object built without the flag has no
    /// `case` for any of them, and this interpreter's dispatch `default:` does not trap — it writes
    /// NOTHING. The packet runs, the buffers keep what they held, and a model missing most of
    /// itself returns fluent output.
    ///
    /// Any ordinary K3 opcode is enough to require the family include; the generated per-object
    /// presence macros then prune individual bodies. A `K3_NLAYERS=3` truncation emits no MLA layer and
    /// therefore no `MlaOutGate`; a decode-only blob emits no prefill op at all. Both still need
    /// the flag.
    #[test]
    fn a_k3_packet_requires_the_k3_arms() {
        let gfx = |ops: &[DevOp]| -> Vec<String> {
            let p = prog(ops.iter().map(|&o| inst(o, [0; 8])).collect());
            let m = Model {
                n_cu: 256,
                target: 0,
                tensors: vec![],
                progs: vec![p],
                kv_row_insts: vec![],
                prog_t: vec![1],
                gen: vec![],
            };
            build(&m, "gfx950")["backends"]["gfx950"]["requires"]
                .as_array()
                .unwrap()
                .iter()
                .filter_map(|v| v.as_str().map(str::to_string))
                .collect()
        };
        for op in [
            DevOp::AttnRes,
            DevOp::SituGlu,
            DevOp::MlaOutGate,
            DevOp::KdaStateStep,
            DevOp::KdaStateStepG,
            DevOp::KdaConv,
            DevOp::KdaConv3,
            DevOp::KdaGatedNorm,
            DevOp::KdaChunkPrepare,
            DevOp::KdaChunkIntra,
            DevOp::KdaChunkWu,
            DevOp::KdaChunkCarry,
        ] {
            assert!(
                gfx(&[op]).iter().any(|r| r == "PLOW_K3=1"),
                "{op:?} alone must still require the K3 object"
            );
        }
        // And it does not leak onto a packet that has none of them.
        assert!(!gfx(&[DevOp::Gemv, DevOp::RmsNorm])
            .iter()
            .any(|r| r == "PLOW_K3=1"));

        let chunk_req = gfx(&[DevOp::KdaChunkCarry]);
        assert!(chunk_req.iter().any(|r| r == "PLOW_KDA_CHUNK=1"));
        assert!(!gfx(&[DevOp::KdaStateStepG])
            .iter()
            .any(|r| r == "PLOW_KDA_CHUNK=1"));

        let qpre_req = |enabled: bool| -> Vec<String> {
            let mut carry = inst(DevOp::KdaChunkCarry, [0; 8]);
            carry.i[4] = u32::from(enabled);
            let m = Model {
                n_cu: 256,
                target: 0,
                tensors: vec![],
                progs: vec![prog(vec![carry])],
                kv_row_insts: vec![],
                prog_t: vec![8192],
                gen: vec![],
            };
            build(&m, "gfx950")["backends"]["gfx950"]["requires"]
                .as_array()
                .unwrap()
                .iter()
                .filter_map(|v| v.as_str().map(str::to_string))
                .collect()
        };
        assert!(qpre_req(true).iter().any(|r| r == "PLOW_KDA_CHUNK_QPRE=1"));
        assert!(!qpre_req(false).iter().any(|r| r == "PLOW_KDA_CHUNK_QPRE=1"));
    }

    #[test]
    fn sparse_fp8_requires_object_support_and_prefill_routing() {
        for op in [DevOp::FlashMlaDecodeFp8, DevOp::FlashMlaPrefillFp8] {
            for handle in [0, 1, 65535] {
                let mut d = inst(op, [0; 8]);
                d.j[0] = handle;
                let m = Model {
                    n_cu: 256,
                    target: 0,
                    tensors: vec![],
                    progs: vec![prog(vec![d])],
                    kv_row_insts: vec![],
                    prog_t: vec![if op == DevOp::FlashMlaPrefillFp8 {
                        8192
                    } else {
                        1
                    }],
                    gen: vec![],
                };
                let manifest = build(&m, "gfx942");
                let req = manifest["backends"]["gfx942"]["requires"]
                    .as_array()
                    .unwrap();
                assert_eq!(
                    req.iter().any(|r| r == "PLOW_MLA_SPARSE_FP8=1"),
                    handle != 0
                );
                assert_eq!(
                    req.iter().any(|r| r == "PLOW_DSA_PF_ARM=1"),
                    handle != 0 && op == DevOp::FlashMlaPrefillFp8
                );
            }
        }
    }

    #[test]
    fn dsa_decode_batch_requires_a_row_aware_object() {
        for (row, local) in [(0, 0), (1, 0), (7, 0), (0, 1), (0, 3)] {
            let mut d = inst(DevOp::IndexSelect, [0; 8]);
            d.i[3] = row;
            d.i[4] = local;
            let m = Model {
                n_cu: 256,
                target: 0,
                tensors: vec![],
                progs: vec![prog(vec![d])],
                kv_row_insts: vec![],
                prog_t: vec![1],
                gen: vec![],
            };
            let manifest = build(&m, "gfx942");
            let req = manifest["backends"]["gfx942"]["requires"]
                .as_array()
                .unwrap();
            assert_eq!(
                req.iter().any(|r| r == "PLOW_DSA_DECODE_BATCH=1"),
                row != 0 || local != 0
            );
            assert_eq!(
                req.iter().any(|r| r == "PLOW_DSA_SELECT_LOCAL=1"),
                local == 1
            );
            assert_eq!(
                req.iter().any(|r| r == "PLOW_DCP_INDEX_CANON=1"),
                local == 3
            );
            let nvcc = manifest["backends"]["nvcc"]["requires"].as_array().unwrap();
            assert_eq!(
                nvcc.iter().any(|r| r == "PLOW_DSA_DECODE_BATCH=1"),
                row != 0 || local != 0
            );
            assert_eq!(
                nvcc.iter().any(|r| r == "PLOW_DCP_INDEX_CANON=1"),
                local == 3
            );
            assert!(config_header(&manifest).contains(&format!(
                "#define PLOW_PACKET_REQUIRES_DSA_DECODE_BATCH {}\n",
                u8::from(row != 0 || local != 0)
            )));
        }
    }

    /// The three arms multiplexed onto `FlashMlaPrefill`'s `i[6]`/`t[7]` must ask for the
    /// right flag, and `t[7]` is the whole discriminator between them.
    ///
    /// `i[6]` means three different things on op 51 and only the union table separates them:
    /// with NO `t[7]` the low 8 bits are the causal KV-split `ns` (PLOW_MLA_PF_NS) and bit 8 is
    /// the W_ofold epilogue (PLOW_GLM_OFOLD); WITH `t[7]` the whole word is the sparse arm's
    /// `cap` (PLOW_DSA_PF_ARM) and neither of the other two readings applies. Get the
    /// discriminator wrong in either direction and the manifest asks an object for the wrong
    /// arm — which on AMD is not a load error but a silent one, since the arm that runs simply
    /// ignores the operand it does not understand.
    ///
    /// The DSA row is the one with teeth: `PLOW_DSA_PF_ARM` is OFF BY DEFAULT (the gathered
    /// instantiation raised the flash object's spill 98 -> 287 for every blob), so a missing
    /// `requires` means a sparse blob loads happily against a stock flash object and runs FULL
    /// CAUSAL attention on a model trained sparse.
    #[test]
    fn the_op51_arms_are_discriminated_by_the_union_table() {
        let req = |i6: u32, uni: bool| -> Vec<String> {
            let mut d = inst(DevOp::FlashMlaPrefill, [0; 8]);
            d.i[6] = i6;
            d.t = [packet::TENSOR_NONE; 8];
            if uni {
                d.t[7] = 3; // any live handle; presence is the signal, not the value
            }
            let m = Model {
                n_cu: 256,
                target: 0,
                tensors: vec![],
                progs: vec![prog(vec![d])],
                kv_row_insts: vec![],
                prog_t: vec![8192],
                gen: vec![],
            };
            build(&m, "gfx950")["backends"]["gfx950"]["requires"]
                .as_array()
                .unwrap()
                .iter()
                .filter_map(|v| v.as_str().map(str::to_string))
                .collect()
        };
        let has = |r: &[String], k: &str| r.iter().any(|s| s == k);

        // ns=4, no union table -> the KV-split layout, and NOT the sparse arm.
        let ns = req(4, false);
        assert!(
            has(&ns, "PLOW_MLA_PF_NS=1"),
            "ns packet asks for the split arm"
        );
        assert!(!has(&ns, "PLOW_DSA_PF_ARM=1"), "ns is not sparse");

        // bit 8, no union table -> the W_ofold epilogue, and NOT the sparse arm.
        let of = req(1 << 8, false);
        assert!(
            has(&of, "PLOW_GLM_OFOLD=1"),
            "ofold packet asks for the fold arm"
        );
        assert!(!has(&of, "PLOW_DSA_PF_ARM=1"), "ofold is not sparse");

        // A union table makes i[6] a `cap`: the sparse arm, and NEITHER of the other two
        // readings. cap=4 must not be mistaken for ns=4, nor cap=256 for the ofold bit.
        for cap in [4u32, 1 << 8, 260] {
            let dsa = req(cap, true);
            assert!(
                has(&dsa, "PLOW_DSA_PF_ARM=1"),
                "a union table requires the gathered V2 arm (cap={cap})"
            );
            assert!(
                !has(&dsa, "PLOW_MLA_PF_NS=1"),
                "cap={cap} must not be read as a KV-split count"
            );
            assert!(
                !has(&dsa, "PLOW_GLM_OFOLD=1"),
                "cap={cap} must not be read as the ofold bit"
            );
        }

        // A plain dense packet asks for none of the three.
        let plain = req(0, false);
        for k in ["PLOW_MLA_PF_NS=1", "PLOW_GLM_OFOLD=1", "PLOW_DSA_PF_ARM=1"] {
            assert!(!has(&plain, k), "a plain dense op 51 must not require {k}");
        }
    }

    #[test]
    fn every_ordinary_k3_dispatch_is_presence_gated() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(|p| p.parent())
            .unwrap()
            .join("runtime/amd/interp.hip");
        let Ok(src) = std::fs::read_to_string(path) else {
            return;
        };
        for op in [
            DevOp::KdaConv,
            DevOp::KdaGate,
            DevOp::KdaStateStep,
            DevOp::KdaGatedNorm,
            DevOp::AttnRes,
            DevOp::SituGlu,
            DevOp::MlaOutGate,
            DevOp::KdaConv3,
            DevOp::KdaStateStepG,
            DevOp::KdaConvStateStepG,
            DevOp::KdaChunkPrepare,
            DevOp::KdaChunkIntra,
            DevOp::KdaChunkWu,
            DevOp::KdaChunkCarry,
        ] {
            let case = format!("        case {}:", op.c_name());
            let guard = format!(
                "#if {}\n{case}",
                op.c_name().replace("PLOW_DOP_", "PLOW_HAS_")
            );
            assert_eq!(
                src.matches(&case).count(),
                src.matches(&guard).count(),
                "every {} dispatch occurrence must be directly presence-gated",
                op.c_name(),
            );
        }
    }

    #[test]
    fn every_prunable_decode_dispatch_is_presence_gated() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(|p| p.parent())
            .unwrap()
            .join("runtime/amd/interp.hip");
        let Ok(src) = std::fs::read_to_string(path) else {
            return;
        };
        for op in [
            DevOp::RmsNorm,
            DevOp::RowRms,
            DevOp::LayerNorm,
            DevOp::HeadNormRope,
            DevOp::NormResidual,
            DevOp::Residual,
            DevOp::AddNorm,
            DevOp::NormResidualNorm,
            DevOp::Glu,
            DevOp::Embed,
            DevOp::SoftCap,
            DevOp::Argmax,
            DevOp::ArgmaxFin,
            DevOp::Gemv,
            DevOp::GemvGlu,
            DevOp::GemvQkv,
            DevOp::GemvQkvg,
            DevOp::FlashDecode,
            DevOp::FlashMlaDecode,
            DevOp::OUvFold,
            DevOp::MlaMergeFold,
            DevOp::AttnSelect,
            DevOp::IndexScore,
            DevOp::IndexSelect,
            DevOp::MoeRouter,
            DevOp::MoeExpertGlu,
            DevOp::MoeExpertDown,
            DevOp::MoeExpertGluFp8Blk,
            DevOp::MoeExpertDownFp8Blk,
            DevOp::DenseGluFp8Blk,
            DevOp::GemvFp8Blk,
            DevOp::FlashMerge,
        ] {
            let case = format!("        case {}:", op.c_name());
            let guard = format!(
                "#if !PLOW_DECODE_INVENTORY_PRUNE || {}\n{case}",
                op.c_name().replace("PLOW_DOP_", "PLOW_HAS_")
            );
            assert!(
                src.contains(&guard),
                "{} is not directly guarded by its decode inventory bit",
                op.c_name()
            );
        }
    }

    #[test]
    fn fp32_router_dispatch_is_not_prefill_only() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(|p| p.parent())
            .unwrap()
            .join("runtime/amd/interp.hip");
        let src = std::fs::read_to_string(path).unwrap();
        let case = src.find("        case PLOW_DOP_GEMM_F32:").unwrap();
        let prefill = src
            .find("#if PLOW_BUCKET_PREFILL || PLOW_MIXED_STEP")
            .unwrap();
        assert!(
            case < prefill,
            "decode router must not silently leave zero logits"
        );
    }

    #[test]
    fn paired_batched_decode_arms_grouped_experts() {
        let src = include_str!("../../../runtime/amd/interp.hip");
        let guard = src
            .find("#if PLOW_BUCKET_DECODE && PLOW_DECODE_INVENTORY_PRUNE && \\\n")
            .unwrap();
        let enabled = src[guard..].find("\n#define PLOW_MOE_PREFILL 1").unwrap() + guard;
        for op in [
            "MOE_ROUTER_TOPK_PF",
            "MOE_ALIGN_PF",
            "MOE_GROUP_GLU_PF",
            "MOE_GROUP_DOWN_PF",
            "MOE_COMBINE_PF",
        ] {
            assert!(src[guard..enabled].contains(&format!("PLOW_HAS_{op}")));
        }
        let capability = src.find("#if PLOW_MOE_PREFILL\nextern").unwrap();
        assert!(guard < capability);
        assert_eq!(src.matches("#ifndef PLOW_MOE_PREFILL\n").count(), 1);
    }

    #[test]
    fn every_prunable_prefill_dispatch_is_presence_gated() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(|p| p.parent())
            .unwrap()
            .join("runtime/amd/interp.hip");
        let src = std::fs::read_to_string(path).unwrap();
        for op in [
            DevOp::Gemv,
            DevOp::Gemm,
            DevOp::GemmF32,
            DevOp::GemmSmall,
            DevOp::GemmMed,
            DevOp::GemmWide,
            DevOp::GemmC5,
            DevOp::GemmFp8Blk,
            DevOp::GemmMxfp4,
            DevOp::GemmMedMxfp4,
            DevOp::GemmSmallMxfp4,
            DevOp::GemmWideMxfp4,
            DevOp::GemmC5Mxfp4,
            DevOp::IndexScorePf,
            DevOp::IndexSelectPf,
            DevOp::IndexUnionPf,
            DevOp::OUvFold,
            DevOp::FlashMerge,
        ] {
            let case = format!("        case {}:", op.c_name());
            let guard = format!(
                "#if !PLOW_DECODE_INVENTORY_PRUNE || {}",
                op.c_name().replace("PLOW_DOP_", "PLOW_HAS_")
            );
            let direct = format!("{guard}\n{case}");
            let named_bound =
                format!("{guard}\n#define PLOW_GEMM_F32_STANDARD_DECODE_MAX_ROWS 32u\n{case}");
            assert!(
                src.contains(&direct) || (op == DevOp::GemmF32 && src.contains(&named_bound)),
                "{} is not inventory-gated",
                op.c_name()
            );
        }
    }

    #[test]
    fn k3_object_inventory_covers_every_ordinary_and_lean_arm() {
        let ordinary = [
            DevOp::KdaConv,
            DevOp::KdaGate,
            DevOp::KdaStateStep,
            DevOp::KdaGatedNorm,
            DevOp::AttnRes,
            DevOp::SituGlu,
            DevOp::MlaOutGate,
            DevOp::KdaConv3,
            DevOp::KdaStateStepG,
            DevOp::KdaConvStateStepG,
            DevOp::KdaChunkPrepare,
            DevOp::KdaChunkIntra,
            DevOp::KdaChunkWu,
            DevOp::KdaChunkCarry,
        ];
        let make = || prog(ordinary.iter().map(|&op| inst(op, [0; 8])).collect());
        let mut decode = make();
        decode.insts.push(inst(DevOp::KdaDecodeFused, [0; 8]));
        let m = Model {
            n_cu: 256,
            target: 0,
            tensors: vec![],
            progs: vec![make(), decode],
            kv_row_insts: vec![],
            prog_t: vec![128, 1],
            gen: vec![],
        };
        let man = build(&m, "gfx950");
        for phase in ["prefill", "decode"] {
            let arms = man["objects"]["ordinary"][phase]["arms"]
                .as_array()
                .unwrap();
            for op in ordinary {
                let name = op_name(op);
                assert!(
                    arms.iter()
                        .filter_map(Value::as_str)
                        .any(|a| a.split('/').next() == Some(&name)),
                    "{phase} inventory misses {name}"
                );
            }
        }
        let flash = man["objects"]["ordinary"]["flash"]["arms"]
            .as_array()
            .unwrap();
        assert!(
            flash.is_empty(),
            "a K3-only graph must not pull heavy K3 bodies into flash"
        );
        assert_eq!(man["objects"]["lean"]["kda_decode_fused"]["required"], true);
        assert!(man["objects"]["lean"]["kda_decode_fused"]["arms"][0]
            .as_str()
            .unwrap()
            .starts_with("KdaDecodeFused/abi"));
        let h = config_header(&man);
        assert!(h.contains("#define PLOW_PACKET_HAS_KDA_DECODE_FUSED 1"));
        assert!(h.contains("#if defined(PLOW_BUCKET_FLASH)\n#define PLOW_HAS_ATTN_RES 0"));

        let decode = &man["objects"]["ordinary"]["decode"];
        assert_eq!(decode["inventory_prune_capable"], true);
        assert_eq!(decode["resource_contract"]["max_total_registers"], 256);
        assert_eq!(
            decode["resource_contract"]["min_occupancy_waves_per_simd"],
            2
        );
        assert!(decode["families"]
            .as_array()
            .unwrap()
            .iter()
            .any(|v| v == "kda"));
        assert!(decode["excluded_opcodes"]
            .as_array()
            .unwrap()
            .iter()
            .any(|v| v == "FlashPrefill"));

        let chains = man["dispatch_chains"].as_array().unwrap();
        assert_eq!(chains.len(), 2);
        assert_eq!(chains[0]["program"], 0);
        assert_eq!(chains[0]["kind"], "prefill");
        assert_eq!(chains[0]["bucket"], 128);
        assert_eq!(chains[0]["aql_replay"]["packets"], 1);
        assert_eq!(chains[0]["phases"][0]["first_segment"], 0);
        assert_eq!(chains[0]["phases"][0]["last_segment"], 0);
        assert_eq!(
            chains[0]["aql_replay"]["rank_commit"],
            "prepare_all_ranks_then_ring_all"
        );
        assert_eq!(
            chains[0]["segments"][0]["resource_contract"]["max_private_segment_bytes_delta"],
            0
        );
        assert_eq!(chains[1]["batch"], 1);
    }

    #[test]
    fn opcode_family_partition_is_model_neutral_and_stable() {
        for (op, family) in [
            ("KdaChunkCarry", "kda"),
            ("MoeGroupDownPf", "moe"),
            ("FlashMlaDecode", "mla"),
            ("FlashDecode", "attention"),
            ("GemvQkvg", "linear"),
            ("NormResidual", "norm_residual"),
            ("XReduceTwoShot", "collective"),
            ("XReduceScatter", "collective"),
            ("XAllGather", "collective"),
            ("Argmax", "elementwise"),
        ] {
            assert_eq!(opcode_family(op), family, "{op}");
        }
        let p = prog(vec![inst(DevOp::Gemv, [0; 8])]);
        let m = Model {
            n_cu: 1,
            target: 0,
            tensors: vec![],
            progs: vec![p],
            kv_row_insts: vec![],
            prog_t: vec![1],
            gen: vec![],
        };
        assert!(
            build(&m, "sm_120a")["objects"]["ordinary"]["decode"]["resource_contract"].is_null()
        );
    }

    #[test]
    fn kda_key_factor_pair_changes_the_derived_object_inventory() {
        let arm = |op: &str| Arm {
            op: op.into(),
            hd: None,
            variant: Some("d128_qpre".into()),
        };
        let segment = |op: &str| ProgramArms {
            program: 0,
            kind: "prefill",
            packed_prefill_only: false,
            dense_exact: false,
            rowsplit_only: false,
            t: 8192,
            seg: Some(1),
            arms: BTreeSet::from([arm(op)]),
            insts: 1,
        };
        let wu = segment("KdaChunkWu");
        let carry = segment("KdaChunkCarry");

        let incomplete = object_inventory(std::slice::from_ref(&wu), "gfx950", false);
        assert_eq!(incomplete["lean"]["kda_key_factor_pair"]["required"], false);
        let paired = object_inventory(&[wu, carry], "gfx950", false);
        assert_eq!(paired["lean"]["kda_key_factor_pair"]["required"], true);
        assert_eq!(
            paired["lean"]["kda_key_factor_pair"]["wu_arms"][0],
            "KdaChunkWu/d128_qpre"
        );
        assert_eq!(
            paired["lean"]["kda_key_factor_pair"]["carry_arms"][0],
            "KdaChunkCarry/d128_qpre"
        );
        assert_ne!(incomplete, paired);
    }

    #[test]
    fn decode_mla_object_requires_one_pure_two_instruction_pair() {
        let arm = |op: &str| Arm {
            op: op.into(),
            hd: None,
            variant: None,
        };
        let segment = |insts, ops: &[&str]| ProgramArms {
            program: 0,
            kind: "decode",
            packed_prefill_only: false,
            dense_exact: false,
            rowsplit_only: false,
            t: 1,
            seg: Some(1),
            arms: ops.iter().map(|op| arm(op)).collect(),
            insts,
        };
        let pure = segment(2, &["FlashMlaDecode", "MlaMergeFold"]);
        let inv = object_inventory(std::slice::from_ref(&pure), "gfx950", false);
        assert_eq!(inv["ordinary"]["decode_mla"]["required"], true);
        let manifest = json!({"union": [], "objects": inv});
        assert!(config_header(&manifest).contains("#define PLOW_PACKET_HAS_DECODE_MLA_SEGMENTS 1"));

        for rejected in [
            segment(1, &["FlashMlaDecode"]),
            segment(3, &["FlashMlaDecode", "MlaMergeFold", "Gemv"]),
        ] {
            assert_eq!(
                object_inventory(&[rejected], "gfx950", false)["ordinary"]["decode_mla"]
                    ["required"],
                false
            );
        }
    }

    #[test]
    fn direct_gfx950_build_tracks_decode_mla_inventory() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(|p| p.parent())
            .unwrap()
            .join("scripts/build_gfx950.sh");
        let script = std::fs::read_to_string(path).unwrap();
        for required in [
            "#define PLOW_PACKET_HAS_DECODE_MLA_SEGMENTS 1",
            "interp_decode_mla.elf",
            "interp_decode_mla_gq.elf",
            "check decode_mla ",
            "check decode_mla_gq ",
            "plow_decode_mla_segment_object_1",
            "plow_packet_hash_lo",
            "plow_packet_hash_hi",
            "$DECODE_MLA_ELFS",
        ] {
            assert!(
                script.contains(required),
                "direct gfx950 build misses {required}"
            );
        }
    }

    /// `arm_of` must read each flash op's head-dim from the slot that op ACTUALLY carries it in.
    ///
    /// `FlashMerge` uses `i[3]` (`runtime/amd/interp.hip:1119` / `:1315`), the rest use `i[6]`.
    /// Reading `i[6]` for `FlashMerge` yields `Some(0)` on every real packet, so the whole
    /// coverage check goes blind for `d_flash_merge<D>` — the exact template family a dispatch
    /// bug has already been found in once. This is a constant-vs-constant comparison that always
    /// passes, which is why it needs its own test rather than being caught downstream.
    #[test]
    fn arm_of_reads_the_head_dim_slot_each_flash_op_actually_uses() {
        let mut i = [0u32; 8];
        i[2] = 128; // HeadNormRope's slot
        i[3] = 256; // FlashMerge's slot
        i[6] = 128; // FlashPrefill / FlashDecode's slot
        assert_eq!(
            arm_of(DevOp::FlashMerge, &i).hd,
            Some(256),
            "FlashMerge takes i[3]"
        );
        assert_eq!(arm_of(DevOp::FlashPrefill, &i).hd, Some(128));
        assert_eq!(arm_of(DevOp::FlashDecode, &i).hd, Some(128));
        assert_eq!(arm_of(DevOp::FlashDecodeFp8, &i).hd, Some(128));
        assert_eq!(arm_of(DevOp::HeadNormRope, &i).hd, Some(128));
        assert_eq!(arm_of(DevOp::HeadNormRopeFp8, &i).hd, Some(128));
        assert_eq!(
            arm_of(DevOp::Gemv, &i).hd,
            None,
            "non-flash ops are not templated on a field"
        );
        // A real FlashMerge packet leaves i[6] at 0, so the old slot cannot distinguish arms.
        let mut real = [0u32; 8];
        real[3] = 512;
        assert_eq!(arm_of(DevOp::FlashMerge, &real).hd, Some(512));
    }

    #[test]
    fn gemm_wide_manifest_preserves_the_selected_tile() {
        let plain = arm_of(DevOp::GemmWide, &[0; 8]);
        assert_eq!(plain.key(), "GemmWide");

        let mut tagged = [0; 8];
        tagged[7] = GEMM_WIDE_C8_TAG;
        assert_eq!(
            arm_of(DevOp::GemmWide, &tagged).key(),
            "GemmWide/tile128x384x64"
        );
    }

    #[test]
    fn decode_header_is_an_exact_opcode_and_headnorm_inventory() {
        let mut hn = inst(DevOp::HeadNormRope, [0; 8]);
        hn.i[2] = 64;
        let decode_ops = [
            DevOp::RmsNorm,
            DevOp::HeadNormRope,
            DevOp::Embed,
            DevOp::Gemv,
            DevOp::Argmax,
            DevOp::ArgmaxFin,
            DevOp::GemvGlu,
            DevOp::XReduce,
            DevOp::MoeCombine,
            DevOp::MoeGroupGluFp8Blk,
            DevOp::MoeGroupDownFp8Blk,
            DevOp::FlashMlaDecode,
            DevOp::MoeRouterTopk,
            DevOp::MlaMergeFold,
            DevOp::KdaGatedNorm,
            DevOp::AttnRes,
            DevOp::SituGlu,
            DevOp::MlaOutGate,
            DevOp::GemvQkvg,
            DevOp::KdaConv3,
            DevOp::KdaStateStepG,
        ];
        let mut insts = vec![hn];
        insts.extend(
            decode_ops
                .iter()
                .copied()
                .filter(|op| *op != DevOp::HeadNormRope)
                .map(|op| inst(op, [0; 8])),
        );
        let model = Model {
            n_cu: 256,
            target: 0,
            tensors: vec![],
            progs: vec![prog(insts)],
            kv_row_insts: vec![],
            prog_t: vec![1],
            gen: vec![],
        };
        let header = config_header(&build(&model, "gfx950"));
        for op in DevOp::ALL {
            let macro_name = op.c_name().replace("PLOW_DOP_", "PLOW_HAS_");
            let expected = if decode_ops.contains(op) { 1 } else { 0 };
            let needle = format!("#elif PLOW_BUCKET_DECODE\n#define {macro_name} {expected}\n");
            assert!(
                header.contains(&needle),
                "decode inventory has the wrong presence value for {op:?}"
            );
        }
        assert!(header.contains("#define PLOW_HAS_HEADNORM_HD64 1"));
        for hd in [128, 256, 512] {
            assert!(header.contains(&format!("#define PLOW_HAS_HEADNORM_HD{hd} 0")));
        }
    }

    #[test]
    fn token_batch_header_covers_runtime_synthesized_arms() {
        let mut merge = inst(DevOp::FlashMerge, [0; 8]);
        merge.i[3] = 256;
        let m = Model {
            n_cu: 304,
            target: 0,
            tensors: vec![],
            progs: vec![
                prog(vec![
                    inst(DevOp::FlashPrefill, [0, 0, 16, 8, 0, 0, 256, 1]),
                    inst(DevOp::Gemv, [0; 8]),
                    inst(DevOp::NormResidualNorm, [0; 8]),
                ]),
                prog(vec![
                    inst(DevOp::FlashDecode, [128, 16, 8, 0, 0, 0, 256, 0]),
                    merge,
                ]),
            ],
            kv_row_insts: vec![],
            prog_t: vec![1024, 128],
            gen: vec![],
        };
        let man = build(&m, "gfx942");
        let arms: Vec<&str> = man["objects"]["ordinary"]["token_batch"]["arms"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(Value::as_str)
            .collect();
        for arm in [
            "FlashPrefill/hd256",
            "FlashDecode/hd256",
            "FlashMerge/hd256",
            "Gemm",
            "NormResidual",
            "RmsNorm",
            "RowGather",
        ] {
            assert!(
                arms.contains(&arm),
                "missing synthesized token-batch arm {arm}"
            );
        }

        let h = config_header(&man);
        assert!(h.contains("#define PLOW_PACKET_HAS_TOKEN_BATCH_INVENTORY 1\n"));
        for name in [
            "FLASH_PREFILL",
            "FLASH_DECODE",
            "FLASH_MERGE",
            "GEMM",
            "NORM_RESIDUAL",
            "RMSNORM",
            "ROW_GATHER",
        ] {
            assert!(
                h.contains(&format!(
                    "#elif PLOW_TOKEN_BATCH\n#define PLOW_HAS_{name} 1\n"
                )),
                "token-batch config omitted {name}"
            );
        }
    }

    /// The header gates arms on presence, and the guard lets an explicit -D win.
    #[test]
    fn header_has_presence_and_shape_macros() {
        let h = config_header(&build(&model(), "sm_120a"));
        assert!(h.contains("#define PLOW_HAS_FLASH_DECODE_FP8 1"));
        assert!(h.contains("#define PLOW_HAS_FLASH_MLA_DECODE 0"));
        assert!(h.contains("#define PLOW_HAS_FLASH_HD512 1"));
        assert!(h.contains("#define GV_MM_MAX 8"));
        assert!(h.contains("#ifndef GV_MM_MAX"));
        assert!(h.contains("#define PLOW_NV_FA_GF_FULL 8"));
        assert!(h.contains("#define PLOW_FA_GF_FULL 8"));
        assert!(h.contains("PLOW_PACKET_HASH"));
    }

    /// The section `scripts/build_gfx942.sh` consumes under PLOW_HSACO_CONFIG: the AMD
    /// `requires` list verbatim, the decode batch, the ladder the emit was told, and whether
    /// token-batch body programs (the `_tb` object twins) exist.
    #[test]
    fn header_carries_the_object_recipe_inputs() {
        let _guard = held_env();
        let _scope = crate::test_env::EnvScope::set(&[("PLOW_DECODE_BATCH_LADDER", "1,2,4")]);
        let mut man = build(&model(), "gfx942");
        let h = config_header(&man);
        assert!(
            h.contains("#define PLOW_PACKET_OBJECT_ARCH \"gfx942\"\n"),
            "{h}"
        );
        assert!(h.contains("#define PLOW_PACKET_DECODE_BATCH 8\n"), "{h}");
        assert!(
            h.contains("#define PLOW_PACKET_DECODE_LADDER \"1,2,4\"\n"),
            "{h}"
        );
        assert!(
            h.contains("#define PLOW_PACKET_HAS_TOKEN_BATCH_BODIES 0\n"),
            "{h}"
        );
        let line = h
            .lines()
            .find(|l| l.starts_with("#define PLOW_PACKET_OBJECT_REQUIRES \""))
            .expect("requires line");
        let req: Vec<&str> = man["backends"]["gfx942"]["requires"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(Value::as_str)
            .collect();
        assert_eq!(
            line,
            format!("#define PLOW_PACKET_OBJECT_REQUIRES \"{}\"", req.join(" "))
        );
        for tok in [
            "PLOW_WG_WAVES=8",
            "GM_DBUF=1",
            "GM_BM=192",
            "GM_BN=256",
            "PLOW_FP8_KV=1",
        ] {
            assert!(req.contains(&tok), "{tok} missing from {req:?}");
        }
        // A token-batch body program is what selects the `_tb` twins.
        man["programs"]
            .as_array_mut()
            .unwrap()
            .push(json!({"kind": "token_batch", "topology": "ordinary"}));
        assert!(config_header(&man).contains("#define PLOW_PACKET_HAS_TOKEN_BATCH_BODIES 1\n"));
        // Recipe inputs are outside the pairing hash: a different ladder is the same pair.
        let _scope2 = crate::test_env::EnvScope::set(&[("PLOW_DECODE_BATCH_LADDER", "1,2")]);
        let other = build(&model(), "gfx942");
        assert_eq!(man["pairing"]["hash"], other["pairing"]["hash"]);
        assert!(config_header(&other).contains("#define PLOW_PACKET_DECODE_LADDER \"1,2\"\n"));
    }

    /// gfx1201 objects are built on gfx942's 64 KiB tile arm, so they owe the same defines.
    #[test]
    fn gfx1201_requires_the_gfx942_object_defines() {
        assert_eq!(
            build(&model(), "gfx1201")["backends"]["gfx1201"]["requires"],
            build(&model(), "gfx942")["backends"]["gfx942"]["requires"]
        );
    }

    #[test]
    fn header_derives_chunk_qpre_from_the_exact_arm_variant() {
        let mut qpre = build(&model(), "gfx950");
        qpre["union"] = json!(["KdaChunkWu/d128_qpre", "KdaChunkCarry/d128_qpre"]);
        assert!(config_header(&qpre).contains("#define PLOW_KDA_CHUNK_QPRE 1"));

        let mut ordinary = build(&model(), "gfx950");
        ordinary["union"] = json!(["KdaChunkWu/d128", "KdaChunkCarry/d128"]);
        assert!(config_header(&ordinary).contains("#define PLOW_KDA_CHUNK_QPRE 0"));
    }

    #[test]
    fn wave_item_marker_requires_the_paired_object() {
        let make = |marked: bool| {
            let mut p = prog(vec![inst(DevOp::KdaChunkIntra, [0; 8])]);
            p.stream.push(packet::dev::StreamEnt {
                flags: if marked {
                    packet::dev::SE_KDA_INTRA_WAVE_ITEMS
                } else {
                    0
                },
                ..Default::default()
            });
            Model {
                n_cu: 256,
                target: 0,
                tensors: vec![],
                progs: vec![p],
                kv_row_insts: vec![],
                prog_t: vec![8192],
                gen: vec![],
            }
        };

        let required = build(&make(true), "gfx950");
        assert_eq!(
            required["objects"]["lean"]["kda_intra_wave_items"]["required"],
            true
        );
        assert!(config_header(&required)
            .contains("#define PLOW_PACKET_REQUIRES_KDA_INTRA_WAVE_ITEMS 1"));

        let rollback = build(&make(false), "gfx950");
        assert_eq!(
            rollback["objects"]["lean"]["kda_intra_wave_items"]["required"],
            false
        );
        assert!(config_header(&rollback)
            .contains("#define PLOW_PACKET_REQUIRES_KDA_INTRA_WAVE_ITEMS 0"));
        assert_ne!(pairing_hash(&required), pairing_hash(&rollback));
    }

    #[test]
    fn materialized_residual_input_capability_comes_from_instruction_operands() {
        let make = |fused: bool| {
            let mut attn = inst(DevOp::AttnRes, [0; 8]);
            attn.t = [packet::TENSOR_NONE; 8];
            attn.i[5] = packet::dev::TENSOR_NONE_I;
            if fused {
                attn.t[6] = 1;
                attn.t[7] = 2;
            }
            Model {
                n_cu: 4,
                target: 0,
                tensors: vec![],
                progs: vec![prog(vec![attn])],
                kv_row_insts: vec![],
                prog_t: vec![1],
                gen: vec![],
            }
        };

        let plain = build(&make(false), "gfx950");
        assert_eq!(plain["features"]["materialized_residual_input"], false);
        assert!(config_header(&plain).contains("#define PLOW_MATERIALIZED_RESIDUAL_INPUT 0"));

        let fused = build(&make(true), "gfx950");
        assert_eq!(fused["features"]["materialized_residual_input"], true);
        assert!(config_header(&fused).contains("#define PLOW_MATERIALIZED_RESIDUAL_INPUT 1"));
        assert!(fused["backends"]["gfx950"]["requires"]
            .as_array()
            .unwrap()
            .iter()
            .any(|v| v == "PLOW_MATERIALIZED_RESIDUAL_INPUT=1"));
    }

    // ===== The `lean` block. =====================================================
    //
    // The gate is default-on and DEGRADES, so "it did not run" is now a normal,
    // common outcome — which makes it indistinguishable from "it ran and passed"
    // unless the artifact says which. `tuning.tier` already cost this project a
    // long stretch of meaningless GLM prefill numbers by reporting `portable` for
    // both "analytical model chosen" and "nothing was ever measured".

    /// THE REGRESSION GUARD FOR CORRECTION 3. Binary absent ⇒ the field is
    /// present, false, and CARRIES A REASON. A `reason` of `null` here would
    /// mean a consumer sees `verified: false` with no way to tell a skip from
    /// anything else.
    #[test]
    fn lean_block_is_false_with_a_reason_when_the_verifier_is_absent() {
        let _guard = held_env();
        let skipped = crate::LeanReport::skipped(
            "no `plow_verify` binary (set PLOW_VERIFY_BIN, or `lake build` in lean-plow/)",
        );
        let man = super::build(&model(), "gfx950", &skipped);
        let lean = man
            .get("lean")
            .expect("build.json must carry a `lean` block");
        assert_eq!(lean["verified"], json!(false));
        assert_eq!(lean["oracle"], json!(false));
        let reason = lean["reason"]
            .as_str()
            .expect("a skip must state its reason");
        assert!(
            reason.contains("plow_verify"),
            "reason should name the binary: {reason}"
        );
    }

    /// The other side of it: a real pass says so, and says it with no reason.
    #[test]
    fn lean_block_reports_a_clean_verification() {
        let _guard = held_env();
        let ok = crate::LeanReport {
            verified: true,
            oracle: true,
            reason: None,
            ..Default::default()
        };
        let man = super::build(&model(), "gfx950", &ok);
        assert_eq!(man["lean"]["verified"], json!(true));
        assert_eq!(man["lean"]["oracle"], json!(true));
        assert_eq!(man["lean"]["reason"], Value::Null);
        assert_eq!(
            man["lean"]["qualification"],
            json!({
                "floating_point_implementation": false,
                "memory_effect_completeness": false,
                "empirical_performance": false,
            })
        );
    }

    /// The two subsystems are INDEPENDENT (Correction 1). Disabling the
    /// certificate must not report the oracle as skipped, or the manifest
    /// re-creates in data the CLI coupling the flags were fixed to avoid.
    #[test]
    fn oracle_and_verify_are_recorded_independently() {
        let _guard = held_env();
        let oracle_only = crate::LeanReport {
            verified: false,
            oracle: true,
            reason: Some("ordering certificate disabled on the command line".into()),
            ..Default::default()
        };
        let man = super::build(&model(), "gfx950", &oracle_only);
        assert_eq!(man["lean"]["verified"], json!(false));
        assert_eq!(man["lean"]["oracle"], json!(true));
    }

    /// VERIFICATION IS READ-ONLY AND MUST NOT MOVE THE PAIRING HASH.
    ///
    /// `pairing_hash` decides whether a packet and an interpreter object may be
    /// loaded together. If the lean block fed it, running on a box with a Lean
    /// build would produce a packet that refuses the object built on a box
    /// without one — a verification gate breaking a pairing it has no business
    /// touching. It is hashed over `union` + `tuning` only; this pins that.
    #[test]
    fn the_lean_block_does_not_change_the_pairing_hash() {
        let _guard = held_env();
        let m = model();
        let a = super::build(&m, "gfx950", &crate::LeanReport::skipped("absent"));
        let b = super::build(
            &m,
            "gfx950",
            &crate::LeanReport {
                verified: true,
                oracle: true,
                reason: None,
                ..Default::default()
            },
        );
        assert_ne!(a["lean"], b["lean"], "the test would be vacuous otherwise");
        assert_eq!(a["pairing"]["hash"], b["pairing"]["hash"]);
    }

    #[test]
    fn speech_cubin_defines_derives_pure_speech_and_ada_families() {
        let mut rnnt_fp8 = packet::devbuild::Model {
            n_cu: 58,
            target: 0,
            tensors: Vec::new(),
            progs: vec![prog(vec![
                inst(
                    DevOp::Q8GemmF32,
                    [0, 0, 0, 0, 0, 0, 0, packet::dev::SPEECH_GEMM_PATH_FP8_ROW],
                ),
                inst(
                    DevOp::ArgmaxF32,
                    [0, 0, 0, 0, packet::dev::SPEECH_RNNT_DECODE_ADVANCE, 0, 0, 0],
                ),
            ])],
            kv_row_insts: Vec::new(),
            prog_t: vec![1],
            gen: Vec::new(),
        };
        let defs = super::speech_cubin_defines(&rnnt_fp8, "sm_89", &[]);
        assert!(defs.contains("-DPLOW_SPEECH_PURE=1"), "{defs}");
        assert!(!defs.contains("-DPLOW_SPEECH_ADA_FP8=0"), "{defs}");
        assert!(!defs.contains("-DPLOW_SPEECH_ADA_RNNT=0"), "{defs}");
        assert!(defs.contains("-DPLOW_SPEECH_ADA_Q8=0"), "{defs}");
        assert!(defs.contains("-DPLOW_SPEECH_ADA_BF16=0"), "{defs}");
        assert!(defs.contains("-DPLOW_SPEECH_ADA_F32=0"), "{defs}");
        assert!(defs.contains("-DPLOW_SPEECH_ADA_ENCDEC=0"), "{defs}");
        assert!(defs.contains("-DPLOW_SPEECH_ADA_VOXCPM=0"), "{defs}");

        // Adding a non-speech op disables PLOW_SPEECH_PURE.
        rnnt_fp8.progs[0].insts.push(packet::dev::DevInst {
            op: DevOp::Gemv as u16,
            ..Default::default()
        });
        let mixed = super::speech_cubin_defines(&rnnt_fp8, "sm_89", &[]);
        assert!(!mixed.contains("PLOW_SPEECH_PURE"), "{mixed}");
    }

    #[test]
    fn hybrid_speech_pure_and_ada_families_emit_header_guards_without_moving_pairing_hash() {
        let pure_sidecar = packet::devbuild::Model {
            n_cu: 58,
            target: 0,
            tensors: Vec::new(),
            progs: vec![prog(vec![inst(DevOp::Conv2dF32, [0; 8])])],
            kv_row_insts: Vec::new(),
            prog_t: vec![1],
            gen: Vec::new(),
        };
        let mixed_sidecar = packet::devbuild::Model {
            n_cu: 58,
            target: 0,
            tensors: Vec::new(),
            progs: vec![prog(vec![
                inst(DevOp::Conv2dF32, [0; 8]),
                inst(DevOp::EmbedOverlayBf16, [0; 8]),
            ])],
            kv_row_insts: Vec::new(),
            prog_t: vec![1],
            gen: Vec::new(),
        };
        let mut masks = super::SpeechMasks::default();
        masks.add(super::SpeechMasks::of(&pure_sidecar));
        assert!(masks.has_any && masks.pure_speech && masks.ada_families == 0);

        let plain = build(&model(), "sm_89");
        let mut man = plain.clone();
        man["speech_ops"] = masks.ops.into();
        man["speech_pure"] = true.into();
        man["speech_ada_families"] = masks.ada_families.into();
        assert_eq!(pairing_hash(&man), pairing_hash(&plain));
        let hdr = config_header(&man);
        assert!(hdr.contains("#if defined(PLOW_NV_SPEECH) && PLOW_NV_SPEECH\n"));
        assert!(hdr.contains("#define PLOW_SPEECH_PURE 1\n"));
        assert!(hdr.contains("#define PLOW_SPEECH_ADA_Q8 0\n"));
        assert!(hdr.contains("#define PLOW_SPEECH_ADA_FP8 0\n"));
        assert!(hdr.contains("#define PLOW_SPEECH_ADA_BF16 0\n"));
        assert!(hdr.contains("#define PLOW_SPEECH_ADA_F32 0\n"));
        assert!(hdr.contains("#define PLOW_SPEECH_ADA_ENCDEC 0\n"));
        assert!(hdr.contains("#define PLOW_SPEECH_ADA_RNNT 0\n"));
        assert!(hdr.contains("#define PLOW_SPEECH_ADA_VOXCPM 0\n"));

        masks.add(super::SpeechMasks::of(&mixed_sidecar));
        assert!(!masks.pure_speech);
    }
}
