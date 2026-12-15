//! AMD HSA execution: model loading, per-phase dispatch and slot state.
//!
//! Object qualification lives in `object`; prefix and token-batch adapters
//! own their feature state. Counter resets precede the whole dispatch group,
//! and AQL barriers order its segments before the final drain.

use std::cell::Cell;
use std::collections::BTreeSet;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use packet::dev::{DevInst64, DevOp, DevProgram, PrefillSpan, SE_XCTR};
use packet::devbuild::{lean_attn_res_f32mix_inst64, static_seg_ofs, ProgramRole};
use serde::Serialize;

use super::kv_layout::kv_tensor_name;
use crate::asset::devblob::{DevBlob, DevProg, DevTensor};
use crate::device::hsa::{HsaBackend, HsaKernel, HsaPinned};
use crate::device::{DeviceMem, Module};
use crate::exec::amd::packed::validate_rows as validate_amd_packed_rows;
use crate::exec::device_api::EngineDevice;
use crate::exec::kvrow::{
    derive_kvrow, derive_mla_nsplit, is_lm_head_matmul, kvrow_span, mla_live_nsplit,
    prefill_row_field, ragged_band_rows, ragged_band_views, rebase_band_rows, rebase_chunk_rows,
    RowField,
};
use crate::exec::tensor_bindings::{TensorBinding, TensorBindings};
use crate::exec::{
    amd_gemm_blk, amd_gemm_lt, amd_gemma4_glu, amd_index_fp8, amd_index_fp8_prefill, amd_index_tp,
    amd_mla_bf16, amd_mla_fold, amd_mla_pf_dense, amd_moe_aiter, amd_sparse_mla,
};
use crate::memory::slab_carve;
use crate::memory::vmm::{VmmGeometry, VmmKv, VmmOps, WeightSlab};
#[cfg(test)]
use crate::memory::SLAB_ALIGN;
use crate::{Result, RuntimeError};

mod mla_prefill;
mod object;
mod packed;
mod seg_geom;
mod segment;
pub(super) use object::elf_symbol_names;
use object::{
    build_requires, check_attn_res_f32mix_symbols, check_compiled_opcode_marker_set,
    check_compiled_opcode_markers, check_dec_stage_capacity, check_decode_object,
    check_dsa_decode_batch, check_dsa_pf_arm, check_dsa_select_local, check_fp8_weight_arms,
    check_fused_gemv_capacity, check_gate_hier_object, check_gemv_capacity,
    check_interpreter_waves, check_k3_arms, check_kda_carry_regstate_symbols, check_kda_chunk,
    check_kda_conv_step_db, check_kda_intra_wave_items_symbols, check_kv_encoding,
    check_materialized_residual_input, check_mla_nope_arm, check_mla_v2_sv_raw_symbols,
    check_moe_ep_symbols, check_moe_gemma_arms, check_moe_pf_a4w4, check_packed_family_kv_encoding,
    check_packed_prefill_abi, check_packet_pairing_stamp, check_prefill_geometry,
    check_prefill_object, check_qwen_gdn_arms, check_sparse_fp8_object, check_sparse_fp8_packet,
    check_xalltoall_heads, check_xargmax_capacity, elf_symbol_u32, first_op_in,
    graph_phase_xreduce_segments, l2_pairing_refusal, log_gate_hier_status,
    packet_decode_arm_requirements, packet_prefill_arm_requirements, read_attn_res_f32mix_object,
    read_kda_carry_regstate_object, read_kda_intra_wave_items_object, required_gemv_m,
    required_k3_op, required_kda_chunk, required_kda_conv_step_db, required_kv_op,
    required_moe_pf_a4w4, required_moe_pf_accum, required_qwen_gdn_op, resolve_flash_object_load,
    sparse_fp8, BF16_KV_OPS, FP8_KV_OPS, FP8_KV_SYM, FP8_WEIGHT_OPS, GATE_HIER_SYM, GEMM_GROUP_LDS,
    KDA_CARRY_KEYFEED_MARKERS, KDA_CARRY_REGSTATE_LDS, KDA_CHUNK_QPRE_SYM,
    KDA_CONV_STEP_DB_REPLACED_OPS, KDA_FAMILY_SEG_SYM, KDA_WU_LEAN_LDS, KDA_WU_LEAN_MARKERS,
    L2_DISPATCH_SYM, MLA_PF_V2_FP8_SYM, MLA_PF_V2_SYM, MOE_ENC_MXFP4, MOE_GEMMA_OPS,
    MOE_GEMMA_PF_OPS, PACKED_PREFILL_ABI_SYM, PACKED_PREFILL_BAND_SYM,
    PACKED_PREFILL_KDA_CHUNK_SEG_SYM, PACKED_PREFILL_KDA_SEG_SYM, PACKED_PREFILL_MLA_FLASH_SEG_SYM,
    PACKED_PREFILL_MLA_NOPE_SYM, PACKED_PREFILL_MLA_NORM_SEG_SYM, XR_ATTNRES_RESOURCE_SYM,
    XR_ATTNRES_SEG_SYM, XR_TAGGED_SYM,
};
pub use object::{mla_pf_v2_enabled, object_name, symbol_name, Phase, PrefillArm, Sched, Variant};

/// u32 slots per counter (`PLOW_CTR_STRIDE`), i.e. one 128 B cache line.
const CTR_STRIDE_U32: usize = 32;

/// DOUBLE-BUFFER the counter/cursor banks so the per-dispatch zeroing overlaps
/// GPU execution instead of standing in front of it. `--amd-ctr-dbuf false` /
/// `PLOW_CTR_DBUF=0` reverts to the single bank cleared synchronously before
/// every launch.
///
/// The measured case for it, on this box (MI300X, Gemma-4-12B fp8, ctx 4096,
/// `PLOW_DSTEP_LOG=1`): the synchronous `rearm` is **56 µs of the 11.69 ms
/// token**, 0.48%, and it is 57% of the entire host phase (99 µs, 0.85%).
/// It costs that much because the clear is two blocking
/// `hsa_amd_memory_async_copy` round trips over `n_counter * 128 B`, and it
/// sits between "host has staged this token" and "the GPU may start".
///
/// The alternative the review priced — a kernel prologue that self-clears —
/// removes the same 56 µs from the host but ADDS ~2 µs to the GPU critical
/// path and needs a kernel/ABI change. This needs neither: the copy still
/// happens, it just happens while 304 CUs are busy, over the SDMA engine that
/// the persistent megakernel does not contend for.
fn ctr_dbuf() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| crate::config::RuntimeConfig::get().amd.ctr_dbuf)
}

/// `sizeof(PlowTraceRec)` (`runtime/common/dev_isa.h`, static-asserted at 40).
/// One record per (workgroup, packet), slotted at `stream_ofs[cu] + pc`.
const TRACE_REC_BYTES: usize = 40;

/// Wave-class 8 is `PLOW_WG_WAVES` = 8 waves of 64.
const WG_THREADS_8: u32 = Phase::Prefill.interpreter_threads();
/// The flash object is built 4-wave. Dispatching it at 512 threads is an
/// `INVALID_ISA`, not a slowdown.
const WG_THREADS_4: u32 = Phase::Flash.interpreter_threads();

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct AmdOwnedRange {
    pub name: String,
    pub address_space: &'static str,
    pub start: u64,
    pub end: u64,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct AmdOverlapRankEvidence {
    pub rank: usize,
    pub queue_count: usize,
    pub prefill_ranges: Vec<AmdOwnedRange>,
    pub decode_ranges: Vec<AmdOwnedRange>,
    pub prefill_queue_ids: Vec<u64>,
    pub decode_queue_ids: Vec<u64>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct AmdOverlapCapability {
    pub scratch_isolated: bool,
    pub queue_isolated: bool,
    pub overlap_safe: bool,
    pub queue_scope: &'static str,
    pub queue_count: usize,
    pub per_xcd_queues: bool,
    pub ranks: usize,
}

fn ranges_overlap(a: &AmdOwnedRange, b: &AmdOwnedRange) -> bool {
    a.address_space == b.address_space && a.start < b.end && b.start < a.end
}

pub fn derive_overlap_capability(ranks: &[AmdOverlapRankEvidence]) -> AmdOverlapCapability {
    let scratch_isolated = !ranks.is_empty()
        && ranks.iter().all(|rank| {
            !rank.prefill_ranges.is_empty()
                && !rank.decode_ranges.is_empty()
                && !rank
                    .prefill_ranges
                    .iter()
                    .any(|a| rank.decode_ranges.iter().any(|b| ranges_overlap(a, b)))
        });
    let queue_isolated = !ranks.is_empty()
        && ranks.iter().all(|rank| {
            rank.queue_count >= 2
                && !rank.prefill_queue_ids.is_empty()
                && !rank.decode_queue_ids.is_empty()
                && !rank
                    .prefill_queue_ids
                    .iter()
                    .any(|id| rank.decode_queue_ids.contains(id))
        });
    let queue_count = ranks.iter().map(|rank| rank.queue_count).min().unwrap_or(0);
    AmdOverlapCapability {
        scratch_isolated,
        queue_isolated,
        overlap_safe: scratch_isolated && queue_isolated,
        queue_scope: "global_per_rank",
        queue_count,
        per_xcd_queues: false,
        ranks: ranks.len(),
    }
}

/// Host dispatch semantics for ordered segments and device-side XCD queues.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ProgramDispatch {
    /// Legacy placed blob: `seg` was the XCD and there is one host launch.
    L2Domains(u32),
    /// Current placed blob: every ordered segment owns one queue per XCD.
    L2Segments {
        domains: u32,
        segments: usize,
    },
    WaveSegments(usize),
}

impl ProgramDispatch {
    pub(crate) fn classify(l2_domains: u32, n_segments: usize, queue_windows: usize) -> Self {
        if l2_domains == 0 {
            return Self::WaveSegments(n_segments);
        }
        if queue_windows == n_segments.saturating_mul(l2_domains as usize) {
            return Self::L2Segments {
                domains: l2_domains,
                segments: n_segments,
            };
        }
        Self::L2Domains(l2_domains)
    }

    pub(crate) fn launches(self) -> usize {
        match self {
            Self::L2Domains(_) => 1,
            Self::L2Segments { segments, .. } => segments,
            Self::WaveSegments(n) => n,
        }
    }
}

use crate::asset::checkpoint::{prefetch_depth, prefetch_threads};

mod decode_prefill;
mod dispatch;
mod kernel_args;
mod load;
mod packed_helpers;
mod route_plan;
mod weights;

use kernel_args::*;
use packed_helpers::*;
pub(crate) use packed_helpers::{
    chunk_steps_over, kv_span_table, rowsplit_chunk_prog, KvSpan, DEFERRED_TOKEN_MAX_STEPS,
};
pub use packed_helpers::{ChunkStep, TpBind};
pub use route_plan::derive_segments;
use route_plan::*;
pub(crate) use weights::LAUNCH_ROWS;
use weights::*;
pub use weights::{plan_chunks, plan_chunks_capped, plan_chunks_cfg};
pub(super) use weights::{resident_moe_scales, shuffle_moe_weight_16x32};

mod mixed_step;
mod prefix;
mod selected_routes;
mod shared_prefix;
pub use selected_routes::SelectedRouteManifest;
mod token_batch;

/// The AMD serving engine.
pub struct AmdEngine {
    selected_routes: SelectedRouteManifest,
    mixed_step: Option<mixed_step::MixedAmdStep>,
    /// The unified token-batch route. A SECOND instance of the same type on a different code
    /// object: `interp_tokbatch_gq.elf`, spans covering `[0, M)`, no decode prefix. Never
    /// loaded beside `mixed_step` — they are alternatives for one (backend, family) pair, and
    /// a build that armed both would double the resident executables to measure neither.
    token_batch_step: Option<mixed_step::MixedAmdStep>,
    be: Arc<HsaBackend>,
    arch: String,
    n_cu: u32,
    progs: Vec<AmdProg>,
    /// Index of the WIDEST decode rung.
    decode: usize,
    /// THE DECODE BATCH LADDER (`PLOW_DECODE_BATCH_LADDER`): the program index of every
    /// [`packet::devbuild::ProgramRole::DecodeRung`], ascending by width, all sharing ONE
    /// tensor table sized at the widest. One entry without a ladder.
    decode_ladder: Vec<usize>,
    /// THE PREFILL BUCKET LADDER: the program index of every
    /// [`packet::devbuild::ProgramRole::PrefillBucket`], ascending by width. Packed siblings
    /// and token-batch bodies are prefill-WIDTH programs but are not rungs, so they are not
    /// here; they are reached by role from the bucket they serve.
    prefill_ladder: Vec<usize>,
    /// `PLOW_AMD_DECODE_DENSE_EXACT`: the dense-exact rung of every ladder width, ascending, and
    /// the DSA selection width it stands in for. Empty unless armed.
    dense_exact_ladder: Vec<usize>,
    dense_exact_select: u32,
    /// Per program: the bucket's [`ProgramRole::RowSplitSibling`], if the packet carries one.
    rowsplit_sibling: Vec<Option<usize>>,
    /// Per program: a row-split sibling on the row-band arm (no head all-to-all).
    rowband_sibling: Vec<bool>,
    /// Per program: a `PLOW_GLM_DSA_PF_A2A` sibling (pooled interpreter selection feeding the
    /// gather flash object; no native sparse route needed).
    a2a_sibling: Vec<bool>,
    /// `--rowband` as read at engine build. Serve-start only: with it off the packet's
    /// full-width twins were never bound, so the siblings must never be dispatched either.
    rowband_on: bool,
    /// The serving model's bucket-demand counters (unobserved until `observe_buckets`).
    buckets: Arc<crate::obs::bucket::BucketDemand>,
    devp: Vec<DeviceMem>,
    /// Owner of the one allocation the ordinarily-allocated tensors are carved
    /// out of; `devp` then holds **views** into it. Unlike the CUDA side, this
    /// wins on BOTH axes, measured on 8×MI355X loading Kimi-K3 TP8 (5408 carved
    /// tensors per rank, 22.84 GiB of named weights):
    ///
    /// | | slab | per-tensor |
    /// |---|---|---|
    /// | peak VRAM per card | 204 579 MiB | 205 904 MiB |
    /// | `alloc_ms`, named tensors | 96–266 | 6410–8802 |
    /// | wall, named tensors | 6.0–6.7 s | 13.0–16.7 s |
    ///
    /// **Memory: 1325 MiB per card, 10.35 GiB across the eight.** ROCr reports a
    /// 4 KiB granule and then ignores it — under 2 MiB it hands back the next
    /// POWER OF TWO with a 32 KiB floor, at or above 2 MiB it rounds to a 2 MiB
    /// multiple. A 1.4 MiB expert projection commits 2 MiB, 42.9% lost; a 12 KiB
    /// norm vector commits 32 KiB. One allocation pays that rounding once.
    ///
    /// **Time: ~7–8.5 s of driver time per rank, halving this phase.** This one
    /// contradicts the obvious microbenchmark, so do not re-derive it from one:
    /// 737 uniform 30 MiB allocations on an IDLE card cost 8.8 ms total, which
    /// says the call is nearly free and is why the first version of this comment
    /// claimed the slab was memory-only. The real load is not that shape — 5408
    /// unevenly sized tensors interleaved with 168 GiB of expert buffers, eight
    /// ranks against one driver — and there the per-call cost is three orders of
    /// magnitude worse. Measure this on the model, never in isolation.
    ///
    /// The packed-expert buffers are unaffected (`alloc_ms` ~1.5–2.1 s either
    /// way): `bind_packed_experts` already carves all of a layer's experts out
    /// of two allocations, which is this same trick applied earlier.
    ///
    /// Views never free, so this owner must outlive them; both live on this
    /// struct, and a view's `Drop` is a no-op, so field order cannot matter.
    ///
    /// `PerTensor` when the single allocation was refused and the loader fell
    /// back to per-tensor allocation — a fragmented card can decline one big
    /// block and still satisfy many small ones. The `Vmm` arm (lazy commit
    /// overlapped with the upload, as `exec::gpu`) is **opt-in** here
    /// (`PLOW_WEIGHT_VMM=1`) until it is measured on AMD hardware — see
    /// `asset::checkpoint::weight_vmm_amd_enabled`.
    _weight_slab: WeightSlab,
    d_tens: DeviceMem,
    tensor_names: Vec<String>,
    /// Per-MoE-layer PACKED expert buffers (weights, then block scales). Never
    /// read through here — the packet reaches them only through the addresses in
    /// `expert_weight_table`/`expert_scale_table` — but they are owning handles,
    /// so dropping them would free the memory those tables point at.
    _expert_bufs: Vec<DeviceMem>,

    /// Per-(workgroup, packet) `PlowTraceRec` buffer for the widest program,
    /// allocated only when `PLOW_TRACE_RAW` is set. The interpreter treats a
    /// null `trace` pointer as "tracing off" and then does not even read the
    /// clock, so an untraced build pays nothing for this field being here.
    ///
    d_trace: Option<DeviceMem>,
    trace_bytes: usize,
    /// Extent of the last program dispatched into `d_trace`.
    trace_write_bytes: Cell<usize>,

    k_prefill: HsaKernel,
    k_decode: HsaKernel,
    /// Packet-paired interpreter containing only FlashMlaDecode+MlaMergeFold.
    k_decode_mla: Option<HsaKernel>,
    k_kda_decode_fused: Option<HsaKernel>,
    k_kda_decode_wide: Option<HsaKernel>,
    k_hc_mix: Option<HsaKernel>,
    k_router: Option<HsaKernel>,
    /// The (program, segment) of the last launched signalling router: its next interpreter
    /// segment launches without the queue barrier.
    router_signal_seg: Option<(usize, usize)>,
    k_hc_aiter: Option<[HsaKernel; 3]>,
    /// `PLOW_AMD_XR_NATIVE`: `plow_xr_native` from `xr_native_gfx950.elf`.
    k_xr_native: Option<HsaKernel>,
    /// `PLOW_AMD_ROUTER_NATIVE`: `plow_moe_router_gemm` / `_topk` from the gfx950 MoE adapter.
    k_router_native: Option<[HsaKernel; 2]>,
    /// `PLOW_AMD_ROUTER_FUSED`: `plow_moe_router_fused` and its zeroed per-tile counters.
    k_router_fused: Option<(HsaKernel, DeviceMem)>,
    /// `PLOW_AMD_LT_FUSE`: `plow_glm_inproj_partial` / `_reduce` and their f32 split-K scratch.
    k_inproj: Option<[HsaKernel; 4]>,
    d_inproj: Option<DeviceMem>,
    k_moe_w8a8_dec: Option<[HsaKernel; 3]>,
    k_grouped_moe_glu: Option<HsaKernel>,
    k_grouped_moe_down: Option<HsaKernel>,
    k_kda_chunk_intra_cached: Option<HsaKernel>,
    k_kda_chunk_intra_wave_items: Option<HsaKernel>,
    k_kda_chunk_carry_regstate: Option<HsaKernel>,
    k_kda_key_factor_wu: Option<HsaKernel>,
    k_kda_key_factor_carry: Option<HsaKernel>,
    /// One reusable `[hi | lo]` BF16 key-factor pair, sized for the widest eligible program.
    _kda_key_factor_scratch: Option<DeviceMem>,
    _moe_dec_pair_ctr: Option<DeviceMem>,
    k_kda_chunk_wu_lean: Option<HsaKernel>,
    k_gemm_group: Option<HsaKernel>,
    k_mla_pf_dense: Option<HsaKernel>,
    k_mla_pf_gather: Option<HsaKernel>,
    /// `PLOW_DSA_PF_MIN_CTX`: this chunk's sparse rung runs dense (selection Nop'd).
    dsa_pf_dense_chunk: bool,
    k_kda_chunk_wu_lean_keys: Option<HsaKernel>,
    k_kda_chunk_carry_keyfeed: Option<HsaKernel>,
    k_kda_spans: KdaSpansKernels,
    /// `PLOW_AMD_RIDER_KDA`: the rider chain object (`plow_kda_rider_v1`).
    k_kda_rider: Option<HsaKernel>,
    /// `PLOW_AMD_SNAP_KERNEL`: the batched copy object and its piece tables (two halves).
    k_copy_pairs: Option<HsaKernel>,
    copy_pieces: Option<(DeviceMem, HsaPinned, usize)>,
    copy_flip: bool,
    /// The lean Wu's `[hi | lo]` scaled-key pair for the key-fed carry.
    _kda_keyfeed_scratch: Option<DeviceMem>,
    /// `PLOW_KDA_CARRY_SPLIT`: the segment, combine and fix kernels, their scratch and the
    /// segment cap.
    k_kda_carry_split: Option<[HsaKernel; 3]>,
    /// `PLOW_KDA_CARRY_MULTI`: the multi-span carry kernel.
    k_kda_carry_multi: Option<HsaKernel>,
    _kda_carry_split_scratch: Option<DeviceMem>,
    kda_carry_split_scratch: u64,
    kda_carry_split_max: u32,
    k_moe_stage1_mxfp4: Option<HsaKernel>,
    k_moe_stage1_a4_quant: Option<HsaKernel>,
    /// The GEMM and its kernarg bytes (sorted-A4 or token-gather ABI).
    k_moe_stage1_a4_reuse: Option<(HsaKernel, usize)>,
    _moe_stage1_a4_scratch: Option<DeviceMem>,
    k_moe_stage2_mxfp4: Option<HsaKernel>,
    k_moe_combine: Option<HsaKernel>,
    /// GLU, down (W8A16), GLU, down (W8A8), fused-combine down (W8A8) of `moe_fp8_pf_gfx950.elf`.
    k_moe_fp8_pf: Option<[HsaKernel; 5]>,
    /// The f32-mix AttnRes object and the workgroup size it advertises.
    k_attn_res_f32mix: Option<(HsaKernel, u32)>,
    k_moe_ep_align: Option<HsaKernel>,
    k_moe_ep_stage2: Option<HsaKernel>,
    k_moe_ep_combine: Option<HsaKernel>,
    /// Spill-free interpreter containing only marked XReduceTwoShot segments.
    k_xreduce_wave_rs: Option<HsaKernel>,
    k_mla_materialize_pack: Option<HsaKernel>,
    k_mla_materialized_prefill: Option<HsaKernel>,
    sparse_mla: Option<amd_sparse_mla::SparseMla>,
    sparse_mla_decode: Option<amd_sparse_mla::SparseMlaDecode>,
    mla_bf16: Option<amd_mla_bf16::PersistentMla>,
    index_fp8: Option<amd_index_fp8::Indexer>,
    index_fp8_prefill: Option<amd_index_fp8_prefill::Indexer>,
    moe_aiter: Option<amd_moe_aiter::MoeAiter>,
    index_tp: Option<amd_index_tp::IndexTp>,
    gemm_lt: Option<amd_gemm_lt::GemmLt>,
    gemm_blk: Option<amd_gemm_blk::GemmBlk>,
    gemma4_glu: Option<amd_gemma4_glu::Gemma4Glu>,
    mla_fold: Option<amd_mla_fold::MlaFold>,
    k_xaudit: Option<HsaKernel>,
    k_state_clear: Option<HsaKernel>,
    k_token_capture: Option<HsaKernel>,
    d_token_ring: Option<DeviceMem>,
    /// Task-13: low-rung decode tier ladder, ascending (max_rung, kernel).
    decode_tiers: Vec<(u32, HsaKernel)>,
    k_flash: Option<HsaKernel>,
    /// `PLOW_SEG_ALT_DIR` twins of `k_prefill` / `k_flash` for `PLOW_SEG_GEOM` `alt` segments.
    k_prefill_alt: Option<HsaKernel>,
    k_flash_alt: Option<HsaKernel>,
    k_mla_small: Option<HsaKernel>,
    k_mla_split: Option<HsaKernel>,
    /// Dedicated scratch-free gfx950 V2+SV interpreter for pure bf16 MLA-flash segments.
    k_mla_v2_sv_raw: Option<HsaKernel>,
    k_packed_mla_norm: Option<HsaKernel>,
    k_packed_mla_flash: Option<HsaKernel>,
    /// The `_tb` twins with the slot-band resolver, for token-batch body programs.
    k_packed_mla_norm_tb: Option<HsaKernel>,
    k_packed_mla_flash_tb: Option<HsaKernel>,
    k_packed_kda: Option<HsaKernel>,
    k_xr_attnres: Option<HsaKernel>,
    packed_prefill_dense: bool,
    packed_prefill_prefill_abi: bool,
    sched_prefill: Sched,
    sched_decode: Sched,
    _modules: Vec<Module>,

    /// Pinned copy of the decode program's instructions, patched in place so
    /// the per-step slice upload is contiguous in PINNED memory.
    h_inst: HsaPinned,
    /// Pinned scalar staging. `hsa_amd_memory_lock` is syscall-class; the
    /// reference driver measured that pinning per step "cost more than the
    /// whole forward pass", so every hot-path transfer uses pre-pinned memory.
    h_scalar: HsaPinned,
    /// Pinned zero page for the counter/cursor re-arm.
    h_zero: HsaPinned,
    /// TP: pinned readback of this rank's xctr gates plus the status line after them.
    h_xctr: Option<HsaPinned>,
    /// Pinned staging for a prefill program's whole instruction array.
    h_pf_inst: HsaPinned,
    /// Persistent device and pinned-host storage for ragged packed-prefill metadata. Sized once
    /// for the widest compiled prefill rung; staging performs no allocation.
    d_prefill_spans: DeviceMem,
    d_prefill_parked: DeviceMem,
    h_prefill_meta: HsaPinned,
    /// The staged spans' `PlowKvSpan` table for the host-launched sparse chain (TP indexer
    /// kernargs point at it; the AITER sparse route walks `packed_spans` on the host).
    d_kv_spans: DeviceMem,
    h_kv_spans: HsaPinned,
    packed_spans: Vec<PrefillSpan>,
    /// The shared `PlowTokenBatch` descriptor + arrays for slot-band body steps; allocated only
    /// when the blob carries body programs.
    d_token_batch: Option<DeviceMem>,
    h_token_batch: Option<HsaPinned>,
    prefill_span_capacity: usize,
    prefill_row_capacity: usize,
    packed_prefill: Option<PackedPrefillBinding>,
    d_state_clear: Option<DeviceMem>,
    n_state_clear: u32,
    /// Pristine host copy of each program's instructions. Prefill patching
    /// rebuilds from these every chunk: `c0` changes per chunk, so patches must
    /// not accumulate.
    pf_src: Vec<Vec<DevInst64>>,

    kvrow: Vec<u32>,
    /// KV-append sites whose write row is `i[2]`, not `i[3]` — GLM-5.2's latent
    /// `RmsNorm` half. Empty for every packet that declared its own sites.
    kvrow_i2: Vec<u32>,
    kvrow_span: Option<(usize, usize)>,
    /// LIVE-`kv_len` MLA split policy (`PLOW_MLA_NS_LIVE`): the decode program's
    /// `i[4]` split sites, their contiguous span, the count the emitter baked,
    /// and the count currently resident on the device. `None` when the knob is
    /// off or the program is not a plain dense MLA decode — see
    /// [`derive_mla_nsplit`].
    mla_nsplit: Option<MlaNsplit>,
    t_ids: Option<usize>,
    t_pos: Option<usize>,
    t_kvlen: Option<usize>,
    /// `in.pf_term`: the packed tail's per-span terminal rows (`packed_terms`).
    t_pf_term: Option<usize>,
    /// `in.parked`, the per-row SKIP mask (non-zero = park). Present only on a sequence-rows
    /// (batched-decode) blob; `None` means every row always participates.
    t_active: Option<usize>,
    t_logits: Option<usize>,
    max_ctx: usize,
    /// What this rank's device can back, so the mux admits on KV bytes and not on free
    /// slots alone. `None` when the driver would not report free memory at load.
    kv_admission: Option<crate::sched::admission::KvBudget>,

    weights_bound: bool,
    /// Decode batch — the number of sequences one decode dispatch advances.
    ///
    /// Derived from `in.kvlen`, which the compiler sizes at `batch * 4` bytes,
    /// NOT from the decode program's `t`. The two agree on a well-formed blob
    /// and the tensor is the one the kernel actually indexes, so a disagreement
    /// should surface as a bind-time error rather than as every sequence past
    /// the first reading a length nobody wrote.
    batch: usize,
    /// Host mirror of the device tensor-pointer table, so a KV rebase is one
    /// edit + one upload instead of a read-modify-write off the device.
    tens_table: Vec<u8>,
    tensor_bindings: TensorBindings,
    /// `(tensor index, per-sequence byte stride)` for every `kv.*` buffer.
    ///
    /// The cache is allocated `[batch][kv_head][ring][hd]` (`devgen`
    /// `b.tensor("kv.{l}.k", db * ...)`), so sequence `s`'s block is exactly
    /// `s * bytes/batch` in and a base-pointer shift addresses it exactly.
    /// That is what lets the SINGLE-SEQUENCE prefill program fill any slot: it
    /// writes with the legacy `hh * out_stride + row` formula, which is
    /// sequence 0's block relative to whatever base the pointer table holds.
    kv_slot_stride: Vec<(usize, u64)>,
    /// Which sequence slot the KV pointers are currently rebased onto.
    kv_slot: usize,
    /// `PLOW_AMD_RAGGED_SEAMS`: per `@band{t}` FAMILY, the band rows those views are currently
    /// bound for (absent = the load-time `t / tp` binding).
    ///
    /// Keyed by `t`, NOT by program. The views live in the one global `tens_table`, and
    /// [`ragged_band_views`] finds them by the name tag `@band{t}` — so every program of the same
    /// bucket rows shares them, the row-split sibling included. Keying this by program let a
    /// ragged ordinary chunk rebind the shared views and record it under its own key; the sibling
    /// then found no entry of its own, assumed the load-time binding, and skipped the restore —
    /// running all eight bands on the ragged chunk's base addresses. In bounds, no fault, and
    /// wrong until the server died.
    band_rows_bound: std::collections::HashMap<u32, u32>,
    /// `(tensor, per-slot bytes)` for the CARRIED recurrent state — KDA `state`
    /// and `conv_state`, per-slot strided, `blkres` excluded for the reason
    /// [`AmdEngine::begin_slot`] gives. This is what a prefix snapshot copies.
    carried_slot: Vec<(usize, u64)>,
    /// Per-slot snapshot of recurrent state and sliding KV at a prefix boundary.
    prefix_snap: Vec<Option<DeviceMem>>,
    prefix_regions: Option<Vec<prefix::Region>>,
    prefix_clone: Option<Vec<prefix::CloneSpan>>,
    prefix_rows: Vec<u32>,
    prefix_used: Vec<u64>,
    prefix_tick: u64,
    /// `(alternate bank, legacy bank, bytes)` for the B1 KDA conv-window ping-pong arm.
    kda_conv_bank_pairs: Vec<(u64, u64, u64)>,
    /// Legacy prefill updates only bank 0; a set bit requires one bank0→bank1 mirror before
    /// decode selects a source by absolute-position parity.
    kda_conv_alt_stale: Vec<bool>,
    /// VMM-backed FULL-attention KV, or `None` for the flat allocation.
    ///
    /// The tensor table still holds ONE base per `kv.{l}.{k,v}` and
    /// [`AmdEngine::kv_rebase`] still shifts it by `slot * bytes/batch` — the
    /// base is simply a VA reservation instead of a `hsa_amd_memory_pool_allocate`
    /// result, and physical granules are mapped at each sequence's decode
    /// frontier. No block table, no per-block indirection, no kernel change.
    vmm: Option<VmmKv>,
    shared_prefix: Option<shared_prefix::SharedPrefix>,
    kv_image: Option<plow_asset::live_kv::Manifest>,
    kv_image_key: Option<String>,
    kv_image_has_drafter: bool,
    /// `(blocks, i[8])` of the last lm_head found — the fields that differ
    /// between two packets whose op and operands are identical.
    lm_detail: std::cell::RefCell<Option<(u16, [u32; 8], usize, Vec<u16>)>>,
    /// Pristine stream per program, for the scheduling diagnostic above.
    pf_stream: Vec<Vec<packet::dev::StreamEnt>>,

    /// This rank's place in its TP group, or `None` for single-GPU. Drives the
    /// four cross-GPU kernarg fields; the peer bindings it implies were made at
    /// load.
    tp: Option<TpBind>,

    /// Host-side accounting of segmented dispatch: enqueue time proves the host
    /// is NOT in the loop between segments; drain time is the GPU running every
    /// segment back to back.
    pub seg_enq_us: f64,
    pub seg_drain_us: f64,
    pub seg_launches: u64,
    /// PLOW_AMD_LT_CONCURRENT: (program, segment) of the last decode segment enqueued and the
    /// (output, input) addresses of the hipBLASLt segments queued since the last barrier packet.
    lt_group: (Option<(usize, usize)>, Vec<(u64, u64)>),

    /// A/B CONTROL, not a tuning knob (`PLOW_SEG_WINDOW=0`). Clears
    /// `PlowProgram::seg_ofs`, so the interpreter falls back to scanning each
    /// CU's whole stream and filtering on `seg` — the pre-window behaviour.
    ///
    /// It exists because the two arms must be compared in ONE process against
    /// ONE code object: rebuilding to compare would confound the measurement
    /// with a different build, and a 31 GB weight load per arm prices the
    /// comparison out. Both arms must produce IDENTICAL tokens; if they do not,
    /// the window is wrong and no timing from either arm means anything.
    seg_window: bool,
}

/// Rows [`AmdEngine::prefill_map_ahead`] ensures after a chunk whose last written row is
/// `end - 1`: `end + 1` for the decode that follows (`frontier + 1`), and `next_end` for the
/// same prompt's next chunk. `None` when neither applies or the chunk ends at `max_ctx`.
fn map_ahead_rows(end: u32, decode: bool, next_end: Option<u32>, max_ctx: usize) -> Option<u32> {
    if end as usize >= max_ctx {
        return None;
    }
    decode.then_some(end + 1).max(next_end)
}

fn discover_lowrung_tiers(hsaco_dir: &Path, object: &str) -> Option<String> {
    let mut tiers = std::fs::read_dir(hsaco_dir)
        .ok()?
        .filter_map(|entry| {
            let entry = entry.ok()?;
            let name = entry.file_name();
            let width = name
                .to_str()?
                .strip_prefix("lowrung")?
                .parse::<u32>()
                .ok()?;
            let dir = entry.path();
            (width > 0 && dir.join(object).is_file()).then_some((width, dir))
        })
        .collect::<Vec<_>>();
    tiers.sort_by_key(|(width, _)| *width);
    (!tiers.is_empty()).then(|| {
        tiers
            .iter()
            .map(|(width, dir)| format!("{}:{width}", dir.display()))
            .collect::<Vec<_>>()
            .join(",")
    })
}

fn select_vmm_kv(configured: Option<bool>, required: bool) -> bool {
    configured.unwrap_or(required)
}

struct TensorSlabLayout {
    offsets: Vec<Option<u64>>,
    bytes: u64,
    resident_bytes: u64,
}

fn tensor_slab_layout(
    tensors: &[DevTensor],
    owned: impl Fn(usize, &str) -> bool,
    weights_only: bool,
) -> TensorSlabLayout {
    let mut layout = TensorSlabLayout {
        offsets: vec![None; tensors.len()],
        bytes: 0,
        resident_bytes: 0,
    };
    for (id, tensor) in tensors.iter().enumerate() {
        if !owned(id, &tensor.name) {
            continue;
        }
        let bytes = slab_carve(tensor.bytes);
        layout.resident_bytes += bytes;
        if !weights_only || packet::names::is_checkpoint_weight(&tensor.name) {
            layout.offsets[id] = Some(layout.bytes);
            layout.bytes += bytes;
        }
    }
    layout
}

impl TensorSlabLayout {
    fn check_available(&self, available: u64) -> Result<()> {
        if self.resident_bytes > available {
            return Err(RuntimeError::Rejected(format!(
                "AMD unallocated tensor storage requires {} bytes, but only {available} bytes are available after KV mapping; re-emit with fewer decode slots or a lower max_ctx",
                self.resident_bytes
            )));
        }
        Ok(())
    }

    fn check_capacity(&self, capacity: u64, committed_kv: u64) -> Result<()> {
        if capacity == 0 {
            return Ok(());
        }
        let required = self
            .resident_bytes
            .checked_add(committed_kv)
            .ok_or_else(|| {
                RuntimeError::Rejected(
                    "AMD resident tensor storage exceeds the address space".into(),
                )
            })?;
        if required > capacity {
            return Err(RuntimeError::Rejected(format!(
                "AMD tensor storage requires at least {required} bytes after KV mapping, but device capacity is {capacity} bytes; re-emit with fewer decode slots or a lower max_ctx"
            )));
        }
        Ok(())
    }
}

/// Reinterpret a POD slice as bytes. The blob's tables are `#[repr(C)]` mirrors
/// of the C structs, so their in-memory form IS the wire form.
fn as_bytes<T: Copy>(v: &[T]) -> &[u8] {
    // SAFETY: `T` is a `#[repr(C)]` POD mirror (`DevInst64`, `StreamEnt`,
    // `Wait`, `u32`) whose every bit pattern is valid, and the slice is live.
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }
}

/// The kernarg block is the `DevProgram` struct's own bytes — which is what the
/// kernarg-ring memcpy copies. `dev_isa.h` static-asserts the size and
/// `packet::dev_abi` pins the Rust mirror against the C header.
fn kernarg_bytes(p: &DevProgram) -> &[u8] {
    // `size_of`, NEVER a literal. This was hard-coded `128` and the struct grew
    // to 136 when `seg_ofs` was appended: the launcher then copied 128 bytes and
    // wrote the COv5 implicit block at `(args_size+7)&!7 == 128` — i.e. ON TOP of
    // `seg_ofs`, which the interpreter read as a device pointer. Every static
    // prefill died with `Memory access fault ... Reason: Unknown`, in BOTH arms of
    // the window A/B, because the implicit block's first word (grid dim) is
    // non-zero so the NULL fallback never triggered either.
    //
    // SAFETY: `DevProgram` is `repr(C)` and POD (u64/u32 only).
    unsafe {
        std::slice::from_raw_parts(
            p as *const DevProgram as *const u8,
            std::mem::size_of::<DevProgram>(),
        )
    }
}

#[cfg(test)]
mod tests;

/// The routed-expert NAME RESOLUTION, against synthetic checkpoints.
///
/// Three shipping spellings reach [`resolve_expert_names`], and the wrong answer
/// is SILENT: picking the block-fp8 arm for an mxfp4 checkpoint reads an E8M0
/// row as an f32 grid and gets a plausible count of plausible bytes. So each
/// spelling is pinned as the bytes a checkpoint would actually have — the tensor
/// names, the dtypes, and the shapes, all three taken from the real artifacts.
#[cfg(test)]
mod expert_name_tests;

#[cfg(test)]
mod slab_tests;
