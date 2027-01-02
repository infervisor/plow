//! NVIDIA CUDA execution for Hopper and Blackwell.
//!
//! Decode object selection, prefix caching and token-batch execution live in
//! dedicated modules. This engine owns device allocations, stream completion
//! and the serving slots shared by those paths.

use std::path::Path;
#[cfg(test)]
use std::path::PathBuf;
use std::sync::Arc;

use packet::dev::{DevInst64, DevOp, DevProgram, CTR_STRIDE, TENSOR_NONE16};

use crate::config::RuntimeConfig;

/// PX-1 packing measurement. Reads `RuntimeConfig::get().pf_packlog`.
fn pf_packlog_on() -> bool {
    RuntimeConfig::get().pf_packlog
}

/// Fixed cost of ONE prefill launch, in padded-row equivalents (measured on sm_120 / gemma-4-12B).
pub(crate) const PF_CHUNK_COST_ROWS: usize = 512;

/// The smallest rung of an ascending `ladder` holding `rows`; the widest when none does (0 when
/// the ladder is empty).
pub(crate) fn cover_rung(ladder: impl Iterator<Item = usize>, rows: usize) -> usize {
    let mut widest = 0;
    for t in ladder {
        if t >= rows {
            return t;
        }
        widest = t;
    }
    widest
}

use crate::asset::devblob::{DevBlob, DevProg};
use crate::device::cuda::{CudaBackend, CudaEvent, CudaStream, KernelFn, PinnedHost};
use crate::device::{Backend, DeviceMem, Module};
use crate::exec::tensor_bindings::{TensorBinding, TensorBindings};
use crate::memory::slab_carve as carve_bytes;
#[cfg(test)]
use crate::memory::SLAB_ALIGN;
use crate::{Result, RuntimeError};
use plow_asset::cubin::{self, Role};

fn check_norm_weight_offset(be: &CudaBackend, module: &Module, blob: &DevBlob) -> Result<()> {
    let expected = u32::from(
        blob.progs
            .iter()
            .flat_map(|p| &p.insts)
            .any(|d| d.op == DevOp::RmsNorm as u16 && d.i[7] == 1),
    );
    let actual = be
        .module_global_u32(module, "plow_norm_weight_offset")?
        .unwrap_or(0);
    if actual != expected {
        return Err(RuntimeError::Rejected(format!(
            "norm weight offset mismatch: packet requires {expected}, object provides {actual}"
        )));
    }
    Ok(())
}

fn inst_uses_non_pow2_kv_ring(d: &packet::dev::DevInst64) -> bool {
    let non_pow2 = |mask: u32| mask != u32::MAX && !mask.wrapping_add(1).is_power_of_two();
    if d.op == DevOp::HeadNormRope as u16 || d.op == DevOp::HeadNormRopeFp8 as u16 {
        d.i[7] != 0 && non_pow2(d.i[7])
    } else if d.op == DevOp::FlashDecode as u16 || d.op == DevOp::FlashDecodeFp8 as u16 {
        non_pow2(d.i[7])
    } else if d.op == DevOp::FlashPrefill as u16 || d.op == DevOp::FlashPrefillFp8 as u16 {
        non_pow2(d.fj[2])
    } else if d.op == DevOp::FlashMlaDecode as u16 || d.op == DevOp::FlashMlaPrefill as u16 {
        non_pow2(d.i[5])
    } else {
        false
    }
}

fn packet_needs_non_pow2_kv_ring(blob: &DevBlob) -> bool {
    blob.progs
        .iter()
        .flat_map(|p| &p.insts)
        .any(inst_uses_non_pow2_kv_ring)
}

fn role_uses_non_pow2_kv_ring(blob: &DevBlob, roles: Option<&SegmentRoles>, role_id: u8) -> bool {
    let Some(roles) = roles else {
        return packet_needs_non_pow2_kv_ring(blob);
    };
    roles.programs.iter().any(|pr| {
        let Some(prog) = blob.progs.get(pr.index) else {
            return false;
        };
        let ofs = &prog.gq_seg_ofs;
        pr.roles.iter().enumerate().any(|(seg, &r)| {
            r == role_id
                && ofs
                    .get(seg)
                    .zip(ofs.get(seg + 1))
                    .is_some_and(|(&lo, &hi)| {
                        prog.insts
                            .get(lo as usize..hi as usize)
                            .is_some_and(|s| s.iter().any(inst_uses_non_pow2_kv_ring))
                    })
        })
    })
}

fn gen_decode_uses_non_pow2_kv_ring(blob: &DevBlob, head_dim: Option<u32>) -> bool {
    blob.decode_progs().iter().flat_map(|p| &p.insts).any(|d| {
        (d.op == DevOp::FlashDecode as u16 || d.op == DevOp::FlashDecodeFp8 as u16)
            && head_dim.is_none_or(|hd| d.i[6] == hd)
            && inst_uses_non_pow2_kv_ring(d)
    })
}

fn check_kv_ring_mod_abi(
    be: &CudaBackend,
    module: &Module,
    needs_non_pow2: bool,
    what: &str,
) -> Result<()> {
    if needs_non_pow2 && be.module_global_u32(module, "plow_kv_ring_mod_abi")? != Some(1) {
        return Err(RuntimeError::Rejected(format!(
            "{what}: missing plow_kv_ring_mod_abi=1 required for non-power-of-two KV rings"
        )));
    }
    Ok(())
}

/// Whether `image` keeps the engine unstaged: a required object, an interpreter for this SM,
/// or an object that cannot be inspected (fail closed) must carry the staged-collective marker.
fn blocks_xr_capability(image: &[u8], want_sm: u32, required: bool, marker: &str) -> bool {
    let interpreter = cubin::inspect(image).map_or(true, |info| {
        info.sm == want_sm && info.entries.iter().any(|e| e.contains("PlowProgram"))
    });
    (required || interpreter) && cubin::global_u32(image, marker) != Some(1)
}

// Decide before any tensor view, TMA descriptor or library plan captures a partial address.
// Include optional interpreter siblings and segment objects conservatively: a stale optional
// object keeps the whole engine unstaged, even if its rung is not selected on this request.
fn xr_capability_unavailable(
    be: &CudaBackend,
    decode: &Module,
    prefill: Option<&InterpImage>,
    assets: &Path,
    blob: &DevBlob,
    raw: &[u8],
    want_sm: u32,
    roles: Option<&SegmentRoles>,
    marker: &str,
) -> Result<Option<String>> {
    if be.module_global_u32(decode, marker)? != Some(1) {
        return Ok(Some(format!("decode interpreter lacks {marker}=1")));
    }
    let check = |image: &[u8], source: String, required: bool| -> Option<String> {
        blocks_xr_capability(image, want_sm, required, marker)
            .then(|| format!("{source} lacks {marker}=1"))
    };
    if let Some(pf) = prefill {
        if let Some(reason) = check(&pf.image, pf.source.clone(), true) {
            return Ok(Some(reason));
        }
    }
    for section in blob
        .sections
        .iter()
        .filter(|s| s.kind == packet::devbuild::SECT_CUBIN)
    {
        if let Some(image) = raw.get(section.offset..section.offset + section.size) {
            if let Some(reason) = check(image, section.name.clone(), false) {
                return Ok(Some(reason));
            }
        }
    }
    let config = &RuntimeConfig::get().nv;
    let mut paths = vec![(assets.to_path_buf(), false)];
    if let Some(dir) = crate::asset::serve::objects_dir(assets) {
        paths.push((dir, false));
    }
    if let Some(path) = config.pf_seg_gemm_small.as_deref() {
        paths.push((path.into(), true));
    }
    for object in roles.into_iter().flat_map(|r| r.objects.values()) {
        paths.push((assets.join(&object.file), false));
    }
    let mut visited = std::collections::HashSet::new();
    while let Some((path, required)) = paths.pop() {
        let key = std::fs::canonicalize(&path).map_err(|source| RuntimeError::Io {
            path: path.clone(),
            source,
        })?;
        if !visited.insert((key, required)) {
            continue;
        }
        if path.is_dir() {
            for entry in std::fs::read_dir(&path).map_err(|source| RuntimeError::Io {
                path: path.clone(),
                source,
            })? {
                let entry = entry.map_err(|source| RuntimeError::Io {
                    path: path.clone(),
                    source,
                })?;
                let p = entry.path();
                if p.extension().is_some_and(|e| e == "cubin") {
                    paths.push((p, false));
                }
            }
        } else {
            let image = std::fs::read(&path).map_err(|source| RuntimeError::Io {
                path: path.clone(),
                source,
            })?;
            if let Some(reason) = check(&image, path.display().to_string(), required) {
                return Ok(Some(reason));
            }
        }
    }
    Ok(None)
}

fn dsa_decode_batch_required<'a>(progs: impl IntoIterator<Item = &'a DevProg>) -> bool {
    progs
        .into_iter()
        .flat_map(|p| &p.insts)
        .any(|d| d.op == DevOp::IndexSelect as u16 && d.i[3] != 0)
}

fn check_dsa_decode_batch_arm(required: bool, arm: Option<u32>) -> Result<()> {
    if required && arm != Some(1) {
        return Err(RuntimeError::Device(
            "batched DSA selection requires an NVIDIA object with plow_dsa_decode_batch_arm=1"
                .into(),
        ));
    }
    Ok(())
}

mod kv_blocks;
pub use kv_blocks::BlockServe as KvStoreHandle;
mod kv_image;
mod prefix;
use prefix::VmmServe;

mod decode_context;
mod decode_object;
use decode_object::{BoundDecodeObject, DecodeModule};
mod codec_tick;
mod control_sample;
mod decode_rung;
mod depth_pdl;
mod fish_depth;
mod pdl_common;
mod talker_pdl;
pub use codec_tick::{CodecTick, CodecTickState};
pub use fish_depth::{FishInfo, FishRow};
mod fp8_block;
mod gen_decode;
pub(crate) mod handoff;
pub(crate) mod handoff_aux;
pub(crate) mod handoff_causal;
pub(crate) mod handoff_provider;
mod mixed_step;
mod moe_lt;
mod native_decode;
pub(crate) mod p2p;
mod packed_terminal;
pub mod packet_exec;
pub mod rank;
mod riders;
mod row_decode;
mod segment_gates;
mod shared_tail;
pub mod spec;
mod spec_draft;
mod spec_serve;
pub use spec_serve::{SpecLimits, SpecRow, SpecTick};
mod token_batch;
use cublaslt::{CublasLtDecodeRoute, LibraryRoute};
use decode_rung::{
    decode_rung_index, decode_selection, effective_decode_widths, validate_cublaslt_ladder,
    validate_decode_ladder, validate_gen_decode_ladder, validate_moe_lt_ladder, DecodeRung,
    DecodeSelection,
};

/// The live-KV row layout the packet's cache writers declare (`live_kv::Cache::layout`); every
/// object that addresses KV must be compiled for it (`plow_kv_layout` / `plow_gen_kv_layout`).
pub(crate) fn packet_kv_layout(blob: &DevBlob) -> u32 {
    blob.with_packet_view(plow_asset::live_kv::emit)
        .ok()
        .and_then(|m| m.caches.iter().map(|c| c.layout).max())
        .unwrap_or(plow_asset::live_kv::LAYOUT_HEAD_MAJOR)
}

/// Whether the packet's full caches can be VMM-mapped block by block: a cache head smaller than
/// one granule cannot, and such a KV is small enough to keep resident.
pub(crate) fn live_kv_mappable(
    blob: &DevBlob,
    manifest: Option<&plow_asset::live_kv::Manifest>,
    granularity: u64,
) -> bool {
    let layout = match manifest {
        Some(m) => crate::memory::vmm::LiveKvLayout::from_manifest(blob, m),
        None => crate::memory::vmm::LiveKvLayout::from_blob(blob),
    };
    let hint = u64::from(RuntimeConfig::get().vmm_block_mib()) << 20;
    layout.is_ok_and(|layout| layout.geometry.block_bytes(granularity, hint).is_ok())
}

/// Parked ring slots one co-tenant reclaim step returns (under the engine mutex).
const RECLAIM_PARK_SLOTS: usize = 4;

/// `(max_ctx, batch)` the ring capacity rule reads: the live-KV manifest's, else the VMM prefix
/// layout's (a prefix packet without a LIVE manifest still has flat rings per slot).
pub(crate) fn ring_geometry(
    manifest: Option<&plow_asset::live_kv::Manifest>,
    prefix: Option<&crate::memory::vmm::VmmGeometry>,
) -> (Option<u32>, Option<u32>) {
    match (manifest, prefix) {
        (Some(m), _) => (Some(m.max_ctx), Some(m.batch)),
        (None, Some(g)) => (Some(g.max_ctx), Some(g.batch)),
        (None, None) => (None, None),
    }
}

/// Sliding rings committed per admitted slot instead of flat for every slot: explicit
/// configuration wins; otherwise on for demand-mapped KV (live allocation or the VMM prefix
/// store) once the flat rings would be a capacity tier of their own.
pub(crate) fn live_rings_for_capacity(
    configured: Option<bool>,
    demand_mapped: bool,
    max_ctx: Option<u32>,
    batch: Option<u32>,
) -> bool {
    // Gemma's flat sliding rings reach 40 GiB at B64; 128K B16 reaches 42 GiB total KV.
    configured.unwrap_or(
        demand_mapped
            && (max_ctx.is_some_and(|ctx| ctx >= 131_072)
                || batch.is_some_and(|batch| batch >= 64)),
    )
}

/// [`GpuEngine::admission_rows`]: `total` plus a decode `quantum`, and with unmasked packed
/// padding the `pad` rows (the widest bucket) a launch may charge past a prefilling prompt.
fn admission_rows(
    total: usize,
    prompt: usize,
    quantum: usize,
    pad: Option<usize>,
    max_ctx: usize,
) -> usize {
    let rows = total.saturating_add(quantum);
    pad.map_or(rows, |pad| rows.max(prompt.saturating_add(pad)))
        .min(max_ctx)
}

mod decode;
mod inspect;
mod interp_image;
mod load;
mod prefill;
mod role_validation;
mod seg_gemm;
mod staging;

use interp_image::*;
use role_validation::*;
use seg_gemm::small_gemm_segments;
use staging::*;
pub use staging::{DevSample, PfBatchReq, PrefillStep, LOGPROB_STATS_MAX};

/// One block per executor, 8 worker warps — `dev_isa.h` workgroup geometry.
const BLOCK: u32 = 256;
/// `plow_<arch>_gdn_ride` stages 8 V rows x 128 floats per warp.
const GDN_RIDE_SMEM: u32 = (BLOCK / 32) * 8 * 128 * 4;
/// Weight-upload staging chunk (pinned), as in the harness.
const STAGE: usize = 64 << 20;
/// Prefill dynamic-smem default: the union arena is the hd=256 flash tile,
/// 21312 floats = 83.25 KiB (`interp_sm120.cu` `PLOW_NV_PRE_A`, grown by the
/// T4 mma P·V Ps/m/l/corr staging). `PLOW_NV_SMEM_PF` overrides. Opt-in past
/// 48 KiB, so the launch always sets the attribute. Under-provisioning fails
/// the launch loudly (never silent), so a stale value here cannot corrupt.
const SMEM_PF: u32 = 21312 * 4;

use crate::asset::checkpoint::{is_checkpoint_tensor, Checkpoint};
use crate::memory::vmm::{WeightSlab, WEIGHT_SLAB_CHUNK};
use plow_asset::segment_roles::{ProgramRoles, SegmentObject, SegmentRoles};

/// The per-model GPU engine: packet decode programs sharing one KV cache and physical slots.
pub struct GpuEngine {
    be: Arc<CudaBackend>,
    f: KernelFn,
    grid: u32,
    smem: u32,
    /// Launch claim of a rung that does not run the grouped-MoE arm (`DecodeRung::group_arena`):
    /// the 164 KB ring costs 0.1 / 0.5 / 1.1 ms per step at B=1/2/4 when every rung carries it.
    smem_narrow: u32,
    /// The engine's single ordered device queue: every decode/prefill copy,
    /// memset, and launch is enqueued here. Decode retires with ONE
    /// `cuStreamSynchronize` per step; decode-loop prompt consumption
    /// ([`Self::consume_prompt`]) retires L launches with one sync.
    /// Steady-state serving performs no `cuCtxSynchronize` (plan gate). One
    /// stream by design: decode and prefill share mutable run state (`in.*`,
    /// activations, the GQ cursor), so overlapping streams would race until
    /// every in-flight command owns separate run-state storage.
    stream: CudaStream,
    /// The interpreter module: its own lifetime anchor (unloaded in `Drop`)
    /// AND the handle `trace_reset`/`trace_summary` read the device trace
    /// globals through. NOT `_module` — the leading-underscore convention in
    /// this file means "held for liveness only, never read", which is true of
    /// [`Sampler::_module`] and [`MultiStep::_module`] and false of this one.
    module: Arc<DecodeModule>,

    /// The prefill object's kernel + smem, and the uploaded bucket programs.
    /// `None`/empty when no `_pf` cubin is present — the mux then falls back to
    /// decode-only prompt consumption.
    f_pf: Option<KernelFn>,
    /// Segmented-prefill object pair (PLOW_PF_SEG_DIR); None = single-object prefill.
    seg_pf: Option<SegPf>,
    qwen_prefill: Option<crate::device::cuda::qwen_gdn::NativeGdn>,
    ple: Option<crate::text::qwen4_ple::Qwen4PleState>,
    t_ple_emb: Option<usize>,
    ple_stage: Option<PleStage>,
    /// The packet carries `act.mm_span` (bidirectional media spans): chunks must not split them.
    mm_spans: bool,
    /// An encoder-mode packet (`act.enc_out`, bidirectional): a prompt is one launch, never split.
    encoder: bool,
    packet_roles: [Option<PacketRole>; plow_asset::segment_roles::MAX_ROLE as usize],
    decode_packet_roles: Vec<u8>,
    cublaslt_decode: Vec<Option<LibraryRoute>>,
    cublaslt_decode_graph: Option<crate::device::cuda::GraphExec>,
    cublaslt_decode_capture: bool,
    /// The widest decode program's MoE experts run through `moe_lt` (`PLOW_MOE_DEC_LT`).
    moe_lt_decode: bool,
    /// The routed decode object the widest chain launches instead of `f`.
    routed_decode: Option<Arc<moe_lt::RoutedDecode>>,
    /// Keeps the routed decode object loaded for the rung graphs that captured it.
    _routed_object: Option<Arc<moe_lt::RoutedDecode>>,
    /// Wide-rung object selected for the widest decode chain.
    gemv_wide: Option<Arc<decode_object::BoundDecodeObject>>,
    gemv_wide_modules: [Option<Arc<decode_object::BoundDecodeObject>>; 2],
    /// The `_gw` object at its full claim for depth programs below its wide-arm rung.
    depth_gw: Option<(usize, Arc<decode_object::BoundDecodeObject>)>,
    /// T35 (PLOW_PF_SEG_GRAPH=1): cached instantiated segment-chain graphs, keyed by
    /// (bucket, tensor-table base, segment range) — one cuGraphLaunch replaces ~480 kernel
    /// submits. A routed bucket's launches run the ranges between its attention segments.
    seg_graphs:
        std::collections::HashMap<(usize, u64, usize, usize), crate::device::cuda::GraphExec>,
    smem_pf: u32,
    grid_pf: u32,
    prefill: Vec<PrefillBucket>,
    /// Read in `Drop` (unloaded separately from [`Self::module`]), so not
    /// underscore-prefixed either.
    module_pf: Option<Module>,

    /// Device stochastic sampler (`PLOW_DEV_SAMPLE=1` + a sampler cubin;
    /// plan stage 4). `None` = the host path (full-logit D2H + CPU sampler),
    /// byte-identical to before. When present, `step_slots_sampled` launches
    /// `plow_sample` after the decode kernel to write each stochastic row's
    /// sampled token into `in.ids[b]` — no per-row vocab D2H.
    sampler: Option<Sampler>,
    /// Bounded device multi-step (`PLOW_MULTISTEP=K`; plan stage 5). `None` =
    /// the per-token launch model. When present, [`Self::multi_step`] runs a
    /// K-token greedy quantum with one host sync.
    multistep: Option<MultiStep>,
    /// Lookahead-1 decode pipeline (`PLOW_DECODE_PIPELINE`); reuses `multistep`'s advance
    /// kernel and active-row flags.
    pipe: Option<DecodePipe>,

    /// Per-tensor device buffers, indexed by blob tensor handle. Ordinarily
    /// **views** into `_weight_slab`, not owners — see it for why.
    devp: Vec<DeviceMem>,
    handoff_shared: Option<handoff_causal::SharedCausalTensors>,
    /// Owner of the one span every non-VMM-prefix tensor is carved out of.
    ///
    /// The blob declares every tensor and its size before a byte moves, so the
    /// whole layout is known up front and there is no reason to ask the driver
    /// for it a tensor at a time.
    ///
    /// The slab always bought MEMORY: per-allocation rounding waste on a 12B
    /// model drops from 322 MiB to 21 MiB, which the co-residency planner
    /// spends directly (the AMD loader carries the same carve — see
    /// `exec::amd`'s `_weight_slab`, where ROCr's next-power-of-two rounding
    /// under 2 MiB makes the waste far worse).
    ///
    /// What a flat `cuMemAlloc` slab could never buy was TIME: the driver
    /// charges by COMMITTED BYTES, not call count — 737 per-tensor allocs cost
    /// 1.97 s on a 12B load and one 25 GiB request costs 1.92 s, one ~13 GiB/s
    /// commit rate across sizes (`perf-data/coldstart-plow-vs-vllm-gh200.md`
    /// §4b). The [`WeightSlab::Vmm`] default kills the term the only way it
    /// can be killed: the commit is not batched but taken OFF the critical
    /// path — VA reserved in µs, pages committed by a background mapper
    /// overlapped with the upload. Measured on GH200 (12B warm): the 1.74 s
    /// upfront stall becomes 0.1 ms of watermark waits; total load 3.69 s →
    /// 1.99 s.
    ///
    /// Views never free, so this owner must outlive them; both live here, and a
    /// `View`'s Drop is a no-op, so field drop order cannot matter. The Vmm
    /// arm's Drop unmaps and releases its physical chunks.
    _weight_slab: Arc<WeightSlab>,
    d_inst: DeviceMem,
    /// Owner of the decode counter+cursor allocation. `d_ctr` and the decode
    /// GQ cursor are aliased **views** into it (never freed by their own
    /// Drop) — the owner must sit in the engine so their addresses stay valid
    /// for its whole lifetime. The cursor's address is baked into `kernarg`
    /// and re-armed as part of the `d_ctr` combined memset; the view is kept
    /// only to anchor its storage (prefill buckets carry their own cursor).
    _ctr_block: DeviceMem,
    d_ctr: DeviceMem,
    _d_gq_cursor: DeviceMem,
    /// The device tensor-pointer table (`kernarg.tensors`) — the batch-major
    /// bases decode expects. Immutable after load.
    d_tens: DeviceMem,
    /// Per-slot prefill tables (index b-1 = slot b; slot 0 is `d_tens`): the
    /// same table with KV bases and rank-3 descriptors bound to that slot,
    /// since the prefill programs address the cache slot-relative. A per-slot
    /// launch selects its table through the kernarg (`tens_slot_base`) —
    /// nothing is rewritten or restored. Empty at B == 1.
    d_tens_slots: Vec<DeviceMem>,
    /// The table a slot > 0 chunk chain reads: slot b's table is copied in, in stream order,
    /// before the chain. One seg graph per bucket/range then serves every slot; per-slot graphs
    /// held ~10 KiB of driver host memory per node (12B FP8, B=128: 15k graphs, 22 GiB).
    d_tens_pf: Option<DeviceMem>,
    _tensor_bindings: Vec<TensorBindings>,
    /// Rank-3 KV descriptors bind slot-specific addresses and outlive every slot table use.
    _kv_tmap_slots: Vec<DeviceMem>,
    /// The other decode tables live for the engine's lifetime and are never
    /// re-uploaded; their device pointers are baked into `kernarg`.
    _tables: Vec<DeviceMem>,

    /// The `PlowProgram` kernarg (built once; pointers never move).
    kernarg: DevProgram,
    /// Host copy of the decode instructions for the per-step kv-row patch.
    h_inst: Vec<DevInst64>,
    decode_rungs: Vec<DecodeRung>,
    decode_contexts: Option<decode_context::MaterializedContexts>,
    kvrow: Vec<u32>,
    /// Contiguous instruction range covering every kv-row patch site.
    kvrow_lo: usize,
    kvrow_hi: usize,
    nv_nsplit: Option<NvDenseNsplit>,
    ctr_bytes: usize,
    /// Bytes of GQ cursor lines at the counter slab's tail — one PLOW_CTR line
    /// per gq segment (P lines for an L2-placed blob, 1 otherwise).
    cursor_bytes: usize,

    t_ids: usize,
    t_pos: usize,
    t_kvlen: usize,
    t_logits: usize,
    recurrent: Option<RecurrentState>,
    /// Blob tensor names, indexed by handle (same order as `devp`). Lets the
    /// block harness resolve an activation handle by name — see
    /// [`Self::handle_of`] / [`Self::download_activation`] /
    /// [`Self::upload_activation`]. Not on any hot path.
    tensor_names: Vec<String>,
    vocab: usize,
    max_ctx: usize,

    /// Decode batch B — the last program's `t` (`PLOW_DECODE_BATCH` at
    /// compile time). The engine drives B independent sequence slots.
    batch: usize,
    /// Per-slot sequence position (== tokens consumed so far). For a slot
    /// mid-prefill (`prefill_chunk`) this is the prefill frontier — kept
    /// current per chunk so the batched-decode garbage KV write for unfed
    /// rows always lands in the row the slot's next chunk overwrites.
    pos: Vec<u32>,
    /// Per-slot rows served from the prefix cache by the current sequence's
    /// attach (0 = cold). Feeds per-request `usage.cached_tokens`.
    vmm_attached: Vec<u32>,
    /// Cache rows the next `begin_slot` keeps (a retained session prefix); 0 = start cold.
    resume_rows: Vec<u32>,
    slot_prefixes: prefix::SlotPrefixes,
    /// The packet's declared caches: what a KV image of one slot carries (docs/arch/30 §5).
    kv_image: Option<plow_asset::live_kv::Manifest>,
    /// Digest of the caches' semantic header without the checkpoint (`plow_asset::kv_image`):
    /// what an imported image must carry. Serve startup checks the checkpoints of `--pd` ranks.
    kv_image_key: Option<String>,
    /// Bench-only (`snapshot_slot`): a slot's recurrent state at one position, so `rewind_slot`
    /// back to it restores the GDN/conv state along with the KV length.
    rewind_snapshots: Vec<Option<(u32, Vec<DeviceMem>)>>,
    /// Smallest `stride - window` over the packet's sliding caches (rings of `stride` rows): a
    /// retained prefix of `rows` is intact only while the sequence stopped within this many rows
    /// past it (the VMM prefix cache's `publish_boundary` rule). None: no sliding cache.
    resume_ring_slack: Option<u32>,
    vmm_active: Vec<bool>,
    packed_admission: Vec<PackedAdmission>,
    kv_admission_epoch: u64,
    /// Packed admissions that waited for device memory.
    kv_pressure_events: u64,
    /// Per-slot token ids whose KV rows the slot currently holds (prompt,
    /// then every decode-fed token) — `seq_tokens[b].len() == pos[b]` when
    /// consistent. Lets `begin_slot` publish the finished sequence's
    /// GENERATED blocks into the prefix cache, so a follow-up turn embedding
    /// this turn's output attaches instead of re-prefilling it.
    seq_tokens: Vec<Vec<u32>>,
    speech_identities: prefix::SpeechIdentities,
    speech_prefix: Vec<Option<Arc<[u32]>>>,
    staged_speech_prefix: Vec<Option<Arc<[u32]>>>,
    /// A prompt's prefix-cache key staged for the next attach of that slot (DP router hashes).
    staged_prefix: Vec<Option<crate::memory::vmm::PrefixKey>>,
    /// The slot's prompt rows are not determined by its ids (frame codes beside them): its first
    /// prefill chunk never attaches a cached prefix.
    prefix_attach_off: Vec<bool>,
    prefix_needs_row_keys: bool,
    /// The slot was seated from a KV image ([`Self::import_kv_image`]): its rings hold only the
    /// image's window, so it publishes no boundary to the prefix cache until `begin_slot`.
    publish_off: Vec<bool>,
    /// The slot's request is its session's last turn (`X-Session-End`): the prefix cache drops
    /// the session's boundary to the cold band at retire ([`Self::retire_slot`]).
    session_end: Vec<bool>,
    /// The slot's client disconnected before the response completed (the mux's
    /// `disconnected`): demoted the same way (predictive: the boundary stays attachable).
    disconnected: Vec<bool>,
    /// Serve-manifest KV geometry, kept only under `PLOW_NV_DUMP_KV` ([`Self::dump_slot_kv`]).
    dump_kv_geo: Option<plow_asset::serve_manifest::KvGeometry>,
    /// The serve manifest's KV geometry ([`Self::kv_pages_init`]).
    kv_geo: Option<plow_asset::serve_manifest::KvGeometry>,
    /// A launch's host window is open ([`Self::token_batch_step_window`]): snapshot restores skip
    /// their stream drain and their holds wait in `deferred_attach` for the step's own drain.
    window_open: bool,
    /// A step entry point returned an error since the stream was last drained: kernels it
    /// enqueued may still be queued and write slots `retire_slot` is about to unmap.
    drain_before_unmap: bool,
    deferred_attach: Vec<usize>,
    /// Recorded after a windowed launch's id read-back: [`Self::launch_in_flight`].
    window_event: Option<CudaEvent>,
    /// `PLOW_PF_PACKLOG` device span of a token-batch launch.
    step_events: Option<(CudaEvent, CudaEvent)>,
    /// Stop-token set (the checkpoint's `eos_token_id`). `Arc` so the mux can
    /// take a per-tick handle without cloning the Vec while the engine stays
    /// mutably borrowed.
    stop_ids: std::sync::Arc<Vec<u32>>,
    /// Reusable download buffer for the bf16 logits row.
    logits_raw: Vec<u8>,
    /// Pinned per-step staging (`step_slots` is the per-token hot path — no
    /// per-step allocation, and pinned pages make the stream copies async).
    stage: StepStage,
    /// Ordering-only event recorded after each `consume_prompt` H2D so the
    /// next iteration may overwrite pinned staging without waiting on the
    /// interpreter (the kernel stays queued on `stream`).
    h2d_ev: CudaEvent,
    /// Pre-allocated prefill ids/pos buffers (sized to max prefill bucket t).
    pf_ids: Vec<i32>,
    pf_pos: Vec<i32>,
    /// Multi-slot pinned staging ring for async HtoD metadata uploads (prefill ids/pos/slot/req/
    /// stage tables and penalty history rows), eliminating CUDA pageable staging copies and stalls.
    pf_stage: PfStageRing,
    /// Reusable f32 logits buffer for host sampling (gpu_finish_token).
    logits_f32: Vec<f32>,
    /// Env-gated (`PLOW_STEP_TIME=1`) host-op timing for the decode step.
    timing: Option<StepTiming>,
    /// VMM prefix sharing (`PLOW_VMM_PREFIX=1`); `None` = the cudaMalloc
    /// default path, byte-identical behavior to before this feature.
    vmm: Option<VmmServe>,
    /// Cross-request batched prefill selected by packet metadata or legacy
    /// runtime opt-in; `None` uses per-slot serialized prefill.
    pf_batch: Option<PfBatch>,
    /// Next physical slot considered first by cross-request prefill admission.
    prefill_turn: usize,
    packed_prefill: Option<plow_asset::packed_prefill::Manifest>,
    packed_terminal: Option<packed_terminal::PackedTerminal>,
    /// The cuBLASLt handle the compact terminal's lm_head runs on (`PLOW_TERMINAL_LT`).
    terminal_lt: Option<Arc<crate::device::cuda::lt::Lt>>,
    /// KV-shared tail runner (`plow_asset::kv_shared_tail`) for the token-batch route.
    shared_tail: Option<shared_tail::SharedTail>,
    /// Restricts the next `launch_prefill_chain` to these segments.
    pf_seg_window: Option<std::ops::Range<usize>>,
    /// The next packed body stops at its bucket's KV-shared tail boundary.
    pf_seg_prefix: bool,
    attention_gemm: Option<attention_gemm::AttentionGemm>,
    lib_attention: Option<lib_attention::LibAttention>,
    /// Whether the launch being enqueued runs its library attention sites (`begin_launch`).
    lib_attention_routed: bool,
    /// Request table of the prefill launch being enqueued, for `attention_gemm` and
    /// `lib_attention`.
    attention_requests: Vec<attention_gemm::Request>,
    /// The packed GDN launch's gathered initial states (N slots), the recurrent section's
    /// `prefill_initstate`.
    recurrent_initstate: Option<usize>,
    /// The recurrent chain packs: the external adapter scans variable-length sequences and the
    /// packet declares the initial-state scratch (`qwen_packs` at load).
    recurrent_packs: bool,
    /// The packed launch's Qwen requests as (slot, rows), taken by `launch_prefill_chain`.
    qwen_pack: Vec<(usize, u32)>,
    mixed_step: Option<mixed_step::MixedCudaStep>,
    row_decode: Option<row_decode::RowDecode>,
    token_batch: Option<token_batch::CudaTokenBatch>,
    /// Split attention for decode rows riding a packed prefill launch (`riders.rs`).
    riders: Option<riders::Riders>,
    /// The packet's generated flash-decode object (`gen_role.rs`), runtime-launched.
    gen_decode: Option<gen_role::GenDecode>,
    /// Its shared launch state when decode rungs route their attention pairs to it.
    gen_decode_launch: Option<Arc<gen_decode::GenDecodeLaunch>>,
    /// `plow_<arch>_state_copy` of the decode object: the packed GDN launch's state gather and
    /// scatter in one launch per layer (None: one memcpy per request).
    state_copy: Option<KernelFn>,
    /// `plow_<arch>_gdn_ride` of the decode object: a packed launch's riders step their slot
    /// states with the decode kernel instead of joining the chunked scan (None: they scan).
    /// Launched at its own occupancy grid: on the interpreter's one block per SM the warp-tiles
    /// ran serially at ~2x the byte floor (B16: 76.7 vs 40 us per layer, gdnbench).
    gdn_ride: Option<(KernelFn, u32)>,
    /// Leading single-row decode requests of the next packed body that ride it as riders.
    pf_riders: usize,
    /// Leading single-row decode requests of the packed Qwen chain being launched, taken by
    /// `launch_prefill_chain` for the GDN ride.
    qwen_ride: usize,
    kv_admission: Option<crate::sched::admission::KvBudget>,
    /// Free-after-load bytes the admission budget never commits (`free - budget` at load).
    kv_admit_reserve: u64,
    /// Memory-derived nominal steady-state concurrency ceiling when live sliding rings
    /// compete with the Tier-2 prefix cache store (`None` when unconstrained).
    auto_nominal_slots: Option<u32>,
    /// The manager's cap on the admission budget while co-resident engines share the device.
    kv_budget_cap: Option<u64>,
    /// The rings' solo retention ([`crate::memory::vmm::VmmRings::retention`]) while
    /// co-resident engines keep none; restored when co-residency ends.
    solo_ring_retention: Option<(bool, bool, u64)>,
    /// Pool bytes the row-zero block columns mapped at load hold (every slot keeps them).
    kv_row_zero_bytes: u64,
    /// Free bytes the prefix cache's pressure eviction keeps (0: not armed).
    cache_floor: u64,
    /// The block store's growth floor above `cache_floor` (`None`: the store keeps its floor).
    store_floor_band: Option<u64>,
    /// Bytes of every batch-major `kv.*` tensor one cache row takes (static per-slot KV).
    kv_row_bytes: u64,
    slot_generations: Vec<u32>,
    /// Fish S2 depth stage ([`fish_depth`]); `None` for every other packet.
    fish: Option<fish_depth::FishDepth>,
    /// Counter-free Hopper PDL dense talker decode ([`talker_pdl`]).
    talker_pdl: Option<talker_pdl::TalkerPdl>,
    /// The serving model's bucket-demand counters (unobserved until `observe_buckets`).
    buckets: Arc<crate::obs::bucket::BucketDemand>,
    /// Slot extent of the last decode selection (highest fed slot + 1).
    decode_extent: usize,
    /// The family this engine's serial prefill launches count as.
    prefill_family: crate::obs::bucket::Family,
    /// The serial prefill's last chunk's terminal row (its lm_head row of `act.hn`).
    pf_terminal_row: u32,
    /// Span-mode verify (`in.rowslot` packets); see [`spec`].
    spec: Option<spec::SpecRt>,
    spec_draft: Option<spec_draft::SpecDraft>,
    /// `_rs` twin of the decode object (full, narrow claim) for speculative launches, and whether
    /// the next decode launch is one.
    row_slot_twin: Option<(Arc<BoundDecodeObject>, Arc<BoundDecodeObject>)>,
    span_launch: bool,
    /// Verdicts of token-batch verify spans not yet taken by the scheduler.
    tb_verdicts: Vec<(usize, u32, crate::orch::speculative::SpecVerdict)>,
    /// The current token batch reached its first device launch: a failure before it left every
    /// slot's KV, recurrent state and frontier untouched.
    tb_launched: bool,
    /// Per slot, one past the highest KV row any launch wrote (verify writes past `pos`).
    kv_hw: Vec<u32>,
    /// Bench-only launch overrides ([`Self::set_debug_min_rung`], [`Self::set_debug_nsplit_kvlen`]).
    debug_min_rows: usize,
    debug_nsplit_kvlen: Option<u32>,
    /// This engine's rank in a process rank group (tensor or pipeline parallel), if any.
    rank_bind: Option<rank::RankBind>,
    checkpoint_dir: std::path::PathBuf,
    assets_dir: std::path::PathBuf,
    blob: Arc<DevBlob>,
    derived_weights: Option<plow_asset::derived_weights::DerivedWeights>,
    tp_declared_shards: Option<crate::asset::shard::DeclaredShards>,
    hibernated: bool,
}

/// A slice of `#[repr(C)]` POD mirrors as the raw bytes an upload wants.
///
/// One definition, because this is the crate's only routine `unsafe` cast and
/// two copies of it were two places to get the length expression wrong.
/// `size_of_val` (not `len() * size_of::<T>()`) so padding is never dropped.
///
/// # Safety contract (not `unsafe`, but a contract nonetheless)
/// `T` must be a `#[repr(C)]` POD with no padding the caller cares about and no
/// pointers the device would dereference as host addresses. Every caller passes
/// a devgen mirror type, which is exactly that.
fn pod_bytes<T: Copy>(v: &[T]) -> &[u8] {
    // SAFETY: `T: Copy` `#[repr(C)]` mirrors read as raw bytes for an upload;
    // the range is exactly the slice's own allocation (`size_of_val`), and the
    // borrow keeps `v` alive for the returned lifetime.
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }
}

/// Convert a raw byte buffer of bf16 values into an f32 slice in-place.
/// `src` must be exactly `dst.len() * 2` bytes (one `u16` per `f32` output).
///
/// The inner loop is a trivial indexed pattern that auto-vectorises on x86-64
/// (LLVM emits `vpmovzxwd` + `vpslld` + `vmovups` for AVX2). **Measured
/// 2026-07-28**: 12.30 µs at `vocab = 262144` — 128 GB/s of read+write traffic,
/// i.e. memory-bound, and byte-for-byte the same time as the iterator/
/// `bytemuck::cast_slice` form (12.27 µs). There is nothing left to vectorise
/// here; do not "optimise" it again.
#[inline]
fn bf16_to_f32_slice(src: &[u8], dst: &mut [f32]) {
    assert_eq!(src.len(), dst.len() * 2);
    // SAFETY: &[u8] of even length → &[u16] with half the count.
    let halves: &[u16] =
        unsafe { std::slice::from_raw_parts(src.as_ptr() as *const u16, dst.len()) };
    for i in 0..dst.len() {
        dst[i] = f32::from_bits((halves[i] as u32) << 16);
    }
}

/// Device opcode → short name for the trace profile (the `DevOp` values the
/// kernel records in `g_tr_op`). Unlisted opcodes print their number.
fn devop_name(op: u32) -> String {
    match op {
        1 => "RmsNorm",
        2 => "RowRms",
        3 => "HeadNormRope",
        4 => "Residual",
        5 => "Glu",
        6 => "Embed",
        7 => "SoftCap",
        8 => "Gemm",
        9 => "GemmNorm",
        10 => "Gemv",
        11 => "FlashPrefill",
        12 => "FlashDecode",
        13 => "FlashMerge",
        14 => "GemmSmall",
        15 => "GemmMed",
        16 => "NormResidual",
        17 => "Argmax",
        18 => "ArgmaxFin",
        19 => "GemvGlu",
        20 => "GemmGlu",
        21 => "AddNorm",
        22 => "GemvQkv",
        23 => "NormResidualNorm",
        30 => "GemvFp8",
        31 => "GemvGluFp8",
        32 => "QuantFp8",
        37 => "HeadNormRopeFp8",
        38 => "FlashDecodeFp8",
        44 => "GemvFp8Blk",
        80 => "GemvArgmax",
        107 => "GemmFp8Blk",
        _ => return op.to_string(),
    }
    .to_string()
}

impl Drop for GpuEngine {
    /// Model unload: quiesce the device and unload both cubin modules; every
    /// owned `DeviceMem` field (weights, KV rings, tables, counter block)
    /// then frees itself after this body, returning the engine's whole VRAM
    /// footprint to the driver. `d_ctr`/`d_gq_cursor` are views and free
    /// nothing — `_ctr_block` owns that storage. Errors are logged: Drop has
    /// no error channel, and a failed unload only pins module storage.
    fn drop(&mut self) {
        // On a poisoned context these calls are EXPECTED to fail (bind
        // short-circuits) — that is old news, logged once at the poisoning
        // site, so the per-call reports drop to debug.
        let poisoned = self.be.is_poisoned();
        let report = |e: &crate::RuntimeError, what: &str| {
            if poisoned {
                tracing::debug!(error = %e, "{what} (context poisoned)");
            } else {
                tracing::warn!(error = %e, "{what}");
            }
        };
        // Every public step/prefill path synchronizes before returning, but a
        // failed launch may leave work queued — never free under a running
        // cooperative kernel.
        if let Err(e) = self.be.synchronize() {
            report(&e, "synchronize at engine unload");
            if let Some(bind) = self.rank_bind.take() {
                // A failed drain cannot authorize unmapping addresses held by a kernel.
                std::mem::forget(bind);
            }
        }
        drop(self.decode_contexts.take());
        self.decode_rungs.clear();
        drop(self.qwen_prefill.take());
        if let Some(m) = self.module_pf.take() {
            if let Err(e) = self.be.module_unload(&m) {
                report(&e, "unload prefill module");
            }
        }
        if let Some(s) = self.sampler.take() {
            if let Err(e) = self.be.module_unload(&s._module) {
                report(&e, "unload sampler module");
            }
        }
        if let Some(m) = self.multistep.take() {
            if let Err(e) = self.be.module_unload(&m._module) {
                report(&e, "unload multistep module");
            }
        }
        // T35 segment-chain graphs and the SegPf pair's own modules. Engines
        // share one backend whose primary-context retain outlives them, so the
        // backend-drop drain never runs during a serving session — without
        // these, every S1 model swap pins three cubins and leaks one
        // instantiated graph per (bucket, slot) until process exit.
        if let Some(g) = self.cublaslt_decode_graph.take() {
            self.be.graph_destroy(g);
        }
        self.cublaslt_decode.clear();
        if let Some(route) = self.attention_gemm.take() {
            if let Err(e) = route.unload() {
                report(&e, "unload attention softmax object");
            }
        }
        if let Some(route) = self.lib_attention.take() {
            if let Err(e) = route.unload() {
                report(&e, "unload library attention");
            }
        }
        for (_, g) in self.seg_graphs.drain() {
            self.be.graph_destroy(g);
        }
        for role in &mut self.packet_roles {
            drop(role.take());
        }
        if let Some(sp) = self.seg_pf.take() {
            if let Some(small) = sp.small_gemm {
                if let Err(e) = self.be.module_unload(&small._module) {
                    report(&e, "unload small GEMM object");
                }
            }
            if let Err(e) = self.be.module_unload(&sp._m_flash) {
                report(&e, "unload seg flash module");
            }
            if let Err(e) = self.be.module_unload(&sp._m_gemm) {
                report(&e, "unload seg gemm module");
            }
            if let Some(m) = sp._m_fa512 {
                if let Err(e) = self.be.module_unload(&m) {
                    report(&e, "unload seg fa512 module");
                }
            }
        }
    }
}

#[cfg(test)]
mod kv_tmap_tests;

#[cfg(test)]
mod recipe_packet_tests;

#[cfg(test)]
mod attention_role_tests;

#[cfg(test)]
mod prefill_patch_tests;

#[cfg(test)]
mod slab_tests;

#[cfg(test)]
mod profile_tests;

#[cfg(test)]
mod prefix_selection_tests;

#[cfg(test)]
mod recurrent_tests;

#[cfg(test)]
mod qwen_tests;

#[cfg(test)]
mod logprob_rows_tests;

#[cfg(test)]
mod slot_reuse_tests;

#[cfg(test)]
mod pipe_tests;

#[cfg(test)]
#[test]
fn state_slot_views_select_exact_slots() {
    const STRIDE: u64 = 48 * 128 * 128 * 4;
    let state = DeviceMem::view(4096, 4 * STRIDE);
    for slot in 0..4 {
        let view = state_slot(&state, slot, 4, STRIDE).unwrap();
        assert_eq!(view.base, 4096 + slot as u64 * STRIDE);
        assert_eq!(view.len, STRIDE);
    }
    assert!(state_slot(&state, 4, 4, STRIDE).is_err());
    assert!(state_slot(&state, 0, 1, STRIDE).is_err());
    assert!(state_slot(&state, 0, 0, STRIDE).is_err());
    assert!(state_slot(&state, 0, 4, STRIDE + 16).is_err());
    assert_eq!(
        state_slot(&DeviceMem::view(4096, STRIDE), 0, 1, STRIDE)
            .unwrap()
            .base,
        4096
    );
}

#[cfg(test)]
mod decode_rung_tests;

#[cfg(test)]
#[test]
fn partial_prefill_roles_keep_bundled_segment_pair_eligible() {
    let mut blob = decode_rung_tests::fixture();
    for program in &mut blob.progs {
        program.role = packet::devbuild::ProgramRole::PrefillBucket { rows: program.t };
        for entry in &mut program.stream[2..] {
            entry.seg = 1;
        }
    }
    let roles = SegmentRoles {
        version: 1,
        objects: std::collections::BTreeMap::new(),
        programs: blob
            .progs
            .iter()
            .enumerate()
            .map(|(index, _)| ProgramRoles {
                index,
                roles: vec![
                    plow_asset::segment_roles::INTERPRETER,
                    plow_asset::segment_roles::PREFILL_ATTENTION_HD512_WG32,
                ],
                library: Vec::new(),
            })
            .collect(),
    };

    assert!(!prefill_needs_segment_pair(&blob, Some(&roles)));
    assert!(prefill_can_use_segment_pair(&blob, Some(&roles)));
}

#[cfg(test)]
#[test]
fn hd256_only_fa_requires_an_hd512_packet_role() {
    let mut program = decode_rung_tests::fixture().progs.remove(0);
    program.insts[0].op = DevOp::FlashPrefill as u16;
    program.insts[0].i[6] = 512;
    for entry in &mut program.stream {
        if entry.inst == 0 {
            entry.seg = 0;
        }
    }
    assert!(!hd512_prefill_segments_have_role(
        &program,
        &[plow_asset::segment_roles::INTERPRETER],
    ));
    assert!(hd512_prefill_segments_have_role(
        &program,
        &[plow_asset::segment_roles::PREFILL_ATTENTION_HD512_WG32],
    ));
    program.insts[0].i[6] = 256;
    assert!(hd512_prefill_segments_have_role(
        &program,
        &[plow_asset::segment_roles::INTERPRETER],
    ));
}

#[cfg(test)]
mod gemv_role_tests;

#[cfg(test)]
mod mxfp4_moe_role_tests;

#[cfg(test)]
mod glu_role_tests;

#[cfg(test)]
#[test]
fn batched_dsa_requires_a_row_aware_cuda_object() {
    let mut blob = decode_rung_tests::fixture();
    assert!(
        check_dsa_decode_batch_arm(dsa_decode_batch_required(blob.decode_progs()), None).is_ok()
    );

    let select = &mut blob.progs.last_mut().unwrap().insts[0];
    select.op = DevOp::IndexSelect as u16;
    select.i[3] = 7;
    assert!(
        check_dsa_decode_batch_arm(dsa_decode_batch_required(blob.decode_progs()), None).is_err()
    );
    assert!(
        check_dsa_decode_batch_arm(dsa_decode_batch_required(blob.decode_progs()), Some(0))
            .is_err()
    );
    assert!(
        check_dsa_decode_batch_arm(dsa_decode_batch_required(blob.decode_progs()), Some(1)).is_ok()
    );
}

#[cfg(test)]
#[test]
fn native_w8a16_m1_role_validates_exact_operands_and_extents() {
    let tensors = [
        ("out", 4096 * 2),
        ("x", 3840 * 2),
        ("weight", 4096 * 3840),
        ("scale", 4096 * 4),
    ]
    .into_iter()
    .map(|(name, bytes)| crate::asset::devblob::DevTensor {
        name: name.into(),
        bytes,
        init: None,
    })
    .collect::<Vec<_>>();
    let mut d = DevInst64::default();
    d.op = DevOp::GemmFp8 as u16;
    d.blocks = 66;
    d.t = [
        0,
        1,
        2,
        TENSOR_NONE16,
        3,
        TENSOR_NONE16,
        TENSOR_NONE16,
        TENSOR_NONE16,
    ];
    d.i[..3].copy_from_slice(&[1, 4096, 3840]);
    validate_w8a16_prefill_m1_role_inst(&d, 1, 66, &tensors).unwrap();
    for bad in [
        {
            let mut x = d;
            x.i[0] = 2;
            x
        },
        {
            let mut x = d;
            x.t[4] = TENSOR_NONE16;
            x
        },
        {
            let mut x = d;
            x.fj[0] = 1;
            x
        },
    ] {
        assert!(validate_w8a16_prefill_m1_role_inst(&bad, bad.i[0], 66, &tensors).is_err());
    }
}

#[cfg(test)]
#[test]
fn gemma4_glu_role_validates_exact_shapes_maps_and_operands() {
    let legacy = plow_asset::segment_roles::legacy_gemm(
        plow_asset::segment_roles::BF16_PREFILL_GEMM_GLU_GEMMA4,
    )
    .unwrap();
    let tensors = [
        ("out", 8192_u64 * 15360 * 2),
        ("x", 8192_u64 * 3840 * 2),
        ("gate", 15360_u64 * 3840 * 2),
        ("up", 15360_u64 * 3840 * 2),
        ("map-a", 128),
        ("map-gate", 128),
        ("map-up", 128),
    ]
    .into_iter()
    .map(|(name, bytes)| crate::asset::devblob::DevTensor {
        name: name.into(),
        bytes,
        init: None,
    })
    .collect::<Vec<_>>();
    let mut d = DevInst64 {
        op: DevOp::GemmGlu as u16,
        blocks: 132,
        t: [
            0,
            1,
            2,
            TENSOR_NONE16,
            TENSOR_NONE16,
            3,
            TENSOR_NONE16,
            TENSOR_NONE16,
        ],
        ..Default::default()
    };
    d.i = [4096, 15360, 3840, 6, 0, 0, 4, 5];
    validate_gemma4_glu_role_inst(&d, 4096, &tensors, &legacy).unwrap();
    d.i[0] = 8192;
    validate_gemma4_glu_role_inst(&d, 8192, &tensors, &legacy).unwrap();

    for bad in [
        {
            let mut x = d;
            x.i[0] = 4097;
            x
        },
        {
            let mut x = d;
            x.i[6] = 0;
            x
        },
        {
            let mut x = d;
            x.t[5] = TENSOR_NONE16;
            x
        },
    ] {
        assert!(validate_gemma4_glu_role_inst(&bad, bad.i[0], &tensors, &legacy).is_err());
    }
    let mut short_map = tensors;
    short_map[6].bytes = 127;
    assert!(validate_gemma4_glu_role_inst(&d, 8192, &short_map, &legacy).is_err());
}

mod fp8_m1_role;
use fp8_m1_role::{load_fp8_m1_role, validate_fp8_role_checkpoint};
mod gen_role;
use gen_role::load_generated_role;

mod attention_gemm;
mod cublaslt;
mod fa4_sm90;
mod lib_attention;
