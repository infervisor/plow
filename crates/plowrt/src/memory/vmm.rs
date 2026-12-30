//! §L2 VMM-backed prefix sharing for the full-attention KV cache
//! ("Implementation V1").
//!
//! ## What this buys
//!
//! Full-layer KV for a shared prompt prefix is held **once** in HBM and
//! multi-mapped (`cuMemMap`, same physical handle) into every sharing
//! sequence's virtual window — 10 GiB deduped **per sharer** at 31B@128k, the
//! difference between batch 1 and batch 8 on a 95 GiB card. The measured
//! economics (feasibility review in the plan): `cuMemSetAccess` is ~69 µs per
//! granule mapping, so sharing blocks are **64 MiB-class** (attach 11.4 ms for
//! a 10 GiB prefix vs a 14.7 ms D2D copy); the win is the dedup, not latency.
//!
//! ## Address layout (no kernel change)
//!
//! Per (full layer, K|V) one contiguous VA reservation spans the whole
//! batch-major tensor `[batch][kvh][max_ctx][hd]` — exactly the shape the
//! emitter already declares (`gemma4.rs::kv_ring` gives full layers
//! `kvr = ctx = max_ctx`), so the tensor table keeps ONE base and both the
//! flash-decode addressing and `bind_kv_slot`'s `base + b·stride` are
//! untouched. Sequence `b`, head `h` owns the sub-window at
//! `(b·kvh + h)·max_ctx·row_bytes`; physical blocks are mapped there at the
//! decode frontier (a background pre-mapper keeps the next block mapped ahead
//! — probe [5]: mapping during kernel execution is safe, no implicit sync).
//!
//! ## Prefix policy
//!
//! The radix tree in [`super::prefix`] is kept verbatim (refcount, COW, LRU,
//! tombstone); this module keys two side tables off `Match::placed`:
//! node → physical block ids, and published-boundary → snapshot. Attach
//! shares whole blocks and restores sliding windows plus any partial full-KV
//! block from a snapshot. Partial blocks remain private, so subsequent
//! prefill never writes into a shared block. Boundaries shorter than one
//! physical block use snapshots without a radix node.
//!
//! ## Eviction (leak-audit finding #9)
//!
//! `cuMemCreate` OOM and the `cache_cap_bytes` soft cap both drive
//! `PrefixCache::evict_lru` until satisfied; physical blocks are released at
//! refcount 0 and boundary snapshots freed with their node. Short-prefix
//! snapshots use a second-chance policy and stay pinned during restoration.

use crate::obs::pfx_trace::{self, Mechanism, Trigger};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::Arc;

use parking_lot::Mutex;
use rustc_hash::FxHashMap;

use crate::memory::pool::GrowablePool;
use crate::memory::prefix::{BlockHash, PrefixCache};
use crate::{Result, RuntimeError};

/// The VMM driver surface the pool drives. Implemented by
/// `crate::device::cuda::CudaBackend` (dlopen'd driver entry points) and by a
/// mock in the unit tests. Teardown-side calls are infallible by design
/// (Drop has no error channel; implementations log).
pub trait VmmOps: Send + Sync {
    fn allocation_provenance(
        &self,
        _va: u64,
        _bytes: u64,
    ) -> Option<crate::device::provenance::MemoryRegion> {
        None
    }
    /// Physical allocation granularity (recommended; 2 MiB measured).
    fn granularity(&self) -> Result<u64>;
    /// Reserve a VA range (no physical backing).
    fn reserve(&self, bytes: u64) -> Result<u64>;
    fn address_free(&self, va: u64, bytes: u64);
    /// Create one physical block; returns the generic allocation handle.
    fn create(&self, bytes: u64) -> Result<u64>;
    fn release(&self, handle: u64);
    /// Map `handle` at `va` (multi-map of one handle is legal — probe [2]).
    fn map(&self, va: u64, bytes: u64, handle: u64) -> Result<()>;
    fn unmap(&self, va: u64, bytes: u64);
    /// Grant RW device access to a fully-mapped range.
    fn set_access(&self, va: u64, bytes: u64) -> Result<()>;
    /// Grant RW device access to multiple mapped ranges in one batch.
    fn set_access_batch(&self, ranges: &[(u64, u64)]) -> Result<()> {
        for &(va, bytes) in ranges {
            self.set_access(va, bytes)?;
        }
        Ok(())
    }
    /// Plain device allocation (sliding-window snapshots).
    fn alloc(&self, bytes: u64) -> Result<u64>;
    fn free(&self, va: u64);
    fn copy_dtod(&self, dst: u64, src: u64, bytes: u64) -> Result<()>;
    fn copy_dtod_batch(&self, pairs: &[(u64, u64, u64)]) -> Result<()> {
        for &(dst, src, bytes) in pairs {
            self.copy_dtod(dst, src, bytes)?;
        }
        Ok(())
    }

    /// Free bytes on the underlying device right now, if the backend can report it cheaply
    /// (a pool-info query, not a full sync). `None` (the default) means "unsupported" —
    /// [`VmmKv::enable_pressure_eviction`]'s floor then has nothing to compare against and
    /// `trim_cache` falls back to the static byte cap, unchanged from today.
    fn free_bytes(&self) -> Option<u64> {
        None
    }

    /// Block until every copy this backend queued on any stream has completed (teardown, before
    /// the memory those copies touch is freed). Default: copies are complete on return.
    fn quiesce(&self) -> Result<()> {
        Ok(())
    }

    /// Take every pooled physical chunk `(handle, bytes)` a previous
    /// [`VmmSlab`] kept via [`Self::pool_put`]. Re-mapping a pooled chunk is
    /// ~free (map+set_access, µs-class) where creating one pays the driver's
    /// serial page-commit rate (~13 GiB/s measured) — the whole point of the
    /// pool. Default: nothing pooled.
    fn pool_take(&self) -> Vec<(u64, u64)> {
        Vec::new()
    }

    /// Keep physical chunks for a future slab, or dispose of them. The
    /// default releases immediately (no pool) — safe everywhere; a backend
    /// that pools MUST release leftovers when it is dropped.
    fn pool_put(&self, chunks: Vec<(u64, u64)>) {
        for (h, _) in chunks {
            self.release(h);
        }
    }

    /// Bytes currently held in the backend's physical-chunk pool. The serve
    /// planner credits this against a switch target's requirement — pooled
    /// chunks are VRAM the incoming slab re-maps instead of re-creating.
    fn pool_bytes(&self) -> u64 {
        0
    }

    /// Release pooled chunks until at most `keep_bytes` remain; returns the
    /// bytes actually released. The planner trims to what the incoming
    /// model's slab can consume, so credited-but-unconsumable pool VRAM goes
    /// back to the driver before the load needs it as free memory.
    fn pool_trim(&self, keep_bytes: u64) -> u64 {
        let _ = keep_bytes;
        0
    }

    /// Pinned host memory for the snapshot host tier ([`VmmKv::enable_host_tier`]). The
    /// defaults have none: the tier refuses to enable and eviction frees snapshots as before.
    fn host_tier_alloc(&self, _bytes: u64) -> Result<u64> {
        Err(RuntimeError::Rejected("no host tier".into()))
    }
    fn host_tier_free(&self, _ptr: u64, _bytes: u64) {}
    /// Queue a D2H copy of `bytes` at `va` into host tier memory; returns a fence that
    /// [`Self::fence_done`] (`Ok(true)`) or [`Self::fence_wait`] consumes once the copy
    /// retired. `va` must stay allocated until then.
    fn copy_dtoh_async(&self, _host_ptr: u64, _va: u64, _bytes: u64) -> Result<u64> {
        Err(RuntimeError::Rejected("no host tier".into()))
    }
    /// Queue a batch of D2H copies `(host_ptr, va, bytes)` on the spill stream behind one fence.
    fn copy_dtoh_batch_async(&self, copies: &[(u64, u64, u64)]) -> Result<u64> {
        let mut last = 0;
        for &(host_ptr, va, bytes) in copies {
            last = self.copy_dtoh_async(host_ptr, va, bytes)?;
        }
        Ok(last)
    }
    fn fence_done(&self, _fence: u64) -> Result<bool> {
        Ok(false)
    }
    fn fence_wait(&self, _fence: u64) -> Result<()> {
        Err(RuntimeError::Rejected("no host tier".into()))
    }
    /// Restore `bytes` from host tier memory into `va`, complete when it returns: the
    /// caller's next device operation on `va` (on any stream) reads the restored bytes.
    fn copy_htod(&self, _va: u64, _host_ptr: u64, _bytes: u64) -> Result<()> {
        Err(RuntimeError::Rejected("no host tier".into()))
    }
    /// Queue the restore of `bytes` from host tier memory into `va` on a stream of its own
    /// (never behind the spill backlog); returns a fence as [`Self::copy_dtoh_async`] does.
    /// Nothing reads `va` before the fence; the host bytes stay until it retires.
    fn copy_htod_async(&self, _va: u64, _host_ptr: u64, _bytes: u64) -> Result<u64> {
        Err(RuntimeError::Rejected("no host tier".into()))
    }
    /// Queue a batch of H2D copies `(va, host_ptr, bytes)` on the restore stream behind one fence.
    fn copy_htod_batch_async(&self, copies: &[(u64, u64, u64)]) -> Result<u64> {
        let mut last = 0;
        for &(va, host_ptr, bytes) in copies {
            last = self.copy_htod_async(va, host_ptr, bytes)?;
        }
        Ok(last)
    }
    /// Device-to-device copies `(dst, src, bytes)`, all drained when it returns (the block
    /// store moves blocks between slabs under pressure; the engine stream may reuse a source
    /// slot right after). [`Self::copy_dtod_batch`] orders only on the legacy stream.
    fn copy_dtod_batch_sync(&self, _copies: &[(u64, u64, u64)]) -> Result<()> {
        Err(RuntimeError::Rejected("no device copy".into()))
    }
}

/// Uniform full-KV allocation geometry. Prefix mode resolves checkpoint
/// metadata; live allocation validates packet operands with [`LiveKvLayout`].
#[derive(Clone, Debug)]
pub struct VmmGeometry {
    /// Layer indices with full attention (VMM-backed).
    pub full_layers: Vec<u32>,
    pub kvh_full: u32,
    pub hd_full: u32,
    /// Layer indices with sliding attention (stay on cudaMalloc rings).
    pub slide_layers: Vec<u32>,
    pub kvh_slide: u32,
    pub hd_slide: u32,
    /// Sliding attention window (rows restored on attach).
    pub window: u32,
    /// Bytes per FULL-layer KV element: 2 = bf16/fp16, 1 = fp8 e4m3 (with
    /// per-row f32 scale tensors — see the engine's snapshot layout).
    /// Resolved by the engine from the blob (scale-tensor presence), not
    /// from `config.json`.
    pub elem: u32,
    /// Bytes per SLIDING-layer KV element. Differs from `elem` in the mixed
    /// fp8-KV mode (`PLOW_FP8_KV_FULL=1`: e4m3 full layers, bf16 rings).
    pub elem_slide: u32,
    /// Rows per head window == the compiled context == full-layer kv_stride.
    pub max_ctx: u32,
    /// Engine sequence slots (compiled decode batch).
    pub batch: u32,
}

impl VmmGeometry {
    /// Parse the checkpoint's `config.json` (`plow_asset::serve_manifest::KvGeometry::from_config`):
    /// the legacy source for a packet without `serve.json`.
    pub fn from_config(checkpoint_dir: &std::path::Path, max_ctx: u32, batch: u32) -> Option<Self> {
        Self::from_kv(
            &plow_asset::serve_manifest::KvGeometry::from_config(checkpoint_dir)?,
            max_ctx,
            batch,
        )
    }

    /// The packet's KV geometry. `None` when it is not a usable shape — the caller then leaves
    /// VMM off.
    pub fn from_kv(
        kv: &plow_asset::serve_manifest::KvGeometry,
        max_ctx: u32,
        batch: u32,
    ) -> Option<Self> {
        let (kvh_full, hd_full, kvh_slide, hd_slide, window) = (
            kv.kv_heads_full,
            kv.head_dim_full,
            kv.kv_heads_slide,
            kv.head_dim_slide,
            kv.window,
        );
        let slide = !kv.slide_layers.is_empty();
        if kv.full_layers.is_empty()
            || kvh_full == 0
            || hd_full == 0
            || batch == 0
            || max_ctx == 0
            || (slide && (kvh_slide == 0 || hd_slide == 0 || window == 0))
        {
            return None;
        }
        Some(VmmGeometry {
            full_layers: kv.full_layers.clone(),
            kvh_full,
            hd_full,
            slide_layers: kv.slide_layers.clone(),
            kvh_slide,
            hd_slide,
            window,
            elem: 2,
            elem_slide: 2,
            max_ctx,
            batch,
        })
    }

    pub(crate) fn block_bytes(&self, gran: u64, block_hint: u64) -> Result<u64> {
        let row_bytes = self.row_bytes();
        let head_span = self.max_ctx as u64 * row_bytes;
        if gran == 0 || row_bytes == 0 || head_span < gran || head_span % gran != 0 {
            return Err(RuntimeError::Device(format!(
                "vmm: head window {head_span} B not a multiple of granularity {gran}"
            )));
        }
        let block_bytes = block_hint.clamp(gran, head_span);
        if !block_bytes.is_power_of_two()
            || head_span % block_bytes != 0
            || block_bytes % gran != 0
            || block_bytes % row_bytes != 0
        {
            return Err(RuntimeError::Device(format!(
                "vmm: block {block_bytes} B must be a pow2 multiple of granularity \
                 {gran} and row {row_bytes}, dividing the head window {head_span}"
            )));
        }
        Ok(block_bytes)
    }

    /// Expected byte size of one full-layer `kv.{l}.k`/`.v` tensor — the
    /// validation gate against the blob's declared sizes.
    pub fn full_tensor_bytes(&self) -> u64 {
        self.batch as u64 * self.kvh_full as u64 * self.max_ctx as u64 * self.row_bytes()
    }

    /// One token row's bytes in a full-layer head window.
    pub fn row_bytes(&self) -> u64 {
        self.hd_full as u64 * self.elem as u64
    }
}

mod cache;
mod host_tier;
mod rings;
mod slab;

use cache::*;
use host_tier::*;
pub(crate) use host_tier::{
    host_mem_available, host_reserve, host_tier_auto, host_tier_default, host_tier_grant,
    HostTierGrant,
};
pub use rings::{LiveRingStats, LiveRingTensor, VmmRings};
pub use slab::{kv_pool_cap, set_slab_keep_default, VmmSlab, WeightSlab, WEIGHT_SLAB_CHUNK};

pub struct LiveKvLayout {
    pub geometry: VmmGeometry,
    /// Synthetic allocator track index → actual packet K/V handles.
    pub full_tensors: Vec<[usize; 2]>,
    pub ring_tensors: Vec<LiveRingTensor>,
    pub cache_tensors: Vec<usize>,
}

impl LiveKvLayout {
    pub fn manifest(
        blob: &crate::asset::devblob::DevBlob,
        raw: &[u8],
    ) -> Result<Option<plow_asset::live_kv::Manifest>> {
        let Some(bytes) = blob.reserved_metadata(raw, plow_asset::live_kv::SECTION)? else {
            return Ok(None);
        };
        let m: plow_asset::live_kv::Manifest = serde_json::from_slice(bytes)
            .map_err(|e| RuntimeError::Rejected(format!("invalid LIVE KV manifest: {e}")))?;
        blob.with_packet_view(|packet| m.validate(packet))
            .map_err(RuntimeError::Rejected)?;
        Ok(Some(m))
    }
    pub fn from_manifest(
        blob: &crate::asset::devblob::DevBlob,
        m: &plow_asset::live_kv::Manifest,
    ) -> Result<Self> {
        blob.with_packet_view(|packet| m.validate(packet))
            .map_err(RuntimeError::Rejected)?;
        Self::from_validated_manifest(blob, m)
    }
    fn from_validated_manifest(
        blob: &crate::asset::devblob::DevBlob,
        m: &plow_asset::live_kv::Manifest,
    ) -> Result<Self> {
        let mut full_tensors = Vec::new();
        let mut ring_tensors = Vec::new();
        let mut cache_tensors = Vec::new();
        let mut full_shape = None;
        for c in &m.caches {
            cache_tensors.extend(c.pair.map(usize::from));
            let elem = if c.scales.is_some() { 1 } else { 2 };
            // A row-interleaved cache is one `heads * hd` head window per slot: a row maps as one
            // unit, so the allocator charges whole rows instead of a block per head.
            let (heads, hd) = match c.layout {
                plow_asset::live_kv::LAYOUT_ROW_INTERLEAVED => (1, c.heads * c.hd),
                _ => (c.heads, c.hd),
            };
            if c.window == 0 {
                if full_shape.is_some_and(|shape| shape != (heads, hd, elem)) {
                    return Err(RuntimeError::Rejected(
                        "LIVE allocator requires uniform full-cache head geometry and encoding"
                            .into(),
                    ));
                }
                full_shape = Some((heads, hd, elem));
                full_tensors.push(c.pair.map(usize::from));
            } else {
                for tensor in c.pair.map(usize::from) {
                    ring_tensors.push(LiveRingTensor {
                        tensor,
                        slot_bytes: blob.tensors[tensor].bytes / u64::from(m.batch),
                    });
                }
            }
            if let Some(scales) = c.scales {
                for tensor in scales.map(usize::from) {
                    cache_tensors.push(tensor);
                    ring_tensors.push(LiveRingTensor {
                        tensor,
                        slot_bytes: blob.tensors[tensor].bytes / u64::from(m.batch),
                    });
                }
            }
        }
        let full_shape = full_shape.ok_or_else(|| {
            RuntimeError::Rejected(
                "LIVE allocator does not support sliding-only packets; declared geometry is valid"
                    .into(),
            )
        })?;
        Ok(Self {
            geometry: VmmGeometry {
                full_layers: (0..full_tensors.len() as u32).collect(),
                kvh_full: full_shape.0,
                hd_full: full_shape.1,
                slide_layers: Vec::new(),
                kvh_slide: 0,
                hd_slide: 0,
                window: 0,
                elem: full_shape.2,
                elem_slide: 2,
                max_ctx: m.max_ctx,
                batch: m.batch,
            },
            full_tensors,
            ring_tensors,
            cache_tensors,
        })
    }
    /// Full caches as slot-granular rings when their head window is below one VMM block
    /// (`block_bytes` refuses it) but each slot's span is whole granules.
    pub fn slot_granular_full(
        &self,
        blob: &crate::asset::devblob::DevBlob,
        granularity: u64,
        block_hint: u64,
    ) -> Option<Vec<LiveRingTensor>> {
        if self.geometry.block_bytes(granularity, block_hint).is_ok() || granularity == 0 {
            return None;
        }
        let batch = u64::from(self.geometry.batch);
        self.full_tensors
            .iter()
            .flatten()
            .map(|&tensor| {
                let bytes = blob.tensors[tensor].bytes;
                let slot_bytes = bytes / batch.max(1);
                (slot_bytes > 0 && slot_bytes * batch == bytes && slot_bytes % granularity == 0)
                    .then_some(LiveRingTensor { tensor, slot_bytes })
            })
            .collect()
    }
    pub fn from_blob(blob: &crate::asset::devblob::DevBlob) -> Result<Self> {
        let manifest = blob
            .with_packet_view(plow_asset::live_kv::emit)
            .map_err(RuntimeError::Rejected)?;
        Self::from_validated_manifest(blob, &manifest)
    }
}

/// Result of a successful prefix attach.
#[derive(Clone, Debug)]
pub struct Attach {
    /// Reused rows. Whole blocks are shared; a partial block is restored from the snapshot.
    pub rows: u32,
    /// Device VA of the boundary snapshot taken at `rows`; the engine owns
    /// its layout and restores the borrower's rings and partial full-KV block.
    /// Meaningless when `segments` is non-empty (the fine-matching case) — use that instead.
    pub snap_va: u64,
    pub snap_bytes: u64,
    /// Fine-chain restore ([`VmmKv::enable_fine_matching`]): `(va, bytes)` per matched
    /// `fine_rows` chunk, in row order, each independently owned (they are NOT one
    /// contiguous buffer like `snap_va`/`snap_bytes`, because they are shared/deduplicated
    /// across sequences and may have been published by different, unrelated requests).
    /// Empty for every ordinary attach — the only caller that populates it is
    /// `try_attach_fine`.
    pub segments: Vec<(u64, u64)>,
    /// The KV block store handle of the boundary ([`VmmKv::publish_blocks`]): the engine
    /// gathers its blocks instead of copying `snap_va`.
    pub blocks: Option<u64>,
}

/// Point-in-time pool counters (tests, metrics, the perf campaign).
#[derive(Clone, Copy, Debug, Default)]
pub struct VmmStats {
    /// Physical blocks created (`cuMemCreate`).
    pub blocks_created: u64,
    /// Shared mappings made by attach (each deduped `block_bytes` of HBM).
    pub blocks_shared_mapped: u64,
    /// Radix nodes evicted (their blocks dereferenced).
    pub nodes_evicted: u64,
    /// Physical blocks currently live.
    pub blocks_live: u64,
    /// Blocks currently referenced by the cache (upper bound on evictable).
    pub cache_blocks: u64,
    /// Full-KV blocks and boundary snapshots retained by the cache, including pinned entries.
    pub cache_bytes: u64,
    pub snapshot_bytes: u64,
    pub snapshots_evicted: u64,
    /// Boundary snapshots currently published, and how many of them sit in the recently used
    /// twice-attached (shared-prefix) eviction tier.
    pub snapshots_live: u64,
    pub snapshots_shared: u64,
    /// Boundaries flagged as a shared-prefix end (`note_share`).
    pub snapshots_share: u64,
    /// Boundary tree: snapshots with two or more retained continuations (branch points), and
    /// snapshots freed by structural retire (superseded by their single continuation).
    pub snapshots_branch: u64,
    pub snapshots_retired: u64,
    /// Publishes per kind (a dedup counts as a touch, not a publish), and metadata-only
    /// touches of an existing boundary.
    pub publishes_prompt_end: u64,
    pub publishes_shared_end: u64,
    pub publishes_checkpoint: u64,
    pub publishes_turn_end: u64,
    pub snapshots_touched: u64,
    /// Attach-kind accounting: hits whose attach point was a prompt-end boundary (the
    /// previous turn's end), a block-aligned checkpoint only (the prompt end was evicted),
    /// or a shared-prefix end only (another conversation's system prompt); the rows each kind
    /// attached, and the rows each kind (and a miss) left to recompute
    /// (`prompt rows - attached rows`).
    pub attach_prompt_end: u64,
    pub attach_block: u64,
    pub attach_shared: u64,
    pub tokens_attached_prompt_end: u64,
    pub tokens_attached_block: u64,
    pub tokens_attached_shared: u64,
    pub tokens_lost_prompt_end: u64,
    pub tokens_lost_block: u64,
    pub tokens_lost_shared: u64,
    pub tokens_lost_miss: u64,
    /// Host tier ([`VmmKv::enable_host_tier`]): snapshots resident in pinned host memory and
    /// their bytes (not in `cache_bytes`/`snapshot_bytes`, which stay device-only), the pinned
    /// bytes allocated so far, snapshots moved device → host, host → device (an attach or a
    /// prefetch), evicted from the host tier, evictions that freed a snapshot the tier could
    /// not take (no slot, or larger than one), prefetches queued by the admission probe, and
    /// copies whose fence failed (both buffers quarantined, never reused).
    pub host_snapshots: u64,
    pub host_snapshot_bytes: u64,
    pub host_capacity_bytes: u64,
    pub snapshots_spilled: u64,
    pub snapshots_restored: u64,
    pub host_evictions: u64,
    pub spill_fallbacks: u64,
    pub host_prefetches: u64,
    /// Admissions held because the boundary's restore was still in flight.
    pub restore_holds: u64,
    pub spill_fence_failures: u64,
    /// `X-Session-Id` retention (`PLOW_PREFIX_SESSION_TTL_S`, tree): boundaries inside their
    /// session TTL (gauge), and the expired ones demoted (suffix freed) with their bytes.
    pub sessions_protected: u64,
    pub session_demotions: u64,
    pub session_demoted_bytes: u64,
    /// Session boundaries dropped to the cold LRU band on an end-of-session signal
    /// ([`VmmKv::demote_session`]): the client's `X-Session-End`, or a disconnect.
    pub session_end_header: u64,
    pub session_end_abort: u64,
    /// Suffix eviction units (a boundary plus the blocks only it kept attachable) and the
    /// bytes they freed.
    pub eviction_units: u64,
    pub eviction_unit_bytes: u64,
    /// Hash collisions caught by radix token verification — each one was a
    /// would-be wrong-KV serve, downgraded to a miss.
    pub hash_collisions: u64,
    /// Attaches that shared a published prefix.
    pub attach_hits: u64,
    /// Fresh sequences that found no attachable prefix.
    pub attach_misses: u64,
    /// Prompt rows queried for prefix caching across all attaches.
    pub tokens_queried: u64,
    /// Prompt rows served from the cache across all attaches (KV never
    /// recomputed) — the numerator of the fleet hit-rate.
    pub tokens_attached: u64,
    /// Physical blocks currently parked in the reuse pool (unmapped, holding
    /// VRAM). See [`VmmKv::enable_block_pool`].
    pub blocks_pooled: u64,
    /// Block requests served from the reuse pool instead of `create` — each
    /// one a driver page-commit skipped on the request path.
    pub blocks_reused: u64,
    /// Retired blocks still mapped, awaiting the reclaimer thread
    /// ([`VmmKv::enable_deferred_reclaim`]).
    pub blocks_stale: u64,
    /// Retired private blocks handed to the next occupant in place — each
    /// one an unmap + create/pool + map + set_access skipped.
    pub blocks_kept: u64,
    /// Stale blocks the reclaimer thread unmapped (off the caller's thread).
    pub blocks_reclaimed: u64,
    /// Window mappings an attach found already holding the block it maps there (turn 2 in turn
    /// 1's slot) and kept in place — each one an unmap + map skipped.
    pub blocks_attach_kept: u64,
    /// Cache-shared row-0 blocks replaced in the cache by a copy when their slot was released
    /// ([`VmmKv::enable_release_retire`]), leaving the slot's block private.
    pub blocks_copied_out: u64,
    /// Spare copy targets unmapped and released because the pool held more than its spare cap.
    pub spares_dropped: u64,
    /// Publishes [`VmmKv::enable_shared_publish`] skipped because the sequence's lead was
    /// seen on no other sequence (no snapshot copy, allocation or radix insert happened).
    pub publishes_skipped: u64,
}

/// One physical sharing block: driver handle + mapping/cache refcount.
/// The driver refcounts mappings itself (probe [2]) — this host count is
/// policy: it decides when WE release the handle.
struct Block {
    handle: u64,
    refs: u32,
    /// The copy slot `(track, index)` this block is mapped at, if it is a [`copy_out`] copy.
    copy: Option<(u32, u32)>,
}

/// Per-cache-tensor VA reservation and its mapping table:
/// `slots[(seq·kvh + head)·bph + k]` = the block mapped at that window slot.
struct Track {
    layer: u32,
    /// Caller-supplied tensor role; the legacy K/V layout uses 0/1.
    tensor: u32,
    va: u64,
    slots: Vec<Slot>,
    /// Copy-target VA regions of `COPY_REGION` blocks each ([`copy_out`]), reserved on demand.
    copy: Vec<(u64, Vec<CopySlot>)>,
}

const COPY_REGION: u32 = 64;

/// Mapped spare copy targets kept per track head ([`refill_spares`]), so consecutive finishes on
/// one slot before a refill completes still copy without mapping.
const SPARE_COLUMNS: u32 = 2;

/// Spares [`refill_spares`] keeps mapped per track: `SPARE_COLUMNS` per head, fewer when the reuse
/// pool cap could not hold them, so the load-time commit stays inside `PLOW_KV_POOL_MIB`.
fn spare_target(s: &Shared, inner: &Inner) -> u32 {
    let cap = s.pool_cap.load(Ordering::Relaxed) as usize;
    let per_track = (cap / inner.tracks.len().max(1)).min(u32::MAX as usize) as u32;
    (SPARE_COLUMNS * s.geo.kvh_full).min(per_track)
}

/// Spares a pool may hold before dropping any: the target plus one column per track. Not charged to
/// the reuse pool, which keeps recycling retired window blocks exactly as without the knob. The
/// extra column is what a cache eviction of one copied prefix parks; the next copy-out consumes
/// it, so a full cache costs no unmap (v3 charged spares to the pool cap, and every such eviction
/// queued 78 unmaps per rank into the publish that caused it: slotclear-t4-arms3).
fn spare_cap(s: &Shared, inner: &Inner) -> usize {
    inner.tracks.len() * (spare_target(s, inner) + s.geo.kvh_full) as usize
}

/// One block of copy-target VA ([`VmmKv::enable_release_retire`]).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum CopySlot {
    Empty,
    /// Claimed by a running [`copy_out`].
    Busy,
    /// Maps this block for as long as it lives, whoever else maps it.
    Held(u32),
    /// A zero-ref handle still mapped here; the next copy-out copies into it with no driver call.
    Spare(u64),
}

/// One window slot `(seq, head, block k)` of a track.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Slot {
    /// No mapping at this VA.
    Empty,
    /// Mapped and owned by the current occupant of `seq`.
    Live(u32),
    /// Still mapped on the device, but retired with the previous occupant
    /// ([`VmmKv::enable_deferred_reclaim`]): nothing reads or writes it, the
    /// reclaimer thread unmaps it, and `ensure_rows` may claim it first
    /// (reusing a private block in place, or clearing a shared one inline).
    Stale(u32),
}

/// Threads currently inside a request-path VMM driver section (`begin_seq`,
/// `ensure_rows`, `try_attach`). Process-wide on purpose: ROCr serializes
/// every `hsa_amd_vmem_*` call (and the pointer lookups of its copies) behind
/// one memory lock, so a reclaimer unmap in flight on ANY pool delays the
/// engine's next driver call by ~140 µs. Measured without this: 24 reclaimer
/// threads (8 ranks × 3 groups) barging on that lock turned the engine's
/// 5 µs maps into ~1 ms each and `prefill_prepare` from 26 to 890 ms (p90).
static ENGINE_SECTIONS: AtomicU32 = AtomicU32::new(0);

/// One reclaimer driver call in flight at a time, process-wide — the driver
/// would serialize them anyway; queueing them behind its lock only lengthens
/// the wait of whichever engine call arrives next.
static RECLAIM_GATE: parking_lot::Mutex<()> = parking_lot::Mutex::new(());

pub(crate) struct EngineSection;

impl EngineSection {
    pub(crate) fn enter() -> Self {
        ENGINE_SECTIONS.fetch_add(1, Ordering::AcqRel);
        Self
    }
}

impl Drop for EngineSection {
    fn drop(&mut self) {
        ENGINE_SECTIONS.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Reclaimer side: wait until no engine section is active, then hold the
/// gate for one driver call. A section that starts after the check costs the
/// engine at most that one call.
fn reclaim_turn() -> parking_lot::MutexGuard<'static, ()> {
    while ENGINE_SECTIONS.load(Ordering::Acquire) > 0 {
        std::thread::sleep(std::time::Duration::from_micros(50));
    }
    RECLAIM_GATE.lock()
}

/// Work for the pool's background thread (`vmm-premap`).
enum Job {
    /// Decode-growth hint: keep the next block mapped beyond `pos`.
    Premap { seq: u32, pos: u32, generation: u64 },
    /// Unmap and dereference every `Slot::Stale` block of `seq`.
    Retire(u32),
    /// Hand a zero-ref, unmapped handle back to the driver.
    Release(u64),
    /// Give the cache copies of `seq`'s shared row-0 blocks ([`VmmKv::enable_release_retire`]).
    CopyOut { seq: u32, generation: u64 },
    /// Unmap and release a spare past the pool cap.
    DropSpare { track: u32, slot: u32 },
    /// Map spares up to the per-track target ([`refill_spares`]).
    Refill,
    /// Reply once every job queued before this one has been processed.
    Sync(std::sync::mpsc::Sender<()>),
}

/// Why a session's boundary is demoted ([`VmmKv::demote_session`]).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum DemoteSignal {
    /// The client said so (`X-Session-End`).
    Header,
    /// The client went away before the response completed: a prediction.
    Abort,
}

/// What a boundary was published as (a bit set: a dedup ORs the publisher's kind in).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct Kind(u8);

impl Kind {
    /// The last rows of a prompt: the conversation's next-turn attach point.
    pub const PROMPT_END: Kind = Kind(1);
    /// Where a prompt stops sharing a recent or in-flight prompt (a system prompt), or (AMD's
    /// shared prefix) a completed chunk boundary below the prompt end that other suffixes may
    /// attach to. Never retired structurally: it survives by LRU refresh alone.
    pub const SHARED_END: Kind = Kind(2);
    /// A whole-block or chunk-end checkpoint inside a prompt (an in-flight waiter's target).
    pub const CHECKPOINT: Kind = Kind(4);
    /// Prompt + reply at a turn end (legacy session output cache only).
    pub const TURN_END: Kind = Kind(8);

    fn has(self, k: Kind) -> bool {
        self.0 & k.0 != 0
    }

    pub fn bits(self) -> u8 {
        self.0
    }
}

impl Snap {
    /// Published cold ([`COLD_BAND`]) and not used since.
    fn cold(&self) -> bool {
        self.last_used < COLD_BAND
    }

    /// Goes only once nothing unshielded is left: a session boundary inside its TTL, or a
    /// shared end (system prompt) that has served more than one attach. Without the second
    /// rule the shared ends are the only unprotected boundaries under load, so every first
    /// turn missed its system prompt while the sessions themselves were kept.
    fn shielded(&self, now: std::time::Instant) -> bool {
        self.protect_until.is_some_and(|t| t > now)
            || (self.kind.has(Kind::SHARED_END) && self.attaches >= 2 && !self.cold())
    }

    /// Resident on the device and not being copied: the device LRU's candidates.
    fn on_device(&self) -> bool {
        matches!(
            self.store,
            SnapStore::Device(_)
                | SnapStore::Blocks {
                    state: BlockState::Device,
                    ..
                }
        )
    }

    fn device_va(&self) -> Option<u64> {
        self.store.device_va()
    }
}

impl std::ops::BitOrAssign for Kind {
    fn bitor_assign(&mut self, k: Kind) {
        self.0 |= k.0;
    }
}

/// A request's reservation on the boundary it waits for ([`VmmKv::inflight_prefix`]): the
/// exact prefix, as a hash of its tokens, and its rows. Honoured by eviction and retire.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Await {
    chain: u64,
    rows: u32,
}

/// Identity of `tokens[..rows]` for reservations: a 64-bit collision over-protects a snapshot
/// from eviction for one wait, never serves it.
fn chain_hash(tokens: &[u32]) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = rustc_hash::FxHasher::default();
    tokens.hash(&mut h);
    h.finish()
}

#[derive(Default)]
struct SlotSeq {
    hashes: Vec<BlockHash>,
    tokens: Vec<u32>,
    prompt_rows: usize,
    held: usize,
    snapshot: Option<u64>,
    /// Boundary tree: the boundary this request attached and has not yet continued (a
    /// publish below it, or a touch of it). It holds `Snap::pending` on that boundary.
    lineage: Option<u64>,
    /// Boundary tree: the boundary this request's prompt ended at (published or touched),
    /// counted once in its `Snap::ends`.
    ended: Option<u64>,
    /// The boundary this request attached (for the session hold's refresh-on-attach).
    attached: Option<u64>,
    /// This request's session TTL ([`VmmKv::hold_session`]): its prompt end is protected.
    session_ttl: Option<std::time::Duration>,
    /// The fine-cache counterpart of `hashes`/`held` ([`try_attach_fine`]): held exactly the
    /// same way, in the SEPARATE `fine_cache` radix tree, so `evict_one_fine` cannot evict a
    /// node a live attach is reading between `try_attach_fine`'s lock and the copy that
    /// happens after it. Empty/0 for every ordinary (native) attach.
    fine_hashes: Vec<BlockHash>,
    fine_held: usize,
}

/// Where a boundary snapshot's bytes live ([`VmmKv::enable_host_tier`]).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum SnapStore {
    Device(u64),
    /// D2H in flight: the copy reads `va`, so the device buffer outlives `fence` and is
    /// freed only once the fence retired ([`reap_spills`]).
    Spilling {
        va: u64,
        slot: u32,
        fence: u64,
    },
    Host(u32),
    /// H2D in flight on the `vmm-host-tier` thread (a prefetch): `users` holds it, an attach
    /// waits on `host_cv` for the device buffer.
    Restoring(u32),
    /// Held by the KV block store ([`SnapBlocks`], `handle` = the publisher's segment table):
    /// the pool keeps the policy, the store keeps the bytes and their tier.
    Blocks {
        handle: u64,
        state: BlockState,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlockState {
    Device,
    Host,
    /// An attach is restoring it (lock released); waiters sleep on `host_cv`.
    Restoring,
    /// `vmm-spill-ahead` is moving its blocks to host (lock released); waiters sleep on `host_cv`.
    Spilling,
}

pub use crate::memory::kv_store::SpillOutcome;

/// The KV block store as the pool sees it: a snapshot is an opaque handle whose blocks the
/// engine publishes and gathers (`exec/gpu/kv_blocks.rs`); the pool tells the store when a
/// boundary dies, when the device LRU would spill it, and when an attach needs it back.
pub trait SnapBlocks: Send + Sync {
    /// The boundary is gone: drop its dependencies (blocks shared with others live on).
    fn release(&self, handle: u64);
    /// Move its blocks to the host tier; distinguishes `Spilled`, `HostFull` (only outcome that
    /// justifies evicting `host_lru` boundaries), and `Busy` (skip candidate without evicting).
    fn spill(&self, handle: u64) -> SpillOutcome;
    /// Bring every block back to the device, or start it: a later gather waits on the copies
    /// where they have not landed. Called at an attach and, ahead of it, by the arrival
    /// prefetch ([`VmmKv::prefetch`]). Returns `Ok(true)` when every block is now on-device
    /// or restoring, and `Ok(false)` when device OOM left one or more blocks on the host
    /// (caller must keep `BlockState::Host` rather than falsely marking it `Device`).
    fn restore(&self, handle: u64) -> Result<bool>;
    /// A block of the boundary is not readable on the device yet (host-resident, or its
    /// restore in flight).
    fn restoring(&self, _handle: u64) -> bool {
        false
    }
    /// Retire completed spills.
    fn reap(&self);
    /// Bytes of spills in flight (device memory coming free once they retire).
    fn pending_spill_bytes(&self) -> u64;
    /// Dynamic inflight spill cap scaled to the model's boundary size (at least
    /// [`SPILL_AHEAD_INFLIGHT_BYTES`], so large boundaries like Gemma-31B 567 MiB–1.12 GiB
    /// never livelock on their very first spill).
    fn inflight_spill_cap(&self) -> u64 {
        SPILL_AHEAD_INFLIGHT_BYTES
    }
    /// Admission hold ceiling (ms) while a boundary restore is in flight.
    fn restore_hold_ms(&self) -> f64 {
        50.0
    }
    /// Device pressure: drop released blocks and give empty slabs back; bytes released.
    fn shrink(&self, bytes: u64) -> u64;
    /// Boundaries carry recurrent state: one is publishable only while its slot's prefill stands
    /// exactly at it.
    fn captures_state(&self) -> bool {
        false
    }
    /// Fraction of usable device prefix-store capacity currently occupied (0.0..=1.0).
    fn device_pressure(&self) -> f64 {
        0.0
    }
    /// Deterministic clock-injected variant of [`Self::device_pressure`].
    fn device_pressure_at(&self, _now: std::time::Instant) -> f64 {
        self.device_pressure()
    }
}

impl SnapStore {
    /// The device buffer while one exists (a spilling snapshot's is still complete).
    fn device_va(self) -> Option<u64> {
        match self {
            SnapStore::Device(va) | SnapStore::Spilling { va, .. } => Some(va),
            SnapStore::Host(_) | SnapStore::Restoring(_) | SnapStore::Blocks { .. } => None,
        }
    }

    fn blocks(self) -> Option<u64> {
        match self {
            SnapStore::Blocks { handle, .. } => Some(handle),
            _ => None,
        }
    }

    /// Host-resident (either tier's host side).
    fn on_host(self) -> bool {
        matches!(
            self,
            SnapStore::Host(_)
                | SnapStore::Blocks {
                    state: BlockState::Host,
                    ..
                }
        )
    }
}

/// Pinned host slots for spilled snapshots ([`VmmKv::enable_host_tier`]).
struct HostTier {
    slot_bytes: u64,
    cap_slots: u32,
    chunk_slots: u32,
    chunks: Vec<(u64, u64)>,
    /// Slot index → host pointer.
    slots: Vec<u64>,
    free: Vec<u32>,
    /// `(snap id, bytes)` of every `Spilling` snapshot, oldest first: one copy stream retires
    /// them in order.
    in_flight: std::collections::VecDeque<(u64, u64)>,
    /// Snapshot ids queued for a host → device restore ahead of their attach.
    prefetch: std::collections::VecDeque<u64>,
    /// Copies whose fence failed, whether or not their snapshot is still published: teardown
    /// leaks the pinned chunks while any exists (a DMA may still read or write them).
    quarantined: u32,
}

/// Spill copies in flight before a new boundary spill waits for them to land (the boundary that
/// crosses it is queued whole).
pub const SPILL_AHEAD_INFLIGHT_BYTES: u64 = 256 << 20;

/// Whether the spill-ahead thread spills another boundary. While a restore is in flight it keeps
/// only a quarter of `headroom`: a concurrent device-to-host spill halved the restore copies'
/// bandwidth (26B BF16 at 1.8 sessions/s: 14 -> 5-7 GB/s), and an attach waits on them.
#[cfg(test)]
fn spill_ahead_wanted(pending: u64, available: u64, headroom: u64, restoring: bool) -> bool {
    spill_ahead_wanted_cap(
        pending,
        available,
        headroom,
        SPILL_AHEAD_INFLIGHT_BYTES,
        restoring,
    )
}

fn spill_ahead_wanted_cap(
    pending: u64,
    available: u64,
    headroom: u64,
    inflight_cap: u64,
    restoring: bool,
) -> bool {
    let target = if restoring { headroom / 4 } else { headroom };
    pending < inflight_cap && available + pending < target
}

/// One pinned allocation per chunk of host tier slots.
const HOST_CHUNK_BYTES: u64 = 1 << 30;
/// Spills whose device buffer is still held; at the cap the oldest is waited for.
const SPILL_INFLIGHT: usize = 4;

impl HostTier {
    /// Bytes of the next chunk, while fewer than a chunk of slots are free under the cap.
    fn wants_chunk(&self) -> Option<u64> {
        let have = self.slots.len() as u32;
        if self.free.len() >= self.chunk_slots as usize || have >= self.cap_slots {
            return None;
        }
        Some(u64::from(self.chunk_slots.min(self.cap_slots - have)) * self.slot_bytes)
    }

    fn add_chunk(&mut self, ptr: u64, bytes: u64) {
        for i in 0..bytes / self.slot_bytes {
            self.free.push(self.slots.len() as u32);
            self.slots.push(ptr + i * self.slot_bytes);
        }
        self.chunks.push((ptr, bytes));
    }

    fn release_slot(&mut self, slot: u32) {
        self.free.push(slot);
    }

    fn forget_spill(&mut self, id: u64) {
        self.in_flight.retain(|&(i, _)| i != id);
    }

    /// Device bytes of the spills in flight: `trim_cache` counts them as freed, so a trim
    /// queues the copies and returns without waiting; they come free at the next reap.
    fn pending_bytes(&self) -> u64 {
        self.in_flight.iter().map(|&(_, b)| b).sum()
    }
}

fn pending_spill_bytes(inner: &Inner) -> u64 {
    inner.host.as_ref().map_or(0, HostTier::pending_bytes)
}

/// A published boundary's sliding-window snapshot buffer.
struct Snap {
    /// Monotonic identity (slot holds, the boundary tree and the host tier key by it).
    id: u64,
    store: SnapStore,
    bytes: u64,
    rows: u32,
    tail: Vec<u32>,
    /// [`chain_hash`] of the published `tokens[..rows]` (the [`Await`] identity).
    chain: u64,
    users: usize,
    last_used: u64,
    kind: Kind,
    /// Boundary tree: requests that attached this boundary and have not published a
    /// continuation of it (nor touched it) — a parallel pair's second request whose publish
    /// strict mode refused, a cancelled request. Each is an expected continuation without a
    /// boundary of its own: the single-continuation retire waits for them (only LRU takes
    /// such a boundary); the count never drops for a request that ended without publishing.
    pending: u32,
    /// Boundary tree: requests whose prompt ended at this boundary (it published it, or found
    /// it already published) and that no continuation has superseded yet. Two of them (a
    /// parallel pair, a retry) expect two continuations, which may diverge: the first one's
    /// child does not retire the boundary the second still needs (only LRU takes it).
    ends: u32,
    /// A session's newest boundary (`X-Session-Id`, [`VmmKv::hold_session`]): protected from
    /// LRU until this instant (eviction takes it only once nothing unprotected is left), then
    /// demoted: the snapshot and the blocks only it kept attachable are freed.
    protect_until: Option<std::time::Instant>,
    /// A spill whose fence failed: the device buffer is valid but never freed, never spilled.
    quarantined: bool,
    /// Boundary tree: the longest retained boundary strictly below `rows`
    /// on this chain when this one was published, and the retained boundaries whose canonical
    /// parent this one is. Unlinked synchronously by every free (`unlink_snapshot`).
    parent: Option<u64>,
    children: Vec<u64>,
    referenced: bool,
    /// Attaches served; a session's own boundary is attached at most once (its next turn).
    attaches: u32,
    /// Published at a prompt's shared-prefix end ([`VmmKv::share_rows`]): seen on two prompts.
    share: bool,
}

struct Inner {
    tracks: Vec<Track>,
    blocks: Vec<Block>,
    free_ids: Vec<u32>,
    /// Zero-ref physical handles kept for reuse instead of released
    /// ([`VmmKv::enable_block_pool`]); every entry is `block_bytes` long.
    pooled: Vec<u64>,
    /// Background-thread queue once [`VmmKv::enable_deferred_reclaim`] is on:
    /// zero-ref handles are released there and retired windows unmapped
    /// there. `None` = every driver call happens on the caller's thread.
    jobs: Option<std::sync::mpsc::Sender<Job>>,
    /// A [`Job::CopyOut`] for this seq is queued or running.
    copying: Vec<bool>,
    /// [`CopySlot::Spare`] handles, counted against the reuse pool cap with `pooled`.
    spares: u32,
    /// [`VmmKv::enable_stale_reserve`]: the reclaimer leaves a retired window's private blocks
    /// mapped while they and the pool fit the pool cap.
    stale_reserve: bool,
    /// A [`copy_out`] chunk is reading `seq`'s row-0 window mappings with the lock released.
    copy_reading: Vec<bool>,
    /// Whole blocks mapped per sequence (uniform across tracks/heads).
    seq_blocks: Vec<u32>,
    cache: PrefixCache,
    /// Radix node identity → the block ids backing it, ordered [track][head].
    node_blocks: FxHashMap<(u32, u32), Vec<u32>>,
    /// Whole-block prefix → snapshots at boundaries within the next block.
    /// None holds prefixes shorter than one physical block.
    published: FxHashMap<Option<(u32, u32)>, Vec<Snap>>,
    snapshot_tick: u64,
    /// Recency of boundaries published cold ([`COLD_BAND`]): below every `snapshot_tick`.
    cold_tick: u64,
    /// Monotonic publish id, used as the radix `owner_seq` so slot reuse can
    /// never collide two nodes on the same key.
    next_pub: u32,
    seqs: Vec<SlotSeq>,
    stats: VmmStats,
    /// Sub-`block_rows` matching ([`VmmKv::enable_fine_matching`]): 0 = off, the default.
    /// The driver cannot back anything smaller than `block_rows` physically (measured,
    /// `hsa_vmm.rs::small_vmem_handles_probe_sub_granule_sharing` — every requested size
    /// consumed exactly one full granule), so content below it can only ever be SHARED via
    /// small deduplicated copies, never multi-mapped; this is that copy path, chunked at
    /// `fine_rows` instead of leaving everything below the floor one large private blob.
    fine_rows: u32,
    /// Use fine matching for any prompt shorter than this many rows; at or above it, the
    /// ordinary `block_rows` path (unchanged) applies, matching every sibling group's own
    /// native granularity again as it already does once content clears `block_rows` — see
    /// [`VmmKv::enable_fine_matching`].
    fine_ceiling: u32,
    /// A second, independent radix tree at `fine_rows` granularity — never touches `cache`,
    /// `node_blocks` or `published`, which stay exactly as they were for `block_rows`.
    fine_cache: Option<PrefixCache>,
    /// One small owned snapshot per fine node, keyed the same way `published` is
    /// (`(pid, chunk index)` from whoever first published that exact content) — reusing
    /// [`Snap`] as a plain, refcount-free "one shared copy of `fine_rows` rows" record.
    /// `users`/`last_used`/`referenced` are unused here: fine chunks are
    /// never evicted in this version (see the module note above `enable_fine_matching`), so
    /// nothing needs pinning against a concurrent evictor.
    fine_published: FxHashMap<Option<(u32, u32)>, Vec<Snap>>,
    fine_next_pub: u32,
    /// [`VmmKv::enable_strict_publish`]: off by default. Set on the one pool per
    /// `SharedPrefix` whose snapshot carries per-row scales copied over `[0, rows)` rather
    /// than just the tail (`SharedPrefix::copy_snapshot`'s `if group == 0` branch) — the only
    /// place a stale/fresh mismatch across two different prefills of the same content is
    /// observable, since every OTHER tensor's snapshot copy is tail-only and therefore always
    /// freshly produced by whichever publish call is running, never re-copying rows already
    /// covered by pre-existing (possibly differently-valued) whole blocks.
    strict_publish: bool,
    /// [`VmmKv::enable_shared_publish`]: the hash of each slot's current sequence's leading
    /// [`LEAD_ROWS`] tokens once recorded, and how many sequences recorded each hash.
    lead: Vec<Option<u64>>,
    lead_seen: FxHashMap<u64, u32>,
    /// Slots between [`VmmKv::try_attach`] and [`VmmKv::prefill_done`]: their recorded prompt
    /// is being prefilled and its whole-block boundaries are about to be published
    /// ([`VmmKv::inflight_prefix`]).
    prefilling: Vec<bool>,
    /// Per slot waiting in [`VmmKv::inflight_prefix`]: the boundary it will attach to, kept by
    /// eviction and retire until the slot attaches or begins another sequence.
    awaited: Vec<Option<Await>>,
    /// Snapshot id → the `published` key holding it.
    by_id: FxHashMap<u64, Option<(u32, u32)>>,
    next_snap_id: u64,
    /// The KV block store behind `SnapStore::Blocks` snapshots ([`VmmKv::enable_block_store`]).
    block_store: Option<Arc<dyn SnapBlocks>>,
    /// The store holds every full-layer row of a boundary (its `Prefix` blocks): no whole
    /// block is multi-mapped, a publish takes no block references and an attach maps nothing
    /// (the engine gathers the rows into the slot's own blocks). Strict publish is moot.
    block_prefix: bool,
    /// Last [`demote_expired`] sweep: at most one per [`SESSION_SWEEP`].
    session_sweep: Option<std::time::Instant>,
    /// [`VmmKv::enable_host_tier`]: `None` = evicted snapshots are freed.
    host: Option<HostTier>,
    /// Recent prompt heads ([`note_share`]).
    recent: std::collections::VecDeque<Box<[u32]>>,
    /// Per seq: where its prompt stops matching a recent prompt ([`VmmKv::share_rows`]).
    share: Vec<u32>,
    /// Bytes of zero-ref blocks handed to the reclaimer thread ([`Job::Release`]) so far:
    /// released, but not yet visible to [`VmmOps::free_bytes`] (`trim_cache`).
    release_queued: u64,
    /// `PLOW_PFX_TRACE` attribution of the next snapshot free ([`with_cause`]).
    drop_mech: Mechanism,
    drop_trigger: Trigger,
    /// The pressure trim's last [`VmmOps::free_bytes`] sample (the trace's pool gauge).
    free_sample: Option<(u64, std::time::Instant)>,
    /// Churn-aware device pressure window for backends without an external `block_store`
    /// (e.g. AMD `SharedPrefix` / standalone `VmmKv`).
    pressure: crate::memory::ChurnPressure,
}

/// Run `f` with the trace's drop attribution set; the previous one is restored after, so a
/// nested cause (a retire cascade inside an eviction) reports its own.
fn with_cause<R>(
    inner: &mut Inner,
    mech: Option<Mechanism>,
    trigger: Option<Trigger>,
    f: impl FnOnce(&mut Inner) -> R,
) -> R {
    let prev = (inner.drop_mech, inner.drop_trigger);
    if let Some(m) = mech {
        inner.drop_mech = m;
    }
    if let Some(t) = trigger {
        inner.drop_trigger = t;
    }
    let r = f(inner);
    (inner.drop_mech, inner.drop_trigger) = prev;
    r
}

fn trace_gauges(inner: &Inner) -> pfx_trace::Gauges {
    pfx_trace::Gauges {
        snapshot_bytes: inner.stats.snapshot_bytes,
        cache_bytes: inner.stats.cache_bytes,
        host_bytes: inner.stats.host_snapshot_bytes,
        snaps_live: inner.by_id.len() as u64,
        free_bytes: inner.free_sample.map(|(b, _)| b),
        free_age_s: inner
            .free_sample
            .map(|(_, t)| (t.elapsed().as_secs_f64() * 1e3).round() / 1e3),
    }
}

#[allow(clippy::too_many_arguments)]
fn trace_attach(
    seq: usize,
    prompt: Vec<u32>,
    radix_blocks: usize,
    block_rows: u32,
    rows: u32,
    snap: Option<(u64, Kind)>,
    host: bool,
    inner: &Inner,
) {
    pfx_trace::emit(pfx_trace::Event::Attach(Box::new(pfx_trace::AttachEv {
        t: std::time::Instant::now(),
        slot: seq as u32,
        prompt,
        radix_blocks: radix_blocks as u32,
        block_rows,
        rows,
        snap: snap.map(|(id, _)| id),
        kind: snap.map_or(0, |(_, k)| k.bits()),
        host,
        gauges: trace_gauges(inner),
    })));
}

enum PublishLocked {
    Done { unused_snapshot: Option<SnapStore> },
    NeedSnapshot,
}

struct Shared {
    ops: Arc<dyn VmmOps>,
    geo: VmmGeometry,
    block_bytes: u64,
    block_rows: u32,
    /// Blocks per head window (`head_span / block_bytes`).
    bph: u32,
    head_span: u64,
    /// Cache soft cap in bytes (0 = only OOM-driven eviction).
    cache_cap: u64,
    /// Real-pressure floor in bytes (0 = off, the default): while positive AND
    /// [`VmmOps::free_bytes`] reports a number, `trim_cache` evicts to keep free device
    /// memory at or above this instead of consulting `cache_cap` at all — see
    /// [`VmmKv::enable_pressure_eviction`]. Atomic: set once after construction, like
    /// `pool_cap`, so `trim_cache` (which only ever borrows `&Shared`) can read it.
    cache_min_free: AtomicU64,
    /// How long [`VmmKv::begin_seq`] waits for a queued copy-out of its seq before swapping row 0
    /// inline ([`VmmKv::enable_release_retire`]).
    admission_wait_us: AtomicU64,
    /// Signalled by [`copy_out`] whenever `copying[seq]` or `copy_reading[seq]` clears.
    copy_cv: parking_lot::Condvar,
    /// Wakes `vmm-host-tier` ([`host_tier_thread`]) for a prefetch, a chunk or shutdown, and
    /// an attach waiting on a prefetch's restore.
    host_cv: parking_lot::Condvar,
    host_stop: std::sync::atomic::AtomicBool,
    host_armed: std::sync::atomic::AtomicBool,
    /// Max handles the reuse pool may hold (0 = pooling off, the default).
    /// Set once by [`VmmKv::enable_block_pool`]; atomic only so `deref_block`
    /// can read it without threading a config borrow through `Inner`.
    pool_cap: AtomicU32,
    inner: Mutex<Inner>,
    /// Per-seq mapped-row frontier, readable lock-free on the decode path.
    frontier: Vec<AtomicU32>,
    generation: Vec<AtomicU64>,
    /// Bumped by every change to what [`rows_for`] can match (published blocks and snapshots), so
    /// a [`PrefixProbe`] reader may keep a prompt's rows until it moves.
    cache_gen: AtomicU64,
    /// Block-store restores for the `vmm-restore` worker ([`VmmKv::spawn_spill_ahead`]); `None`
    /// = no worker, prefetches restore inline.
    restore_jobs: Mutex<Option<std::collections::VecDeque<RestoreJob>>>,
    restore_cv: parking_lot::Condvar,
}

/// A queued block-store restore: a host-resident boundary (snapshot id), or the host-resident
/// blocks of a device boundary (store handle; blocks it shares with a spilled boundary).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RestoreJob {
    Snapshot(u64),
    Blocks(u64),
}

/// Queue bound: a burst of arrivals beyond it restores at admission instead.
const RESTORE_JOBS_MAX: usize = 256;

fn cache_changed(s: &Shared) {
    s.cache_gen.fetch_add(1, Ordering::Release);
}

/// The VMM-backed KV pool + prefix cache. One per engine; owns the VA
/// reservations, the physical block slab, the radix cache and the pre-mapper
/// thread. Everything is reclaimed on Drop (the lifecycle-test contract).
pub struct VmmKv {
    prefix_reuse: bool,
    /// [`Self::enable_release_retire`].
    release_retire: bool,
    /// [`Self::enable_shared_publish`].
    shared_publish: bool,
    shared: Arc<Shared>,
    premap_tx: Option<std::sync::mpsc::Sender<Job>>,
    premap_join: Option<std::thread::JoinHandle<()>>,
    /// Pre-creator thread ([`Self::enable_block_pool`]): stop flag + join.
    precreate: Option<(
        Arc<std::sync::atomic::AtomicBool>,
        std::thread::JoinHandle<()>,
    )>,
    /// [`Self::enable_host_tier`]'s chunk allocator and prefetch thread.
    host_join: Option<std::thread::JoinHandle<()>>,
    /// [`Self::spawn_spill_ahead`]: stop flag + join.
    spill_ahead: Option<(
        Arc<std::sync::atomic::AtomicBool>,
        std::thread::JoinHandle<()>,
    )>,
    /// [`Self::spawn_spill_ahead`]'s restore worker: stop flag + join.
    restorer: Option<(
        Arc<std::sync::atomic::AtomicBool>,
        std::thread::JoinHandle<()>,
    )>,
}

impl VmmKv {
    /// Reserve every (full layer, K|V) VA window (cheap — µs each, probe [6]),
    /// size the sharing block, and spawn the pre-mapper.
    ///
    /// `block_hint` is the requested sharing-block size in bytes (64 MiB-class
    /// per the feasibility review); it is clamped to the head window and
    /// rounded to the driver granularity. `cache_cap` soft-caps cache-held
    /// bytes (0 = unbounded, eviction on OOM only).
    pub fn new(
        ops: Arc<dyn VmmOps>,
        geo: VmmGeometry,
        block_hint: u64,
        cache_cap: u64,
    ) -> Result<Self> {
        Self::new_with_policy(ops, geo, block_hint, cache_cap, true, None)
    }

    /// Share explicitly listed, equally shaped tensors, including unpaired MLA caches.
    pub fn new_tensors(
        ops: Arc<dyn VmmOps>,
        geo: VmmGeometry,
        block_hint: u64,
        cache_cap: u64,
        tensors: &[(u32, u32)],
    ) -> Result<Self> {
        Self::new_with_policy(ops, geo, block_hint, cache_cap, true, Some(tensors))
    }

    pub fn new_live(ops: Arc<dyn VmmOps>, geo: VmmGeometry, block_hint: u64) -> Result<Self> {
        Self::new_with_policy(ops, geo, block_hint, 0, false, None)
    }

    pub fn prefix_reuse(&self) -> bool {
        self.prefix_reuse
    }

    fn new_with_policy(
        ops: Arc<dyn VmmOps>,
        geo: VmmGeometry,
        block_hint: u64,
        cache_cap: u64,
        prefix_reuse: bool,
        tensors: Option<&[(u32, u32)]>,
    ) -> Result<Self> {
        let tensors = tensors.map_or_else(
            || {
                geo.full_layers
                    .iter()
                    .flat_map(|&layer| [(layer, 0), (layer, 1)])
                    .collect()
            },
            <[_]>::to_vec,
        );
        let mut unique = rustc_hash::FxHashSet::default();
        if tensors.is_empty()
            || tensors.iter().any(|&(layer, tensor)| {
                !geo.full_layers.contains(&layer) || !unique.insert((layer, tensor))
            })
        {
            return Err(RuntimeError::Rejected(
                "vmm: invalid or duplicate cache tensor tracks".into(),
            ));
        }
        let gran = ops.granularity()?;
        let row_bytes = geo.row_bytes();
        let head_span = geo.max_ctx as u64 * row_bytes;
        let block_bytes = geo.block_bytes(gran, block_hint)?;
        let block_rows = (block_bytes / row_bytes) as u32;
        let bph = (head_span / block_bytes) as u32;

        let span = geo.batch as u64 * geo.kvh_full as u64 * head_span;
        let ntracks = tensors.len();
        let tracks = Vec::with_capacity(ntracks);
        let nslots = (geo.batch * geo.kvh_full * bph) as usize;

        // Dummy pool: the radix cache's `runs` are unused here (the payload
        // rides the `placed` side tables), so the geometry only has to be
        // internally consistent and overflow-free. `block_rows` is the REAL
        // block granularity though — the cache verifies node tokens against
        // the prompt at that chunking.
        let cache = PrefixCache::new(
            GrowablePool {
                base: 0,
                kv_factor: 1,
                kv_heads: 1,
                max_seqs: u32::MAX,
                head_slot_bytes: 1 << 32,
            },
            block_rows as u64,
            1,
        )
        .expect("dummy radix pool geometry");

        let batch = geo.batch as usize;
        let shared = Arc::new(Shared {
            ops,
            geo,
            block_bytes,
            block_rows,
            bph,
            head_span,
            cache_cap,
            cache_min_free: AtomicU64::new(0),
            admission_wait_us: AtomicU64::new(5_000),
            copy_cv: parking_lot::Condvar::new(),
            host_cv: parking_lot::Condvar::new(),
            host_stop: std::sync::atomic::AtomicBool::new(false),
            host_armed: std::sync::atomic::AtomicBool::new(false),
            pool_cap: AtomicU32::new(0),
            inner: Mutex::new(Inner {
                tracks,
                blocks: Vec::new(),
                free_ids: Vec::new(),
                pooled: Vec::new(),
                jobs: None,
                copying: vec![false; batch],
                spares: 0,
                stale_reserve: false,
                copy_reading: vec![false; batch],
                seq_blocks: vec![0; batch],
                cache,
                node_blocks: FxHashMap::default(),
                published: FxHashMap::default(),
                snapshot_tick: COLD_BAND,
                cold_tick: 0,
                next_pub: 0,
                seqs: (0..batch).map(|_| SlotSeq::default()).collect(),
                stats: VmmStats::default(),
                fine_rows: 0,
                fine_ceiling: 0,
                fine_cache: None,
                fine_published: FxHashMap::default(),
                fine_next_pub: 0,
                strict_publish: false,
                lead: vec![None; batch],
                lead_seen: FxHashMap::default(),
                prefilling: vec![false; batch],
                awaited: vec![None; batch],
                by_id: FxHashMap::default(),
                next_snap_id: 0,
                block_store: None,
                block_prefix: false,
                session_sweep: None,
                host: None,
                recent: std::collections::VecDeque::new(),
                share: vec![0; batch],
                release_queued: 0,
                drop_mech: Mechanism::Other,
                drop_trigger: Trigger::None,
                free_sample: None,
                pressure: crate::memory::ChurnPressure::default(),
            }),
            frontier: (0..batch).map(|_| AtomicU32::new(0)).collect(),
            generation: (0..batch).map(|_| AtomicU64::new(0)).collect(),
            cache_gen: AtomicU64::new(0),
            restore_jobs: Mutex::new(None),
            restore_cv: parking_lot::Condvar::new(),
        });
        let mut pool = VmmKv {
            prefix_reuse,
            release_retire: false,
            shared_publish: false,
            shared: Arc::clone(&shared),
            premap_tx: None,
            premap_join: None,
            precreate: None,
            host_join: None,
            spill_ahead: None,
            restorer: None,
        };
        {
            let mut inner = shared.inner.lock();
            for (layer, tensor) in tensors {
                let va = shared.ops.reserve(span)?;
                inner.tracks.push(Track {
                    layer,
                    tensor,
                    va,
                    slots: vec![Slot::Empty; nslots],
                    copy: Vec::new(),
                });
            }
        }

        // Pre-mapper: keeps the NEXT block mapped ahead of decode growth so
        // the 2048-token boundary never stalls a step (plan verdict §4 —
        // ~6.8 ms if synchronous, free when overlapped). `advise` feeds it;
        // `ensure_rows` in the step path is the correctness backstop.
        let (tx, rx) = std::sync::mpsc::channel::<Job>();
        pool.premap_tx = Some(tx);
        let premap_shared = Arc::clone(&shared);
        let join = std::thread::Builder::new()
            .name("vmm-premap".into())
            .spawn(crate::config::inherit(move || {
                while let Ok(job) = rx.recv() {
                    let s = &premap_shared;
                    match job {
                        Job::Premap {
                            seq,
                            pos,
                            generation,
                        } => {
                            // The next block only once decode is within an eighth of a block
                            // of it (256 steps at 2048 rows, vs a ~7 ms map): mapping it as
                            // soon as a block starts held one idle column per slot (32 MiB on
                            // Gemma-4-12B BF16, 2 GiB at 64 slots) the prefix cache could use.
                            let lead = (s.block_rows / 8).max(1);
                            let ahead = u32::from(pos % s.block_rows + lead >= s.block_rows);
                            let target = ((pos / s.block_rows) + 1 + ahead)
                                .saturating_mul(s.block_rows)
                                .min(s.geo.max_ctx);
                            if s.frontier[seq as usize].load(Ordering::Acquire) < target {
                                if let Err(e) =
                                    ensure_rows(s, seq as usize, target, Some(generation))
                                {
                                    // Non-fatal here: the synchronous backstop in the
                                    // step path surfaces the real error.
                                    tracing::warn!(error = %e, seq, target, "vmm pre-map failed");
                                }
                            }
                        }
                        Job::Retire(seq) => reclaim_stale(s, seq as usize),
                        Job::CopyOut { seq, generation } => copy_out(s, seq as usize, generation),
                        Job::DropSpare { track, slot } => drop_spare(s, track as usize, slot),
                        Job::Refill => refill_spares(s),
                        Job::Release(handle) => {
                            let _turn = reclaim_turn();
                            s.ops.release(handle);
                        }
                        Job::Sync(reply) => {
                            let _ = reply.send(());
                        }
                    }
                }
            }))
            .map_err(|e| RuntimeError::Device(format!("vmm premap thread: {e}")))?;
        pool.premap_join = Some(join);

        // The VA window, so a device fault address can be attributed to the KV pool (or ruled out).
        let (va_lo, va_hi) = {
            let inner = shared.inner.lock();
            inner.tracks.iter().fold((u64::MAX, 0u64), |(lo, hi), t| {
                (lo.min(t.va), hi.max(t.va + span))
            })
        };
        tracing::info!(
            va_lo = format_args!("{va_lo:#x}"),
            va_hi = format_args!("{va_hi:#x}"),
            full_layers = shared.geo.full_layers.len(),
            kv_elem = shared.geo.elem,
            kv_elem_slide = shared.geo.elem_slide,
            block_mib = block_bytes >> 20,
            block_rows,
            bph,
            va_gib = (span * ntracks as u64) as f64 / (1u64 << 30) as f64,
            "vmm kv pool up (full layers VMM-backed, sliding on cudaMalloc)"
        );
        Ok(pool)
    }

    /// Turn on physical-block reuse: zero-ref blocks park in a pool (up to
    /// `cap_bytes`) instead of being released, and `ensure_rows` draws from
    /// the pool before calling the driver — the request path pays map +
    /// set_access (µs-class) instead of `cuMemCreate`'s serial page commit
    /// (~13 GiB/s measured, 5-30 ms of TTFT for a fresh sequence's first
    /// window). A background thread pre-creates roughly two window columns'
    /// worth of blocks so even the FIRST request after load skips the commit.
    ///
    /// Opt-in (engines call this off `PLOW_KV_POOL_MIB`, default 512): pooled
    /// blocks hold VRAM while idle, and the exact-driver-call-count unit tests
    /// rely on the default-off behavior.
    pub fn enable_block_pool(&mut self, cap_bytes: u64) {
        use std::sync::atomic::AtomicBool;
        let s = &self.shared;
        let cap_blocks = (cap_bytes / s.block_bytes).min(u32::MAX as u64) as u32;
        s.pool_cap.store(cap_blocks, Ordering::Relaxed);
        if cap_blocks == 0 || self.precreate.is_some() {
            return;
        }
        // Two window columns for a fresh sequence: what `ensure_rows` maps
        // before decode settles into the premap thread's +2 lookahead.
        let ntracks = s.inner.lock().tracks.len() as u32;
        let target = (ntracks * s.geo.kvh_full * 2).min(cap_blocks) as usize;
        if target == 0 {
            return;
        }
        let stop = Arc::new(AtomicBool::new(false));
        let (t_s, t_stop) = (Arc::clone(&self.shared), Arc::clone(&stop));
        let join = std::thread::Builder::new()
            .name("vmm-kv-pool".into())
            .spawn(crate::config::inherit(move || {
                for _ in 0..target {
                    if t_stop.load(Ordering::Acquire) || t_s.inner.lock().pooled.len() >= target {
                        break;
                    }
                    // Create OUTSIDE the lock — this thread must never add
                    // its commit latency to a concurrent request's
                    // `ensure_rows`.
                    match t_s.ops.create(t_s.block_bytes) {
                        Ok(h) => {
                            let mut inner = t_s.inner.lock();
                            inner.pooled.push(h);
                            inner.stats.blocks_pooled += 1;
                            inner.stats.blocks_created += 1;
                        }
                        // Best-effort: a card too full to pre-create serves
                        // demand through create_block's evict-on-OOM path.
                        Err(_) => break,
                    }
                }
            }));
        if let Ok(j) = join {
            self.precreate = Some((stop, j));
        }
    }

    /// Recycle retired blocks up to `cap_bytes` without committing HBM before demand.
    pub fn enable_block_recycling(&mut self, cap_bytes: u64) {
        let cap_blocks = (cap_bytes / self.shared.block_bytes).min(u32::MAX as u64) as u32;
        self.shared.pool_cap.store(cap_blocks, Ordering::Relaxed);
    }

    /// Keep every published prefix (whole shared blocks and private boundary snapshots
    /// alike) until the device is actually short on memory, instead of trimming as soon as
    /// `cache_cap` bytes of cache are held. While `min_free_bytes > 0` and
    /// [`VmmOps::free_bytes`] answers, `trim_cache` evicts LRU-first only enough to keep
    /// free device memory at or above `min_free_bytes`, and does not consult `cache_cap` at
    /// all — a backend that cannot report `free_bytes` (the default) makes this a no-op and
    /// `trim_cache` keeps using `cache_cap`, so requesting pressure mode on an unsupported
    /// backend degrades to today's behaviour rather than disabling eviction outright.
    /// Off by default (`min_free_bytes == 0`): every existing caller is unaffected.
    pub fn enable_pressure_eviction(&mut self, min_free_bytes: u64) {
        self.shared
            .cache_min_free
            .store(min_free_bytes, Ordering::Relaxed);
    }

    /// Spill evicted boundary snapshots to pinned host memory instead of freeing them, up to
    /// `cap_bytes` in `slot_bytes` slots (the largest snapshot the engine publishes), and
    /// restore them over PCIe when a prompt attaches to one (or ahead of it: `PrefixProbe::
    /// prefetch`). The tier is the second level of the boundary tree's LRU: a device eviction
    /// spills, a full tier drops its least recently used host snapshot. Every pinned chunk is
    /// allocated here, at bring-up (the first proves the backend has a host tier; a failed
    /// one caps the tier); the background thread only restores prefetches. Off by default.
    ///
    /// Pinned pages are host RAM nobody else can reclaim, so the cap is cut to `MemAvailable −
    /// reserve_bytes` first: a 120 GB tier on a shared 249 GB box left two co-tenant compiler
    /// runs nothing, and the kernel's OOM killer took the server (the largest RSS).
    pub fn enable_host_tier(&mut self, cap_bytes: u64, slot_bytes: u64) -> Result<()> {
        let s = &self.shared;
        let cap_bytes = match host_mem_available() {
            Some((avail, total)) if cap_bytes.saturating_add(host_reserve(total)) > avail => {
                let reserve_bytes = host_reserve(total);
                let allowed = avail.saturating_sub(reserve_bytes);
                tracing::warn!(
                    requested_mib = cap_bytes >> 20,
                    available_mib = avail >> 20,
                    reserve_mib = reserve_bytes >> 20,
                    capped_mib = allowed >> 20,
                    "vmm host tier: cap cut to leave the host its reserve"
                );
                allowed
            }
            _ => cap_bytes,
        };
        let cap_slots = u32::try_from(cap_bytes / slot_bytes.max(1)).unwrap_or(u32::MAX);
        if slot_bytes == 0 || cap_slots == 0 {
            return Err(RuntimeError::Rejected(
                "vmm: host tier smaller than one snapshot".into(),
            ));
        }
        let chunk_slots = u32::try_from((HOST_CHUNK_BYTES / slot_bytes).max(1))
            .unwrap_or(u32::MAX)
            .min(cap_slots);
        let mut tier = HostTier {
            slot_bytes,
            cap_slots,
            chunk_slots,
            chunks: Vec::new(),
            slots: Vec::new(),
            free: Vec::new(),
            in_flight: std::collections::VecDeque::new(),
            prefetch: std::collections::VecDeque::new(),
            quarantined: 0,
        };
        let bytes = tier.wants_chunk().expect("an empty tier wants a chunk");
        let ptr = s.ops.host_tier_alloc(bytes)?;
        tier.add_chunk(ptr, bytes);
        // The rest up front, here at bring-up: pinning takes the driver's context lock (1 GiB
        // is 100 ms-class), and growth while serving stalled every engine launch behind it
        // (lab: 2-18 s TTFT stalls while the tier grew).
        let started = std::time::Instant::now();
        while (tier.slots.len() as u32) < tier.cap_slots {
            let n = chunk_slots.min(tier.cap_slots - tier.slots.len() as u32);
            let bytes = u64::from(n) * slot_bytes;
            match s.ops.host_tier_alloc(bytes) {
                Ok(ptr) => tier.add_chunk(ptr, bytes),
                Err(error) => {
                    tier.cap_slots = tier.slots.len() as u32;
                    tracing::warn!(
                        error = %error,
                        capacity_mib = (tier.slots.len() as u64 * slot_bytes) >> 20,
                        "vmm host tier: pinned allocation failed, tier capped"
                    );
                    break;
                }
            }
        }
        tracing::info!(
            capacity_mib = (tier.slots.len() as u64 * slot_bytes) >> 20,
            ms = started.elapsed().as_millis() as u64,
            "vmm host tier: pinned at bring-up"
        );
        // The worker first: nothing may spill or prefetch into a tier without it (a prefetch
        // would wait on it forever).
        let shared = Arc::clone(s);
        let join = match std::thread::Builder::new()
            .name("vmm-host-tier".into())
            .spawn(crate::config::inherit(move || host_tier_thread(&shared)))
        {
            Ok(join) => join,
            Err(e) => {
                for &(chunk, chunk_bytes) in &tier.chunks {
                    s.ops.host_tier_free(chunk, chunk_bytes);
                }
                return Err(RuntimeError::Device(format!(
                    "vmm: spawn vmm-host-tier: {e}"
                )));
            }
        };
        {
            let mut inner = s.inner.lock();
            inner.stats.host_capacity_bytes = tier.slots.len() as u64 * slot_bytes;
            inner.host = Some(tier);
            // Under the lock the worker waits on: it parks until there is work.
            s.host_cv.notify_all();
        }
        s.host_armed.store(true, Ordering::Release);
        self.host_join = Some(join);
        Ok(())
    }

    /// Give memory back for an allocation outside this pool that failed for lack of it (a
    /// lazily instantiated graph): release pooled blocks, then evict cached prefixes until the
    /// device reports `bytes` above the pressure floor free. `false` = nothing was freed.
    pub fn relieve(&self, bytes: u64) -> bool {
        let s = &*self.shared;
        let mut inner = s.inner.lock();
        let mut freed = false;
        while let Some(handle) = inner.pooled.pop() {
            inner.stats.blocks_pooled -= 1;
            s.ops.release(handle);
            freed = true;
        }
        let target = s
            .cache_min_free
            .load(Ordering::Relaxed)
            .saturating_add(bytes);
        let queued = inner.release_queued;
        while s
            .ops
            .free_bytes()
            .is_some_and(|free| free + (inner.release_queued - queued) < target)
        {
            if !with_cause(&mut inner, None, Some(Trigger::Relieve), |inner| {
                evict_one(s, inner, false)
            }) {
                break;
            }
            freed = true;
        }
        // Under deferred reclaim the evictions are only queued; the caller retries its allocation
        // as soon as this returns, so wait for the pool thread to release them (lock dropped
        // first: the thread's jobs take it).
        let deferred = inner.release_queued != queued;
        drop(inner);
        if deferred {
            self.sync_reclaim();
        }
        freed
    }

    /// Return all physical KV cache and sequence window memory to the driver:
    /// leaves zero physical device memory committed while preserving the VA window tracks.
    pub fn evict_all(&self) {
        let s = &self.shared;
        let mut inner = s.inner.lock();
        for seq in 0..s.geo.batch as usize {
            release_window(s, &mut inner, seq);
            s.frontier[seq].store(0, Ordering::Relaxed);
        }
        for (_, ids) in std::mem::take(&mut inner.node_blocks) {
            for id in ids {
                deref_block(s, &mut inner, id);
            }
        }
        inner.by_id.clear();
        for (_, snapshots) in std::mem::take(&mut inner.published) {
            for snap in snapshots {
                match snap.store {
                    SnapStore::Device(_) if snap.quarantined => {}
                    SnapStore::Device(va) => s.ops.free(va),
                    SnapStore::Spilling { va, fence, .. } => match s.ops.fence_wait(fence) {
                        Ok(()) => s.ops.free(va),
                        Err(_) => {}
                    },
                    SnapStore::Host(_) | SnapStore::Restoring(_) => {}
                    SnapStore::Blocks { handle, .. } => {
                        if let Some(hook) = &inner.block_store {
                            hook.release(handle);
                        }
                    }
                }
            }
        }
        for t in &mut inner.tracks {
            for (va, slots) in &mut t.copy {
                for (i, slot) in slots.iter_mut().enumerate() {
                    if let CopySlot::Spare(handle) = std::mem::replace(slot, CopySlot::Empty) {
                        s.ops.unmap(*va + i as u64 * s.block_bytes, s.block_bytes);
                        s.ops.release(handle);
                    }
                }
            }
        }
        inner.stats.cache_blocks = 0;
        inner.stats.cache_bytes = 0;
        inner.stats.snapshot_bytes = 0;
        inner.stats.host_snapshots = 0;
        inner.stats.host_snapshot_bytes = 0;
        inner.stats.host_capacity_bytes = 0;
        while let Some(handle) = inner.pooled.pop() {
            s.ops.release(handle);
        }
        inner.stats.blocks_pooled = 0;
        if let Some(fresh_cache) = PrefixCache::new(
            GrowablePool {
                base: 0,
                kv_factor: 1,
                kv_heads: 1,
                max_seqs: u32::MAX,
                head_slot_bytes: 1 << 32,
            },
            s.block_rows as u64,
            1,
        ) {
            inner.cache = fresh_cache;
        }
    }

    /// Take slot recycling off the caller's thread: [`Self::begin_seq`] keeps a
    /// private row-0 block in place and hands the rest of the window to the
    /// pool thread (see [`retire_window`]); zero-ref handles past the pool cap
    /// are released there too. Opt-in — the AMD engines call this; the CUDA
    /// pool and the exact-driver-call-count tests keep the synchronous path.
    pub fn enable_deferred_reclaim(&mut self) {
        if let Some(tx) = &self.premap_tx {
            self.shared.inner.lock().jobs = Some(tx.clone());
        }
    }

    /// Keep a retired window's private blocks mapped for the slot's next occupant instead of
    /// having the pool thread unmap them, so its admission reuses them in place (no map or
    /// set_access on the request path). Bounded: stale plus pooled blocks stay within the reuse
    /// pool cap, beyond which the reclaimer unmaps as before, and [`create_block`] unmaps a kept
    /// block of any slot before it would report OOM. Needs [`Self::enable_deferred_reclaim`].
    pub fn enable_stale_reserve(&mut self) {
        let mut inner = self.shared.inner.lock();
        inner.stale_reserve = inner.jobs.is_some();
    }

    /// Move the inline row-0 unmap of a recycled slot out of admission: [`Self::retire_released`]
    /// has the pool thread give the cache copies of the slot's shared row-0 blocks ([`copy_out`]),
    /// so the next [`Self::begin_seq`] keeps row 0 in place. Maps the spare pool now
    /// ([`refill_spares`], sized by the reuse pool cap). Needs [`Self::enable_deferred_reclaim`]
    /// and the pool cap first.
    pub fn enable_release_retire(&mut self) {
        let inner = self.shared.inner.lock();
        if let Some(tx) = &inner.jobs {
            self.release_retire = true;
            let _ = tx.send(Job::Refill);
        }
    }

    /// Publish a boundary inside a block (a prompt's or a generation's end) only once the
    /// sequence's leading [`LEAD_ROWS`] tokens were recorded by another sequence
    /// ([`Self::try_attach`], an in-flight wait, or an earlier publish): those match only their
    /// own tail, so a workload of unique prompts pays no snapshot copies for them; a replayed
    /// prompt or a multi-turn continuation publishes them from its second sighting on.
    /// Whole-block boundaries publish on the first sighting: they have no tail, so they are
    /// what a later request sharing the prefix (a system prompt) attaches to, and a prompt
    /// shorter than one block has none. Off by default; the CUDA engine enables it from
    /// `PLOW_VMM_PUBLISH_SHARED`.
    pub fn enable_shared_publish(&mut self) {
        self.shared_publish = true;
    }

    /// A request waits in [`Self::inflight_prefix`] for the boundary at `tokens[..rows]`.
    pub fn checkpoint_awaited(&self, tokens: &[u32], rows: u32) -> bool {
        if rows == 0 || rows as usize > tokens.len() {
            return false;
        }
        let inner = self.shared.inner.lock();
        if inner.awaited.iter().all(Option::is_none) {
            return false;
        }
        let want = Await {
            chain: chain_hash(&tokens[..rows as usize]),
            rows,
        };
        inner.awaited.contains(&Some(want))
    }

    /// Smallest awaited checkpoint boundary `p` aligned to `step` with `lo_excl < p < hi_excl`
    /// whose prefix matches `tokens[..p]`. Locks once and does zero hashing when nothing is
    /// awaited in range.
    pub fn awaited_checkpoint_in(
        &self,
        tokens: &[u32],
        lo_excl: u32,
        hi_excl: u32,
        step: u32,
    ) -> Option<u32> {
        let hi_excl = hi_excl.min(tokens.len() as u32);
        if step == 0 || lo_excl.saturating_add(1) >= hi_excl {
            return None;
        }
        let mut candidates: smallvec::SmallVec<[Await; 8]> = smallvec::SmallVec::new();
        {
            let inner = self.shared.inner.lock();
            for entry in inner.awaited.iter().flatten() {
                if entry.rows > lo_excl && entry.rows < hi_excl && entry.rows % step == 0 {
                    candidates.push(*entry);
                }
            }
        }
        if candidates.is_empty() {
            return None;
        }
        candidates.sort_unstable_by_key(|a| a.rows);
        let mut last_rows = 0u32;
        let mut last_hash = 0u64;
        for cand in candidates {
            if cand.rows != last_rows {
                last_rows = cand.rows;
                last_hash = chain_hash(&tokens[..cand.rows as usize]);
            }
            if last_hash == cand.chain {
                return Some(cand.rows);
            }
        }
        None
    }

    /// Prompt rows of `seq`'s current sequence (0 before its `try_attach`).
    pub fn prompt_rows(&self, seq: usize) -> u32 {
        self.shared.inner.lock().seqs[seq].prompt_rows as u32
    }

    /// Rows where `seq`'s prompt stops sharing a recent prompt's prefix (0: none worth a
    /// boundary). Valid from `try_attach` to the next `begin_seq`.
    pub fn share_rows(&self, seq: usize) -> u32 {
        self.shared.inner.lock().share[seq]
    }

    /// The request in `seq` finished: queue its [`Job::CopyOut`] ([`Self::enable_release_retire`]).
    pub fn retire_released(&self, seq: usize) {
        if !self.release_retire {
            return;
        }
        let s = &self.shared;
        let mut inner = s.inner.lock();
        if inner.copying[seq] {
            return;
        }
        let generation = s.generation[seq].load(Ordering::Acquire);
        let job = Job::CopyOut {
            seq: seq as u32,
            generation,
        };
        if inner.jobs.as_ref().is_some_and(|tx| tx.send(job).is_ok()) {
            inner.copying[seq] = true;
        }
    }

    /// Test hook: route retire/release jobs to a queue nobody services, so
    /// "the reclaimer has not run yet" is a state a test can hold. The
    /// returned receiver keeps the queue open; jobs in it are dropped with it.
    #[cfg(test)]
    fn stall_reclaim(&mut self) -> std::sync::mpsc::Receiver<Job> {
        let (tx, rx) = std::sync::mpsc::channel();
        self.shared.inner.lock().jobs = Some(tx);
        rx
    }

    /// Block until every retire/release queued so far has been processed.
    pub fn sync_reclaim(&self) {
        let Some(tx) = &self.premap_tx else { return };
        let (reply, done) = std::sync::mpsc::channel();
        if tx.send(Job::Sync(reply)).is_ok() {
            let _ = done.recv();
        }
    }

    /// VA base of the (layer, tensor) full-layer KV tensor — what the engine
    /// puts in the tensor table instead of a cudaMalloc base. `tensor`: 0 = K,
    /// 1 = V. `None` when `layer` is not a full layer.
    pub fn tensor_va(&self, layer: u32, tensor: u32) -> Option<u64> {
        let inner = self.shared.inner.lock();
        inner
            .tracks
            .iter()
            .find(|t| t.layer == layer && t.tensor == tensor)
            .map(|t| t.va)
    }

    /// Tokens per sharing block — the prefix-match granularity.
    pub fn block_rows(&self) -> u32 {
        self.shared.block_rows
    }

    /// The pool's sizes and publication rules, for the prefix trace header.
    pub fn trace_header(&self, h: &mut pfx_trace::Header) {
        let s = &self.shared;
        h.block_rows = s.block_rows;
        h.block_bytes = s.block_bytes;
        h.cache_cap = s.cache_cap;
        h.min_free = s.cache_min_free.load(Ordering::Relaxed);
        h.strict_publish = s.inner.lock().strict_publish;
        h.share_min_rows = SHARE_MIN_ROWS as u32;
        h.recent_prompts = RECENT_PROMPTS as u32;
        h.recent_rows = RECENT_ROWS as u32;
    }

    pub fn geometry(&self) -> &VmmGeometry {
        &self.shared.geo
    }

    /// Mapped-row frontier for `seq` (lock-free; the per-step fast check).
    pub fn mapped_rows(&self, seq: usize) -> u32 {
        self.shared.frontier[seq].load(Ordering::Acquire)
    }

    /// Synchronously map blocks until at least `rows` rows are writable for
    /// `seq` across every full-layer track and head. OOM evicts cache LRU
    /// nodes before failing.
    pub fn ensure_rows(&self, seq: usize, rows: u32) -> Result<()> {
        ensure_rows(&self.shared, seq, rows, None)
    }

    /// Decode-growth hint: ask the pre-mapper to keep the next block mapped
    /// beyond `pos`. Never blocks; drops silently after shutdown.
    pub fn advise(&self, seq: usize, pos: u32) {
        if let Some(tx) = &self.premap_tx {
            let generation = self.shared.generation[seq].load(Ordering::Acquire);
            let _ = tx.send(Job::Premap {
                seq: seq as u32,
                pos,
                generation,
            });
        }
    }

    /// Start a new sequence in `seq`: release the previous sequence's radix
    /// references and unmap+deref its window (cached blocks survive through
    /// the cache's own references).
    pub fn begin_seq(&self, seq: usize) {
        let s = &self.shared;
        let t_wait = std::time::Instant::now();
        let mut copy_pending = false;
        if self.release_retire {
            // A queued copy-out finishing costs copies; the inline swap it saves is ~12 ms of
            // serialized ioctls. Outside the engine section, so the job's own driver calls run.
            let wait =
                std::time::Duration::from_micros(s.admission_wait_us.load(Ordering::Relaxed));
            let deadline = std::time::Instant::now() + wait;
            let mut inner = s.inner.lock();
            while inner.copying[seq] && !s.copy_cv.wait_until(&mut inner, deadline).timed_out() {}
            copy_pending = inner.copying[seq];
        }
        let copy_wait = t_wait.elapsed();
        let _section = EngineSection::enter();
        let mut inner = s.inner.lock();
        s.generation[seq].fetch_add(1, Ordering::Release);
        // The bump stops the next copy-out chunk; the one in flight still reads row 0, which the
        // inline swap below may unmap.
        let t_chunk = std::time::Instant::now();
        while inner.copy_reading[seq] {
            s.copy_cv.wait(&mut inner);
        }
        let chunk_wait = t_chunk.elapsed();
        release_prefix_hold(s, &mut inner, seq);
        inner.lead[seq] = None;
        inner.prefilling[seq] = false;
        inner.awaited[seq] = None;
        // A request that ended without continuing its attach keeps its `pending` on the
        // boundary (never retired behind a sibling; LRU takes it).
        inner.seqs[seq].lineage = None;
        inner.share[seq] = 0;
        let before = inner.stats;
        let t0 = std::time::Instant::now();
        let unmapped = if inner.jobs.is_some() {
            retire_window(s, &mut inner, seq)
        } else {
            release_window(s, &mut inner, seq)
        };
        let t1 = std::time::Instant::now();
        trim_cache(s, &mut inner);
        let after = inner.stats;
        let pooled = after.blocks_pooled - before.blocks_pooled;
        if crate::config::RuntimeConfig::get().pf_packlog {
            eprintln!(
                "PACKLOG SEQ seq={seq} unmapped={unmapped} window_us={} trim_us={} wait_us={}",
                (t1 - t0).as_micros(),
                t1.elapsed().as_micros(),
                (copy_wait + chunk_wait).as_micros()
            );
        }
        tracing::debug!(
            seq,
            unmapped,
            kept = after.blocks_kept - before.blocks_kept,
            stale = after.blocks_stale,
            pooled,
            released = (before.blocks_live - after.blocks_live).saturating_sub(pooled),
            nodes_evicted = after.nodes_evicted - before.nodes_evicted,
            window_us = (t1 - t0).as_micros() as u64,
            trim_us = t1.elapsed().as_micros() as u64,
            copy_wait_us = copy_wait.as_micros() as u64,
            copy_pending,
            chunk_wait_us = chunk_wait.as_micros() as u64,
            "vmm begin_seq"
        );
    }

    /// Release a finished request's cache holds while retaining its writable KV mappings.
    /// CUDA's inactive decode rows can still write at the saved frontier.
    /// Free `bytes` more device memory than is free now (and at least `bytes` above the pressure
    /// floor) for an allocation outside the pool (a live ring commit, a co-tenant load): the
    /// store's reclaimable chunks first, then LRU boundaries, as the pressure trim does.
    /// Releases already queued count as made (they land on the store's free thread). Returns
    /// whether anything was released or queued; `false` without a pressure floor.
    pub fn reclaim_above_floor(&self, bytes: u64) -> bool {
        let s = &self.shared;
        let floor = s.cache_min_free.load(Ordering::Relaxed);
        if floor == 0 {
            return false;
        }
        let mut inner = s.inner.lock();
        let free = s.ops.free_bytes().unwrap_or(0);
        let bytes = free.saturating_sub(floor).saturating_add(bytes);
        let coming = |inner: &Inner| {
            s.ops.free_bytes().unwrap_or(0)
                + inner.release_queued
                + pending_spill_bytes(inner)
                + inner
                    .block_store
                    .as_ref()
                    .map_or(0, |hook| hook.pending_spill_bytes())
        };
        let before = coming(&inner);
        trim_cache_above(s, &mut inner, evict_one, bytes);
        coming(&inner) > before
    }

    pub fn release_prefix(&self, seq: usize) {
        let s = &self.shared;
        let mut inner = s.inner.lock();
        release_prefix_hold(s, &mut inner, seq);
        trim_cache(s, &mut inner);
    }

    pub fn finish_attach(&self, seq: usize) {
        let s = &self.shared;
        let mut inner = s.inner.lock();
        release_snapshot_hold(s, &mut inner, seq);
        trim_cache(s, &mut inner);
    }

    /// Try to attach a cached prefix of `prompt` into `seq`'s windows:
    /// longest radix match, clipped to the longest **published boundary**
    /// (snapshot available) and to `< prompt.len()` so at least the last
    /// token is recomputed by prefill. On a hit the shared
    /// blocks are multi-mapped (refcounted) and the snapshot handle returned.
    /// On miss the prompt's hashes are still recorded for `publish`.
    /// Rows [`Self::try_attach`] would restore for `prompt` right now (0 = a miss), with no
    /// side effect on the cache: no references, recency, statistics or slot state.
    pub fn cached_rows(&self, prompt: &[u32]) -> u32 {
        if !self.prefix_reuse {
            return 0;
        }
        cached_rows(&self.shared, prompt)
    }

    /// A [`PrefixProbe`] for the serve layer's admission order (`None` without prefix reuse).
    pub fn prefix_probe(&self) -> Option<PrefixProbe> {
        self.prefix_reuse
            .then(|| PrefixProbe(Arc::clone(&self.shared), Arc::from([])))
    }

    pub fn try_attach(&self, seq: usize, prompt: &[u32]) -> Result<Option<Attach>> {
        self.try_attach_keyed(seq, prompt, None)
    }

    /// The block-store handle `prompt` would attach, when its boundary lives in the store.
    pub fn attach_handle(&self, prompt: &[u32], key: Option<&PrefixKey>) -> Option<u64> {
        let s = &self.shared;
        let mut inner = s.inner.lock();
        let id = attach_target(s, &mut inner, prompt, key)?;
        match snap_ref(&inner, id)?.store {
            SnapStore::Blocks { handle, .. } => Some(handle),
            _ => None,
        }
    }

    /// [`Self::try_attach`] with the prompt's block hashes already computed (by the DP router);
    /// a key for another block size or prompt is ignored and the prompt hashed here.
    pub fn try_attach_keyed(
        &self,
        seq: usize,
        prompt: &[u32],
        key: Option<PrefixKey>,
    ) -> Result<Option<Attach>> {
        if !self.prefix_reuse {
            return Ok(None);
        }
        let _section = EngineSection::enter();
        let s = &self.shared;
        let traced = pfx_trace::on().then(|| prompt.to_vec());
        let mut inner = s.inner.lock();
        inner.stats.tokens_queried += prompt.len() as u64;
        inner.prefilling[seq] = true;
        inner.awaited[seq] = None;
        if inner.fine_rows > 0 && (prompt.len() as u64) < u64::from(inner.fine_ceiling) {
            return try_attach_fine(&mut inner, seq, prompt);
        }
        note_lead(&mut inner, seq, prompt);
        let hashes = match key {
            Some(k) if k.fits(s.block_rows, prompt) => k.hashes,
            _ => hash_blocks(prompt, s.block_rows),
        };
        let aligned = &prompt[..hashes.len() * s.block_rows as usize];

        let m = inner.cache.lookup(&hashes, aligned);
        let mut chosen = None;
        for blocks in 0..=m.blocks {
            let node = blocks.checked_sub(1).map(|i| m.placed[i]);
            if let Some(snapshots) = inner.published.get(&node) {
                let start = blocks * s.block_rows as usize;
                for snap in snapshots {
                    if (snap.rows as usize) < prompt.len()
                        && prompt.get(start..snap.rows as usize) == Some(snap.tail.as_slice())
                        && chosen.is_none_or(|(_, _, rows)| snap.rows > rows)
                    {
                        chosen = Some((blocks, snap.id, snap.rows));
                    }
                }
            }
        }
        note_share(
            &mut inner,
            seq,
            prompt,
            chosen.map_or(0, |(_, _, rows)| rows),
        );
        let Some((pick, snap_id, rows)) = chosen else {
            if let Some(p) = traced {
                trace_attach(seq, p, m.blocks, s.block_rows, 0, None, false, &inner);
            }
            inner.stats.attach_misses += 1;
            inner.stats.tokens_lost_miss += prompt.len() as u64;
            inner.cache.release(&hashes, m.blocks);
            inner.seqs[seq] = SlotSeq {
                hashes,
                tokens: prompt.to_vec(),
                prompt_rows: prompt.len(),
                held: 0,
                snapshot: None,
                ..Default::default()
            };
            return Ok(None);
        };
        inner.stats.attach_hits += 1;
        inner.stats.tokens_attached += rows as u64;
        if pick < m.blocks {
            // Keep references only on the attached prefix of the path.
            inner.cache.release(&hashes, m.blocks);
            let again = inner.cache.lookup(&hashes[..pick], aligned);
            debug_assert_eq!(again.blocks, pick);
        }
        let placed: Vec<(u32, u32)> = m.placed[..pick].to_vec();
        inner.seqs[seq] = SlotSeq {
            hashes,
            tokens: prompt.to_vec(),
            prompt_rows: prompt.len(),
            held: pick,
            snapshot: Some(snap_id),
            lineage: Some(snap_id),
            attached: Some(snap_id),
            ..Default::default()
        };
        inner.snapshot_tick += 1;
        let tick = inner.snapshot_tick;
        let snap = snap_mut(&mut inner, snap_id).expect("chosen snapshot is published");
        snap.users += 1;
        snap.pending += 1;
        snap.last_used = tick;
        snap.referenced = true;
        snap.attaches += 1;
        let (kind, snap_bytes) = (snap.kind, snap.bytes);
        // A prefetch's restore or background spill in flight: wait on `host_cv` (`users` holds it).
        while matches!(
            snap_ref(&inner, snap_id).expect("held").store,
            SnapStore::Restoring(_)
                | SnapStore::Blocks {
                    state: BlockState::Restoring | BlockState::Spilling,
                    ..
                }
        ) {
            s.host_cv.wait(&mut inner);
        }
        let snap = snap_mut(&mut inner, snap_id).expect("held");
        let mut restore = None;
        let mut restore_blocks = None;
        match snap.store {
            SnapStore::Device(_) => {}
            SnapStore::Blocks { handle, state } => {
                if state == BlockState::Host {
                    snap.store = SnapStore::Blocks {
                        handle,
                        state: BlockState::Restoring,
                    };
                    restore_blocks = Some(handle);
                }
            }
            // The attach beats the spill: keep the device copy, give the slot back.
            SnapStore::Spilling { va, slot, fence } => match s.ops.fence_wait(fence) {
                Ok(()) => {
                    snap.store = SnapStore::Device(va);
                    let tier = inner.host.as_mut().expect("a spilling snapshot has a tier");
                    tier.forget_spill(snap_id);
                    tier.release_slot(slot);
                }
                Err(error) => {
                    // Completion unproven: the host slot is never reused, the device buffer
                    // (still intact: a D2H copy only reads it) never freed.
                    quarantine(s, &mut inner, snap_id, &error);
                }
            },
            // Owned by this attach until the copy lands: a prefetch or another attach of the
            // same snapshot waits on `host_cv` instead of starting a second restore.
            SnapStore::Host(slot) => {
                snap.store = SnapStore::Restoring(slot);
                restore = Some(slot);
            }
            SnapStore::Restoring(_) => unreachable!("waited above"),
        }
        let restore = restore.map(|slot| {
            let tier = inner.host.as_ref().expect("a host snapshot has a tier");
            (slot, tier.slots[slot as usize])
        });
        if let Some(p) = traced {
            let snap = Some((snap_id, kind));
            let host = restore.is_some();
            trace_attach(seq, p, m.blocks, s.block_rows, rows, snap, host, &inner);
        }
        // The ancestors as they are now: the restore wait above released the lock.
        let parent = snap_ref(&inner, snap_id).expect("held").parent;
        let snap = snap_ref(&inner, snap_id).expect("held");
        let snap_va = snap.device_va().unwrap_or(0);
        let blocks = snap.store.blocks();
        let lost = prompt.len() as u64 - u64::from(rows);
        let st = &mut inner.stats;
        let (hits, got, miss) = if kind.has(Kind::PROMPT_END) || kind.has(Kind::TURN_END) {
            (
                &mut st.attach_prompt_end,
                &mut st.tokens_attached_prompt_end,
                &mut st.tokens_lost_prompt_end,
            )
        } else if kind.has(Kind::SHARED_END) {
            (
                &mut st.attach_shared,
                &mut st.tokens_attached_shared,
                &mut st.tokens_lost_shared,
            )
        } else {
            (
                &mut st.attach_block,
                &mut st.tokens_attached_block,
                &mut st.tokens_lost_block,
            )
        };
        *hits += 1;
        *got += u64::from(rows);
        *miss += lost;
        let mut attach = Attach {
            rows,
            snap_va,
            snap_bytes,
            segments: Vec::new(),
            blocks,
        };
        let hook = inner.block_store.clone();
        // A continuation hit keeps the chain's ancestors (its system prompt end) warm.
        policy::refresh_ancestors(&mut inner, parent, tick);

        // COMMIT the whole attach under the lock — slot table, refcounts,
        // frontier — but only COLLECT the driver work. The map/set_access
        // calls are ~69 µs each (ms-scale for a long prefix) and used to
        // serialize the pre-mapper and every other slot behind this lock.
        // Deferring them is safe: slot ownership is arbitrated here, so
        // concurrent ensure_rows can only ever touch OTHER window slots
        // (disjoint VAs), and the driver itself is thread-safe. The blocks
        // can't die mid-flight — the refs taken here keep them.
        let mut unmaps: Vec<u64> = Vec::new();
        let mut frees: Vec<u64> = Vec::new();
        let mut maps: Vec<(u64, u64)> = Vec::new();

        // The attach takes window columns [0, pick). Resolve the block each of those slots will
        // hold before touching any, so a missing payload leaves the window as it was.
        let kvh = s.geo.kvh_full as usize;
        let pick = placed.len();
        // Prefix mode: the slot keeps its own blocks (`ensure_rows` grows them, the engine
        // gathers the rows); the radix references above are all the attach takes.
        let block_prefix = inner.block_prefix;
        let mut prefix_ids: Vec<Vec<u32>> = Vec::with_capacity(pick);
        for key in placed.iter().filter(|_| !block_prefix) {
            let Some(ids) = inner.node_blocks.get(key).cloned() else {
                // Give back the restore this attach claimed, or its waiters never wake.
                if let Some((slot, _)) = restore {
                    if let Some(snap) = snap_mut(&mut inner, snap_id) {
                        snap.store = SnapStore::Host(slot);
                    }
                    s.host_cv.notify_all();
                }
                if let Some(handle) = restore_blocks {
                    if let Some(snap) = snap_mut(&mut inner, snap_id) {
                        snap.store = SnapStore::Blocks {
                            handle,
                            state: BlockState::Host,
                        };
                    }
                    s.host_cv.notify_all();
                }
                return Err(RuntimeError::Device(format!(
                    "vmm: node {key:?} has no block payload"
                )));
            };
            debug_assert_eq!(ids.len(), inner.tracks.len() * kvh);
            prefix_ids.push(ids);
        }

        // Settle the window under the lock. In [0, pick):
        //  * a slot that already maps the very block the prefix puts there is KEPT: no unmap, no
        //    map, refcount unchanged (the retired occupant's reference becomes this mapping's).
        //    That is turn 2 landing in turn 1's slot, whose stale columns ARE the published
        //    blocks. It cannot race the reclaimer: `reclaim_stale` unmaps only a slot it finds
        //    `Stale` under this lock, and the slot is `Live` before the lock drops;
        //  * any other mapping (`begin_seq`'s private column 0, another occupant's stale block)
        //    is dropped first, since its VA is about to take another handle.
        // Past the prefix, stale columns stay `Stale` for the reclaimer, exactly as
        // `retire_window` left them: unreachable, unmapped off-thread, claimable first by
        // `ensure_rows`. Only a live mapping there is dropped, as before.
        for t in (0..inner.tracks.len()).filter(|_| !block_prefix) {
            for h in 0..s.geo.kvh_full {
                for k in 0..s.bph {
                    let slot = slot_index(s, seq, h, k);
                    let va = slot_va(s, &inner.tracks[t], seq, h, k);
                    let Some(ids) = prefix_ids.get(k as usize) else {
                        if let Slot::Live(id) = inner.tracks[t].slots[slot] {
                            inner.tracks[t].slots[slot] = Slot::Empty;
                            unmaps.push(va);
                            if let Some(hnd) = unref_block(s, &mut inner, id) {
                                frees.push(hnd);
                            }
                        }
                        continue;
                    };
                    let id = ids[t * kvh + h as usize];
                    inner.stats.blocks_shared_mapped += 1;
                    match inner.tracks[t].slots[slot] {
                        Slot::Live(held) if held == id => {
                            inner.stats.blocks_attach_kept += 1;
                            continue;
                        }
                        Slot::Stale(held) if held == id => {
                            inner.tracks[t].slots[slot] = Slot::Live(id);
                            inner.stats.blocks_stale -= 1;
                            inner.stats.blocks_attach_kept += 1;
                            continue;
                        }
                        _ => {}
                    }
                    if let Some(old) = take_slot(&mut inner, t, slot) {
                        unmaps.push(va);
                        if let Some(hnd) = unref_block(s, &mut inner, old) {
                            frees.push(hnd);
                        }
                    }
                    maps.push((va, inner.blocks[id as usize].handle));
                    inner.blocks[id as usize].refs += 1;
                    inner.tracks[t].slots[slot] = Slot::Live(id);
                }
            }
        }
        if !block_prefix {
            inner.seq_blocks[seq] = pick as u32;
            s.frontier[seq].store(pick as u32 * s.block_rows, Ordering::Release);
        }
        drop(inner);

        // Drive the driver lock-free. Unmaps precede maps (slot 0 is reused).
        for &va in &unmaps {
            s.ops.unmap(va, s.block_bytes);
        }
        for &h in &frees {
            s.ops.release(h);
        }
        // A host-resident snapshot comes back to a fresh device buffer here, with the lock
        // released like the maps below (`alloc_snapshot` evicts on OOM under the lock; this
        // snapshot's `users` keeps it out of the eviction). Failure is a miss: the window is
        // unwound before any of `maps` landed and the snapshot stays on the host.
        let restored = match (restore, restore_blocks) {
            (Some((_, host_ptr)), _) => {
                Some(restore_snapshot(s, host_ptr, snap_bytes).map(|va| (Some(va), true)))
            }
            (None, Some(handle)) => Some(
                hook.as_ref()
                    .expect("a block snapshot has a store")
                    .restore(handle)
                    .map(|all_dev| (None, all_dev)),
            ),
            (None, None) => None,
        };
        if let Some(result) = restored {
            match result {
                Ok((va, all_dev)) => {
                    let mut inner = s.inner.lock();
                    let tick = inner.snapshot_tick;
                    let snap = snap_mut(&mut inner, snap_id).expect("held");
                    match (va, restore, snap.store) {
                        (Some(va), Some((slot, _)), store) => {
                            debug_assert!(matches!(store, SnapStore::Restoring(r) if r == slot));
                            snap.store = SnapStore::Device(va);
                            attach.snap_va = va;
                            snap.last_used = tick;
                            inner.host.as_mut().unwrap().release_slot(slot);
                            inner.stats.host_snapshots -= 1;
                            inner.stats.host_snapshot_bytes -= snap_bytes;
                            inner.stats.snapshot_bytes += snap_bytes;
                            inner.stats.cache_bytes += snap_bytes;
                            inner.stats.snapshots_restored += 1;
                        }
                        (None, None, SnapStore::Blocks { handle, .. }) if all_dev => {
                            snap.store = SnapStore::Blocks {
                                handle,
                                state: BlockState::Device,
                            };
                            snap.last_used = tick;
                            inner.stats.host_snapshots -= 1;
                            inner.stats.host_snapshot_bytes -= snap_bytes;
                            inner.stats.snapshot_bytes += snap_bytes;
                            inner.stats.cache_bytes += snap_bytes;
                            inner.stats.snapshots_restored += 1;
                        }
                        // Device slab OOM left some blocks on host: keep `BlockState::Host` so
                        // stats and state stay honest while `blocks_gather` still reads those
                        // host blocks in-place instead of unwinding to a full re-prefill.
                        (None, None, SnapStore::Blocks { handle, .. }) => {
                            snap.store = SnapStore::Blocks {
                                handle,
                                state: BlockState::Host,
                            };
                            snap.last_used = tick;
                        }
                        _ => unreachable!("restore source and snapshot store agree"),
                    }
                    s.host_cv.notify_all();
                }
                Err(error) => {
                    tracing::warn!(error = %error, "vmm host tier: restore failed, attach is a miss");
                    let unlanded: rustc_hash::FxHashSet<u64> =
                        maps.iter().map(|&(va, _)| va).collect();
                    let mut inner = s.inner.lock();
                    let hashes = inner.seqs[seq].hashes.clone();
                    let tokens = std::mem::take(&mut inner.seqs[seq].tokens);
                    if let Some(snap) = snap_mut(&mut inner, snap_id) {
                        snap.pending -= 1;
                        snap.store = match (restore, snap.store) {
                            (Some((slot, _)), _) => SnapStore::Host(slot),
                            (None, SnapStore::Blocks { handle, .. }) => SnapStore::Blocks {
                                handle,
                                state: BlockState::Host,
                            },
                            (None, other) => other,
                        };
                    }
                    s.host_cv.notify_all();
                    let orphans = unwind_attach(s, &mut inner, seq, pick, kvh, &unlanded);
                    inner.stats.attach_hits -= 1;
                    inner.stats.attach_misses += 1;
                    inner.stats.tokens_attached -= rows as u64;
                    let st = &mut inner.stats;
                    let (hits, got, miss) =
                        if kind.has(Kind::PROMPT_END) || kind.has(Kind::TURN_END) {
                            (
                                &mut st.attach_prompt_end,
                                &mut st.tokens_attached_prompt_end,
                                &mut st.tokens_lost_prompt_end,
                            )
                        } else if kind.has(Kind::SHARED_END) {
                            (
                                &mut st.attach_shared,
                                &mut st.tokens_attached_shared,
                                &mut st.tokens_lost_shared,
                            )
                        } else {
                            (
                                &mut st.attach_block,
                                &mut st.tokens_attached_block,
                                &mut st.tokens_lost_block,
                            )
                        };
                    *hits -= 1;
                    *got -= u64::from(rows);
                    *miss -= prompt.len() as u64 - u64::from(rows);
                    st.tokens_lost_miss += prompt.len() as u64;
                    if pfx_trace::on() {
                        pfx_trace::emit(pfx_trace::Event::AttachUnwound { slot: seq as u32 });
                    }
                    inner.seqs[seq] = SlotSeq {
                        hashes,
                        prompt_rows: tokens.len(),
                        tokens,
                        held: 0,
                        snapshot: None,
                        ..Default::default()
                    };
                    drop(inner);
                    for hnd in orphans {
                        s.ops.release(hnd);
                    }
                    return Ok(None);
                }
            }
        }
        // Map every granule, then grant access with ONE set_access per
        // contiguous VA run — set_access is the ~69 µs call, and consecutive
        // blocks of one (track, head) window are VA-adjacent, so an N-block
        // prefix costs O(tracks × heads) grants instead of O(N × ...).
        maps.sort_unstable_by_key(|&(va, _)| va);
        let mut mapped = 0usize; // maps[..mapped] are live on the device
        let mut err: Option<RuntimeError> = None;
        for &(va, handle) in &maps {
            match s.ops.map(va, s.block_bytes, handle) {
                Ok(()) => mapped += 1,
                Err(e) => {
                    err = Some(e);
                    break;
                }
            }
        }
        if err.is_none() {
            let mut i = 0usize;
            while i < maps.len() {
                let start = maps[i].0;
                let mut end = start + s.block_bytes;
                while i + 1 < maps.len() && maps[i + 1].0 == end {
                    i += 1;
                    end += s.block_bytes;
                }
                if let Err(e) = s.ops.set_access(start, end - start) {
                    err = Some(e);
                    break;
                }
                i += 1;
            }
        }
        if let Some(e) = err {
            let unlanded: rustc_hash::FxHashSet<u64> =
                maps[mapped..].iter().map(|&(va, _)| va).collect();
            let mut inner = s.inner.lock();
            // The attach never happened: its expected continuation is gone too.
            if inner.seqs[seq].lineage.take().is_some() {
                if let Some(snap) = snap_mut(&mut inner, snap_id) {
                    snap.pending = snap.pending.saturating_sub(1);
                }
            }
            let orphans = unwind_attach(s, &mut inner, seq, pick, kvh, &unlanded);
            drop(inner);
            for hnd in orphans {
                s.ops.release(hnd);
            }
            if pfx_trace::on() {
                pfx_trace::emit(pfx_trace::Event::AttachUnwound { slot: seq as u32 });
            }
            return Err(e);
        }
        Ok(Some(attach))
    }

    /// `seq`'s prompt is fully prefilled and its prompt-end publish has run (or was skipped):
    /// nothing more of it is in flight for [`Self::inflight_prefix`] to wait on.
    pub fn prefill_done(&self, seq: usize) {
        if !self.prefix_reuse {
            return;
        }
        self.shared.inner.lock().prefilling[seq] = false;
    }

    /// `seq` stopped waiting in [`Self::inflight_prefix`] without attaching (a cancelled or
    /// abandoned admission): drop its reservation.
    /// `seq`'s request carries `X-Session-Id` (boundary tree): its prompt end, and the
    /// boundary it attached (refreshed now), are protected from LRU for `ttl` after their last
    /// use, then demoted ([`demote_expired`]). Called once the request is admitted; lasts
    /// until its next `begin_seq`.
    pub fn hold_session(&self, seq: usize, ttl: std::time::Duration) {
        if !self.prefix_reuse || ttl.is_zero() {
            return;
        }
        let mut inner = self.shared.inner.lock();
        inner.seqs[seq].session_ttl = Some(ttl);
        if let Some(id) = inner.seqs[seq].attached {
            if let Some(snap) = snap_mut(&mut inner, id)
                .filter(|s| s.kind.has(Kind::PROMPT_END) || s.kind.has(Kind::TURN_END))
            {
                snap.protect_until = Some(std::time::Instant::now() + ttl);
            }
        }
    }

    pub fn clear_await(&self, seq: usize) {
        if !self.prefix_reuse {
            return;
        }
        self.shared.inner.lock().awaited[seq] = None;
    }

    /// `seq`'s session ended (`signal`): its prompt-end boundary — the one it published or
    /// attached — loses its session protection and drops to the cold LRU band, below every
    /// boundary a live session may still return to, so pressure takes it first. Nothing is
    /// freed here: the boundary stays hashed and attachable (a retry or a later turn of the
    /// same session re-warms it on attach), so a wrong signal costs LRU position, not a
    /// re-prefill. Called at retire, after the turn's own publish, so the request cannot
    /// re-protect what it just demoted.
    pub fn demote_session(&self, seq: usize, signal: DemoteSignal) {
        if !self.prefix_reuse {
            return;
        }
        let mut inner = self.shared.inner.lock();
        inner.seqs[seq].session_ttl = None;
        let Some(id) = inner.seqs[seq].ended.or(inner.seqs[seq].attached) else {
            return;
        };
        inner.cold_tick += 1;
        let cold = inner.cold_tick;
        let Some(snap) = snap_mut(&mut inner, id)
            .filter(|s| s.kind.has(Kind::PROMPT_END) || s.kind.has(Kind::TURN_END))
        else {
            return;
        };
        snap.protect_until = None;
        snap.last_used = cold;
        match signal {
            DemoteSignal::Header => inner.stats.session_end_header += 1,
            DemoteSignal::Abort => inner.stats.session_end_abort += 1,
        }
        tracing::debug!(
            seq,
            id,
            ?signal,
            "vmm prefix: session boundary demoted to cold"
        );
    }

    /// A sequence still prefilling a prompt that shares whole blocks with `prompt`, when its
    /// prompt-end publish will make a longer prefix attachable than the cache offers now:
    /// `(owner seq, rows)`. The owner publishes every block boundary at most `lookback` rows
    /// below its prompt end (the engine's `vmm_publish`; the sliding rings hold that many
    /// rows behind the frontier), so a request sharing those blocks can wait for the
    /// checkpoint instead of recomputing them beside the owner. When it names an owner it
    /// records `seq`'s lead like an attach would, so the owner's publish counts it as a second
    /// sighting ([`Self::enable_shared_publish`]); a prompt that does not wait is recorded
    /// once, by its own attach. Commits nothing else for `seq`.
    ///
    /// The owner also publishes its shared-prefix end ([`Self::share_rows`]) when its prefill
    /// passes it, however far below its prompt end (a system prompt under a long user turn).
    /// While the owner's prefill `frontier` is still below the rows both prompts share, the
    /// request waits for that boundary instead, moved down to where the prompts diverge.
    pub fn inflight_prefix(
        &self,
        seq: usize,
        prompt: &[u32],
        lookback: u32,
        frontier: &[u32],
    ) -> Option<(usize, u32)> {
        if !self.prefix_reuse {
            return None;
        }
        let s = &self.shared;
        let mut inner = s.inner.lock();
        let br = s.block_rows as usize;
        // A reservation lives exactly as long as the wait that made it.
        inner.awaited[seq] = None;
        if prompt.len() < 2
            || (inner.fine_rows > 0 && (prompt.len() as u64) < u64::from(inner.fine_ceiling))
        {
            return None;
        }
        let hashes = hash_blocks(prompt, s.block_rows);
        let aligned = &prompt[..hashes.len() * br];
        let m = inner.cache.lookup(&hashes, aligned);
        let mut cached = 0u32;
        for blocks in 0..=m.blocks {
            let node = blocks.checked_sub(1).map(|i| m.placed[i]);
            if let Some(snapshots) = inner.published.get(&node) {
                let start = blocks * br;
                for snap in snapshots {
                    if (snap.rows as usize) < prompt.len()
                        && prompt.get(start..snap.rows as usize) == Some(snap.tail.as_slice())
                    {
                        cached = cached.max(snap.rows);
                    }
                }
            }
        }
        inner.cache.release(&hashes, m.blocks);
        let state = inner
            .block_store
            .as_ref()
            .is_some_and(|h| h.captures_state());
        let mut best: Option<(usize, u32, bool)> = None;
        for (owner, other) in inner.seqs.iter().enumerate() {
            if owner == seq || !inner.prefilling[owner] {
                continue;
            }
            // Whole blocks both prompts share, verified on the tokens; the owner publishes the
            // boundaries below its own last prompt row and within `lookback` of it, and this
            // prompt must keep a row to recompute after the attach.
            let limit = (prompt.len() - 1).min(other.prompt_rows.saturating_sub(1)) / br;
            let shared = (0..limit)
                .take_while(|&k| {
                    other.tokens.get(k * br..(k + 1) * br) == prompt.get(k * br..(k + 1) * br)
                })
                .count();
            let reachable = other
                .prompt_rows
                .saturating_sub(lookback as usize)
                .div_ceil(br);
            // A recurrent model's owner captures a checkpoint only at a chunk end it has not
            // passed yet (`state_capture_cut`).
            let block_rows = if shared >= reachable
                && !(state && shared * br <= frontier.get(owner).copied().unwrap_or(0) as usize)
            {
                (shared * br) as u32
            } else {
                0
            };
            // The shared-prefix end, 32-row aligned like `note_share`'s.
            let owner_rows = other.prompt_rows.saturating_sub(1).min(other.tokens.len());
            let raw = other.tokens[..owner_rows]
                .iter()
                .zip(&prompt[..prompt.len() - 1])
                .take_while(|(a, b)| a == b)
                .count();
            // Boundary tree: a prompt identical to the owner's up to its last row is the same
            // history (a parallel pair, a retry): the owner's prompt end serves it, so no
            // shared end is named (a window copy no later turn could match; 2026-10-14).
            let same_history = raw >= owner_rows;
            let common = raw / 32 * 32;
            let share = match inner.share[owner] as usize {
                0 => common,
                rows => rows.min(common),
            };
            let share_rows = if share as u64 > u64::from(frontier.get(owner).copied().unwrap_or(0))
                && share >= cached as usize + SHARE_MIN_ROWS
            {
                share as u32
            } else {
                0
            };
            let (rows, at_share) = if share_rows > block_rows {
                (share_rows, !same_history)
            } else {
                (block_rows, false)
            };
            if rows > cached && best.is_none_or(|(_, r, _)| rows > r) {
                best = Some((owner, rows, at_share));
            }
        }
        if let Some((owner, rows, true)) = best {
            inner.share[owner] = rows;
        }
        // The reservation names the boundary the owner will publish: a block checkpoint or a
        // shared end. A same-history wait names none: the owner's prompt end lands newest in
        // LRU and the wait ends when it does.
        inner.awaited[seq] = best
            .filter(|&(owner, rows, at_share)| {
                at_share || rows as usize % br == 0 || inner.share[owner] == rows
            })
            .map(|(_, rows, _)| Await {
                chain: chain_hash(&prompt[..rows as usize]),
                rows,
            });
        if best.is_some() {
            note_lead(&mut inner, seq, prompt);
        }
        best.map(|(owner, rows, _)| (owner, rows))
    }

    /// Publish `seq`'s computed rows: insert `tokens`' whole blocks into
    /// the radix tree (COW — pre-existing nodes are left alone), reference
    /// the backing physical blocks from the cache, and store the boundary's
    /// sliding-window snapshot (`snap_bytes` device bytes, written by `fill`
    /// into a fresh buffer — the engine D2D-copies its rings there).
    ///
    /// `tokens` is the token id per KV row the slot holds — the prompt at
    /// prefill completion, prompt + generated at sequence end (the tail
    /// publish). It must extend the stream recorded at attach time; the
    /// chained block hashes guarantee any prefix the slot already holds
    /// references resolves identically.
    pub fn publish(
        &self,
        seq: usize,
        tokens: &[u32],
        snap_bytes: u64,
        fill: impl FnOnce(u64) -> Result<()>,
    ) -> Result<()> {
        let rows = (tokens.len() / self.block_rows() as usize) as u32 * self.block_rows();
        self.publish_at(seq, tokens, rows, snap_bytes, fill)
    }

    /// [`Self::publish_kind`] as a prompt end.
    pub fn publish_at(
        &self,
        seq: usize,
        tokens: &[u32],
        rows: u32,
        snap_bytes: u64,
        fill: impl FnOnce(u64) -> Result<()>,
    ) -> Result<()> {
        self.publish_kind(seq, tokens, rows, Kind::PROMPT_END, snap_bytes, fill)
    }

    /// Refresh the boundary at `tokens[..rows]` if it is published: newest in LRU, its
    /// ancestors with it. No copy, no allocation, no slot state. `false` = not published.
    pub fn touch(&self, seq: usize, tokens: &[u32], rows: u32, kind: Kind) -> bool {
        if !self.prefix_reuse || rows == 0 || rows as usize > tokens.len() {
            return false;
        }
        let s = &self.shared;
        let hashes = hash_blocks(&tokens[..rows as usize], s.block_rows);
        let mut inner = s.inner.lock();
        let m = inner.cache.lookup(&hashes, tokens);
        inner.cache.release(&hashes, m.blocks);
        let n_pub = hashes.len();
        if m.blocks < n_pub {
            return false;
        }
        let node = n_pub.checked_sub(1).map(|i| m.placed[i]);
        let tail = &tokens[n_pub * s.block_rows as usize..rows as usize];
        let Some(id) = inner.published.get(&node).and_then(|list| {
            list.iter()
                .find(|snap| snap.rows == rows && snap.tail == tail)
                .map(|snap| snap.id)
        }) else {
            return false;
        };
        inner.snapshot_tick += 1;
        let tick = inner.snapshot_tick;
        let share = rows == inner.share[seq];
        let snap = snap_mut(&mut inner, id).expect("found above");
        // Only an attach makes a cold boundary ordinary: its producer's turn-end touch leaves a
        // unique request's prompt end first in line for eviction.
        if !snap.cold() {
            snap.last_used = tick;
        }
        // What a dedup in `publish_locked` would merge: the publisher's kind and flags.
        snap.kind |= kind;
        snap.share |= share;
        let parent = snap.parent;
        policy::refresh_ancestors(&mut inner, parent, tick);
        inner.stats.snapshots_touched += 1;
        if pfx_trace::on() {
            let t = std::time::Instant::now();
            pfx_trace::emit(pfx_trace::Event::Touch { t, id });
        }
        // A touch of the boundary this request's twin published (a same-history pair) is its
        // continuation: the attached parent's `pending` hold ends and the single-continuation
        // rule applies to it now.
        let lineage = inner.seqs[seq].lineage;
        continue_lineage(&mut inner, seq, id, parent);
        let superseded = note_end(&mut inner, seq, id, kind);
        protect(&mut inner, seq, id, kind);
        if let Some(l) = lineage.filter(|&l| l != id && inner.seqs[seq].lineage.is_none()) {
            policy::try_retire(s, &mut inner, l);
        }
        if let Some(a) = superseded {
            policy::try_retire(s, &mut inner, a);
        }
        true
    }

    pub fn publish_kind(
        &self,
        seq: usize,
        tokens: &[u32],
        rows: u32,
        kind: Kind,
        snap_bytes: u64,
        fill: impl FnOnce(u64) -> Result<()>,
    ) -> Result<()> {
        if !self.prefix_reuse {
            return Err(RuntimeError::Rejected(
                "live KV allocation cannot publish prefixes".into(),
            ));
        }
        let s = &self.shared;
        if rows == 0 {
            return Ok(());
        }
        let mut cold = false;
        if self.shared_publish && rows % s.block_rows != 0 {
            let mut inner = s.inner.lock();
            if !note_lead(&mut inner, seq, tokens) {
                // The boundary tree publishes an unseen lead's prompt end anyway, least recently
                // used: it is the conversation's next-turn attach point (a first conversation on
                // a fresh server, or one whose lead is unique, missed its whole turn 2), and an
                // unique one-shot prompt's copy is the first thing eviction takes.
                if !kind.has(Kind::PROMPT_END) && !kind.has(Kind::TURN_END) {
                    inner.stats.publishes_skipped += 1;
                    return Ok(());
                }
                cold = true;
            }
        }
        let generation = s.generation[seq].load(Ordering::Acquire);
        {
            let mut inner = s.inner.lock();
            if let PublishLocked::Done { unused_snapshot } = publish_locked(
                s, &mut inner, seq, tokens, rows, kind, snap_bytes, None, cold,
            )? {
                debug_assert!(unused_snapshot.is_none());
                return Ok(());
            }
        }

        let va = if cold {
            alloc_cold_snapshot(s, snap_bytes)?
        } else {
            alloc_snapshot(s, snap_bytes)?
        };
        if let Err(error) = fill(va) {
            s.ops.free(va);
            return Err(error);
        }
        if s.generation[seq].load(Ordering::Acquire) != generation {
            s.ops.free(va);
            return Err(RuntimeError::Rejected(
                "vmm: sequence changed during prefix publication".into(),
            ));
        }

        let result = {
            let mut inner = s.inner.lock();
            publish_locked(
                s,
                &mut inner,
                seq,
                tokens,
                rows,
                kind,
                snap_bytes,
                Some(SnapStore::Device(va)),
                cold,
            )
        };
        match result {
            Ok(PublishLocked::Done { unused_snapshot }) => {
                if let Some(SnapStore::Device(unused)) = unused_snapshot {
                    s.ops.free(unused);
                }
                Ok(())
            }
            Ok(PublishLocked::NeedSnapshot) => unreachable!("snapshot was supplied"),
            Err(error) => {
                s.ops.free(va);
                Err(error)
            }
        }
    }

    /// Attach the KV block store: boundaries published through [`Self::publish_blocks`] live
    /// there; the pool's own host tier stays off (the store has its own).
    /// `prefix`: the store holds every full-layer row (see `Inner::block_prefix`).
    pub fn enable_block_store(&self, hook: Arc<dyn SnapBlocks>, prefix: bool) {
        let mut inner = self.shared.inner.lock();
        inner.block_store = Some(hook);
        inner.block_prefix = prefix;
    }

    /// Free one boundary (the LRU policy's choice) so a store allocation can retry.
    /// Prefers unlocked `spill_ahead_step` when the block store has a host tier so DMA
    /// submission never holds `VmmKv::inner`.
    pub fn reclaim_one(&self) -> bool {
        let s = &self.shared;
        if s.host_armed.load(Ordering::Relaxed) && spill_ahead_step(s) {
            return true;
        }
        let mut inner = s.inner.lock();
        with_cause(&mut inner, None, Some(Trigger::Oom), |inner| {
            evict_one(s, inner, false)
        })
    }

    /// One step of the spill-ahead policy: the LRU device boundary moves to the block store's
    /// host tier. `false` = no block store, or nothing it would take.
    pub fn spill_ahead_one(&self) -> bool {
        spill_ahead_step(&self.shared)
    }

    /// Spill-ahead thread for a block store with a host tier: while the store's device headroom
    /// is under `headroom` bytes, the LRU boundary moves to the host, so a publish finds free
    /// slots instead of spilling on the engine thread and re-spilling until one copy lands (the
    /// 10 s replay paid 9 ms per publish that way, and the device tier drained to the host far
    /// ahead of need). Completed spills are retired here as well.
    pub fn spawn_spill_ahead(
        &mut self,
        store: Arc<crate::memory::kv_store::KvStore>,
        headroom: u64,
    ) {
        if self.spill_ahead.is_some() {
            return;
        }
        // The store has a host tier: arrival prefetches restore its boundaries (`prefetch`).
        self.shared.host_armed.store(true, Ordering::Release);
        let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let shared = Arc::clone(&self.shared);
        let flag = Arc::clone(&stop);
        let spawned = std::thread::Builder::new()
            .name("vmm-spill-ahead".into())
            .spawn(crate::config::inherit(move || {
                while !flag.load(Ordering::Relaxed) {
                    store.reap();
                    // Spills in flight count as headroom already, and few are queued at once:
                    // the copies share the device-to-host copy engine with the engine's own
                    // readbacks, which waited behind GiB-sized spill bursts (ticks of 0.3-0.9 s
                    // at c32 on Qwen3.8 BF16, 147 MiB state blocks).
                    let inflight_cap = shared
                        .inner
                        .lock()
                        .block_store
                        .as_ref()
                        .map_or(SPILL_AHEAD_INFLIGHT_BYTES, |h| h.inflight_spill_cap());
                    let dev_cap = store.device_cap();
                    // Never drain more than 1/3 of a tight device cache as spill-ahead headroom.
                    let eff_headroom = if dev_cap > 0 {
                        headroom.min(dev_cap / 3).max(inflight_cap.min(dev_cap / 2))
                    } else {
                        headroom
                    };
                    let pending = store.pending_spill_bytes();
                    let spilled = spill_ahead_wanted_cap(
                        pending,
                        store.device_headroom_bytes(),
                        eff_headroom,
                        inflight_cap,
                        store.restores_pending(),
                    ) && spill_ahead_step(&shared);
                    if !spilled {
                        std::thread::sleep(std::time::Duration::from_millis(2));
                    }
                }
            }));
        match spawned {
            Ok(j) => self.spill_ahead = Some((stop, j)),
            Err(e) => tracing::warn!(error = %e, "vmm: spill-ahead thread not started"),
        }
        let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let flag = Arc::clone(&stop);
        // Arrival prefetches and admission-time restores queue here: each queues one H2D copy
        // per host block (2-3 ms per boundary), which on the dispatcher delayed the next tick.
        *self.shared.restore_jobs.lock() = Some(std::collections::VecDeque::new());
        let shared = Arc::clone(&self.shared);
        let spawned = std::thread::Builder::new()
            .name("vmm-restore".into())
            .spawn(crate::config::inherit(move || {
                while !flag.load(Ordering::Relaxed) {
                    let job = {
                        let mut jobs = shared.restore_jobs.lock();
                        if jobs.as_ref().is_some_and(|q| q.is_empty()) {
                            shared
                                .restore_cv
                                .wait_for(&mut jobs, std::time::Duration::from_millis(20));
                        }
                        jobs.as_mut().and_then(|q| q.pop_front())
                    };
                    match job {
                        Some(RestoreJob::Snapshot(id)) => {
                            restore_snapshot_blocks(&shared, id);
                        }
                        Some(RestoreJob::Blocks(handle)) => {
                            let hook = shared.inner.lock().block_store.clone();
                            if let Some(hook) = hook {
                                let _ = hook.restore(handle);
                            }
                        }
                        None => {}
                    }
                }
            }));
        match spawned {
            Ok(j) => self.restorer = Some((stop, j)),
            Err(e) => {
                *self.shared.restore_jobs.lock() = None;
                tracing::warn!(error = %e, "vmm: restore worker not started");
            }
        }
    }

    /// [`Self::publish_kind`] with the boundary's bytes in the KV block store: `fill` runs with
    /// the lock released and returns the store handle and the bytes the publish added to the
    /// device (its new blocks; shared ones are charged to their first publisher). The handle is
    /// released through [`SnapBlocks::release`] on every failure and when an identical boundary
    /// already existed.
    pub fn publish_blocks(
        &self,
        seq: usize,
        tokens: &[u32],
        rows: u32,
        kind: Kind,
        fill: impl FnOnce() -> Result<(u64, u64)>,
    ) -> Result<()> {
        if !self.prefix_reuse {
            return Err(RuntimeError::Rejected(
                "live KV allocation cannot publish prefixes".into(),
            ));
        }
        let s = &self.shared;
        if rows == 0 {
            return Ok(());
        }
        let mut cold = false;
        if self.shared_publish && rows % s.block_rows != 0 {
            let mut inner = s.inner.lock();
            if !note_lead(&mut inner, seq, tokens) {
                if !kind.has(Kind::PROMPT_END) && !kind.has(Kind::TURN_END) {
                    inner.stats.publishes_skipped += 1;
                    return Ok(());
                }
                cold = true;
            }
        }
        let generation = s.generation[seq].load(Ordering::Acquire);
        let hook = {
            let mut inner = s.inner.lock();
            if let PublishLocked::Done { unused_snapshot } =
                publish_locked(s, &mut inner, seq, tokens, rows, kind, 1, None, cold)?
            {
                debug_assert!(unused_snapshot.is_none());
                return Ok(());
            }
            inner
                .block_store
                .clone()
                .ok_or_else(|| RuntimeError::Rejected("vmm: no KV block store".into()))?
        };
        let (handle, bytes) = fill()?;
        let store = SnapStore::Blocks {
            handle,
            state: BlockState::Device,
        };
        if s.generation[seq].load(Ordering::Acquire) != generation {
            hook.release(handle);
            return Err(RuntimeError::Rejected(
                "vmm: sequence changed during prefix publication".into(),
            ));
        }
        let result = {
            let mut inner = s.inner.lock();
            publish_locked(
                s,
                &mut inner,
                seq,
                tokens,
                rows,
                kind,
                bytes.max(1),
                Some(store),
                cold,
            )
        };
        match result {
            Ok(PublishLocked::Done { unused_snapshot }) => {
                if let Some(SnapStore::Blocks { handle, .. }) = unused_snapshot {
                    hook.release(handle);
                }
                Ok(())
            }
            Ok(PublishLocked::NeedSnapshot) => unreachable!("snapshot was supplied"),
            Err(error) => {
                hook.release(handle);
                Err(error)
            }
        }
    }

    /// Turn sub-`block_rows` matching on ([`try_attach`](Self::try_attach) /
    /// [`publish_fine`](Self::publish_fine)): below `ceiling` rows, share content at
    /// `fine_rows`-row granularity instead of leaving it an unshareable private copy. Off by
    /// default (`fine_rows == 0`, the no-op this method is never called with): every existing
    /// caller of this crate is unaffected. See the field docs on `Inner::fine_rows` for why
    /// this exists (the driver cannot back a physical block smaller than `block_rows`) and
    /// [`SharedPrefix::new`](crate::exec::amd::shared_prefix::SharedPrefix::new) for why
    /// `ceiling` must be the SAME value across every sibling group sharing one prompt, not
    /// each group's own (possibly finer) native `block_rows`.
    pub fn enable_fine_matching(&mut self, fine_rows: u32, ceiling: u32) {
        if fine_rows == 0 {
            return;
        }
        let mut inner = self.shared.inner.lock();
        cache_changed(&self.shared);
        inner.fine_rows = fine_rows;
        inner.fine_ceiling = ceiling;
        inner.fine_cache = Some(
            PrefixCache::new(
                GrowablePool {
                    base: 0,
                    kv_factor: 1,
                    kv_heads: 1,
                    max_seqs: u32::MAX,
                    head_slot_bytes: 1 << 32,
                },
                fine_rows as u64,
                1,
            )
            .expect("fine radix pool geometry"),
        );
    }

    /// Refuse to `publish`/`publish_at` a new snapshot whenever the prefix's whole-block
    /// lookup finds MORE pre-existing blocks than this sequence itself currently holds
    /// (`SlotSeq::held`) — i.e. those extra blocks came from some other publish (a different
    /// sequence sharing this prefix, or this same sequence's own earlier attempt whose
    /// boundary snapshot was since evicted while its blocks lived on), so this sequence's own
    /// live window for that range was not necessarily aliased to them and cannot be trusted
    /// to reproduce their exact values. Off by default: only call this on a pool whose
    /// snapshot copies rows it did not itself just write — see `Inner::strict_publish`'s doc
    /// for why that is scales specifically, and only on one pool per `SharedPrefix`. A pool
    /// with this OFF still publishes exactly as before this existed (a same-conversation
    /// growing prefix, or a fresh sequence that legitimately attached first, is unaffected
    /// either way, since `held` already covers `m.blocks` in both those cases).
    pub fn enable_strict_publish(&mut self) {
        self.shared.inner.lock().strict_publish = true;
    }

    /// Called by [`SharedPrefix::publish_rows`](crate::exec::amd::shared_prefix::SharedPrefix)
    /// BEFORE publishing on a `strict_publish` pool, so the hazard `publish_locked` refuses on
    /// (this sequence's own live window not aliased to some pre-existing whole-block range,
    /// per `Inner::strict_publish`'s doc) does not leave that range permanently orphaned —
    /// otherwise a busy shared prefix could stay uncacheable forever, since other paths keep
    /// the tree warm enough that ordinary LRU pressure never reaches it. Evicts exactly the
    /// orphaned suffix (`held..m.blocks`) via [`PrefixCache::evict_tail`] so the NEXT publish
    /// for this prefix (very likely later in this SAME call, once `publish_locked` re-checks)
    /// creates fresh blocks from this sequence's own prefill, scales included.
    ///
    /// Returns `false` only when eviction could not fully clear the orphaned range (a
    /// concurrent sequence is attached partway through it) — the caller must then skip
    /// publishing on every group for this call, not just this one, or the other groups would
    /// publish snapshots this one can never join in a future attach (`stage_attach` requires
    /// every group to agree). A no-op returning `true` unless `strict_publish` is on.
    pub fn resolve_prefix_hazard(&self, seq: usize, tokens: &[u32], rows: u32) -> bool {
        let s = &self.shared;
        let mut inner = s.inner.lock();
        if !inner.strict_publish || inner.block_prefix || rows as usize > tokens.len() {
            return true;
        }
        let hashes = hash_blocks(&tokens[..rows as usize], s.block_rows);
        cache_changed(s);
        let held = inner.seqs[seq].held;
        let m = inner.cache.lookup(&hashes, tokens);
        inner.cache.release(&hashes, m.blocks);
        if m.blocks <= held {
            return true;
        }
        let orphaned = m.blocks - held;
        // Never through a held, awaited or in-transfer snapshot: the tail above the deepest
        // such node only (the publish is then skipped, as for a referenced node).
        let keep = (held..m.blocks)
            .rev()
            .find(|&i| !node_snapshots_free(&inner, m.placed[i]))
            .map_or(held, |i| i + 1);
        let evicted = inner.cache.evict_tail(&hashes, m.blocks, keep);
        let evicted_count = evicted.len();
        for key in evicted {
            if let Some(ids) = inner.node_blocks.remove(&key) {
                inner.stats.cache_blocks -= ids.len() as u64;
                inner.stats.cache_bytes -= ids.len() as u64 * s.block_bytes;
                for id in ids {
                    deref_block(s, &mut inner, id);
                }
            }
            with_cause(&mut inner, Some(Mechanism::StrictTail), None, |inner| {
                drop_node_snapshots(s, inner, key)
            });
            inner.stats.nodes_evicted += 1;
        }
        // Re-check: eviction may have stopped early (a referenced node in the way, e.g. a
        // still-live sequence's own decode — never force-evictable, since its live window
        // may still be multi-mapped to that exact block; overwriting it is `commit_map`'s
        // territory, not this).
        let m = inner.cache.lookup(&hashes, tokens);
        inner.cache.release(&hashes, m.blocks);
        let resolved = m.blocks <= held;
        tracing::debug!(
            seq,
            rows,
            held,
            orphaned_blocks = orphaned,
            evicted = evicted_count,
            remaining_referenced = m.blocks.saturating_sub(held),
            resolved,
            "amd: shared prefix strict-publish hazard"
        );
        resolved
    }

    /// Publish up to `depth` fine-grained (`fine_rows`-row) chunks of `tokens`, for
    /// [`try_attach`](Self::try_attach)'s fine-matching fallback. Deduplicated: a chunk whose
    /// content already exists under an earlier publish (this sequence's own, or any other
    /// one sharing the same prefix) is left alone — `fill` is called only for genuinely new
    /// chunks, the same copy-on-write point [`PrefixCache::insert`] documents for whole
    /// blocks. `fill(chunk_index, va)` must copy exactly `chunk_bytes` of that chunk's rows
    /// into `va`. No-op unless [`Self::enable_fine_matching`] was called (`fine_rows == 0`).
    pub fn publish_fine(
        &self,
        tokens: &[u32],
        fine_rows: u32,
        depth: u32,
        chunk_bytes: u64,
        mut fill: impl FnMut(u32, u64) -> Result<()>,
    ) -> Result<()> {
        if !self.prefix_reuse || depth == 0 || fine_rows == 0 {
            return Ok(());
        }
        let s = &self.shared;
        let rows = depth as usize * fine_rows as usize;
        if rows > tokens.len() {
            return Ok(());
        }
        let hashes = hash_blocks(&tokens[..rows], fine_rows);
        if hashes.len() != depth as usize {
            return Ok(());
        }

        // Phase 1 (locked): how much of this chain already exists? Mirrors `publish_at`'s own
        // two-phase shape — never allocate or run `fill` (device I/O) while holding the lock.
        let existing = {
            let mut inner = s.inner.lock();
            let Some(cache) = inner.fine_cache.as_mut() else {
                return Ok(());
            };
            let m = cache.lookup(&hashes, tokens);
            cache.release(&hashes, m.blocks);
            m.blocks
        };
        if existing >= depth as usize {
            return Ok(()); // every chunk this call would publish is already shared
        }

        // Phase 2 (unlocked): allocate + fill only the new chunks.
        let mut new_snaps = Vec::with_capacity(depth as usize - existing);
        for idx in existing..depth as usize {
            let va = alloc_snapshot(s, chunk_bytes)?;
            if let Err(error) = fill(idx as u32, va) {
                s.ops.free(va);
                for &(_, prior_va) in &new_snaps {
                    s.ops.free(prior_va);
                }
                return Err(error);
            }
            new_snaps.push((idx, va));
        }

        // Phase 3 (locked): commit. Two publishers of the SAME prefix can race here (unlike
        // `publish_at`'s single owning sequence, a fine chunk is meant to be shared by many
        // sequences at once) — re-check under the lock and free any allocation this call made
        // that a concurrent publish already covered, rather than leak or double-insert it.
        let mut inner = s.inner.lock();
        let Some(cache) = inner.fine_cache.as_mut() else {
            for &(_, va) in &new_snaps {
                s.ops.free(va);
            }
            return Ok(());
        };
        let m = cache.lookup(&hashes, tokens);
        let start = m.blocks;
        cache.release(&hashes, start);
        inner.fine_next_pub += 1;
        let pid = inner.fine_next_pub;
        let cache = inner.fine_cache.as_mut().unwrap();
        let n_ok = cache.insert(&hashes, tokens, pid, start);
        // `insert` leaves refcount 1 on every node it just created, "held by the inserting
        // sequence" (its doc) — meaning THIS publish call, which is not an attach and does
        // not itself read from these nodes afterward. Drop it immediately: unlike
        // `try_attach_fine`, which holds until its copy is done, a publish has nothing left
        // to protect, and an unreleased ref would pin every fine node forever (nothing could
        // ever evict them).
        cache.release(&hashes[..n_ok], n_ok);
        for (idx, va) in new_snaps {
            if idx < start || idx >= n_ok {
                s.ops.free(va); // raced: a concurrent publish already covers this index
                continue;
            }
            inner
                .fine_published
                .entry(Some((pid, idx as u32)))
                .or_default()
                .push(Snap {
                    id: u64::MAX,
                    store: SnapStore::Device(va),
                    bytes: chunk_bytes,
                    rows: fine_rows,
                    tail: Vec::new(),
                    chain: 0,
                    kind: Kind::CHECKPOINT,
                    pending: 0,
                    ends: 0,
                    protect_until: None,
                    quarantined: false,
                    parent: None,
                    children: Vec::new(),
                    users: 0,
                    last_used: 0,
                    referenced: false,
                    attaches: 0,
                    share: false,
                });
            // Counts toward the same budget whole blocks and boundary snapshots do, so
            // `trim_cache` (both the static `cache_cap` and pressure-eviction branches) sees
            // fine chunks too, and `evict_one_fine` can reclaim them under real pressure.
            inner.stats.cache_bytes += chunk_bytes;
            inner.stats.snapshot_bytes += chunk_bytes;
        }
        trim_cache(s, &mut inner);
        Ok(())
    }

    pub fn stats(&self) -> VmmStats {
        stats_of(&self.shared)
    }

    /// Device bytes of every physical block alive now (mapped, cached, pooled). A retired block
    /// leaves the live count for the pool but keeps its device memory: admission counts it here,
    /// or it is neither held nor free and a request the pool could serve is refused.
    pub fn mapped_bytes(&self) -> u64 {
        let s = stats_of(&self.shared);
        (s.blocks_live + s.blocks_pooled) * self.shared.block_bytes
    }

    pub fn block_bytes(&self) -> u64 {
        self.shared.block_bytes
    }

    /// Sequences by mapped block columns: `[0, 1, 2, 3+]` (diagnostics).
    pub fn seq_blocks_hist(&self) -> [u32; 4] {
        let inner = self.shared.inner.lock();
        let mut hist = [0u32; 4];
        for &blocks in &inner.seq_blocks {
            hist[(blocks as usize).min(3)] += 1;
        }
        hist
    }

    /// Cloneable stats reader for exporters. Takes only the POOL mutex
    /// (µs-scale holds), never the engine mutex — a metrics scrape must not
    /// queue behind a running tick. Reads after the pool drops return the
    /// last values (the Arc keeps the bookkeeping alive, not the device
    /// resources).
    pub fn stats_handle(&self) -> VmmStatsHandle {
        VmmStatsHandle(Arc::clone(&self.shared))
    }
}

/// See [`VmmKv::prefix_probe`]: the cache's attachable rows for a prompt, read-only.
///
/// Multi-group pools (e.g. AMD `SharedPrefix` with separate tensor groups) attach their sibling
/// pools via [`Self::with_siblings`] so [`Self::device_pressure_at`] aggregates occupancy and
/// churn across every group while counting shared device headroom once.
#[derive(Clone)]
pub struct PrefixProbe(Arc<Shared>, Arc<[Arc<Shared>]>);

impl PrefixProbe {
    /// Attach sibling VMM pools belonging to the same prefix cache so device-pressure reporting
    /// aggregates `cache_bytes` and eviction churn across every tensor group.
    pub fn with_siblings(mut self, siblings: impl IntoIterator<Item = PrefixProbe>) -> Self {
        let extra: Vec<Arc<Shared>> = siblings.into_iter().map(|p| p.0).collect();
        self.1 = Arc::from(extra);
        self
    }

    pub fn cached_rows(&self, prompt: &[u32]) -> u32 {
        cached_rows(&self.0, prompt)
    }

    /// [`Self::cached_rows`] reusing `key` when it was hashed for this block size and prompt.
    pub fn cached_rows_keyed(&self, prompt: &[u32], key: Option<&PrefixKey>) -> u32 {
        match key {
            Some(k) if k.fits(self.0.block_rows, prompt) => {
                rows_for(&self.0, &self.0.inner.lock(), prompt, &k.hashes)
            }
            _ => cached_rows(&self.0, prompt),
        }
    }

    /// `prompt`'s block hashes, computed with no lock held.
    /// A host tier is armed ([`VmmKv::enable_host_tier`]): prefetches do something.
    pub fn host_tier(&self) -> bool {
        self.0.host_armed.load(Ordering::Relaxed)
    }

    /// Churn-aware fraction of usable device prefix-store capacity currently occupied (`0.0..=1.0`).
    ///
    /// Delegates to `block_store` when present; otherwise aggregates `cache_bytes` and churn
    /// across this pool and any attached sibling pools (counting device headroom once) through
    /// the shared [`crate::memory::ChurnPressure`] estimator so backends without a block store
    /// get full closed-loop pressure parity.
    pub fn device_pressure(&self) -> f64 {
        self.device_pressure_at(std::time::Instant::now())
    }

    pub fn device_pressure_at(&self, now: std::time::Instant) -> f64 {
        let mut max_min_free = self.0.cache_min_free.load(Ordering::Relaxed);
        for sib in self.1.iter() {
            max_min_free = max_min_free.max(sib.cache_min_free.load(Ordering::Relaxed));
        }
        // Sample free device memory once outside all pool locks.
        let free = (max_min_free > 0)
            .then(|| {
                std::iter::once(&self.0)
                    .chain(self.1.iter())
                    .find_map(|p| p.ops.free_bytes())
            })
            .flatten();

        // Snapshot sibling pools without nesting locks.
        let mut sib_used = 0u64;
        let mut sib_churn = 0u64;
        let mut sib_spilling = false;
        let mut sib_cap = 0u64;
        for sib in self.1.iter() {
            let s_inner = sib.inner.lock();
            sib_used = sib_used.saturating_add(s_inner.stats.cache_bytes);
            sib_churn = sib_churn
                .saturating_add(s_inner.stats.nodes_evicted)
                .saturating_add(s_inner.stats.snapshots_evicted)
                .saturating_add(s_inner.stats.snapshots_spilled)
                .saturating_add(s_inner.stats.snapshots_restored)
                .saturating_add(s_inner.stats.spill_fallbacks);
            sib_spilling |= pending_spill_bytes(&s_inner) > 0;
            sib_cap = sib_cap.saturating_add(sib.cache_cap);
        }

        let mut inner = self.0.inner.lock();
        if let Some(bs) = inner.block_store.clone() {
            drop(inner);
            return bs.device_pressure_at(now);
        }

        let used = sib_used.saturating_add(inner.stats.cache_bytes);
        let churn = sib_churn
            .saturating_add(inner.stats.nodes_evicted)
            .saturating_add(inner.stats.snapshots_evicted)
            .saturating_add(inner.stats.snapshots_spilled)
            .saturating_add(inner.stats.snapshots_restored)
            .saturating_add(inner.stats.spill_fallbacks);
        let spilling = sib_spilling || pending_spill_bytes(&inner) > 0;
        let cap_sum = sib_cap.saturating_add(self.0.cache_cap);

        let occupancy = if used == 0 {
            0.0
        } else if let Some(free) = free {
            let headroom = free.saturating_sub(max_min_free);
            let denom = used.saturating_add(headroom);
            if denom == 0 {
                0.0
            } else {
                (used as f64 / denom as f64).clamp(0.0, 1.0)
            }
        } else if cap_sum > 0 {
            let headroom = cap_sum.saturating_sub(used);
            let denom = used.saturating_add(headroom);
            if denom == 0 {
                0.0
            } else {
                (used as f64 / denom as f64).clamp(0.0, 1.0)
            }
        } else {
            0.0
        };
        inner.pressure.evaluate(now, occupancy, churn, spilling)
    }

    /// Queue the host → device restore of the boundary `prompt` would attach, so the attach
    /// finds it on the device (the copy overlaps the request's queueing). No-op without a host
    /// tier, when the boundary is on the device already, or when the restore is queued. A
    /// block-store boundary is restored through the store's hook with the lock released (it
    /// queues the copies); an attach meanwhile waits on `host_cv`.
    pub fn prefetch(&self, prompt: &[u32], key: Option<&PrefixKey>) -> bool {
        let s = &self.0;
        let mut inner = s.inner.lock();
        if inner.host.is_none() && inner.block_store.is_none() {
            return false;
        }
        let Some(id) = attach_target(s, &mut inner, prompt, key) else {
            return false;
        };
        // With the restore worker the copies are queued off this (the dispatcher's) thread.
        match snap_ref(&inner, id).map(|x| x.store) {
            Some(SnapStore::Blocks {
                state: BlockState::Host,
                ..
            }) if queue_restore(s, RestoreJob::Snapshot(id)) => return true,
            Some(SnapStore::Blocks {
                handle,
                state: BlockState::Device,
            }) if queue_restore(s, RestoreJob::Blocks(handle)) => return false,
            _ => {}
        }
        let snap = snap_mut(&mut inner, id).expect("found above");
        let handle = match snap.store {
            SnapStore::Host(slot) => {
                snap.store = SnapStore::Restoring(slot);
                snap.users += 1;
                inner.host.as_mut().unwrap().prefetch.push_back(id);
                inner.stats.host_prefetches += 1;
                s.host_cv.notify_all();
                return true;
            }
            SnapStore::Blocks {
                state: BlockState::Host,
                ..
            } => {
                drop(inner);
                return restore_snapshot_blocks(s, id);
            }
            // Blocks spilled with another boundary and shared by this one are host-resident
            // under a boundary the pool holds on the device: the store restores those too.
            SnapStore::Blocks {
                handle,
                state: BlockState::Device,
            } => handle,
            _ => return false,
        };
        let hook = inner
            .block_store
            .clone()
            .expect("a block snapshot has a store");
        drop(inner);
        let _ = hook.restore(handle);
        false
    }

    /// The restore of the boundary `prompt` would attach is still in flight: the request is
    /// better held a few milliseconds at admission than gathered behind the copy in the engine
    /// stream, where every slot waits with it. Counted in `restore_holds`.
    pub fn restore_pending(&self, prompt: &[u32], key: Option<&PrefixKey>) -> bool {
        let s = &self.0;
        let mut inner = s.inner.lock();
        if inner.block_store.is_none() {
            return false;
        }
        let Some(id) = attach_target(s, &mut inner, prompt, key) else {
            return false;
        };
        let pending = match snap_ref(&inner, id).map(|x| x.store) {
            Some(SnapStore::Blocks {
                state: BlockState::Restoring | BlockState::Spilling,
                ..
            }) => true,
            // Not restored yet (its prefetch is queued, or was refused): queue it again; the
            // gather would otherwise read it in place over the host link. Pending while it is
            // host-resident (the caller bounds the wait), queued or not.
            Some(SnapStore::Blocks {
                state: BlockState::Host,
                ..
            }) => {
                queue_restore(s, RestoreJob::Snapshot(id));
                true
            }
            Some(SnapStore::Blocks {
                handle,
                state: BlockState::Device,
            }) => {
                let hook = inner.block_store.clone().expect("checked above");
                drop(inner);
                let pending = hook.restoring(handle);
                if pending {
                    queue_restore(s, RestoreJob::Blocks(handle));
                    s.inner.lock().stats.restore_holds += 1;
                }
                return pending;
            }
            _ => false,
        };
        if pending {
            inner.stats.restore_holds += 1;
        }
        pending
    }

    pub fn restore_hold_ms(&self) -> f64 {
        self.0
            .inner
            .lock()
            .block_store
            .as_ref()
            .map_or(50.0, |h| h.restore_hold_ms())
    }

    pub fn key(&self, prompt: &[u32]) -> PrefixKey {
        PrefixKey::new(prompt, self.0.block_rows)
    }
}

/// Queue `job` for the restore worker; `false` = no worker or the queue is full (the caller
/// restores inline or not at all). A job already queued is not queued twice.
fn queue_restore(s: &Shared, job: RestoreJob) -> bool {
    let mut jobs = s.restore_jobs.lock();
    let Some(q) = jobs.as_mut() else {
        return false;
    };
    if !q.contains(&job) {
        if q.len() >= RESTORE_JOBS_MAX {
            return false;
        }
        q.push_back(job);
        s.restore_cv.notify_one();
    }
    true
}

/// Restore the host-resident block-store boundary `id` (its blocks' H2D copies are queued by
/// the store; a gather waits on their fences). `false` = it is not a host-resident boundary.
fn restore_snapshot_blocks(s: &Shared, id: u64) -> bool {
    let mut inner = s.inner.lock();
    let Some(snap) = snap_mut(&mut inner, id) else {
        return false;
    };
    let SnapStore::Blocks {
        handle,
        state: BlockState::Host,
    } = snap.store
    else {
        return false;
    };
    let bytes = snap.bytes;
    snap.store = SnapStore::Blocks {
        handle,
        state: BlockState::Restoring,
    };
    snap.users += 1;
    inner.stats.host_prefetches += 1;
    let hook = inner
        .block_store
        .clone()
        .expect("a block snapshot has a store");
    drop(inner);
    let mut restored = hook.restore(handle);
    // If device slabs were full, spill up to 2 cold boundaries to host and retry once so the
    // incoming hot boundary restores onto device instead of reading over PCIe in-place.
    if matches!(restored, Ok(false)) {
        let mut freed_any = false;
        for _ in 0..2 {
            if spill_ahead_step(s) {
                freed_any = true;
            } else {
                break;
            }
        }
        if freed_any {
            hook.reap();
            restored = hook.restore(handle);
        }
    }
    let mut inner = s.inner.lock();
    let tick = inner.snapshot_tick;
    let snap = snap_mut(&mut inner, id).expect("held");
    snap.users -= 1;
    match restored {
        Ok(true) => {
            snap.store = SnapStore::Blocks {
                handle,
                state: BlockState::Device,
            };
            snap.last_used = tick;
            inner.stats.host_snapshots -= 1;
            inner.stats.host_snapshot_bytes -= bytes;
            inner.stats.snapshot_bytes += bytes;
            inner.stats.cache_bytes += bytes;
            inner.stats.snapshots_restored += 1;
        }
        Ok(false) => {
            snap.store = SnapStore::Blocks {
                handle,
                state: BlockState::Host,
            };
        }
        Err(error) => {
            tracing::warn!(error = %error, "kv store: prefetch restore failed");
            snap.store = SnapStore::Blocks {
                handle,
                state: BlockState::Host,
            };
        }
    }
    s.host_cv.notify_all();
    true
}

/// The published boundary `prompt` would attach: the longest whose rows the prompt extends.
fn attach_target(
    s: &Shared,
    inner: &mut Inner,
    prompt: &[u32],
    key: Option<&PrefixKey>,
) -> Option<u64> {
    let hashes = match key {
        Some(k) if k.fits(s.block_rows, prompt) => k.hashes.clone(),
        _ => hash_blocks(prompt, s.block_rows),
    };
    let aligned = &prompt[..hashes.len() * s.block_rows as usize];
    let m = inner.cache.lookup(&hashes, aligned);
    inner.cache.release(&hashes, m.blocks);
    let mut chosen: Option<(u32, u64)> = None;
    for blocks in 0..=m.blocks {
        let node = blocks.checked_sub(1).map(|i| m.placed[i]);
        let start = blocks * s.block_rows as usize;
        if let Some(list) = inner.published.get(&node) {
            for snap in list {
                if (snap.rows as usize) < prompt.len()
                    && prompt.get(start..snap.rows as usize) == Some(snap.tail.as_slice())
                    && chosen.is_none_or(|(rows, _)| snap.rows > rows)
                {
                    chosen = Some((snap.rows, snap.id));
                }
            }
        }
    }
    chosen.map(|(_, id)| id)
}

impl PrefixProbe {
    /// The cache generation: rows a probe returned stay right until it moves.
    pub fn generation(&self) -> u64 {
        self.0.cache_gen.load(Ordering::Acquire)
    }

    /// [`Self::cached_rows_keyed`] for many prompts under one lock.
    pub fn rows_locked(&self) -> PrefixRows<'_> {
        PrefixRows {
            s: &self.0,
            inner: self.0.inner.lock(),
        }
    }

    /// Leading prompt rows whose blocks this cache holds (whole blocks; an upper bound on what an
    /// attach restores, without walking its snapshots), or `None` when the cache lock is held: a
    /// router must not wait on an engine.
    pub fn try_matched_rows(&self, key: &PrefixKey, prompt: &[u32]) -> Option<u32> {
        if !key.fits(self.0.block_rows, prompt) {
            return Some(0);
        }
        let inner = self.0.inner.try_lock()?;
        if inner.fine_rows > 0 && (prompt.len() as u64) < u64::from(inner.fine_ceiling) {
            return Some(0);
        }
        let aligned = &prompt[..key.hashes.len() * self.0.block_rows as usize];
        Some(inner.cache.matched_blocks(&key.hashes, aligned) as u32 * self.0.block_rows)
    }

    pub fn block_rows(&self) -> u32 {
        self.0.block_rows
    }
}

/// The cache lock held by [`PrefixProbe::rows_locked`].
pub struct PrefixRows<'a> {
    s: &'a Shared,
    inner: parking_lot::MutexGuard<'a, Inner>,
}

impl PrefixRows<'_> {
    /// Rows `prompt` attaches; hashes it (under the lock) unless `key` fits.
    pub fn rows(&self, prompt: &[u32], key: Option<&PrefixKey>) -> u32 {
        match key {
            Some(k) if k.fits(self.s.block_rows, prompt) => {
                rows_for(self.s, &self.inner, prompt, &k.hashes)
            }
            _ => rows_for(
                self.s,
                &self.inner,
                prompt,
                &hash_blocks(prompt, self.s.block_rows),
            ),
        }
    }
}

/// A prompt's chained block hashes ([`hash_blocks`]), computed once and reused by every probe
/// and the attach that follows.
#[derive(Clone, Debug, Default)]
pub struct PrefixKey {
    block_rows: u32,
    prompt_len: usize,
    pub hashes: Vec<BlockHash>,
}

impl PrefixKey {
    pub fn new(prompt: &[u32], block_rows: u32) -> Self {
        PrefixKey {
            block_rows,
            prompt_len: prompt.len(),
            hashes: hash_blocks(prompt, block_rows),
        }
    }

    pub fn block_rows(&self) -> u32 {
        self.block_rows
    }

    fn fits(&self, block_rows: u32, prompt: &[u32]) -> bool {
        self.block_rows == block_rows && self.prompt_len == prompt.len()
    }
}

/// [`VmmKv::try_attach`]'s choice (the longest snapshot boundary on the matched block path),
/// without its side effects.
fn cached_rows(s: &Shared, prompt: &[u32]) -> u32 {
    let hashes = hash_blocks(prompt, s.block_rows);
    rows_for(s, &s.inner.lock(), prompt, &hashes)
}

fn rows_for(s: &Shared, inner: &Inner, prompt: &[u32], hashes: &[BlockHash]) -> u32 {
    if inner.fine_rows > 0 && (prompt.len() as u64) < u64::from(inner.fine_ceiling) {
        return 0;
    }
    let aligned = &prompt[..hashes.len() * s.block_rows as usize];
    let placed = inner.cache.peek(hashes, aligned);
    let mut best = 0;
    for blocks in 0..=placed.len() {
        let node = blocks.checked_sub(1).map(|i| placed[i]);
        let start = blocks * s.block_rows as usize;
        for snap in inner.published.get(&node).into_iter().flatten() {
            if (snap.rows as usize) < prompt.len()
                && snap.rows > best
                && prompt.get(start..snap.rows as usize) == Some(snap.tail.as_slice())
            {
                best = snap.rows;
            }
        }
    }
    best
}

/// See [`VmmKv::stats_handle`].
#[derive(Clone)]
pub struct VmmStatsHandle(Arc<Shared>);

impl VmmStatsHandle {
    pub fn stats(&self) -> VmmStats {
        stats_of(&self.0)
    }
}

impl Drop for VmmKv {
    /// Full teardown: stop the pre-mapper, unmap every window, drop every
    /// cache reference, release every physical block and snapshot, free the
    /// VA reservations. The engine synchronizes the device before dropping.
    fn drop(&mut self) {
        // Close BOTH senders so the thread drains every queued retire/release
        // and exits; after the join, deref/unmap below run inline.
        drop(self.premap_tx.take());
        drop(self.shared.inner.lock().jobs.take());
        if let Some(j) = self.premap_join.take() {
            let _ = j.join();
        }
        if let Some((stop, j)) = self.precreate.take() {
            stop.store(true, Ordering::Release);
            let _ = j.join();
        }
        if let Some((stop, j)) = self.spill_ahead.take() {
            stop.store(true, Ordering::Release);
            let _ = j.join();
        }
        if let Some((stop, j)) = self.restorer.take() {
            stop.store(true, Ordering::Release);
            self.shared.restore_cv.notify_all();
            let _ = j.join();
        }
        if let Some(j) = self.host_join.take() {
            {
                // Under the worker's mutex: it checks the flag and parks on `host_cv` without
                // releasing it in between, so the wakeup cannot fall into that gap.
                let _inner = self.shared.inner.lock();
                self.shared.host_stop.store(true, Ordering::Release);
                self.shared.host_cv.notify_all();
            }
            let _ = j.join();
        }
        let s = &self.shared;
        let mut inner = s.inner.lock();
        for seq in 0..s.geo.batch as usize {
            release_window(s, &mut inner, seq);
        }
        for (_, ids) in std::mem::take(&mut inner.node_blocks) {
            for id in ids {
                deref_block(s, &mut inner, id);
            }
        }
        inner.by_id.clear();
        let mut leaked = 0u64;
        for (_, snapshots) in std::mem::take(&mut inner.published) {
            for snap in snapshots {
                match snap.store {
                    SnapStore::Device(_) if snap.quarantined => {}
                    SnapStore::Device(va) => s.ops.free(va),
                    // A copy whose completion cannot be proven keeps its buffers: a free under
                    // a running DMA is worse than the leak at teardown.
                    SnapStore::Spilling { va, fence, .. } => match s.ops.fence_wait(fence) {
                        Ok(()) => s.ops.free(va),
                        Err(_) => leaked += 1,
                    },
                    SnapStore::Host(_) | SnapStore::Restoring(_) => {}
                    SnapStore::Blocks { handle, .. } => {
                        if let Some(hook) = &inner.block_store {
                            hook.release(handle);
                        }
                    }
                }
            }
        }
        if let Some(tier) = inner.host.take() {
            let leaked = leaked + u64::from(tier.quarantined);
            if leaked == 0 {
                for (ptr, bytes) in tier.chunks {
                    s.ops.host_tier_free(ptr, bytes);
                }
            } else {
                tracing::warn!(
                    leaked,
                    "vmm host tier: unproven copies, pinned chunks leaked"
                );
            }
        }
        inner.stats.cache_blocks = 0;
        inner.stats.cache_bytes = 0;
        inner.stats.snapshot_bytes = 0;
        inner.stats.host_snapshots = 0;
        inner.stats.host_snapshot_bytes = 0;
        inner.stats.host_capacity_bytes = 0;
        for handle in std::mem::take(&mut inner.pooled) {
            s.ops.release(handle);
        }
        inner.stats.blocks_pooled = 0;
        debug_assert_eq!(inner.stats.blocks_live, 0, "vmm blocks leaked at drop");
        let span = s.geo.batch as u64 * s.geo.kvh_full as u64 * s.head_span;
        for t in &inner.tracks {
            s.ops.address_free(t.va, span);
            for (va, slots) in &t.copy {
                for (i, slot) in slots.iter().enumerate() {
                    debug_assert!(matches!(slot, CopySlot::Empty | CopySlot::Spare(_)));
                    if let CopySlot::Spare(handle) = *slot {
                        s.ops.unmap(va + i as u64 * s.block_bytes, s.block_bytes);
                        s.ops.release(handle);
                    }
                }
                s.ops
                    .address_free(*va, u64::from(COPY_REGION) * s.block_bytes);
            }
        }
    }
}

/// Chained per-block hashes of the prompt at sharing-block granularity
/// (`floor(len / block_rows)` whole blocks; the tail never matches).
pub fn hash_blocks(prompt: &[u32], block_rows: u32) -> Vec<BlockHash> {
    use std::hash::Hasher;
    let bt = block_rows as usize;
    let mut out = Vec::with_capacity(prompt.len() / bt);
    let mut prev: u64 = 0xcbf2_9ce4_8422_2325;
    for chunk in prompt.chunks_exact(bt) {
        // Only the process-local radix index uses this chain. PrefixCache still verifies
        // token IDs, and the separate KV store's persistent keys are unchanged.
        #[cfg(feature = "stringzilla")]
        if bt >= 128 {
            prev = stringzilla::sz::hash_with_seed(bytemuck::cast_slice::<u32, u8>(chunk), prev);
            out.push(prev);
            continue;
        }
        let mut h = rustc_hash::FxHasher::default();
        h.write_u64(prev);
        for &t in chunk {
            h.write_u32(t);
        }
        prev = h.finish();
        out.push(prev);
    }
    out
}

#[cfg(test)]
mod tests;

#[path = "vmm_policy.rs"]
mod policy;

#[cfg(test)]
#[path = "vmm_ring_tests.rs"]
mod ring_tests;

#[cfg(test)]
#[path = "vmm_sim_tests.rs"]
mod sim_tests;
