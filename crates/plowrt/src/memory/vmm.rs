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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LiveRingTensor {
    pub tensor: usize,
    pub slot_bytes: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LiveRingStats {
    pub reserved_bytes: u64,
    pub resident_bytes: u64,
    pub mapped_slots: usize,
    pub mapped_prefix: usize,
}

struct RingWindow {
    tensor: usize,
    va: u64,
    bytes: u64,
    slot_bytes: u64,
    map_bytes: u64,
    handles: Vec<Option<u64>>,
    refs: Vec<usize>,
    /// Units currently mapped to the shared idle handle.
    idle: Vec<bool>,
    /// Committed whole at construction (idle-backed rings whose slots share mapping units).
    pinned: bool,
}

/// Whole-slot ring backing is committed while at least one logical slot uses each mapping unit.
pub struct VmmRings {
    ops: Arc<dyn VmmOps>,
    windows: Vec<RingWindow>,
    mapped: Vec<bool>,
    generations: Vec<u64>,
    prefix: usize,
    /// Rows the latest [`Self::ensure_prefix`] mapped for a launch; [`Self::release_idle`] keeps them.
    launch_rows: usize,
    stats: LiveRingStats,
    /// `(unit bytes, handle)`: one physical unit per size, mapped under every unit no slot owns.
    /// Decode and padded prefill rows write garbage into slots without a request; with this
    /// backing those writes land in shared scratch instead of forcing a real ring per idle row.
    idle: Vec<(u64, u64)>,
    /// `(unit bytes, handle)` released units kept for the next commit: a fresh `cuMemCreate`
    /// pays the driver's page commit (~17 ms a 224 MiB slot) on the admission path. Unbounded
    /// while any slot is mapped, trimmed to `spare_cap` bytes once none is.
    spare: Vec<(u64, u64)>,
    spare_cap: u64,
    recycle: bool,
    /// [`Self::enable_bounded_park`]: `spare_cap` holds on every release, not only once no slot
    /// is mapped.
    bounded: bool,
    /// Released slots whose units stay mapped in place (recycling): readmitting the slot costs no
    /// driver call, and another slot takes them over only when no spare unit is left.
    parked: Vec<bool>,
}

impl VmmRings {
    pub fn new(ops: Arc<dyn VmmOps>, tensors: &[LiveRingTensor], batch: usize) -> Result<Self> {
        let reject = |slot_bytes: u64, granularity: u64| {
            RuntimeError::Rejected(format!(
                "invalid live ring allocation geometry: slot_bytes={slot_bytes}, granularity={granularity}"
            ))
        };
        if batch == 0 {
            return Err(reject(0, 0));
        }
        let granularity = ops.granularity()?;
        if granularity == 0 {
            return Err(reject(0, granularity));
        }
        let mut reserved_bytes = 0u64;
        for (i, t) in tensors.iter().enumerate() {
            if t.slot_bytes == 0 || tensors[..i].iter().any(|p| p.tensor == t.tensor) {
                return Err(reject(t.slot_bytes, granularity));
            }
            let logical_bytes = t
                .slot_bytes
                .checked_mul(batch as u64)
                .ok_or_else(|| reject(t.slot_bytes, granularity))?;
            let bytes = logical_bytes
                .checked_add(granularity - 1)
                .map(|n| n / granularity * granularity)
                .ok_or_else(|| reject(t.slot_bytes, granularity))?;
            reserved_bytes = reserved_bytes
                .checked_add(bytes)
                .ok_or_else(|| reject(t.slot_bytes, granularity))?;
        }
        let mut rings = Self {
            ops,
            windows: Vec::with_capacity(tensors.len()),
            mapped: vec![false; batch],
            generations: vec![0; batch],
            prefix: 0,
            launch_rows: 0,
            stats: LiveRingStats {
                reserved_bytes,
                resident_bytes: 0,
                mapped_slots: 0,
                mapped_prefix: 0,
            },
            idle: Vec::new(),
            spare: Vec::new(),
            spare_cap: 0,
            recycle: false,
            bounded: false,
            parked: vec![false; batch],
        };
        for t in tensors {
            let logical_bytes = t.slot_bytes * batch as u64;
            let bytes = (logical_bytes + granularity - 1) / granularity * granularity;
            let map_bytes = if t.slot_bytes % granularity == 0 {
                t.slot_bytes
            } else {
                granularity
            };
            let va = rings.ops.reserve(bytes)?;
            if va == 0 || va % granularity != 0 || va.checked_add(bytes).is_none() {
                rings.ops.address_free(va, bytes);
                return Err(reject(t.slot_bytes, granularity));
            }
            rings.windows.push(RingWindow {
                tensor: t.tensor,
                va,
                bytes,
                slot_bytes: t.slot_bytes,
                map_bytes,
                handles: vec![None; (bytes / map_bytes) as usize],
                refs: vec![0; (bytes / map_bytes) as usize],
                idle: vec![false; (bytes / map_bytes) as usize],
                pinned: false,
            });
        }
        Ok(rings)
    }

    /// Rings whose every unit stays mapped: per-slot units to shared idle scratch until a slot
    /// claims them, and windows whose slots share units committed whole. A slot then costs
    /// exactly [`Self::slot_charge`] and no execution path has to map rows it does not own.
    pub fn new_idle_backed(
        ops: Arc<dyn VmmOps>,
        tensors: &[LiveRingTensor],
        batch: usize,
    ) -> Result<Self> {
        let mut rings = Self::new(ops, tensors, batch)?;
        for i in 0..rings.windows.len() {
            let (slot_bytes, map_bytes) = (rings.windows[i].slot_bytes, rings.windows[i].map_bytes);
            if slot_bytes != map_bytes {
                rings.windows[i].pinned = true;
                for unit in 0..rings.windows[i].handles.len() {
                    rings.commit_unit(i, unit)?;
                    rings.windows[i].refs[unit] = 1;
                }
                continue;
            }
            if !rings.idle.iter().any(|&(bytes, _)| bytes == map_bytes) {
                let handle = rings.ops.create(map_bytes)?;
                rings.idle.push((map_bytes, handle));
            }
            for unit in 0..rings.windows[i].handles.len() {
                rings.back_idle(i, unit)?;
            }
        }
        Ok(rings)
    }

    /// Device bytes [`Self::new_idle_backed`] commits before any slot is claimed: one idle unit
    /// per distinct per-slot span, plus windows whose slots share units, committed whole.
    pub fn idle_backed_startup_bytes(
        tensors: &[LiveRingTensor],
        batch: usize,
        granularity: u64,
    ) -> u64 {
        let mut idle: Vec<u64> = Vec::new();
        let mut pinned = 0u64;
        for t in tensors {
            if granularity != 0 && t.slot_bytes % granularity == 0 {
                if !idle.contains(&t.slot_bytes) {
                    idle.push(t.slot_bytes);
                }
            } else {
                pinned += (t.slot_bytes * batch as u64).next_multiple_of(granularity.max(1));
            }
        }
        pinned + idle.iter().sum::<u64>()
    }

    /// Keep released units for reuse instead of returning them to the driver: all of them while
    /// the rings serve any slot, `idle_cap_bytes` once they serve none.
    pub fn enable_handle_recycling(&mut self, idle_cap_bytes: u64) {
        self.recycle = true;
        self.spare_cap = idle_cap_bytes;
    }

    /// Handle recycling whose kept units (parked slots and spare units) never exceed `cap_bytes`,
    /// trimmed on every release: readmitting a parked slot costs no driver call, and the memory
    /// held outside any request stays bounded while slots are live.
    pub fn enable_bounded_park(&mut self, cap_bytes: u64) {
        self.enable_handle_recycling(cap_bytes);
        self.bounded = true;
    }

    /// Slots the rings serve.
    pub fn slots(&self) -> usize {
        self.mapped.len()
    }

    pub fn residency(&self, slot: usize) -> Option<u64> {
        (self.mapped.get(slot).copied().unwrap_or(false)
            || self.parked.get(slot).copied().unwrap_or(false))
        .then(|| self.generations[slot])
    }

    /// What released units the rings keep: `(recycle, bounded, cap)`.
    pub fn retention(&self) -> (bool, bool, u64) {
        (self.recycle, self.bounded, self.spare_cap)
    }

    /// Restore a [`Self::retention`]; `(true, true, 0)` returns every parked slot and spare unit
    /// to the driver and keeps none released after.
    pub fn set_retention(&mut self, (recycle, bounded, cap): (bool, bool, u64)) {
        self.recycle = recycle;
        self.bounded = bounded;
        self.spare_cap = cap;
        self.trim_spare();
    }

    /// Set the bounded park's cap, releasing what it holds above it.
    pub fn set_park_cap(&mut self, cap_bytes: u64) {
        if self.bounded {
            self.spare_cap = cap_bytes;
            self.trim_spare();
        }
    }

    /// Released units kept for reuse ([`Self::enable_handle_recycling`]), parked ones included.
    pub fn spare_bytes(&self) -> u64 {
        let parked = self.parked.iter().filter(|&&p| p).count() as u64;
        self.spare.iter().map(|&(bytes, _)| bytes).sum::<u64>() + parked * self.slot_charge()
    }

    /// Hand a parked slot's units to the spare list, its rows back to idle scratch.
    fn unpark(&mut self, slot: usize) {
        self.generations[slot] = self.generations[slot].wrapping_add(1);
        self.parked[slot] = false;
        self.for_slot_units(slot, |rings, window, unit| rings.release_unit(window, unit));
    }

    fn for_slot_units(&mut self, slot: usize, mut f: impl FnMut(&mut Self, usize, usize)) {
        for i in 0..self.windows.len() {
            if self.windows[i].pinned {
                continue;
            }
            let (slot_bytes, map_bytes) = (self.windows[i].slot_bytes, self.windows[i].map_bytes);
            let first = slot as u64 * slot_bytes / map_bytes;
            let last = ((slot as u64 + 1) * slot_bytes).div_ceil(map_bytes);
            for unit in first..last {
                f(self, i, unit as usize);
            }
        }
    }

    /// Bytes one slot commits beyond the construction-time residency.
    pub fn slot_charge(&self) -> u64 {
        self.windows
            .iter()
            .filter(|w| !w.pinned)
            .map(|w| w.slot_bytes)
            .sum()
    }

    fn back_idle(&mut self, window: usize, unit: usize) -> Result<()> {
        let w = &self.windows[window];
        let Some(&(_, handle)) = self.idle.iter().find(|&&(bytes, _)| bytes == w.map_bytes) else {
            return Ok(());
        };
        debug_assert!(w.handles[unit].is_none() && !w.idle[unit]);
        let (va, bytes) = (w.va + unit as u64 * w.map_bytes, w.map_bytes);
        self.ops.map(va, bytes, handle)?;
        if let Err(e) = self.ops.set_access(va, bytes) {
            self.ops.unmap(va, bytes);
            return Err(e);
        }
        self.windows[window].idle[unit] = true;
        Ok(())
    }

    fn commit_unit(&mut self, window: usize, unit: usize) -> Result<()> {
        let w = &self.windows[window];
        let (va, map_bytes, was_idle) =
            (w.va + unit as u64 * w.map_bytes, w.map_bytes, w.idle[unit]);
        if was_idle {
            self.ops.unmap(va, map_bytes);
            self.windows[window].idle[unit] = false;
        }
        let spare = self.spare.iter().position(|&(bytes, _)| bytes == map_bytes);
        let spare = spare.map(|i| self.spare.swap_remove(i).1);
        let result = (|| {
            let handle = match spare {
                Some(handle) => handle,
                None => self.ops.create(map_bytes)?,
            };
            if let Err(e) = self.ops.map(va, map_bytes, handle) {
                self.ops.release(handle);
                return Err(e);
            }
            if let Err(e) = self.ops.set_access(va, map_bytes) {
                self.ops.unmap(va, map_bytes);
                self.ops.release(handle);
                return Err(e);
            }
            Ok(handle)
        })();
        match result {
            Ok(handle) => {
                self.windows[window].handles[unit] = Some(handle);
                self.stats.resident_bytes += map_bytes;
                Ok(())
            }
            Err(e) => {
                if was_idle {
                    if let Err(remap) = self.back_idle(window, unit) {
                        tracing::error!(error = %remap, "live ring idle backing lost");
                    }
                }
                Err(e)
            }
        }
    }

    pub fn tensor_va(&self, tensor: usize) -> Option<u64> {
        self.windows
            .iter()
            .find(|w| w.tensor == tensor)
            .map(|w| w.va)
    }

    pub fn stats(&self) -> LiveRingStats {
        self.stats
    }

    pub fn ensure_slot(&mut self, slot: usize) -> Result<()> {
        if slot >= self.mapped.len() {
            return Err(RuntimeError::Rejected(
                "live ring slot out of bounds".into(),
            ));
        }
        if self.mapped[slot] {
            return Ok(());
        }
        if std::mem::take(&mut self.parked[slot]) {
            self.mark_mapped(slot);
            return Ok(());
        }
        self.generations[slot] = self.generations[slot].wrapping_add(1);
        if self.spare.is_empty() {
            if let Some(parked) = self.parked.iter().rposition(|&p| p) {
                self.unpark(parked);
            }
        }
        let mut touched = Vec::new();
        for i in 0..self.windows.len() {
            if self.windows[i].pinned {
                continue;
            }
            let slot_bytes = self.windows[i].slot_bytes;
            let map_bytes = self.windows[i].map_bytes;
            let first = slot as u64 * slot_bytes / map_bytes;
            let end = (slot as u64 + 1) * slot_bytes;
            let last = (end + map_bytes - 1) / map_bytes;
            for unit in first..last {
                let unit = unit as usize;
                if self.windows[i].refs[unit] == 0 {
                    debug_assert!(self.windows[i].handles[unit].is_none());
                    if let Err(e) = self.commit_unit(i, unit) {
                        for &(window, unit) in touched.iter().rev() {
                            self.release_unit(window, unit);
                        }
                        if self.bounded {
                            self.trim_spare();
                        }
                        return Err(e);
                    }
                }
                self.windows[i].refs[unit] += 1;
                touched.push((i, unit));
            }
        }
        self.mark_mapped(slot);
        Ok(())
    }

    fn mark_mapped(&mut self, slot: usize) {
        self.mapped[slot] = true;
        while self.prefix < self.mapped.len() && self.mapped[self.prefix] {
            self.prefix += 1;
        }
        self.stats.mapped_slots += 1;
        self.stats.mapped_prefix = self.prefix;
    }

    pub fn release_slot(&mut self, slot: usize) {
        if slot >= self.mapped.len() || !self.mapped[slot] {
            return;
        }
        if self.recycle {
            self.parked[slot] = true;
        } else {
            self.generations[slot] = self.generations[slot].wrapping_add(1);
            self.for_slot_units(slot, |rings, window, unit| rings.release_unit(window, unit));
        }
        self.mapped[slot] = false;
        self.prefix = self.prefix.min(slot);
        self.stats.mapped_slots -= 1;
        self.stats.mapped_prefix = self.prefix;
        if self.bounded {
            self.trim_spare();
        } else if self.stats.mapped_slots == 0 {
            for parked in 0..self.parked.len() {
                if self.parked[parked] {
                    self.unpark(parked);
                }
            }
            self.trim_spare();
        }
    }

    /// Return all mapped slots, parked slots, and spare units to the driver:
    /// leaves zero physical device memory committed while preserving the VA reservations.
    pub fn release_all(&mut self) {
        for slot in 0..self.mapped.len() {
            if self.mapped[slot] {
                self.generations[slot] = self.generations[slot].wrapping_add(1);
                self.for_slot_units(slot, |rings, window, unit| rings.release_unit(window, unit));
                self.mapped[slot] = false;
            }
            if self.parked[slot] {
                self.unpark(slot);
            }
        }
        self.prefix = 0;
        self.launch_rows = 0;
        self.stats.mapped_slots = 0;
        self.stats.mapped_prefix = 0;
        while let Some((_, handle)) = self.spare.pop() {
            self.ops.release(handle);
        }
    }

    /// [`Self::enable_bounded_park`]: return every parked slot and spare unit to the driver;
    /// device memory pressure outranks the next admission's saved driver calls.
    /// Returns whether any kept memory went back to the driver.
    pub fn release_parked(&mut self) -> bool {
        if !self.bounded {
            return false;
        }
        let before = self.spare_bytes();
        let cap = std::mem::replace(&mut self.spare_cap, 0);
        self.trim_spare();
        self.spare_cap = cap;
        self.spare_bytes() < before
    }

    /// [`Self::release_parked`] for at most `max_slots` slots' worth of kept units (bounded
    /// driver work per call). Returns whether any kept memory went back to the driver.
    pub fn release_parked_upto(&mut self, max_slots: usize) -> bool {
        if !self.bounded {
            return false;
        }
        let before = self.spare_bytes();
        let cap = before.saturating_sub(max_slots as u64 * self.slot_charge());
        let cap = cap.min(self.spare_cap);
        let saved = std::mem::replace(&mut self.spare_cap, cap);
        self.trim_spare();
        self.spare_cap = saved;
        self.spare_bytes() < before
    }

    /// Return kept units to the driver until they fit `spare_cap`: spare units first, then the
    /// highest-indexed parked slots (the mux seats the lowest free slot first).
    fn trim_spare(&mut self) {
        let mut spare = self.spare_bytes();
        while spare > self.spare_cap {
            if let Some((bytes, handle)) = self.spare.pop() {
                spare -= bytes;
                self.ops.release(handle);
            } else if let Some(parked) = self.parked.iter().rposition(|&p| p) {
                self.unpark(parked);
                spare = self.spare_bytes();
            } else {
                break;
            }
        }
    }

    /// Release a slot with no request unless the latest launch covered it: the next launch at that
    /// width maps it again, so releasing it every tick costs a driver unmap/create/map per idle row.
    pub fn release_idle(&mut self, slot: usize) {
        if slot >= self.launch_rows {
            self.release_slot(slot);
        }
    }

    fn release_unit(&mut self, window: usize, unit: usize) {
        let w = &mut self.windows[window];
        debug_assert!(w.refs[unit] > 0);
        w.refs[unit] -= 1;
        if w.refs[unit] != 0 {
            return;
        }
        let handle = w.handles[unit].take().expect("referenced ring mapping");
        let bytes = w.map_bytes;
        self.ops.unmap(w.va + unit as u64 * bytes, bytes);
        if self.recycle {
            self.spare.push((bytes, handle));
        } else {
            self.ops.release(handle);
        }
        self.stats.resident_bytes -= bytes;
        if let Err(e) = self.back_idle(window, unit) {
            tracing::error!(error = %e, "live ring idle backing lost");
        }
    }

    pub fn ensure_prefix(&mut self, rows: usize) -> Result<()> {
        if rows > self.mapped.len() {
            return Err(RuntimeError::Rejected(
                "live ring prefix out of bounds".into(),
            ));
        }
        if !self.idle.is_empty() {
            return Ok(());
        }
        self.launch_rows = rows;
        while self.prefix < rows {
            self.ensure_slot(self.prefix)?;
        }
        Ok(())
    }
}

impl Drop for VmmRings {
    fn drop(&mut self) {
        for w in &mut self.windows {
            for (slot, handle) in w.handles.iter_mut().enumerate() {
                if let Some(handle) = handle.take() {
                    self.ops
                        .unmap(w.va + slot as u64 * w.map_bytes, w.map_bytes);
                    self.ops.release(handle);
                } else if std::mem::take(&mut w.idle[slot]) {
                    self.ops
                        .unmap(w.va + slot as u64 * w.map_bytes, w.map_bytes);
                }
            }
            self.ops.address_free(w.va, w.bytes);
        }
        for (_, handle) in self.idle.drain(..).chain(self.spare.drain(..)) {
            self.ops.release(handle);
        }
    }
}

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
            .then(|| PrefixProbe(Arc::clone(&self.shared)))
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
#[derive(Clone)]
pub struct PrefixProbe(Arc<Shared>);

impl PrefixProbe {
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

    /// Fraction of usable device prefix-store capacity currently occupied (0.0..=1.0).
    pub fn device_pressure(&self) -> f64 {
        let store = self.0.inner.lock().block_store.clone();
        store.map_or(0.0, |bs| bs.device_pressure())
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

/// Lead length for [`VmmKv::enable_shared_publish`]: the snapshot-boundary quantum, so every
/// publishable sequence has one.
const LEAD_ROWS: usize = 32;
/// `snapshot_tick` starts here; a cold publish's `last_used` counts up from 0 below it, so it is
/// older than every boundary published or used normally and LRU among the cold ones.
const COLD_BAND: u64 = 1 << 40;
const LEAD_SEEN_CAP: usize = 1 << 20;

/// Record `seq`'s lead once per sequence; `true` when another sequence recorded the same lead.
fn note_lead(inner: &mut Inner, seq: usize, tokens: &[u32]) -> bool {
    use std::hash::{Hash, Hasher};
    let Some(lead) = tokens.get(..LEAD_ROWS) else {
        return false;
    };
    let mut hasher = rustc_hash::FxHasher::default();
    lead.hash(&mut hasher);
    let key = hasher.finish();
    if inner.lead[seq] != Some(key) {
        if inner.lead_seen.len() >= LEAD_SEEN_CAP {
            inner.lead_seen.clear();
        }
        *inner.lead_seen.entry(key).or_insert(0) += 1;
        inner.lead[seq] = Some(key);
    }
    inner.lead_seen.get(&key).is_some_and(|&n| n > 1)
}

/// Recent prompts compared for a shared prefix (a system prompt).
const RECENT_PROMPTS: usize = 32;
/// Rows of each recent prompt kept for the comparison.
const RECENT_ROWS: usize = 16384;
/// Rows a shared prefix must reach past the attached boundary to be worth a snapshot.
const SHARE_MIN_ROWS: usize = 256;

/// Record where `prompt` stops matching the longest common prefix with a recent prompt
/// (32-row aligned): a system prompt seen by two sequences ends there. The engine
/// publishes that boundary while prefill passes it, so later sequences attach to it.
fn note_share(inner: &mut Inner, seq: usize, prompt: &[u32], attached: u32) {
    let min_rows = attached as usize + SHARE_MIN_ROWS;
    let mut best = 0usize;
    if prompt.len() > min_rows {
        for r in &inner.recent {
            let need = min_rows.max(best + 1);
            // O(1) prefix-mismatch filter before scanning: can only beat `best` (and qualify for
            // `min_rows`) if both prompts are long enough and match at `attached` and `need - 1`.
            if r.len() <= need
                || prompt.len() <= need
                || r[attached as usize] != prompt[attached as usize]
                || r[need - 1] != prompt[need - 1]
            {
                continue;
            }
            let c = r.iter().zip(prompt).take_while(|(a, b)| a == b).count();
            // Boundary tree: a recent prompt matched to its end (the same history, or a truncated
            // copy of it) or one this prompt is a prefix of showed no divergence: its prompt end
            // serves this prompt, a shared end there would be a window copy no later turn matches.
            if c < r.len() && c < prompt.len() && c > best {
                best = c;
            }
        }
    }
    let rows = best / 32 * 32;
    inner.share[seq] = if rows >= min_rows && rows < prompt.len() {
        rows as u32
    } else {
        0
    };
    if inner.recent.len() == RECENT_PROMPTS {
        inner.recent.pop_front();
    }
    inner
        .recent
        .push_back(prompt[..prompt.len().min(RECENT_ROWS)].into());
}

/// [`alloc_snapshot`] for a cold publish: out of memory it frees only other cold boundaries, and
/// fails (the publish is skipped) before it would take a boundary that was used.
fn alloc_cold_snapshot(s: &Shared, bytes: u64) -> Result<u64> {
    loop {
        match s.ops.alloc(bytes) {
            Ok(va) => return Ok(va),
            Err(error) if matches!(&error, RuntimeError::Oom(_)) => {
                let mut inner = s.inner.lock();
                let Some(id) = cold_victim(&inner) else {
                    return Err(error);
                };
                with_cause(
                    &mut inner,
                    Some(Mechanism::Cold),
                    Some(Trigger::Oom),
                    |inner| policy::evict_unit(s, inner, id),
                );
            }
            Err(error) => return Err(error),
        }
    }
}

fn alloc_snapshot(s: &Shared, bytes: u64) -> Result<u64> {
    loop {
        match s.ops.alloc(bytes) {
            Ok(va) => return Ok(va),
            Err(error) if matches!(&error, RuntimeError::Oom(_)) => {
                let mut inner = s.inner.lock();
                if !with_cause(&mut inner, None, Some(Trigger::Oom), |inner| {
                    evict_one(s, inner, false)
                }) {
                    return Err(error);
                }
            }
            Err(error) => return Err(error),
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn publish_locked(
    s: &Shared,
    inner: &mut Inner,
    seq: usize,
    tokens: &[u32],
    rows: u32,
    kind: Kind,
    snap_bytes: u64,
    snapshot: Option<SnapStore>,
    cold: bool,
) -> Result<PublishLocked> {
    if rows as usize > tokens.len()
        || rows > s.geo.max_ctx
        || rows.div_ceil(s.block_rows) > inner.seq_blocks[seq]
        || snap_bytes == 0
    {
        return Err(RuntimeError::Rejected(
            "vmm: unpublished rows or empty snapshot".into(),
        ));
    }
    cache_changed(s);
    let prior = &inner.seqs[seq].tokens;
    let overlap = prior.len().min(tokens.len());
    if tokens[..overlap] != prior[..overlap] {
        return Err(RuntimeError::Rejected(
            "vmm: published tokens changed the attached stream".into(),
        ));
    }
    let hashes = hash_blocks(&tokens[..rows as usize], s.block_rows);
    let n_pub = hashes.len();
    let share = rows == inner.share[seq];
    let tail = &tokens[n_pub * s.block_rows as usize..rows as usize];

    let m = inner.cache.lookup(&hashes, tokens);
    // Boundary tree: the canonical parent is the longest retained boundary strictly below
    // `rows` on this chain (the same walk `try_attach` does), not whatever this sequence
    // happened to attach, so an identical boundary published from two attach points has one
    // parent.
    let parent = policy::canonical_parent(inner, &m, tokens, rows, s.block_rows);
    // Scale/KV consistency hazard: if the lookup finds MORE pre-existing whole blocks than
    // this sequence itself is currently attached to (`held`, unmodified since the `try_attach`
    // that started this request), those extra blocks came from some OTHER publish — a
    // different request sharing this prefix, or this same request's own earlier attempt
    // whose boundary snapshot was since evicted while its blocks lived on (`evict_one`'s
    // snapshot-only fallback can do exactly that). This sequence's own live window for that
    // extra range was therefore independently (re)computed, not aliased to those blocks via
    // an attach, so its bytes cannot be trusted to match what is already cached there —
    // scales in particular are copied wholesale from `[0, rows)` on every publish
    // (`SharedPrefix::copy_snapshot`), so a mismatched new snapshot here would pair the OLD
    // blocks' FP8 values with THIS prefill's scales. Decline to publish rather than risk
    // that: a missed cache opportunity, never a wrong one. (When `held == m.blocks`, this
    // sequence's own live window for the whole matched range came from an attach to exactly
    // these blocks, or created them itself in an earlier chunk of this same publish — always
    // consistent; same-conversation growth across turns is exactly that case.)
    if inner.strict_publish && !inner.block_prefix && m.blocks > inner.seqs[seq].held {
        inner.cache.release(&hashes, m.blocks);
        if pfx_trace::on() {
            pfx_trace::emit(pfx_trace::Event::Refuse {
                t: std::time::Instant::now(),
                slot: seq as u32,
                rows,
                cause: pfx_trace::Refusal::StrictFp8,
            });
        }
        // The same boundary published from the blocks this one would have aliased (the other
        // request of a same-history pair) is this request's continuation all the same.
        let chain = chain_hash(&tokens[..rows as usize]);
        let twin = inner
            .published
            .values()
            .flatten()
            .find(|snap| snap.rows == rows && snap.chain == chain)
            .map(|snap| (snap.id, snap.parent));
        if let Some((id, parent)) = twin {
            let lineage = inner.seqs[seq].lineage;
            continue_lineage(inner, seq, id, parent);
            let superseded = note_end(inner, seq, id, kind);
            protect(inner, seq, id, kind);
            if let Some(l) = lineage.filter(|_| inner.seqs[seq].lineage.is_none()) {
                policy::try_retire(s, inner, l);
            }
            if let Some(a) = superseded {
                policy::try_retire(s, inner, a);
            }
        }
        return Ok(PublishLocked::Done {
            unused_snapshot: snapshot,
        });
    }
    let matched_key = if n_pub == 0 {
        Some(None)
    } else if n_pub <= m.blocks {
        Some(Some(m.placed[n_pub - 1]))
    } else {
        None
    };
    let snapshot_exists = matched_key.is_some_and(|key| {
        inner.published.get(&key).is_some_and(|list| {
            list.iter()
                .any(|snap| snap.rows == rows && snap.tail == tail)
        })
    });
    if snapshot.is_none() && !snapshot_exists {
        inner.cache.release(&hashes, m.blocks);
        return Ok(PublishLocked::NeedSnapshot);
    }

    let pid = inner.next_pub;
    inner.next_pub += 1;
    let n_ok = inner.cache.insert(&hashes, tokens, pid, m.blocks);
    if n_ok != n_pub {
        inner.cache.release(&hashes, m.blocks);
        return Err(RuntimeError::Rejected(
            "vmm: prefix publication collided".into(),
        ));
    }

    let kvh = s.geo.kvh_full as usize;
    // With the store holding every row, the radix nodes index boundaries only.
    let share_blocks = if inner.block_prefix { 0 } else { n_pub };
    for idx in m.blocks..share_blocks {
        let mut ids = Vec::with_capacity(inner.tracks.len() * kvh);
        for t in 0..inner.tracks.len() {
            for h in 0..kvh {
                let slot = slot_index(s, seq, h as u32, idx as u32);
                let Slot::Live(id) = inner.tracks[t].slots[slot] else {
                    panic!("published block below the mapped frontier is not live");
                };
                ids.push(id);
            }
        }
        for &id in &ids {
            inner.blocks[id as usize].refs += 1;
        }
        inner.stats.cache_blocks += ids.len() as u64;
        inner.stats.cache_bytes += ids.len() as u64 * s.block_bytes;
        inner.node_blocks.insert((pid, idx as u32), ids);
    }
    // The publisher's own attach hold ends here, but the boundary it attached is retired (if
    // this publish leaves it one continuation) only once the new boundary is linked below.
    let unheld = drop_snapshot_hold(inner, seq);
    let SlotSeq {
        lineage,
        ended,
        attached,
        session_ttl,
        prompt_rows,
        ..
    } = inner.seqs[seq];
    release_prefix_hold(s, inner, seq);
    inner.seqs[seq] = SlotSeq {
        tokens: tokens.to_vec(),
        prompt_rows,
        hashes,
        held: n_pub,
        snapshot: None,
        lineage,
        ended,
        attached,
        session_ttl,
        ..Default::default()
    };

    let bkey = if n_pub == 0 {
        None
    } else if n_pub <= m.blocks {
        Some(m.placed[n_pub - 1])
    } else {
        Some((pid, n_pub as u32 - 1))
    };
    inner.snapshot_tick += 1;
    let tick = inner.snapshot_tick;
    let (id, unused_snapshot) = if let Some(snap) =
        inner.published.get_mut(&bkey).and_then(|list| {
            list.iter_mut()
                .find(|snap| snap.rows == rows && snap.tail == tail)
        }) {
        // Recency refreshes on consumer demand only (an attach, the turn-end touch): a
        // republish of an identical boundary proves nothing about its next use.
        snap.kind |= kind;
        snap.share |= share;
        inner.stats.snapshots_touched += 1;
        (snap.id, snapshot)
    } else {
        let store = snapshot.expect("preflight cannot commit a missing snapshot");
        let id = inner.next_snap_id;
        inner.next_snap_id += 1;
        inner.by_id.insert(id, bkey);
        let last_used = if cold {
            inner.cold_tick += 1;
            inner.cold_tick
        } else {
            tick
        };
        match kind {
            k if k.has(Kind::SHARED_END) => inner.stats.publishes_shared_end += 1,
            k if k.has(Kind::PROMPT_END) => inner.stats.publishes_prompt_end += 1,
            k if k.has(Kind::CHECKPOINT) => inner.stats.publishes_checkpoint += 1,
            _ => inner.stats.publishes_turn_end += 1,
        }
        inner.published.entry(bkey).or_default().push(Snap {
            id,
            store,
            bytes: snap_bytes,
            rows,
            tail: tail.to_vec(),
            chain: chain_hash(&tokens[..rows as usize]),
            users: 0,
            last_used,
            kind,
            pending: 0,
            ends: 0,
            protect_until: None,
            quarantined: false,
            parent: None,
            children: Vec::new(),
            referenced: false,
            attaches: 0,
            share,
        });
        inner.stats.snapshot_bytes += snap_bytes;
        inner.stats.cache_bytes += snap_bytes;
        if pfx_trace::on() {
            pfx_trace::emit(pfx_trace::Event::Publish {
                t: std::time::Instant::now(),
                slot: seq as u32,
                id,
                rows,
                kind: kind.bits(),
                bytes: snap_bytes,
                cold,
            });
        }
        (id, None)
    };
    policy::link(inner, id, parent);
    let lineage = inner.seqs[seq].lineage;
    continue_lineage(inner, seq, id, parent);
    let continued = lineage.filter(|&l| l != id && inner.seqs[seq].lineage.is_none());
    let superseded = note_end(inner, seq, id, kind);
    protect(inner, seq, id, kind);
    if kind.has(Kind::TURN_END) {
        inner.seqs[seq].ended = Some(id);
    }
    if cold {
        trim_cache_cold(s, inner);
    } else {
        trim_cache(s, inner);
    }
    // Retire the superseded parent only behind a boundary that survived its own trim: the
    // superseded one is otherwise the chain's only attach point.
    if inner.by_id.contains_key(&id) {
        policy::retire_parent_of(s, inner, id);
        for a in [superseded, continued].into_iter().flatten() {
            policy::try_retire(s, inner, a);
        }
    }
    if let Some(held) = unheld {
        if inner.by_id.contains_key(&held) {
            policy::try_retire(s, inner, held);
        }
    }
    Ok(PublishLocked::Done { unused_snapshot })
}

/// [`VmmKv::try_attach`]'s fallback for `prompt.len() < fine_ceiling` — see
/// `Inner::fine_rows`. Matches the longest EXACT multiple of `fine_rows`; a shorter,
/// unaligned remainder is left for prefill to recompute, the same boundary quantisation
/// [`hash_blocks`]'s own doc already accepts for whole `block_rows` blocks. No refcounting:
/// fine snapshots are never evicted in this version (a documented limitation, not a
/// correctness gap — nothing frees them out from under a concurrent reader), so there is
/// nothing to pin.
fn try_attach_fine(inner: &mut Inner, seq: usize, prompt: &[u32]) -> Result<Option<Attach>> {
    let fine_rows = inner.fine_rows;
    let miss = |inner: &mut Inner| {
        inner.stats.attach_misses += 1;
        inner.seqs[seq] = SlotSeq {
            hashes: Vec::new(),
            tokens: prompt.to_vec(),
            prompt_rows: prompt.len(),
            held: 0,
            snapshot: None,
            lineage: None,
            ended: None,
            attached: None,
            session_ttl: None,
            fine_hashes: Vec::new(),
            fine_held: 0,
        };
    };
    let Some(cache) = inner.fine_cache.as_mut() else {
        miss(inner);
        return Ok(None);
    };
    let hashes = hash_blocks(prompt, fine_rows);
    let aligned = &prompt[..hashes.len() * fine_rows as usize];
    let m = cache.lookup(&hashes, aligned); // bumps refs for m.blocks nodes: pins them against evict_one_fine

    let mut segments = Vec::with_capacity(m.blocks);
    for i in 0..m.blocks {
        match inner
            .fine_published
            .get(&Some(m.placed[i]))
            .and_then(|v| v.first())
        {
            Some(snap) => segments.push((
                snap.device_va().expect("fine snapshots stay on device"),
                snap.bytes,
            )),
            None => break, // an evicted node: everything past it is untrusted, stop here
        }
    }
    let pick = segments.len();
    let rows = pick as u32 * fine_rows;

    // Release refs on whatever we are NOT keeping (mirrors the native path's own
    // `if pick < m.blocks` dance) — a real device copy happens later, outside this lock
    // (`SharedPrefix::commit_attach` → `restore_fine_segments`), so anything kept must stay
    // pinned until `release_prefix_hold` runs, or a concurrent `evict_one_fine` could free
    // the very snapshot mid-copy.
    if pick < m.blocks {
        cache.release(&hashes, m.blocks);
        if pick > 0 {
            let again = cache.lookup(&hashes[..pick], aligned);
            debug_assert_eq!(again.blocks, pick);
        }
    }
    if rows == 0 || (rows as usize) >= prompt.len() {
        if pick > 0 {
            cache.release(&hashes[..pick], pick);
        }
        miss(inner);
        return Ok(None);
    }
    inner.stats.attach_hits += 1;
    inner.stats.tokens_attached += rows as u64;
    let snap_bytes = segments.iter().map(|&(_, b)| b).sum();
    inner.seqs[seq] = SlotSeq {
        hashes: Vec::new(),
        tokens: prompt.to_vec(),
        prompt_rows: prompt.len(),
        held: 0,
        snapshot: None,
        lineage: None,
        ended: None,
        attached: None,
        session_ttl: None,
        fine_hashes: hashes[..pick].to_vec(),
        fine_held: pick,
    };
    Ok(Some(Attach {
        rows,
        snap_va: 0,
        snap_bytes,
        segments,
        blocks: None,
    }))
}

const SHARED_RECENT_TICKS: u64 = 2048;

fn stats_of(s: &Shared) -> VmmStats {
    let inner = s.inner.lock();
    let mut out = inner.stats;
    out.hash_collisions = inner.cache.collisions();
    let now = std::time::Instant::now();
    let tick = inner.snapshot_tick;
    for snap in inner.published.values().flatten() {
        out.snapshots_live += 1;
        if snap.attaches >= 2 && tick.saturating_sub(snap.last_used) <= SHARED_RECENT_TICKS {
            out.snapshots_shared += 1;
        }
        if snap.share || snap.kind.has(Kind::SHARED_END) {
            out.snapshots_share += 1;
        }
        if snap.children.len() >= 2 {
            out.snapshots_branch += 1;
        }
        if snap.protect_until.is_some_and(|t| t > now) {
            out.sessions_protected += 1;
        }
    }
    out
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

/// Window-slot index for `(seq, head, block k)` within a track.
#[inline]
fn slot_index(s: &Shared, seq: usize, head: u32, k: u32) -> usize {
    ((seq as u32 * s.geo.kvh_full + head) * s.bph + k) as usize
}

/// Device VA of that slot.
#[inline]
fn slot_va(s: &Shared, track: &Track, seq: usize, head: u32, k: u32) -> u64 {
    track.va
        + (seq as u64 * s.geo.kvh_full as u64 + head as u64) * s.head_span
        + k as u64 * s.block_bytes
}

fn ensure_rows(s: &Shared, seq: usize, rows: u32, generation: Option<u64>) -> Result<()> {
    let rows = rows.min(s.geo.max_ctx);
    if s.frontier[seq].load(Ordering::Acquire) >= rows {
        return Ok(());
    }
    let _section = EngineSection::enter();
    let mut inner = s.inner.lock();
    // A queued hint must not recreate a retired or reused sequence's mappings.
    if generation.is_some_and(|g| g != s.generation[seq].load(Ordering::Acquire)) {
        return Ok(());
    }
    let target = rows.div_ceil(s.block_rows);
    let kvh = s.geo.kvh_full;
    let first = inner.seq_blocks[seq];
    // Blocks mapped this call and not yet granted access: `(k, id)` of one (track, head) window,
    // whose columns are VA-adjacent, so each contiguous run takes ONE set_access (the ~69 µs call)
    // instead of one per block.
    let mut run: smallvec::SmallVec<[(u32, u32); 8]> = smallvec::SmallVec::new();
    for t in 0..inner.tracks.len() {
        for h in 0..kvh {
            run.clear();
            for k in first..target {
                let slot = slot_index(s, seq, h, k);
                let va = slot_va(s, &inner.tracks[t], seq, h, k);
                match inner.tracks[t].slots[slot] {
                    Slot::Live(_) => continue,
                    // The reclaimer has not reached this column. A private
                    // block is reused in place (no driver call — the new
                    // occupant overwrites every row it reads); a shared one
                    // is cleared here so the fresh map below has the VA.
                    Slot::Stale(id) if inner.blocks[id as usize].refs == 1 => {
                        inner.tracks[t].slots[slot] = Slot::Live(id);
                        inner.stats.blocks_stale -= 1;
                        inner.stats.blocks_kept += 1;
                        continue;
                    }
                    Slot::Stale(id) => {
                        s.ops.unmap(va, s.block_bytes);
                        inner.tracks[t].slots[slot] = Slot::Empty;
                        inner.stats.blocks_stale -= 1;
                        deref_block(s, &mut inner, id);
                    }
                    Slot::Empty => {}
                }
                let mapped = create_block(s, &mut inner).and_then(|id| {
                    let handle = inner.blocks[id as usize].handle;
                    s.ops
                        .map(va, s.block_bytes, handle)
                        .map(|()| id)
                        .map_err(|error| {
                            deref_block(s, &mut inner, id);
                            error
                        })
                });
                match mapped {
                    Ok(id) => run.push((k, id)),
                    Err(error) => {
                        unwind_run(s, &mut inner, t, seq, h, &run);
                        return Err(error);
                    }
                }
            }
            let mut i = 0;
            while i < run.len() {
                let mut j = i + 1;
                while j < run.len() && run[j].0 == run[j - 1].0 + 1 {
                    j += 1;
                }
                let va = slot_va(s, &inner.tracks[t], seq, h, run[i].0);
                if let Err(error) = s.ops.set_access(va, (j - i) as u64 * s.block_bytes) {
                    unwind_run(s, &mut inner, t, seq, h, &run[i..]);
                    return Err(error);
                }
                for &(k, id) in &run[i..j] {
                    inner.tracks[t].slots[slot_index(s, seq, h, k)] = Slot::Live(id);
                }
                i = j;
            }
        }
    }
    if target > first {
        inner.seq_blocks[seq] = target;
        s.frontier[seq].store(target * s.block_rows, Ordering::Release);
    }
    Ok(())
}

/// Unmap and drop blocks [`ensure_rows`] mapped but never granted access; their slots stay empty.
fn unwind_run(s: &Shared, inner: &mut Inner, t: usize, seq: usize, h: u32, run: &[(u32, u32)]) {
    for &(k, id) in run {
        s.ops
            .unmap(slot_va(s, &inner.tracks[t], seq, h, k), s.block_bytes);
        deref_block(s, inner, id);
    }
}

/// Create one physical block — reuse-pool first ([`VmmKv::enable_block_pool`]),
/// then the driver, evicting cache LRU on allocation failure (the OOM half of
/// finding #9's auto-eviction).
///
/// The pool check lives INSIDE the retry loop: an eviction's zero-ref blocks
/// park in the pool rather than freeing VRAM, so after `evict_one` the next
/// usable block is a pooled handle, not a driver create — checking the pool
/// only on entry would spin `create`-fail/evict until the cache ran dry and
/// then report a spurious OOM with reusable handles in hand.
fn create_block(s: &Shared, inner: &mut Inner) -> Result<u32> {
    loop {
        if let Some(handle) = inner.pooled.pop() {
            inner.stats.blocks_pooled -= 1;
            inner.stats.blocks_reused += 1;
            inner.stats.blocks_live += 1;
            return Ok(install_block(
                inner,
                Block {
                    handle,
                    refs: 1,
                    copy: None,
                },
            ));
        }
        match s.ops.create(s.block_bytes) {
            Ok(handle) => {
                inner.stats.blocks_created += 1;
                inner.stats.blocks_live += 1;
                return Ok(install_block(
                    inner,
                    Block {
                        handle,
                        refs: 1,
                        copy: None,
                    },
                ));
            }
            Err(e) => {
                // A fatal fault (poisoned context) is not memory pressure —
                // evicting the cache cannot help and would spin it dry.
                if e.is_fatal() {
                    return Err(e);
                }
                if steal_stale(s, inner) {
                    continue;
                }
                // The block store gives memory back first: chunks its released blocks empty
                // (compacting if needed). Evicting a boundary only feeds its reclaim list, so
                // that comes last.
                let shrunk = inner
                    .block_store
                    .as_ref()
                    .map_or(0, |hook| hook.shrink(s.block_bytes));
                if shrunk == 0 && !evict_one(s, inner, false) {
                    return Err(RuntimeError::Oom(format!("vmm kv block: {e}")));
                }
            }
        }
    }
}

/// Under [`VmmKv::enable_stale_reserve`], unmap one retired window's private block and park its
/// handle in the pool (over the cap if need be: [`create_block`] takes it next). `false` when
/// the reserve is off or empty, so memory the reserve holds never turns into an admission OOM.
fn steal_stale(s: &Shared, inner: &mut Inner) -> bool {
    if !inner.stale_reserve {
        return false;
    }
    let found = inner.tracks.iter().enumerate().find_map(|(t, track)| {
        track
            .slots
            .iter()
            .enumerate()
            .find_map(|(slot, state)| match *state {
                Slot::Stale(id) if inner.blocks[id as usize].refs == 1 => Some((t, slot, id)),
                _ => None,
            })
    });
    let Some((t, slot, id)) = found else {
        return false;
    };
    let va = inner.tracks[t].va
        + (slot as u64 / s.bph as u64) * s.head_span
        + (slot as u64 % s.bph as u64) * s.block_bytes;
    s.ops.unmap(va, s.block_bytes);
    inner.tracks[t].slots[slot] = Slot::Empty;
    inner.stats.blocks_stale -= 1;
    inner.stats.blocks_reclaimed += 1;
    if let Some(handle) = unref_block(s, inner, id) {
        inner.pooled.push(handle);
        inner.stats.blocks_pooled += 1;
    }
    true
}

/// Slot a block into the table, recycling a freed id when one exists.
fn install_block(inner: &mut Inner, block: Block) -> u32 {
    match inner.free_ids.pop() {
        Some(id) => {
            inner.blocks[id as usize] = block;
            id
        }
        None => {
            inner.blocks.push(block);
            (inner.blocks.len() - 1) as u32
        }
    }
}

fn trim_cache(s: &Shared, inner: &mut Inner) {
    trim_cache_by(s, inner, evict_one);
}

/// The trim after a cold publish takes only dead leaves and cold boundaries: the blocks the
/// publisher still maps stay charged until it releases them (then they are dead leaves), and a
/// cold admission must not reach a boundary that was used.
fn trim_cache_cold(s: &Shared, inner: &mut Inner) {
    trim_cache_by(s, inner, |s, inner, _| {
        if evict_dead_leaf(s, inner) {
            return true;
        }
        let Some(id) = cold_victim(inner) else {
            return false;
        };
        // `spill_unit` keeps a cold spill from displacing a used host boundary.
        if !spill_unit(s, inner, id) {
            with_cause(inner, Some(Mechanism::Cold), None, |inner| {
                policy::evict_unit(s, inner, id)
            });
        }
        true
    });
}

/// The least recently used cold device boundary nobody holds or awaits.
fn cold_victim(inner: &Inner) -> Option<u64> {
    inner
        .published
        .values()
        .flatten()
        .filter(|snap| {
            snap.cold()
                && snap.users == 0
                && snap.on_device()
                && !snap_awaited(&inner.awaited, snap)
        })
        .min_by_key(|snap| snap.last_used)
        .map(|snap| snap.id)
}

fn trim_cache_by(
    s: &Shared,
    inner: &mut Inner,
    evict_one: impl Fn(&Shared, &mut Inner, bool) -> bool,
) {
    trim_cache_above(s, inner, evict_one, 0);
}

/// [`trim_cache_by`] holding `extra` bytes above the pressure floor (pressure mode only).
fn trim_cache_above(
    s: &Shared,
    inner: &mut Inner,
    evict_one: impl Fn(&Shared, &mut Inner, bool) -> bool,
    extra: u64,
) {
    reap_spills(s, inner);
    if let Some(hook) = &inner.block_store {
        hook.reap();
    }
    demote_expired(s, inner);
    let min_free = match s.cache_min_free.load(Ordering::Relaxed) {
        0 => 0,
        floor => floor.saturating_add(extra),
    };
    if min_free > 0 {
        if let Some(mut free) = s.ops.free_bytes() {
            if pfx_trace::on() {
                inner.free_sample = Some((free, std::time::Instant::now()));
            }
            // Real pressure only: a backend that can answer this is authoritative, so
            // `cache_cap` is not consulted at all while this branch runs — that is the
            // point (evict on demand, not on a fixed count of cached bytes). Blocks an
            // eviction hands to the reclaimer thread are released but not free yet: credit
            // them, or one floor flushes every prefix the thread has not caught up with.
            // (Pooled blocks are not free and not credited; the pool cap bounds them.)
            let queued = inner.release_queued;
            loop {
                // The store's spills in flight are credited too, and retired first so their
                // device slots can go back: without either the loop evicted and spilled
                // every boundary it had before one copy completed.
                let store_pending = match &inner.block_store {
                    Some(hook) => {
                        hook.reap();
                        hook.pending_spill_bytes()
                    }
                    None => 0,
                };
                if free
                    + (inner.release_queued - queued)
                    + pending_spill_bytes(inner)
                    + store_pending
                    >= min_free
                {
                    break;
                }
                // The block store gives memory back first: blocks of boundaries already evicted
                // (its reclaim list) and the slabs they empty; evicting more boundaries only
                // feeds that list.
                let shrunk = inner
                    .block_store
                    .as_ref()
                    .map_or(0, |hook| hook.shrink(min_free - free));
                if shrunk == 0
                    && !with_cause(inner, None, Some(Trigger::MinFree), |inner| {
                        evict_one(s, inner, true)
                    })
                {
                    break;
                }
                free = s.ops.free_bytes().unwrap_or(u64::MAX);
            }
            return;
        }
    }
    while s.cache_cap > 0
        && inner
            .stats
            .cache_bytes
            .saturating_sub(pending_spill_bytes(inner))
            > s.cache_cap
    {
        if !with_cause(inner, None, Some(Trigger::SoftCap), |inner| {
            evict_one(s, inner, true)
        }) {
            break;
        }
    }
}

/// `seq` published (or touched) the boundary `id` under `parent`: if that is the boundary it
/// attached, or a continuation of it, the attach's expected continuation exists and its
/// `pending` hold on the attached boundary ends. Other publishes (a checkpoint a waiter asked
/// for below the attach point) leave the lineage open.
fn continue_lineage(inner: &mut Inner, seq: usize, id: u64, parent: Option<u64>) {
    let Some(l) = inner.seqs[seq].lineage else {
        return;
    };
    // `id` continues `l` if `l` is `id` or any ancestor of it (a shared end can sit between).
    let mut up = parent;
    let mut continues = l == id;
    while let (false, Some(a)) = (continues, up) {
        continues = a == l;
        up = snap_ref(inner, a).and_then(|snap| snap.parent);
    }
    if !continues {
        return;
    }
    inner.seqs[seq].lineage = None;
    if let Some(snap) = snap_mut(inner, l) {
        snap.pending = snap.pending.saturating_sub(1);
    }
}

/// A session request's prompt end (or the boundary it attached): protected for its TTL.
fn protect(inner: &mut Inner, seq: usize, id: u64, kind: Kind) {
    let Some(ttl) = inner.seqs[seq].session_ttl else {
        return;
    };
    if !kind.has(Kind::PROMPT_END) && !kind.has(Kind::TURN_END) {
        return;
    }
    if let Some(snap) = snap_mut(inner, id) {
        snap.protect_until = Some(std::time::Instant::now() + ttl);
    }
}

/// How often [`demote_expired`] scans (lazily, from `trim_cache`).
const SESSION_SWEEP: std::time::Duration = if cfg!(test) {
    std::time::Duration::ZERO
} else {
    std::time::Duration::from_secs(1)
};

/// Demote every session boundary whose TTL ran out: free its snapshot, then the radix blocks
/// only it kept attachable, newest block first. Shared ancestors (a system prompt, another
/// chain's blocks) stay under LRU. A boundary in use, awaited or mid-transfer waits for the
/// next sweep.
fn demote_expired(s: &Shared, inner: &mut Inner) {
    let now = std::time::Instant::now();
    if inner
        .session_sweep
        .is_some_and(|t| now.duration_since(t) < SESSION_SWEEP)
    {
        return;
    }
    inner.session_sweep = Some(now);
    let awaited = &inner.awaited;
    let expired: Vec<(u64, Option<(u32, u32)>)> = inner
        .published
        .iter()
        .flat_map(|(node, list)| list.iter().map(move |snap| (*node, snap)))
        .filter(|(_, snap)| {
            snap.protect_until.is_some_and(|t| t <= now)
                && snapshots_free(std::slice::from_ref(snap), awaited)
        })
        .map(|(node, snap)| (snap.id, node))
        .collect();
    let host_tier_active = s.host_armed.load(Ordering::Relaxed);
    for (id, node) in expired {
        // A live sequence still maps its blocks: demote once it lets go (a later sweep), so
        // the private suffix goes with the snapshot.
        if node.is_some_and(|key| inner.cache.node_refs(key).is_some_and(|r| r > 0)) {
            continue;
        }
        // When a host tier is armed, demote expired session boundaries to the cold LRU band
        // (same as `demote_session`) instead of hard-deleting them: they spill to host ahead of
        // active sessions and remain attachable in host RAM until space is actually needed.
        if host_tier_active {
            inner.cold_tick += 1;
            let cold = inner.cold_tick;
            if let Some(snap) = snap_mut(inner, id) {
                let bytes = snap.bytes;
                snap.protect_until = None;
                snap.last_used = cold;
                inner.stats.session_demotions += 1;
                inner.stats.session_demoted_bytes += bytes;
            }
            continue;
        }
        let before = inner.stats.cache_bytes + inner.stats.host_snapshot_bytes;
        if !with_cause(inner, Some(Mechanism::SessionDemote), None, |inner| {
            remove_snapshot_id(s, inner, id)
        }) {
            continue;
        }
        if let Some(key) = node.filter(|k| !inner.published.contains_key(&Some(*k))) {
            let published = &inner.published;
            let keys = inner
                .cache
                .evict_chain_from(key, |k| published.contains_key(&Some(k)));
            if !keys.is_empty() {
                cache_changed(s);
            }
            for key in keys {
                if let Some(ids) = inner.node_blocks.remove(&key) {
                    inner.stats.cache_blocks -= ids.len() as u64;
                    inner.stats.cache_bytes -= ids.len() as u64 * s.block_bytes;
                    for b in ids {
                        deref_block(s, inner, b);
                    }
                }
                inner.stats.nodes_evicted += 1;
            }
        }
        inner.stats.session_demotions += 1;
        inner.stats.session_demoted_bytes +=
            before - (inner.stats.cache_bytes + inner.stats.host_snapshot_bytes);
    }
}

/// `seq`'s prompt ended at boundary `id` (published or found published), counted once per
/// request: one more expected continuation of `id`, and one fewer of the nearest ancestor an
/// earlier prompt ended at (this request continues that history, whichever boundary it
/// attached). Returns that ancestor when no prompt end is left on it, for the
/// single-continuation rule (the caller applies it when `id` is safe).
fn note_end(inner: &mut Inner, seq: usize, id: u64, kind: Kind) -> Option<u64> {
    if !kind.has(Kind::PROMPT_END) || inner.seqs[seq].ended == Some(id) {
        return None;
    }
    let snap = snap_mut(inner, id)?;
    snap.ends += 1;
    let mut up = snap.parent;
    inner.seqs[seq].ended = Some(id);
    while let Some(a) = up {
        let anc = snap_mut(inner, a)?;
        if anc.ends > 0 {
            anc.ends -= 1;
            return (anc.ends == 0).then_some(a);
        }
        up = anc.parent;
    }
    None
}

/// Drop `seq`'s attach hold on its snapshot; the id whose `users` reached 0, for the
/// single-continuation rule the hold deferred ([`release_snapshot_hold`] applies it at once;
/// `publish_locked` only after the publisher's own boundary is linked).
fn drop_snapshot_hold(inner: &mut Inner, seq: usize) -> Option<u64> {
    let id = inner.seqs[seq].snapshot.take()?;
    let snap = snap_mut(inner, id).expect("a held snapshot is published");
    snap.users -= 1;
    (snap.users == 0).then_some(id)
}

fn release_snapshot_hold(s: &Shared, inner: &mut Inner, seq: usize) {
    if let Some(id) = drop_snapshot_hold(inner, seq) {
        policy::try_retire(s, inner, id);
    }
    // The fine-chain counterpart: like the snapshot hold above (not like the native radix
    // `held`/`hashes` below, which `release_prefix_hold` keeps for the whole request because
    // whole blocks stay multi-mapped into the live window) — fine segments are copied ONCE,
    // synchronously, and the live window is independent of them afterward, so the hold only
    // needs to survive until that copy finishes, i.e. exactly as long as a snapshot's `users`
    // ref does. `mem::take` makes this idempotent: `finish_attach` runs it right after the
    // copy, and `release_prefix_hold`'s later call (below) is then a no-op.
    let fine_held = std::mem::take(&mut inner.seqs[seq].fine_held);
    if fine_held > 0 {
        let fine_hashes = std::mem::take(&mut inner.seqs[seq].fine_hashes);
        if let Some(cache) = inner.fine_cache.as_mut() {
            cache.release(&fine_hashes, fine_held);
        }
    }
}

fn release_prefix_hold(s: &Shared, inner: &mut Inner, seq: usize) {
    release_snapshot_hold(s, inner, seq);
    let held = std::mem::take(&mut inner.seqs[seq]);
    if held.held > 0 {
        inner.cache.release(&held.hashes, held.held);
    }
}

/// Free a snapshot already removed from `published`: tree links first, then the buffer(s).
fn free_snapshot(s: &Shared, inner: &mut Inner, snap: Snap) {
    assert_eq!(snap.users, 0, "evicting an in-flight snapshot");
    // Before the unlink: a retire it cascades into reports after this drop.
    if pfx_trace::on() {
        pfx_trace::emit(pfx_trace::Event::Drop {
            t: std::time::Instant::now(),
            id: snap.id,
            rows: snap.rows,
            mechanism: inner.drop_mech,
            trigger: inner.drop_trigger,
            host: snap.store.on_host(),
            attaches: snap.attaches,
        });
    }
    inner.by_id.remove(&snap.id);
    policy::unlink_snapshot(s, inner, &snap);
    if inner.drop_mech != Mechanism::Retire {
        inner.stats.snapshots_evicted += 1;
    }
    match snap.store {
        SnapStore::Device(va) => {
            inner.stats.snapshot_bytes -= snap.bytes;
            inner.stats.cache_bytes -= snap.bytes;
            if !snap.quarantined {
                s.ops.free(va);
            }
        }
        // The copy still reads `va`: retire it before freeing either side; an unproven
        // completion keeps both (never freed, never reused).
        SnapStore::Spilling { va, slot, fence } => {
            inner.stats.snapshot_bytes -= snap.bytes;
            inner.stats.cache_bytes -= snap.bytes;
            if let Some(tier) = inner.host.as_mut() {
                tier.forget_spill(snap.id);
            }
            match s.ops.fence_wait(fence) {
                Ok(()) => {
                    s.ops.free(va);
                    if let Some(tier) = inner.host.as_mut() {
                        tier.release_slot(slot);
                    }
                }
                Err(error) => {
                    inner.stats.spill_fence_failures += 1;
                    if let Some(tier) = inner.host.as_mut() {
                        tier.quarantined += 1;
                    }
                    tracing::error!(error = %error, "vmm host tier: fence failed, buffers quarantined");
                }
            }
        }
        SnapStore::Host(slot) => {
            inner.stats.host_snapshots -= 1;
            inner.stats.host_snapshot_bytes -= snap.bytes;
            inner.stats.host_evictions += 1;
            if let Some(tier) = inner.host.as_mut() {
                tier.release_slot(slot);
            }
        }
        SnapStore::Restoring(_) => unreachable!("a restoring snapshot is held"),
        SnapStore::Blocks { handle, state } => {
            match state {
                BlockState::Host => {
                    inner.stats.host_snapshots -= 1;
                    inner.stats.host_snapshot_bytes -= snap.bytes;
                    inner.stats.host_evictions += 1;
                }
                BlockState::Device => {
                    inner.stats.snapshot_bytes -= snap.bytes;
                    inner.stats.cache_bytes -= snap.bytes;
                }
                BlockState::Restoring | BlockState::Spilling => {
                    unreachable!("a restoring or spilling snapshot is held")
                }
            }
            if let Some(hook) = &inner.block_store {
                hook.release(handle);
            }
        }
    }
}

/// A spill whose fence failed: the device copy stays valid (a D2H copy only reads it) but is
/// never freed, and the host slot is never reused.
fn quarantine(s: &Shared, inner: &mut Inner, id: u64, error: &RuntimeError) {
    let _ = s;
    inner.stats.spill_fence_failures += 1;
    tracing::error!(error = %error, id, "vmm host tier: fence failed, buffers quarantined");
    if let Some(tier) = inner.host.as_mut() {
        tier.forget_spill(id);
        tier.quarantined += 1;
    }
    if let Some(snap) = snap_mut(inner, id) {
        if let SnapStore::Spilling { va, .. } = snap.store {
            snap.store = SnapStore::Device(va);
            snap.quarantined = true;
        }
    }
}

/// Unwind a failed attach to an empty window. Unmap exactly what is mapped — the backend's
/// unmap contract is exact mapped ranges (`device/cuda.rs`), never a blanket sweep: every
/// slot of the window is mapped except the maps that never landed (`unlanded`), the kept
/// blocks and the stale columns past the prefix included. Unmapped UNDER the lock, as
/// `reclaim_stale` does, so the reclaimer and `ensure_rows` only ever see a slot mapped or
/// empty; the returned handles are the caller's to release once the lock drops.
fn unwind_attach(
    s: &Shared,
    inner: &mut Inner,
    seq: usize,
    pick: usize,
    kvh: usize,
    unlanded: &rustc_hash::FxHashSet<u64>,
) -> Vec<u64> {
    inner.stats.blocks_shared_mapped -= (pick * inner.tracks.len() * kvh) as u64;
    let mut orphans: Vec<u64> = Vec::new();
    for t in 0..inner.tracks.len() {
        for h in 0..s.geo.kvh_full {
            for k in 0..s.bph {
                let slot = slot_index(s, seq, h, k);
                if let Some(id) = take_slot(inner, t, slot) {
                    let va = slot_va(s, &inner.tracks[t], seq, h, k);
                    if !unlanded.contains(&va) {
                        s.ops.unmap(va, s.block_bytes);
                    }
                    if let Some(hnd) = unref_block(s, inner, id) {
                        orphans.push(hnd);
                    }
                }
            }
        }
    }
    inner.seq_blocks[seq] = 0;
    s.frontier[seq].store(0, Ordering::Release);
    release_prefix_hold(s, inner, seq);
    orphans
}

/// `MemAvailable` of `/proc/meminfo` in bytes; `None` where it cannot be read.
/// `(MemAvailable, MemTotal)` in bytes.
pub(crate) fn host_mem_available() -> Option<(u64, u64)> {
    // Unit tests size mock tiers in bytes; the reserve (>= 16 GiB) would zero them on a small host.
    if cfg!(test) {
        return None;
    }
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    let field = |key: &str| -> Option<u64> {
        let line = text.lines().find(|l| l.starts_with(key))?;
        let kib: u64 = line.split_whitespace().nth(1)?.parse().ok()?;
        Some(kib << 10)
    };
    Some((field("MemAvailable:")?, field("MemTotal:")?))
}

/// Host RAM the pinned tier leaves to the rest of the machine: an eighth of it, at least
/// 16 GiB (pinned pages cannot be reclaimed; a co-tenant build must not OOM-kill the server).
/// `host_tier_auto` returns `(default tier capacity, host reserve)`; see [`host_tier_default`].
/// Host-tier bytes granted to live engines' block stores, and the process budget they share.
static HOST_TIER_GRANTED: AtomicU64 = AtomicU64::new(0);
static HOST_TIER_BUDGET: AtomicU64 = AtomicU64::new(0);

/// One engine's share of the process host-tier budget, returned when its store goes.
#[derive(Debug)]
pub(crate) struct HostTierGrant(u64);

impl HostTierGrant {
    pub(crate) fn bytes(&self) -> u64 {
        self.0
    }

    /// Return what the engine will never pin to the shared budget.
    pub(crate) fn shrink_to(&mut self, bytes: u64) {
        let give_back = self.0.saturating_sub(bytes);
        HOST_TIER_GRANTED.fetch_sub(give_back, Ordering::AcqRel);
        self.0 -= give_back;
    }
}

impl Drop for HostTierGrant {
    fn drop(&mut self) {
        HOST_TIER_GRANTED.fetch_sub(self.0, Ordering::AcqRel);
    }
}

/// Grant an engine asking `requested` host-tier bytes its share. The tier pins host memory and
/// never gives it back, so co-served engines draw from ONE budget — the largest any engine has
/// asked (its packet's `PLOW_HOST_KVCACHE_SIZE`, or the auto size) — never one each: the second
/// of two 64 GiB engines gets what the first left. A lone engine gets exactly what it asked.
pub(crate) fn host_tier_grant(requested: u64) -> HostTierGrant {
    HOST_TIER_BUDGET.fetch_max(requested, Ordering::AcqRel);
    let mut granted = HOST_TIER_GRANTED.load(Ordering::Acquire);
    loop {
        // Re-read every attempt: a larger request may have raised the budget meanwhile.
        let budget = HOST_TIER_BUDGET.load(Ordering::Acquire);
        let give = requested.min(budget.saturating_sub(granted));
        match HOST_TIER_GRANTED.compare_exchange_weak(
            granted,
            granted + give,
            Ordering::AcqRel,
            Ordering::Acquire,
        ) {
            Ok(_) => return HostTierGrant(give),
            Err(now) => granted = now,
        }
    }
}

#[cfg(test)]
#[test]
fn co_served_engines_share_one_host_tier_budget() {
    const G: u64 = 1 << 30;
    let first = host_tier_grant(64 * G);
    assert_eq!(first.bytes(), 64 * G, "a lone engine gets what it asked");
    let second = host_tier_grant(64 * G);
    assert_eq!(second.bytes(), 0, "never two 64 GiB tiers in one process");
    drop(first);
    let third = host_tier_grant(16 * G);
    assert_eq!(third.bytes(), 16 * G);
    let mut fourth = host_tier_grant(64 * G);
    assert_eq!(
        fourth.bytes(),
        48 * G,
        "what the others left of the largest request"
    );
    drop((second, third));
    fourth.shrink_to(8 * G);
    let fifth = host_tier_grant(64 * G);
    assert_eq!(
        fifth.bytes(),
        56 * G,
        "a shrunk grant returns what it will not pin"
    );
    drop((fourth, fifth));
    assert_eq!(HOST_TIER_GRANTED.load(Ordering::Acquire), 0);
}

pub(crate) fn host_tier_auto() -> Option<(u64, u64)> {
    let (avail, total) = host_mem_available()?;
    Some((host_tier_default(avail, total), host_reserve(total)))
}

/// The unconfigured tier: `MemAvailable` less the reserve, and at most a quarter of the host.
/// The tier never gives pages back, so filling the host to the reserve left a co-tenant
/// compile (22-38 GB per process) nothing and the OOM killer took the server; the 12B prefix
/// hit rate moved at most 0.2 pt between 64 GiB and 205 GiB on a 248 GiB host.
pub(crate) fn host_tier_default(avail: u64, total: u64) -> u64 {
    avail.saturating_sub(host_reserve(total)).min(total / 4)
}

pub(crate) fn host_reserve(total: u64) -> u64 {
    (total / 8).max(16 << 30)
}

/// A device buffer holding the snapshot at `host_ptr` (no lock held: `alloc_snapshot` takes it
/// to evict on OOM). The copy is complete on return ([`VmmOps::copy_htod`]).
fn restore_snapshot(s: &Shared, host_ptr: u64, bytes: u64) -> Result<u64> {
    let va = alloc_snapshot(s, bytes)?;
    if let Err(error) = s.ops.copy_htod(va, host_ptr, bytes) {
        s.ops.free(va);
        return Err(error);
    }
    Ok(va)
}

/// The `vmm-host-tier` thread: restores prefetched snapshots (host → device, `users` held
/// by the probe) and grows the tier one pinned chunk ahead of demand (a 1 GiB
/// `cuMemHostAlloc` is 100 ms-class), never on the engine thread.
fn host_tier_thread(s: &Shared) {
    let mut inner = s.inner.lock();
    loop {
        if s.host_stop.load(Ordering::Acquire) {
            return;
        }
        // Spawned before the tier is installed (`enable_host_tier`).
        let Some(tier) = inner.host.as_mut() else {
            s.host_cv.wait(&mut inner);
            continue;
        };
        if let Some(id) = tier.prefetch.pop_front() {
            let Some((slot, bytes)) = snap_ref(&inner, id).and_then(|snap| match snap.store {
                SnapStore::Restoring(slot) => Some((slot, snap.bytes)),
                _ => None,
            }) else {
                continue;
            };
            let host_ptr = inner.host.as_ref().unwrap().slots[slot as usize];
            drop(inner);
            let restored = restore_snapshot(s, host_ptr, bytes);
            inner = s.inner.lock();
            let tick = inner.snapshot_tick;
            let snap = snap_mut(&mut inner, id).expect("a restoring snapshot is held");
            match restored {
                Ok(va) => {
                    snap.store = SnapStore::Device(va);
                    snap.last_used = tick;
                    snap.users -= 1;
                    inner.host.as_mut().unwrap().release_slot(slot);
                    inner.stats.host_snapshots -= 1;
                    inner.stats.host_snapshot_bytes -= bytes;
                    inner.stats.snapshot_bytes += bytes;
                    inner.stats.cache_bytes += bytes;
                    inner.stats.snapshots_restored += 1;
                }
                Err(error) => {
                    tracing::warn!(error = %error, "vmm host tier: prefetch restore failed");
                    snap.store = SnapStore::Host(slot);
                    snap.users -= 1;
                }
            }
            s.host_cv.notify_all();
            continue;
        }
        let Some(bytes) = tier.wants_chunk() else {
            s.host_cv.wait(&mut inner);
            continue;
        };
        drop(inner);
        let chunk = s.ops.host_tier_alloc(bytes);
        inner = s.inner.lock();
        let Some(tier) = inner.host.as_mut() else {
            return;
        };
        match chunk {
            Ok(ptr) => {
                tier.add_chunk(ptr, bytes);
                let capacity = tier.slots.len() as u64 * tier.slot_bytes;
                inner.stats.host_capacity_bytes = capacity;
            }
            Err(error) => {
                tier.cap_slots = tier.slots.len() as u32;
                tracing::warn!(
                    error = %error,
                    capacity_mib = inner.stats.host_capacity_bytes >> 20,
                    "vmm host tier: pinned allocation failed, growth stopped"
                );
            }
        }
    }
}

/// Free the device buffers of spills whose copy retired, oldest first (one copy stream, in
/// order: the first unfinished fence ends the scan). A fence that cannot be queried is a
/// terminal failure: the entry is quarantined (neither buffer freed or reused), not left in
/// flight where it would block every later reap.
fn reap_spills(s: &Shared, inner: &mut Inner) {
    while let Some(&(id, _)) = inner.host.as_ref().and_then(|t| t.in_flight.front()) {
        let done = match snap_ref(inner, id).map(|snap| snap.store) {
            Some(SnapStore::Spilling { fence, .. }) => match s.ops.fence_done(fence) {
                Ok(done) => done,
                Err(error) => {
                    quarantine(s, inner, id, &error);
                    continue;
                }
            },
            // Removed, restored or un-spilled meanwhile: nothing to reap.
            _ => true,
        };
        if !done {
            return;
        }
        inner.host.as_mut().unwrap().in_flight.pop_front();
        complete_spill(s, inner, id);
    }
}

/// The spill's copy retired: free the device buffer, the snapshot is host-resident.
fn complete_spill(s: &Shared, inner: &mut Inner, id: u64) {
    let Some(snap) = snap_mut(inner, id) else {
        return;
    };
    let SnapStore::Spilling { va, slot, .. } = snap.store else {
        return;
    };
    snap.store = SnapStore::Host(slot);
    let bytes = snap.bytes;
    s.ops.free(va);
    inner.stats.snapshot_bytes -= bytes;
    inner.stats.cache_bytes -= bytes;
    inner.stats.host_snapshots += 1;
    inner.stats.host_snapshot_bytes += bytes;
}

/// Block on the oldest spill and free its device buffer: the caller needs bytes now. A failed
/// fence quarantines the entry instead (nothing freed) and the next one is tried.
/// [`VmmKv::spill_ahead_one`] on the shared state (the spill-ahead thread holds no `VmmKv`).
/// Drops `s.inner` while `hook.spill(handle)` runs its multi-block D2H DMA loop so the GPU tick
/// thread, dispatcher, and ingress never block behind spill-ahead copies.
fn spill_ahead_step(s: &Shared) -> bool {
    const MAX_HOST_EVICTIONS_PER_SPILL: usize = 8;
    let (hook, candidates) = {
        let inner = s.inner.lock();
        let Some(hook) = inner.block_store.clone() else {
            return false;
        };
        (hook, policy::spill_lru_candidates(&inner))
    };

    for id in candidates {
        // Reserve candidate under lock (`users += 1`, `BlockState::Spilling`) so neither eviction
        // nor concurrent attach races with the unlocked D2H DMA submission.
        let handle = {
            let mut inner = s.inner.lock();
            let Some(snap) = snap_mut(&mut inner, id) else {
                continue;
            };
            if snap.users != 0 {
                continue;
            }
            let SnapStore::Blocks {
                handle,
                state: BlockState::Device,
            } = snap.store
            else {
                continue;
            };
            snap.store = SnapStore::Blocks {
                handle,
                state: BlockState::Spilling,
            };
            snap.users += 1;
            handle
        };

        let mut outcome = hook.spill(handle);
        if outcome == SpillOutcome::HostFull {
            let now = std::time::Instant::now();
            for _ in 0..MAX_HOST_EVICTIONS_PER_SPILL {
                let evicted = {
                    let mut inner = s.inner.lock();
                    let id_protected = snap_ref(&inner, id).is_some_and(|x| x.shielded(now));
                    let id_cold = snap_ref(&inner, id).is_some_and(Snap::cold);
                    with_cause(
                        &mut inner,
                        None,
                        Some(Trigger::Ahead),
                        |inner| match host_lru(inner) {
                            Some(victim)
                                if snap_ref(inner, victim).is_some_and(|x| x.shielded(now))
                                    && !id_protected =>
                            {
                                false
                            }
                            Some(victim)
                                if id_cold && !snap_ref(inner, victim).is_some_and(Snap::cold) =>
                            {
                                false
                            }
                            Some(victim) => {
                                policy::evict_unit(s, inner, victim);
                                true
                            }
                            None => false,
                        },
                    )
                };
                if !evicted {
                    break;
                }
                outcome = hook.spill(handle);
                if outcome != SpillOutcome::HostFull {
                    break;
                }
            }
        }

        let spilled = outcome == SpillOutcome::Spilled;
        {
            let mut inner = s.inner.lock();
            let snap = snap_mut(&mut inner, id).expect("spilling snapshot is held");
            snap.users -= 1;
            if spilled {
                let bytes = snap.bytes;
                snap.store = SnapStore::Blocks {
                    handle,
                    state: BlockState::Host,
                };
                inner.stats.snapshot_bytes -= bytes;
                inner.stats.cache_bytes -= bytes;
                inner.stats.host_snapshots += 1;
                inner.stats.host_snapshot_bytes += bytes;
                inner.stats.snapshots_spilled += 1;
                if pfx_trace::on() {
                    let t = std::time::Instant::now();
                    pfx_trace::emit(pfx_trace::Event::Spill { t, id });
                }
            } else {
                snap.store = SnapStore::Blocks {
                    handle,
                    state: BlockState::Device,
                };
                if outcome == SpillOutcome::HostFull {
                    inner.stats.spill_fallbacks += 1;
                }
            }
        }
        s.host_cv.notify_all();
        if spilled {
            return true;
        }
        if outcome == SpillOutcome::HostFull {
            return false;
        }
    }
    false
}

fn finish_oldest_spill(s: &Shared, inner: &mut Inner) -> bool {
    while let Some((id, _)) = inner.host.as_mut().and_then(|t| t.in_flight.pop_front()) {
        let Some(SnapStore::Spilling { fence, .. }) = snap_ref(inner, id).map(|snap| snap.store)
        else {
            continue;
        };
        match s.ops.fence_wait(fence) {
            Ok(()) => {
                complete_spill(s, inner, id);
                return true;
            }
            Err(error) => quarantine(s, inner, id, &error),
        }
    }
    false
}

/// Queue the D2H copy of the device snapshot `id` into a free host slot. `false` = not spilled
/// (no tier, no free slot, too large, or the copy was refused): the caller frees it instead.
fn spill_snapshot(s: &Shared, inner: &mut Inner, id: u64) -> bool {
    let Some(&node) = inner.by_id.get(&id) else {
        return false;
    };
    let Inner {
        host, published, ..
    } = inner;
    let Some(tier) = host.as_mut() else {
        return false;
    };
    let Some(snap) = published
        .get_mut(&node)
        .and_then(|list| list.iter_mut().find(|snap| snap.id == id))
    else {
        return false;
    };
    let SnapStore::Device(va) = snap.store else {
        return false;
    };
    if snap.bytes > tier.slot_bytes || snap.quarantined {
        return false;
    }
    let Some(slot) = tier.free.pop() else {
        return false;
    };
    match s
        .ops
        .copy_dtoh_async(tier.slots[slot as usize], va, snap.bytes)
    {
        Ok(fence) => {
            snap.store = SnapStore::Spilling { va, slot, fence };
            tier.in_flight.push_back((snap.id, snap.bytes));
            if tier.wants_chunk().is_some() {
                s.host_cv.notify_all();
            }
            inner.stats.snapshots_spilled += 1;
            if pfx_trace::on() {
                let t = std::time::Instant::now();
                pfx_trace::emit(pfx_trace::Event::Spill { t, id });
            }
            true
        }
        Err(error) => {
            tier.release_slot(slot);
            tracing::warn!(error = %error, "vmm host tier: spill refused, freeing the snapshot");
            false
        }
    }
}

/// The host-resident snapshot to evict when the tier is full: the least recently used one
/// nobody holds or awaits.
fn host_lru(inner: &Inner) -> Option<u64> {
    let now = std::time::Instant::now();
    inner
        .published
        .values()
        .flatten()
        .filter(|snap| {
            snap.users == 0 && snap.store.on_host() && !snap_awaited(&inner.awaited, snap)
        })
        // A shielded boundary goes last here too.
        .min_by_key(|snap| (snap.shielded(now), snap.last_used))
        .map(|snap| snap.id)
}

/// Spill the device victim `id` instead of freeing it. At the in-flight cap the oldest spill
/// is finished instead (its device bytes come free now); a full tier first drops its LRU host
/// snapshot. `false` = not handled: evict as before.
fn spill_unit(s: &Shared, inner: &mut Inner, id: u64) -> bool {
    if let Some(SnapStore::Blocks { handle, state }) = snap_ref(inner, id).map(|x| x.store) {
        return state == BlockState::Device && spill_blocks(s, inner, id, handle);
    }
    let Some(tier) = inner.host.as_ref() else {
        return false;
    };
    let Some(snap) = snap_ref(inner, id) else {
        return false;
    };
    if !matches!(snap.store, SnapStore::Device(_)) || snap.quarantined {
        return false;
    }
    if snap.bytes > tier.slot_bytes {
        inner.stats.spill_fallbacks += 1;
        return false;
    }
    if tier.in_flight.len() >= SPILL_INFLIGHT {
        return finish_oldest_spill(s, inner);
    }
    if tier.free.is_empty() {
        let now = std::time::Instant::now();
        let protected = |id: u64| snap_ref(inner, id).is_some_and(|x| x.shielded(now));
        match host_lru(inner) {
            // An unprotected victim never displaces a session boundary inside its TTL: it is
            // freed instead (the caller's fallback).
            Some(victim) if protected(victim) && !protected(id) => {
                inner.stats.spill_fallbacks += 1;
                return false;
            }
            // Nor does a cold one (a first-sighting prompt end nobody attached yet) displace a
            // boundary that was used.
            Some(victim)
                if snap_ref(inner, id).is_some_and(Snap::cold)
                    && !snap_ref(inner, victim).is_some_and(Snap::cold) =>
            {
                inner.stats.spill_fallbacks += 1;
                return false;
            }
            Some(victim) => policy::evict_unit(s, inner, victim),
            None => {}
        }
    }
    if spill_snapshot(s, inner, id) {
        return true;
    }
    inner.stats.spill_fallbacks += 1;
    false
}

/// [`spill_unit`] for a block-store boundary: the store moves the blocks; a full store host
/// tier first gives up the pool's LRU host boundary (same protection rules as the pool's tier).
fn spill_blocks(s: &Shared, inner: &mut Inner, id: u64, handle: u64) -> bool {
    const MAX_HOST_EVICTIONS_PER_SPILL: usize = 8;
    let Some(hook) = inner.block_store.clone() else {
        return false;
    };
    let mut outcome = hook.spill(handle);
    if outcome == SpillOutcome::HostFull {
        let now = std::time::Instant::now();
        let id_protected = snap_ref(inner, id).is_some_and(|x| x.shielded(now));
        let id_cold = snap_ref(inner, id).is_some_and(Snap::cold);
        for _ in 0..MAX_HOST_EVICTIONS_PER_SPILL {
            match host_lru(inner) {
                Some(victim)
                    if snap_ref(inner, victim).is_some_and(|x| x.shielded(now))
                        && !id_protected =>
                {
                    break;
                }
                Some(victim) if id_cold && !snap_ref(inner, victim).is_some_and(Snap::cold) => {
                    break;
                }
                Some(victim) => {
                    policy::evict_unit(s, inner, victim);
                    outcome = hook.spill(handle);
                    if outcome != SpillOutcome::HostFull {
                        break;
                    }
                }
                None => break,
            }
        }
    }
    if outcome != SpillOutcome::Spilled {
        if outcome == SpillOutcome::HostFull {
            inner.stats.spill_fallbacks += 1;
        }
        return false;
    }
    let Some(snap) = snap_mut(inner, id) else {
        return false;
    };
    snap.store = SnapStore::Blocks {
        handle,
        state: BlockState::Host,
    };
    let bytes = snap.bytes;
    inner.stats.snapshot_bytes -= bytes;
    inner.stats.cache_bytes -= bytes;
    inner.stats.host_snapshots += 1;
    inner.stats.host_snapshot_bytes += bytes;
    inner.stats.snapshots_spilled += 1;
    if pfx_trace::on() {
        let t = std::time::Instant::now();
        pfx_trace::emit(pfx_trace::Event::Spill { t, id });
    }
    true
}

/// The published snapshot with this id.
fn snap_mut(inner: &mut Inner, id: u64) -> Option<&mut Snap> {
    let key = *inner.by_id.get(&id)?;
    inner
        .published
        .get_mut(&key)?
        .iter_mut()
        .find(|snap| snap.id == id)
}

fn snap_ref(inner: &Inner, id: u64) -> Option<&Snap> {
    let key = *inner.by_id.get(&id)?;
    inner.published.get(&key)?.iter().find(|snap| snap.id == id)
}

/// A waiter's reservation names this snapshot ([`VmmKv::inflight_prefix`]).
fn snap_awaited(awaited: &[Option<Await>], snap: &Snap) -> bool {
    awaited
        .iter()
        .flatten()
        .any(|a| a.rows == snap.rows && a.chain == snap.chain)
}

/// None of `list` is held (an attach, a prefetch), awaited, or mid-transfer.
fn snapshots_free(list: &[Snap], awaited: &[Option<Await>]) -> bool {
    list.iter().all(|snap| {
        snap.users == 0
            && !snap_awaited(awaited, snap)
            && matches!(
                snap.store,
                SnapStore::Device(_)
                    | SnapStore::Host(_)
                    | SnapStore::Blocks {
                        state: BlockState::Device | BlockState::Host,
                        ..
                    }
            )
    })
}

/// Every snapshot on radix node `key` may be freed with it ([`snapshots_free`]).
fn node_snapshots_free(inner: &Inner, key: (u32, u32)) -> bool {
    inner
        .published
        .get(&Some(key))
        .is_none_or(|list| snapshots_free(list, &inner.awaited))
}

/// Free every snapshot on radix node `key`, one at a time through [`remove_snapshot_id`], so
/// each unlinks from the boundary tree while the others are still indexed.
fn drop_node_snapshots(s: &Shared, inner: &mut Inner, key: (u32, u32)) {
    let ids: Vec<u64> = inner
        .published
        .get(&Some(key))
        .map(|list| list.iter().map(|snap| snap.id).collect())
        .unwrap_or_default();
    for id in ids {
        remove_snapshot_id(s, inner, id);
    }
}

/// Remove the snapshot with this id from `published` and free it.
fn remove_snapshot_id(s: &Shared, inner: &mut Inner, id: u64) -> bool {
    let Some(&node) = inner.by_id.get(&id) else {
        return false;
    };
    let Some(index) = inner
        .published
        .get(&node)
        .and_then(|list| list.iter().position(|snap| snap.id == id))
    else {
        return false;
    };
    remove_snapshot(s, inner, node, index);
    true
}

/// Fine-cache eviction ([`VmmKv::enable_fine_matching`]): the cheapest tier, no physical
/// block behind it, so `evict_one` tries this first. Driven entirely by `fine_cache`'s own
/// LRU (`PrefixCache::evict_lru` only picks a zero-ref LEAF, so a node a live attach is still
/// reading, or an ancestor of one, cannot be picked — the same guarantee the native path
/// leans on for `inner.cache`); this function only reacts to that choice by freeing the
/// backing [`Snap`] it names. `Snap::users` is unused here (always 0): the radix ref IS the
/// protection, held via `SlotSeq::fine_hashes`/`fine_held` until `release_snapshot_hold`.
fn evict_one_fine(s: &Shared, inner: &mut Inner) -> bool {
    let Some(cache) = inner.fine_cache.as_mut() else {
        return false;
    };
    let Some(key) = cache.evict_lru() else {
        return false;
    };
    if let Some(snapshots) = inner.fine_published.remove(&Some(key)) {
        for snap in snapshots {
            free_snapshot(s, inner, snap);
        }
        inner.stats.nodes_evicted += 1;
        return true;
    }
    // A radix node with no backing snapshot: already reclaimed some other way, or never
    // filled (should not happen by construction, but evicting the dangling node itself —
    // already done by `evict_lru` above — is enough to make progress either way).
    true
}

/// A zero-ref leaf block with no snapshot on it: attach needs a snapshot at or below the
/// matched depth, so no request can use it again. Frees its blocks.
fn evict_dead_leaf(s: &Shared, inner: &mut Inner) -> bool {
    let published = &inner.published;
    let Some(key) = inner
        .cache
        .evict_lru_where(|key| !published.contains_key(&Some(key)))
    else {
        return false;
    };
    cache_changed(s);
    if let Some(ids) = inner.node_blocks.remove(&key) {
        inner.stats.cache_blocks -= ids.len() as u64;
        inner.stats.cache_bytes -= ids.len() as u64 * s.block_bytes;
        for id in ids {
            deref_block(s, inner, id);
        }
    }
    inner.stats.nodes_evicted += 1;
    true
}

/// Fine chunks, then dead blocks, then the boundary tree's one LRU
/// ([`policy::evict_one_tree`]). `false` when pinned.
fn evict_one(s: &Shared, inner: &mut Inner, preserve_hot: bool) -> bool {
    cache_changed(s);
    if evict_one_fine(s, inner) {
        return true;
    }
    if evict_dead_leaf(s, inner) {
        return true;
    }
    policy::evict_one_tree(s, inner, preserve_hot)
}

fn remove_snapshot(s: &Shared, inner: &mut Inner, node: Option<(u32, u32)>, index: usize) {
    cache_changed(s);
    let snap = inner.published.get_mut(&node).unwrap().swap_remove(index);
    if inner.published[&node].is_empty() {
        inner.published.remove(&node);
    }
    free_snapshot(s, inner, snap);
}

/// Drop one reference; a handle that hits zero refs and misses the pool is
/// released on the background thread when deferred reclaim is on (a zero-ref
/// block is mapped nowhere, so the release can run at any later time), else
/// inline.
fn deref_block(s: &Shared, inner: &mut Inner, id: u32) {
    if let Some(h) = unref_block(s, inner, id) {
        match &inner.jobs {
            Some(tx) if tx.send(Job::Release(h)).is_ok() => inner.release_queued += s.block_bytes,
            _ => s.ops.release(h),
        }
    }
}

/// Drop one reference; at zero, park the handle in the reuse pool (under the
/// cap) or hand it back. A returned handle is the CALLER's to release — the
/// attach path batches its releases outside the `inner` lock.
fn unref_block(s: &Shared, inner: &mut Inner, id: u32) -> Option<u64> {
    let b = &mut inner.blocks[id as usize];
    b.refs -= 1;
    if b.refs != 0 {
        return None;
    }
    let handle = b.handle;
    let copy = b.copy.take();
    inner.stats.blocks_live -= 1;
    inner.free_ids.push(id);
    if let Some((track, slot)) = copy {
        *copy_slot(inner, track as usize, slot) = CopySlot::Spare(handle);
        inner.spares += 1;
        if inner.spares as usize > spare_cap(s, inner) {
            if let Some(tx) = &inner.jobs {
                let _ = tx.send(Job::DropSpare { track, slot });
            }
        }
        return None;
    }
    if inner.pooled.len() < s.pool_cap.load(Ordering::Relaxed) as usize {
        inner.pooled.push(handle);
        inner.stats.blocks_pooled += 1;
        None
    } else {
        Some(handle)
    }
}

/// Empty a window slot, returning the block id it held (live or stale).
fn take_slot(inner: &mut Inner, t: usize, slot: usize) -> Option<u32> {
    match std::mem::replace(&mut inner.tracks[t].slots[slot], Slot::Empty) {
        Slot::Empty => None,
        Slot::Live(id) => Some(id),
        Slot::Stale(id) => {
            inner.stats.blocks_stale -= 1;
            Some(id)
        }
    }
}

/// Unmap and dereference every block mapped in `seq`'s windows; returns the
/// number of unmaps issued.
fn release_window(s: &Shared, inner: &mut Inner, seq: usize) -> u32 {
    let mut unmapped = 0;
    for t in 0..inner.tracks.len() {
        for h in 0..s.geo.kvh_full {
            for k in 0..s.bph {
                let slot = slot_index(s, seq, h, k);
                if let Some(id) = take_slot(inner, t, slot) {
                    let va = slot_va(s, &inner.tracks[t], seq, h, k);
                    s.ops.unmap(va, s.block_bytes);
                    deref_block(s, inner, id);
                    unmapped += 1;
                }
            }
        }
    }
    inner.seq_blocks[seq] = 0;
    s.frontier[seq].store(0, Ordering::Release);
    unmapped
}

/// The deferred form of [`release_window`] ([`VmmKv::enable_deferred_reclaim`]).
///
/// On ROCr every `hsa_amd_vmem_unmap` is a KFD ioctl with a TLB flush —
/// hundreds of µs, serialized process-wide — so unmapping a 66k-token GLM
/// occupant's ~580 blocks per rank here cost ~1.9 s of engine-thread time at
/// TP8. Nothing about that work has to happen before the next occupant starts
/// EXCEPT block column 0: prefill writes row 0 at once, and an idle decode
/// row parks at `pos = 0`, so column 0 must be private and mapped now.
///
/// * column 0, private block (`refs == 1`): kept in place, no driver call —
///   the KV cache is append-only, the new sequence overwrites every row it
///   reads, so the stale bytes are unreachable (same argument as skipping the
///   KV memset);
/// * column 0, shared block (published into the prefix cache, or attached
///   from it): unmapped here — overwriting it would corrupt every sharer —
///   and `ensure_rows(seq, 1)` maps a fresh private block;
/// * columns ≥ 1: left mapped and marked `Slot::Stale`; the reclaimer thread
///   unmaps them column-major (lowest first, ahead of the new occupant's
///   frontier), `ensure_rows` reuses a private one in place or clears a
///   shared one inline if it gets there first, and `try_attach` drops them
///   with the rest of the window.
///
/// Budget: unchanged. A stale block is one the synchronous path would already
/// have unmapped; it holds no extra HBM (the cache keeps shared blocks either
/// way, private ones reach the pool/driver as soon as the reclaimer runs), and
/// the pool cap and cache cap apply as before. Returns the unmaps issued here.
fn retire_window(s: &Shared, inner: &mut Inner, seq: usize) -> u32 {
    let kvh = s.geo.kvh_full;
    let mut unmapped = 0;
    let mut column0_live = true;
    for t in 0..inner.tracks.len() {
        for h in 0..kvh {
            let slot = slot_index(s, seq, h, 0);
            match inner.tracks[t].slots[slot] {
                Slot::Live(id) | Slot::Stale(id) if inner.blocks[id as usize].refs == 1 => {
                    if inner.tracks[t].slots[slot] != Slot::Live(id) {
                        inner.stats.blocks_stale -= 1;
                        inner.tracks[t].slots[slot] = Slot::Live(id);
                    }
                    inner.stats.blocks_kept += 1;
                }
                Slot::Live(_) | Slot::Stale(_) => {
                    let id = take_slot(inner, t, slot).unwrap();
                    s.ops
                        .unmap(slot_va(s, &inner.tracks[t], seq, h, 0), s.block_bytes);
                    deref_block(s, inner, id);
                    unmapped += 1;
                    column0_live = false;
                }
                Slot::Empty => column0_live = false,
            }
        }
    }
    let mut stale = 0u64;
    for t in 0..inner.tracks.len() {
        for h in 0..kvh {
            for k in 1..s.bph {
                let slot = slot_index(s, seq, h, k);
                if let Slot::Live(id) = inner.tracks[t].slots[slot] {
                    inner.tracks[t].slots[slot] = Slot::Stale(id);
                    stale += 1;
                }
            }
        }
    }
    inner.stats.blocks_stale += stale;
    let blocks = u32::from(column0_live && !inner.tracks.is_empty());
    inner.seq_blocks[seq] = blocks;
    s.frontier[seq].store(blocks * s.block_rows, Ordering::Release);
    if stale > 0 {
        if let Some(tx) = &inner.jobs {
            let _ = tx.send(Job::Retire(seq as u32));
        }
    }
    unmapped
}

fn copy_slot(inner: &mut Inner, track: usize, slot: u32) -> &mut CopySlot {
    &mut inner.tracks[track].copy[(slot / COPY_REGION) as usize].1[(slot % COPY_REGION) as usize]
}

/// Claim a copy slot on `track`: a mapped spare first (if `take_spare`), else an empty slot,
/// reserving a new region when every slot is taken. Returns `(slot, va, spare handle)`.
fn claim_copy_slot(
    s: &Shared,
    inner: &mut Inner,
    track: usize,
    take_spare: bool,
) -> Option<(u32, u64, Option<u64>)> {
    let Inner { tracks, spares, .. } = inner;
    let copy = &mut tracks[track].copy;
    let mut empty = None;
    for (r, (va, slots)) in copy.iter_mut().enumerate() {
        for (i, slot) in slots.iter_mut().enumerate() {
            match *slot {
                CopySlot::Spare(handle) if take_spare => {
                    *slot = CopySlot::Busy;
                    *spares -= 1;
                    let index = r as u32 * COPY_REGION + i as u32;
                    return Some((index, *va + i as u64 * s.block_bytes, Some(handle)));
                }
                CopySlot::Empty if empty.is_none() => empty = Some((r, i)),
                _ => {}
            }
        }
    }
    let (r, i) = match empty {
        Some(at) => at,
        None => {
            let va = s.ops.reserve(u64::from(COPY_REGION) * s.block_bytes).ok()?;
            copy.push((va, vec![CopySlot::Empty; COPY_REGION as usize]));
            (copy.len() - 1, 0)
        }
    };
    copy[r].1[i] = CopySlot::Busy;
    Some((
        r as u32 * COPY_REGION + i as u32,
        copy[r].0 + i as u64 * s.block_bytes,
        None,
    ))
}

/// [`Job::DropSpare`]: unmap and release one spare while the pool holds more than its spare cap.
/// The slot is `Busy` during the unmap, which runs with the pool lock released.
fn drop_spare(s: &Shared, track: usize, slot: u32) {
    let _turn = reclaim_turn();
    let (va, handle) = {
        let mut inner = s.inner.lock();
        let CopySlot::Spare(handle) = *copy_slot(&mut inner, track, slot) else {
            return;
        };
        if inner.spares as usize <= spare_cap(s, &inner) {
            return;
        }
        *copy_slot(&mut inner, track, slot) = CopySlot::Busy;
        inner.spares -= 1;
        inner.stats.spares_dropped += 1;
        let base = inner.tracks[track].copy[(slot / COPY_REGION) as usize].0;
        (base + u64::from(slot % COPY_REGION) * s.block_bytes, handle)
    };
    s.ops.unmap(va, s.block_bytes);
    s.ops.release(handle);
    *copy_slot(&mut s.inner.lock(), track, slot) = CopySlot::Empty;
}

fn spares_on(track: &Track) -> u32 {
    let slots = track.copy.iter().flat_map(|(_, slots)| slots);
    slots
        .filter(|slot| matches!(slot, CopySlot::Spare(_)))
        .count() as u32
}

/// [`Job::Refill`]: map spares until every track holds [`spare_target`], so a copy-out lands in a
/// mapped block and a request's finish issues no map. Pooled handles first, else a create. With a
/// full cache the evicted copies already refill the target and this maps nothing. Every driver
/// call yields to engine sections.
fn refill_spares(s: &Shared) {
    let bb = s.block_bytes;
    loop {
        let (track, slot, dst, pooled) = {
            let mut guard = s.inner.lock();
            let inner = &mut *guard;
            let target = spare_target(s, inner);
            let Some(track) = inner.tracks.iter().position(|t| spares_on(t) < target) else {
                return;
            };
            let pooled = inner.pooled.pop();
            if pooled.is_some() {
                inner.stats.blocks_pooled -= 1;
            }
            let Some((slot, dst, _)) = claim_copy_slot(s, inner, track, false) else {
                if let Some(handle) = pooled {
                    inner.pooled.push(handle);
                    inner.stats.blocks_pooled += 1;
                }
                return;
            };
            (track, slot, dst, pooled)
        };
        let _turn = reclaim_turn();
        let (handle, created) = match pooled {
            Some(handle) => (handle, false),
            None => match s.ops.create(bb) {
                Ok(handle) => (handle, true),
                Err(_) => {
                    *copy_slot(&mut s.inner.lock(), track, slot) = CopySlot::Empty;
                    return;
                }
            },
        };
        let mapped = s.ops.map(dst, bb, handle).is_ok();
        let ok = mapped && s.ops.set_access(dst, bb).is_ok();
        if mapped && !ok {
            s.ops.unmap(dst, bb);
        }
        let mut inner = s.inner.lock();
        if created {
            inner.stats.blocks_created += 1;
        }
        if !ok {
            *copy_slot(&mut inner, track, slot) = CopySlot::Empty;
            drop(inner);
            s.ops.release(handle);
            return;
        }
        *copy_slot(&mut inner, track, slot) = CopySlot::Spare(handle);
        inner.spares += 1;
    }
}

/// [`Job::CopyOut`]. A row-0 block held by exactly `seq`'s window and one radix node gets a copy
/// that takes over the node's reference, so the next occupant's [`retire_window`] keeps the block
/// in place instead of unmapping it inline. No unmap on any path: a copy stays mapped at its copy
/// slot for its whole life, and when the cache drops it the slot keeps it mapped as a spare that
/// the next copy-out copies into without a driver call (a serialized KFD unmap is ~120 µs, and
/// 78 of them per rank per request starved the copies they were cleaning up after). The window
/// mapping is never touched, so a parked decode row reading it is unaffected. Each copy chunk
/// re-checks `generation` and sets `copy_reading` under the pool lock, then copies with the lock
/// released: a `begin_seq` bumps the generation under that lock (stopping the next chunk) and waits
/// out the chunk in flight before its inline swap can unmap the source or row 0 is written, while
/// publish, `ensure_rows` and map-ahead on this pool never wait on a copy (holding the lock through
/// the copies cost C16 prefill ticks ~49 ms of deferred publish, slotclear-t4-arms3). The copies are not behind the process-wide reclaim gate: they parallelize across
/// devices (8 devices x 78 blocks: 11.15 ms serial, 2.13 ms one thread per device) where the
/// driver's vmem calls do not, and holding the gate made the ranks' copies and maps queue on
/// each other past the next admission. A block commits only if the
/// generation, the slot, its refcount and the node entry are all unchanged; an uncommitted copy
/// target stays mapped as a spare.
fn copy_out(s: &Shared, seq: usize, generation: u64) {
    struct Entry {
        track: usize,
        head: u32,
        node: (u32, u32),
        index: usize,
        old: u32,
        slot: u32,
        handle: Option<u64>,
        mapped: bool,
        pooled: bool,
        created: bool,
        src: u64,
        dst: u64,
    }
    let kvh = s.geo.kvh_full;
    let bb = s.block_bytes;
    let t0 = std::time::Instant::now();
    let mut entries = Vec::new();
    {
        let mut guard = s.inner.lock();
        let inner = &mut *guard;
        if s.generation[seq].load(Ordering::Acquire) == generation {
            let mut want: FxHashMap<u32, (usize, u32)> = FxHashMap::default();
            for (t, track) in inner.tracks.iter().enumerate() {
                for h in 0..kvh {
                    if let Slot::Live(id) = track.slots[slot_index(s, seq, h, 0)] {
                        if inner.blocks[id as usize].refs == 2 {
                            want.insert(id, (t, h));
                        }
                    }
                }
            }
            let mut found = Vec::new();
            if !want.is_empty() {
                for (&node, ids) in &inner.node_blocks {
                    for (index, id) in ids.iter().enumerate() {
                        if let Some(&(track, head)) = want.get(id) {
                            found.push((track, head, node, index, *id));
                        }
                    }
                }
            }
            for (track, head, node, index, old) in found {
                let Some((slot, dst, spare)) = claim_copy_slot(s, inner, track, true) else {
                    continue;
                };
                let src = slot_va(s, &inner.tracks[track], seq, head, 0);
                let (handle, pooled) = match spare {
                    Some(handle) => (Some(handle), false),
                    None => match inner.pooled.pop() {
                        Some(handle) => {
                            inner.stats.blocks_pooled -= 1;
                            (Some(handle), true)
                        }
                        None => (None, false),
                    },
                };
                entries.push(Entry {
                    track,
                    head,
                    node,
                    index,
                    old,
                    slot,
                    handle,
                    mapped: spare.is_some(),
                    pooled,
                    created: false,
                    src,
                    dst,
                });
            }
        }
        if entries.is_empty() {
            inner.copying[seq] = false;
            s.copy_cv.notify_all();
            return;
        }
    }

    let mut ok = true;
    let mut maps = 0u32;
    for e in entries.iter_mut().filter(|e| !e.mapped) {
        let _turn = reclaim_turn();
        let handle = match e.handle {
            Some(handle) => handle,
            None => match s.ops.create(bb) {
                Ok(handle) => {
                    e.handle = Some(handle);
                    e.created = true;
                    handle
                }
                Err(_) => {
                    ok = false;
                    break;
                }
            },
        };
        if s.ops.map(e.dst, bb, handle).is_err() {
            ok = false;
            break;
        }
        if s.ops.set_access(e.dst, bb).is_err() {
            s.ops.unmap(e.dst, bb);
            ok = false;
            break;
        }
        e.mapped = true;
        maps += 1;
    }
    let t1 = std::time::Instant::now();
    if ok {
        for chunk in entries.chunks(8) {
            let pairs: Vec<_> = chunk.iter().map(|e| (e.dst, e.src, bb)).collect();
            {
                let mut inner = s.inner.lock();
                if s.generation[seq].load(Ordering::Acquire) != generation {
                    ok = false;
                    break;
                }
                inner.copy_reading[seq] = true;
            }
            ok = s.ops.copy_dtod_batch(&pairs).is_ok();
            s.inner.lock().copy_reading[seq] = false;
            s.copy_cv.notify_all();
            if !ok {
                break;
            }
        }
    }

    let t2 = std::time::Instant::now();
    let mut committed = 0u64;
    let mut release = Vec::new();
    let mut spare_state = (0u32, 0u64);
    {
        let mut guard = s.inner.lock();
        let inner = &mut *guard;
        let current = ok && s.generation[seq].load(Ordering::Acquire) == generation;
        let cap = s.pool_cap.load(Ordering::Relaxed) as usize;
        for e in &entries {
            if e.created {
                inner.stats.blocks_created += 1;
            }
            let Some(handle) = e.handle else {
                *copy_slot(inner, e.track, e.slot) = CopySlot::Empty;
                continue;
            };
            if current
                && e.mapped
                && inner.tracks[e.track].slots[slot_index(s, seq, e.head, 0)] == Slot::Live(e.old)
                && inner.blocks[e.old as usize].refs == 2
                && inner
                    .node_blocks
                    .get(&e.node)
                    .and_then(|ids| ids.get(e.index))
                    == Some(&e.old)
            {
                let copy = Some((e.track as u32, e.slot));
                let id = install_block(
                    inner,
                    Block {
                        handle,
                        refs: 1,
                        copy,
                    },
                );
                *copy_slot(inner, e.track, e.slot) = CopySlot::Held(id);
                inner.node_blocks.get_mut(&e.node).unwrap()[e.index] = id;
                inner.blocks[e.old as usize].refs -= 1;
                inner.stats.blocks_live += 1;
                inner.stats.blocks_copied_out += 1;
                if e.pooled {
                    inner.stats.blocks_reused += 1;
                }
                committed += 1;
            } else if e.mapped {
                *copy_slot(inner, e.track, e.slot) = CopySlot::Spare(handle);
                inner.spares += 1;
            } else {
                *copy_slot(inner, e.track, e.slot) = CopySlot::Empty;
                if inner.pooled.len() < cap {
                    inner.pooled.push(handle);
                    inner.stats.blocks_pooled += 1;
                } else {
                    release.push(handle);
                }
            }
        }
        let mut excess = (inner.spares as usize).saturating_sub(spare_cap(s, inner));
        if let Some(tx) = inner.jobs.as_ref().filter(|_| excess > 0) {
            'excess: for (t, track) in inner.tracks.iter().enumerate() {
                for (r, (_, slots)) in track.copy.iter().enumerate() {
                    for (i, slot) in slots.iter().enumerate() {
                        if excess == 0 {
                            break 'excess;
                        }
                        if matches!(slot, CopySlot::Spare(_)) {
                            let slot = r as u32 * COPY_REGION + i as u32;
                            let _ = tx.send(Job::DropSpare {
                                track: t as u32,
                                slot,
                            });
                            excess -= 1;
                        }
                    }
                }
            }
        }
        inner.copying[seq] = false;
        s.copy_cv.notify_all();
        if let Some(tx) = &inner.jobs {
            let _ = tx.send(Job::Refill);
        }
        spare_state = (inner.spares, inner.stats.spares_dropped);
    }
    for handle in release {
        let _turn = reclaim_turn();
        s.ops.release(handle);
    }
    tracing::debug!(
        seq,
        planned = entries.len(),
        committed,
        maps,
        spares = spare_state.0,
        spares_dropped = spare_state.1,
        map_us = (t1 - t0).as_micros() as u64,
        copy_us = (t2 - t1).as_micros() as u64,
        "vmm copy_out"
    );
}

/// Reclaimer half of [`retire_window`]: unmap and dereference `seq`'s stale
/// slots one block per lock hold, lowest column first. The unmap runs UNDER
/// the pool lock so a slot is atomically either mapped-and-stale or empty —
/// no in-flight state for `ensure_rows`/`try_attach` to wait on. The engine
/// thread's lock-free `frontier` fast path is unaffected; a caller that does
/// take the lock waits for at most one unmap. Idempotent: a repeated retire
/// of the same sequence finds nothing left.
fn reclaim_stale(s: &Shared, seq: usize) {
    let kvh = s.geo.kvh_full;
    loop {
        let _turn = reclaim_turn();
        let mut inner = s.inner.lock();
        let mut next = None;
        // Private blocks may stay for the next occupant while the reserve fits the pool cap.
        let keep_private = inner.stale_reserve
            && inner.stats.blocks_stale as usize + inner.pooled.len() + inner.spares as usize
                <= s.pool_cap.load(Ordering::Relaxed) as usize;
        'scan: for k in 1..s.bph {
            for t in 0..inner.tracks.len() {
                for h in 0..kvh {
                    let slot = slot_index(s, seq, h, k);
                    if let Slot::Stale(id) = inner.tracks[t].slots[slot] {
                        if keep_private && inner.blocks[id as usize].refs == 1 {
                            continue;
                        }
                        next = Some((t, h, k, slot, id));
                        break 'scan;
                    }
                }
            }
        }
        let Some((t, h, k, slot, id)) = next else {
            return;
        };
        s.ops
            .unmap(slot_va(s, &inner.tracks[t], seq, h, k), s.block_bytes);
        inner.tracks[t].slots[slot] = Slot::Empty;
        inner.stats.blocks_stale -= 1;
        inner.stats.blocks_reclaimed += 1;
        let handle = unref_block(s, &mut inner, id);
        drop(inner);
        if let Some(h) = handle {
            s.ops.release(h);
        }
    }
}

/// `PLOW_SLAB_KEEP=1` keeps a dropped [`VmmSlab`]'s PHYSICAL chunks in the
/// backend pool ([`VmmOps::pool_put`]) instead of releasing them, so the next
/// load re-maps them (µs-class) instead of re-paying the driver's serial
/// ~13 GiB/s page commit — a same-box model reload or S1 switch drops from
/// ~1.9 s to ~0.4 s.
///
/// **Off by default outside multi-model serving:** pooled chunks hold VRAM
/// between loads, and only `serve::manager`'s planner credits the pool
/// ([`VmmOps::pool_bytes`] in its fit check, [`VmmOps::pool_trim`] before a
/// load). The manager flips the process default on when it manages more than
/// one model ([`set_slab_keep_default`]); everything else — single-model
/// serves, the lifecycle tests' return-to-baseline assert — keeps the
/// release-on-drop behavior. `PLOW_SLAB_KEEP=1`/`0` or `--rt-slab-keep`
/// force-overrides either way.
fn slab_keep_enabled() -> bool {
    crate::config::RuntimeConfig::get()
        .slab_keep_override()
        .unwrap_or_else(|| SLAB_KEEP_DEFAULT.load(Ordering::Relaxed))
}

static SLAB_KEEP_DEFAULT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Set the process-wide default for keeping dropped slabs' physical chunks
/// (see [`slab_keep_enabled`]). Called by the serve manager when its planner
/// is pool-aware; `PLOW_SLAB_KEEP` still overrides.
pub fn set_slab_keep_default(on: bool) {
    SLAB_KEEP_DEFAULT.store(on, Ordering::Relaxed);
}

/// `--kv-pool-mib` / `PLOW_KV_POOL_MIB` — cap (MiB) for the KV physical-block
/// reuse pool the engines hand to [`VmmKv::enable_block_pool`]. Default 512;
/// 0 disables pooling entirely (every zero-ref block released, pre-creator
/// not spawned).
pub fn kv_pool_cap() -> u64 {
    crate::config::RuntimeConfig::get().kv_pool_mib() << 20
}

/// Physical-commit chunk for [`VmmSlab`]-backed weight slabs. The CUDA driver
/// commits at ~13 GiB/s (`perf-data/coldstart-plow-vs-vllm-gh200.md` §4b) so
/// this is ~20 ms per chunk — small enough that the first carve's wait is
/// invisible, large enough that a 60 GiB slab is a few hundred driver calls,
/// not tens of thousands of granules.
pub const WEIGHT_SLAB_CHUNK: u64 = 256 << 20;

/// Where a loader's non-VMM-prefix tensors' storage comes from. Shared by the
/// CUDA and AMD engines (see each engine's `_weight_slab` field for its
/// measurements and default): the fallback chain is Vmm → Flat → PerTensor,
/// each arm strictly less demanding on the driver than the one before.
pub enum WeightSlab {
    /// One VA reservation (µs) whose pages a background mapper commits
    /// front-to-back, overlapped with the upload — the upfront page-commit
    /// stall is off the critical path entirely.
    Vmm(VmmSlab),
    /// One flat device allocation, paying the driver's full upfront commit.
    Flat(crate::device::DeviceMem),
    /// Per-tensor allocation (`PLOW_WEIGHT_SLAB=0`, or the flat allocation
    /// was refused — a fragmented card can satisfy many small blocks and not
    /// one big one).
    PerTensor,
}

impl WeightSlab {
    pub fn hibernate(&self) -> Result<u64> {
        match self {
            Self::Vmm(slab) => slab.hibernate(),
            Self::Flat(_) | Self::PerTensor => Ok(0),
        }
    }

    pub fn awaken(&self, chunk_hint: u64) -> Result<()> {
        match self {
            Self::Vmm(slab) => slab.awaken(chunk_hint),
            Self::Flat(_) | Self::PerTensor => Ok(()),
        }
    }

    pub fn is_hibernated(&self) -> bool {
        match self {
            Self::Vmm(slab) => slab.is_hibernated(),
            Self::Flat(_) | Self::PerTensor => false,
        }
    }

    pub fn len(&self) -> u64 {
        match self {
            Self::Vmm(slab) => slab.len(),
            Self::Flat(mem) => mem.len,
            Self::PerTensor => 0,
        }
    }

    pub fn base(&self) -> u64 {
        match self {
            Self::Vmm(slab) => slab.base(),
            Self::Flat(mem) => mem.base,
            Self::PerTensor => 0,
        }
    }

    pub fn contains(&self, va: u64) -> bool {
        let b = self.base();
        let l = self.len();
        l > 0 && va >= b && va < b + l
    }
}

/// A lazily-committed linear device slab: one VA reservation (µs — probe [6])
/// whose physical backing a background thread creates and maps front-to-back,
/// so a consumer writing the slab in address order overlaps the driver's page
/// commit instead of paying it as one upfront `cuMemAlloc` stall.
///
/// Built for the weight loader: on GH200 the driver commits at ~13 GiB/s
/// (`perf-data/coldstart-plow-vs-vllm-gh200.md` §4b) while the upload feeds
/// the slab at ~6 GiB/s, so the mapper stays ahead of the writes after the
/// first chunk and [`Self::wait_mapped`] almost never blocks.
///
/// The consumer contract is [`Self::wait_mapped`] before touching any range —
/// VMM has no demand paging; an access below the watermark on an unmapped
/// page is fatal, not slow. Teardown on Drop: join the mapper, unmap and
/// release every chunk, free the reservation.
pub struct VmmSlab {
    ops: Arc<dyn VmmOps>,
    va: u64,
    /// Caller-visible slab size (what may be carved).
    bytes: u64,
    /// VA reservation span (`bytes` rounded up to the granularity).
    reserved: u64,
    shared: Arc<SlabShared>,
    join: Mutex<Option<std::thread::JoinHandle<()>>>,
}

struct SlabShared {
    m: Mutex<SlabState>,
    cv: parking_lot::Condvar,
}

#[derive(Default)]
struct SlabState {
    /// Bytes from the base that are mapped AND access-granted.
    mapped: u64,
    /// Physical handles in map order (`(handle, bytes)`), for teardown.
    handles: Vec<(u64, u64)>,
    /// First commit error; the mapper stops on it and waiters return it.
    err: Option<String>,
    /// Drop asked the mapper to quit early.
    stop: bool,
    /// Slab is currently in warm hibernation (physical memory unmapped & released, VA intact).
    hibernated: bool,
}

impl VmmSlab {
    fn spawn_mapper(
        ops: Arc<dyn VmmOps>,
        shared: Arc<SlabShared>,
        va: u64,
        reserved: u64,
        chunk: u64,
    ) -> Result<std::thread::JoinHandle<()>> {
        let mut pooled = ops.pool_take();
        let (t_ops, t_shared) = (Arc::clone(&ops), Arc::clone(&shared));
        std::thread::Builder::new()
            .name("wslab-map".into())
            .spawn(crate::config::inherit(move || {
                let mut off = 0u64;
                while off < reserved {
                    if t_shared.m.lock().stop {
                        break;
                    }
                    let n = chunk.min(reserved - off);
                    let reuse = pooled
                        .iter()
                        .position(|&(_, b)| b == n)
                        .map(|i| pooled.swap_remove(i).0);
                    let r = match reuse {
                        Some(h) => Ok(h),
                        None => t_ops.create(n),
                    }
                    .and_then(|h| {
                        t_ops
                            .map(va + off, n, h)
                            .and_then(|()| t_ops.set_access(va + off, n))
                            .inspect_err(|_| {
                                t_ops.unmap(va + off, n);
                                t_ops.release(h);
                            })
                            .map(|()| h)
                    });
                    let mut st = t_shared.m.lock();
                    match r {
                        Ok(h) => {
                            st.handles.push((h, n));
                            off += n;
                            st.mapped = off;
                        }
                        Err(e) => {
                            st.err = Some(e.to_string());
                            t_shared.cv.notify_all();
                            break;
                        }
                    }
                    t_shared.cv.notify_all();
                }
                if !pooled.is_empty() {
                    t_ops.pool_put(pooled);
                }
            }))
            .map_err(|e| RuntimeError::Device(format!("vmm slab mapper thread: {e}")))
    }

    /// Reserve `bytes` of VA and start committing physical chunks of
    /// `chunk_hint` (rounded to the granularity) from the base upward.
    pub fn new(ops: Arc<dyn VmmOps>, bytes: u64, chunk_hint: u64) -> Result<Self> {
        let gran = ops.granularity()?;
        let reserved = bytes.div_ceil(gran) * gran;
        let chunk = chunk_hint.max(gran).div_ceil(gran) * gran;
        let va = ops.reserve(reserved)?;
        let shared = Arc::new(SlabShared {
            m: Mutex::new(SlabState::default()),
            cv: parking_lot::Condvar::new(),
        });
        let join = Self::spawn_mapper(Arc::clone(&ops), Arc::clone(&shared), va, reserved, chunk)?;
        Ok(VmmSlab {
            ops,
            va,
            bytes,
            reserved,
            shared,
            join: Mutex::new(Some(join)),
        })
    }

    /// Base device address of the slab.
    pub fn base(&self) -> u64 {
        self.va
    }

    /// Caller-visible slab length in bytes.
    pub fn len(&self) -> u64 {
        self.bytes
    }

    pub fn is_empty(&self) -> bool {
        self.bytes == 0
    }

    pub fn view(&self, offset: u64, bytes: u64) -> Result<crate::device::DeviceMem> {
        let end = offset
            .checked_add(bytes)
            .filter(|end| *end <= self.bytes)
            .ok_or_else(|| RuntimeError::Rejected("VMM slab view out of bounds".into()))?;
        let va = self
            .va
            .checked_add(offset)
            .ok_or_else(|| RuntimeError::Rejected("VMM slab view address overflow".into()))?;
        self.wait_mapped(end)?;
        Ok(crate::device::DeviceMem::mapped_view(
            va,
            bytes,
            self.ops.allocation_provenance(va, bytes),
        ))
    }

    /// Block until `[base, base+upto)` is mapped and device-accessible.
    /// Propagates the mapper's commit error (OOM mid-slab is fatal to the
    /// load — views were already carved, there is nothing to fall back to).
    pub fn wait_mapped(&self, upto: u64) -> Result<()> {
        debug_assert!(upto <= self.bytes, "wait past the slab end");
        let mut st = self.shared.m.lock();
        loop {
            if st.mapped >= upto {
                return Ok(());
            }
            if let Some(e) = &st.err {
                return Err(RuntimeError::Device(format!("vmm slab commit: {e}")));
            }
            self.shared.cv.wait(&mut st);
        }
    }

    /// Unmap and release all physical chunk allocations while keeping the VA reservation intact.
    /// Returns the number of physical device bytes freed.
    pub fn hibernate(&self) -> Result<u64> {
        self.shared.m.lock().stop = true;
        if let Some(j) = self.join.lock().take() {
            let _ = j.join();
        }
        let mut st = self.shared.m.lock();
        if st.hibernated {
            return Ok(0);
        }
        let mut off = 0u64;
        let mut freed_bytes = 0u64;
        for &(_, n) in &st.handles {
            self.ops.unmap(self.va + off, n);
            off += n;
            freed_bytes += n;
        }
        let handles = std::mem::take(&mut st.handles);
        for (h, _) in handles {
            self.ops.release(h);
        }
        st.mapped = 0;
        st.err = None;
        st.hibernated = true;
        st.stop = false;
        Ok(freed_bytes)
    }

    /// Re-commit physical backing chunks into the existing reserved VA space.
    pub fn awaken(&self, chunk_hint: u64) -> Result<()> {
        let mut st = self.shared.m.lock();
        if !st.hibernated {
            return Ok(());
        }
        st.hibernated = false;
        st.stop = false;
        st.err = None;
        st.mapped = 0;
        st.handles.clear();
        drop(st);

        let gran = self.ops.granularity()?;
        let chunk = chunk_hint.max(gran).div_ceil(gran) * gran;
        let join = Self::spawn_mapper(
            Arc::clone(&self.ops),
            Arc::clone(&self.shared),
            self.va,
            self.reserved,
            chunk,
        )?;
        *self.join.lock() = Some(join);
        Ok(())
    }

    /// Whether this slab is currently hibernated (physical backing unmapped).
    pub fn is_hibernated(&self) -> bool {
        self.shared.m.lock().hibernated
    }
}

impl Drop for VmmSlab {
    fn drop(&mut self) {
        self.shared.m.lock().stop = true;
        if let Some(j) = self.join.lock().take() {
            let _ = j.join();
        }
        let mut st = self.shared.m.lock();
        let mut off = 0u64;
        for &(_, n) in &st.handles {
            self.ops.unmap(self.va + off, n);
            off += n;
        }
        let handles = std::mem::take(&mut st.handles);
        if slab_keep_enabled() {
            // PLOW_SLAB_KEEP=1: hand the physical chunks to the backend pool
            // so the next load re-maps instead of re-committing. This holds
            // VRAM between loads BY DESIGN — the planner does not credit it,
            // so it is opt-in (see `slab_keep_enabled`).
            self.ops.pool_put(handles);
        } else {
            for (h, _) in handles {
                self.ops.release(h);
            }
        }
        self.ops.address_free(self.va, self.reserved);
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
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicI64, AtomicU64};

    #[test]
    fn host_tier_default_respects_cap_and_reserve() {
        const GIB: u64 = 1 << 30;
        // 248 GiB host, idle: a quarter, not everything above the 31 GiB reserve.
        assert_eq!(host_tier_default(240 * GIB, 248 * GIB), 62 * GIB);
        // Busy host: the reserve still binds below the quarter.
        assert_eq!(host_tier_default(60 * GIB, 248 * GIB), 29 * GIB);
        // Small host: the 16 GiB reserve floor.
        assert_eq!(host_tier_default(30 * GIB, 32 * GIB), 8 * GIB);
        assert_eq!(host_tier_default(20 * GIB, 32 * GIB), 4 * GIB);
        assert_eq!(host_tier_default(10 * GIB, 32 * GIB), 0);
    }

    fn live_blob() -> crate::asset::devblob::DevBlob {
        use crate::asset::devblob::{DevBlob, DevProg, DevTensor};
        use packet::dev::{DevInst64, DevOp, TENSOR_NONE16};
        let program = |rows, prefill| {
            let mut insts = Vec::new();
            for id in [1, 2] {
                let mut writer = DevInst64 {
                    op: DevOp::HeadNormRope as u16,
                    t: [TENSOR_NONE16; 8],
                    ..Default::default()
                };
                writer.t[0] = id;
                writer.t[5] = 0;
                writer.i = [rows, 1, 256, 0, 0, 0, if prefill { 0 } else { rows }, 0];
                writer.fj = [0, 1024, u32::MAX];
                insts.push(writer);
            }
            let mut reader = DevInst64 {
                op: if prefill {
                    DevOp::FlashPrefill
                } else {
                    DevOp::FlashDecode
                } as u16,
                t: [TENSOR_NONE16; 8],
                ..Default::default()
            };
            reader.t[3] = 1;
            reader.t[4] = 2;
            if !prefill {
                reader.t[5] = 3;
            }
            reader.i = if prefill {
                [rows, rows, 8, 1, 0, 0, 256, 1]
            } else {
                [rows, 8, 1, 1024, 0, 33, 256, u32::MAX]
            };
            if prefill {
                reader.fj = [0, 1024, u32::MAX];
            }
            insts.push(reader);
            DevProg {
                t: rows,
                role: packet::devbuild::ProgramRole::PrefillBucket { rows },
                n_counter: 0,
                insts,
                stream: Vec::new(),
                stream_ofs: Vec::new(),
                stream_len: Vec::new(),
                waits: Vec::new(),
                succs: Vec::new(),
                gq_stream: Vec::new(),
                gq_seg_ofs: Vec::new(),
                l2_domains: 0,
            }
        };
        let mut blob = DevBlob {
            n_cu: 1,
            flags: 0,
            target: 0,
            tensors: vec![
                DevTensor {
                    name: "in.pos".into(),
                    bytes: 4096,
                    init: None,
                },
                DevTensor {
                    name: "cache.key".into(),
                    bytes: 4 * 1024 * 256 * 2,
                    init: None,
                },
                DevTensor {
                    name: "cache.value".into(),
                    bytes: 4 * 1024 * 256 * 2,
                    init: None,
                },
                DevTensor {
                    name: "in.kvlen".into(),
                    bytes: 16,
                    init: None,
                },
            ],
            init: Vec::new(),
            kvrow: Vec::new(),
            progs: vec![program(128, true), program(1, false), program(4, false)],
            sections: Vec::new(),
            gen: Vec::new(),
            tp: None,
            parent: None,
        };
        blob.stamp_roles();
        blob
    }

    #[test]
    fn declared_geometry_matches_legacy_and_rejects_stale_accesses() {
        let mut blob = live_blob();
        let m = blob.with_packet_view(plow_asset::live_kv::emit).unwrap();
        let legacy = LiveKvLayout::from_blob(&blob).unwrap();
        let declared = LiveKvLayout::from_manifest(&blob, &m).unwrap();
        assert_eq!(legacy.full_tensors, declared.full_tensors);
        assert_eq!(legacy.cache_tensors, declared.cache_tensors);
        assert_eq!(legacy.geometry.batch, declared.geometry.batch);
        assert_eq!(legacy.geometry.max_ctx, declared.geometry.max_ctx);
        assert_eq!(legacy.geometry.kvh_full, declared.geometry.kvh_full);
        blob.progs[1].insts[0].fj[1] += 32;
        assert!(blob.with_packet_view(|p| m.validate(p)).is_err());
        let mut bad = m.clone();
        bad.programs[1] =
            blob.with_packet_view(|p| plow_asset::live_kv::program_digest(&p.programs[1]));
        assert!(blob.with_packet_view(|p| bad.validate(p)).is_err());
    }
    #[test]
    fn fp8_live_geometry_tracks_cache_bytes_and_scale_slots() {
        use crate::asset::devblob::DevTensor;
        use packet::dev::DevOp;
        let mut blob = live_blob();
        for h in [1, 2] {
            blob.tensors[h].bytes /= 2;
        }
        for name in ["cache.key.scale", "cache.value.scale"] {
            blob.tensors.push(DevTensor {
                name: name.into(),
                bytes: 4 * 1024 * 4,
                init: None,
            });
        }
        for p in &mut blob.progs {
            for d in &mut p.insts {
                match DevOp::from_u16(d.op).unwrap() {
                    DevOp::HeadNormRope => {
                        d.op = DevOp::HeadNormRopeFp8 as u16;
                        d.t[6] = if d.t[0] == 1 { 4 } else { 5 };
                    }
                    DevOp::FlashPrefill | DevOp::FlashDecode => {
                        d.op = if d.op == DevOp::FlashPrefill as u16 {
                            DevOp::FlashPrefillFp8 as u16
                        } else {
                            DevOp::FlashDecodeFp8 as u16
                        };
                        d.t[6..8].copy_from_slice(&[4, 5]);
                    }
                    _ => unreachable!(),
                }
            }
        }
        let manifest = blob.with_packet_view(plow_asset::live_kv::emit).unwrap();
        assert_eq!(manifest.version, 2);
        assert_eq!(manifest.caches[0].scales, Some([4, 5]));
        for operand in [6, 7] {
            let saved = blob.progs[0].insts[2].t[operand];
            blob.progs[0].insts[2].t[operand] = if operand == 6 { 5 } else { 4 };
            assert!(blob.with_packet_view(plow_asset::live_kv::emit).is_err());
            blob.progs[0].insts[2].t[operand] = saved;
        }
        let layout = LiveKvLayout::from_manifest(&blob, &manifest).unwrap();
        assert_eq!(layout.geometry.elem, 1);
        assert_eq!(layout.geometry.full_tensor_bytes(), blob.tensors[1].bytes);
        assert_eq!(layout.full_tensors, [[1, 2]]);
        assert_eq!(layout.cache_tensors, [1, 2, 4, 5]);
        assert_eq!(
            layout
                .ring_tensors
                .iter()
                .map(|t| (t.tensor, t.slot_bytes))
                .collect::<Vec<_>>(),
            [(4, 1024 * 4), (5, 1024 * 4)]
        );
        let ops = Arc::new(MockVmm::default());
        let mut scales = VmmRings::new(ops.clone(), &layout.ring_tensors, 4).unwrap();
        scales.ensure_slot(3).unwrap();
        assert_eq!(scales.stats().resident_bytes, 2 * 1024 * 4);
        scales.ensure_prefix(4).unwrap();
        assert_eq!(scales.stats().resident_bytes, 4 * 2 * 1024 * 4);
        scales.ensure_slot(3).unwrap();
        assert_eq!(ops.creates.load(Ordering::SeqCst), 8);
        drop(scales);
        assert_eq!(ops.releases.load(Ordering::SeqCst), 8);
    }

    #[test]
    fn mixed_kv_layout_keeps_each_cache_and_scale_slot_extent() {
        use crate::asset::devblob::DevTensor;
        use packet::dev::{DevOp, TENSOR_NONE16};
        for full_fp8 in [false, true] {
            for slide_fp8 in [false, true] {
                let mut blob = live_blob();
                for (index, fp8) in [full_fp8, slide_fp8].into_iter().enumerate() {
                    let bytes = 4 * 1024 * 256 * if fp8 { 1 } else { 2 };
                    let pair = if index == 0 {
                        blob.tensors[1].bytes = bytes;
                        blob.tensors[2].bytes = bytes;
                        [1, 2]
                    } else {
                        let h = blob.tensors.len() as u16;
                        for name in ["slide.key", "slide.value"] {
                            blob.tensors.push(DevTensor {
                                name: name.into(),
                                bytes,
                                init: None,
                            });
                        }
                        [h, h + 1]
                    };
                    let scales = if fp8 {
                        let h = blob.tensors.len() as u16;
                        for which in ["key", "value"] {
                            blob.tensors.push(DevTensor {
                                name: format!("scale.{index}.{which}"),
                                bytes: 4 * 1024 * 4,
                                init: None,
                            });
                        }
                        [h, h + 1]
                    } else {
                        [TENSOR_NONE16; 2]
                    };
                    let window = if index == 0 { 0 } else { 512 };
                    let mask = if index == 0 { u32::MAX } else { 1023 };
                    for (pi, p) in blob.progs.iter_mut().enumerate() {
                        let mut ops = p.insts[..3].to_vec();
                        for k in 0..2 {
                            ops[k].op = if fp8 {
                                DevOp::HeadNormRopeFp8
                            } else {
                                DevOp::HeadNormRope
                            } as u16;
                            ops[k].t[0] = pair[k];
                            ops[k].t[6] = scales[k];
                            ops[k].fj[2] = mask;
                        }
                        let d = &mut ops[2];
                        d.op = match (pi == 0, fp8) {
                            (true, true) => DevOp::FlashPrefillFp8,
                            (true, false) => DevOp::FlashPrefill,
                            (false, true) => DevOp::FlashDecodeFp8,
                            (false, false) => DevOp::FlashDecode,
                        } as u16;
                        d.t[3..5].copy_from_slice(&pair);
                        d.t[6..8].copy_from_slice(&scales);
                        if pi == 0 {
                            d.i[5] = window;
                            d.fj[2] = mask;
                        } else {
                            d.i[4] = window;
                            d.i[7] = mask;
                        }
                        if index == 0 {
                            p.insts = ops;
                        } else {
                            p.insts.extend(ops);
                        }
                    }
                }
                let manifest = blob.with_packet_view(plow_asset::live_kv::emit).unwrap();
                let layout = LiveKvLayout::from_manifest(&blob, &manifest).unwrap();
                assert_eq!(layout.geometry.elem, if full_fp8 { 1 } else { 2 });
                assert_eq!(layout.geometry.full_tensor_bytes(), blob.tensors[1].bytes);
                for c in &manifest.caches {
                    for h in c.pair.into_iter().chain(c.scales.into_iter().flatten()) {
                        assert!(layout.cache_tensors.contains(&(h as usize)));
                        if c.window != 0 || c.scales.is_some_and(|pair| pair.contains(&h)) {
                            let region = layout
                                .ring_tensors
                                .iter()
                                .find(|t| t.tensor == h as usize)
                                .unwrap();
                            assert_eq!(region.slot_bytes * 4, blob.tensors[h as usize].bytes);
                        }
                    }
                }
                for p in &mut blob.progs {
                    for d in &mut p.insts[3..5] {
                        d.fj[2] = u32::MAX;
                    }
                    let d = &mut p.insts[5];
                    if p.t == 128 {
                        d.i[5] = 0;
                        d.fj[2] = u32::MAX;
                    } else {
                        d.i[4] = 0;
                        d.i[7] = u32::MAX;
                    }
                }
                let manifest = blob.with_packet_view(plow_asset::live_kv::emit).unwrap();
                assert_eq!(
                    LiveKvLayout::from_manifest(&blob, &manifest).is_ok(),
                    full_fp8 == slide_fp8
                );
            }
        }
    }

    #[test]
    fn sliding_only_manifest_is_valid_but_allocator_limitation_is_explicit() {
        let mut blob = live_blob();
        for p in &mut blob.progs {
            for d in &mut p.insts {
                if d.op == packet::dev::DevOp::HeadNormRope as u16 {
                    d.fj[2] = 1023;
                }
                if d.op == packet::dev::DevOp::FlashPrefill as u16 {
                    d.i[5] = 512;
                    d.fj[2] = 1023;
                }
                if d.op == packet::dev::DevOp::FlashDecode as u16 {
                    d.i[4] = 512;
                    d.i[7] = 1023;
                }
            }
        }
        let manifest = blob.with_packet_view(plow_asset::live_kv::emit).unwrap();
        assert!(blob.with_packet_view(|p| manifest.validate(p)).is_ok());
        let error = LiveKvLayout::from_manifest(&blob, &manifest)
            .err()
            .unwrap()
            .to_string();
        assert!(error.contains("allocator does not support sliding-only"));
    }
    #[test]
    fn malformed_present_manifest_cannot_fall_back() {
        let mut blob = live_blob();
        assert!(LiveKvLayout::manifest(&blob, &[]).unwrap().is_none());
        blob.sections.push(crate::asset::devblob::DevSection {
            kind: packet::devbuild::SECT_METADATA,
            name: plow_asset::live_kv::SECTION.into(),
            offset: 0,
            size: 2,
        });
        assert!(LiveKvLayout::manifest(&blob, b"{}").is_err());
    }

    #[test]
    fn live_geometry_comes_from_packet_handles_and_all_rungs() {
        let layout = LiveKvLayout::from_blob(&live_blob()).unwrap();
        assert_eq!(layout.full_tensors, [[1, 2]]);
        assert_eq!(layout.cache_tensors, [1, 2]);
        assert_eq!(layout.geometry.batch, 4);
        assert_eq!(layout.geometry.max_ctx, 1024);
        assert_eq!(layout.geometry.kvh_full, 1);
        assert_eq!(layout.geometry.hd_full, 256);
        assert_eq!(layout.geometry.full_tensor_bytes(), 4 * 1024 * 256 * 2);
    }

    // A row-interleaved cache maps one heads*hd row per position: one head window per slot.
    #[test]
    fn row_interleaved_caches_are_one_head_window() {
        let blob = live_blob();
        let mut m = blob.with_packet_view(plow_asset::live_kv::emit).unwrap();
        for c in &mut m.caches {
            (c.heads, c.hd, c.layout) = (4, 64, plow_asset::live_kv::LAYOUT_ROW_INTERLEAVED);
        }
        let g = LiveKvLayout::from_validated_manifest(&blob, &m)
            .unwrap()
            .geometry;
        assert_eq!((g.kvh_full, g.hd_full, g.row_bytes()), (1, 256, 512));
        assert_eq!(g.full_tensor_bytes(), 4 * 1024 * 4 * 64 * 2);
    }

    #[test]
    fn sub_granule_head_windows_commit_full_caches_per_slot() {
        let (gran, hint) = (2u64 << 20, 2u64 << 20);
        let mut blob = live_blob();
        let mut layout = LiveKvLayout::from_blob(&blob).unwrap();
        // 512 KiB heads: one slot's single head is not whole granules either.
        assert!(layout.slot_granular_full(&blob, gran, hint).is_none());
        // Block-mappable heads keep the row-granular pool.
        assert!(layout
            .slot_granular_full(&blob, 512 << 10, 512 << 10)
            .is_none());
        // Qwen3-ASR shape: 8 heads x 2048 rows x hd128 bf16 = 4 MiB per slot.
        (
            layout.geometry.kvh_full,
            layout.geometry.hd_full,
            layout.geometry.max_ctx,
        ) = (8, 128, 2048);
        for t in [1, 2] {
            blob.tensors[t].bytes = 4 * 8 * 2048 * 128 * 2;
        }
        let full = layout.slot_granular_full(&blob, gran, hint).unwrap();
        assert_eq!(
            full.iter()
                .map(|t| (t.tensor, t.slot_bytes))
                .collect::<Vec<_>>(),
            [(1, 4 << 20), (2, 4 << 20)]
        );
        blob.tensors[2].bytes += 4;
        assert!(layout.slot_granular_full(&blob, gran, hint).is_none());
    }

    #[test]
    fn live_geometry_rejects_conflicting_or_unbounded_access() {
        use packet::dev::DevOp;
        let mutations: &[fn(&mut crate::asset::devblob::DevBlob)] = &[
            |b| b.tensors[1].bytes /= 2,
            |b| b.tensors[3].bytes = 4,
            |b| b.progs[1].insts[2].t[5] = 0,
            |b| b.progs[1].insts[2].i[1] = 0,
            |b| b.tensors[2].init = Some(0..1),
            |b| b.progs[0].insts[2].fj[1] = 512,
            |b| b.progs[1].insts[2].i[6] = 512,
            |b| b.progs[1].insts[0].i[6] = 0,
            |b| b.progs[2].insts[0].fj[2] = 1023,
            |b| b.progs[0].insts[0].i[6] = 128,
            |b| b.progs[0].insts[0].t[7] = 0,
            |b| b.progs[2].insts[2].i[7] = 0,
            |b| b.progs[2].insts[0].t[1] = 2,
            |b| {
                b.progs[1].insts.pop();
            },
            |b| {
                b.progs[0].role = packet::devbuild::ProgramRole::PackedSibling {
                    of_rows: b.progs[0].t,
                }
            },
            |b| b.progs[2].insts[2].op = DevOp::FlashDecodeFp8 as u16,
        ];
        for (i, mutate) in mutations.iter().enumerate() {
            let mut blob = live_blob();
            mutate(&mut blob);
            assert!(LiveKvLayout::from_blob(&blob).is_err(), "mutation {i}");
        }
    }

    #[test]
    fn live_geometry_validates_tensormaps_across_batch_sizes() {
        use crate::asset::devblob::DevTensor;
        for batch in [1, 4, 16] {
            let fixture = || {
                let mut blob = live_blob();
                if batch == 1 {
                    blob.progs.pop();
                }
                let decode = blob.progs.last_mut().unwrap();
                decode.t = batch;
                for writer in &mut decode.insts[..2] {
                    writer.i[0] = batch;
                    writer.i[6] = batch;
                }
                decode.insts[2].i[0] = batch;
                blob.tensors[3].bytes = u64::from(batch) * 4;
                for id in [1, 2] {
                    blob.tensors[id].bytes = u64::from(batch) * 1024 * 256 * 2;
                }
                blob.tensors.push(DevTensor {
                    name: "tmap.cache".into(),
                    bytes: 256,
                    init: None,
                });
                let mut map = packet::rope::GenTensor::tmap_kv_pair(1, 2, 1024, 256, 1);
                map.tensor = 4;
                blob.gen.push(map);
                blob.progs[0].insts[2].t[7] = 4;
                blob
            };
            let blob = fixture();
            let layout = LiveKvLayout::from_blob(&blob).unwrap();
            assert_eq!(layout.geometry.batch, batch);
            assert_eq!(layout.full_tensors, [[1, 2]]);
            let mutations: &[fn(&mut crate::asset::devblob::DevBlob)] = &[
                |b| b.gen[0].ctx = 512,
                |b| b.gen[0].hd = 128,
                |b| b.gen[0].frac = 2.0,
                |b| b.gen[0].scale = 1,
                |b| b.tensors[4].bytes = 128,
                |b| b.tensors[1].bytes /= 2,
                |b| b.progs[0].insts[2].t[7] = 3,
                |b| {
                    b.progs.last_mut().unwrap().insts[2].op =
                        packet::dev::DevOp::FlashDecodeFp8 as u16
                },
            ];
            for (case, mutate) in mutations.iter().enumerate() {
                let mut invalid = fixture();
                mutate(&mut invalid);
                assert!(
                    LiveKvLayout::from_blob(&invalid).is_err(),
                    "batch={batch} case={case}"
                );
            }
        }
    }

    #[test]
    fn live_allocator_never_hashes_attaches_or_publishes_and_releases_on_reset() {
        let ops = Arc::new(MockVmm::default());
        let geo = uniform_pool(ops.clone()).geometry().clone();
        let p = VmmKv::new_live(ops.clone(), geo, 64).unwrap();
        assert!(!p.prefix_reuse());
        for _ in 0..2 {
            p.ensure_rows(0, 17).unwrap();
            p.ensure_rows(1, 9).unwrap();
            let other_rows = p.mapped_rows(1);
            assert!(p.try_attach(1, &prompt(17)).unwrap().is_none());
            assert!(p
                .publish(0, &prompt(17), 4, |_| panic!("snapshot must not run"))
                .is_err());
            let inner = p.shared.inner.lock();
            assert!(inner.published.is_empty());
            assert!(inner.node_blocks.is_empty());
            assert!(inner
                .seqs
                .iter()
                .all(|s| s.hashes.is_empty() && s.tokens.is_empty()));
            drop(inner);
            p.begin_seq(0);
            assert_eq!(p.mapped_rows(0), 0);
            assert_eq!(p.mapped_rows(1), other_rows);
            assert!(p.stats().blocks_live > 0);
            p.begin_seq(1);
            assert_eq!(p.stats().blocks_live, 0);
        }
        assert_eq!(p.stats().attach_hits, 0);
        assert_eq!(p.stats().attach_misses, 0);
        assert_eq!(ops.allocs.load(Ordering::SeqCst), 0);
    }

    /// Records every driver call; `fail_creates` makes the next N creates
    /// fail (the OOM path).
    #[derive(Default)]
    struct MockVmm {
        provenance: Mutex<crate::device::provenance::VmmProvenance>,
        next: AtomicU64,
        granularity: AtomicU64,
        reserves: AtomicU64,
        reserved_bytes: AtomicU64,
        address_frees: AtomicU64,
        creates: AtomicU64,
        releases: AtomicU64,
        maps: AtomicU64,
        unmaps: AtomicU64,
        /// Successful `set_access` calls (one per granted VA run).
        accesses: AtomicU64,
        allocs: AtomicU64,
        frees: AtomicU64,
        fail_creates: AtomicI64,
        fail_reserves: AtomicI64,
        fail_maps: AtomicI64,
        fail_access: AtomicI64,
        pool: std::sync::Mutex<Vec<(u64, u64)>>,
        /// `strict`: track mapped VAs. Mapping a mapped VA or unmapping an unmapped one counts a
        /// violation — the per-VA exclusivity the pool promises the driver.
        strict: std::sync::atomic::AtomicBool,
        mapped: std::sync::Mutex<std::collections::HashSet<u64>>,
        violations: AtomicU64,
        copies: AtomicU64,
        /// Latency model in µs: `[vmem call, unmap, copy per block]` ([`MockVmm::lag`]).
        lat_us: [AtomicU64; 3],
        /// Runs once, at the next `map`: a test's window into a job between its steps.
        map_hook: std::sync::Mutex<Option<Box<dyn FnOnce() + Send>>>,
        /// Runs once, at the next `copy_dtod`, with the source VA.
        copy_hook: std::sync::Mutex<Option<Box<dyn FnOnce(u64) + Send>>>,
        /// [`VmmOps::free_bytes`] override for pressure-eviction tests. `None` (the
        /// default) reproduces every real backend today: pressure mode reports
        /// "unsupported" and `trim_cache` falls back to `cache_cap`.
        free_bytes: std::sync::Mutex<Option<u64>>,
        /// Host tier: pinned chunks as byte vectors behind fake pointers, the device byte
        /// store spills copy through (`alloc` zero-fills, `copy_htod`/`copy_dtoh_async` copy
        /// for real), outstanding fences, and `hold_fences` keeps `fence_done` false so a
        /// test can see the spill in flight. `fail_fences` fails the next N fence calls.
        host: std::sync::Mutex<Vec<(u64, Vec<u8>)>>,
        dev: std::sync::Mutex<std::collections::HashMap<u64, Vec<u8>>>,
        fences: std::sync::Mutex<std::collections::HashSet<u64>>,
        hold_fences: std::sync::atomic::AtomicBool,
        fail_fences: AtomicI64,
        fail_host_allocs: AtomicI64,
        /// Fails the next N snapshot `alloc` calls with OOM.
        fail_allocs: AtomicI64,
        fail_htod: AtomicI64,
        host_allocs: AtomicU64,
        host_frees: AtomicU64,
        fence_waits: AtomicU64,
        fences_max: AtomicU64,
    }

    static MODEL_DRIVER: std::sync::Mutex<()> = std::sync::Mutex::new(());

    impl MockVmm {
        fn dev_write(&self, va: u64, bytes: &[u8]) {
            let mut dev = self.dev.lock().unwrap();
            let buf = dev.get_mut(&va).expect("write to a live device buffer");
            buf[..bytes.len()].copy_from_slice(bytes);
        }

        fn dev_read(&self, va: u64) -> Vec<u8> {
            self.dev.lock().unwrap()[&va].clone()
        }

        fn host_slice(&self, ptr: u64, bytes: u64) -> std::ops::Range<usize> {
            let host = self.host.lock().unwrap();
            let (base, _) = host
                .iter()
                .find(|(base, chunk)| *base <= ptr && ptr + bytes <= *base + chunk.len() as u64)
                .expect("host pointer inside a pinned chunk");
            let off = (ptr - base) as usize;
            off..off + bytes as usize
        }

        /// ROCr's shape: vmem calls serialize process-wide, D2D copies do not.
        fn lag(&self, which: usize) {
            let us = self.lat_us[which].load(Ordering::Relaxed);
            if us == 0 {
                return;
            }
            let _driver =
                (which < 2).then(|| MODEL_DRIVER.lock().unwrap_or_else(|e| e.into_inner()));
            std::thread::sleep(std::time::Duration::from_micros(us));
        }
    }

    impl VmmOps for MockVmm {
        fn allocation_provenance(
            &self,
            va: u64,
            bytes: u64,
        ) -> Option<crate::device::provenance::MemoryRegion> {
            self.provenance.lock().region(va, bytes)
        }
        fn granularity(&self) -> Result<u64> {
            Ok(self.granularity.load(Ordering::SeqCst).max(16))
        }
        fn reserve(&self, bytes: u64) -> Result<u64> {
            if self.fail_reserves.load(Ordering::SeqCst) > 0
                && self.fail_reserves.fetch_sub(1, Ordering::SeqCst) == 1
            {
                return Err(RuntimeError::Oom("mock VA reservation failure".into()));
            }
            self.reserves.fetch_add(1, Ordering::SeqCst);
            self.reserved_bytes.fetch_add(bytes, Ordering::SeqCst);
            Ok(self.next.fetch_add(1 << 32, Ordering::SeqCst) + (1 << 32))
        }
        fn address_free(&self, _va: u64, _bytes: u64) {
            self.address_frees.fetch_add(1, Ordering::SeqCst);
        }
        fn create(&self, bytes: u64) -> Result<u64> {
            self.lag(0);
            if self.fail_creates.fetch_sub(1, Ordering::SeqCst) > 0 {
                return Err(RuntimeError::Oom("mock OOM".into()));
            }
            self.fail_creates.fetch_add(1, Ordering::SeqCst); // clamp at <=0
            self.creates.fetch_add(1, Ordering::SeqCst);
            let handle = self.next.fetch_add(1, Ordering::SeqCst);
            self.provenance.lock().created(handle, bytes);
            Ok(handle)
        }
        fn release(&self, handle: u64) {
            self.lag(0);
            self.provenance.lock().released(handle);
            self.releases.fetch_add(1, Ordering::SeqCst);
        }
        fn map(&self, va: u64, bytes: u64, handle: u64) -> Result<()> {
            let hook = self.map_hook.lock().unwrap().take();
            if let Some(hook) = hook {
                hook();
            }
            self.lag(0);
            // `fail_maps = k` makes the k-th upcoming map call fail, one-shot
            // (earlier calls succeed) — exercises PARTIALLY-mapped unwinds.
            if self.fail_maps.load(Ordering::SeqCst) > 0
                && self.fail_maps.fetch_sub(1, Ordering::SeqCst) == 1
            {
                return Err(RuntimeError::Device("mock map failure".into()));
            }
            self.maps.fetch_add(1, Ordering::SeqCst);
            if self.strict.load(Ordering::SeqCst) && !self.mapped.lock().unwrap().insert(va) {
                self.violations.fetch_add(1, Ordering::SeqCst);
            }
            self.provenance.lock().mapped(va, bytes, handle);
            Ok(())
        }
        fn unmap(&self, va: u64, bytes: u64) {
            self.lag(1);
            self.provenance.lock().unmapped(va, bytes);
            self.unmaps.fetch_add(1, Ordering::SeqCst);
            if self.strict.load(Ordering::SeqCst) && !self.mapped.lock().unwrap().remove(&va) {
                self.violations.fetch_add(1, Ordering::SeqCst);
            }
        }
        fn set_access(&self, _va: u64, _bytes: u64) -> Result<()> {
            self.lag(0);
            if self.fail_access.load(Ordering::SeqCst) > 0
                && self.fail_access.fetch_sub(1, Ordering::SeqCst) == 1
            {
                return Err(RuntimeError::Device("mock set-access failure".into()));
            }
            self.accesses.fetch_add(1, Ordering::SeqCst);
            Ok(())
        }
        fn alloc(&self, bytes: u64) -> Result<u64> {
            if self.fail_allocs.load(Ordering::SeqCst) > 0 {
                self.fail_allocs.fetch_sub(1, Ordering::SeqCst);
                return Err(RuntimeError::Oom("mock snapshot OOM".into()));
            }
            self.allocs.fetch_add(1, Ordering::SeqCst);
            let va = self.next.fetch_add(1, Ordering::SeqCst);
            self.dev.lock().unwrap().insert(va, vec![0; bytes as usize]);
            Ok(va)
        }
        fn free(&self, va: u64) {
            self.frees.fetch_add(1, Ordering::SeqCst);
            self.dev.lock().unwrap().remove(&va);
        }
        fn host_tier_alloc(&self, bytes: u64) -> Result<u64> {
            if self.fail_host_allocs.fetch_sub(1, Ordering::SeqCst) > 0 {
                return Err(RuntimeError::Rejected("mock: no host tier".into()));
            }
            self.fail_host_allocs.fetch_add(1, Ordering::SeqCst);
            let n = self.host_allocs.fetch_add(1, Ordering::SeqCst) + 1;
            let ptr = n << 40;
            self.host
                .lock()
                .unwrap()
                .push((ptr, vec![0; bytes as usize]));
            Ok(ptr)
        }
        fn host_tier_free(&self, ptr: u64, _bytes: u64) {
            self.host_frees.fetch_add(1, Ordering::SeqCst);
            self.host.lock().unwrap().retain(|(base, _)| *base != ptr);
        }
        fn copy_dtoh_async(&self, host_ptr: u64, va: u64, bytes: u64) -> Result<u64> {
            let range = self.host_slice(host_ptr, bytes);
            let src = self.dev_read(va);
            let mut host = self.host.lock().unwrap();
            let (_, chunk) = host
                .iter_mut()
                .find(|(base, chunk)| *base <= host_ptr && host_ptr < *base + chunk.len() as u64)
                .unwrap();
            chunk[range].copy_from_slice(&src[..bytes as usize]);
            let fence = self.next.fetch_add(1, Ordering::SeqCst);
            let mut fences = self.fences.lock().unwrap();
            fences.insert(fence);
            self.fences_max
                .fetch_max(fences.len() as u64, Ordering::SeqCst);
            Ok(fence)
        }
        fn fence_done(&self, fence: u64) -> Result<bool> {
            if self.fail_fences.fetch_sub(1, Ordering::SeqCst) > 0 {
                return Err(RuntimeError::Device("mock: fence query failed".into()));
            }
            self.fail_fences.fetch_add(1, Ordering::SeqCst);
            if self.hold_fences.load(Ordering::SeqCst) {
                return Ok(false);
            }
            if self.fences.lock().unwrap().remove(&fence) {
                Ok(true)
            } else {
                Err(RuntimeError::Device("mock: unknown fence".into()))
            }
        }
        fn fence_wait(&self, fence: u64) -> Result<()> {
            self.fence_waits.fetch_add(1, Ordering::SeqCst);
            if self.fail_fences.fetch_sub(1, Ordering::SeqCst) > 0 {
                return Err(RuntimeError::Device("mock: fence wait failed".into()));
            }
            self.fail_fences.fetch_add(1, Ordering::SeqCst);
            if self.fences.lock().unwrap().remove(&fence) {
                Ok(())
            } else {
                Err(RuntimeError::Device("mock: unknown fence".into()))
            }
        }
        fn copy_htod(&self, va: u64, host_ptr: u64, bytes: u64) -> Result<()> {
            if self.fail_htod.fetch_sub(1, Ordering::SeqCst) > 0 {
                return Err(RuntimeError::Device("mock: htod failed".into()));
            }
            self.fail_htod.fetch_add(1, Ordering::SeqCst);
            let range = self.host_slice(host_ptr, bytes);
            let src = {
                let host = self.host.lock().unwrap();
                let (_, chunk) = host
                    .iter()
                    .find(|(base, chunk)| {
                        *base <= host_ptr && host_ptr < *base + chunk.len() as u64
                    })
                    .unwrap();
                chunk[range].to_vec()
            };
            self.dev_write(va, &src);
            Ok(())
        }
        fn copy_dtod(&self, _dst: u64, src: u64, _bytes: u64) -> Result<()> {
            let hook = self.copy_hook.lock().unwrap().take();
            if let Some(hook) = hook {
                hook(src);
            }
            self.lag(2);
            self.copies.fetch_add(1, Ordering::SeqCst);
            Ok(())
        }
        fn free_bytes(&self) -> Option<u64> {
            *self.free_bytes.lock().unwrap()
        }
        fn pool_take(&self) -> Vec<(u64, u64)> {
            std::mem::take(&mut *self.pool.lock().unwrap())
        }
        fn pool_put(&self, mut chunks: Vec<(u64, u64)>) {
            self.pool.lock().unwrap().append(&mut chunks);
        }
    }

    /// 1 full layer, 1 kv head, hd 4 bf16 (8 B rows), 32-row context,
    /// 64 B blocks → block_rows = 8, 4 blocks/head, 2 tracks (K, V).
    fn pool(ops: Arc<MockVmm>) -> VmmKv {
        pool_with_cap(ops, 0)
    }

    fn pool_with_cap(ops: Arc<MockVmm>, cache_cap: u64) -> VmmKv {
        let geo = VmmGeometry {
            full_layers: vec![3],
            kvh_full: 1,
            hd_full: 4,
            slide_layers: vec![0, 1, 2],
            kvh_slide: 2,
            hd_slide: 4,
            window: 4,
            elem: 2,
            elem_slide: 2,
            max_ctx: 32,
            batch: 2,
        };
        VmmKv::new(ops, geo, 64, cache_cap).expect("pool")
    }

    #[test]
    fn gemma_128k_live_kv_reserves_logical_windows_and_commits_on_demand() {
        const GRAN: u64 = 2 << 20;
        let ops = Arc::new(MockVmm::default());
        ops.granularity.store(GRAN, Ordering::SeqCst);
        let geometry = VmmGeometry {
            full_layers: (0..8).collect(),
            kvh_full: 1,
            hd_full: 512,
            slide_layers: (0..40).collect(),
            kvh_slide: 8,
            hd_slide: 256,
            window: 1024,
            elem: 2,
            elem_slide: 2,
            max_ctx: 131_072,
            batch: 16,
        };
        let full = VmmKv::new_live(ops.clone(), geometry, GRAN).unwrap();
        assert_eq!(ops.reserves.load(Ordering::SeqCst), 16);
        assert_eq!(ops.reserved_bytes.load(Ordering::SeqCst), 32 << 30);
        assert_eq!(ops.creates.load(Ordering::SeqCst), 0);
        assert_eq!(full.stats().blocks_live, 0);

        full.ensure_rows(0, 1).unwrap();
        assert_eq!(full.stats().blocks_live * GRAN, 32 << 20);
        full.ensure_rows(0, 4096).unwrap();
        assert_eq!(full.stats().blocks_live * GRAN, 64 << 20);

        let ring_slot_bytes = 8 * 2048 * 256 * 2;
        let tensors: Vec<_> = (0..80)
            .map(|tensor| LiveRingTensor {
                tensor,
                slot_bytes: ring_slot_bytes,
            })
            .collect();
        let ring_ops = Arc::new(MockVmm::default());
        ring_ops.granularity.store(GRAN, Ordering::SeqCst);
        let mut rings = VmmRings::new(ring_ops.clone(), &tensors, 16).unwrap();
        assert_eq!(rings.stats().reserved_bytes, 10 << 30);
        assert_eq!(ring_ops.reserved_bytes.load(Ordering::SeqCst), 10 << 30);
        assert_eq!(rings.stats().resident_bytes, 0);
        assert_eq!(ring_ops.creates.load(Ordering::SeqCst), 0);
        rings.ensure_slot(0).unwrap();
        assert_eq!(rings.stats().resident_bytes, 640 << 20);
        assert_eq!(
            ring_ops.creates.load(Ordering::SeqCst) * ring_slot_bytes,
            640 << 20
        );
        rings.release_slot(0);
        assert_eq!(rings.stats().resident_bytes, 0);
        assert_eq!(ring_ops.releases.load(Ordering::SeqCst), 80);
        rings.ensure_slot(0).unwrap();
        assert_eq!(rings.stats().resident_bytes, 640 << 20);
        assert_eq!(ring_ops.creates.load(Ordering::SeqCst), 160);
    }

    #[test]
    fn ring_residency_survives_parking_but_not_reassignment_or_pressure() {
        let ops = Arc::new(MockVmm::default());
        ops.granularity.store(64, Ordering::SeqCst);
        let mut rings = VmmRings::new_idle_backed(
            ops,
            &[LiveRingTensor {
                tensor: 0,
                slot_bytes: 64,
            }],
            4,
        )
        .unwrap();
        rings.enable_bounded_park(256);
        assert_eq!(rings.residency(0), None);
        rings.ensure_slot(0).unwrap();
        let first = rings.residency(0).unwrap();
        rings.release_slot(0);
        assert_eq!(rings.residency(0), Some(first));
        rings.ensure_slot(0).unwrap();
        assert_eq!(rings.residency(0), Some(first));
        rings.release_slot(0);
        rings.ensure_slot(1).unwrap();
        assert_eq!(
            rings.residency(0),
            None,
            "the new slot stole the parked units"
        );
        rings.ensure_slot(0).unwrap();
        let second = rings.residency(0).unwrap();
        assert_ne!(first, second);
        rings.release_slot(0);
        assert!(rings.release_parked());
        assert_eq!(rings.residency(0), None);
        rings.ensure_slot(0).unwrap();
        assert_ne!(rings.residency(0), Some(second));
    }

    fn prompt(n: usize) -> Vec<u32> {
        (0..n as u32).map(|i| i * 7 + 3).collect()
    }

    #[test]
    fn cache_track_reservation_failure_releases_prior_windows() {
        let geometry = pool(Arc::new(MockVmm::default())).geometry().clone();
        for failure in 1..=3 {
            let ops = Arc::new(MockVmm::default());
            ops.fail_reserves.store(failure, Ordering::SeqCst);
            assert!(VmmKv::new_tensors(
                ops.clone(),
                geometry.clone(),
                64,
                0,
                &[(3, 0), (3, 1), (3, 2)]
            )
            .is_err());
            assert_eq!(ops.reserves.load(Ordering::SeqCst), (failure - 1) as u64);
            assert_eq!(
                ops.address_frees.load(Ordering::SeqCst),
                (failure - 1) as u64
            );
            assert_eq!(ops.creates.load(Ordering::SeqCst), 0);
        }
    }

    #[test]
    fn unpaired_cache_tracks_share_prefix_and_allocate_private_suffix() {
        let ops = Arc::new(MockVmm::default());
        let geometry = VmmGeometry {
            full_layers: vec![0, 1, 2],
            kvh_full: 1,
            hd_full: 4,
            slide_layers: vec![],
            kvh_slide: 0,
            hd_slide: 0,
            window: 0,
            elem: 2,
            elem_slide: 2,
            max_ctx: 32,
            batch: 2,
        };
        for tensors in [&[][..], &[(0, 0), (0, 0)][..], &[(3, 0)][..]] {
            assert!(VmmKv::new_tensors(ops.clone(), geometry.clone(), 64, 0, tensors).is_err());
        }
        let p =
            VmmKv::new_tensors(ops.clone(), geometry, 64, 0, &[(0, 0), (1, 0), (2, 0)]).unwrap();
        for layer in 0..3 {
            assert!(p.tensor_va(layer, 0).is_some());
            assert!(p.tensor_va(layer, 1).is_none());
        }
        let tokens = prompt(25);
        assert!(p.try_attach(0, &tokens).unwrap().is_none());
        p.ensure_rows(0, 24).unwrap();
        p.publish_at(0, &tokens, 16, 16, |_| Ok(())).unwrap();
        assert_eq!(ops.creates.load(Ordering::SeqCst), 9);
        assert_eq!(p.try_attach(1, &tokens).unwrap().unwrap().rows, 16);
        assert_eq!(p.stats().blocks_shared_mapped, 6);
        assert_eq!(ops.creates.load(Ordering::SeqCst), 9);
        p.finish_attach(1);
        p.ensure_rows(1, 17).unwrap();
        assert_eq!(ops.creates.load(Ordering::SeqCst), 12);
        p.begin_seq(0);
        assert_eq!(p.mapped_rows(1), 24);
        p.begin_seq(1);
        assert_eq!(p.stats().blocks_live, 6);
        drop(p);
        assert_eq!(
            ops.creates.load(Ordering::SeqCst),
            ops.releases.load(Ordering::SeqCst)
        );
        assert_eq!(
            ops.maps.load(Ordering::SeqCst),
            ops.unmaps.load(Ordering::SeqCst)
        );
        assert_eq!(
            ops.allocs.load(Ordering::SeqCst),
            ops.frees.load(Ordering::SeqCst)
        );
    }

    /// Uniform full-attention geometry (Qwen-family): no rings, window 0.
    fn uniform_pool(ops: Arc<MockVmm>) -> VmmKv {
        let geo = VmmGeometry {
            full_layers: vec![0, 1],
            kvh_full: 1,
            hd_full: 4,
            slide_layers: vec![],
            kvh_slide: 1,
            hd_slide: 4,
            window: 0,
            elem: 2,
            elem_slide: 2,
            max_ctx: 32,
            batch: 2,
        };
        VmmKv::new(ops, geo, 64, 0).expect("uniform pool")
    }

    #[test]
    fn uniform_full_attention_attaches_without_snapshots() {
        // Qwen-family: every layer full attention. Publish gates on
        // window.max(block) = block only; the snapshot is a 4-byte stub.
        let ops = Arc::new(MockVmm::default());
        let p = uniform_pool(ops.clone());
        let pr = prompt(17);
        assert!(p.try_attach(0, &pr).unwrap().is_none());
        p.ensure_rows(0, 17).unwrap();
        p.publish(0, &pr, 4, |_va| Ok(())).unwrap();
        p.ensure_rows(1, 1).unwrap();
        let a = p.try_attach(1, &pr).unwrap().expect("published boundary");
        assert_eq!(a.rows, 16);
        assert_eq!(a.snap_bytes, 4);
    }

    /// DP router cost at dp=8: block hashing, route without the probe, route with it (hashing
    /// included). One rank holds half the prompt, so every rank is probed. Run with
    /// `cargo test --release -p plowrt --features cuda --lib dp_route_microbench -- --ignored --nocapture`.
    #[test]
    #[ignore = "microbench; run with --ignored"]
    fn dp_route_microbench() {
        use crate::serve::dp::{DpSet, RouteCfg};
        fn pct(mut v: Vec<u64>) -> (u64, u64) {
            v.sort_unstable();
            (v[v.len() / 2], v[v.len() * 99 / 100])
        }
        let max_ctx = 32 * 1024 + 256;
        let pools: Vec<VmmKv> = (0..8)
            .map(|_| {
                let ops = Arc::new(MockVmm::default());
                ops.granularity.store(64 << 10, Ordering::SeqCst);
                let geo = VmmGeometry {
                    full_layers: vec![0, 1],
                    kvh_full: 1,
                    hd_full: 256,
                    slide_layers: vec![],
                    kvh_slide: 1,
                    hd_slide: 256,
                    window: 0,
                    elem: 2,
                    elem_slide: 2,
                    max_ctx,
                    batch: 2,
                };
                VmmKv::new(ops, geo, 64 << 10, 0).expect("pool")
            })
            .collect();
        let br = pools[0].block_rows();
        let set = DpSet::new(
            "m",
            (0..8)
                .map(|r| (r, r as usize, Arc::new(crate::obs::Metrics::default())))
                .collect(),
        );
        for (r, p) in pools.iter().enumerate() {
            set.ranks[r]
                .metrics
                .slots_capacity
                .store(16, Ordering::Relaxed);
            set.ranks[r].set_up(true);
            set.set_probe(r, p.prefix_probe());
        }
        println!("block_rows {br}");
        println!(
            "{:>6} {:>16} {:>16} {:>16} {:>18}",
            "prompt", "hash p50/p99", "route p50/p99", "+probe p50/p99", "probe-hash p50/p99"
        );
        for len in [1024usize, 8192, 32768] {
            let mut prompt: Vec<u32> = (0..len as u32)
                .map(|i| (i ^ len as u32).wrapping_mul(2654435761) % 150_000)
                .collect();
            let half = (len / 2) as u32 / br * br;
            pools[3].ensure_rows(0, half + 1).unwrap();
            assert!(pools[3]
                .try_attach(0, &prompt[..half as usize + 1])
                .unwrap()
                .is_none());
            pools[3]
                .publish_at(0, &prompt, half, 4, |_| Ok(()))
                .unwrap();
            let cfg = RouteCfg::default();
            let n = 2000;
            let time = |f: &mut dyn FnMut()| -> Vec<u64> {
                (0..n)
                    .map(|_| {
                        let t = std::time::Instant::now();
                        f();
                        t.elapsed().as_nanos() as u64
                    })
                    .collect()
            };
            let hash = time(&mut || {
                std::hint::black_box(PrefixKey::new(std::hint::black_box(&prompt), br));
            });
            let plain = time(&mut || {
                std::hint::black_box(set.route(&cfg, None, None, 0));
            });
            let mut hit = 0;
            // A fresh last token per request: no routed prompt's tail matches, so every request
            // walks the tail chain to its limit and then probes all eight caches (the worst case).
            let mut fresh = 0u32;
            let probed = time(&mut || {
                fresh += 1;
                *prompt.last_mut().unwrap() = 200_000 + fresh;
                let r = set.route(&cfg, None, Some(&prompt), 0).unwrap();
                hit += usize::from(r.rank == 3);
            });
            assert_eq!(hit, n, "the rank holding the prefix wins");
            let net: Vec<u64> = probed
                .iter()
                .zip(&hash)
                .map(|(p, h)| p.saturating_sub(*h))
                .collect();
            let (h, p, q, d) = (pct(hash), pct(plain), pct(probed), pct(net));
            println!(
                "{len:>6} {:>7}/{:<8} {:>7}/{:<8} {:>7}/{:<8} {:>8}/{:<9}",
                h.0, h.1, p.0, p.1, q.0, q.1, d.0, d.1
            );
            pools[3].begin_seq(0);
        }
        println!(
            "probes {} contended {}",
            set.stats.probes.load(Ordering::Relaxed),
            set.stats.probe_contended.load(Ordering::Relaxed)
        );
    }

    /// The DP router's keyed probe answers what `cached_rows` answers, never trusts a key hashed
    /// for another prompt, and gives up instead of waiting on a held cache lock.
    #[test]
    fn keyed_probes_match_cached_rows_and_skip_a_held_lock() {
        let ops = Arc::new(MockVmm::default());
        let p = uniform_pool(ops.clone());
        let pr = prompt(17);
        assert!(p.try_attach(0, &pr).unwrap().is_none());
        p.ensure_rows(0, 17).unwrap();
        p.publish(0, &pr, 4, |_va| Ok(())).unwrap();
        let probe = p.prefix_probe().expect("prefix reuse");
        let key = probe.key(&pr);
        assert_eq!(p.cached_rows(&pr), 16);
        assert_eq!(probe.try_matched_rows(&key, &pr), Some(16));
        assert_eq!(probe.cached_rows_keyed(&pr, Some(&key)), 16);
        let wrong = probe.key(&prompt(18));
        assert_eq!(probe.cached_rows_keyed(&pr, Some(&wrong)), 16);
        assert_eq!(probe.try_matched_rows(&wrong, &pr), Some(0));
        {
            let _held = p.shared.inner.lock();
            assert_eq!(probe.try_matched_rows(&key, &pr), None);
        }
        p.ensure_rows(1, 1).unwrap();
        let a = p
            .try_attach_keyed(1, &pr, Some(key))
            .unwrap()
            .expect("keyed attach");
        assert_eq!(a.rows, 16);
    }

    /// The cache generation moves with every publish and retirement and with nothing a probe or
    /// an attach does, and the mux's per-waiter rows follow it: unchanged rows are not re-read
    /// (no lock, no hashing), changed ones are re-read under one lock.
    #[test]
    fn cached_rows_are_reread_only_when_the_cache_moves() {
        use crate::serve::mux::{refresh_cached_rows, Job, JobOpts};
        let ops = Arc::new(MockVmm::default());
        let p = uniform_pool(ops.clone());
        let probe = p.prefix_probe().expect("prefix reuse");
        let pr = prompt(17);
        let job = |prompt: Vec<u32>, prefix| {
            let (respond, rx) = crate::serve::stream::channel();
            let opts = JobOpts {
                prefix,
                ..Default::default()
            };
            (
                (
                    Job {
                        prompt_ids: prompt,
                        gen: Default::default(),
                        arrived: std::time::Instant::now(),
                        respond,
                        opts,
                    },
                    std::time::Instant::now(),
                ),
                rx,
            )
        };
        let (a, _ra) = job(pr.clone(), Some(probe.key(&pr)));
        let (b, _rb) = job(prompt(9), None);
        let mut waiting: std::collections::VecDeque<_> = [a, b].into_iter().collect();
        let g0 = probe.generation();
        refresh_cached_rows(&mut waiting, &probe);
        assert_eq!(
            waiting
                .iter()
                .map(|(j, _)| j.opts.cached)
                .collect::<Vec<_>>(),
            [Some((g0, 0)), Some((g0, 0))]
        );
        assert!(
            waiting[1].0.opts.prefix.is_some(),
            "an unkeyed waiter is hashed once and keeps the key"
        );

        assert!(p.try_attach(0, &pr).unwrap().is_none());
        p.ensure_rows(0, 17).unwrap();
        assert_eq!(
            probe.generation(),
            g0,
            "attaching and mapping change nothing a probe matches"
        );
        p.publish(0, &pr, 4, |_va| Ok(())).unwrap();
        let g1 = probe.generation();
        assert_ne!(g1, g0);
        {
            let (mut c, _rc) = job(pr.clone(), None);
            c.0.opts.cached = Some((g1, 7));
            let mut current: std::collections::VecDeque<_> = [c].into_iter().collect();
            let _held = p.shared.inner.lock();
            refresh_cached_rows(&mut current, &probe); // rows at the current generation take no lock
            assert_eq!(current[0].0.opts.cached, Some((g1, 7)));
            assert!(current[0].0.opts.prefix.is_none(), "nor hash anything");
        }
        refresh_cached_rows(&mut waiting, &probe);
        assert_eq!(waiting[0].0.opts.cached, Some((g1, 16)));
        let locked = probe.rows_locked().rows(&pr, None);
        assert_eq!(locked, p.cached_rows(&pr));
    }

    /// Host time of one cache-aware admission pass over `n` waiters of `len`-token prompts:
    /// the per-waiter rehash-and-lock it replaced, against `refresh_cached_rows` with the cache
    /// unchanged and with it moved (handler keys present).
    /// `cargo test --release -p plowrt --features cuda --lib admission_pass_microbench -- --ignored --nocapture`
    #[test]
    #[ignore = "microbench; run with --ignored"]
    fn admission_pass_microbench() {
        use crate::serve::mux::{refresh_cached_rows, Job, JobOpts};
        let ops = Arc::new(MockVmm::default());
        let p = uniform_pool(ops.clone());
        let probe = p.prefix_probe().expect("prefix reuse");
        let pr = prompt(17);
        assert!(p.try_attach(0, &pr).unwrap().is_none());
        p.ensure_rows(0, 17).unwrap();
        p.publish(0, &pr, 4, |_va| Ok(())).unwrap();
        let median = |mut v: Vec<f64>| {
            v.sort_by(|a, b| a.total_cmp(b));
            v[v.len() / 2]
        };
        println!(
            "{:>5} {:>6} {:>12} {:>14} {:>12}",
            "n", "len", "rehash_us", "unchanged_us", "moved_us"
        );
        for (n, len) in [(128, 1024), (256, 2048), (512, 2048), (256, 8192)] {
            let mut keep = Vec::new();
            let mut waiting: std::collections::VecDeque<_> = (0..n)
                .map(|i| {
                    let (respond, rx) = crate::serve::stream::channel();
                    keep.push(rx);
                    let mut toks = prompt(len);
                    toks[len - 1] = i as u32;
                    let opts = JobOpts {
                        prefix: Some(probe.key(&toks)),
                        ..Default::default()
                    };
                    let job = Job {
                        prompt_ids: toks,
                        gen: Default::default(),
                        arrived: std::time::Instant::now(),
                        respond,
                        opts,
                    };
                    (job, std::time::Instant::now())
                })
                .collect();
            let time = |f: &mut dyn FnMut()| {
                median(
                    (0..15)
                        .map(|_| {
                            let t = std::time::Instant::now();
                            f();
                            t.elapsed().as_secs_f64() * 1e6
                        })
                        .collect(),
                )
            };
            let rehash = time(&mut || {
                let rows: Vec<u32> = waiting
                    .iter()
                    .map(|(j, _)| probe.cached_rows_keyed(&j.prompt_ids, None))
                    .collect();
                std::hint::black_box(rows);
            });
            refresh_cached_rows(&mut waiting, &probe);
            let unchanged = time(&mut || refresh_cached_rows(&mut waiting, &probe));
            let moved = time(&mut || {
                cache_changed(&p.shared);
                refresh_cached_rows(&mut waiting, &probe);
            });
            println!("{n:>5} {len:>6} {rehash:>12.1} {unchanged:>14.1} {moved:>12.1}");
        }
    }

    /// Boundary tree: an unseen lead's prompt end publishes anyway (the first conversation's
    /// turn 2 attaches it), least recently used: eviction takes it before any boundary that was
    /// published normally or attached, older cold ones first; an attach makes it ordinary.
    /// Other tailed kinds keep the gate.
    #[test]
    fn tree_publishes_a_first_sighting_prompt_end_cold() {
        let ops = Arc::new(MockVmm::default());
        let mut p = uniform_pool(ops.clone());
        p.enable_shared_publish();
        let warm = prompt(32);
        let first: Vec<u32> = warm.iter().map(|t| t + 1000).collect();
        let second: Vec<u32> = warm.iter().map(|t| t + 2000).collect();
        assert!(p.try_attach(0, &warm).unwrap().is_none());
        p.ensure_rows(1, 1).unwrap();
        assert!(p.try_attach(1, &warm).unwrap().is_none());
        p.ensure_rows(0, 32).unwrap();
        p.publish_at(0, &warm, 20, 4, |_| Ok(())).unwrap();
        p.begin_seq(0);
        p.begin_seq(1);
        for (i, pr) in [&first, &second].into_iter().enumerate() {
            p.ensure_rows(0, 1).unwrap();
            assert!(p.try_attach(0, pr).unwrap().is_none());
            p.ensure_rows(0, 32).unwrap();
            if i == 0 {
                p.publish_kind(0, pr, 23, Kind::CHECKPOINT, 4, |_| {
                    panic!("a first-sighting checkpoint keeps the gate")
                })
                .unwrap();
            }
            p.publish_at(0, pr, 20, 4, |_| Ok(())).unwrap();
            p.begin_seq(0);
        }
        assert_eq!(p.stats().publishes_skipped, 1, "the checkpoint only");
        assert_eq!(p.stats().publishes_prompt_end, 3);
        p.ensure_rows(1, 1).unwrap();
        assert_eq!(
            p.try_attach(1, &first)
                .unwrap()
                .expect("first conversation's turn 2 attaches")
                .rows,
            20
        );
        p.begin_seq(1);
        let tails = |p: &VmmKv| {
            let inner = p.shared.inner.lock();
            let mut t: Vec<u32> = inner
                .published
                .values()
                .flatten()
                .map(|snap| snap.tail[0])
                .collect();
            t.sort();
            t
        };
        let evict_snapshot = |p: &VmmKv| {
            let n = tails(p).len();
            while tails(p).len() == n {
                assert!(evict_one(&p.shared, &mut p.shared.inner.lock(), false));
            }
        };
        assert_eq!(tails(&p), vec![warm[16], first[16], second[16]]);
        evict_snapshot(&p);
        assert_eq!(
            tails(&p),
            vec![warm[16], first[16]],
            "the unattached cold boundary goes first, before the older normal one"
        );
        evict_snapshot(&p);
        assert_eq!(tails(&p), vec![first[16]], "an attach made it the newest");
    }

    /// The producer's turn-end touch of its cold first-sighting prompt end keeps it cold: under
    /// pressure it still goes before a boundary that was published normally.
    #[test]
    fn turn_end_touch_keeps_a_cold_prompt_end_cold() {
        let ops = Arc::new(MockVmm::default());
        let mut p = uniform_pool(ops.clone());
        p.enable_shared_publish();
        let warm = prompt(32);
        let unique: Vec<u32> = warm.iter().map(|t| t + 1000).collect();
        assert!(p.try_attach(0, &warm).unwrap().is_none());
        p.ensure_rows(1, 1).unwrap();
        assert!(p.try_attach(1, &warm).unwrap().is_none());
        p.ensure_rows(0, 32).unwrap();
        p.publish_at(0, &warm, 20, 4, |_| Ok(())).unwrap();
        p.begin_seq(0);
        p.begin_seq(1);
        p.ensure_rows(0, 1).unwrap();
        assert!(p.try_attach(0, &unique).unwrap().is_none());
        p.ensure_rows(0, 32).unwrap();
        p.publish_at(0, &unique, 20, 4, |_| Ok(())).unwrap();
        assert!(
            p.touch(0, &unique, 20, Kind::PROMPT_END),
            "the turn-end touch finds it"
        );
        p.begin_seq(0);
        assert!(evict_one(&p.shared, &mut p.shared.inner.lock(), false));
        assert_eq!(
            p.cached_rows(&unique),
            0,
            "the touched cold boundary goes first"
        );
        assert_eq!(p.cached_rows(&warm), 20);
    }

    /// A cold publish out of memory frees only other cold boundaries, and is skipped before
    /// it would take a boundary that was used.
    #[test]
    fn cold_publish_on_oom_takes_only_cold_boundaries() {
        let ops = Arc::new(MockVmm::default());
        let mut p = uniform_pool(ops.clone());
        p.enable_shared_publish();
        let warm = prompt(32);
        assert!(p.try_attach(0, &warm).unwrap().is_none());
        p.ensure_rows(1, 1).unwrap();
        assert!(p.try_attach(1, &warm).unwrap().is_none());
        p.ensure_rows(0, 32).unwrap();
        p.publish_at(0, &warm, 20, 4, |_| Ok(())).unwrap();
        p.begin_seq(0);
        p.begin_seq(1);
        let cold = |p: &VmmKv, add: u32| {
            let pr: Vec<u32> = warm.iter().map(|t| t + add).collect();
            p.ensure_rows(0, 1).unwrap();
            assert!(p.try_attach(0, &pr).unwrap().is_none());
            p.ensure_rows(0, 32).unwrap();
            let r = p.publish_at(0, &pr, 20, 4, |_| Ok(()));
            p.begin_seq(0);
            (pr, r)
        };
        ops.fail_allocs.store(1, Ordering::SeqCst);
        let (x, r) = cold(&p, 1000);
        assert!(
            matches!(r, Err(RuntimeError::Oom(_))),
            "no cold victim: skipped"
        );
        assert_eq!(p.cached_rows(&warm), 20);
        assert!(p.cached_rows(&x) < 20, "x unpublished");
        let (y, r) = cold(&p, 2000);
        r.unwrap();
        assert_eq!(p.cached_rows(&y), 20);
        ops.fail_allocs.store(1, Ordering::SeqCst);
        let (z, r) = cold(&p, 3000);
        r.unwrap();
        assert_eq!(p.cached_rows(&z), 20);
        assert!(p.cached_rows(&y) < 20, "the older cold boundary made room");
        assert_eq!(p.cached_rows(&warm), 20, "the used one stays");
        policy::check_tree(&p.shared.inner.lock());
    }

    /// The second prompt sharing a 300-row head with a recent one names the shared end
    /// (32-row aligned); a short common head names nothing.
    #[test]
    fn share_rows_names_where_a_recent_prompt_diverges() {
        let ops = Arc::new(MockVmm::default());
        let p = uniform_pool(ops);
        let head = prompt(300);
        let with = |tail: u32| -> Vec<u32> {
            head.iter()
                .copied()
                .chain((0..40).map(|i| tail + i))
                .collect()
        };
        assert!(p.try_attach(0, &with(100_000)).unwrap().is_none());
        assert_eq!(p.share_rows(0), 0);
        p.begin_seq(0);
        assert!(p.try_attach(1, &with(200_000)).unwrap().is_none());
        assert_eq!(p.share_rows(1), 288);
        p.begin_seq(1);
        assert!(p.try_attach(1, &prompt(100)).unwrap().is_none());
        assert_eq!(
            p.share_rows(1),
            0,
            "a 100-row common head is below SHARE_MIN_ROWS"
        );
    }

    /// A burst of prompts sharing a system prompt far below their prompt ends: later ones wait
    /// for the prefilling owner's shared-prefix boundary instead of each recomputing it.
    #[test]
    fn inflight_prefix_waits_for_the_owners_shared_prefix_end() {
        let geo = VmmGeometry {
            max_ctx: 512,
            ..uniform_pool(Arc::new(MockVmm::default()))
                .geometry()
                .clone()
        };
        let p = VmmKv::new(Arc::new(MockVmm::default()), geo, 64, 0).expect("pool");
        let head = prompt(300);
        let with = |tail: u32| -> Vec<u32> {
            head.iter()
                .copied()
                .chain((0..40).map(|i| tail + i))
                .collect()
        };
        let (a, b) = (with(100_000), with(200_000));
        assert!(p.try_attach(0, &a).unwrap().is_none());
        assert_eq!(p.share_rows(0), 0, "no recent prompt yet");
        assert_eq!(
            p.inflight_prefix(1, &b, 16, &[296]),
            None,
            "the owner passed the shared end"
        );
        assert_eq!(p.share_rows(0), 0);
        assert_eq!(p.inflight_prefix(1, &b, 16, &[0]), Some((0, 288)));
        assert_eq!(
            p.share_rows(0),
            288,
            "the owner now publishes where the prompts diverge"
        );
        p.ensure_rows(0, 340).unwrap();
        p.publish_at(0, &a, 288, 4, |_| Ok(())).unwrap();
        assert_eq!(
            p.inflight_prefix(1, &b, 16, &[288]),
            None,
            "the boundary is attachable now"
        );
        p.ensure_rows(1, 1).unwrap();
        assert_eq!(p.try_attach(1, &b).unwrap().unwrap().rows, 288);

        // Prompts shorter than one KV block (FP8 KV on H100: 4096-row blocks).
        let geo = VmmGeometry {
            max_ctx: 2048,
            ..uniform_pool(Arc::new(MockVmm::default()))
                .geometry()
                .clone()
        };
        let p = VmmKv::new(Arc::new(MockVmm::default()), geo, 64 << 10, 0).expect("pool");
        assert!(p.block_rows() as usize > a.len());
        assert!(p.try_attach(0, &a).unwrap().is_none());
        assert_eq!(p.inflight_prefix(1, &b, 16, &[0]), Some((0, 288)));
    }

    /// An admission check that finds no owner to wait on must not count the prompt: its own
    /// attach does, and a double count let every prompt pass the gate on its first sighting.
    /// (A prompt end publishes on the first sighting anyway, cold; a checkpoint does not.)
    #[test]
    fn inflight_check_without_an_owner_leaves_the_sighting_to_the_attach() {
        let ops = Arc::new(MockVmm::default());
        let mut p = pool(ops);
        p.enable_shared_publish();
        let pr = prompt(21);
        assert_eq!(p.inflight_prefix(0, &pr, u32::MAX, &[]), None);
        p.begin_seq(0);
        assert!(p.try_attach(0, &pr).unwrap().is_none());
        p.ensure_rows(0, 21).unwrap();
        p.publish_kind(0, &pr, 20, Kind::CHECKPOINT, 4, |_| panic!("counted twice"))
            .unwrap();
        assert_eq!(p.stats().publishes_skipped, 1);
    }

    /// Attach-then-abort cycles (client disconnects mid-prefill) must return
    /// every block: live count settles back to the cache-held baseline no
    /// matter how many times the storm spins.
    #[test]
    fn cancel_storm_leaks_nothing() {
        let ops = Arc::new(MockVmm::default());
        let p = pool(ops.clone());
        let pr = prompt(17);
        assert!(p.try_attach(0, &pr).unwrap().is_none());
        p.ensure_rows(0, 17).unwrap();
        p.publish(0, &pr, 128, |_va| Ok(())).unwrap();
        p.begin_seq(0);
        let baseline = p.stats().blocks_live;
        for i in 0..50usize {
            let seq = i % 2;
            p.ensure_rows(seq, 1).unwrap(); // begin_slot's row-0 pre-map
            p.try_attach(seq, &pr).unwrap().expect("cached prefix");
            p.begin_seq(seq); // abort before prefill completes
        }
        assert_eq!(
            p.stats().blocks_live,
            baseline,
            "attach/abort cycles leaked physical blocks"
        );
    }

    /// A driver map failure mid-attach (window 2 of 4 mappings in) must
    /// unwind the borrower to an EMPTY window — a half-mapped window that
    /// still claims `rows` would read unmapped VA on the next decode step —
    /// and must not poison the cache: the same attach succeeds on retry.
    #[test]
    fn attach_map_failure_unwinds_to_empty_window() {
        let ops = Arc::new(MockVmm::default());
        let p = pool(ops.clone());
        let pr = prompt(17);
        assert!(p.try_attach(0, &pr).unwrap().is_none());
        p.ensure_rows(0, 17).unwrap();
        p.publish(0, &pr, 128, |_va| Ok(())).unwrap();

        p.ensure_rows(1, 1).unwrap();
        let live = p.stats().blocks_live;
        let unmaps_before = ops.unmaps.load(Ordering::SeqCst);
        ops.fail_maps.store(3, Ordering::SeqCst); // 2 maps land, the 3rd fails
        assert!(p.try_attach(1, &pr).is_err());
        assert_eq!(
            p.mapped_rows(1),
            0,
            "failed attach must leave an empty window"
        );
        assert_eq!(
            p.stats().blocks_live,
            live - 2,
            "only the displaced row-0 private blocks may go"
        );
        // Exact-range contract (device/cuda.rs): unmap ONLY what was mapped —
        // the 2 displaced row-0 blocks plus the 2 maps that landed, never the
        // 2 slots whose maps failed.
        assert_eq!(
            ops.unmaps.load(Ordering::SeqCst) - unmaps_before,
            4,
            "unwind must unmap exactly the displaced + successfully-mapped ranges"
        );

        p.ensure_rows(1, 1).unwrap();
        let a = p.try_attach(1, &pr).unwrap().expect("retry must hit");
        assert_eq!(a.rows, 16);
        assert_eq!(p.mapped_rows(1), 16);
    }

    /// Multi-turn: after decode extends a sequence past its prompt, a second
    /// publish with prompt+generated tokens must make the GENERATED blocks
    /// attachable — the follow-up turn embedding this turn's output pays
    /// only for its new input.
    #[test]
    fn tail_publish_extends_the_attachable_prefix() {
        let ops = Arc::new(MockVmm::default());
        let p = pool(ops.clone());
        let pr = prompt(17); // prompt: 2 whole blocks
        assert!(p.try_attach(0, &pr).unwrap().is_none());
        p.ensure_rows(0, 17).unwrap();
        p.publish(0, &pr, 128, |_va| Ok(())).unwrap();

        // Decode extends the same slot to 24 rows (3 whole blocks); the tail
        // publish at sequence end covers prompt + generated.
        let full = prompt(24); // prompt(n) streams are prefix-consistent
        p.ensure_rows(0, 24).unwrap();
        p.publish(0, &full, 128, |_va| Ok(())).unwrap();
        p.begin_seq(0);

        // Turn 2: the next prompt embeds the whole first turn. All 3 blocks
        // attach — including the generated one.
        let mut pr2 = prompt(24);
        pr2.push(999);
        p.ensure_rows(1, 1).unwrap();
        let a = p
            .try_attach(1, &pr2)
            .unwrap()
            .expect("generated blocks attach");
        assert_eq!(a.rows, 24);
    }

    #[test]
    fn inflight_prefix_names_the_prefilling_owner_until_its_publish_lands() {
        let ops = Arc::new(MockVmm::default());
        let p = pool(ops);
        let a = prompt(17); // two whole blocks and a tail
        assert!(p.try_attach(0, &a).unwrap().is_none());
        let mut b = prompt(16);
        b.extend([901, 902]);
        assert_eq!(p.inflight_prefix(1, &b, u32::MAX, &[]), Some((0, 16)));
        let mut c = prompt(8);
        c.extend((0..9).map(|i| 700 + i));
        assert_eq!(
            p.inflight_prefix(1, &c, u32::MAX, &[]),
            Some((0, 8)),
            "shares the first block only"
        );
        let d: Vec<u32> = (0..17).map(|i| 100_000 + i).collect();
        assert_eq!(
            p.inflight_prefix(1, &d, u32::MAX, &[]),
            None,
            "nothing shared"
        );
        assert_eq!(
            p.inflight_prefix(1, &prompt(8), u32::MAX, &[]),
            None,
            "no row left to recompute"
        );
        assert_eq!(
            p.inflight_prefix(0, &b, u32::MAX, &[]),
            None,
            "never waits on itself"
        );
        // The owner's rings keep 4 rows behind its 17-row prompt end: it can publish the
        // boundary at 16 but not the one at 8.
        assert_eq!(p.inflight_prefix(1, &b, 4, &[]), Some((0, 16)));
        assert_eq!(
            p.inflight_prefix(1, &c, 4, &[]),
            None,
            "the shared boundary is unpublishable"
        );

        p.ensure_rows(0, 17).unwrap();
        p.publish(0, &a, 128, |_| Ok(())).unwrap();
        p.prefill_done(0);
        assert_eq!(
            p.inflight_prefix(1, &b, u32::MAX, &[]),
            None,
            "the checkpoint is attachable now"
        );
        p.ensure_rows(1, 1).unwrap();
        assert_eq!(p.try_attach(1, &b).unwrap().unwrap().rows, 16);
    }

    #[test]
    fn inflight_prefix_clears_when_the_owner_retires_without_publishing() {
        let ops = Arc::new(MockVmm::default());
        let p = pool(ops);
        let a = prompt(17);
        assert!(p.try_attach(0, &a).unwrap().is_none());
        let mut b = prompt(16);
        b.push(901);
        assert_eq!(p.inflight_prefix(1, &b, u32::MAX, &[]), Some((0, 16)));
        p.begin_seq(0); // cancelled mid-prefill
        assert_eq!(p.inflight_prefix(1, &b, u32::MAX, &[]), None);
    }

    #[test]
    fn inflight_wait_counts_as_a_sighting_for_shared_publish() {
        let ops = Arc::new(MockVmm::default());
        // The uniform pool's geometry with room past one 32-token lead.
        let geo = VmmGeometry {
            full_layers: vec![0, 1],
            kvh_full: 1,
            hd_full: 4,
            slide_layers: vec![],
            kvh_slide: 1,
            hd_slide: 4,
            window: 0,
            elem: 2,
            elem_slide: 2,
            max_ctx: 64,
            batch: 2,
        };
        let mut p = VmmKv::new(ops, geo, 64, 0).expect("pool");
        p.enable_shared_publish();
        let a = prompt(41); // five whole blocks and a tail
        assert!(p.try_attach(0, &a).unwrap().is_none());
        let mut b = prompt(32);
        b.push(901);
        assert_eq!(p.inflight_prefix(1, &b, u32::MAX, &[]), Some((0, 32)));
        p.ensure_rows(0, 41).unwrap();
        // The engine publishes every whole-block boundary below the prompt end, then the end.
        p.publish_at(0, &a, 32, 4, |_| Ok(())).unwrap();
        p.publish_at(0, &a, 40, 4, |_| Ok(())).unwrap();
        p.publish_at(0, &a, 36, 4, |_| Ok(())).unwrap();
        assert_eq!(
            p.stats().publishes_skipped,
            0,
            "the waiter's sighting publishes the tailed end"
        );
        p.prefill_done(0);
        p.ensure_rows(1, 1).unwrap();
        assert_eq!(p.try_attach(1, &b).unwrap().unwrap().rows, 32);
    }

    /// A conversation's prompt end inside a block is its next turn's attach point, without
    /// `X-Session-Id` too: the older whole-block checkpoint under it is retired structurally
    /// once the prompt end continues it, and the blocks stay.
    /// AMD's shared prefix under the boundary tree: a chunk end below the prompt end is a
    /// shared end, so the prompt end continuing it does not retire it; it stays while an attach
    /// holds it, survives pressure while it is the most recently used, and is an ordinary LRU
    /// victim once idle.
    #[test]
    fn shared_chunk_end_is_kept_while_used_and_evicted_by_lru_when_idle() {
        let ops = Arc::new(MockVmm::default());
        let p = pool_with_cap(ops, 512);
        let a = prompt(17);
        p.try_attach(0, &a).unwrap();
        p.ensure_rows(0, 17).unwrap();
        p.publish_kind(0, &a, 8, Kind::SHARED_END, 48, |_| Ok(()))
            .unwrap();
        p.publish_at(0, &a, 16, 48, |_| Ok(())).unwrap();
        p.begin_seq(0);
        assert_eq!(p.stats().snapshots_retired, 0);
        let mut b = a[..8].to_vec();
        b.extend((0..9).map(|i| 900 + i));
        let hit = p.try_attach(1, &b).unwrap().expect("chunk end attachable");
        assert_eq!(hit.rows, 8);
        // Unique prompts push the pool past its cap while seq 1 still holds the chunk end.
        let mut ever_evicted = 0;
        for first in 100..110u32 {
            let mut u = prompt(17);
            u[0] = first;
            p.begin_seq(0);
            p.try_attach(0, &u).unwrap();
            p.ensure_rows(0, 17).unwrap();
            p.publish_at(0, &u, 16, 48, |_| Ok(())).unwrap();
            ever_evicted = p.stats().snapshots_evicted;
        }
        p.begin_seq(0);
        assert!(ever_evicted > 0, "no pressure");
        assert_eq!(p.cached_rows(&b), 8, "held chunk end evicted");
        p.finish_attach(1);
        p.begin_seq(1);
        for first in 200..210u32 {
            let mut u = prompt(17);
            u[0] = first;
            p.begin_seq(0);
            p.try_attach(0, &u).unwrap();
            p.ensure_rows(0, 17).unwrap();
            p.publish_at(0, &u, 16, 48, |_| Ok(())).unwrap();
        }
        p.begin_seq(0);
        assert_eq!(p.cached_rows(&b), 0, "idle chunk end outlived LRU pressure");
        assert!(p.stats().cache_bytes <= 512);
        policy::check_tree(&p.shared.inner.lock());
    }

    /// A shared end that served two attaches is shielded like a session inside its TTL: idle
    /// unique prompts push the pool past its cap, and it stays while any unshielded boundary
    /// is left to evict.
    #[test]
    fn shared_end_in_use_outlives_unshielded_boundaries_under_pressure() {
        let ops = Arc::new(MockVmm::default());
        let p = pool_with_cap(ops, 512);
        let a = prompt(17);
        p.try_attach(0, &a).unwrap();
        p.ensure_rows(0, 17).unwrap();
        p.publish_kind(0, &a, 8, Kind::SHARED_END, 48, |_| Ok(()))
            .unwrap();
        p.begin_seq(0);
        let mut b = a[..8].to_vec();
        b.extend((0..9).map(|i| 900 + i));
        for _ in 0..2 {
            assert_eq!(p.try_attach(1, &b).unwrap().expect("shared end").rows, 8);
            p.finish_attach(1);
            p.begin_seq(1);
        }
        let mut ever_evicted = 0;
        for first in 100..120u32 {
            let mut u = prompt(17);
            u[0] = first;
            p.begin_seq(0);
            p.try_attach(0, &u).unwrap();
            p.ensure_rows(0, 17).unwrap();
            p.publish_at(0, &u, 16, 48, |_| Ok(())).unwrap();
            ever_evicted = p.stats().snapshots_evicted;
        }
        p.begin_seq(0);
        assert!(ever_evicted > 0, "no pressure");
        assert_eq!(
            p.cached_rows(&b),
            8,
            "shared end in use evicted under pressure"
        );
        assert!(p.stats().cache_bytes <= 512);
        policy::check_tree(&p.shared.inner.lock());
    }

    struct NoopBlocks;
    impl SnapBlocks for NoopBlocks {
        fn release(&self, _handle: u64) {}
        fn spill(&self, _handle: u64) -> SpillOutcome {
            SpillOutcome::HostFull
        }
        fn restore(&self, _handle: u64) -> Result<bool> {
            Ok(true)
        }
        fn reap(&self) {}
        fn pending_spill_bytes(&self) -> u64 {
            0
        }
        fn shrink(&self, _bytes: u64) -> u64 {
            0
        }
    }

    /// Prefix mode: a publish takes no block references and an attach multi-maps nothing;
    /// the boundary is found by its radix node and hands back the store handle.
    #[test]
    fn prefix_mode_publishes_and_attaches_without_multi_mapping() {
        let ops = Arc::new(MockVmm::default());
        let p = pool(ops.clone());
        p.enable_block_store(Arc::new(NoopBlocks), true);
        let a = prompt(17);
        p.try_attach(0, &a).unwrap();
        p.ensure_rows(0, 17).unwrap();
        p.publish_blocks(0, &a, 16, Kind::PROMPT_END, || Ok((7, 100)))
            .unwrap();
        assert_eq!(p.stats().cache_blocks, 0, "no shared block references");
        p.begin_seq(0);
        let maps = ops.maps.load(Ordering::SeqCst);
        let hit = p.try_attach(1, &a).unwrap().expect("hit");
        assert_eq!((hit.rows, hit.blocks), (16, Some(7)));
        assert_eq!(
            ops.maps.load(Ordering::SeqCst),
            maps,
            "nothing multi-mapped"
        );
        p.ensure_rows(1, 17).unwrap();
        assert!(
            ops.maps.load(Ordering::SeqCst) > maps,
            "the slot grows its own blocks"
        );
        p.finish_attach(1);
        policy::check_tree(&p.shared.inner.lock());
    }

    /// Counts shrink requests and grants each in full.
    #[derive(Default)]
    struct ShrinkBlocks {
        shrinks: AtomicU64,
    }
    impl SnapBlocks for ShrinkBlocks {
        fn release(&self, _handle: u64) {}
        fn spill(&self, _handle: u64) -> SpillOutcome {
            SpillOutcome::HostFull
        }
        fn restore(&self, _handle: u64) -> Result<bool> {
            Ok(true)
        }
        fn reap(&self) {}
        fn pending_spill_bytes(&self) -> u64 {
            0
        }
        fn shrink(&self, bytes: u64) -> u64 {
            self.shrinks.fetch_add(1, Ordering::SeqCst);
            bytes
        }
    }

    /// A slot block the driver cannot create asks the store for memory before any boundary
    /// is evicted: evicting only feeds the store's reclaim list, which frees nothing.
    #[test]
    fn slot_growth_oom_shrinks_the_store_before_evicting_a_boundary() {
        let ops = Arc::new(MockVmm::default());
        let p = pool(ops.clone());
        let hook = Arc::new(ShrinkBlocks::default());
        p.enable_block_store(hook.clone(), true);
        let a = prompt(17);
        p.try_attach(0, &a).unwrap();
        p.ensure_rows(0, 17).unwrap();
        p.publish_blocks(0, &a, 16, Kind::PROMPT_END, || Ok((7, 100)))
            .unwrap();
        let hit = p.try_attach(1, &a).unwrap().expect("hit");
        assert_eq!(hit.rows, 16);
        ops.fail_creates.store(1, Ordering::SeqCst);
        p.ensure_rows(1, 17).unwrap();
        assert_eq!(
            hook.shrinks.load(Ordering::SeqCst),
            1,
            "one shrink for the failed create"
        );
        let st = p.stats();
        assert_eq!(
            (st.snapshots_live, st.nodes_evicted),
            (1, 0),
            "nothing evicted"
        );
        p.finish_attach(1);
        policy::check_tree(&p.shared.inner.lock());
    }

    /// Spills every boundary it is asked to.
    struct SpillBlocks;
    impl SnapBlocks for SpillBlocks {
        fn release(&self, _handle: u64) {}
        fn spill(&self, _handle: u64) -> SpillOutcome {
            SpillOutcome::Spilled
        }
        fn restore(&self, _handle: u64) -> Result<bool> {
            Ok(true)
        }
        fn reap(&self) {}
        fn pending_spill_bytes(&self) -> u64 {
            0
        }
        fn shrink(&self, _bytes: u64) -> u64 {
            0
        }
    }

    /// A host-resident store boundary occupies no device bytes: device pressure spills the
    /// used device boundary instead of first evicting the cold host one (the pool's own tier
    /// did that to free a host slot; the store's host cap is enforced at the spill).
    #[test]
    fn device_pressure_keeps_host_resident_store_boundaries() {
        let ops = Arc::new(MockVmm::default());
        let p = pool(ops.clone());
        p.enable_block_store(Arc::new(SpillBlocks), true);
        let a = prompt(17);
        p.try_attach(0, &a).unwrap();
        p.ensure_rows(0, 17).unwrap();
        p.publish_blocks(0, &a, 16, Kind::PROMPT_END, || Ok((7, 100)))
            .unwrap();
        p.begin_seq(0);
        assert!(p.reclaim_one(), "a (cold) spills");
        assert_eq!(p.stats().host_snapshots, 1);
        let b: Vec<u32> = (500..517).collect();
        p.try_attach(0, &b).unwrap();
        p.ensure_rows(0, 17).unwrap();
        p.publish_blocks(0, &b, 16, Kind::PROMPT_END, || Ok((8, 100)))
            .unwrap();
        p.begin_seq(0);
        let hit = p.try_attach(1, &b).unwrap().expect("hit");
        assert_eq!(hit.rows, 16, "b is used once: no longer cold");
        p.finish_attach(1);
        p.begin_seq(1);
        assert!(p.reclaim_one(), "b spills; the host boundary a stays");
        let st = p.stats();
        assert_eq!((st.host_snapshots, st.snapshots_live), (2, 2));
        assert_eq!(p.cached_rows(&a), 16);
        policy::check_tree(&p.shared.inner.lock());
    }

    /// With every store boundary on the host, device pressure has nothing to take: the radix
    /// leaf fallback must not drop host-resident boundaries (it freed no device bytes and emptied
    /// the host tier, one leaf per retry of a refused publish).
    #[test]
    fn reclaim_never_drops_host_resident_store_boundaries() {
        let ops = Arc::new(MockVmm::default());
        let p = pool(ops.clone());
        p.enable_block_store(Arc::new(SpillBlocks), true);
        for (i, base) in [0u32, 500].into_iter().enumerate() {
            let t: Vec<u32> = (base..base + 17).collect();
            p.try_attach(0, &t).unwrap();
            p.ensure_rows(0, 17).unwrap();
            p.publish_blocks(0, &t, 16, Kind::PROMPT_END, || Ok((7 + i as u64, 100)))
                .unwrap();
            p.begin_seq(0);
        }
        assert!(p.reclaim_one());
        assert!(p.reclaim_one());
        assert_eq!(p.stats().host_snapshots, 2);
        assert!(!p.reclaim_one(), "nothing on the device");
        let st = p.stats();
        assert_eq!((st.snapshots_live, st.nodes_evicted), (2, 0));
        assert_eq!(p.cached_rows(&(500..517).collect::<Vec<u32>>()), 16);
        policy::check_tree(&p.shared.inner.lock());
    }

    /// Spill-ahead moves the LRU device boundary to the host before any allocation needs
    /// the bytes; the boundary stays attachable; nothing on the device left = nothing spilled.
    #[test]
    fn spill_ahead_moves_the_lru_device_boundary_to_the_host() {
        let ops = Arc::new(MockVmm::default());
        let p = pool(ops.clone());
        assert!(!p.spill_ahead_one(), "no block store");
        p.enable_block_store(Arc::new(SpillBlocks), true);
        let a = prompt(17);
        p.try_attach(0, &a).unwrap();
        p.ensure_rows(0, 17).unwrap();
        p.publish_blocks(0, &a, 16, Kind::PROMPT_END, || Ok((7, 100)))
            .unwrap();
        p.begin_seq(0);
        let b: Vec<u32> = (500..517).collect();
        p.try_attach(0, &b).unwrap();
        p.ensure_rows(0, 17).unwrap();
        p.publish_blocks(0, &b, 16, Kind::PROMPT_END, || Ok((8, 100)))
            .unwrap();
        p.begin_seq(0);
        assert!(p.spill_ahead_one());
        let st = p.stats();
        assert_eq!((st.host_snapshots, st.snapshots_live), (1, 2));
        assert_eq!(
            p.cached_rows(&a),
            16,
            "a (the LRU) is on the host, still attachable"
        );
        assert!(p.spill_ahead_one());
        assert!(!p.spill_ahead_one(), "nothing left on the device");
        assert_eq!(p.stats().host_snapshots, 2);
        policy::check_tree(&p.shared.inner.lock());
    }

    /// P0 #5: when a host tier is armed, `demote_expired` demotes expired session boundaries to
    /// the cold LRU band instead of hard-deleting them, so idle host RAM retains them.
    #[test]
    fn demote_expired_preserves_host_tier_boundaries_in_cold_band() {
        let ops = Arc::new(MockVmm::default());
        let p = pool(ops.clone());
        p.enable_block_store(Arc::new(SpillBlocks), true);
        p.shared.host_armed.store(true, Ordering::Release);
        let a = prompt(17);
        p.try_attach(0, &a).unwrap();
        p.hold_session(0, std::time::Duration::from_millis(10));
        p.ensure_rows(0, 17).unwrap();
        p.publish_blocks(0, &a, 16, Kind::PROMPT_END, || Ok((7, 100)))
            .unwrap();
        p.begin_seq(0);
        assert!(p.spill_ahead_one(), "spilled to host tier");
        assert_eq!(p.stats().host_snapshots, 1);
        std::thread::sleep(std::time::Duration::from_millis(20));
        // Force sweep by clearing `session_sweep` and invoking `begin_seq` -> `trim_cache`.
        p.shared.inner.lock().session_sweep = None;
        p.begin_seq(1);
        let st = p.stats();
        assert_eq!(st.session_demotions, 1);
        assert_eq!(
            st.host_snapshots, 1,
            "expired boundary must remain attachable in host tier"
        );
        assert_eq!(p.cached_rows(&a), 16, "still attachable after TTL");
        policy::check_tree(&p.shared.inner.lock());
    }

    /// P0 #2: when `SnapBlocks::restore` reports `Ok(false)` (device slab OOM left blocks on
    /// host), `VmmKv` keeps the boundary `BlockState::Host` instead of falsely marking it
    /// `Device` and corrupting `host_snapshots`.
    #[test]
    fn restore_oom_keeps_boundary_on_host_instead_of_marking_device() {
        struct OomRestoreBlocks;
        impl SnapBlocks for OomRestoreBlocks {
            fn release(&self, _handle: u64) {}
            fn spill(&self, _handle: u64) -> SpillOutcome {
                SpillOutcome::Spilled
            }
            fn restore(&self, _handle: u64) -> Result<bool> {
                Ok(false)
            }
            fn reap(&self) {}
            fn pending_spill_bytes(&self) -> u64 {
                0
            }
            fn shrink(&self, _bytes: u64) -> u64 {
                0
            }
        }
        let ops = Arc::new(MockVmm::default());
        let p = pool(ops.clone());
        p.enable_block_store(Arc::new(OomRestoreBlocks), true);
        let a = prompt(17);
        p.try_attach(0, &a).unwrap();
        p.ensure_rows(0, 17).unwrap();
        p.publish_blocks(0, &a, 16, Kind::PROMPT_END, || Ok((7, 100)))
            .unwrap();
        p.begin_seq(0);
        assert!(p.spill_ahead_one());
        assert_eq!(p.stats().host_snapshots, 1);
        // Prefetch restore gets `Ok(false)`: boundary stays Host, stats stay honest.
        let snap_id = *p
            .shared
            .inner
            .lock()
            .by_id
            .keys()
            .next()
            .expect("published snap");
        assert!(restore_snapshot_blocks(&p.shared, snap_id));
        assert_eq!(p.stats().host_snapshots, 1);
        assert_eq!(p.stats().snapshots_restored, 0);
        // Attach still succeeds (gathers remaining blocks in-place) while keeping Host state.
        let hit = p.try_attach(1, &a).unwrap().expect("hit");
        assert_eq!(hit.rows, 16);
        assert_eq!(p.stats().host_snapshots, 1);
        p.finish_attach(1);
        policy::check_tree(&p.shared.inner.lock());
    }

    /// A `SpillOutcome::Busy` boundary must never trigger `host_lru` evictions or
    /// `spill_fallbacks`; `spill_ahead_one` skips it and spills the next LRU candidate.
    #[test]
    fn busy_spill_never_evicts_host_boundaries() {
        struct BusyHandle2;
        impl SnapBlocks for BusyHandle2 {
            fn release(&self, _handle: u64) {}
            fn spill(&self, handle: u64) -> SpillOutcome {
                if handle == 2 {
                    SpillOutcome::Busy
                } else {
                    SpillOutcome::Spilled
                }
            }
            fn restore(&self, _handle: u64) -> Result<bool> {
                Ok(true)
            }
            fn reap(&self) {}
            fn pending_spill_bytes(&self) -> u64 {
                0
            }
            fn shrink(&self, _bytes: u64) -> u64 {
                0
            }
        }
        let ops = Arc::new(MockVmm::default());
        let p = pool(ops.clone());
        p.enable_block_store(Arc::new(BusyHandle2), true);
        let p1 = prompt(17);
        let p2: Vec<u32> = (100..117).collect();
        let p3: Vec<u32> = (200..217).collect();
        for (toks, h) in [(p1, 1u64), (p2, 2u64), (p3, 3u64)] {
            p.try_attach(0, &toks).unwrap();
            p.ensure_rows(0, 17).unwrap();
            p.publish_blocks(0, &toks, 16, Kind::PROMPT_END, || Ok((h, 100)))
                .unwrap();
            p.begin_seq(0);
        }
        // First spill moves handle 1 to host.
        assert!(p.spill_ahead_one());
        assert_eq!(p.stats().host_snapshots, 1);
        // Next LRU is handle 2 (Busy): must NOT evict handle 1 from host; must skip to handle 3!
        assert!(p.spill_ahead_one());
        let st = p.stats();
        assert_eq!(
            st.host_evictions, 0,
            "busy spill must never evict host boundaries"
        );
        assert_eq!(
            st.spill_fallbacks, 0,
            "busy spill is not a host-full fallback"
        );
        assert_eq!(
            st.host_snapshots, 2,
            "handle 1 stays on host and handle 3 spilled"
        );
        policy::check_tree(&p.shared.inner.lock());
    }

    /// Real `host_tier_default` and `eff_headroom` derivations verified against Lean `kv_budget.v1`.
    #[test]
    #[ignore = "requires built plow_verify; CPU-only"]
    fn kv_budget_host_default_satisfies_lean_model() {
        let gib = 1024u64 * 1024 * 1024;
        let mib = 1024u64 * 1024;
        let mem_total = 256 * gib;
        let mem_avail = 234 * gib;
        let host_cap = host_tier_default(mem_total, mem_avail);
        let payload = serde_json::json!({
            "schema": 1,
            "budgets": [
                {
                    "vram_total": 80 * gib,
                    "vram_weights": 28 * gib,
                    "vram_floor": 3200 * mib,
                    "ring_slot_charge": 200 * mib,
                    "nominal_slots": 33,
                    "max_slots": 128,
                    "dev_cap": 40 * gib,
                    "mem_total": mem_total,
                    "mem_avail": mem_avail,
                    "host_cap": host_cap,
                    "spill_headroom": 2 * gib,
                    "inflight_cap": SPILL_AHEAD_INFLIGHT_BYTES
                },
                {
                    "vram_total": 80 * gib,
                    "vram_weights": 32 * gib,
                    "vram_floor": 3200 * mib,
                    "ring_slot_charge": 800 * mib,
                    "nominal_slots": 7,
                    "max_slots": 32,
                    "dev_cap": 6 * gib,
                    "mem_total": mem_total,
                    "mem_avail": mem_avail,
                    "host_cap": host_cap,
                    "spill_headroom": 2 * gib,
                    "inflight_cap": 1536 * mib
                }
            ]
        });
        let cert = lean_verify::call("kv_budget.v1", payload).unwrap();
        assert!(
            cert.ok,
            "Lean rejected kv_budget derivation: {:?}",
            cert.reason
        );
    }

    /// An arrival prefetch of a host-resident block-store boundary restores it through the
    /// store's hook (lock released) and marks it on the device; the attach then finds it there
    /// and a second prefetch does nothing.
    #[test]
    fn spill_ahead_keeps_a_quarter_headroom_while_restores_run() {
        let h = 2u64 << 30;
        assert!(spill_ahead_wanted(0, h - 1, h, false));
        assert!(!spill_ahead_wanted(0, h, h, false));
        assert!(!spill_ahead_wanted(0, h / 4, h, true));
        assert!(spill_ahead_wanted(0, h / 4 - 1, h, true));
        assert!(!spill_ahead_wanted(h / 8, h / 8, h, true));
        assert!(!spill_ahead_wanted(SPILL_AHEAD_INFLIGHT_BYTES, 0, h, false));
    }

    #[test]
    fn prefetch_restores_a_host_block_boundary_through_the_store() {
        #[derive(Default)]
        struct RestoreBlocks {
            restores: AtomicU64,
            in_flight: std::sync::atomic::AtomicBool,
        }
        impl SnapBlocks for RestoreBlocks {
            fn release(&self, _handle: u64) {}
            fn spill(&self, _handle: u64) -> SpillOutcome {
                SpillOutcome::Spilled
            }
            fn restore(&self, _handle: u64) -> Result<bool> {
                self.restores.fetch_add(1, Ordering::SeqCst);
                Ok(true)
            }
            fn restoring(&self, _handle: u64) -> bool {
                self.in_flight.load(Ordering::SeqCst)
            }
            fn reap(&self) {}
            fn pending_spill_bytes(&self) -> u64 {
                0
            }
            fn shrink(&self, _bytes: u64) -> u64 {
                0
            }
        }
        let ops = Arc::new(MockVmm::default());
        let p = pool(ops.clone());
        let hook = Arc::new(RestoreBlocks::default());
        p.enable_block_store(hook.clone(), true);
        let a = prompt(17);
        p.try_attach(0, &a).unwrap();
        p.ensure_rows(0, 17).unwrap();
        p.publish_blocks(0, &a, 16, Kind::PROMPT_END, || Ok((7, 100)))
            .unwrap();
        p.begin_seq(0);
        assert!(p.spill_ahead_one());
        assert_eq!(p.stats().host_snapshots, 1);
        let probe = p.prefix_probe().unwrap();
        let key = probe.key(&a);
        assert!(probe.prefetch(&a, Some(&key)));
        assert_eq!(hook.restores.load(Ordering::SeqCst), 1);
        let s = p.stats();
        assert_eq!(
            (s.host_prefetches, s.snapshots_restored, s.host_snapshots),
            (1, 1, 0)
        );
        assert!(!probe.prefetch(&a, Some(&key)), "on the device already");
        assert_eq!(
            hook.restores.load(Ordering::SeqCst),
            2,
            "a device boundary's shared host blocks are restored too"
        );
        // Admission holds the request while the store reports the restore in flight.
        assert!(!probe.restore_pending(&a, Some(&key)));
        hook.in_flight.store(true, Ordering::SeqCst);
        assert!(probe.restore_pending(&a, Some(&key)));
        assert!(
            !probe.restore_pending(&prompt(5), None),
            "a miss waits for nothing"
        );
        hook.in_flight.store(false, Ordering::SeqCst);
        assert_eq!(p.stats().restore_holds, 1);
        let hit = p.try_attach(1, &a).unwrap().expect("hit");
        assert_eq!((hit.rows, hit.blocks), (16, Some(7)));
        assert_eq!(
            hook.restores.load(Ordering::SeqCst),
            2,
            "found on the device"
        );
        p.finish_attach(1);
        policy::check_tree(&p.shared.inner.lock());
    }

    #[test]
    fn prompt_end_outlives_the_older_checkpoint_under_it() {
        let ops = Arc::new(MockVmm::default());
        let p = pool(ops);
        let a = prompt(21);
        p.try_attach(0, &a).unwrap();
        p.ensure_rows(0, 21).unwrap();
        p.publish_at(0, &a, 16, 48, |_| Ok(())).unwrap();
        p.publish_at(0, &a, 20, 48, |_| Ok(())).unwrap();
        p.begin_seq(0);
        let s = p.stats();
        assert_eq!((s.snapshot_bytes, s.snapshots_retired), (48, 1));
        assert_eq!((s.cache_blocks, s.nodes_evicted), (4, 0));
        let mut b = a[..20].to_vec();
        b.extend([900, 901, 902]);
        p.ensure_rows(1, 1).unwrap();
        assert_eq!(p.try_attach(1, &b).unwrap().unwrap().rows, 20);
    }

    /// The mock never changes `free_bytes`, like a real backend whose evicted blocks sit on
    /// the reclaimer's queue: one floor must not flush the whole cache.
    #[test]
    fn pressure_trim_credits_bytes_the_driver_has_not_freed_yet() {
        let ops = Arc::new(MockVmm::default());
        let mut p = pool_with_cap(ops.clone(), 1 << 20);
        p.enable_deferred_reclaim();
        let a = prompt(17);
        let c: Vec<u32> = a.iter().map(|t| t + 1).collect();
        for (seq, pr) in [(0, &a), (1, &c)] {
            p.try_attach(seq, pr).unwrap();
            p.ensure_rows(seq, 17).unwrap();
            p.publish(seq, pr, 48, |_| Ok(())).unwrap();
            p.begin_seq(seq);
        }
        p.sync_reclaim(); // the slots' stale columns are unmapped: the cache holds the only refs
        assert_eq!(p.stats().cache_blocks, 8);
        *ops.free_bytes.lock().unwrap() = Some(200);
        p.enable_pressure_eviction(300);
        p.release_prefix(1); // a trim: one prefix's 4 blocks (256) queued for release + 200 free
        assert_eq!(p.stats().eviction_units, 1);
        assert_eq!(p.stats().cache_blocks, 4, "the other prefix stays cached");
    }

    /// A commit outside the pool (a live ring) asks for `bytes` more than is free: the same trim
    /// evicts only until that is free or on its way, and reports whether it did.
    #[test]
    fn reclaim_above_floor_evicts_only_for_the_requested_bytes() {
        let ops = Arc::new(MockVmm::default());
        let mut p = pool_with_cap(ops.clone(), 1 << 20);
        p.enable_deferred_reclaim();
        let a = prompt(17);
        let c: Vec<u32> = a.iter().map(|t| t + 1).collect();
        for (seq, pr) in [(0, &a), (1, &c)] {
            p.try_attach(seq, pr).unwrap();
            p.ensure_rows(seq, 17).unwrap();
            p.publish(seq, pr, 48, |_| Ok(())).unwrap();
            p.begin_seq(seq);
        }
        p.sync_reclaim();
        assert!(
            !p.reclaim_above_floor(256),
            "no pressure floor: nothing to do"
        );
        *ops.free_bytes.lock().unwrap() = Some(400);
        p.enable_pressure_eviction(300);
        assert!(p.reclaim_above_floor(100), "one prefix (256 B) queued");
        assert_eq!(p.stats().eviction_units, 1);
        assert_eq!(p.stats().cache_blocks, 4, "the other prefix stays cached");
        // Each call asks beyond what is free now; the caller re-reads free memory in between.
        assert!(p.reclaim_above_floor(100));
        assert_eq!(p.stats().cache_blocks, 0);
        assert!(!p.reclaim_above_floor(100), "nothing left to give");
    }

    #[test]
    fn from_config_uniform_layers_fallback() {
        // No layer_types (Qwen/Llama-family config): every layer is full
        // attention, window 0. With layer_types (Gemma), sliding_window is
        // still required.
        let dir = std::env::temp_dir().join(format!("plow-vmm-cfg-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("config.json"),
            br#"{"num_hidden_layers": 3, "num_key_value_heads": 8, "head_dim": 128}"#,
        )
        .unwrap();
        let g = VmmGeometry::from_config(&dir, 4096, 2).expect("uniform fallback");
        assert_eq!(g.full_layers, vec![0, 1, 2]);
        assert!(g.slide_layers.is_empty());
        assert_eq!(g.window, 0);
        assert_eq!((g.kvh_full, g.hd_full), (8, 128));

        // Gemma-style still needs sliding_window.
        std::fs::write(
            dir.join("config.json"),
            br#"{"layer_types": ["full_attention", "sliding_attention"],
                 "num_key_value_heads": 4, "head_dim": 256}"#,
        )
        .unwrap();
        assert!(
            VmmGeometry::from_config(&dir, 4096, 2).is_none(),
            "sliding layers without sliding_window must refuse"
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn from_config_muse_spark_text_config() {
        // Muse Spark: full (NoPE) attention every 4th layer from the last, 2048-window
        // sliding elsewhere, one GQA shape for both families.
        let dir = std::env::temp_dir().join(format!("plow-vmm-muse-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let layer_types: Vec<_> = (0..62u32)
            .map(|l| {
                if (61 - l).is_multiple_of(4) {
                    "full_attention"
                } else {
                    "sliding_attention"
                }
            })
            .collect();
        let cfg = serde_json::json!({
            "model_type": "muse_spark",
            "text_config": {
                "model_type": "muse_spark_text", "num_hidden_layers": 62,
                "num_key_value_heads": 16, "head_dim": 64, "sliding_window": 2048,
                "layer_types": layer_types
            }
        });
        std::fs::write(dir.join("config.json"), cfg.to_string()).unwrap();
        let g = VmmGeometry::from_config(&dir, 4096, 2).expect("muse_spark geometry");
        assert_eq!(g.full_layers, (1..62).step_by(4).collect::<Vec<u32>>());
        assert_eq!(g.slide_layers.len(), 46);
        assert_eq!(g.window, 2048);
        assert_eq!((g.kvh_full, g.hd_full), (16, 64));
        assert_eq!((g.kvh_slide, g.hd_slide), (16, 64));
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn frontier_growth_maps_whole_blocks() {
        let ops = Arc::new(MockVmm::default());
        let p = pool(ops.clone());
        p.ensure_rows(0, 20).unwrap(); // ceil(20/8) = 3 blocks × 2 tracks
        assert_eq!(p.mapped_rows(0), 24);
        assert_eq!(ops.creates.load(Ordering::SeqCst), 6);
        assert_eq!(p.stats().blocks_live, 6);
        // Idempotent below the frontier.
        p.ensure_rows(0, 10).unwrap();
        assert_eq!(ops.creates.load(Ordering::SeqCst), 6);
    }

    #[test]
    fn stale_premap_hint_cannot_recreate_a_released_window() {
        let ops = Arc::new(MockVmm::default());
        let p = pool(ops.clone());
        p.ensure_rows(0, 20).unwrap();
        let generation = p.shared.generation[0].load(Ordering::Acquire);
        p.begin_seq(0);
        assert_eq!(p.mapped_rows(0), 0);
        assert_eq!(p.stats().blocks_live, 0);
        ensure_rows(&p.shared, 0, 32, Some(generation)).unwrap();
        assert_eq!(p.mapped_rows(0), 0);
        assert_eq!(p.stats().blocks_live, 0);
        p.ensure_rows(0, 1).unwrap();
        ensure_rows(&p.shared, 0, 32, Some(generation)).unwrap();
        assert_eq!(p.mapped_rows(0), 8);
        let generation = p.shared.generation[0].load(Ordering::Acquire);
        ensure_rows(&p.shared, 0, 16, Some(generation)).unwrap();
        assert_eq!(p.mapped_rows(0), 16);
    }

    #[test]
    fn incomplete_mapping_column_can_be_retried_without_remapping_live_heads() {
        let ops = Arc::new(MockVmm::default());
        let p = uniform_pool(ops.clone());
        ops.fail_maps.store(2, Ordering::SeqCst);
        assert!(p.ensure_rows(0, 1).is_err());
        assert_eq!(p.mapped_rows(0), 0);
        assert_eq!(p.stats().blocks_live, 1);
        p.ensure_rows(0, 1).unwrap();
        assert_eq!(p.mapped_rows(0), 8);
        assert_eq!(p.stats().blocks_live, 4);
        assert_eq!(ops.maps.load(Ordering::SeqCst), 4);
        p.begin_seq(0);
        assert_eq!(p.stats().blocks_live, 0);
        assert_eq!(
            ops.maps.load(Ordering::SeqCst),
            ops.unmaps.load(Ordering::SeqCst)
        );
    }

    #[test]
    fn ensure_rows_unwinds_map_and_access_failures() {
        for fail_access in [false, true] {
            let ops = Arc::new(MockVmm::default());
            let p = uniform_pool(ops.clone());
            if fail_access {
                ops.fail_access.store(1, Ordering::SeqCst);
            } else {
                ops.fail_maps.store(1, Ordering::SeqCst);
            }

            assert!(p.ensure_rows(0, 1).is_err());
            assert_eq!(p.mapped_rows(0), 0);
            assert_eq!(p.stats().blocks_live, 0);
            assert_eq!(
                ops.maps.load(Ordering::SeqCst),
                ops.unmaps.load(Ordering::SeqCst),
                "every successful mapping must be unwound"
            );
            assert_eq!(
                ops.creates.load(Ordering::SeqCst),
                ops.releases.load(Ordering::SeqCst),
                "every created block must be released"
            );
        }
    }

    /// The engine's map-ahead is `ensure_rows(end + 1)` between a chunk's enqueue and drain,
    /// where `end` is the chunk's last written row. On a block boundary that maps one block per
    /// track — the block the following decode's `ensure_rows(frontier + 1)` would map — and the
    /// decode then makes no driver call. `uniform_pool`: 4 tracks (2 layers x K/V), block_rows 8,
    /// max_ctx 32.
    #[test]
    fn map_ahead_at_a_block_boundary_maps_the_next_block_once() {
        let ops = Arc::new(MockVmm::default());
        let p = uniform_pool(ops.clone());
        p.ensure_rows(0, 8).unwrap(); // the chunk: rows [0, 8)
        assert_eq!(ops.creates.load(Ordering::SeqCst), 4);
        assert_eq!(p.mapped_rows(0), 8);

        p.ensure_rows(0, 9).unwrap(); // map-ahead under the drain
        assert_eq!(ops.creates.load(Ordering::SeqCst), 8);
        assert_eq!(ops.maps.load(Ordering::SeqCst), 8);
        assert_eq!(p.mapped_rows(0), 16);
        assert_eq!(
            p.stats().blocks_live,
            8,
            "exactly one block per track ahead of the chunk"
        );

        // The same tick's decode, then the next chunk's prefill_prepare: both free.
        p.ensure_rows(0, 9).unwrap();
        p.ensure_rows(0, 16).unwrap();
        assert_eq!(ops.creates.load(Ordering::SeqCst), 8);
        assert_eq!(ops.maps.load(Ordering::SeqCst), 8);
    }

    #[test]
    fn map_ahead_mid_block_and_at_max_ctx_maps_nothing() {
        let ops = Arc::new(MockVmm::default());
        let p = uniform_pool(ops.clone());
        p.ensure_rows(0, 5).unwrap();
        p.ensure_rows(0, 6).unwrap();
        assert_eq!(ops.creates.load(Ordering::SeqCst), 4);
        assert_eq!(p.mapped_rows(0), 8);

        p.ensure_rows(0, 32).unwrap();
        assert_eq!(ops.creates.load(Ordering::SeqCst), 16);
        p.ensure_rows(0, 33).unwrap(); // clamped: nothing past the reservation
        assert_eq!(ops.creates.load(Ordering::SeqCst), 16);
        assert_eq!(ops.maps.load(Ordering::SeqCst), 16);
        assert_eq!(p.mapped_rows(0), 32);
    }

    /// `--amd-kv-map-next-chunk`: under chunk [0, 16)'s drain the engine ensures the next
    /// chunk's rows [16, 32) rather than only row 16. That is exactly the set the next chunk's
    /// `prefill_prepare` and the same tick's decode would map, so both become frontier reads,
    /// no block is created that the one-row map-ahead run does not also create, and the slot
    /// never holds more than its plan covers. `uniform_pool`: 4 tracks, block_rows 8, max_ctx 32.
    #[test]
    fn map_ahead_of_the_next_chunk_moves_its_maps_without_adding_any() {
        // (prepare, map-ahead, decode) ensure_rows targets per chunk, as the engine issues them.
        let run = |next_chunk: bool| {
            let ops = Arc::new(MockVmm::default());
            let p = uniform_pool(ops.clone());
            let mut prepare_maps = Vec::new();
            for (c0, next_end) in [(0u32, Some(32u32)), (16, None)] {
                let end = c0 + 16;
                let before = ops.maps.load(Ordering::SeqCst);
                p.ensure_rows(0, end).unwrap();
                prepare_maps.push(ops.maps.load(Ordering::SeqCst) - before);
                let ahead = (end + 1).max(next_end.filter(|_| next_chunk).unwrap_or(0));
                p.ensure_rows(0, ahead).unwrap();
                assert!(p.mapped_rows(0) <= 32, "never past the plan's last row");
                let before = ops.maps.load(Ordering::SeqCst);
                p.ensure_rows(0, end + 1).unwrap();
                assert_eq!(
                    ops.maps.load(Ordering::SeqCst),
                    before,
                    "the decode maps nothing"
                );
            }
            (
                prepare_maps,
                ops.creates.load(Ordering::SeqCst),
                p.stats().blocks_live,
            )
        };
        let (control, control_creates, control_live) = run(false);
        let (ahead, ahead_creates, ahead_live) = run(true);
        assert_eq!(
            control,
            vec![8, 4],
            "the second chunk's prepare maps its second block"
        );
        assert_eq!(
            ahead,
            vec![8, 0],
            "with the next chunk mapped ahead it maps nothing"
        );
        assert_eq!((ahead_creates, ahead_live), (control_creates, control_live));
    }

    /// A refused map-ahead leaves the slot at its budget (no block beyond the frontier held)
    /// and the decode's backstop `ensure_rows` completes the block without over-mapping.
    #[test]
    fn refused_map_ahead_holds_the_budget_and_the_decode_finishes_it() {
        let ops = Arc::new(MockVmm::default());
        let mut p = uniform_pool(ops.clone());
        p.enable_block_recycling(64 * 8);
        p.ensure_rows(0, 8).unwrap();
        ops.fail_creates.store(1, Ordering::SeqCst);
        assert!(p.ensure_rows(0, 9).is_err());
        assert_eq!(p.mapped_rows(0), 8);
        assert_eq!(p.stats().blocks_live, 4);
        assert_eq!(
            ops.creates.load(Ordering::SeqCst) - ops.releases.load(Ordering::SeqCst),
            4,
            "no physical block is held beyond the chunk's rows"
        );

        p.ensure_rows(0, 9).unwrap();
        assert_eq!(p.mapped_rows(0), 16);
        assert_eq!(p.stats().blocks_live, 8);
        assert_eq!(ops.creates.load(Ordering::SeqCst), 8);

        // A retired slot's blocks recycle into the next slot's map-ahead: no driver create.
        p.begin_seq(0);
        assert_eq!(p.stats().blocks_pooled, 8);
        p.ensure_rows(1, 8).unwrap();
        p.ensure_rows(1, 9).unwrap();
        assert_eq!(ops.creates.load(Ordering::SeqCst), 8);
        assert_eq!(p.stats().blocks_reused, 8);
        assert_eq!(p.stats().blocks_pooled, 0);
    }

    #[test]
    fn attach_shares_blocks_without_new_creates() {
        let ops = Arc::new(MockVmm::default());
        let p = pool(ops.clone());
        let pr = prompt(17); // 2 whole blocks + 1-token tail

        // Owner: no cache yet, prefills privately, publishes 2 blocks.
        assert!(p.try_attach(0, &pr).unwrap().is_none());
        p.ensure_rows(0, 17).unwrap(); // 3 blocks × 2 tracks = 6 creates
        p.publish(0, &pr, 128, |_va| Ok(())).unwrap();
        assert_eq!(ops.creates.load(Ordering::SeqCst), 6);
        assert_eq!(p.stats().cache_blocks, 4); // 2 blocks × 2 tracks

        // Borrower: identical prompt attaches the 2 published blocks —
        // zero new physical blocks for the shared span (the dedup). The
        // engine pre-maps row 0 at begin_slot (idle-row garbage writes);
        // attach must displace that private block, not double-map over it.
        p.ensure_rows(1, 1).unwrap();
        let created_before = ops.creates.load(Ordering::SeqCst);
        let a = p.try_attach(1, &pr).unwrap().expect("published boundary");
        assert_eq!(
            ops.releases.load(Ordering::SeqCst),
            2,
            "attach must release the displaced row-0 private blocks"
        );
        assert_eq!(a.rows, 16);
        assert_eq!(p.mapped_rows(1), 16);
        assert_eq!(ops.creates.load(Ordering::SeqCst), created_before);
        assert_eq!(p.stats().blocks_shared_mapped, 4);
        // The borrower's tail block is private again.
        p.ensure_rows(1, 17).unwrap();
        assert_eq!(ops.creates.load(Ordering::SeqCst), created_before + 2);
    }

    #[test]
    fn divergent_prompt_attaches_shared_prefix_only() {
        let ops = Arc::new(MockVmm::default());
        let p = pool(ops.clone());
        let a = prompt(25); // 3 whole blocks
        p.try_attach(0, &a).unwrap();
        p.ensure_rows(0, 25).unwrap();
        p.publish(0, &a, 64, |_| Ok(())).unwrap();

        // Same first 2 blocks, divergent third → published boundary exists
        // only at 3 (the full publish), so LCP 2 has no snapshot → miss.
        let mut b = a.clone();
        b[20] ^= 1;
        assert!(p.try_attach(1, &b).unwrap().is_none());
        // Exact-prefix extension DOES attach at the published boundary.
        p.begin_seq(1);
        let mut c = a.clone();
        c.push(999);
        let at = p.try_attach(1, &c).unwrap().expect("boundary at 3 blocks");
        assert_eq!(at.rows, 24);
    }

    #[test]
    fn release_then_oom_evicts_cache_and_reuses_hbm() {
        let ops = Arc::new(MockVmm::default());
        let p = pool(ops.clone());
        let pr = prompt(16); // exactly 2 blocks; attach limit keeps 1 shareable
        p.try_attach(0, &pr).unwrap();
        p.ensure_rows(0, 16).unwrap();
        p.publish(0, &pr, 32, |_| Ok(())).unwrap();
        // Owner sequence ends: windows unmapped, cache keeps the blocks.
        p.begin_seq(0);
        assert_eq!(
            ops.releases.load(Ordering::SeqCst),
            0,
            "cache must pin blocks"
        );
        assert_eq!(p.stats().blocks_live, 4);

        // Driver OOM on the next create → LRU eviction frees the cached unit (the boundary
        // and the blocks only it kept attachable), then the create succeeds.
        ops.fail_creates.store(1, Ordering::SeqCst);
        p.ensure_rows(1, 8).unwrap();
        assert!(
            ops.releases.load(Ordering::SeqCst) > 0,
            "eviction must free"
        );
        assert!(p.stats().nodes_evicted > 0);
        assert_eq!(p.mapped_rows(1), 8);
    }

    /// The scale/KV desync hazard: a snapshot evicted while its whole blocks survive must
    /// never be silently replaced by a later, unrelated publish's own (possibly
    /// differently-valued) snapshot at the same node identity — that would pair the OLD
    /// blocks with a NEW snapshot's per-row scales/tail, computed by a DIFFERENT prefill run.
    #[test]
    fn publish_declines_to_replace_a_snapshot_whose_blocks_it_did_not_attach_to() {
        let ops = Arc::new(MockVmm::default());
        let mut p = pool(ops.clone());
        p.enable_strict_publish();
        let a = prompt(17);
        // seq 0: cold miss, publish -> 2 whole blocks (block_rows=8) plus a boundary snapshot.
        p.try_attach(0, &a).unwrap();
        p.ensure_rows(0, 17).unwrap();
        p.publish(0, &a, 192, |_| Ok(())).unwrap();
        assert!(
            ops.allocs.load(Ordering::SeqCst) > 0,
            "the first publish must allocate a snapshot"
        );

        // Surgically evict just the snapshot, leaving the (still node_blocks-referenced)
        // whole blocks in place -- simulating exactly what `evict_one`'s snapshot-only
        // fallback can do under pressure, without engineering the full eviction-order dance.
        {
            let mut inner = p.shared.inner.lock();
            let node = inner
                .published
                .keys()
                .next()
                .copied()
                .expect("a snapshot was published");
            remove_snapshot(&p.shared, &mut inner, node, 0);
            assert!(inner.published.get(&node).is_none_or(|v| v.is_empty()));
            assert!(!inner.node_blocks.is_empty(), "blocks must still be cached");
        }

        // A fresh sequence on the same content now misses -- blocks exist but no snapshot
        // survives at any depth. That is today's accepted, separate behaviour (stranded
        // blocks), not the bug this test targets.
        assert!(p.try_attach(1, &a).unwrap().is_none());
        p.ensure_rows(1, 17).unwrap();

        // seq 1 re-prefills independently (it missed) and republishes the identical content.
        // Before the fix this would happily create a new snapshot at the SAME node identity
        // sourced from seq 1's own live window; the fix must decline before ever touching the
        // `fill` closure (a device copy), not merely discard its result afterward.
        let allocs_before = ops.allocs.load(Ordering::SeqCst);
        p.publish(1, &a, 192, |_| {
            panic!("must not fill a snapshot for this hazard")
        })
        .unwrap();
        assert_eq!(
            ops.allocs.load(Ordering::SeqCst), allocs_before,
            "declined: no new snapshot allocated over blocks this sequence did not itself attach to"
        );
    }

    /// The recovery path `SharedPrefix::publish_rows` uses: resolving the hazard before
    /// republishing evicts the orphaned blocks, so THIS SAME publish (not some later one)
    /// creates a fresh, consistent snapshot immediately — a busy prefix must not stay
    /// uncacheable forever just because ordinary LRU pressure never reaches an orphaned path
    /// that other, unrelated paths keep the tree warm around. A third sequence then attaches
    /// successfully on the very first try: at most one miss (seq 1's) after the eviction.
    #[test]
    fn resolve_prefix_hazard_lets_a_republish_succeed_immediately() {
        let ops = Arc::new(MockVmm::default());
        let mut p = pool(ops.clone());
        p.enable_strict_publish();
        let a = prompt(17);
        p.try_attach(0, &a).unwrap();
        p.ensure_rows(0, 17).unwrap();
        p.publish(0, &a, 192, |_| Ok(())).unwrap();
        // Release seq 0's own hold (as a real request completing / its slot recycling would):
        // the orphaned blocks must be UNREFERENCED for eviction to be safe at all.
        p.release_prefix(0);

        {
            let mut inner = p.shared.inner.lock();
            let node = inner
                .published
                .keys()
                .next()
                .copied()
                .expect("a snapshot was published");
            remove_snapshot(&p.shared, &mut inner, node, 0);
        }
        assert!(
            p.try_attach(1, &a).unwrap().is_none(),
            "blocks survive but no snapshot: today's accepted miss"
        );
        p.ensure_rows(1, 17).unwrap();

        assert!(
            p.resolve_prefix_hazard(1, &a, 16),
            "nothing else references the orphaned blocks: eviction must fully succeed"
        );

        let mut filled = false;
        p.publish(1, &a, 192, |_| {
            filled = true;
            Ok(())
        })
        .unwrap();
        assert!(
            filled,
            "hazard resolved: this publish must create a fresh snapshot from seq 1's own prefill"
        );

        // `pool`'s test geometry has `batch: 2` (only slots 0/1 exist); slot 0 is free again
        // (its hold was released above), so reuse it for the third, independent attacher.
        let attach = p.try_attach(0, &a).unwrap();
        assert!(attach.is_some(), "a third sequence attaches on the first try: blocks and snapshot are both from seq 1's prefill now");
    }

    #[test]
    fn cache_budget_includes_boundary_snapshots() {
        let ops = Arc::new(MockVmm::default());
        let p = pool_with_cap(ops.clone(), 512);
        let a = prompt(17);
        p.try_attach(0, &a).unwrap();
        p.ensure_rows(0, 17).unwrap();
        p.publish(0, &a, 192, |_| Ok(())).unwrap();
        p.begin_seq(0);
        assert_eq!(p.stats().cache_bytes, 448);

        let mut b = a.clone();
        b[0] ^= 1;
        p.try_attach(1, &b).unwrap();
        p.ensure_rows(1, 17).unwrap();
        p.publish(1, &b, 192, |_| Ok(())).unwrap();
        let stats = p.stats();
        assert!(stats.cache_bytes <= 512);
        assert_eq!(stats.snapshot_bytes, 192);
        assert_eq!(ops.frees.load(Ordering::SeqCst), 1);
        assert!(p.try_attach(0, &a).unwrap().is_none());
    }

    #[test]
    fn cache_budget_trims_after_active_radix_leases_release() {
        let ops = Arc::new(MockVmm::default());
        let p = pool_with_cap(ops.clone(), 448);
        let a = prompt(17);
        p.try_attach(0, &a).unwrap();
        p.ensure_rows(0, 17).unwrap();
        p.publish(0, &a, 192, |_| Ok(())).unwrap();
        p.try_attach(1, &a).unwrap().expect("shared prefix");
        p.ensure_rows(0, 25).unwrap();
        p.publish(0, &prompt(25), 64, |_| Ok(())).unwrap();
        // Over the cap while seq 1's attach holds the 16-row boundary its continuation supersedes.
        assert_eq!(p.stats().cache_bytes, 640);
        assert_eq!(p.stats().snapshot_bytes, 256);
        assert_eq!(ops.frees.load(Ordering::SeqCst), 0);

        p.finish_attach(1);
        assert_eq!(p.stats().cache_bytes, 448);
        assert_eq!(p.stats().snapshot_bytes, 64);
        p.begin_seq(0);
        assert!(p.stats().cache_bytes <= 448);
        assert_eq!(ops.frees.load(Ordering::SeqCst), 1);
    }

    /// The direct proof for the eviction-policy ask: a cache soft cap that would ordinarily
    /// trim a fresh publish is not consulted at all once pressure mode is on and the device
    /// reports ample free memory — the entry is KEPT, not dropped at a fixed byte count.
    #[test]
    fn pressure_eviction_keeps_entries_the_static_cap_would_have_trimmed() {
        let ops = Arc::new(MockVmm::default());
        let mut p = pool_with_cap(ops.clone(), 64); // one block's worth: trips on the first publish
        p.enable_pressure_eviction(500);
        *ops.free_bytes.lock().unwrap() = Some(1 << 30); // far above the floor: no real pressure
        let a = prompt(17);
        p.try_attach(0, &a).unwrap();
        p.ensure_rows(0, 17).unwrap();
        p.publish(0, &a, 192, |_| Ok(())).unwrap();
        p.begin_seq(0);
        assert_eq!(
            p.stats().cache_bytes,
            448,
            "cache_cap=64 must not fire while pressure mode reports ample free memory"
        );
        assert_eq!(ops.frees.load(Ordering::SeqCst), 0);
    }

    /// The other half: pressure mode evicts even when the static cap is nowhere close,
    /// because it is real free memory — not `cache_bytes` — that trim_cache now watches.
    #[test]
    fn pressure_eviction_evicts_below_the_static_cap_when_memory_is_short() {
        let ops = Arc::new(MockVmm::default());
        let mut p = pool_with_cap(ops.clone(), 1 << 20); // cap alone would never trip here
        p.enable_pressure_eviction(500);
        *ops.free_bytes.lock().unwrap() = Some(100); // already short of the 500-byte floor
        let a = prompt(17);
        p.try_attach(0, &a).unwrap();
        p.ensure_rows(0, 17).unwrap();
        p.publish(0, &a, 192, |_| Ok(())).unwrap();
        p.begin_seq(0);
        assert_eq!(
            p.stats().cache_bytes,
            0,
            "a scarce-memory report must evict although cache_cap was nowhere near its limit"
        );
        assert_eq!(ops.frees.load(Ordering::SeqCst), 1);
    }

    /// A graph instantiation that ran out of memory gets the cache back: `relieve` evicts while
    /// the device is short of floor + request, and reports when there was nothing to free.
    #[test]
    fn relieve_evicts_the_cache_for_an_outside_allocation() {
        let ops = Arc::new(MockVmm::default());
        let mut p = pool_with_cap(ops.clone(), 1 << 20);
        p.enable_pressure_eviction(500);
        *ops.free_bytes.lock().unwrap() = Some(1 << 30);
        let a = prompt(17);
        p.try_attach(0, &a).unwrap();
        p.ensure_rows(0, 17).unwrap();
        p.publish(0, &a, 192, |_| Ok(())).unwrap();
        p.begin_seq(0);
        assert!(p.stats().cache_bytes > 0);
        assert!(!p.relieve(256), "ample free memory: nothing to evict");
        assert!(p.stats().cache_bytes > 0);
        *ops.free_bytes.lock().unwrap() = Some(600); // above the floor, short of floor + 256
        assert!(p.relieve(256));
        assert_eq!(p.stats().cache_bytes, 0);
        assert!(!p.relieve(256), "an empty cache cannot help");
    }

    /// A backend that cannot answer `free_bytes` (every real one, today) must not silently
    /// disable eviction just because pressure mode was requested: `trim_cache` falls back to
    /// `cache_cap`, unchanged from before this feature existed.
    #[test]
    fn pressure_eviction_without_backend_support_falls_back_to_the_static_cap() {
        let ops = Arc::new(MockVmm::default());
        let mut p = pool_with_cap(ops.clone(), 64);
        p.enable_pressure_eviction(500); // requested, but MockVmm::free_bytes defaults to None
        let a = prompt(17);
        p.try_attach(0, &a).unwrap();
        p.ensure_rows(0, 17).unwrap();
        p.publish(0, &a, 192, |_| Ok(())).unwrap();
        p.begin_seq(0);
        assert!(
            p.stats().cache_bytes <= 64,
            "no free_bytes support: must fall back to trimming by cache_cap"
        );
        assert_eq!(ops.frees.load(Ordering::SeqCst), 1);
    }

    /// `pool_with_cap` plus a host tier of `slots` slots of `slot_bytes`.
    fn host_pool(ops: Arc<MockVmm>, cache_cap: u64, slots: u64, slot_bytes: u64) -> VmmKv {
        let mut p = pool_with_cap(ops, cache_cap);
        p.enable_host_tier(slots * slot_bytes, slot_bytes).unwrap();
        p
    }

    /// Publish a 17-token prompt (`tokens[0] = first`) at row 12: one shared block (128 B)
    /// plus a 192-byte tailed snapshot filled with `byte`.
    /// `PLOW_PFX_TRACE`: the hooks report attaches, publishes and each drop's mechanism and
    /// memory trigger at the real sites (a chain publish retires its parent; the free-memory
    /// floor evicts an LRU unit).
    #[test]
    fn pfx_trace_reports_attach_publish_and_drop_causes() {
        use crate::obs::pfx_trace::{capture, Event};
        let ops = Arc::new(MockVmm::default());
        let mut p = pool_with_cap(ops.clone(), 1 << 20);
        let a = prompt(17);
        let b = prompt(24);
        let ((), evs) = capture(|| {
            p.try_attach(0, &a).unwrap();
            p.ensure_rows(0, 17).unwrap();
            p.publish_at(0, &a, 12, 192, |_| Ok(())).unwrap();
            p.begin_seq(0);
            assert_eq!(p.try_attach(0, &b).unwrap().unwrap().rows, 12);
            p.ensure_rows(0, 24).unwrap();
            p.publish_at(0, &b, 20, 192, |_| Ok(())).unwrap();
        });
        let mut ids = Vec::new();
        let mut seen = Vec::new();
        for ev in &evs {
            match ev {
                Event::Attach(x) => seen.push(format!("attach {} {:?}", x.rows, x.snap.is_some())),
                Event::Publish { id, rows, .. } => {
                    ids.push(*id);
                    seen.push(format!("publish {rows}"));
                }
                Event::Drop {
                    id,
                    mechanism,
                    trigger,
                    ..
                } => seen.push(format!(
                    "drop {} {mechanism:?} {trigger:?}",
                    ids.iter().position(|i| i == id).unwrap()
                )),
                _ => {}
            }
        }
        assert_eq!(
            seen,
            [
                "attach 0 false",
                "publish 12",
                "attach 12 true",
                "publish 20",
                "drop 0 Retire None"
            ]
        );
        p.enable_pressure_eviction(500);
        *ops.free_bytes.lock().unwrap() = Some(100);
        let ((), evs) = capture(|| p.begin_seq(0));
        let drops: Vec<String> = evs
            .iter()
            .filter_map(|ev| match ev {
                Event::Drop {
                    rows,
                    mechanism,
                    trigger,
                    ..
                } => Some(format!("{rows} {mechanism:?} {trigger:?}")),
                _ => None,
            })
            .collect();
        assert_eq!(drops, ["20 Lru MinFree"]);
        let (_, evs) = capture(|| p.try_attach(1, &b).unwrap());
        let Some(Event::Attach(x)) = evs.first() else {
            panic!("no attach event");
        };
        assert_eq!((x.rows, x.gauges.free_bytes), (0, Some(100)));
    }

    fn publish_tailed(p: &VmmKv, ops: &MockVmm, seq: usize, first: u32, byte: u8) -> Vec<u32> {
        let mut tokens = prompt(17);
        tokens[0] = first;
        p.try_attach(seq, &tokens).unwrap();
        p.ensure_rows(seq, 17).unwrap();
        p.publish_at(seq, &tokens, 12, 192, |va| {
            ops.dev_write(va, &[byte; 192]);
            Ok(())
        })
        .unwrap();
        p.begin_seq(seq);
        tokens
    }

    /// Cap pressure spills the LRU snapshot to the host tier instead of freeing it: device
    /// snapshot bytes drop, host bytes rise, the node and its blocks stay, and the boundary
    /// still counts as cached.
    #[test]
    fn host_tier_spills_the_evicted_snapshot_instead_of_freeing_it() {
        let ops = Arc::new(MockVmm::default());
        let p = host_pool(ops.clone(), 448, 2, 192);
        let a = publish_tailed(&p, &ops, 0, 10, 0xA1);
        assert_eq!(p.stats().cache_bytes, 320);
        let b = publish_tailed(&p, &ops, 0, 20, 0xB2);
        // The trim queued a's spill and credited it; the next trim reaps the fence.
        assert_eq!(p.stats().snapshots_spilled, 1);
        p.begin_seq(1);
        let s = p.stats();
        assert_eq!(s.snapshots_evicted, 0);
        assert_eq!(s.host_snapshots, 1);
        assert_eq!(s.host_snapshot_bytes, 192);
        assert_eq!(s.snapshot_bytes, 192, "only b's snapshot is on the device");
        assert_eq!(
            s.cache_bytes, 448,
            "a's block stays: the node is still attachable"
        );
        assert_eq!(s.cache_blocks, 4);
        assert_eq!(s.host_capacity_bytes, 384);
        assert_eq!(
            ops.frees.load(Ordering::SeqCst),
            1,
            "a's device buffer freed after the fence"
        );
        assert_eq!(p.cached_rows(&a), 12);
        assert_eq!(p.cached_rows(&b), 12);
        policy::check_tree(&p.shared.inner.lock());
    }

    /// A cold device victim (a first-sighting prompt end nobody attached) never displaces a
    /// used boundary from a full host tier: it is freed instead.
    #[test]
    fn cold_victim_does_not_displace_a_used_host_boundary() {
        let ops = Arc::new(MockVmm::default());
        let mut p = host_pool(ops.clone(), 576, 1, 192);
        p.enable_shared_publish();
        // 17-token prompts have no 32-token lead: every publish here is cold until attached.
        // The cap leaves room for c's blocks, which its request still maps after the trim.
        let used = |t: &[u32]| {
            assert_eq!(p.try_attach(1, t).unwrap().expect("published").rows, 12);
            p.finish_attach(1);
            p.begin_seq(1);
        };
        let a = publish_tailed(&p, &ops, 0, 10, 0xA1);
        used(&a);
        let b = publish_tailed(&p, &ops, 0, 20, 0xB2);
        used(&b);
        let s = p.stats();
        assert_eq!(s.host_snapshots, 1, "the tier is full");
        let held = (p.cached_rows(&a), p.cached_rows(&b));
        assert!(held.0 == 12 || held.1 == 12);
        let c = publish_tailed(&p, &ops, 0, 30, 0xC3);
        p.begin_seq(1);
        let t = p.stats();
        assert_eq!(t.host_snapshots, 1);
        assert_eq!(
            t.host_evictions, s.host_evictions,
            "no used boundary displaced"
        );
        assert!(t.spill_fallbacks > s.spill_fallbacks);
        assert_eq!((p.cached_rows(&a), p.cached_rows(&b)), held);
        assert!(p.cached_rows(&c) < 12, "the cold one was freed");
        policy::check_tree(&p.shared.inner.lock());
    }

    /// At a tight static cap a cold publish trims only itself: its blocks stay charged while its
    /// request maps them, and the trim stops there instead of taking the used boundary.
    #[test]
    fn cold_publish_at_a_tight_cap_does_not_evict_a_used_boundary() {
        let ops = Arc::new(MockVmm::default());
        let mut p = pool_with_cap(ops.clone(), 320);
        p.enable_shared_publish();
        let a = publish_tailed(&p, &ops, 0, 10, 0xA1);
        assert_eq!(p.try_attach(1, &a).unwrap().expect("published").rows, 12);
        p.finish_attach(1);
        p.begin_seq(1);
        let c = publish_tailed(&p, &ops, 0, 30, 0xC3);
        p.begin_seq(1);
        assert_eq!(p.cached_rows(&a), 12, "the used boundary stays");
        assert!(p.cached_rows(&c) < 12, "the cold one went");
        assert!(
            p.stats().cache_bytes <= 320,
            "c's blocks went once released"
        );
        policy::check_tree(&p.shared.inner.lock());
    }

    /// A cold boundary resident in the host tier goes before a used device boundary is spilled.
    #[test]
    fn cold_host_boundary_goes_before_a_used_device_boundary_spills() {
        let ops = Arc::new(MockVmm::default());
        let mut p = host_pool(ops.clone(), 320, 2, 192);
        p.enable_shared_publish();
        let a = publish_tailed(&p, &ops, 0, 10, 0xA1);
        assert_eq!(p.try_attach(1, &a).unwrap().expect("published").rows, 12);
        p.finish_attach(1);
        p.begin_seq(1);
        let c = publish_tailed(&p, &ops, 0, 30, 0xC3);
        p.begin_seq(1);
        let s = p.stats();
        assert_eq!(p.cached_rows(&a), 12);
        assert_eq!(s.snapshot_bytes, 192, "a stays on the device");
        assert!(s.cache_bytes <= 320);
        assert!(p.cached_rows(&c) < 12 || s.host_snapshots == 1);
        policy::check_tree(&p.shared.inner.lock());
    }

    /// An attach to a host-resident boundary restores it to a fresh device buffer with the
    /// published bytes, and the slot goes back to the tier.
    #[test]
    fn attach_restores_a_host_snapshot_byte_for_byte() {
        let ops = Arc::new(MockVmm::default());
        let p = host_pool(ops.clone(), 448, 2, 192);
        let a = publish_tailed(&p, &ops, 0, 10, 0xA1);
        let _b = publish_tailed(&p, &ops, 0, 20, 0xB2);
        p.begin_seq(1);
        assert_eq!(p.stats().host_snapshots, 1);
        let hit = p.try_attach(1, &a).unwrap().unwrap();
        assert_eq!(hit.rows, 12);
        assert_eq!(hit.snap_bytes, 192);
        assert_eq!(ops.dev_read(hit.snap_va), vec![0xA1; 192]);
        let s = p.stats();
        assert_eq!(s.snapshots_restored, 1);
        assert_eq!(s.host_snapshots, 0);
        assert_eq!(s.host_snapshot_bytes, 0);
        assert_eq!(s.snapshot_bytes, 384);
        assert_eq!(s.attach_hits, 1);
        assert_eq!(s.attach_prompt_end, 1);
        p.finish_attach(1);
        p.begin_seq(1);
        // Over the cap again: b (not the just-reused a) spills into the freed slot.
        let s = p.stats();
        assert_eq!(s.snapshots_spilled, 2);
        assert_eq!(s.host_snapshots, 1);
        assert_eq!(s.spill_fallbacks, 0);
        assert_eq!(ops.dev_read(hit.snap_va), vec![0xA1; 192]);
    }

    /// A full host tier evicts its least recently used snapshot entirely (slot, node, dead
    /// blocks) before the next spill takes the slot; it never piles up beyond the cap.
    #[test]
    fn full_host_tier_evicts_its_lru_snapshot_before_spilling_more() {
        let ops = Arc::new(MockVmm::default());
        let p = host_pool(ops.clone(), 448, 1, 192);
        let a = publish_tailed(&p, &ops, 0, 10, 0xA1);
        let b = publish_tailed(&p, &ops, 0, 20, 0xB2);
        p.begin_seq(1);
        assert_eq!(p.stats().host_snapshots, 1, "a holds the single slot");
        assert_eq!(p.try_attach(1, &b).unwrap().unwrap().rows, 12);
        p.finish_attach(1);
        p.begin_seq(1);
        let c = publish_tailed(&p, &ops, 0, 30, 0xC3);
        p.begin_seq(1);
        let s = p.stats();
        assert_eq!(s.host_evictions, 1, "a left the tier");
        assert_eq!(s.snapshots_spilled, 2, "b took its slot");
        assert_eq!(s.host_snapshots, 1);
        assert_eq!(s.snapshot_bytes, 192, "c is the only device snapshot");
        assert_eq!(s.cache_bytes, 448, "a's block went with it");
        assert_eq!(p.cached_rows(&a), 0);
        assert_eq!(p.cached_rows(&b), 12);
        assert_eq!(p.cached_rows(&c), 12);
        policy::check_tree(&p.shared.inner.lock());
    }

    /// A snapshot a request is restoring from (`users > 0`) is never spilled: its device
    /// buffer is being read. The just-published one goes instead (no MRU exemption).
    #[test]
    fn an_attached_snapshot_is_never_spilled() {
        let ops = Arc::new(MockVmm::default());
        let p = host_pool(ops.clone(), 448, 4, 192);
        let a = publish_tailed(&p, &ops, 0, 10, 0xA1);
        let hit = p.try_attach(1, &a).unwrap().unwrap();
        let _b = publish_tailed(&p, &ops, 0, 20, 0xB2);
        p.release_prefix(0);
        let s = p.stats();
        assert_eq!(s.snapshots_spilled, 1);
        assert_eq!(s.host_snapshots, 1, "b spilled, not a");
        assert_eq!(s.snapshot_bytes, 192);
        assert_eq!(ops.dev_read(hit.snap_va), vec![0xA1; 192]);
        p.finish_attach(1);
        assert_eq!(p.try_attach(0, &a).unwrap().unwrap().snap_va, hit.snap_va);
        assert_eq!(p.stats().snapshots_restored, 0);
    }

    /// A host-resident boundary retires like a device one when its continuations drop to
    /// one (the lazy single-child rule): the slot is reusable. Two continuations are published
    /// while the boundary is held (a parallel pair), so it is a branch point first.
    #[test]
    fn retired_parent_frees_its_host_slot() {
        let ops = Arc::new(MockVmm::default());
        let p = host_pool(ops.clone(), 0, 1, 192);
        let a = publish_tailed(&p, &ops, 0, 10, 0xA1);
        let _hold = p.try_attach(1, &a).unwrap().unwrap();
        let mut c = prompt(24);
        c[0] = 10;
        p.try_attach(0, &c).unwrap().unwrap();
        p.ensure_rows(0, 24).unwrap();
        p.publish_at(0, &c, 20, 192, |_| Ok(())).unwrap();
        let mut d = c.clone();
        d[18] ^= 1;
        p.ensure_rows(1, 24).unwrap();
        p.publish_at(1, &d, 20, 192, |_| Ok(())).unwrap();
        let s = p.stats();
        assert_eq!(s.snapshots_live, 3);
        assert_eq!(s.snapshots_retired, 0, "two continuations: a branch point");
        assert_eq!(s.snapshots_branch, 1);
        {
            let mut inner = p.shared.inner.lock();
            assert!(
                evict_one(&p.shared, &mut inner, false),
                "a (the LRU) spills"
            );
        }
        p.begin_seq(0);
        p.begin_seq(1);
        assert_eq!(p.stats().host_snapshots, 1);
        let c_id = {
            let inner = p.shared.inner.lock();
            inner
                .published
                .values()
                .flatten()
                .find(|snap| snap.rows == 20 && snap.tail == c[16..20])
                .map(|snap| snap.id)
                .unwrap()
        };
        {
            let mut inner = p.shared.inner.lock();
            policy::evict_unit(&p.shared, &mut inner, c_id);
        }
        let s = p.stats();
        assert_eq!(
            s.snapshots_retired, 1,
            "one continuation left: a retires from the host"
        );
        assert_eq!(s.host_snapshots, 0);
        assert_eq!(s.host_snapshot_bytes, 0);
        assert_eq!(s.host_evictions, 1);
        assert_eq!(p.cached_rows(&a), 0, "a is gone, d answers for it");
        assert_eq!(p.cached_rows(&d), 20);
        // The slot is reusable.
        let _e = publish_tailed(&p, &ops, 0, 30, 0xE5);
        {
            let mut inner = p.shared.inner.lock();
            assert!(evict_one(&p.shared, &mut inner, false));
        }
        p.begin_seq(0);
        assert_eq!(p.stats().host_snapshots, 1);
        assert_eq!(p.stats().spill_fallbacks, 0);
        policy::check_tree(&p.shared.inner.lock());
    }

    /// A snapshot larger than a slot is freed as before and counted as a fallback; a
    /// backend without pinned memory cannot enable the tier at all.
    #[test]
    fn host_tier_falls_back_to_freeing_when_it_cannot_take_a_snapshot() {
        let ops = Arc::new(MockVmm::default());
        let p = host_pool(ops.clone(), 448, 4, 64);
        let a = publish_tailed(&p, &ops, 0, 10, 0xA1);
        let _b = publish_tailed(&p, &ops, 0, 20, 0xB2);
        let s = p.stats();
        assert_eq!(s.spill_fallbacks, 1);
        assert_eq!(s.snapshots_spilled, 0);
        assert_eq!(s.snapshots_evicted, 1);
        assert_eq!(s.host_snapshots, 0);
        assert_eq!(p.cached_rows(&a), 0);
        assert_eq!(ops.frees.load(Ordering::SeqCst), 1);

        let ops = Arc::new(MockVmm::default());
        ops.fail_host_allocs.store(1, Ordering::SeqCst);
        let mut p = pool_with_cap(ops.clone(), 448);
        assert!(p.enable_host_tier(4 * 192, 192).is_err());
        let _a = publish_tailed(&p, &ops, 0, 10, 0xA1);
        let _b = publish_tailed(&p, &ops, 0, 20, 0xB2);
        assert_eq!(p.stats().snapshots_evicted, 1);
        assert_eq!(p.stats().snapshots_spilled, 0);
    }

    /// With copies still in flight: the trim credits them and returns without waiting, the
    /// in-flight cap forces a wait on the oldest, and an attach to a spilling boundary keeps
    /// the device copy (no restore) and hands the slot back.
    #[test]
    fn spills_in_flight_are_credited_capped_and_unspilled_by_an_attach() {
        let ops = Arc::new(MockVmm::default());
        ops.hold_fences.store(true, Ordering::SeqCst);
        let p = host_pool(ops.clone(), 448, 8, 192);
        let a = publish_tailed(&p, &ops, 0, 10, 0xA1);
        let _b = publish_tailed(&p, &ops, 0, 20, 0xB2);
        p.begin_seq(1);
        let s = p.stats();
        assert_eq!(s.snapshots_spilled, 1);
        assert_eq!(s.host_snapshots, 0, "the fence is still pending");
        assert_eq!(
            s.snapshot_bytes, 384,
            "the device buffer outlives the fence"
        );
        assert_eq!(
            ops.fence_waits.load(Ordering::SeqCst),
            0,
            "a trim never waits"
        );
        assert_eq!(p.cached_rows(&a), 12);

        let hit = p.try_attach(1, &a).unwrap().unwrap();
        assert_eq!(ops.fence_waits.load(Ordering::SeqCst), 1);
        assert_eq!(ops.dev_read(hit.snap_va), vec![0xA1; 192]);
        let s = p.stats();
        assert_eq!(s.snapshots_restored, 0);
        assert_eq!(s.host_snapshots, 0);
        p.finish_attach(1);
        p.begin_seq(1);

        for (i, first) in (30..).step_by(10).take(6).enumerate() {
            let _ = publish_tailed(&p, &ops, 0, first, 0xC0 + i as u8);
        }
        assert!(ops.fences_max.load(Ordering::SeqCst) <= SPILL_INFLIGHT as u64);
        assert!(
            ops.fence_waits.load(Ordering::SeqCst) > 1,
            "the cap waited on the oldest"
        );
        ops.hold_fences.store(false, Ordering::SeqCst);
        p.begin_seq(1);
        assert!(p.stats().host_snapshots > 0);
        assert_eq!(ops.fences.lock().unwrap().len(), 0, "every fence retired");
    }

    /// OOM reclamation takes the bytes of a spill in flight first (a wait on its fence)
    /// instead of queueing another copy that frees nothing yet.
    #[test]
    fn oom_reclaim_finishes_a_spill_in_flight_before_spilling_more() {
        let ops = Arc::new(MockVmm::default());
        ops.hold_fences.store(true, Ordering::SeqCst);
        let p = host_pool(ops.clone(), 448, 8, 192);
        let _a = publish_tailed(&p, &ops, 0, 10, 0xA1);
        let _b = publish_tailed(&p, &ops, 0, 20, 0xB2);
        assert_eq!(p.stats().snapshots_spilled, 1);
        assert_eq!(ops.fence_waits.load(Ordering::SeqCst), 0);
        let mut inner = p.shared.inner.lock();
        assert!(evict_one(&p.shared, &mut inner, false));
        drop(inner);
        assert_eq!(ops.fence_waits.load(Ordering::SeqCst), 1);
        let s = p.stats();
        assert_eq!(s.snapshots_spilled, 1, "no second copy queued");
        assert_eq!(s.host_snapshots, 1);
        assert_eq!(s.snapshot_bytes, 192);
    }

    /// A fence that fails quarantines the spill: the device buffer stays valid and is never
    /// freed or spilled again, the host slot is never reused, and the attach still hits.
    #[test]
    fn failed_fence_quarantines_both_buffers() {
        let ops = Arc::new(MockVmm::default());
        ops.hold_fences.store(true, Ordering::SeqCst);
        let p = host_pool(ops.clone(), 448, 1, 192);
        let a = publish_tailed(&p, &ops, 0, 10, 0xA1);
        let _b = publish_tailed(&p, &ops, 0, 20, 0xB2);
        assert_eq!(p.stats().snapshots_spilled, 1);
        ops.fail_fences.store(1, Ordering::SeqCst);
        let hit = p.try_attach(1, &a).unwrap().unwrap();
        assert_eq!(ops.dev_read(hit.snap_va), vec![0xA1; 192]);
        let s = p.stats();
        assert_eq!(s.spill_fence_failures, 1);
        assert_eq!(s.host_snapshots, 0);
        ops.hold_fences.store(false, Ordering::SeqCst);
        let frees = ops.frees.load(Ordering::SeqCst);
        p.finish_attach(1);
        // Pressure again: the quarantined snapshot is skipped by the tier and, when evicted,
        // its device buffer is not freed; the lone host slot stays taken.
        let _c = publish_tailed(&p, &ops, 0, 30, 0xC3);
        let _d = publish_tailed(&p, &ops, 0, 40, 0xD4);
        p.begin_seq(1);
        let s = p.stats();
        assert_eq!(
            s.spill_fallbacks,
            s.snapshots_evicted - 1,
            "no slot for the others; the quarantined one is no fallback"
        );
        assert_eq!(s.host_snapshots, 0, "the slot is never reused");
        assert_eq!(s.snapshots_spilled, 1);
        assert_eq!(
            ops.frees.load(Ordering::SeqCst) - frees,
            s.snapshots_evicted - 1,
            "the quarantined buffer stays allocated"
        );
        assert_eq!(p.cached_rows(&a), 0);
        policy::check_tree(&p.shared.inner.lock());
        // The quarantined snapshot is gone from the cache, its copy is not proven: teardown
        // keeps the pinned chunks.
        drop(p);
        assert_eq!(
            ops.host_frees.load(Ordering::SeqCst),
            0,
            "pinned chunks leaked"
        );
    }

    /// A fence that cannot be queried is terminal: the reap quarantines the spill (nothing
    /// freed, slot never reused) instead of leaving it in flight ahead of every later copy.
    #[test]
    fn fence_query_failure_quarantines_instead_of_blocking_the_reap() {
        let ops = Arc::new(MockVmm::default());
        let p = host_pool(ops.clone(), 448, 2, 192);
        let frees = ops.frees.load(Ordering::SeqCst);
        ops.fail_fences.store(1, Ordering::SeqCst);
        let _a = publish_tailed(&p, &ops, 0, 10, 0xA1);
        let _b = publish_tailed(&p, &ops, 0, 20, 0xB2);
        let _c = publish_tailed(&p, &ops, 0, 30, 0xC3);
        let s = p.stats();
        assert_eq!(s.spill_fence_failures, 1);
        assert_eq!(s.snapshots_spilled, 2);
        assert_eq!(
            s.host_snapshots, 1,
            "the later spill retired behind the failed one"
        );
        assert_eq!(
            ops.frees.load(Ordering::SeqCst) - frees,
            1,
            "only the good spill's buffer"
        );
        policy::check_tree(&p.shared.inner.lock());
        drop(p);
        assert_eq!(ops.host_frees.load(Ordering::SeqCst), 0);
    }

    /// A restore that fails (H2D refused, or no device memory) leaves the snapshot on the
    /// host and answers the attach as a miss with an empty window; the next attach retries.
    #[test]
    fn failed_restore_is_a_miss_that_keeps_the_host_snapshot() {
        let ops = Arc::new(MockVmm::default());
        let p = host_pool(ops.clone(), 448, 2, 192);
        let a = publish_tailed(&p, &ops, 0, 10, 0xA1);
        let _b = publish_tailed(&p, &ops, 0, 20, 0xB2);
        p.begin_seq(1);
        assert_eq!(p.stats().host_snapshots, 1);
        ops.fail_htod.store(1, Ordering::SeqCst);
        assert!(p.try_attach(1, &a).unwrap().is_none());
        let s = p.stats();
        assert_eq!(s.host_snapshots, 1);
        assert_eq!(s.snapshots_restored, 0);
        assert_eq!(s.attach_misses, 3, "a's and b's first sightings, then this");
        assert_eq!(s.attach_hits, 0);
        assert_eq!(
            s.attach_prompt_end + s.attach_shared + s.attach_block,
            0,
            "no attach kind counts the miss"
        );
        assert_eq!(s.tokens_attached_prompt_end + s.tokens_attached_block, 0);
        assert_eq!(s.tokens_lost_miss, 3 * a.len() as u64);
        assert_eq!(s.blocks_shared_mapped, 0, "the window was unwound");
        p.ensure_rows(1, 17).unwrap();
        p.begin_seq(1);
        let hit = p.try_attach(1, &a).unwrap().unwrap();
        assert_eq!(ops.dev_read(hit.snap_va), vec![0xA1; 192]);
        assert_eq!(p.stats().snapshots_restored, 1);
        p.finish_attach(1);
    }

    /// A prefetch restores the host snapshot on the tier thread before the attach, which then
    /// finds it on the device; while the restore is in flight the snapshot is held.
    #[test]
    fn prefetch_restores_ahead_of_the_attach() {
        let ops = Arc::new(MockVmm::default());
        let p = host_pool(ops.clone(), 448, 2, 192);
        let a = publish_tailed(&p, &ops, 0, 10, 0xA1);
        let _b = publish_tailed(&p, &ops, 0, 20, 0xB2);
        p.begin_seq(1);
        assert_eq!(p.stats().host_snapshots, 1);
        let probe = p.prefix_probe().unwrap();
        let key = probe.key(&a);
        assert!(probe.prefetch(&a, Some(&key)));
        assert!(
            !probe.prefetch(&a, Some(&key)),
            "queued or restored already"
        );
        let hit = p.try_attach(1, &a).unwrap().unwrap();
        assert_eq!(ops.dev_read(hit.snap_va), vec![0xA1; 192]);
        let s = p.stats();
        assert_eq!(s.host_prefetches, 1);
        assert_eq!(s.snapshots_restored, 1);
        assert_eq!(s.host_snapshots, 0);
        assert_eq!(s.attach_prompt_end, 1);
        p.finish_attach(1);
        p.release_prefix(1);
        let inner = p.shared.inner.lock();
        assert!(inner
            .published
            .values()
            .flatten()
            .all(|snap| snap.users == 0));
        drop(inner);
        assert!(
            !probe.prefetch(&prompt(5), None),
            "a miss prefetches nothing"
        );
    }

    /// Teardown with a tier: spills in flight are waited for, chunks freed, nothing leaked.
    #[test]
    fn drop_with_a_host_tier_frees_every_chunk() {
        let ops = Arc::new(MockVmm::default());
        ops.hold_fences.store(true, Ordering::SeqCst);
        let p = host_pool(ops.clone(), 448, 2, 192);
        let _a = publish_tailed(&p, &ops, 0, 10, 0xA1);
        let _b = publish_tailed(&p, &ops, 0, 20, 0xB2);
        assert_eq!(p.stats().snapshots_spilled, 1);
        drop(p);
        assert_eq!(ops.fences.lock().unwrap().len(), 0);
        assert_eq!(ops.host_frees.load(Ordering::SeqCst), 1);
        assert_eq!(
            ops.dev.lock().unwrap().len(),
            0,
            "every device buffer freed"
        );
    }

    /// Sub-`block_rows` matching ([`VmmKv::enable_fine_matching`]) — the direct test for
    /// design-review-vllm-throughput.md §7's cross-conversation system-prompt case. Two
    /// sequences share the first `fine_rows`-multiple depth of their content and diverge
    /// after it; the SECOND must attach the shared depth even though NEITHER prompt ever
    /// reaches the test pool's own `block_rows` (8) — the whole point of this mechanism.
    #[test]
    fn fine_matching_shares_a_common_prefix_below_the_physical_floor() {
        let ops = Arc::new(MockVmm::default());
        let mut p = pool(ops);
        p.enable_fine_matching(2, 100); // ceiling far above every prompt below, and above block_rows=8
        let shared = prompt(6); // 3 fine chunks of 2
        let mut a = shared.clone();
        a.extend(prompt(9).into_iter().map(|t| t + 1000)); // diverges after row 6
        p.try_attach(0, &a).unwrap(); // cold miss: nothing published yet
        p.publish_fine(&a, 2, 3, 8, |_, _| Ok(())).unwrap(); // 3 chunks x 2 rows = 6 rows shared

        let mut b = shared;
        b.extend(prompt(9).into_iter().map(|t| t + 2000)); // a DIFFERENT divergence
        let attach = p
            .try_attach(1, &b)
            .unwrap()
            .expect("shares the first 6 rows with `a`");
        assert_eq!(attach.rows, 6);
        assert_eq!(attach.segments.len(), 3);
        assert_eq!(attach.snap_bytes, 3 * 8);
    }

    /// A 9-chunk chain (mirroring 9,216 = 9 x 1,024 in the real deployment) well past the
    /// test pool's own native `block_rows` (8) — proving fine matching's depth is bounded
    /// only by `fine_ceiling`, not by any sibling native granularity.
    #[test]
    fn fine_matching_matches_a_nine_chunk_chain_past_the_native_block_size() {
        let ops = Arc::new(MockVmm::default());
        let mut p = pool(ops);
        p.enable_fine_matching(2, 100);
        let shared = prompt(18); // 9 fine chunks of 2, far past block_rows=8
        let mut a = shared.clone();
        a.push(999);
        p.try_attach(0, &a).unwrap();
        p.publish_fine(&a, 2, 9, 8, |_, _| Ok(())).unwrap();

        let mut b = shared;
        b.push(111);
        let attach = p.try_attach(1, &b).unwrap().expect("shares all 18 rows");
        assert_eq!(attach.rows, 18);
        assert_eq!(attach.segments.len(), 9);
    }

    /// The remainder past the longest matched EXACT multiple of `fine_rows` is left for
    /// prefill, the same boundary quantisation `hash_blocks`'s own doc accepts for whole
    /// `block_rows` blocks — not a bug, a deliberately bounded scope (see
    /// `try_attach_fine`'s doc).
    #[test]
    fn fine_matching_does_not_credit_a_partial_final_chunk() {
        let ops = Arc::new(MockVmm::default());
        let mut p = pool(ops);
        p.enable_fine_matching(2, 100);
        let shared = prompt(6);
        let mut a = shared.clone();
        a.push(1); // row 6: an extra row NOT aligned to another fine chunk
        a.push(2);
        p.try_attach(0, &a).unwrap();
        p.publish_fine(&a, 2, 3, 8, |_, _| Ok(())).unwrap(); // only the aligned 6 rows published

        let mut b = shared;
        b.push(9); // diverges at row 6, same as `a` up to there
        b.push(9);
        let attach = p
            .try_attach(1, &b)
            .unwrap()
            .expect("the aligned 6-row prefix still matches");
        assert_eq!(
            attach.rows, 6,
            "must not credit rows 6-7, published only as part of an unaligned remainder"
        );
    }

    /// Dedup: two sequences publishing the IDENTICAL shared prefix must not double-allocate
    /// — the copy-on-write point [`crate::memory::prefix::PrefixCache::insert`] documents for
    /// whole blocks applies here too.
    #[test]
    fn fine_matching_deduplicates_across_publishers() {
        let ops = Arc::new(MockVmm::default());
        let mut p = pool(ops.clone());
        p.enable_fine_matching(2, 100);
        let shared = prompt(6);
        let mut a = shared.clone();
        a.push(1);
        p.try_attach(0, &a).unwrap();
        p.publish_fine(&a, 2, 3, 8, |_, _| Ok(())).unwrap();
        assert_eq!(ops.allocs.load(Ordering::SeqCst), 3, "3 new chunks");

        let mut b = shared;
        b.push(2);
        p.try_attach(1, &b).unwrap();
        p.publish_fine(&b, 2, 3, 8, |_, _| Ok(())).unwrap();
        assert_eq!(
            ops.allocs.load(Ordering::SeqCst),
            3,
            "publishing the identical 3-chunk prefix again must allocate nothing new"
        );
    }

    /// Off by default: without `enable_fine_matching`, `publish_fine` is a pure no-op and
    /// `try_attach` never takes the fine branch — every existing caller of this crate is
    /// unaffected by this feature existing.
    #[test]
    fn fine_matching_off_by_default_is_a_no_op() {
        let ops = Arc::new(MockVmm::default());
        let p = pool(ops.clone());
        let a = prompt(6);
        p.publish_fine(&a, 2, 3, 8, |_, _| Ok(())).unwrap();
        assert_eq!(
            ops.allocs.load(Ordering::SeqCst),
            0,
            "fine matching is off: publish_fine must do nothing"
        );
        assert!(
            p.try_attach(0, &a).unwrap().is_none(),
            "nothing published on the (unchanged) native path either"
        );
    }

    /// Fine chunks count toward `cache_cap` and get evicted LRU under it, exactly like whole
    /// blocks and boundary snapshots — the bound the eviction-policy ask requires before this
    /// can ever be a default. Four distinct single-chunk prefixes, cap room for three: the
    /// fourth publish evicts the oldest (`a`), which must then miss; the newest still hits.
    #[test]
    fn fine_matching_evicts_lru_under_the_cache_cap_then_misses_correctly() {
        let ops = Arc::new(MockVmm::default());
        let mut p = pool_with_cap(ops.clone(), 24); // exactly 3 chunks x 8 B
        p.enable_fine_matching(2, 100);

        // Widely separated values, not `prompt(2)` plus a low-bit tweak: with only 2 u32s per
        // chunk, FxHasher (fast, non-cryptographic — `hash_blocks`'s own choice) has little
        // input to avalanche on, and a near-identical low-bit difference risks a genuine
        // 64-bit hash collision between two of these tiny test chunks (found the hard way:
        // this test originally used `prompt(2)` + `^= small`, and `insert()` correctly
        // detected the collision and refused the later chunk, which is the RIGHT behaviour
        // for a real hash collision — this test wants four independent chunks, not that).
        let a = vec![10_000u32, 10_001];
        let b = vec![20_000u32, 20_001];
        let c = vec![30_000u32, 30_001];
        // `pool_with_cap`'s test geometry has `batch: 2` (only slots 0/1 exist); every
        // `try_attach` call here is independent (a fresh cold check or a one-shot hit test),
        // so reusing slot 0 throughout is fine — nothing depends on per-slot identity.
        for content in [&a, &b, &c] {
            p.try_attach(0, content).unwrap();
            p.publish_fine(content, 2, 1, 8, |_, _| Ok(())).unwrap();
        }
        assert_eq!(
            p.stats().cache_bytes,
            24,
            "3 distinct chunks fit exactly at the cap"
        );
        assert_eq!(
            ops.frees.load(Ordering::SeqCst),
            0,
            "cap not yet exceeded: nothing evicted"
        );

        let d = vec![40_000u32, 40_001];
        p.try_attach(0, &d).unwrap();
        p.publish_fine(&d, 2, 1, 8, |_, _| Ok(())).unwrap();
        assert!(
            p.stats().cache_bytes <= 24,
            "still bounded after a 4th distinct chunk"
        );
        assert_eq!(
            ops.frees.load(Ordering::SeqCst),
            1,
            "the LRU chunk (a, published first) was evicted"
        );

        // An attach must leave at least one token for prefill to recompute (the same
        // invariant the native path enforces), so query with one extra trailing token beyond
        // each published chunk — exactly at chunk length, `rows >= prompt.len()` and a
        // correct chunk would still (correctly) report a miss.
        let mut a_query = a.clone();
        a_query.push(1);
        let mut d_query = d.clone();
        d_query.push(1);
        assert!(
            p.try_attach(0, &a_query).unwrap().is_none(),
            "a's only chunk was evicted: must miss now"
        );
        assert!(
            p.try_attach(0, &d_query).unwrap().is_some(),
            "d is the most recent: must still hit"
        );
    }

    #[test]
    fn idle_slot_releases_cache_holds_without_unmapping_writable_kv() {
        let ops = Arc::new(MockVmm::default());
        let p = pool_with_cap(ops.clone(), 448);
        let tokens = prompt(17);
        p.try_attach(0, &tokens).unwrap();
        p.ensure_rows(0, 17).unwrap();
        p.publish(0, &tokens, 192, |_| Ok(())).unwrap();
        p.try_attach(1, &tokens).unwrap().expect("shared prefix");
        let mapped = p.mapped_rows(0);

        p.release_prefix(0);
        assert_eq!(p.stats().snapshot_bytes, 192);
        p.release_prefix(1);
        {
            let mut inner = p.shared.inner.lock();
            while evict_one(&p.shared, &mut inner, false) {}
        }
        assert_eq!(p.stats().snapshot_bytes, 0);
        assert_eq!(p.stats().cache_bytes, 0);
        assert_eq!(p.mapped_rows(0), mapped);
        assert!(p.stats().blocks_live > 0);
        assert_eq!(ops.releases.load(Ordering::SeqCst), 0);
        p.release_prefix(0);
        p.begin_seq(0);
        p.begin_seq(1);
        assert_eq!(p.mapped_rows(0), 0);
        assert_eq!(p.mapped_rows(1), 0);
        let stats = p.stats();
        assert_eq!(stats.blocks_live, stats.cache_blocks);
    }

    #[test]
    fn short_boundaries_match_tokens_and_leave_a_token_to_recompute() {
        let ops = Arc::new(MockVmm::default());
        let p = pool_with_cap(ops, 256);
        let tokens = prompt(7);
        p.try_attach(0, &tokens).unwrap();
        p.ensure_rows(0, 7).unwrap();
        p.publish_kind(0, &tokens, 4, Kind::SHARED_END, 32, |_| Ok(()))
            .unwrap();
        p.publish_at(0, &tokens, 6, 48, |_| Ok(())).unwrap();
        p.begin_seq(0);

        assert_eq!(p.try_attach(1, &tokens).unwrap().unwrap().rows, 6);
        assert_eq!(p.mapped_rows(1), 0);
        assert_eq!(p.stats().blocks_shared_mapped, 0);
        p.finish_attach(1);
        p.ensure_rows(1, 7).unwrap();
        assert_eq!(p.mapped_rows(1), 8);
        p.begin_seq(1);
        assert_eq!(p.try_attach(1, &tokens[..6]).unwrap().unwrap().rows, 4);
        p.begin_seq(1);
        let mut changed = tokens.clone();
        changed[5] ^= 1;
        assert_eq!(p.try_attach(1, &changed).unwrap().unwrap().rows, 4);
        p.begin_seq(1);
        changed[0] ^= 1;
        assert!(p.try_attach(1, &changed).unwrap().is_none());
    }

    #[test]
    fn partial_boundary_shares_only_complete_blocks() {
        let ops = Arc::new(MockVmm::default());
        let p = pool(ops.clone());
        let tokens = prompt(25);
        p.try_attach(0, &tokens).unwrap();
        p.ensure_rows(0, 25).unwrap();
        p.publish_kind(0, &tokens, 16, Kind::SHARED_END, 64, |_| Ok(()))
            .unwrap();
        p.publish_at(0, &tokens, 21, 96, |_| Ok(())).unwrap();
        p.begin_seq(0);
        assert_eq!(p.try_attach(0, &tokens[..21]).unwrap().unwrap().rows, 16);
        let hit = p.try_attach(1, &tokens).unwrap().unwrap();
        assert_eq!(hit.rows, 21);
        assert_eq!(p.mapped_rows(1), 16);
        assert_eq!(p.stats().blocks_shared_mapped, 8);
        ops.fail_creates.store(1, Ordering::SeqCst);
        assert!(p.ensure_rows(1, 22).is_err());
        p.ensure_rows(1, 22).unwrap();
        assert_eq!(p.mapped_rows(1), 24);
        p.finish_attach(1);
        p.begin_seq(1);
        p.begin_seq(0);
        let mut changed = tokens.clone();
        changed[20] ^= 1;
        assert_eq!(p.try_attach(1, &changed).unwrap().unwrap().rows, 16);
    }

    #[test]
    fn reused_snapshots_leave_room_for_a_new_prefix() {
        let ops = Arc::new(MockVmm::default());
        let p = pool_with_cap(ops, 96);
        for first in [10, 20, 30] {
            let mut tokens = prompt(7);
            tokens[0] = first;
            p.begin_seq(0);
            p.try_attach(0, &tokens).unwrap();
            p.ensure_rows(0, 7).unwrap();
            p.publish_at(0, &tokens, 6, 48, |_| Ok(())).unwrap();
            p.begin_seq(1);
            assert_eq!(p.try_attach(1, &tokens).unwrap().unwrap().rows, 6);
            p.finish_attach(1);
        }
        p.begin_seq(1);
        let mut oldest = prompt(7);
        oldest[0] = 10;
        assert!(p.try_attach(1, &oldest).unwrap().is_none());
        assert_eq!(p.stats().cache_bytes, 96);
        assert_eq!(p.stats().snapshots_evicted, 1);
    }

    #[test]
    fn oom_reclamation_can_evict_the_last_reused_snapshot() {
        let ops = Arc::new(MockVmm::default());
        let p = pool_with_cap(ops, 176);
        let tokens = prompt(7);
        p.try_attach(0, &tokens).unwrap();
        p.ensure_rows(0, 7).unwrap();
        p.publish_at(0, &tokens, 6, 48, |_| Ok(())).unwrap();
        p.begin_seq(0);
        p.try_attach(1, &tokens).unwrap().unwrap();
        p.finish_attach(1);
        p.begin_seq(1);
        let long = prompt(17);
        p.try_attach(0, &long).unwrap().unwrap();
        p.finish_attach(0);
        p.ensure_rows(0, 17).unwrap();
        p.publish_at(0, &long, 16, 48, |_| Ok(())).unwrap();
        assert_eq!(p.stats().cache_bytes, 304);
        let mut inner = p.shared.inner.lock();
        assert!(evict_one(&p.shared, &mut inner, false));
        assert_eq!(inner.stats.snapshot_bytes, 0);
    }

    #[test]
    fn short_snapshot_stays_pinned_until_restore_finishes() {
        let ops = Arc::new(MockVmm::default());
        let p = pool_with_cap(ops.clone(), 48);
        let a = prompt(7);
        p.try_attach(0, &a).unwrap();
        p.ensure_rows(0, 7).unwrap();
        p.publish_at(0, &a, 6, 48, |_| Ok(())).unwrap();
        let hit = p.try_attach(1, &a).unwrap().unwrap();
        p.begin_seq(0);
        let mut b = a.clone();
        b[0] ^= 1;
        p.try_attach(0, &b).unwrap();
        p.ensure_rows(0, 7).unwrap();
        p.publish_at(0, &b, 6, 48, |_| Ok(())).unwrap();
        let inner = p.shared.inner.lock();
        assert!(inner.published[&None]
            .iter()
            .any(|snap| snap.device_va() == Some(hit.snap_va) && snap.users == 1));
        drop(inner);
        p.finish_attach(1);
        p.release_prefix(1);
        assert_eq!(p.stats().cache_bytes, 48);
        assert_eq!(ops.frees.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn partial_publication_rejects_changed_or_uncomputed_tokens() {
        let ops = Arc::new(MockVmm::default());
        let p = pool(ops.clone());
        let tokens = prompt(17);
        p.try_attach(0, &tokens).unwrap();
        p.ensure_rows(0, 8).unwrap();
        assert!(p.publish_at(0, &tokens, 15, 48, |_| Ok(())).is_err());
        p.ensure_rows(0, 17).unwrap();
        let mut changed = tokens.clone();
        changed[0] ^= 1;
        assert!(p.publish_at(0, &changed, 15, 48, |_| Ok(())).is_err());
        assert!(p
            .publish_at(0, &tokens, 15, 48, |_| {
                Err(RuntimeError::Device("snapshot copy failed".into()))
            })
            .is_err());
        assert_eq!(p.stats().snapshot_bytes, 0);
        assert_eq!(ops.frees.load(Ordering::SeqCst), 1);
        p.begin_seq(0);
        assert!(p.try_attach(1, &tokens).unwrap().is_none());
    }

    #[test]
    fn snapshot_fill_runs_without_the_pool_lock() {
        let p = pool(Arc::new(MockVmm::default()));
        let tokens = prompt(17);
        p.try_attach(0, &tokens).unwrap();
        p.ensure_rows(0, 17).unwrap();
        p.publish_at(0, &tokens, 15, 48, |_| {
            assert!(p.shared.inner.try_lock().is_some());
            Ok(())
        })
        .unwrap();
    }

    #[test]
    fn concurrent_snapshot_publish_keeps_one_buffer() {
        let ops = Arc::new(MockVmm::default());
        let p = pool(ops.clone());
        let tokens = prompt(17);
        p.try_attach(0, &tokens).unwrap();
        p.ensure_rows(0, 17).unwrap();
        let barrier = std::sync::Barrier::new(2);
        std::thread::scope(|scope| {
            for _ in 0..2 {
                scope.spawn(|| {
                    p.publish_at(0, &tokens, 15, 48, |_| {
                        barrier.wait();
                        Ok(())
                    })
                    .unwrap();
                });
            }
        });
        assert_eq!(p.stats().snapshot_bytes, 48);
        assert_eq!(ops.allocs.load(Ordering::SeqCst), 2);
        assert_eq!(ops.frees.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn drop_returns_everything() {
        let ops = Arc::new(MockVmm::default());
        {
            let p = pool(ops.clone());
            let pr = prompt(17);
            p.try_attach(0, &pr).unwrap();
            p.ensure_rows(0, 17).unwrap();
            p.publish(0, &pr, 64, |_| Ok(())).unwrap();
            p.try_attach(1, &pr).unwrap().expect("attach");
            p.ensure_rows(1, 17).unwrap();
        }
        // Every created block released, every snapshot freed, maps unmapped.
        assert_eq!(
            ops.creates.load(Ordering::SeqCst),
            ops.releases.load(Ordering::SeqCst),
            "physical blocks leaked"
        );
        assert_eq!(
            ops.allocs.load(Ordering::SeqCst),
            ops.frees.load(Ordering::SeqCst),
            "snapshots leaked"
        );
    }

    /// The slab maps everything (granularity-rounded), the watermark wait
    /// returns, and Drop releases exactly what was created.
    #[test]
    fn slab_maps_all_and_tears_down() {
        let ops = Arc::new(MockVmm::default());
        // gran 16: 100 B → reserved 112; chunk hint 30 → 32-B chunks
        // (32, 32, 32, 16).
        let slab = VmmSlab::new(ops.clone() as Arc<dyn VmmOps>, 100, 30).expect("slab");
        slab.wait_mapped(100).expect("mapped");
        assert_eq!(ops.creates.load(Ordering::SeqCst), 4);
        assert_eq!(ops.maps.load(Ordering::SeqCst), 4);
        let view = slab.view(16, 64).unwrap();
        let evidence = view.allocation_evidence().unwrap();
        assert_eq!(evidence.len(), 3);
        assert_eq!(evidence.iter().map(|r| r.bytes).sum::<u64>(), 64);
        assert!(slab.view(96, 5).is_err());
        assert!(slab.view(u64::MAX, 1).is_err());
        drop(slab);
        assert!(view.allocation_evidence().is_none());
        assert_eq!(ops.unmaps.load(Ordering::SeqCst), 4);
        assert_eq!(ops.releases.load(Ordering::SeqCst), 4);
    }

    /// A commit failure mid-slab reaches the waiter as an error instead of a
    /// hang, and Drop still balances create/release for the chunks that DID
    /// commit.
    #[test]
    fn slab_commit_error_reaches_waiter() {
        let ops = Arc::new(MockVmm::default());
        ops.fail_creates.store(1, Ordering::SeqCst);
        let slab = VmmSlab::new(ops.clone() as Arc<dyn VmmOps>, 64, 16).expect("slab");
        assert!(slab.wait_mapped(64).is_err(), "commit error must propagate");
        drop(slab);
        assert_eq!(
            ops.creates.load(Ordering::SeqCst),
            ops.releases.load(Ordering::SeqCst),
            "created chunks leaked"
        );
    }

    /// Pooled chunks with matching sizes are re-mapped instead of created:
    /// 100 B at chunk 32 needs (32, 32, 32, 16); a pool holding one 32 and
    /// one 16 leaves exactly two creates. The pool is drained either way.
    #[test]
    fn slab_reuses_pooled_chunks() {
        let ops = Arc::new(MockVmm::default());
        ops.pool
            .lock()
            .unwrap()
            .extend([(9001u64, 32u64), (9002, 16)]);
        let slab = VmmSlab::new(ops.clone() as Arc<dyn VmmOps>, 100, 30).expect("slab");
        slab.wait_mapped(100).expect("mapped");
        assert_eq!(
            ops.creates.load(Ordering::SeqCst),
            2,
            "two chunks missing from pool"
        );
        assert_eq!(ops.maps.load(Ordering::SeqCst), 4, "all four chunks mapped");
        assert!(ops.pool.lock().unwrap().is_empty(), "pool drained");
        drop(slab); // PLOW_SLAB_KEEP unset → all four released
        assert_eq!(ops.releases.load(Ordering::SeqCst), 4);
    }

    #[test]
    fn slab_provenance_preserves_pooled_physical_identity_not_old_binding() {
        let ops = Arc::new(MockVmm::default());
        let handle = ops.create(64).unwrap();
        let va = ops.reserve(64).unwrap();
        ops.map(va, 64, handle).unwrap();
        let old = ops.allocation_provenance(va, 64).unwrap();
        let before = old.evidence(va, 64).unwrap();
        ops.unmap(va, 64);
        ops.address_free(va, 64);
        ops.pool_put(vec![(handle, 64)]);
        let slab = VmmSlab::new(ops.clone(), 64, 64).unwrap();
        let view = slab.view(0, 64).unwrap();
        let after = view.allocation_evidence().unwrap();
        assert_eq!(before[0].physical_id, after[0].physical_id);
        assert_ne!(before[0].binding_generation, after[0].binding_generation);
        assert!(old.evidence(va, 64).is_none());
        assert_eq!(ops.creates.load(Ordering::SeqCst), 1);
        drop(slab);
        assert!(view.allocation_evidence().is_none());
    }

    #[test]
    fn slab_provenance_driver_failures_never_publish_a_carve() {
        for fail_access in [false, true] {
            let ops = Arc::new(MockVmm::default());
            if fail_access {
                ops.fail_access.store(1, Ordering::SeqCst);
            } else {
                ops.fail_maps.store(1, Ordering::SeqCst);
            }
            let slab = VmmSlab::new(ops.clone(), 64, 16).unwrap();
            assert!(slab.view(0, 16).is_err());
            assert!(ops.allocation_provenance(slab.base(), 16).is_none());
            drop(slab);
            assert_eq!(
                ops.creates.load(Ordering::SeqCst),
                ops.releases.load(Ordering::SeqCst)
            );
        }
    }

    /// Spin until the pre-creator has parked `want` blocks (it runs on its
    /// own thread; the tests need a settled pool before asserting counters).
    fn wait_pooled(p: &VmmKv, want: u64) {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while p.stats().blocks_pooled < want {
            assert!(
                std::time::Instant::now() < deadline,
                "pre-creator never reached {want} pooled blocks"
            );
            std::thread::yield_now();
        }
    }

    /// `enable_block_pool`: the pre-creator fills the pool off the request
    /// path, `ensure_rows` draws from it instead of the driver, zero-ref
    /// blocks park back in the pool, and Drop releases every parked handle.
    #[test]
    fn kv_block_pool_recycles_and_precreates() {
        let ops = Arc::new(MockVmm::default());
        // uniform_pool: 2 full layers × K/V = 4 tracks, 1 kv head, 64 B
        // blocks → pre-create target = 4 × 1 × 2 = 8 blocks.
        let mut p = uniform_pool(ops.clone());
        p.enable_block_pool(8 * 64);
        wait_pooled(&p, 8);
        assert_eq!(ops.creates.load(Ordering::SeqCst), 8);

        // One window column (8 rows) = 4 blocks — all served from the pool.
        p.ensure_rows(0, 8).unwrap();
        assert_eq!(ops.creates.load(Ordering::SeqCst), 8, "no driver create");
        let st = p.stats();
        assert_eq!(st.blocks_reused, 4);
        assert_eq!(st.blocks_pooled, 4);
        assert_eq!(st.blocks_live, 4);

        // Window reset derefs to zero refs → blocks park, none released.
        p.begin_seq(0);
        p.ensure_rows(0, 8).unwrap();
        assert_eq!(
            ops.creates.load(Ordering::SeqCst),
            8,
            "recycled, not created"
        );
        p.begin_seq(0);
        assert_eq!(p.stats().blocks_pooled, 8);
        assert_eq!(ops.releases.load(Ordering::SeqCst), 0);

        drop(p);
        assert_eq!(
            ops.releases.load(Ordering::SeqCst),
            8,
            "every parked handle released at drop"
        );
    }

    #[test]
    fn live_kv_recycles_blocks_without_load_time_commit() {
        let ops = Arc::new(MockVmm::default());
        let geo = uniform_pool(ops.clone()).geometry().clone();
        let mut p = VmmKv::new_live(ops.clone(), geo, 64).unwrap();
        p.enable_block_recycling(8 * 64);
        assert_eq!(ops.creates.load(Ordering::SeqCst), 0);
        assert_eq!(p.stats().blocks_pooled, 0);
        assert_eq!(p.stats().blocks_live, 0);

        p.ensure_rows(0, 8).unwrap();
        assert_eq!(ops.creates.load(Ordering::SeqCst), 4);
        p.begin_seq(0);
        assert_eq!(p.stats().blocks_pooled, 4);
        p.ensure_rows(0, 8).unwrap();
        assert_eq!(ops.creates.load(Ordering::SeqCst), 4);
        assert_eq!(p.stats().blocks_reused, 4);

        p.begin_seq(0);
        drop(p);
        assert_eq!(ops.releases.load(Ordering::SeqCst), 4);
    }

    #[test]
    fn live_kv_reuses_blocks_across_sequences() {
        let ops = Arc::new(MockVmm::default());
        let geo = uniform_pool(ops.clone()).geometry().clone();
        let mut p = VmmKv::new_live(ops.clone(), geo, 64).unwrap();
        p.enable_block_pool(8 * 64);
        wait_pooled(&p, 8);
        let created = ops.creates.load(Ordering::SeqCst);

        p.ensure_rows(0, 1).unwrap();
        p.begin_seq(0);
        p.ensure_rows(0, 1).unwrap();

        assert_eq!(
            ops.creates.load(Ordering::SeqCst),
            created,
            "live sequence reset must reuse pooled blocks"
        );
    }

    /// The pool cap bounds parked VRAM: overflowing zero-ref blocks release
    /// to the driver instead of parking.
    #[test]
    fn kv_block_pool_cap_bounds_parked_blocks() {
        let ops = Arc::new(MockVmm::default());
        let mut p = uniform_pool(ops.clone());
        // Cap = 2 blocks; pre-create target = min(2, 8) = 2.
        p.enable_block_pool(2 * 64);
        wait_pooled(&p, 2);

        // Full window: 4 columns × 4 tracks = 16 blocks (2 reused, 14 fresh).
        p.ensure_rows(0, 32).unwrap();
        assert_eq!(ops.creates.load(Ordering::SeqCst), 16);
        assert_eq!(p.stats().blocks_reused, 2);

        // All 16 hit zero refs: 2 park (cap), 14 release.
        p.begin_seq(0);
        let st = p.stats();
        assert_eq!(st.blocks_pooled, 2);
        assert_eq!(ops.releases.load(Ordering::SeqCst), 14);
    }

    /// The OOM path with pooling on: eviction's zero-ref blocks PARK in the
    /// pool (they don't free VRAM), so `create_block`'s retry loop must draw
    /// the pool on every iteration. Checking it only on entry spun
    /// create-fail/evict until the cache ran dry and reported OOM with
    /// reusable handles in hand.
    #[test]
    fn oom_eviction_feeds_the_pool_not_the_driver() {
        let ops = Arc::new(MockVmm::default());
        let mut p = uniform_pool(ops.clone());
        p.enable_block_pool(2 * 64); // cap 2 blocks; pre-creates 2
        wait_pooled(&p, 2);

        // Two cache-published columns on seq 0 (8 blocks held by the radix
        // cache after the window drops), then release the window.
        let pr = prompt(17);
        p.ensure_rows(0, 17).unwrap();
        p.publish(0, &pr, 4, |_| Ok(())).unwrap();
        p.begin_seq(0);

        // Every driver create now fails. Growing seq 1 by one column (4
        // blocks) must succeed anyway: 2 from the pool, then an eviction
        // parks its zero-ref blocks and the loop reuses them.
        ops.fail_creates.store(1 << 20, Ordering::SeqCst);
        let created_before = ops.creates.load(Ordering::SeqCst);
        p.ensure_rows(1, 8).unwrap();
        assert_eq!(
            ops.creates.load(Ordering::SeqCst),
            created_before,
            "no driver create can have succeeded"
        );
        assert!(
            p.stats().blocks_reused >= 4,
            "growth must have been served from pooled handles"
        );
    }

    /// Deferred reclaim: `begin_seq` keeps a private row-0 block in place,
    /// leaves the rest mapped-but-stale for the pool thread, and the next
    /// occupant's row-0 pre-map is free. The block budget is the synchronous
    /// path's: the stale blocks park in the pool and regrowth draws them.
    #[test]
    fn deferred_recycle_keeps_private_column_zero_and_retires_the_rest_off_thread() {
        let ops = Arc::new(MockVmm::default());
        let mut p = uniform_pool(ops.clone());
        p.enable_block_recycling(16 * 64);
        p.enable_deferred_reclaim();
        // Full window: 4 columns × 4 tracks = 16 private blocks.
        p.ensure_rows(0, 32).unwrap();
        assert_eq!(ops.creates.load(Ordering::SeqCst), 16);
        assert_eq!(ops.maps.load(Ordering::SeqCst), 16);

        p.begin_seq(0);
        let st = p.stats();
        assert_eq!(st.blocks_kept, 4, "column 0 handed over in place");
        assert_eq!(p.mapped_rows(0), 8, "row 0 writable before any ensure_rows");
        assert_eq!(
            st.blocks_live, 16,
            "nothing dereferenced on the caller's thread"
        );
        p.ensure_rows(0, 1).unwrap();
        assert_eq!(
            ops.maps.load(Ordering::SeqCst),
            16,
            "begin_slot's pre-map is free"
        );
        assert_eq!(ops.creates.load(Ordering::SeqCst), 16);

        p.sync_reclaim();
        let st = p.stats();
        assert_eq!(st.blocks_stale, 0);
        assert_eq!(st.blocks_reclaimed, 12);
        assert_eq!(
            ops.unmaps.load(Ordering::SeqCst),
            12,
            "columns 1..3 unmapped by the reclaimer"
        );
        assert_eq!(st.blocks_pooled, 12);
        assert_eq!(st.blocks_live, 4);
        assert_eq!(ops.releases.load(Ordering::SeqCst), 0);

        p.ensure_rows(0, 32).unwrap();
        assert_eq!(
            ops.creates.load(Ordering::SeqCst),
            16,
            "regrowth draws the pool, no new HBM"
        );
        assert_eq!(p.stats().blocks_reused, 12);
        assert_eq!(p.stats().blocks_live, 16);
        drop(p);
        assert_eq!(ops.unmaps.load(Ordering::SeqCst), 12 + 16);
        assert_eq!(ops.releases.load(Ordering::SeqCst), 16, "no leak at drop");
    }

    /// A window's columns of one (track, head) are VA-adjacent: growing it grants access once per
    /// run, not once per block.
    #[test]
    fn ensure_rows_grants_access_once_per_contiguous_run() {
        let ops = Arc::new(MockVmm::default());
        let p = uniform_pool(ops.clone());
        p.ensure_rows(0, 32).unwrap(); // 4 columns x 4 tracks
        assert_eq!(ops.maps.load(Ordering::SeqCst), 16);
        assert_eq!(
            ops.accesses.load(Ordering::SeqCst),
            4,
            "one grant per (track, head)"
        );
        assert_eq!(p.mapped_rows(0), 32);
        p.ensure_rows(1, 9).unwrap(); // 2 columns
        assert_eq!(ops.accesses.load(Ordering::SeqCst), 8);
        p.ensure_rows(1, 17).unwrap(); // grows by one column
        assert_eq!(ops.maps.load(Ordering::SeqCst), 16 + 8 + 4);
        assert_eq!(ops.accesses.load(Ordering::SeqCst), 12);
    }

    /// A failed grant on a later run unmaps that run and keeps the frontier where it was.
    #[test]
    fn a_failed_run_grant_unwinds_the_run_and_keeps_the_frontier() {
        let ops = Arc::new(MockVmm::default());
        let p = uniform_pool(ops.clone());
        ops.fail_access.store(2, Ordering::SeqCst); // the second (track, head) run
        assert!(p.ensure_rows(0, 32).is_err());
        assert_eq!(p.mapped_rows(0), 0);
        assert_eq!(
            ops.unmaps.load(Ordering::SeqCst),
            4,
            "the ungranted run only"
        );
        assert_eq!(p.stats().blocks_live, 4, "the granted run stays mapped");
        p.ensure_rows(0, 32).unwrap();
        assert_eq!(p.mapped_rows(0), 32);
        assert_eq!(ops.maps.load(Ordering::SeqCst), 8 + 12);
    }

    /// With the stale reserve, a retired window's private columns stay mapped for the slot's next
    /// occupant: its regrowth makes no driver call.
    #[test]
    fn stale_reserve_keeps_private_columns_for_the_next_occupant() {
        let ops = Arc::new(MockVmm::default());
        let mut p = uniform_pool(ops.clone());
        p.enable_block_recycling(16 * 64);
        p.enable_deferred_reclaim();
        p.enable_stale_reserve();
        p.ensure_rows(0, 32).unwrap();
        p.begin_seq(0);
        p.sync_reclaim();
        assert_eq!(
            ops.unmaps.load(Ordering::SeqCst),
            0,
            "private columns kept mapped"
        );
        assert_eq!(p.stats().blocks_stale, 12);
        p.ensure_rows(0, 32).unwrap();
        assert_eq!(
            ops.maps.load(Ordering::SeqCst),
            16,
            "regrowth reuses in place"
        );
        assert_eq!(p.stats().blocks_stale, 0);
        assert_eq!(p.stats().blocks_live, 16);
    }

    /// A retire is kept only while kept plus parked blocks fit the pool cap; past it the
    /// reclaimer unmaps as before (parking up to the cap, releasing the rest).
    #[test]
    fn stale_reserve_is_bounded_by_the_pool_cap() {
        let ops = Arc::new(MockVmm::default());
        let mut p = uniform_pool(ops.clone());
        p.enable_block_recycling(8 * 64);
        p.enable_deferred_reclaim();
        p.enable_stale_reserve();
        p.ensure_rows(0, 32).unwrap();
        p.begin_seq(0);
        p.sync_reclaim();
        let st = p.stats();
        assert_eq!(
            st.blocks_stale, 0,
            "a retire that does not fit is reclaimed as before"
        );
        assert_eq!(ops.unmaps.load(Ordering::SeqCst), 12);
        assert_eq!(st.blocks_pooled, 8);
    }

    /// Memory the reserve holds is never an OOM: a create that fails unmaps a kept block of any
    /// slot and reuses its handle.
    #[test]
    fn stale_reserve_yields_its_blocks_before_an_admission_oom() {
        let ops = Arc::new(MockVmm::default());
        let mut p = uniform_pool(ops.clone());
        p.enable_block_recycling(16 * 64);
        p.enable_deferred_reclaim();
        p.enable_stale_reserve();
        p.ensure_rows(0, 32).unwrap();
        p.begin_seq(0);
        p.sync_reclaim();
        assert_eq!(p.stats().blocks_stale, 12);
        ops.fail_creates.store(1_000, Ordering::SeqCst);
        p.ensure_rows(1, 24).unwrap(); // 12 blocks, all taken from seq 0's reserve
        assert_eq!(ops.creates.load(Ordering::SeqCst), 16);
        assert_eq!(p.stats().blocks_stale, 0);
        assert_eq!(p.mapped_rows(1), 24);
        assert!(p.ensure_rows(1, 32).is_err(), "nothing left to yield");
    }

    /// A published (cache-shared) column 0 cannot be handed over — the next
    /// occupant would overwrite every sharer — so it is unmapped inline and
    /// `ensure_rows(seq, 1)` maps a private block. Shared columns above it are
    /// dereferenced by the reclaimer; the cache keeps the blocks.
    #[test]
    fn deferred_recycle_swaps_a_shared_column_zero_inline() {
        let ops = Arc::new(MockVmm::default());
        let mut p = uniform_pool(ops.clone());
        p.enable_block_recycling(16 * 64);
        p.enable_deferred_reclaim();
        let pr = prompt(17); // 2 whole blocks + 1 row → 3 columns mapped
        p.ensure_rows(0, 17).unwrap();
        p.publish(0, &pr, 4, |_| Ok(())).unwrap(); // columns 0, 1 shared with the cache
        assert_eq!(p.stats().cache_blocks, 8);
        assert_eq!(ops.creates.load(Ordering::SeqCst), 12);

        p.begin_seq(0);
        assert_eq!(
            ops.unmaps.load(Ordering::SeqCst),
            4,
            "only column 0 on the caller's thread"
        );
        assert_eq!(p.stats().blocks_kept, 0);
        assert_eq!(p.mapped_rows(0), 0);
        p.ensure_rows(0, 1).unwrap();
        assert_eq!(
            ops.creates.load(Ordering::SeqCst),
            16,
            "fresh private column 0"
        );
        assert_eq!(p.mapped_rows(0), 8);

        p.sync_reclaim();
        let st = p.stats();
        assert_eq!(ops.unmaps.load(Ordering::SeqCst), 12);
        assert_eq!(st.blocks_stale, 0);
        assert_eq!(
            st.cache_blocks, 8,
            "the published prefix survives the recycle"
        );
        assert_eq!(st.blocks_live, 8 + 4, "cache blocks + the new column 0");
        assert_eq!(st.blocks_pooled, 4, "the private tail column parked");
        assert_eq!(ops.releases.load(Ordering::SeqCst), 0);
    }

    /// If the new occupant grows into a stale column before the reclaimer
    /// reaches it, `ensure_rows` settles the column itself: a private block is
    /// reused in place (no driver call), a shared one is unmapped and replaced.
    #[test]
    fn ensure_rows_settles_stale_columns_the_reclaimer_has_not_reached() {
        let ops = Arc::new(MockVmm::default());
        let mut p = uniform_pool(ops.clone());
        p.enable_block_recycling(16 * 64);
        let _stalled = p.stall_reclaim();
        p.ensure_rows(0, 24).unwrap(); // 3 private columns, 12 blocks
        p.publish(0, &prompt(9), 4, |_| Ok(())).unwrap(); // column 0 shared
        assert_eq!(ops.creates.load(Ordering::SeqCst), 12);

        p.begin_seq(0);
        assert_eq!(ops.unmaps.load(Ordering::SeqCst), 4, "column 0 swapped out");
        assert_eq!(p.stats().blocks_stale, 8);
        // Column 0 fresh; columns 1–2 private and stale → reused in place.
        p.ensure_rows(0, 24).unwrap();
        assert_eq!(ops.creates.load(Ordering::SeqCst), 16);
        assert_eq!(ops.maps.load(Ordering::SeqCst), 16);
        assert_eq!(ops.unmaps.load(Ordering::SeqCst), 4);
        assert_eq!(p.stats().blocks_kept, 8);
        assert_eq!(p.stats().blocks_stale, 0);
        assert_eq!(p.mapped_rows(0), 24);

        // Publish two columns. Column 0 re-matches the node from the first
        // publish (same first block of tokens), so the window's fresh column-0
        // block stays private; column 1 becomes shared; column 2 stays private.
        p.publish(0, &prompt(17), 4, |_| Ok(())).unwrap();
        p.begin_seq(0);
        assert_eq!(
            ops.unmaps.load(Ordering::SeqCst),
            4,
            "private column 0 kept again"
        );
        assert_eq!(p.stats().blocks_kept, 12);
        assert_eq!(p.stats().blocks_stale, 8);
        p.ensure_rows(0, 24).unwrap();
        // column 1 (shared, stale): 4 unmaps + 4 creates + 4 maps; column 2 (private, stale): kept.
        assert_eq!(ops.unmaps.load(Ordering::SeqCst), 8);
        assert_eq!(ops.creates.load(Ordering::SeqCst), 20);
        assert_eq!(ops.maps.load(Ordering::SeqCst), 20);
        assert_eq!(p.stats().blocks_kept, 16);
        assert_eq!(p.stats().blocks_stale, 0);
    }

    /// An attach hit on a recycled slot drops the mappings in the prefix's columns (the private
    /// column 0 and another occupant's stale block) before multi-mapping the shared prefix over
    /// the same VAs; the stale column past the prefix is left to the reclaimer.
    #[test]
    fn try_attach_drops_stale_mappings_before_multi_mapping() {
        let ops = Arc::new(MockVmm::default());
        let mut p = uniform_pool(ops.clone());
        p.enable_block_recycling(16 * 64);
        let _stalled = p.stall_reclaim();
        let pr = prompt(17);
        p.ensure_rows(0, 17).unwrap();
        p.publish(0, &pr, 4, |_| Ok(())).unwrap(); // 2 shared columns on seq 0

        p.ensure_rows(1, 24).unwrap(); // seq 1: 3 private columns
        p.begin_seq(1);
        assert_eq!(p.stats().blocks_stale, 8);
        let unmaps = ops.unmaps.load(Ordering::SeqCst);
        let maps = ops.maps.load(Ordering::SeqCst);
        let hit = p.try_attach(1, &pr).unwrap().expect("hit");
        assert_eq!(hit.rows, 16);
        assert_eq!(
            p.stats().blocks_stale,
            4,
            "column 2, past the prefix, stays for the reclaimer"
        );
        assert_eq!(
            ops.unmaps.load(Ordering::SeqCst),
            unmaps + 8,
            "column 0 + stale column 1"
        );
        assert_eq!(ops.maps.load(Ordering::SeqCst), maps + 8);
        assert_eq!(p.mapped_rows(1), 16);
    }

    /// Zero-ref handles past the pool cap are released on the pool thread —
    /// here from the cache eviction `begin_seq`'s trim performs.
    #[test]
    fn deferred_reclaim_releases_evicted_blocks_off_thread() {
        let ops = Arc::new(MockVmm::default());
        let mut p = pool_with_cap(ops.clone(), 64); // cache soft cap: one block
        p.enable_deferred_reclaim();
        p.ensure_rows(0, 9).unwrap(); // 2 columns × 2 tracks
                                      // Column 0 shared: 128 B of cache over a 64 B cap, pinned by the lease.
        p.publish(0, &prompt(9), 4, |_| Ok(())).unwrap();
        assert_eq!(p.stats().cache_blocks, 2);

        p.begin_seq(0); // lease dropped → trim evicts the node; column 1 → stale
        p.sync_reclaim();
        let st = p.stats();
        assert_eq!(st.nodes_evicted, 1);
        assert_eq!(st.blocks_live, 0);
        assert_eq!(ops.unmaps.load(Ordering::SeqCst), 4);
        assert_eq!(ops.releases.load(Ordering::SeqCst), 4);
    }

    fn strict_ops() -> Arc<MockVmm> {
        let ops = Arc::new(MockVmm::default());
        ops.strict.store(true, Ordering::SeqCst);
        ops
    }

    /// Every mapping torn down exactly once, and every block handle released exactly once.
    fn assert_balanced(ops: &MockVmm) {
        assert_eq!(
            ops.violations.load(Ordering::SeqCst),
            0,
            "a VA mapped twice or unmapped while unmapped"
        );
        assert!(
            ops.mapped.lock().unwrap().is_empty(),
            "a mapping outlived the pool"
        );
        assert_eq!(
            ops.releases.load(Ordering::SeqCst),
            ops.creates.load(Ordering::SeqCst)
        );
    }

    /// Turn 2 in turn 1's slot: the slot's stale column IS the published block the attach maps
    /// there, so it is kept in place (no unmap, no map, refcount unchanged); only the private
    /// column 0 `begin_slot` pre-mapped is swapped, and the stale column past the prefix is left to
    /// the reclaimer, whose pass then takes it — never the kept, now live, column.
    #[test]
    fn try_attach_keeps_a_stale_slot_that_already_maps_the_prefix_block() {
        let ops = strict_ops();
        let mut p = uniform_pool(ops.clone());
        p.enable_block_recycling(16 * 64);
        let stalled = p.stall_reclaim();
        let pr = prompt(17);
        p.ensure_rows(0, 24).unwrap(); // 3 private columns x 4 tracks
        p.publish(0, &pr, 4, |_| Ok(())).unwrap(); // columns 0, 1 now shared with the cache
        p.begin_seq(0); // shared column 0 unmapped inline; columns 1 (shared), 2 (private) stale
        assert_eq!(p.stats().blocks_stale, 8);
        p.ensure_rows(0, 1).unwrap(); // begin_slot's fresh private column 0
        let (unmaps, maps) = (
            ops.unmaps.load(Ordering::SeqCst),
            ops.maps.load(Ordering::SeqCst),
        );
        let hit = p.try_attach(0, &pr).unwrap().expect("hit");
        assert_eq!(hit.rows, 16);
        assert_eq!(
            ops.unmaps.load(Ordering::SeqCst) - unmaps,
            4,
            "only the private column 0"
        );
        assert_eq!(ops.maps.load(Ordering::SeqCst) - maps, 4, "only column 0");
        assert_eq!(p.stats().blocks_attach_kept, 4, "column 1 kept in place");
        assert_eq!(p.stats().blocks_stale, 4, "column 2 left for the reclaimer");
        assert_eq!(p.mapped_rows(0), 16);
        reclaim_stale(&p.shared, 0);
        assert_eq!(
            ops.unmaps.load(Ordering::SeqCst) - unmaps,
            8,
            "the reclaimer took column 2 only"
        );
        assert_eq!(p.stats().blocks_stale, 0);
        assert_eq!(p.mapped_rows(0), 16, "the kept column is still mapped");
        drop(stalled);
        drop(p);
        assert_balanced(&ops);
    }

    /// The keep path against a live reclaimer thread: every `begin_seq` retires the window to the
    /// pool thread, and the attach that follows races it for the stale column holding the prefix
    /// block (kept if the attach gets there first, re-mapped if the reclaimer did). Either way no
    /// VA is mapped twice or unmapped while unmapped, and every block is released exactly once.
    #[test]
    fn attach_keep_races_the_reclaimer_without_unmapping_a_live_block() {
        let ops = strict_ops();
        let mut p = uniform_pool(ops.clone());
        p.enable_block_recycling(16 * 64);
        p.enable_deferred_reclaim();
        let pr = prompt(17);
        p.ensure_rows(0, 24).unwrap();
        p.publish(0, &pr, 4, |_| Ok(())).unwrap();
        for _ in 0..200 {
            p.begin_seq(0);
            p.ensure_rows(0, 1).unwrap();
            assert_eq!(p.try_attach(0, &pr).unwrap().expect("hit").rows, 16);
            p.finish_attach(0);
            p.ensure_rows(0, 24).unwrap();
        }
        p.sync_reclaim();
        assert_eq!(ops.violations.load(Ordering::SeqCst), 0);
        assert_eq!(p.stats().blocks_stale, 0);
        assert_eq!(p.mapped_rows(0), 24);
        drop(p);
        assert_balanced(&ops);
    }

    /// A failed map mid-attach unwinds to an empty window. Unmapped are exactly the slots still
    /// mapped (the kept column and the stale column past the prefix included), never a VA the
    /// failed map never reached.
    #[test]
    fn a_failed_attach_unmaps_kept_and_stale_columns_exactly_once() {
        let ops = strict_ops();
        let mut p = uniform_pool(ops.clone());
        p.enable_block_recycling(16 * 64);
        let stalled = p.stall_reclaim();
        let pr = prompt(17);
        p.ensure_rows(0, 24).unwrap();
        p.publish(0, &pr, 4, |_| Ok(())).unwrap();
        p.begin_seq(0);
        p.ensure_rows(0, 1).unwrap();
        ops.fail_maps.store(2, Ordering::SeqCst); // the attach's second map fails; one landed
        assert!(p.try_attach(0, &pr).is_err());
        assert_eq!(ops.violations.load(Ordering::SeqCst), 0);
        assert_eq!(p.mapped_rows(0), 0);
        assert_eq!(p.stats().blocks_stale, 0);
        drop(stalled);
        drop(p);
        assert_balanced(&ops);
    }

    /// Leaving stale columns past the prefix to the reclaimer holds nothing the retired windows
    /// did not: with the reclaimer stalled through 50 grow-recycle-attach rounds on two slots the
    /// stale count never exceeds one retired window per slot, and one pass per slot clears it.
    #[test]
    fn deferred_stale_columns_stay_within_one_window_per_slot() {
        let ops = strict_ops();
        let mut p = uniform_pool(ops.clone());
        p.enable_block_recycling(16 * 64);
        let stalled = p.stall_reclaim();
        let pr = prompt(17);
        p.ensure_rows(0, 17).unwrap();
        p.publish(0, &pr, 4, |_| Ok(())).unwrap();
        let bound = 2 * 4 * 3; // slots x tracks x columns 1..bph
        for round in 0..50 {
            let seq = round % 2;
            p.ensure_rows(seq, 32).unwrap();
            p.begin_seq(seq);
            p.ensure_rows(seq, 1).unwrap();
            if let Some(hit) = p.try_attach(seq, &pr).unwrap() {
                assert_eq!(hit.rows, 16);
                p.finish_attach(seq);
            }
            assert!(
                p.stats().blocks_stale <= bound,
                "round {round}: {}",
                p.stats().blocks_stale
            );
        }
        for seq in 0..2 {
            reclaim_stale(&p.shared, seq);
        }
        assert_eq!(p.stats().blocks_stale, 0);
        drop(stalled);
        drop(p);
        assert_balanced(&ops);
    }

    /// Seq 0 with 3 private columns, columns 0 and 1 published, request released and its
    /// copy-out queued to a stalled reclaimer; returns the generation the job carries.
    fn released_with_shared_row_zero(p: &mut VmmKv, pr: &[u32]) -> u64 {
        p.enable_block_recycling(16 * 64);
        p.enable_release_retire();
        p.ensure_rows(0, 24).unwrap();
        p.publish(0, pr, 4, |_| Ok(())).unwrap();
        p.release_prefix(0);
        p.retire_released(0);
        assert!(p.shared.inner.lock().copying[0]);
        p.shared.generation[0].load(Ordering::Acquire)
    }

    fn spares(p: &VmmKv) -> u32 {
        p.shared.inner.lock().spares
    }

    /// Bounded [`VmmKv::sync_reclaim`], twice: the jobs queued so far, then the refill a
    /// copy-out queues behind them. True once both ran within `limit` each.
    fn reclaim_settled_within(p: &VmmKv, limit: std::time::Duration) -> bool {
        let Some(tx) = &p.premap_tx else { return true };
        (0..2).all(|_| {
            let (reply, done) = std::sync::mpsc::channel();
            tx.send(Job::Sync(reply)).is_ok() && done.recv_timeout(limit).is_ok()
        })
    }

    /// The copy-out gives the cache copies of the released slot's shared row 0 without a single
    /// unmap: the next occupant keeps row 0 in place, and another slot attaches the copies.
    #[test]
    fn release_retire_copies_shared_row_zero_so_admission_keeps_it() {
        let ops = strict_ops();
        let mut p = uniform_pool(ops.clone());
        let stalled = p.stall_reclaim();
        let pr = prompt(17);
        let generation = released_with_shared_row_zero(&mut p, &pr);
        copy_out(&p.shared, 0, generation);
        let st = p.stats();
        assert_eq!(st.blocks_copied_out, 4, "column 0 of every track");
        assert_eq!(ops.copies.load(Ordering::SeqCst), 4);
        assert_eq!(st.cache_blocks, 8);
        assert_eq!(
            ops.unmaps.load(Ordering::SeqCst),
            0,
            "copies stay mapped at their copy slot"
        );
        assert!(!p.shared.inner.lock().copying[0]);

        p.begin_seq(0);
        assert_eq!(
            ops.unmaps.load(Ordering::SeqCst),
            0,
            "row 0 kept, nothing unmapped inline"
        );
        assert_eq!(p.stats().blocks_kept, 4);
        assert_eq!(p.mapped_rows(0), 8);
        p.ensure_rows(1, 1).unwrap();
        assert_eq!(p.try_attach(1, &pr).unwrap().expect("hit").rows, 16);
        p.finish_attach(1);
        drop(stalled);
        drop(p);
        assert_balanced(&ops);
    }

    /// Steady state: the cache evicts a copied prefix, its copies become mapped spares, and the
    /// next copy-out lands in them with no create, map or unmap.
    #[test]
    fn release_retire_reuses_evicted_copies_without_driver_calls() {
        let ops = strict_ops();
        let mut p = uniform_pool(ops.clone());
        let stalled = p.stall_reclaim();
        let generation = released_with_shared_row_zero(&mut p, &prompt(17));
        copy_out(&p.shared, 0, generation);
        {
            let mut inner = p.shared.inner.lock();
            while evict_one(&p.shared, &mut inner, false) {}
        }
        assert_eq!(spares(&p), 4);
        assert_eq!(ops.unmaps.load(Ordering::SeqCst), 0);

        p.begin_seq(0);
        p.ensure_rows(0, 24).unwrap();
        let other: Vec<u32> = prompt(17).iter().map(|t| t + 1000).collect();
        p.publish(0, &other, 4, |_| Ok(())).unwrap();
        p.release_prefix(0);
        p.retire_released(0);
        let generation = p.shared.generation[0].load(Ordering::Acquire);
        let calls = |ops: &MockVmm| {
            [&ops.creates, &ops.maps, &ops.unmaps].map(|c| c.load(Ordering::SeqCst))
        };
        let before = calls(&ops);
        copy_out(&p.shared, 0, generation);
        assert_eq!(calls(&ops), before, "copy only");
        assert_eq!(ops.copies.load(Ordering::SeqCst), 8);
        assert_eq!(p.stats().blocks_copied_out, 8);
        assert_eq!(spares(&p), 0);
        drop(stalled);
        drop(p);
        assert_balanced(&ops);
    }

    /// The spare pool: mapped to its per-track target, drained by copy-outs with no refill in
    /// between (once empty, a copy-out maps its own targets), refilled back to the target.
    #[test]
    fn release_retire_spare_pool_exhausts_then_refills() {
        let ops = strict_ops();
        let mut p = uniform_pool(ops.clone());
        p.enable_block_recycling(16 * 64);
        let stalled = p.stall_reclaim();
        p.enable_release_retire();
        refill_spares(&p.shared);
        assert_eq!(spares(&p), 8, "SPARE_COLUMNS per track, 4 tracks");
        for round in 0..3u32 {
            p.begin_seq(0);
            p.ensure_rows(0, 24).unwrap();
            let pr: Vec<u32> = prompt(17).iter().map(|t| t + round * 1000).collect();
            p.publish(0, &pr, 4, |_| Ok(())).unwrap();
            p.release_prefix(0);
            p.retire_released(0);
            let maps = ops.maps.load(Ordering::SeqCst);
            copy_out(&p.shared, 0, p.shared.generation[0].load(Ordering::Acquire));
            let want = if round < 2 { 0 } else { 4 };
            assert_eq!(
                ops.maps.load(Ordering::SeqCst) - maps,
                want,
                "round {round}"
            );
        }
        assert_eq!(p.stats().blocks_copied_out, 12);
        assert_eq!(spares(&p), 0);
        refill_spares(&p.shared);
        assert_eq!(spares(&p), 8);
        assert_eq!(ops.violations.load(Ordering::SeqCst), 0);
        drop(stalled);
        drop(p);
        assert_balanced(&ops);
    }

    /// Admission arriving while its copy-out is still queued waits for the commit instead of
    /// swapping row 0 inline.
    #[test]
    fn release_retire_admission_waits_for_a_pending_copy_out() {
        let ops = strict_ops();
        let mut p = uniform_pool(ops.clone());
        let stalled = p.stall_reclaim();
        let generation = released_with_shared_row_zero(&mut p, &prompt(17));
        p.shared
            .admission_wait_us
            .store(10_000_000, Ordering::Relaxed);
        let shared = Arc::clone(&p.shared);
        let job = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(20));
            copy_out(&shared, 0, generation);
        });
        p.begin_seq(0);
        job.join().unwrap();
        assert_eq!(p.stats().blocks_copied_out, 4);
        assert_eq!(p.stats().blocks_kept, 4, "row 0 kept after the wait");
        assert_eq!(ops.unmaps.load(Ordering::SeqCst), 0);
        drop(stalled);
        drop(p);
        assert_balanced(&ops);
    }

    /// CPU model of C1 back-to-back at TP8: 8 pools x 78 tracks, spare pool mapped at enable, every
    /// pool thread live. ROCr's shape: vmem calls serialize on one process-wide lock (map, set_access,
    /// create, release 15 µs; unmap 120 µs), copies do not (30 µs per block). A 500 ms request, then
    /// a 25 ms finish-to-admission gap (35 ms measured). Every admission after a published occupant
    /// must find row 0 private on every rank: no rank ever swaps it inline.
    #[test]
    fn release_retire_c1_model_admission_never_meets_an_uncommitted_rank() {
        let ranks: Vec<(Arc<MockVmm>, VmmKv)> = (0..8)
            .map(|_| {
                let ops = Arc::new(MockVmm::default());
                for (lat, us) in ops.lat_us.iter().zip([15, 120, 30]) {
                    lat.store(us, Ordering::Relaxed);
                }
                let geo = VmmGeometry {
                    full_layers: (0..78).collect(),
                    kvh_full: 1,
                    hd_full: 4,
                    slide_layers: vec![],
                    kvh_slide: 1,
                    hd_slide: 4,
                    window: 0,
                    elem: 2,
                    elem_slide: 2,
                    max_ctx: 32,
                    batch: 2,
                };
                let tensors: Vec<(u32, u32)> = (0..78).map(|layer| (layer, 0)).collect();
                let mut p = VmmKv::new_tensors(ops.clone(), geo, 64, 0, &tensors).expect("pool");
                p.enable_block_recycling(4 * 78 * 64);
                p.enable_deferred_reclaim();
                p.enable_release_retire();
                (ops, p)
            })
            .collect();
        for (_, p) in &ranks {
            p.sync_reclaim();
            assert_eq!(spares(p), 2 * 78, "spare pool mapped at enable");
        }
        let mut worst = std::time::Duration::ZERO;
        for request in 0..8u32 {
            let pr: Vec<u32> = (0..17).map(|i| request * 1000 + i).collect();
            for (rank, (_, p)) in ranks.iter().enumerate() {
                let kept = p.stats().blocks_kept;
                let t = std::time::Instant::now();
                p.begin_seq(0);
                worst = worst.max(t.elapsed());
                if request > 0 {
                    assert_eq!(
                        p.stats().blocks_kept - kept,
                        78,
                        "request {request} rank {rank}: row 0 swapped inline"
                    );
                }
                p.ensure_rows(0, 24).unwrap();
            }
            for (_, p) in &ranks {
                p.publish(0, &pr, 4, |_| Ok(())).unwrap();
            }
            std::thread::sleep(std::time::Duration::from_millis(500));
            for (_, p) in &ranks {
                p.release_prefix(0);
                p.retire_released(0);
            }
            // The think time, then the reclaimer's turn: a loaded host can starve its thread
            // past 25 ms, which is scheduling, not the admission path under test.
            std::thread::sleep(std::time::Duration::from_millis(25));
            for (rank, (_, p)) in ranks.iter().enumerate() {
                assert!(
                    reclaim_settled_within(p, std::time::Duration::from_secs(5)),
                    "request {request} rank {rank}: reclaim not settled (5 s per round)"
                );
            }
        }
        println!("C1 model: worst begin_seq across ranks {worst:?}");
        for (ops, p) in ranks {
            p.sync_reclaim();
            assert_eq!(
                p.stats().blocks_copied_out,
                8 * 78,
                "every finish committed on every rank"
            );
            drop(p);
            assert_eq!(
                ops.releases.load(Ordering::SeqCst),
                ops.creates.load(Ordering::SeqCst)
            );
        }
    }

    /// A full cache (every publish evicts the previous prefix): the evicted copies park as spares,
    /// the next copy-out consumes them, so no request queues a spare drop and neither the copy-out
    /// nor the refill maps anything. Charging spares to the reuse pool cap (v3) queued a drop for
    /// every evicted copy.
    #[test]
    fn release_retire_full_cache_evictions_feed_the_next_copy_out_without_drops() {
        let ops = strict_ops();
        let geo = VmmGeometry {
            full_layers: vec![0, 1],
            kvh_full: 1,
            hd_full: 4,
            slide_layers: vec![],
            kvh_slide: 1,
            hd_slide: 4,
            window: 0,
            elem: 2,
            elem_slide: 2,
            max_ctx: 32,
            batch: 2,
        };
        // One prefix (2 blocks x 4 tracks + snapshot) fits; the next publish evicts it.
        let mut p = VmmKv::new(ops.clone(), geo, 64, 600).expect("pool");
        p.enable_block_recycling(16 * 64);
        let stalled = p.stall_reclaim();
        p.enable_release_retire();
        refill_spares(&p.shared);
        assert_eq!(spares(&p), 8);
        let drops = |rx: &std::sync::mpsc::Receiver<Job>| {
            rx.try_iter()
                .filter(|job| matches!(job, Job::DropSpare { .. }))
                .count()
        };
        drops(&stalled);
        for request in 0..6u32 {
            p.begin_seq(0);
            p.ensure_rows(0, 24).unwrap();
            let pr: Vec<u32> = prompt(17).iter().map(|t| t + request * 1000).collect();
            p.publish(0, &pr, 4, |_| Ok(())).unwrap();
            p.release_prefix(0);
            p.retire_released(0);
            let maps = ops.maps.load(Ordering::SeqCst);
            copy_out(&p.shared, 0, p.shared.generation[0].load(Ordering::Acquire));
            refill_spares(&p.shared);
            let (queued, mapped) = (drops(&stalled), ops.maps.load(Ordering::SeqCst) - maps);
            if request >= 1 {
                assert!(
                    p.stats().nodes_evicted > 0,
                    "request {request}: the cache must be full"
                );
                assert_eq!(queued, 0, "request {request}: spare drops queued");
                assert_eq!(mapped, 0, "request {request}: copy-out or refill mapped");
            }
        }
        assert_eq!(p.stats().blocks_copied_out, 6 * 4);
        assert_eq!(p.stats().spares_dropped, 0);
        drop(stalled);
        drop(p);
        assert_balanced(&ops);
    }

    /// The 4096 C1 cost of slotclear-t4-arms4-v4r on CPU: copied (8192-like) prefixes fill the cache, then
    /// snapshot-only (4096-like, below one block) publishes evict them. No copy-out runs to consume the
    /// returned copies, so once the one-column slack is used every evicted copied prefix queues one drop per
    /// track (78 per rank in production: 1638 drops per rank over that cell = 21 prefixes).
    #[test]
    fn release_retire_snapshot_only_publishes_drop_the_copies_they_evict() {
        let ops = strict_ops();
        let geo = VmmGeometry {
            full_layers: vec![0, 1],
            kvh_full: 1,
            hd_full: 4,
            slide_layers: vec![],
            kvh_slide: 1,
            hd_slide: 4,
            window: 0,
            elem: 2,
            elem_slide: 2,
            max_ctx: 32,
            batch: 2,
        };
        // Three copied prefixes (2 blocks x 4 tracks + snapshot, 516 B each) fit under 1600 B.
        let mut p = VmmKv::new(ops.clone(), geo, 64, 1600).expect("pool");
        p.enable_block_recycling(16 * 64);
        let stalled = p.stall_reclaim();
        p.enable_release_retire();
        refill_spares(&p.shared);
        let drops = |rx: &std::sync::mpsc::Receiver<Job>| {
            rx.try_iter()
                .filter(|job| matches!(job, Job::DropSpare { .. }))
                .count()
        };
        for request in 0..3u32 {
            p.begin_seq(0);
            p.ensure_rows(0, 24).unwrap();
            let pr: Vec<u32> = prompt(17).iter().map(|t| t + request * 1000).collect();
            p.publish(0, &pr, 4, |_| Ok(())).unwrap();
            p.release_prefix(0);
            p.retire_released(0);
            copy_out(&p.shared, 0, p.shared.generation[0].load(Ordering::Acquire));
            refill_spares(&p.shared);
        }
        assert_eq!(p.stats().blocks_copied_out, 12);
        assert_eq!(spares(&p), 8);
        drops(&stalled);
        let mut per_publish = Vec::new();
        for request in 0..3u32 {
            p.begin_seq(1);
            p.ensure_rows(1, 8).unwrap();
            let tokens: Vec<u32> = (0..8).map(|i| 50_000 + request * 100 + i).collect();
            p.publish_at(1, &tokens, 7, 520, |_| Ok(())).unwrap();
            p.release_prefix(1);
            p.retire_released(1);
            copy_out(&p.shared, 1, p.shared.generation[1].load(Ordering::Acquire));
            per_publish.push(drops(&stalled));
        }
        assert_eq!(
            p.stats().blocks_copied_out,
            12,
            "snapshot-only publishes copy nothing"
        );
        assert_eq!(
            per_publish,
            vec![0, 4, 4],
            "slack column first, then one drop per track per evicted prefix"
        );
        drop(stalled);
        drop(p);
        assert_balanced(&ops);
    }

    /// A publish flush holds an engine section: a spare drop already queued does not unmap until it ends.
    #[test]
    fn release_retire_spare_drop_waits_for_the_publish_section() {
        let ops = strict_ops();
        let mut p = uniform_pool(ops.clone());
        let stalled = p.stall_reclaim();
        let generation = released_with_shared_row_zero(&mut p, &prompt(17));
        refill_spares(&p.shared);
        copy_out(&p.shared, 0, generation);
        {
            let mut inner = p.shared.inner.lock();
            while evict_one(&p.shared, &mut inner, false) {}
        }
        assert_eq!(spares(&p), 8);
        // Pool cap to zero: the spare cap falls to one per track (4), so every drop proceeds.
        p.shared.pool_cap.store(0, Ordering::Relaxed);
        let (track, slot) = {
            let inner = p.shared.inner.lock();
            (0..inner.tracks.len())
                .find_map(|t| {
                    let slots = inner.tracks[t].copy.first()?;
                    let i = slots
                        .1
                        .iter()
                        .position(|s| matches!(s, CopySlot::Spare(_)))?;
                    Some((t, i as u32))
                })
                .expect("a spare")
        };
        let unmaps = ops.unmaps.load(Ordering::SeqCst);
        let section = EngineSection::enter();
        let shared = Arc::clone(&p.shared);
        let job = std::thread::spawn(move || drop_spare(&shared, track, slot));
        std::thread::sleep(std::time::Duration::from_millis(30));
        assert_eq!(
            ops.unmaps.load(Ordering::SeqCst),
            unmaps,
            "drop unmapped inside the section"
        );
        drop(section);
        job.join().unwrap();
        assert_eq!(ops.unmaps.load(Ordering::SeqCst), unmaps + 1);
        assert_eq!(p.stats().spares_dropped, 1);
        drop(stalled);
        drop(p);
        assert_balanced(&ops);
    }

    /// Copies run with the pool lock released, so publish / ensure_rows / map-ahead never wait on
    /// them; a `begin_seq` racing a chunk in flight waits it out before its inline swap unmaps the
    /// source, and the job's next chunk and its commit see the new generation.
    #[test]
    fn release_retire_copies_off_the_pool_lock_and_admission_waits_out_the_chunk() {
        let ops = strict_ops();
        let mut p = uniform_pool(ops.clone());
        let stalled = p.stall_reclaim();
        let generation = released_with_shared_row_zero(&mut p, &prompt(17));
        p.shared.admission_wait_us.store(0, Ordering::Relaxed);
        let (entered_tx, entered_rx) = std::sync::mpsc::channel();
        let (shared, mock) = (Arc::clone(&p.shared), Arc::clone(&ops));
        *ops.copy_hook.lock().unwrap() = Some(Box::new(move |src| {
            entered_tx.send(shared.inner.try_lock().is_some()).unwrap();
            std::thread::sleep(std::time::Duration::from_millis(50));
            assert!(
                mock.mapped.lock().unwrap().contains(&src),
                "copy source unmapped mid-copy"
            );
        }));
        let shared = Arc::clone(&p.shared);
        let job = std::thread::spawn(move || copy_out(&shared, 0, generation));
        assert!(entered_rx.recv().unwrap(), "pool lock held during the copy");
        p.begin_seq(0);
        job.join().expect("copy source stayed mapped");
        assert_eq!(p.stats().blocks_copied_out, 0, "the new generation won");
        assert_eq!(
            ops.unmaps.load(Ordering::SeqCst),
            4,
            "shared row 0 swapped inline after the chunk"
        );
        assert_eq!(spares(&p), 4);
        assert!(!p.shared.inner.lock().copy_reading[0]);
        drop(stalled);
        drop(p);
        assert_balanced(&ops);
    }

    /// Re-admitted before the job runs: `begin_seq` swaps the shared row 0 inline as without the
    /// knob, and the job, carrying the old generation, does nothing.
    #[test]
    fn release_retire_job_is_a_no_op_once_the_slot_is_readmitted() {
        let ops = strict_ops();
        let mut p = uniform_pool(ops.clone());
        let stalled = p.stall_reclaim();
        let pr = prompt(17);
        let generation = released_with_shared_row_zero(&mut p, &pr);
        p.begin_seq(0);
        assert_eq!(
            ops.unmaps.load(Ordering::SeqCst),
            4,
            "shared row 0 unmapped inline"
        );
        p.ensure_rows(0, 1).unwrap();
        let calls = (
            ops.maps.load(Ordering::SeqCst),
            ops.unmaps.load(Ordering::SeqCst),
        );
        copy_out(&p.shared, 0, generation);
        assert_eq!(
            (
                ops.maps.load(Ordering::SeqCst),
                ops.unmaps.load(Ordering::SeqCst)
            ),
            calls
        );
        assert_eq!(ops.copies.load(Ordering::SeqCst), 0);
        assert_eq!(p.stats().blocks_copied_out, 0);
        assert!(!p.shared.inner.lock().copying[0]);
        drop(stalled);
        drop(p);
        assert_balanced(&ops);
    }

    /// A new occupant beginning between the job's maps and its copy: the copy re-checks the
    /// generation under the pool lock, copies and commits nothing, and keeps its targets as spares.
    #[test]
    fn release_retire_discards_the_copy_when_a_new_occupant_begins_mid_job() {
        let ops = strict_ops();
        let mut p = uniform_pool(ops.clone());
        let stalled = p.stall_reclaim();
        let pr = prompt(17);
        let generation = released_with_shared_row_zero(&mut p, &pr);
        let shared = Arc::clone(&p.shared);
        *ops.map_hook.lock().unwrap() = Some(Box::new(move || {
            shared.generation[0].fetch_add(1, Ordering::Release);
        }));
        copy_out(&p.shared, 0, generation);
        let st = p.stats();
        assert_eq!(ops.copies.load(Ordering::SeqCst), 0);
        assert_eq!(st.blocks_copied_out, 0);
        assert_eq!(st.cache_blocks, 8);
        assert_eq!(
            spares(&p),
            4,
            "the unused copy targets stay mapped as spares"
        );
        assert_eq!(ops.unmaps.load(Ordering::SeqCst), 0);
        p.begin_seq(0);
        assert_eq!(
            ops.unmaps.load(Ordering::SeqCst),
            4,
            "shared row 0 inline, as without the knob"
        );
        drop(stalled);
        drop(p);
        assert_balanced(&ops);
    }

    /// Another slot attached the prefix before the job ran: row 0 is mapped by two windows, so it
    /// is not the released slot's to take, and admission swaps it inline as before.
    #[test]
    fn release_retire_skips_row_zero_another_attached_slot_still_maps() {
        let ops = strict_ops();
        let mut p = uniform_pool(ops.clone());
        let stalled = p.stall_reclaim();
        let pr = prompt(17);
        p.enable_block_recycling(16 * 64);
        p.enable_release_retire();
        p.ensure_rows(0, 24).unwrap();
        p.publish(0, &pr, 4, |_| Ok(())).unwrap();
        p.ensure_rows(1, 1).unwrap();
        assert_eq!(p.try_attach(1, &pr).unwrap().expect("hit").rows, 16);
        p.finish_attach(1);
        p.release_prefix(0);
        p.retire_released(0);
        let generation = p.shared.generation[0].load(Ordering::Acquire);
        copy_out(&p.shared, 0, generation);
        assert_eq!(ops.copies.load(Ordering::SeqCst), 0);
        assert_eq!(p.stats().blocks_copied_out, 0);
        let unmaps = ops.unmaps.load(Ordering::SeqCst);
        p.begin_seq(0);
        assert_eq!(ops.unmaps.load(Ordering::SeqCst), unmaps + 4);
        drop(stalled);
        drop(p);
        assert_balanced(&ops);
    }

    /// Turn 2 in turn 1's slot after a copy-out: the attach maps the copies over the kept private
    /// row 0 and still keeps the stale column that is the published block itself.
    #[test]
    fn release_retire_then_same_slot_attach_remaps_only_row_zero() {
        let ops = strict_ops();
        let mut p = uniform_pool(ops.clone());
        let stalled = p.stall_reclaim();
        let pr = prompt(17);
        let generation = released_with_shared_row_zero(&mut p, &pr);
        copy_out(&p.shared, 0, generation);
        p.begin_seq(0);
        let (maps, unmaps) = (
            ops.maps.load(Ordering::SeqCst),
            ops.unmaps.load(Ordering::SeqCst),
        );
        assert_eq!(p.try_attach(0, &pr).unwrap().expect("hit").rows, 16);
        assert_eq!(
            ops.unmaps.load(Ordering::SeqCst) - unmaps,
            4,
            "the private row 0"
        );
        assert_eq!(ops.maps.load(Ordering::SeqCst) - maps, 4, "the copies");
        assert_eq!(p.stats().blocks_attach_kept, 4, "column 1 kept in place");
        p.finish_attach(0);
        reclaim_stale(&p.shared, 0);
        assert_eq!(p.stats().blocks_stale, 0);
        drop(stalled);
        drop(p);
        assert_balanced(&ops);
    }

    /// Eviction before the commit (the prefix is gone, nothing commits, the released slot's row 0
    /// became private through the eviction itself) and pressure eviction after it (the copies
    /// are the cache's only references and park in the pool).
    #[test]
    fn release_retire_survives_eviction_during_and_after_the_copy() {
        let ops = strict_ops();
        let mut p = uniform_pool(ops.clone());
        let stalled = p.stall_reclaim();
        let pr = prompt(17);
        let generation = released_with_shared_row_zero(&mut p, &pr);
        let shared = Arc::clone(&p.shared);
        *ops.map_hook.lock().unwrap() = Some(Box::new(move || {
            let mut inner = shared.inner.lock();
            while evict_one(&shared, &mut inner, false) {}
        }));
        copy_out(&p.shared, 0, generation);
        let st = p.stats();
        assert_eq!(st.blocks_copied_out, 0);
        assert_eq!(st.cache_blocks, 0);
        assert_eq!(spares(&p), 4);
        let unmaps = ops.unmaps.load(Ordering::SeqCst);
        p.begin_seq(0);
        assert_eq!(
            ops.unmaps.load(Ordering::SeqCst),
            unmaps,
            "row 0 private after the eviction"
        );
        drop(stalled);
        drop(p);
        assert_balanced(&ops);

        let ops = strict_ops();
        let mut p = uniform_pool(ops.clone());
        let stalled = p.stall_reclaim();
        let generation = released_with_shared_row_zero(&mut p, &pr);
        copy_out(&p.shared, 0, generation);
        assert_eq!(p.stats().blocks_copied_out, 4);
        *ops.free_bytes.lock().unwrap() = Some(0);
        p.enable_pressure_eviction(1);
        p.begin_seq(0);
        let st = p.stats();
        assert_eq!(st.cache_blocks, 0);
        assert!(st.nodes_evicted >= 2);
        assert_eq!(st.blocks_kept, 4, "row 0 still the slot's own");
        assert_eq!(spares(&p), 4, "the evicted copies stay mapped as spares");
        drop(stalled);
        drop(p);
        assert_balanced(&ops);
    }

    /// The copy-out against a live reclaimer thread, racing admission, attach, regrowth and spare
    /// trimming on two slots (a 4-block pool cap forces `DropSpare`): no VA mapped twice or
    /// unmapped while unmapped, every block released exactly once.
    #[test]
    fn release_retire_races_admission_attach_and_the_reclaimer() {
        let ops = strict_ops();
        let mut p = uniform_pool(ops.clone());
        p.enable_block_recycling(4 * 64);
        p.enable_deferred_reclaim();
        p.enable_release_retire();
        let pr = prompt(17);
        p.ensure_rows(0, 24).unwrap();
        p.publish(0, &pr, 4, |_| Ok(())).unwrap();
        for round in 0..400 {
            let seq = round % 2;
            p.release_prefix(seq);
            p.retire_released(seq);
            if round % 3 == 0 {
                p.sync_reclaim();
            }
            p.begin_seq(seq);
            p.ensure_rows(seq, 1).unwrap();
            if let Some(hit) = p.try_attach(seq, &pr).unwrap() {
                assert_eq!(hit.rows, 16);
                p.finish_attach(seq);
            }
            p.ensure_rows(seq, 24).unwrap();
        }
        p.sync_reclaim();
        assert_eq!(ops.violations.load(Ordering::SeqCst), 0);
        drop(p);
        assert_balanced(&ops);
    }

    #[test]
    fn hash_blocks_is_chained_and_positional() {
        let a = hash_blocks(&prompt(32), 8);
        assert_eq!(a.len(), 4);
        // Same block content at a different position must hash differently
        // (chained), so the radix can never alias positions.
        let mut two = prompt(8);
        two.extend(prompt(8));
        let b = hash_blocks(&two, 8);
        assert_eq!(b[0], a[0]);
        assert_ne!(b[1], a[1]);
    }

    #[test]
    fn test_vmm_slab_hibernate_awaken_preserves_va() {
        let ops = Arc::new(MockVmm::default());
        let slab_bytes = 1024 * 1024;
        let slab = VmmSlab::new(ops.clone(), slab_bytes, 256 * 1024).expect("slab creation");
        let initial_va = slab.base();
        assert_ne!(initial_va, 0);
        assert!(!slab.is_hibernated());
        slab.wait_mapped(slab_bytes).expect("wait mapped");

        let freed = slab.hibernate().expect("hibernate");
        assert!(freed >= slab_bytes);
        assert!(slab.is_hibernated());
        assert_eq!(
            slab.base(),
            initial_va,
            "VA reservation must not change during hibernation"
        );

        slab.awaken(256 * 1024).expect("awaken");
        assert!(!slab.is_hibernated());
        assert_eq!(
            slab.base(),
            initial_va,
            "VA reservation must not change after awaken"
        );
        slab.wait_mapped(slab_bytes)
            .expect("wait mapped after awaken");
    }

    #[test]
    fn test_vmm_kv_evict_all_preserves_tracks() {
        let ops = Arc::new(MockVmm::default());
        let p = pool(ops.clone());
        p.ensure_rows(0, 16).expect("ensure rows");
        assert!(p.mapped_rows(0) >= 16);
        p.evict_all();
        assert_eq!(p.mapped_rows(0), 0);
        // After evict_all, tracks remain intact and new rows can be mapped at same tracks
        p.ensure_rows(0, 16).expect("ensure rows after evict_all");
        assert!(p.mapped_rows(0) >= 16);
    }
}

#[path = "vmm_policy.rs"]
mod policy;

#[cfg(test)]
#[path = "vmm_ring_tests.rs"]
mod ring_tests;

#[cfg(test)]
#[path = "vmm_sim_tests.rs"]
mod sim_tests;
