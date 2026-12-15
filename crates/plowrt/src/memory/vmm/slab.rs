use super::*;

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
pub(super) fn slab_keep_enabled() -> bool {
    crate::config::RuntimeConfig::get()
        .slab_keep_override()
        .unwrap_or_else(|| SLAB_KEEP_DEFAULT.load(Ordering::Relaxed))
}

pub(super) static SLAB_KEEP_DEFAULT: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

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

pub(super) struct SlabShared {
    m: Mutex<SlabState>,
    cv: parking_lot::Condvar,
}

#[derive(Default)]
pub(super) struct SlabState {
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
