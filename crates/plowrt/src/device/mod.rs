//! §B Device backend — the cross-vendor portability boundary.
//!
//! Everything above this trait is fully portable; everything below is
//! vendor-specific. A real CPU reference backend ships in [`cpu`]; CUDA and HSA
//! are FFI backends ([`cuda`], [`hsa`]) behind the `cuda` / `hsa` features — the
//! runtime owns loading/launch/coordination, the compute kernels are external
//! prebuilt `cubin`/`hsaco` modules (design decision 3).

use std::sync::Arc;

use hwspec::Vendor;

use crate::Result;

pub mod cpu;
#[cfg(feature = "cuda")]
pub mod cuda;
#[cfg(target_os = "linux")]
pub mod host_region;
#[cfg(feature = "hsa")]
pub mod hsa;
pub(crate) mod kernarg_retirement;
#[cfg(feature = "neuron")]
pub mod neuron;
pub mod provenance;
pub(crate) mod retirement;

pub(crate) fn retirement_error(error: retirement::RetirementError) -> crate::RuntimeError {
    crate::RuntimeError::Rejected(format!("retirement admission: {error:?}"))
}
pub mod visibility;

#[derive(Clone, Copy, Debug)]
pub(crate) struct ImageCopy {
    pub(crate) host: u64,
    pub(crate) device: u64,
    pub(crate) bytes: u64,
    pub(crate) pitch: usize,
    pub(crate) rows: u32,
}

impl ImageCopy {
    pub(crate) fn linear((host, device, bytes): (u64, u64, u64)) -> Self {
        Self {
            host,
            device,
            bytes,
            pitch: 0,
            rows: 1,
        }
    }

    pub(crate) fn slices(self) -> Option<(usize, usize)> {
        let host = usize::try_from(self.bytes)
            .ok()?
            .checked_mul(self.rows as usize)?;
        let device = self.pitch.checked_mul(self.rows as usize)?;
        self.host.checked_add(host as u64)?;
        self.device.checked_add(device as u64)?;
        Some((host, device))
    }
}

pub(crate) fn image_copy_rects(spans: &[(u64, u64, u64)]) -> smallvec::SmallVec<[ImageCopy; 64]> {
    let mut copies = smallvec::SmallVec::new();
    let mut i = 0;
    while i < spans.len() {
        let mut copy = ImageCopy::linear(spans[i]);
        if copy.bytes > 0
            && copy.bytes <= u32::MAX as u64
            && (copy.host | copy.device | copy.bytes) % 4 == 0
        {
            if let Some(pitch) = spans
                .get(i + 1)
                .and_then(|next| next.1.checked_sub(copy.device))
                .filter(|&pitch| pitch >= copy.bytes && pitch % 4 == 0)
                .and_then(|pitch| usize::try_from(pitch).ok())
            {
                copy.pitch = pitch;
                while copy.rows < u32::MAX {
                    let Some(&(host, device, bytes)) = spans.get(i + copy.rows as usize) else {
                        break;
                    };
                    let row = u64::from(copy.rows);
                    if bytes != copy.bytes
                        || copy
                            .bytes
                            .checked_mul(row)
                            .and_then(|n| copy.host.checked_add(n))
                            != Some(host)
                        || (pitch as u64)
                            .checked_mul(row)
                            .and_then(|n| copy.device.checked_add(n))
                            != Some(device)
                    {
                        break;
                    }
                    let next = ImageCopy {
                        rows: copy.rows + 1,
                        ..copy
                    };
                    if next.slices().is_none() {
                        break;
                    }
                    copy = next;
                }
            }
        }
        i += copy.rows as usize;
        copies.push(copy);
    }
    copies
}

/// Bring up the best backend this host can actually offer.
///
/// One binary serves both CPU and GPU: the vendor drivers are `dlopen`ed, never
/// linked, so a GPU-capable build starts fine on a machine with no driver at
/// all. We try CUDA, then HSA (AMD), and fall back to the CPU reference backend —
/// which interprets the very same compiled programs, since every asset is
/// compiled for some GPU spec (there is no CPU target in [`hwspec`]). A missing
/// driver therefore costs acceleration, not availability.
/// Select a single backend (device 0 preferred). Legacy single-GPU path.
pub fn select(executors: u32) -> Arc<dyn Backend> {
    select_with(executors, true, 0)
}

/// [`select`], skipping CUDA when `cuda` is false (`--devices` named only AMD devices) and
/// probing HSA at agent `hsa` (the first AMD device named).
pub fn select_with(executors: u32, cuda: bool, hsa: u8) -> Arc<dyn Backend> {
    let _ = (cuda, hsa);
    #[cfg(feature = "cuda")]
    if cuda {
        tracing::debug!("probing CUDA backend (device 0)...");
        match cuda::CudaBackend::new(0) {
            Ok(b) => {
                tracing::info!(device = %b.device_name(), "CUDA backend selected");
                return Arc::new(b);
            }
            Err(e) => tracing::warn!(%e, "CUDA probe failed"),
        }
    }

    #[cfg(feature = "hsa")]
    {
        tracing::debug!(device = hsa, "probing HSA backend...");
        match hsa::HsaBackend::new(hsa) {
            Ok(b) => {
                tracing::info!(device = %b.device_name(), "HSA backend selected");
                return Arc::new(b);
            }
            Err(e) => tracing::warn!(%e, "HSA probe failed"),
        }
    }

    if cfg!(any(feature = "cuda", feature = "hsa")) {
        tracing::warn!("all GPU probes failed — selecting CPU reference backend");
    } else {
        tracing::info!("CPU backend selected");
    }
    Arc::new(cpu::CpuBackend::new(executors))
}

/// Enumerate ALL visible devices and return a backend per device, in ordinal
/// order.
///
/// Multi-GPU bring-up (`rank`, `n_gpu`) starts here:
/// [`crate::exec::tp::TpGroup::split_replicas`] carves this list into the
/// node's TP replicas, and a backend's position within its replica is its rank.
/// Falls back to a single CPU backend if no accelerators are found; that
/// fallback is a one-element vector, never a fake multi-device set, so
/// [`crate::exec::tp`] fails the bring-up loudly instead of pretending to shard.
///
/// The visible set comes from the vendor masks — `CUDA_VISIBLE_DEVICES` on
/// NVIDIA, `ROCR_VISIBLE_DEVICES` on AMD, both applied by the vendor runtime
/// before plowrt sees a device. `HIP_VISIBLE_DEVICES` is the exception that
/// needs help: plowrt dlopens ROCr directly and never loads the HIP runtime,
/// so [`hsa::HsaBackend::new`] applies it, and only when
/// `ROCR_VISIBLE_DEVICES` is unset. See [`visibility`].
pub fn select_all(executors_per_device: u32) -> Vec<Arc<dyn Backend>> {
    let mut backends: Vec<Arc<dyn Backend>> = Vec::new();

    #[cfg(feature = "cuda")]
    {
        // Ordinal 0 answers how many devices the driver made visible, so the
        // rest of the loop enumerates rather than probing until an open fails.
        // Probing hid two different outcomes behind one `break` — "that was the
        // last device" and "that device would not initialise" — and the second
        // silently produced a short TP group, which is the same failure the HSA
        // arm below already calls out.
        if let Ok(first) = cuda::CudaBackend::new(0) {
            let n = first.device_count().unwrap_or(1);
            backends.push(Arc::new(first));
            for dev in 1..n as u8 {
                match cuda::CudaBackend::new(dev) {
                    Ok(b) => backends.push(Arc::new(b)),
                    Err(e) => {
                        tracing::error!(%e, dev, n, "CUDA device enumerated but not usable");
                        break;
                    }
                }
            }
        }
    }

    #[cfg(feature = "hsa")]
    if backends.is_empty() {
        // Ordinal 0 answers how many agents there are, so the rest of the loop
        // enumerates rather than probing-until-error. Probing hid two failures
        // behind the same `break`: "that was the last device" and "device 3
        // could not be initialised", and the latter would have silently
        // produced a 3-rank group where 8 were asked for.
        match hsa::HsaBackend::new(0) {
            Ok(first) => {
                let n = first.gpu_count();
                backends.push(Arc::new(first));
                for dev in 1..n as u8 {
                    match hsa::HsaBackend::new(dev) {
                        Ok(b) => backends.push(Arc::new(b)),
                        Err(e) => {
                            tracing::error!(%e, dev, n, "HSA agent enumerated but not usable");
                            break;
                        }
                    }
                }
            }
            Err(e) => tracing::warn!(%e, "HSA probe failed"),
        }
    }

    if backends.is_empty() {
        backends.push(Arc::new(cpu::CpuBackend::new(executors_per_device)));
    }

    backends
}

/// A device named across vendors: `nv:<ordinal>` or `amd:<ordinal>`, the ordinal being the
/// vendor's own enumeration after its visibility mask.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DevId {
    pub vendor: Vendor,
    pub ordinal: u8,
}

/// The short vendor tag device names, labels and placement reports use.
pub fn vendor_tag(v: Vendor) -> &'static str {
    match v {
        Vendor::Nvidia => "nv",
        Vendor::Amd => "amd",
        Vendor::Apple => "apple",
        Vendor::Intel => "cpu",
        Vendor::Aws => "trn",
    }
}

impl std::fmt::Display for DevId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}:{}", vendor_tag(self.vendor), self.ordinal)
    }
}

impl std::str::FromStr for DevId {
    type Err = String;
    fn from_str(s: &str) -> std::result::Result<Self, String> {
        let (v, n) = s
            .split_once(':')
            .ok_or_else(|| format!("device {s:?}: expected nv:<n> or amd:<n>"))?;
        let vendor = match v {
            "nv" | "nvidia" | "cuda" => Vendor::Nvidia,
            "amd" | "hsa" => Vendor::Amd,
            _ => return Err(format!("device {s:?}: unknown vendor {v:?}")),
        };
        let ordinal = n
            .parse()
            .map_err(|_| format!("device {s:?}: bad ordinal {n:?}"))?;
        Ok(DevId { vendor, ordinal })
    }
}

/// A device-0 open error that means "this vendor has no device here" (no driver library, no
/// visible device), as opposed to a device that exists and fails.
#[allow(dead_code)]
fn driver_absent(e: &str) -> bool {
    [
        "cannot open shared object file",
        "CUDA_ERROR_NO_DEVICE",
        "no GPU agents",
        ">= 0 GPU agents",
        "selects no device",
    ]
    .iter()
    .any(|m| e.contains(m))
}

/// One device of the inventory, with its typed backend.
#[derive(Clone)]
pub enum DeviceHandle {
    #[cfg(feature = "cuda")]
    Cuda(Arc<cuda::CudaBackend>),
    #[cfg(feature = "hsa")]
    Hsa(Arc<hsa::HsaBackend>),
}

impl DeviceHandle {
    /// The device's name and the ISA key its engine selects code objects by.
    pub fn name_and_arch(&self) -> (String, String) {
        use crate::exec::device_api::EngineDevice as _;
        match *self {
            #[cfg(feature = "cuda")]
            DeviceHandle::Cuda(ref b) => (b.device_name().to_string(), b.arch()),
            #[cfg(feature = "hsa")]
            DeviceHandle::Hsa(ref b) => (b.device_name().to_string(), b.arch()),
        }
    }

    pub fn backend(&self) -> Arc<dyn Backend> {
        match *self {
            #[cfg(feature = "cuda")]
            DeviceHandle::Cuda(ref b) => Arc::clone(b) as Arc<dyn Backend>,
            #[cfg(feature = "hsa")]
            DeviceHandle::Hsa(ref b) => Arc::clone(b) as Arc<dyn Backend>,
        }
    }

    #[cfg(target_os = "linux")]
    pub fn staging(&self) -> Arc<dyn host_region::HostStaging> {
        match *self {
            #[cfg(feature = "cuda")]
            DeviceHandle::Cuda(ref b) => Arc::clone(b) as Arc<dyn host_region::HostStaging>,
            #[cfg(feature = "hsa")]
            DeviceHandle::Hsa(ref b) => Arc::clone(b) as Arc<dyn host_region::HostStaging>,
        }
    }
}

pub struct Device {
    pub id: DevId,
    pub handle: DeviceHandle,
}

/// Every visible GPU of every vendor driver this binary can load, CUDA devices first, each in
/// its vendor's ordinal order. Unlike [`select_all`], one vendor does not hide the other. A
/// device its driver enumerates but cannot open is an error, never a shorter list.
pub fn inventory() -> Result<Vec<Device>> {
    #[allow(unused_mut)]
    let mut out: Vec<Device> = Vec::new();
    #[cfg(feature = "cuda")]
    match cuda::CudaBackend::new(0) {
        Ok(first) => {
            let n = first.device_count()?;
            out.push(Device {
                id: DevId {
                    vendor: Vendor::Nvidia,
                    ordinal: 0,
                },
                handle: DeviceHandle::Cuda(Arc::new(first)),
            });
            for dev in 1..n.min(u8::MAX as u32) as u8 {
                match cuda::CudaBackend::new(dev) {
                    Ok(b) => out.push(Device {
                        id: DevId {
                            vendor: Vendor::Nvidia,
                            ordinal: dev,
                        },
                        handle: DeviceHandle::Cuda(Arc::new(b)),
                    }),
                    Err(e) => {
                        return Err(crate::RuntimeError::Device(format!(
                            "nv:{dev} of {n} enumerated but not usable: {e}"
                        )))
                    }
                }
            }
        }
        Err(e) if driver_absent(&e.to_string()) => tracing::info!(%e, "no CUDA devices"),
        Err(e) => {
            return Err(crate::RuntimeError::Device(format!(
                "nv:0 will not open: {e}"
            )))
        }
    }
    #[cfg(feature = "hsa")]
    match hsa::HsaBackend::new(0) {
        Ok(first) => {
            let n = first.gpu_count();
            out.push(Device {
                id: DevId {
                    vendor: Vendor::Amd,
                    ordinal: 0,
                },
                handle: DeviceHandle::Hsa(Arc::new(first)),
            });
            for dev in 1..n.min(u8::MAX as u32) as u8 {
                match hsa::HsaBackend::new(dev) {
                    Ok(b) => out.push(Device {
                        id: DevId {
                            vendor: Vendor::Amd,
                            ordinal: dev,
                        },
                        handle: DeviceHandle::Hsa(Arc::new(b)),
                    }),
                    Err(e) => {
                        return Err(crate::RuntimeError::Device(format!(
                            "amd:{dev} of {n} enumerated but not usable: {e}"
                        )))
                    }
                }
            }
        }
        Err(e) if driver_absent(&e.to_string()) => tracing::info!(%e, "no HSA devices"),
        Err(e) => {
            return Err(crate::RuntimeError::Device(format!(
                "amd:0 will not open: {e}"
            )))
        }
    }
    Ok(out)
}

/// Executor substrate class (the doc's `executor_class_t`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExecutorClass {
    /// NVIDIA SM (persistent CUDA kernel).
    SmNv,
    /// AMD CU (persistent HSA kernel).
    CuAmd,
    /// CPU thread executor.
    Cpu,
    /// DPU ARM core.
    DpuArm,
}

/// An executor's published capabilities — the scheduling inputs. Mirrors the
/// design doc's `executor_target`; scheduling decisions consume this, never the
/// class alone.
#[derive(Clone, Debug)]
pub struct ExecutorTarget {
    pub class: ExecutorClass,
    pub instance_id: u32,
    /// 32 (NV / RDNA / CPU) or 64 (CDNA).
    pub wave_width: u32,
    /// Worker warps/waves the interpreter can dispatch to per executor.
    pub worker_count: u32,
    /// Shared-memory / LDS budget in bytes.
    pub shmem_bytes: u32,
    /// Bitmask of supported opcode families (bit = `Opcode::family`).
    pub opcode_mask: u32,
}

/// Peer-mapped device memory — the substrate the inline cross-GPU collectives
/// ride on.
///
/// The point of this trait is a buffer that a kernel on *any* GPU may load,
/// store, and run a **system-scope atomic** on, so a collective is a gated
/// packet inside the resident megakernel rather than a launched RCCL kernel
/// with a host-stream sync. Re-measured on this node (gfx950 ×8, ROCm 7.2.4,
/// `runtime/tests/tp_p2p_bench`): a peer store sustains 58.6 GB/s and the
/// system-scope atomic handshake is ~0.06 µs one-way, against 13.95 µs for an
/// 8 KB SDMA copy. At ~96 all-reduces per decode token those 13.95 µs would be
/// 1.3 ms/token of pure sync — which is why [`copy_peer_blocking`] is labelled
/// bulk-only and is not the decode path.
///
/// Keep the peer-mapped footprint minimal (§7c): only reduction partials, their
/// result, and the cross-GPU counters cross the fabric. Weights, KV, and the
/// replicated residual stream stay in local HBM so each rank streams its shard
/// at the full local bandwidth that is the entire point of sharding.
///
/// [`copy_peer_blocking`]: PeerMemory::copy_peer_blocking
pub trait PeerMemory: Send + Sync {
    /// This device's ordinal within the visible set.
    ///
    /// NOT a TP rank: on a node running two TP4 replicas, replica 1's rank 0
    /// has ordinal 4. Everything that names a *device* (an allow-list entry, a
    /// copy destination) takes an ordinal; everything that indexes the
    /// peer-pointer table takes a rank.
    fn ordinal(&self) -> u8;

    /// How many GPUs this backend can map a peer buffer across. The TP degree
    /// may be smaller; it may never be larger.
    fn peer_agent_count(&self) -> u32;

    /// Allocate `bytes` of device memory on THIS device, mapped into exactly
    /// the devices named by `peers` (device ordinals; must include this one).
    ///
    /// Every peer sees the same virtual address, so one `u64` per rank is the
    /// whole peer-pointer table — no per-rank translation.
    ///
    /// The list is explicit rather than "all visible GPUs" because an 8-GPU
    /// node runs **two independent TP4 replicas**, and a replica's partials
    /// must not be addressable from the other's ranks. Mapping everything
    /// everywhere would still compute correct tokens — the wrong rank simply
    /// never reads the buffer — which is exactly why the isolation has to be
    /// enforced at the mapping and not left to convention.
    fn alloc_peer(&self, bytes: u64, peers: &[u8]) -> Result<DeviceMem>;

    /// Zero `bytes` of this device's memory at `dptr`, through the copy engine.
    ///
    /// Exists as its own entry point because it is the ONLY host work left on
    /// the per-token path (`XctrReset::Host`), so it must not pay the generic
    /// upload path's per-call page-pin and signal churn. Backends are expected
    /// to keep a preallocated zero source and reuse it.
    ///
    /// Even so this is a copy-engine submit + completion round-trip, whose floor
    /// is ~8–17 µs regardless of size — see [`PeerMemory::peer_host_writable`]
    /// for the 50× cheaper route where the platform allows it.
    fn zero_peer(&self, dptr: u64, bytes: u64) -> Result<()>;

    /// [`PeerMemory::zero_peer`] split in two so a TP group can start every rank's copy before
    /// waiting on any: submit, then [`PeerMemory::zero_peer_wait`] before the memory is used.
    fn zero_peer_submit(&self, dptr: u64, bytes: u64) -> Result<()> {
        self.zero_peer(dptr, bytes)
    }

    /// Wait for the last [`PeerMemory::zero_peer_submit`] on this device.
    fn zero_peer_wait(&self) -> Result<()> {
        Ok(())
    }

    /// Whether a peer allocation from this backend is also mapped into the HOST
    /// address space, so `dptr` can be dereferenced by the host directly.
    ///
    /// Measured on gfx950/ROCm 7.2.4: **true** (large BAR), and the difference
    /// is not marginal — zeroing a 12 KiB counter region costs **0.32 µs** as
    /// host stores against **16.8 µs** through [`PeerMemory::zero_peer`]'s copy
    /// engine, with the device reading back the host's bytes correctly.
    fn peer_host_writable(&self) -> bool {
        false
    }

    /// Blocking device→device copy from this device into `dst_ordinal`'s memory.
    ///
    /// BULK/PREFILL and test path ONLY. This is the copy-engine route, whose
    /// small-message floor is the submit+completion round-trip (13.95 µs
    /// measured at 8 KB), not the wire. The decode collective must be the
    /// in-kernel peer store gated by a system-scope atomic instead.
    fn copy_peer_blocking(&self, dst_ordinal: u8, dst: u64, src: u64, bytes: u64) -> Result<()>;
}

/// Frees one device allocation. Implemented by GPU backends; every **owned**
/// [`DeviceMem`] carries an `Arc` of it so Drop reaches the driver without a
/// backend reference (and the driver context provably outlives the handle —
/// the CUDA impl holds the primary-context retain alive through this `Arc`).
/// Infallible by design: Drop has no error channel, implementations log.
pub(crate) trait DeviceFree: Send + Sync {
    fn free(&self, base: u64, len: u64);
}

/// Opaque handle to a physical allocation on a device (one per address-map
/// segment; see [`crate::memory::AddressSpace`]). `base` is the device virtual
/// address slots rebase against — for the CPU backend, a real host pointer.
///
/// Ownership is fixed at construction, never inferred: handles from
/// [`Backend::alloc`] **own** their storage and free it on Drop; handles from
/// [`DeviceMem::view`] are borrowed sub-ranges of some owner's allocation and
/// never free. The owner must be kept alive for as long as any view's address
/// is used (views carry no lifetime — the holder pins the owner, e.g.
/// `GpuEngine` stores the counter block next to its two views).
pub struct DeviceMem {
    pub base: u64,
    pub len: u64,
    backing: Backing,
    provenance: Option<Arc<provenance::MemoryRegion>>,
}

enum Backing {
    /// CPU arena — host memory that *is* the "device" memory (freed when the
    /// last `Arc` drops).
    Cpu(Arc<cpu::CpuArena>),
    /// GPU allocation owned by this handle: freed exactly once on Drop.
    Owned { free: Arc<dyn DeviceFree> },
    /// Borrowed view into another allocation (e.g. an aliased sub-range):
    /// never freed here — the owner's Drop reclaims the storage.
    View,
}

impl DeviceMem {
    #[cfg(feature = "cuda")]
    pub(crate) fn owns_storage(&self) -> bool {
        !matches!(self.backing, Backing::View)
    }

    pub(crate) fn quarantine(&mut self) {
        // Unretired DMA may still address this allocation after its engine is dropped.
        std::mem::forget(std::mem::replace(&mut self.backing, Backing::View));
    }

    /// An owning device-allocation handle (GPU backends): `base` is the device
    /// virtual address returned by the driver allocator; `free` reclaims it on
    /// Drop.
    #[cfg_attr(not(any(feature = "cuda", feature = "hsa")), allow(dead_code))]
    pub(crate) fn owned(base: u64, len: u64, free: Arc<dyn DeviceFree>) -> DeviceMem {
        DeviceMem {
            base,
            len,
            backing: Backing::Owned { free },
            provenance: Some(Arc::new(provenance::MemoryRegion::owned(base, len))),
        }
    }

    /// A non-owning view of `[base, base+len)` inside some owner's allocation.
    /// Never freed; the caller keeps the owner alive for the view's lifetime.
    #[cfg_attr(not(any(feature = "cuda", feature = "hsa")), allow(dead_code))]
    pub(crate) fn view(base: u64, len: u64) -> DeviceMem {
        DeviceMem {
            base,
            len,
            backing: Backing::View,
            provenance: None,
        }
    }

    pub(crate) fn subview(&self, offset: u64, len: u64) -> Result<DeviceMem> {
        let base = self
            .base
            .checked_add(offset)
            .filter(|_| offset.checked_add(len).is_some_and(|end| end <= self.len))
            .filter(|base| base.checked_add(len).is_some())
            .ok_or_else(|| crate::RuntimeError::Rejected("device subview out of bounds".into()))?;
        Ok(DeviceMem {
            base,
            len,
            backing: Backing::View,
            provenance: self
                .provenance
                .as_ref()
                .filter(|p| p.matches_range(self.base, self.len))
                .and_then(|p| p.subrange(base, len))
                .map(Arc::new),
        })
    }

    pub(crate) fn mapped_view(
        base: u64,
        len: u64,
        provenance: Option<provenance::MemoryRegion>,
    ) -> DeviceMem {
        DeviceMem {
            base,
            len,
            backing: Backing::View,
            provenance: provenance.map(Arc::new),
        }
    }

    /// Quiescent allocator snapshot, not a GPU completion or execution lease.
    pub fn allocation_evidence(&self) -> Option<Vec<provenance::AllocationRange>> {
        self.provenance.as_ref()?.evidence(self.base, self.len)
    }

    pub fn allocation_disjoint(&self, other: &DeviceMem) -> Option<bool> {
        Some(provenance::ranges_disjoint(
            &self.allocation_evidence()?,
            &other.allocation_evidence()?,
        ))
    }

    pub(crate) fn bind_view_provenance(&mut self, region: provenance::MemoryRegion) {
        if matches!(self.backing, Backing::View) && region.matches_range(self.base, self.len) {
            self.provenance = Some(Arc::new(region));
        }
    }

    pub(crate) fn binding_region(
        &self,
        base: u64,
        bytes: u64,
    ) -> Result<Option<provenance::MemoryRegion>> {
        let reject = || crate::RuntimeError::Rejected("invalid or stale tensor binding".into());
        let offset = base.checked_sub(self.base).ok_or_else(reject)?;
        if !offset.checked_add(bytes).is_some_and(|end| end <= self.len)
            || base.checked_add(bytes).is_none()
        {
            return Err(reject());
        }
        let Some(region) = &self.provenance else {
            return Ok(None);
        };
        if !region.matches_range(self.base, self.len) || !region.is_live() {
            return Err(reject());
        }
        let bound = region.subrange(base, bytes).ok_or_else(reject)?;
        if !bound.is_live() {
            return Err(reject());
        }
        Ok(Some(bound))
    }

    /// Host-visible byte slice for CPU-backed memory; `None` for real-device
    /// memory (which must be reached via [`Backend::download`]).
    ///
    /// # Safety
    /// The returned slice aliases the entire arena; the caller must guarantee no
    /// concurrent writer (e.g. `upload` or an executing schedule) for the
    /// slice's lifetime — quiescent points only. For concurrent-safe access to a
    /// subrange, use [`Backend::download`] instead.
    pub unsafe fn as_host_slice(&self) -> Option<&[u8]> {
        match &self.backing {
            Backing::Cpu(a) => Some(a.as_slice()),
            Backing::Owned { .. } | Backing::View => None,
        }
    }
}

impl Drop for DeviceMem {
    fn drop(&mut self) {
        if !matches!(self.backing, Backing::View) {
            if let Some(p) = &self.provenance {
                p.invalidate_owner();
            }
        }
        // Only owners free; views alias an owner's storage (a naive
        // unconditional free here is the double-free the leak audit flagged),
        // and CPU arenas free through their own `Arc`.
        if let Backing::Owned { free } = &self.backing {
            free.free(self.base, self.len);
        }
    }
}

/// A loaded compute module (prebuilt `cubin`/`hsaco`, or the CPU interpreter's
/// op table). Opaque above the backend.
pub struct Module {
    #[allow(dead_code)]
    pub(crate) id: u64,
}

/// Persistent-kernel launch config: one block per executor, `workers` warps each.
#[derive(Clone, Copy, Debug)]
pub struct LaunchCfg {
    pub executors: u32,
    pub workers: u32,
}

/// The device abstraction. Object-safe (`Arc<dyn Backend>`) so the runtime holds
/// a heterogeneous set. Everything here is off the per-token hot path (alloc,
/// upload, launch happen at bringup / on pressure); the hot path talks to the
/// counter pool and queues directly.
pub trait Backend: Send + Sync {
    fn class(&self) -> ExecutorClass;

    /// Silicon vendor this backend drives, or `None` for the CPU reference
    /// backend. Used to report whether an asset — always compiled for some
    /// [`hwspec`] GPU — is running accelerated or interpreted.
    fn vendor(&self) -> Option<Vendor> {
        None
    }

    /// Identify this device as a [`hwspec::isa::HardwareFingerprint`].
    ///
    /// The runtime could not describe its own hardware: nothing under
    /// `crates/plowrt` built a fingerprint, so `tuning_path()` and `satisfies()`
    /// were compile-time-only, and the closest asset-vs-machine check
    /// (`main.rs`, `registry::lookup(manifest.gpu)`) matched at *vendor*
    /// granularity — an MI300X bundle passed it on a gfx950 box and failed later
    /// at the CU-count gate.
    ///
    /// `None` for a device the registry does not describe, or for the CPU
    /// reference backend, which serves any packet and identifies no silicon.
    fn fingerprint(&self) -> Option<hwspec::isa::HardwareFingerprint> {
        None
    }

    /// Publish each executor's capability descriptor.
    fn enumerate(&self) -> Vec<ExecutorTarget>;

    /// Allocate one physical arena of `bytes` on `device` (one per segment).
    fn alloc(&self, device: u8, bytes: u64) -> Result<DeviceMem>;

    /// Copy host bytes into device memory at `off` (H2D; startup/pressure).
    fn upload(&self, dst: &DeviceMem, off: u64, src: &[u8]) -> Result<()>;

    /// Copy device bytes out to host at `off` (D2H; e.g. logits fallback).
    fn download(&self, src: &DeviceMem, off: u64, dst: &mut [u8]) -> Result<()>;

    /// Load a prebuilt kernel module image.
    fn module_load(&self, image: &[u8]) -> Result<Module>;

    /// Launch the persistent kernel once (no-op / thread-spawn on CPU).
    fn launch_persistent(&self, module: &Module, cfg: LaunchCfg) -> Result<()>;

    /// Whether this device's DMA engines read **pageable** host memory
    /// (an mmap'd checkpoint included) coherently at full link speed, with no
    /// pinned staging and no fault-driven migration.
    ///
    /// This is the loaders' vendor-neutral gate for the direct upload path:
    /// `true` means an async H2D copy may take its source straight from the
    /// checkpoint mmap (measured on GH200: 332 GiB/s vs 13 GiB/s staged).
    /// `false` — the safe default — routes through the pinned staging
    /// pipeline, which is correct everywhere. CUDA answers from device
    /// attribute 100 (`PAGEABLE_MEMORY_ACCESS_USES_HOST_PAGE_TABLES`, ATS);
    /// an AMD backend should answer `true` only for hardware-coherent parts
    /// (MI300A-class APUs) once the equivalent path is measured there —
    /// discrete cards behind PCIe/XGMI stay staged.
    fn coherent_host_dma(&self) -> bool {
        false
    }

    /// The peer-memory facility, when this backend has one.
    ///
    /// Borrowed rather than `Arc`-returned so [`Backend`] stays object-safe: the
    /// runtime holds `Arc<dyn Backend>` and a multi-GPU group needs to ask each
    /// member "can you be a TP rank?" without downcasting to a vendor type. A
    /// `None` here is the honest answer for the CPU reference backend and for
    /// any GPU backend that has not grown peer mapping yet — [`crate::exec::tp`]
    /// refuses the bring-up rather than silently degrading to host staging.
    fn peer(&self) -> Option<&dyn PeerMemory> {
        None
    }

    /// Allocate the counter region: host-pinned **device-mapped** memory whose
    /// [`DeviceMem::base`] is host-usable and whose device pointer is handed to
    /// the kernel, so SM/CU atomics and host polls hit the same cells (see
    /// [`crate::exec::counters`]). GPU backends override this with
    /// `cuMemHostAlloc(DEVICEMAP)` / HSA fine-grained system memory; the default
    /// is plain host memory (correct for the CPU backend).
    fn alloc_counter_region(&self, count: usize) -> Result<DeviceMem> {
        let bytes = (count * crate::exec::counters::CELL_STRIDE) as u64;
        self.alloc(0, bytes)
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn dev_id_round_trips_and_refuses_junk() {
        let a: super::DevId = "amd:1".parse().unwrap();
        assert_eq!(a.to_string(), "amd:1");
        assert_eq!(
            "nvidia:0".parse::<super::DevId>().unwrap().to_string(),
            "nv:0"
        );
        assert!("gpu:0".parse::<super::DevId>().is_err());
        assert!("nv:x".parse::<super::DevId>().is_err());
        assert!("0".parse::<super::DevId>().is_err());
    }

    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// Records every free: `(count, last base)` — double-free shows as count 2.
    struct CountingFree {
        count: AtomicUsize,
        last_base: AtomicUsize,
    }

    impl DeviceFree for CountingFree {
        fn free(&self, base: u64, _len: u64) {
            self.count.fetch_add(1, Ordering::SeqCst);
            self.last_base.store(base as usize, Ordering::SeqCst);
        }
    }

    /// The audit's d_ctr/d_gq_cursor shape: one owned block, two views carved
    /// from it. Dropping the views must free nothing; dropping the owner must
    /// free exactly once, at the block base.
    #[test]
    fn owner_frees_once_views_never() {
        let f = Arc::new(CountingFree {
            count: AtomicUsize::new(0),
            last_base: AtomicUsize::new(0),
        });
        let owner = DeviceMem::owned(0x1000, 256, f.clone());
        let view_a = DeviceMem::view(0x1000, 64);
        let view_b = DeviceMem::view(0x1040, 192);
        assert!(unsafe { view_a.as_host_slice() }.is_none());

        drop(view_a);
        drop(view_b);
        assert_eq!(f.count.load(Ordering::SeqCst), 0, "views must not free");

        drop(owner);
        assert_eq!(
            f.count.load(Ordering::SeqCst),
            1,
            "owner frees exactly once"
        );
        assert_eq!(f.last_base.load(Ordering::SeqCst), 0x1000);
    }

    #[test]
    fn quarantined_allocation_keeps_storage_and_address_live() {
        let f = Arc::new(CountingFree {
            count: AtomicUsize::new(0),
            last_base: AtomicUsize::new(0),
        });
        let mut owner = DeviceMem::owned(0x1000, 256, f.clone());
        let evidence = owner.subview(0, 64).unwrap();
        owner.quarantine();
        assert_eq!(owner.base, 0x1000);
        assert_eq!(owner.len, 256);
        drop(owner);
        assert_eq!(f.count.load(Ordering::SeqCst), 0);
        assert!(evidence.allocation_evidence().is_some());
    }

    #[test]
    fn allocation_provenance_survives_subviews_not_owner_drop_or_address_reuse() {
        let f = Arc::new(CountingFree {
            count: AtomicUsize::new(0),
            last_base: AtomicUsize::new(0),
        });
        let owner = DeviceMem::owned(0x1000, 256, f.clone());
        let child = owner.subview(32, 64).unwrap();
        let grandchild = child.subview(16, 16).unwrap();
        let parent = owner.allocation_evidence().unwrap();
        let leaf = grandchild.allocation_evidence().unwrap();
        assert_eq!(parent[0].physical_id, leaf[0].physical_id);
        assert_eq!(leaf[0].physical_offset, 48);
        assert_eq!(owner.allocation_disjoint(&grandchild), Some(false));
        assert_eq!(
            owner
                .subview(0, 16)
                .unwrap()
                .allocation_disjoint(&grandchild),
            Some(true)
        );
        assert!(owner.subview(250, 7).is_err());
        assert!(owner.subview(u64::MAX, 1).is_err());
        assert!(DeviceMem::view(owner.base, owner.len)
            .allocation_evidence()
            .is_none());
        drop(owner);
        assert_eq!(f.count.load(Ordering::SeqCst), 1);
        assert!(child.allocation_evidence().is_none());
        assert!(grandchild.allocation_evidence().is_none());
        assert_eq!(child.allocation_disjoint(&grandchild), None);
        let next = DeviceMem::owned(0x1000, 256, f.clone());
        assert_ne!(
            next.allocation_evidence().unwrap()[0].physical_id,
            parent[0].physical_id
        );
        drop(child);
        drop(grandchild);
        assert_eq!(f.count.load(Ordering::SeqCst), 1);
        drop(next);
        assert_eq!(f.count.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn allocation_provenance_rejects_public_range_mutation() {
        let f = Arc::new(CountingFree {
            count: AtomicUsize::new(0),
            last_base: AtomicUsize::new(0),
        });
        let owner = DeviceMem::owned(0x1000, 256, f);
        let mut child = owner.subview(0, 128).unwrap();
        child.base += 16;
        assert!(child.allocation_evidence().is_none());
        assert!(child
            .subview(0, 16)
            .unwrap()
            .allocation_evidence()
            .is_none());
        let mut child = owner.subview(0, 128).unwrap();
        child.len = 64;
        assert!(child.allocation_evidence().is_none());
        assert!(child
            .subview(0, 16)
            .unwrap()
            .allocation_evidence()
            .is_none());
    }

    #[test]
    fn cpu_allocation_provenance_uses_allocator_identity() {
        eprintln!(
            "DeviceMem bytes: {} (base+len+Backing before provenance: {})",
            std::mem::size_of::<DeviceMem>(),
            16 + std::mem::size_of::<Backing>()
        );
        let be = cpu::CpuBackend::new(1);
        let owner = be.alloc(0, 64).unwrap();
        let view = owner.subview(16, 32).unwrap();
        assert_eq!(view.allocation_evidence().unwrap()[0].physical_offset, 16);
        drop(owner);
        assert!(view.allocation_evidence().is_none());
    }
}
