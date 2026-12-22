//! CUDA driver-API backend (feature `cuda`).
//!
//! ## Static binary + no link-time GPU dependency
//!
//! The driver library is **`dlopen`ed at runtime** (via `libloading`), not
//! linked. So:
//! * the binary carries **no link-time `-lcuda`** — everything else can be
//!   statically linked (musl for a fully static CPU-only build; glibc when GPU
//!   features are on, since `dlopen` needs the dynamic loader), and
//! * NVIDIA and AMD backends **coexist in one process** — `libcuda`'s `cu*`
//!   symbols and `libhsa-runtime64`'s `hsa_*` symbols share no names, so a
//!   heterogeneous NV+AMD instance just `dlopen`s both.
//!
//! ## What runs through here
//!
//! The trait surface ([`Backend`]) covers alloc/upload/download/module-load —
//! the vendor-neutral seam. The persistent sm_120 interpreter additionally
//! needs the cooperative-launch path the standalone harnesses proved out
//! (`runtime/tests/gemma4_sm120_chat.cu`): `cuModuleLoadData` on a prebuilt
//! cubin, `cuOccupancyMaxActiveBlocksPerMultiprocessor` × SM count for the
//! grid, `cuLaunchCooperativeKernel` with the `PlowProgram` kernarg.
//! Those live on [`CudaBackend`]'s inherent methods, consumed by
//! `crate::exec::gpu`.
//!
//! ## Contexts are per-thread
//!
//! The CUDA driver binds a context to the calling OS thread. plowrt's callers
//! run on tokio blocking-pool threads (a different one each tick), so **every
//! public entry point re-binds the primary context** with `cuCtxSetCurrent` —
//! a few tens of nanoseconds, nothing against a multi-millisecond token step.

use std::ffi::{c_char, c_void};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;

use parking_lot::Mutex;
use rustc_hash::FxHashMap;

use crate::device::{Backend, DeviceMem, ExecutorClass, ExecutorTarget, LaunchCfg, Module};
use crate::{DeviceErrorInfo, Result, RuntimeError};

pub(crate) mod aot;
pub(crate) mod ipc;
pub(crate) mod lt;
pub use lt::library as cublaslt_library;
pub(crate) mod qwen_gdn;

// Driver ABI types (bindgen-equivalent, transcribed from cuda.h).
type CUresult = i32;
type CUdevice = i32;
type CUdeviceptr = u64;
type CUcontext = *mut c_void;
type CUmodule = *mut c_void;
type CUfunction = *mut c_void;
type CUstream = *mut c_void;

/// Device global an object exports when its kernels begin with `griddepcontrol.wait`.
pub const PDL_WAIT_MARKER: &str = "plow_pdl_wait_1";
type CUevent = *mut c_void;

#[repr(C)]
#[derive(Default)]
struct CUDA_MEMCPY3D {
    src_x_in_bytes: usize,
    src_y: usize,
    src_z: usize,
    src_lod: usize,
    src_memory_type: i32,
    src_host: *const c_void,
    src_device: CUdeviceptr,
    src_array: *mut c_void,
    reserved0: *mut c_void,
    src_pitch: usize,
    src_height: usize,
    dst_x_in_bytes: usize,
    dst_y: usize,
    dst_z: usize,
    dst_lod: usize,
    dst_memory_type: i32,
    dst_host: *mut c_void,
    dst_device: CUdeviceptr,
    dst_array: *mut c_void,
    reserved1: *mut c_void,
    dst_pitch: usize,
    dst_height: usize,
    width_in_bytes: usize,
    height: usize,
    depth: usize,
}

/// `CUDA_ERROR_NOT_READY` — the query result meaning "still running".
const ERROR_NOT_READY: CUresult = 600;

/// Does this `CUresult` permanently poison the context? These are the codes
/// the driver documents as leaving the context unusable (a trapped kernel, a
/// dead context, uncorrectable ECC) — after one, every further call on the
/// context fails and only process/context teardown recovers. Deliberately NOT
/// here: 2 `OUT_OF_MEMORY` and 701 `LAUNCH_OUT_OF_RESOURCES` (transient,
/// retryable) and 720 `COOPERATIVE_LAUNCH_TOO_LARGE` (a launch-shape
/// rejection, nothing ran).
fn is_cuda_fatal(rc: CUresult) -> bool {
    matches!(
        rc,
        4        // CUDA_ERROR_DEINITIALIZED — driver shutting down under us
        | 214    // CUDA_ERROR_ECC_UNCORRECTABLE
        | 700    // CUDA_ERROR_ILLEGAL_ADDRESS
        | 702    // CUDA_ERROR_LAUNCH_TIMEOUT
        | 709    // CUDA_ERROR_CONTEXT_IS_DESTROYED
        | 710    // CUDA_ERROR_ASSERT — device-side assert fired
        | 714    // CUDA_ERROR_HARDWARE_STACK_ERROR
        | 715    // CUDA_ERROR_ILLEGAL_INSTRUCTION
        | 716    // CUDA_ERROR_MISALIGNED_ADDRESS
        | 717    // CUDA_ERROR_INVALID_ADDRESS_SPACE
        | 718    // CUDA_ERROR_INVALID_PC
        | 719 // CUDA_ERROR_LAUNCH_FAILED
    )
}
/// `CU_STREAM_NON_BLOCKING`: the engine stream never implicitly synchronizes
/// with the legacy default stream (module loads, weight uploads) — every
/// cross-stream ordering the engine needs is a host-side stream synchronize.
const STREAM_NON_BLOCKING: u32 = 1;
/// `CU_EVENT_DEFAULT` (timing-capable) / `CU_EVENT_DISABLE_TIMING` (sync-only,
/// the cheaper record path).
const EVENT_DEFAULT: u32 = 0;
const EVENT_DISABLE_TIMING: u32 = 2;
/// `CU_CTX_SCHED_SPIN` / `CU_CTX_SCHED_MASK`. Measured on H100 serving: a blocking-sync
/// context adds 65-130 us to every same-step wait, and sleeping even only on pipelined decode
/// waits (newer step queued) raised TPOT p99 under load; yield matches spin's latency while
/// still burning the core. Spin is the default `SCHED_AUTO` choice on a many-core host; it is
/// set explicitly so a host with fewer CPUs than contexts does not fall back to yield.
const CTX_SCHED_SPIN: u32 = 1;
const CTX_SCHED_MASK: u32 = 7;

// CUdevice_attribute values used here (cuda.h).
const ATTR_WARP_SIZE: i32 = 10;
const ATTR_MULTIPROCESSOR_COUNT: i32 = 16;
const ATTR_COMPUTE_CAPABILITY_MAJOR: i32 = 75;
const ATTR_COMPUTE_CAPABILITY_MINOR: i32 = 76;
const ATTR_COOPERATIVE_LAUNCH: i32 = 95;
const ATTR_PCI_BUS_ID: i32 = 33;
const ATTR_PCI_DEVICE_ID: i32 = 34;
const ATTR_PCI_DOMAIN_ID: i32 = 50;
const ATTR_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN: i32 = 97;
/// `CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS_USES_HOST_PAGE_TABLES`: 1 only
/// on hardware-coherent platforms (Grace-Hopper ATS), where the DMA engines
/// read pageable host memory — an mmap'd checkpoint included — at full link
/// speed with no staging. Deliberately NOT the weaker attribute 88
/// (`PAGEABLE_MEMORY_ACCESS`), which HMM also sets on PCIe boxes where the
/// same copy degrades to fault-driven migration.
const ATTR_PAGEABLE_USES_HOST_PAGE_TABLES: i32 = 100;
// CUfunction_attribute.
pub(crate) const FUNC_ATTR_MAX_THREADS_PER_BLOCK: i32 = 0;
pub(crate) const FUNC_ATTR_SHARED_SIZE_BYTES: i32 = 1;
pub(crate) const FUNC_ATTR_MAX_DYNAMIC_SHARED_SIZE_BYTES: i32 = 8;
pub(crate) const FUNC_ATTR_PREFERRED_SHARED_MEMORY_CARVEOUT: i32 = 9;
/// `plow_small_copy` (shares the block store's embedded PTX).
const SMALL_COPY_PTX: &str = include_str!("../../../../runtime/nvidia/kv_segcopy.ptx");
/// Largest engine copy `plow_small_copy` takes instead of a cuMemcpy.
const SMALL_COPY_MAX: usize = 16 << 10;
// cuMemHostAlloc flags.
const MEMHOSTALLOC_PORTABLE: u32 = 1;
// cuMemHostRegister flags.
const MEMHOSTREGISTER_PORTABLE: u32 = 1;
const MEMHOSTREGISTER_DEVICEMAP: u32 = 2;
// VMM enums (cuda.h): allocation type / location / access flags / granularity.
const MEM_ALLOCATION_TYPE_PINNED: i32 = 1;
const MEM_LOCATION_TYPE_DEVICE: i32 = 1;
const MEM_ACCESS_FLAGS_PROT_READWRITE: i32 = 3;
const MEM_ALLOC_GRANULARITY_RECOMMENDED: i32 = 1;

/// `CUmemLocation` (cuda.h) — `{ CUmemLocationType type; int id; }`.
#[repr(C)]
#[derive(Clone, Copy)]
struct CUmemLocation {
    type_: i32,
    id: i32,
}

/// `CUmemAllocationProp` (cuda.h). The allocFlags tail is
/// `{ u8 compressionType; u8 gpuDirectRDMACapable; u16 usage; u8 reserved[4] }`
/// — transcribed as raw bytes (all zero here).
#[repr(C)]
struct CUmemAllocationProp {
    type_: i32,
    requested_handle_types: i32,
    location: CUmemLocation,
    win32_handle_meta_data: *mut c_void,
    alloc_flags: [u8; 8],
}

/// `CUlaunchAttribute` (cuda.h): id, 4 pad bytes, a 64-byte value union.
#[repr(C)]
struct CUlaunchAttribute {
    id: i32,
    pad: [u8; 4],
    value: [u8; 64],
}

/// `CUlaunchConfig` (cuda.h).
#[repr(C)]
struct CUlaunchConfig {
    grid: [u32; 3],
    block: [u32; 3],
    shared_mem_bytes: u32,
    stream: CUstream,
    attrs: *mut CUlaunchAttribute,
    num_attrs: u32,
}

/// `CUmemAccessDesc` (cuda.h) — `{ CUmemLocation location; CUmemAccess_flags flags; }`.
#[repr(C)]
struct CUmemAccessDesc {
    location: CUmemLocation,
    flags: i32,
}

macro_rules! driver_api {
    ($( $name:ident : fn( $($arg:ty),* ) -> CUresult ),+ $(,)?) => {
        /// The resolved driver entry points. Raw fn pointers copied out of the
        /// mapped library once at `open()`; `_lib` keeps the mapping alive.
        #[allow(non_snake_case)]
        struct Api {
            _lib: libloading::Library,
            $( $name: unsafe extern "C" fn($($arg),*) -> CUresult, )+
        }

        impl Api {
            #[allow(non_snake_case)]
            fn resolve(lib: libloading::Library) -> Result<Api> {
                $(
                    let $name = *unsafe {
                        lib.get::<unsafe extern "C" fn($($arg),*) -> CUresult>(
                            concat!(stringify!($name), "\0").as_bytes(),
                        )
                    }
                    .map_err(|e| RuntimeError::Device(format!(
                        "resolve {}: {e}", stringify!($name)
                    )))?;
                )+
                Ok(Api { _lib: lib, $( $name, )+ })
            }
        }
    };
}

driver_api! {
    cuInit: fn(u32) -> CUresult,
    cuDriverGetVersion: fn(*mut i32) -> CUresult,
    cuGetErrorName: fn(CUresult, *mut *const c_char) -> CUresult,
    cuDeviceGet: fn(*mut CUdevice, i32) -> CUresult,
    cuDeviceGetCount: fn(*mut i32) -> CUresult,
    cuDeviceGetName: fn(*mut c_char, i32, CUdevice) -> CUresult,
    cuDeviceGetAttribute: fn(*mut i32, i32, CUdevice) -> CUresult,
    cuDevicePrimaryCtxRetain: fn(*mut CUcontext, CUdevice) -> CUresult,
    cuDevicePrimaryCtxRelease_v2: fn(CUdevice) -> CUresult,
    cuDevicePrimaryCtxGetState: fn(CUdevice, *mut u32, *mut i32) -> CUresult,
    cuDevicePrimaryCtxSetFlags_v2: fn(CUdevice, u32) -> CUresult,
    cuCtxSetCurrent: fn(CUcontext) -> CUresult,
    cuCtxSynchronize: fn() -> CUresult,
    cuModuleLoadData: fn(*mut CUmodule, *const c_void) -> CUresult,
    cuModuleUnload: fn(CUmodule) -> CUresult,
    cuModuleGetFunction: fn(*mut CUfunction, CUmodule, *const c_char) -> CUresult,
    cuModuleGetGlobal_v2: fn(*mut CUdeviceptr, *mut usize, CUmodule, *const c_char) -> CUresult,
    cuFuncSetAttribute: fn(CUfunction, i32, i32) -> CUresult,
    cuFuncGetAttribute: fn(*mut i32, i32, CUfunction) -> CUresult,
    cuOccupancyMaxActiveBlocksPerMultiprocessor:
        fn(*mut i32, CUfunction, i32, usize) -> CUresult,
    cuMemAlloc_v2: fn(*mut CUdeviceptr, usize) -> CUresult,
    cuMemFree_v2: fn(CUdeviceptr) -> CUresult,
    cuMemGetInfo_v2: fn(*mut usize, *mut usize) -> CUresult,
    cuMemcpyHtoD_v2: fn(CUdeviceptr, *const c_void, usize) -> CUresult,
    cuMemcpyDtoH_v2: fn(*mut c_void, CUdeviceptr, usize) -> CUresult,
    cuMemsetD8_v2: fn(CUdeviceptr, u8, usize) -> CUresult,
    cuMemHostAlloc: fn(*mut *mut c_void, usize, u32) -> CUresult,
    cuMemFreeHost: fn(*mut c_void) -> CUresult,
    cuMemHostRegister_v2: fn(*mut c_void, usize, u32) -> CUresult,
    cuMemHostUnregister: fn(*mut c_void) -> CUresult,
    cuMemHostGetDevicePointer_v2: fn(*mut CUdeviceptr, *mut c_void, u32) -> CUresult,
    cuLaunchCooperativeKernel:
        fn(CUfunction, u32, u32, u32, u32, u32, u32, u32, CUstream, *mut *mut c_void) -> CUresult,
    cuLaunchKernelEx: fn(*const CUlaunchConfig, CUfunction, *mut *mut c_void, *mut *mut c_void) -> CUresult,
    cuFuncGetModule: fn(*mut CUmodule, CUfunction) -> CUresult,
    cuLaunchKernel:
        fn(CUfunction, u32, u32, u32, u32, u32, u32, u32, CUstream, *mut *mut c_void, *mut *mut c_void) -> CUresult,
    // VMM surface (probed by
    // runtime/nvidia/experiments/vmm_probe.cu on this driver line). Present
    // since CUDA 10.2 — safe to resolve unconditionally.
    cuMemGetAllocationGranularity:
        fn(*mut usize, *const CUmemAllocationProp, i32) -> CUresult,
    cuMemAddressReserve: fn(*mut CUdeviceptr, usize, usize, CUdeviceptr, u64) -> CUresult,
    cuMemAddressFree: fn(CUdeviceptr, usize) -> CUresult,
    cuMemCreate: fn(*mut u64, usize, *const CUmemAllocationProp, u64) -> CUresult,
    cuMemExportToShareableHandle: fn(*mut c_void, u64, i32, u64) -> CUresult,
    cuMemImportFromShareableHandle: fn(*mut u64, *mut c_void, i32) -> CUresult,
    cuMemRelease: fn(u64) -> CUresult,
    cuMemMap: fn(CUdeviceptr, usize, usize, u64, u64) -> CUresult,
    cuMemUnmap: fn(CUdeviceptr, usize) -> CUresult,
    cuMemSetAccess: fn(CUdeviceptr, usize, *const CUmemAccessDesc, usize) -> CUresult,
    // D2D copy: VMM sliding-window restore + the prefix-attach copy baseline.
    cuMemcpyDtoD_v2: fn(CUdeviceptr, CUdeviceptr, usize) -> CUresult,
    // Async submission surface: one ordered stream per engine, async copies/memsets,
    // events. All present since CUDA 4.0 — safe to resolve unconditionally.
    cuStreamCreate: fn(*mut CUstream, u32) -> CUresult,
    cuStreamCreateWithPriority: fn(*mut CUstream, u32, i32) -> CUresult,
    cuCtxGetStreamPriorityRange: fn(*mut i32, *mut i32) -> CUresult,
    cuStreamDestroy_v2: fn(CUstream) -> CUresult,
    cuStreamSynchronize: fn(CUstream) -> CUresult,
    cuStreamWriteValue32: fn(CUstream, CUdeviceptr, u32, u32) -> CUresult,
    cuMemcpyHtoDAsync_v2: fn(CUdeviceptr, *const c_void, usize, CUstream) -> CUresult,
    cuMemcpyDtoHAsync_v2: fn(*mut c_void, CUdeviceptr, usize, CUstream) -> CUresult,
    cuMemcpyDtoDAsync_v2: fn(CUdeviceptr, CUdeviceptr, usize, CUstream) -> CUresult,
    cuMemcpy3DAsync_v2: fn(*const CUDA_MEMCPY3D, CUstream) -> CUresult,
    cuMemsetD8Async: fn(CUdeviceptr, u8, usize, CUstream) -> CUresult,
    cuEventCreate: fn(*mut CUevent, u32) -> CUresult,
    cuEventDestroy_v2: fn(CUevent) -> CUresult,
    cuEventRecord: fn(CUevent, CUstream) -> CUresult,
    cuEventQuery: fn(CUevent) -> CUresult,
    cuEventSynchronize: fn(CUevent) -> CUresult,
    cuEventElapsedTime: fn(*mut f32, CUevent, CUevent) -> CUresult,
    cuStreamWaitEvent: fn(CUstream, CUevent, u32) -> CUresult,
    // T35: CUDA graphs — batch the ~480 per-chunk segment launches into ONE submit.
    // All present since CUDA 10; kernel nodes take the same CUDA_KERNEL_NODE_PARAMS
    // as cuLaunchKernel.
    cuStreamBeginCapture: fn(CUstream, i32) -> CUresult,
    cuStreamEndCapture: fn(CUstream, *mut CUgraph) -> CUresult,
    cuGraphCreate: fn(*mut CUgraph, u32) -> CUresult,
    cuGraphAddKernelNode_v2: fn(*mut CUgraphNode, CUgraph, *const CUgraphNode, usize, *const CudaKernelNodeParams) -> CUresult,
    cuGraphInstantiateWithFlags: fn(*mut CUgraphExec, CUgraph, u64) -> CUresult,
    cuGraphLaunch: fn(CUgraphExec, CUstream) -> CUresult,
    cuGraphDestroy: fn(CUgraph) -> CUresult,
    cuGraphExecDestroy: fn(CUgraphExec) -> CUresult,
    cuGraphGetNodes: fn(CUgraph, *mut CUgraphNode, *mut usize) -> CUresult,
    cuGraphNodeGetType: fn(CUgraphNode, *mut i32) -> CUresult,
    cuGraphKernelNodeGetParams_v2: fn(CUgraphNode, *mut CudaKernelNodeParams) -> CUresult,
    cuGraphNodeGetDependencies_v2: fn(CUgraphNode, *mut CUgraphNode, *mut u64, *mut usize) -> CUresult,
    cuGraphNodeGetDependentNodes_v2: fn(CUgraphNode, *mut CUgraphNode, *mut u64, *mut usize) -> CUresult,
    cuGraphAddDependencies_v2: fn(CUgraph, *const CUgraphNode, *const CUgraphNode, *const u64, usize) -> CUresult,
    cuGraphRemoveDependencies_v2: fn(CUgraph, *const CUgraphNode, *const CUgraphNode, *const u64, usize) -> CUresult,
}

thread_local! {
    static LAST_CTX: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    /// Modules this thread loaded inside [`CudaBackend::unload_modules_on_err`].
    static LOAD_SCOPE: std::cell::RefCell<Option<Vec<u64>>> = const { std::cell::RefCell::new(None) };
}

static NEXT_CONTEXT_ID: AtomicU64 = AtomicU64::new(1);

/// A context synchronize waits on every stream of its context, so one issued while another
/// thread captures a graph there fails both (`CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED`) — e.g. a
/// speech pipeline binding its graphs during a model switch while resident models serve.
/// Captures hold their device's lock exclusively. One lock per device (its primary context, which
/// every backend on it shares): a capture on one GPU never delays a synchronize on another.
fn capture_exclusion(dev: CUdevice) -> Arc<parking_lot::RwLock<()>> {
    static BY_DEVICE: std::sync::OnceLock<
        Mutex<FxHashMap<CUdevice, Arc<parking_lot::RwLock<()>>>>,
    > = std::sync::OnceLock::new();
    BY_DEVICE
        .get_or_init(Default::default)
        .lock()
        .entry(dev)
        .or_default()
        .clone()
}

thread_local! {
    /// The capture exclusion this thread holds for a capture, by address (0: none): its own
    /// synchronize on that device fails, not blocks.
    static CAPTURING: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

// Cache the retained lifetime, not a driver handle that can be recycled on
// another thread. Every context mutation must update this cache.
unsafe fn bind_context(api: &Api, ctx: usize, id: u64) -> CUresult {
    if LAST_CTX.with(|c| c.get()) == id {
        return 0;
    }
    let rc = (api.cuCtxSetCurrent)(ctx as CUcontext);
    LAST_CTX.with(|c| c.set(if rc == 0 { id } else { 0 }));
    rc
}

type CUgraph = *mut c_void;
type CUgraphNode = *mut c_void;
type CUgraphExec = *mut c_void;

/// The driver's name for `rc` (`cuGetErrorName`), or `"CUresult {rc}"` when
/// the driver doesn't know the code.
fn cu_error_name(api: &Api, rc: CUresult) -> String {
    let mut p: *const c_char = std::ptr::null();
    // SAFETY: driver call querying an error string.
    unsafe {
        if (api.cuGetErrorName)(rc, &mut p) == 0 && !p.is_null() {
            std::ffi::CStr::from_ptr(p).to_string_lossy().into_owned()
        } else {
            format!("CUresult {rc}")
        }
    }
}

fn unretired_work(error: &RuntimeError) -> DeviceErrorInfo {
    let mut info = error
        .device_fault()
        .cloned()
        .unwrap_or_else(|| DeviceErrorInfo {
            operation: "unretired device work".into(),
            code: -1,
            name: format!("UNRETIRED_WORK: {error}"),
            fatal: true,
        });
    info.fatal = true;
    info
}

/// Build the typed fault for a failed driver call (no poisoning — that is
/// [`CudaBackend::check`]'s job, and bring-up in `new()` has no backend yet).
fn cu_fault(api: &Api, rc: CUresult, what: &str) -> RuntimeError {
    RuntimeError::DeviceFault {
        info: DeviceErrorInfo {
            operation: what.to_string(),
            code: rc,
            name: cu_error_name(api, rc),
            fatal: is_cuda_fatal(rc),
        },
    }
}

/// `CUDA_KERNEL_NODE_PARAMS_v2` (cuda.h). `kern` + grid/block dims + smem + params;
/// `extra`/`kernel_ctx`/`func` layout per the v2 struct.
#[repr(C)]
pub struct CudaKernelNodeParams {
    func: *mut c_void,
    grid_x: u32,
    grid_y: u32,
    grid_z: u32,
    block_x: u32,
    block_y: u32,
    block_z: u32,
    shared_mem_bytes: u32,
    kernel_params: *mut *mut c_void,
    extra: *mut *mut c_void,
    kern: *mut c_void,
    ctx: *mut c_void,
}

/// An instantiated segment-chain graph (T35). Freed on drop.
pub struct GraphExec {
    exec: CUgraphExec,
    api: *const c_void, // not used for drop safety; freed via CudaBackend::graph_destroy
}
unsafe impl Send for GraphExec {}
unsafe impl Sync for GraphExec {}

/// A loaded-kernel handle (a `CUfunction`, valid for the module's lifetime).
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct KernelFn(usize);

#[cfg(test)]
impl KernelFn {
    pub(crate) const fn null() -> Self {
        Self(0)
    }
}

/// The freer every owned [`DeviceMem`] carries ([`crate::device::DeviceFree`]).
/// It holds the primary-context **retain**: the context is released only when
/// the backend AND every owned allocation are gone, so a late `DeviceMem` drop
/// can never call `cuMemFree` against a destroyed context. `api` keeps the
/// dlopen'd library mapped for the same reason.
struct CudaFreer {
    api: Arc<Api>,
    ctx: usize,
    context_id: u64,
    dev: CUdevice,
    /// The backend's poison latch, shared so late frees on a dead context
    /// (which all fail with the same sticky status) report at debug, not one
    /// warn per allocation — a poisoned engine teardown frees hundreds.
    poisoned: Arc<std::sync::OnceLock<DeviceErrorInfo>>,
    /// Live [`PinnedHost`] allocations, start -> len: the ranges small copies may reach
    /// through the UVA mapping (`plow_small_copy`). Holds only `host_alloc_pinned`'s
    /// portable, not write-combined, allocations, whose host pointer is the device pointer.
    pinned: Mutex<std::collections::BTreeMap<usize, usize>>,
}

// SAFETY: as CudaBackend — driver calls are thread-safe, handles are
// process-global driver objects.
unsafe impl Send for CudaFreer {}
unsafe impl Sync for CudaFreer {}

impl crate::device::DeviceFree for CudaFreer {
    fn free(&self, base: u64, len: u64) {
        // SAFETY: rebind the retained context (threads vary); `base` came from
        // cuMemAlloc and DeviceMem's ownership rule frees it exactly once.
        let rc = unsafe {
            bind_context(&self.api, self.ctx, self.context_id);
            (self.api.cuMemFree_v2)(base)
        };
        if rc != 0 {
            if self.poisoned.get().is_some() {
                tracing::debug!(rc, base, len, "cuMemFree failed (context poisoned)");
            } else {
                tracing::warn!(rc, base, len, "cuMemFree failed");
            }
        }
    }
}

impl Drop for CudaFreer {
    fn drop(&mut self) {
        // SAFETY: pairs the single cuDevicePrimaryCtxRetain in `new()`.
        LAST_CTX.with(|c| {
            if c.get() == self.context_id {
                c.set(0);
            }
        });
        let rc = unsafe { (self.api.cuDevicePrimaryCtxRelease_v2)(self.dev) };
        if rc != 0 {
            if self.poisoned.get().is_some() {
                tracing::debug!(rc, "cuDevicePrimaryCtxRelease (context poisoned)");
            } else {
                tracing::warn!(rc, "cuDevicePrimaryCtxRelease");
            }
        }
    }
}

/// An owned CUDA stream — the engine's single ordered device queue. Holds the
/// primary-context retain (via `CudaFreer`) so a late drop never destroys a
/// stream against a dead context. Created `CU_STREAM_NON_BLOCKING`: work here
/// never implicitly orders against the legacy default stream.
pub struct CudaStream {
    raw: usize,
    keep: Arc<CudaFreer>,
}

// SAFETY: driver stream handles are process-global; every use re-binds the
// retained context (threads vary).
unsafe impl Send for CudaStream {}
unsafe impl Sync for CudaStream {}

impl CudaStream {
    /// The driver handle, for host libraries launching on this stream.
    pub(crate) fn raw(&self) -> usize {
        self.raw
    }
}

impl Drop for CudaStream {
    fn drop(&mut self) {
        // SAFETY: handle from cuStreamCreate, destroyed exactly once.
        let rc = unsafe {
            let _ = bind_context(&self.keep.api, self.keep.ctx, self.keep.context_id);
            (self.keep.api.cuStreamDestroy_v2)(self.raw as CUstream)
        };
        if rc != 0 {
            if self.keep.poisoned.get().is_some() {
                tracing::debug!(rc, "cuStreamDestroy failed (context poisoned)");
            } else {
                tracing::warn!(rc, "cuStreamDestroy failed");
            }
        }
    }
}

/// An owned CUDA event (same keepalive rule as [`CudaStream`]). Timing-capable
/// events support [`CudaBackend::event_elapsed_ms`]; sync-only events record
/// cheaper.
pub struct CudaEvent {
    raw: usize,
    keep: Arc<CudaFreer>,
}

// SAFETY: as CudaStream.
unsafe impl Send for CudaEvent {}
unsafe impl Sync for CudaEvent {}

impl Drop for CudaEvent {
    fn drop(&mut self) {
        // SAFETY: handle from cuEventCreate, destroyed exactly once.
        let rc = unsafe {
            let _ = bind_context(&self.keep.api, self.keep.ctx, self.keep.context_id);
            (self.keep.api.cuEventDestroy_v2)(self.raw as CUevent)
        };
        if rc != 0 {
            if self.keep.poisoned.get().is_some() {
                tracing::debug!(rc, "cuEventDestroy failed (context poisoned)");
            } else {
                tracing::warn!(rc, "cuEventDestroy failed");
            }
        }
    }
}

/// An owned pinned (page-locked) host allocation. True async H2D/D2H requires
/// pinned memory — pageable sources degrade to a staged, partially blocking
/// copy. Freed on drop (pinned pages are a scarce OS resource); holds the
/// primary-context retain like every other owned handle.
pub struct PinnedHost {
    ptr: *mut u8,
    len: usize,
    keep: Arc<CudaFreer>,
}

// SAFETY: pinned host memory is ordinary process memory; the driver handle is
// process-global and freed through the retained context.
unsafe impl Send for PinnedHost {}
unsafe impl Sync for PinnedHost {}

impl PinnedHost {
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn as_ptr(&self) -> *const u8 {
        self.ptr
    }

    pub fn as_slice(&self) -> &[u8] {
        // SAFETY: `ptr` is a live allocation of `len` bytes until Drop.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: as `as_slice`, with `&mut self` guaranteeing uniqueness.
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
}

impl Drop for PinnedHost {
    fn drop(&mut self) {
        self.keep.pinned.lock().remove(&(self.ptr as usize));
        // SAFETY: ptr from cuMemHostAlloc, freed exactly once.
        let rc = unsafe {
            let _ = bind_context(&self.keep.api, self.keep.ctx, self.keep.context_id);
            (self.keep.api.cuMemFreeHost)(self.ptr as *mut c_void)
        };
        if rc != 0 {
            if self.keep.poisoned.get().is_some() {
                tracing::debug!(
                    rc,
                    len = self.len,
                    "cuMemFreeHost failed (context poisoned)"
                );
            } else {
                tracing::warn!(rc, len = self.len, "cuMemFreeHost failed");
            }
        }
    }
}

/// The VMM host tier's copy streams and fences ([`crate::memory::vmm::VmmOps::copy_dtoh_async`]),
/// created at the first copy. A fence is the raw handle of a recorded event; retired events
/// are reused. Spills (D2H), restores (H2D) and compaction (D2D) each have a stream: the
/// spill-ahead thread keeps hundreds of MB of D2H queued, and a restore or a compaction drain
/// behind that backlog was the 150 ms shrink ceiling.
struct CopyTier {
    stream: CudaStream,
    htod: CudaStream,
    events: FxHashMap<u64, CudaEvent>,
    spare: Vec<CudaEvent>,
    /// Fences of submitted copies whose completion could not be fenced or proven: every
    /// query and wait on them fails, so the pool quarantines both buffers.
    failed: rustc_hash::FxHashSet<u64>,
}

/// Coalesce adjacent `(dst, src, bytes)` runs whose destination and source addresses are
/// contiguous, cutting per-block DMA submission overhead on multi-block boundary transfers.
/// Merge contiguous `(dst, src, bytes)` copy runs sorted by destination address so adjacent
/// blocks in a slab chunk collapse into a single DMA call (zero heap alloc for `<= 32` runs).
fn coalesce_copy_runs(copies: &[(u64, u64, u64)]) -> smallvec::SmallVec<[(u64, u64, u64); 32]> {
    if copies.len() <= 1 {
        return copies.iter().copied().filter(|c| c.2 > 0).collect();
    }
    let mut sorted: smallvec::SmallVec<[(u64, u64, u64); 32]> =
        copies.iter().copied().filter(|c| c.2 > 0).collect();
    sorted.sort_unstable_by_key(|c| c.0);
    let mut out: smallvec::SmallVec<[(u64, u64, u64); 32]> =
        smallvec::SmallVec::with_capacity(sorted.len());
    for (dst, src, bytes) in sorted {
        if let Some(last) = out.last_mut() {
            if last.0.checked_add(last.2) == Some(dst) && last.1.checked_add(last.2) == Some(src) {
                last.2 += bytes;
                continue;
            }
        }
        out.push((dst, src, bytes));
    }
    out
}

#[derive(Clone, Copy)]
enum CopyDir {
    Spill,
    Restore,
}

fn record_copy_event<E>(
    event: E,
    fence: u64,
    events: &mut FxHashMap<u64, E>,
    spare: &mut Vec<E>,
    failed: &mut rustc_hash::FxHashSet<u64>,
    record: impl FnOnce(&E) -> Result<()>,
    drain: impl FnOnce() -> Result<()>,
    what: &str,
) -> Result<u64> {
    if let Err(error) = record(&event) {
        if drain().is_ok() {
            spare.push(event);
            return Err(error);
        }
        tracing::error!(error = %error, what, "copy submitted without a fence");
        failed.insert(fence);
    }
    events.insert(fence, event);
    Ok(fence)
}

#[cfg(target_os = "linux")]
fn submit_copy_batch(
    count: usize,
    mut enqueue: impl FnMut(usize) -> CUresult,
    record: impl FnOnce() -> Result<u64>,
    check: impl FnOnce(CUresult) -> Result<()>,
) -> (Result<()>, Result<u64>) {
    let mut status = 0;
    for i in 0..count {
        status = enqueue(i);
        if status != 0 {
            break;
        }
    }
    // A failed enqueue may report an earlier asynchronous error. Fence even the first
    // failure, before `check` can poison the context and prevent recording or draining.
    let fence = record();
    (check(status), fence)
}

#[cfg(target_os = "linux")]
fn staging_copy_rect(
    copy: super::ImageCopy,
    export: bool,
    max_pitch: usize,
) -> Option<CUDA_MEMCPY3D> {
    if copy.rows < 2 || copy.pitch > max_pitch || copy.bytes > max_pitch as u64 {
        return None;
    }
    let host = CUDA_MEMCPY3D {
        src_memory_type: 2,
        src_device: copy.device,
        src_pitch: copy.pitch,
        dst_memory_type: 1,
        dst_host: copy.host as *mut c_void,
        dst_pitch: copy.bytes as usize,
        width_in_bytes: copy.bytes as usize,
        height: copy.rows as usize,
        depth: 1,
        ..Default::default()
    };
    Some(if export {
        host
    } else {
        CUDA_MEMCPY3D {
            src_memory_type: 1,
            src_host: copy.host as *const c_void,
            src_pitch: copy.bytes as usize,
            dst_memory_type: 2,
            dst_device: copy.device,
            dst_pitch: copy.pitch,
            width_in_bytes: host.width_in_bytes,
            height: host.height,
            depth: 1,
            ..Default::default()
        }
    })
}

#[cfg(all(test, target_os = "linux"))]
mod staging_batch_tests {
    use super::*;
    use std::cell::{Cell, RefCell};
    use std::rc::Rc;

    struct Event(Rc<Cell<usize>>);

    impl Drop for Event {
        fn drop(&mut self) {
            self.0.set(self.0.get() + 1);
        }
    }

    #[test]
    fn coalesce_copy_runs_merges_contiguous_spans() {
        let runs = coalesce_copy_runs(&[
            (0x1000, 0x5000, 0x100),
            (0x1100, 0x5100, 0x100),
            (0x1200, 0x5200, 0x200),
            (0x2000, 0x5400, 0x100), // dst gap
            (0x2100, 0x6000, 0x100), // src gap
            (0x2200, 0x6100, 0x100),
        ]);
        assert_eq!(
            runs.as_slice(),
            &[
                (0x1000, 0x5000, 0x400),
                (0x2000, 0x5400, 0x100),
                (0x2100, 0x6000, 0x200),
            ]
        );
    }

    #[test]
    fn image_rectangles_preserve_every_span_in_both_directions() {
        let regular: Vec<_> = (0..56)
            .flat_map(|plane| {
                (0..8).map(move |head| {
                    (
                        0x1000 + (plane * 8 + head) * 256000,
                        0x10000000 + plane * 8 * 2097152 + head * 2097152,
                        256000,
                    )
                })
            })
            .collect();
        let copies = crate::device::image_copy_rects(&regular);
        // Separate planes use different allocations in production; this contiguous fixture
        // can merge them all and still must expand to exactly the original addresses.
        for export in [false, true] {
            let mut expanded = Vec::new();
            for &copy in &copies {
                let rect = staging_copy_rect(copy, export, 2097152).unwrap();
                assert_eq!((rect.width_in_bytes, rect.depth), (256000, 1));
                assert_eq!(
                    (rect.src_x_in_bytes, rect.src_y, rect.src_z, rect.src_lod),
                    (0, 0, 0, 0)
                );
                assert_eq!(
                    (rect.dst_x_in_bytes, rect.dst_y, rect.dst_z, rect.dst_lod),
                    (0, 0, 0, 0)
                );
                assert!(rect.src_array.is_null() && rect.dst_array.is_null());
                assert!(rect.reserved0.is_null() && rect.reserved1.is_null());
                let (host, device, host_pitch, device_pitch) = if export {
                    assert_eq!((rect.src_memory_type, rect.dst_memory_type), (2, 1));
                    (
                        rect.dst_host as u64,
                        rect.src_device,
                        rect.dst_pitch,
                        rect.src_pitch,
                    )
                } else {
                    assert_eq!((rect.src_memory_type, rect.dst_memory_type), (1, 2));
                    (
                        rect.src_host as u64,
                        rect.dst_device,
                        rect.src_pitch,
                        rect.dst_pitch,
                    )
                };
                for row in 0..rect.height as u64 {
                    expanded.push((
                        host + host_pitch as u64 * row,
                        device + device_pitch as u64 * row,
                        rect.width_in_bytes as u64,
                    ));
                }
                assert!(staging_copy_rect(copy, export, 2097151).is_none());
                assert!(staging_copy_rect(copy, export, 0).is_none());
                let host_too_wide = crate::device::ImageCopy {
                    bytes: 2097153,
                    ..copy
                };
                assert!(staging_copy_rect(host_too_wide, export, 2097152).is_none());
            }
            assert_eq!(expanded, regular);
            assert!(staging_copy_rect(
                crate::device::ImageCopy::linear((8, 16, 4)),
                export,
                usize::MAX
            )
            .is_none());
        }
    }

    #[test]
    fn image_rect_descriptor_matches_cuda_header_abi() {
        use std::mem::{align_of, offset_of, size_of};
        assert_eq!(size_of::<CUDA_MEMCPY3D>(), 200);
        assert_eq!(align_of::<CUDA_MEMCPY3D>(), 8);
        assert_eq!(offset_of!(CUDA_MEMCPY3D, src_memory_type), 32);
        assert_eq!(offset_of!(CUDA_MEMCPY3D, src_host), 40);
        assert_eq!(offset_of!(CUDA_MEMCPY3D, src_device), 48);
        assert_eq!(offset_of!(CUDA_MEMCPY3D, src_pitch), 72);
        assert_eq!(offset_of!(CUDA_MEMCPY3D, dst_memory_type), 120);
        assert_eq!(offset_of!(CUDA_MEMCPY3D, dst_host), 128);
        assert_eq!(offset_of!(CUDA_MEMCPY3D, dst_device), 136);
        assert_eq!(offset_of!(CUDA_MEMCPY3D, dst_pitch), 160);
        assert_eq!(offset_of!(CUDA_MEMCPY3D, width_in_bytes), 176);
        assert_eq!(offset_of!(CUDA_MEMCPY3D, height), 184);
        assert_eq!(offset_of!(CUDA_MEMCPY3D, depth), 192);
    }

    #[test]
    fn partial_batches_fence_before_checking_errors_and_retain_unretired_events() {
        for failure in [None, Some(0), Some(1), Some(2)] {
            for outcome in 0..3 {
                let trace = RefCell::new(Vec::new());
                let drops = Rc::new(Cell::new(0));
                let mut events = FxHashMap::default();
                let mut spare = Vec::new();
                let mut failed = rustc_hash::FxHashSet::default();
                let error = || RuntimeError::Device("injected".into());
                let (queued, fence) = submit_copy_batch(
                    3,
                    |i| {
                        trace.borrow_mut().push(i);
                        if failure == Some(i) {
                            1
                        } else {
                            0
                        }
                    },
                    || {
                        record_copy_event(
                            Event(Rc::clone(&drops)),
                            7,
                            &mut events,
                            &mut spare,
                            &mut failed,
                            |_| {
                                trace.borrow_mut().push(3);
                                if outcome == 0 {
                                    Ok(())
                                } else {
                                    Err(error())
                                }
                            },
                            || {
                                trace.borrow_mut().push(4);
                                if outcome == 1 {
                                    Ok(())
                                } else {
                                    Err(error())
                                }
                            },
                            "test",
                        )
                    },
                    |rc| {
                        trace.borrow_mut().push(5);
                        if rc == 0 {
                            Ok(())
                        } else {
                            Err(error())
                        }
                    },
                );
                assert_eq!(queued.is_err(), failure.is_some());
                let mut expected: Vec<usize> = (0..failure.map_or(3, |i| i + 1)).collect();
                expected.push(3);
                if outcome != 0 {
                    expected.push(4);
                }
                expected.push(5);
                assert_eq!(*trace.borrow(), expected);
                assert_eq!(drops.get(), 0);
                assert_eq!(fence.is_err(), outcome == 1);
                assert_eq!(fence.ok(), if outcome == 1 { None } else { Some(7) });
                assert_eq!(events.contains_key(&7), outcome != 1);
                assert_eq!(spare.len(), usize::from(outcome == 1));
                assert_eq!(failed.contains(&7), outcome == 2);
                drop(events);
                drop(spare);
                assert_eq!(drops.get(), 1);
            }
        }
    }
}

/// `cuTensorMapEncodeTiled` (CUDA 12.0+): out map (128 B, 128-aligned), dtype, rank,
/// globalAddress, globalDim[rank], globalStrides[rank-1] (bytes), boxDim[rank],
/// elementStrides[rank], interleave, swizzle, l2Promotion, oobFill.
type TmapEncodeFn = unsafe extern "C" fn(
    *mut c_void,
    u32,
    u32,
    *mut c_void,
    *const u64,
    *const u64,
    *const u32,
    *const u32,
    u32,
    u32,
    u32,
    u32,
) -> CUresult;

/// `cuFuncGetParamInfo` (CUDA 12.4+): kernel parameter `index`'s byte offset and size.
type ParamInfoFn = unsafe extern "C" fn(CUfunction, usize, *mut usize, *mut usize) -> CUresult;

pub struct CudaBackend {
    api: Arc<Api>,
    ipc_failed_drain: AtomicBool,
    /// See the resolve site in [`CudaBackend::open`] — `None` on pre-12.0 drivers.
    tmap_encode: Option<TmapEncodeFn>,
    param_info: Option<ParamInfoFn>,
    /// Primary context, retained once; re-bound per call (threads vary).
    ctx: usize,
    /// Handed to every owned `DeviceMem`; its Drop releases the primary ctx.
    freer: Arc<CudaFreer>,
    /// This device's [`capture_exclusion`].
    capture_exclusion: Arc<parking_lot::RwLock<()>>,
    pub device_ordinal: u8,
    /// `cuDriverGetVersion` (e.g. 12080 = CUDA 12.8) — the load-time ceiling
    /// on cubin toolkit versions; surfaced in the `module_load` error.
    driver_version: i32,
    name: String,
    sm_count: u32,
    warp_size: u32,
    #[cfg(target_os = "linux")]
    max_copy_pitch: usize,
    compute_capability: (u32, u32),
    smem_optin: u32,
    /// Hardware-coherent pageable access (attr 100) — see
    /// [`Backend::coherent_host_dma`].
    coherent_host_dma: bool,
    /// PCI address (`0000:41:00.0`), for host-thread placement on the device's socket.
    pci_bdf: Option<String>,
    /// GPU's local NUMA node from sysfs (`/sys/bus/pci/devices/<bdf>/numa_node`), for NUMA-local
    /// `mbind` of pinned host KV slabs on multi-socket hosts.
    numa_node: Option<u32>,
    /// Real loaded modules by placeholder-exclusive id (id 0 = "no module",
    /// handed out for an empty image so `ExecutorSet::bringup` works before
    /// any real cubin exists — the engine loads its module explicitly).
    modules: Mutex<FxHashMap<u64, usize>>,
    module_images: Mutex<FxHashMap<u64, Vec<u8>>>,
    next_module: AtomicU64,
    /// Physical slab chunks kept across loads (`PLOW_SLAB_KEEP=1`,
    /// `VmmOps::pool_put`/`pool_take`). Device-local by construction (one
    /// pool per backend, one backend per device); leftovers released in Drop.
    slab_pool: Mutex<Vec<(u64, u64)>>,
    /// Snapshot spill copies ([`CopyTier`]); `None` until the first spill.
    copy_tier: Mutex<Option<CopyTier>>,
    /// Dedicated compaction stream, locked separately from `copy_tier` so synchronous D2D
    /// compaction drains never block engine-thread `fence_wait_on`, spills, or restores.
    dtod_stream: Mutex<Option<CudaStream>>,
    #[cfg(target_os = "linux")]
    stage_fences: super::host_region::StageFences,
    /// `plow_small_copy`: engine copies up to [`SMALL_COPY_MAX`] bytes between device and pinned
    /// host memory run on the SMs, never queued behind bulk copies on a copy engine.
    small_copy: Option<KernelFn>,
    // Serialize driver mutations with metadata so rebinding cannot revive stale evidence.
    vmm_provenance: Mutex<super::provenance::VmmProvenance>,
    /// Short-TTL atomic cache for `cuMemGetInfo_v2` polling (`free_bytes`), invalidated on
    /// every VMM allocation or release so polling never stalls on the driver MM lock.
    mem_epoch: std::time::Instant,
    cached_free_bytes: AtomicU64,
    cached_total_bytes: AtomicU64,
    cached_mem_ns: AtomicU64,
    /// Set once, on the first fatal driver status ([`is_cuda_fatal`]): the
    /// fault that killed the context. When set, [`Self::bind`] short-circuits
    /// with a clone BEFORE touching the driver, so a poisoned context stops
    /// generating one driver error (and one log line) per queued dispatch.
    /// Teardown paths (Drop impls, `DeviceFree`) bypass `bind` and still
    /// attempt their driver calls — shared with `CudaFreer` so those sites
    /// can downgrade their expected failures to debug.
    poisoned: Arc<std::sync::OnceLock<DeviceErrorInfo>>,
}

// SAFETY: the driver API is thread-safe; the raw context/module handles are
// process-global driver objects, and every entry point re-binds the context.
unsafe impl Send for CudaBackend {}
unsafe impl Sync for CudaBackend {}

/// libcuda dlopens its PTX JIT by SONAME, and a nix-glibc process does not consult the host ld
/// cache, so on a non-NixOS host that lookup misses: every PTX load fails with
/// CUDA_ERROR_JIT_COMPILER_NOT_FOUND and (measured, 2x RTX PRO 6000, driver 595.99) the next
/// device's `cuDevicePrimaryCtxRetain` then returns CUDA_ERROR_UNKNOWN. Loading the JIT once from
/// libcuda's own directory, before any context, makes the driver's SONAME lookup find it loaded.
fn preload_ptx_jit(cuda: &libloading::Library) {
    static JIT: std::sync::OnceLock<Option<libloading::Library>> = std::sync::OnceLock::new();
    JIT.get_or_init(|| {
        // SAFETY: only the symbol's address is used, for dladdr; the function is never called.
        let Ok(addr) = (unsafe { cuda.get::<*const c_void>(b"cuInit\0") }) else {
            tracing::warn!("no cuInit symbol: PTX JIT not preloaded");
            return None;
        };
        let mut info: libc::Dl_info = unsafe { std::mem::zeroed() };
        // SAFETY: dladdr writes `info` and returns 0 when the address is in no loaded object.
        if unsafe { libc::dladdr(*addr, &mut info) } == 0 || info.dli_fname.is_null() {
            tracing::warn!("dladdr(cuInit) failed: PTX JIT not preloaded");
            return None;
        }
        // SAFETY: dli_fname is a NUL-terminated path owned by the loader.
        let so = unsafe { std::ffi::CStr::from_ptr(info.dli_fname) };
        let so = std::path::Path::new(
            <std::ffi::OsStr as std::os::unix::ffi::OsStrExt>::from_bytes(so.to_bytes()),
        );
        let Some(dir) = so.parent().filter(|d| !d.as_os_str().is_empty()) else {
            tracing::warn!(libcuda = %so.display(), "no libcuda directory: PTX JIT not preloaded");
            return None;
        };
        const JIT_SO: &str = "libnvidia-ptxjitcompiler.so.1";
        let mut jit = dir.join(JIT_SO);
        // A libcuda symlink into another directory (alternatives, a vendor tree) keeps its
        // companions beside the target.
        if !jit.exists() {
            if let Some(d) = std::fs::canonicalize(so)
                .ok()
                .and_then(|c| c.parent().map(|d| d.join(JIT_SO)))
            {
                jit = d;
            }
        }
        // SAFETY: the driver's own companion library; its constructors are the driver's.
        match unsafe { libloading::Library::new(&jit) } {
            Ok(l) => {
                tracing::debug!(path = %jit.display(), "preloaded PTX JIT");
                Some(l)
            }
            Err(e) => {
                tracing::warn!(path = %jit.display(), error = %e, "PTX JIT not preloaded");
                None
            }
        }
    });
}

impl CudaBackend {
    /// PCI address of this device, when the driver reports it.
    pub fn pci_bdf(&self) -> Option<&str> {
        self.pci_bdf.as_deref()
    }

    /// `dlopen` the driver, `cuInit`, retain the device's primary context, and
    /// read the device geometry. Fails cleanly on a host without a CUDA driver
    /// — the runtime then falls back to another backend.
    pub fn new(device_ordinal: u8) -> Result<Self> {
        // SONAME first, then the dev symlink, then the usual absolute homes —
        // a nix-glibc binary's dlopen does not consult the host ld cache, so
        // the bare SONAME alone misses a perfectly present driver.
        // `--libcuda` / `PLOW_LIBCUDA` overrides everything.
        let mut candidates: Vec<String> = Vec::new();
        if let Some(p) = crate::config::RuntimeConfig::get().nv.libcuda.clone() {
            tracing::debug!(path = %p, "PLOW_LIBCUDA override set");
            candidates.push(p);
        }
        for p in [
            "libcuda.so.1",
            "libcuda.so",
            // CUDA forward-compat driver, BEFORE the distro path. On a box whose
            // toolkit is newer than its kernel driver, the distro libcuda cannot
            // load the toolkit's cubins at all: nvcc 13.0 emits ELF ABI 8 and a
            // 570.x (CUDA 12.8) driver rejects it with CUDA_ERROR_INVALID_IMAGE.
            // ldconfig resolves the SONAME here correctly, but the bare-SONAME
            // candidates above miss for a nix-glibc binary (see the comment on
            // this list), so without an explicit entry we silently fall through
            // to the older driver and fail at the first cuModuleLoadData.
            "/usr/local/cuda/compat/libcuda.so.1",
            // Both multiarch homes: a Grace-Hopper / Grace-Blackwell host (sbsa)
            // keeps the driver under `aarch64-linux-gnu`, and `/lib` is not
            // always symlinked to `/usr/lib` there. Listing the x86_64 dir alone
            // sent every nix-built binary on a GH200 to the CPU fallback.
            "/usr/lib/x86_64-linux-gnu/libcuda.so.1",
            "/usr/lib/aarch64-linux-gnu/libcuda.so.1",
            "/lib/aarch64-linux-gnu/libcuda.so.1",
            "/usr/local/nvidia/lib64/libcuda.so.1",
            "/usr/lib64/libcuda.so.1",
        ] {
            candidates.push(p.to_string());
        }
        let mut lib = None;
        let mut last_err = String::new();
        for c in &candidates {
            tracing::trace!(candidate = %c, "trying dlopen");
            // SAFETY: loading a system shared library; no init runs beyond
            // the library's own constructors.
            match unsafe { libloading::Library::new(c) } {
                Ok(l) => {
                    tracing::debug!(path = %c, "dlopen libcuda succeeded");
                    lib = Some(l);
                    break;
                }
                Err(e) => {
                    tracing::trace!(path = %c, error = %e, "dlopen candidate failed");
                    last_err = format!("{c}: {e}");
                }
            }
        }
        let lib = lib.ok_or_else(|| RuntimeError::Device(format!("dlopen libcuda: {last_err}")))?;
        preload_ptx_jit(&lib);
        tracing::debug!("resolving CUDA driver API symbols...");
        // Resolved OPTIONALLY, outside driver_api!: cuTensorMapEncodeTiled is CUDA 12.0+,
        // and an eager resolve would make plowrt refuse to open ANY device on an older
        // driver. Absent symbol => `encode_tmap_bf16` errors, everything else unaffected.
        // SAFETY: signature transcribed from cuda.h (asserted working by
        // runtime/nvidia/experiments/tma_ws_gemm_bf16.cu on this driver line).
        let tmap_encode: Option<TmapEncodeFn> = unsafe {
            lib.get::<TmapEncodeFn>(b"cuTensorMapEncodeTiled\0")
                .ok()
                .map(|s| *s)
        };
        // SAFETY: signature transcribed from cuda.h (CUDA 12.4+); optional like the encoder.
        let param_info: Option<ParamInfoFn> = unsafe {
            lib.get::<ParamInfoFn>(b"cuFuncGetParamInfo\0")
                .ok()
                .map(|s| *s)
        };
        let api = Api::resolve(lib)?;

        let check = |rc: CUresult, what: &str| -> Result<()> {
            if rc == 0 {
                return Ok(());
            }
            Err(cu_fault(&api, rc, what))
        };

        // SAFETY below: signatures match the CUDA driver ABI (transcribed
        // from cuda.h; sizes/argument order asserted by the working vector-add
        // GPU test).
        unsafe {
            check((api.cuInit)(0), "cuInit")?;
            // The CUDA version this driver supports (e.g. 12080 = 12.8) — the
            // ceiling on what cubins it will load. Kept for the module_load
            // error path: a cubin from a newer nvcc fails there with the
            // opaque CUDA_ERROR_INVALID_IMAGE, and the version is the fact
            // that explains it.
            let mut driver_version = 0i32;
            check(
                (api.cuDriverGetVersion)(&mut driver_version),
                "cuDriverGetVersion",
            )?;
            let mut dev: CUdevice = 0;
            check(
                (api.cuDeviceGet)(&mut dev, device_ordinal as i32),
                "cuDeviceGet",
            )?;
            let (mut flags, mut active) = (0u32, 0i32);
            check(
                (api.cuDevicePrimaryCtxGetState)(dev, &mut flags, &mut active),
                "cuDevicePrimaryCtxGetState",
            )?;
            if (flags & CTX_SCHED_MASK) != CTX_SCHED_SPIN {
                // An active primary context's flags belong to whoever retained it first.
                if active != 0 {
                    tracing::warn!(flags, "primary context already active without SCHED_SPIN");
                } else {
                    let rc = (api.cuDevicePrimaryCtxSetFlags_v2)(
                        dev,
                        (flags & !CTX_SCHED_MASK) | CTX_SCHED_SPIN,
                    );
                    if rc != 0 {
                        tracing::warn!(rc, flags, "cuDevicePrimaryCtxSetFlags(SCHED_SPIN)");
                    }
                }
            }
            let mut ctx: CUcontext = std::ptr::null_mut();
            check(
                (api.cuDevicePrimaryCtxRetain)(&mut ctx, dev),
                "cuDevicePrimaryCtxRetain",
            )?;
            let context_id = NEXT_CONTEXT_ID.fetch_add(1, Ordering::Relaxed);
            check(
                bind_context(&api, ctx as usize, context_id),
                "cuCtxSetCurrent",
            )?;

            let mut buf = [0 as c_char; 128];
            check(
                (api.cuDeviceGetName)(buf.as_mut_ptr(), 128, dev),
                "cuDeviceGetName",
            )?;
            let name = std::ffi::CStr::from_ptr(buf.as_ptr())
                .to_string_lossy()
                .into_owned();

            let attr = |a: i32, what: &str| -> Result<i32> {
                let mut v = 0i32;
                check((api.cuDeviceGetAttribute)(&mut v, a, dev), what)?;
                Ok(v)
            };
            let sm_count = attr(ATTR_MULTIPROCESSOR_COUNT, "attr sm_count")? as u32;
            let warp_size = attr(ATTR_WARP_SIZE, "attr warp_size")? as u32;
            #[cfg(target_os = "linux")]
            let max_copy_pitch = attr(11, "attr max pitch")
                .ok()
                .filter(|&v| v > 0)
                .unwrap_or(0) as usize;
            let cc_major = attr(ATTR_COMPUTE_CAPABILITY_MAJOR, "attr cc major")? as u32;
            let cc_minor = attr(ATTR_COMPUTE_CAPABILITY_MINOR, "attr cc minor")? as u32;
            let compute_capability = (cc_major, cc_minor);
            let smem_optin = attr(ATTR_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN, "attr smem")? as u32;
            // Unknown attribute (older driver) reads as "no coherent access" —
            // the staged upload path is always correct.
            let coherent_host_dma = {
                let mut v = 0i32;
                // SAFETY: attribute query; failure leaves v = 0.
                let rc =
                    (api.cuDeviceGetAttribute)(&mut v, ATTR_PAGEABLE_USES_HOST_PAGE_TABLES, dev);
                rc == 0 && v == 1
            };
            let pci_bdf = match (
                attr(ATTR_PCI_DOMAIN_ID, "pci"),
                attr(ATTR_PCI_BUS_ID, "pci"),
                attr(ATTR_PCI_DEVICE_ID, "pci"),
            ) {
                (Ok(d), Ok(b), Ok(s)) => Some(format!("{d:04x}:{b:02x}:{s:02x}.0")),
                _ => None,
            };
            let coop = attr(ATTR_COOPERATIVE_LAUNCH, "attr cooperative")?;
            if coop == 0 {
                return Err(RuntimeError::Device(format!(
                    "{name}: no cooperative-launch support (required for the persistent interp)"
                )));
            }

            tracing::info!(
                %name,
                sm_count,
                smem_optin,
                cc_major,
                cc_minor,
                coherent_host_dma,
                driver = %format_args!("{}.{}", driver_version / 1000, (driver_version % 1000) / 10),
                "CUDA device ready"
            );
            let api = Arc::new(api);
            let poisoned = Arc::new(std::sync::OnceLock::new());
            let freer = Arc::new(CudaFreer {
                context_id,
                api: Arc::clone(&api),
                ctx: ctx as usize,
                dev,
                poisoned: Arc::clone(&poisoned),
                pinned: Mutex::new(std::collections::BTreeMap::new()),
            });
            let numa_node = pci_bdf.as_deref().and_then(|bdf| {
                #[cfg(target_os = "linux")]
                {
                    let raw =
                        std::fs::read_to_string(format!("/sys/bus/pci/devices/{bdf}/numa_node"))
                            .ok()?;
                    let n: i64 = raw.trim().parse().ok()?;
                    u32::try_from(n).ok()
                }
                #[cfg(not(target_os = "linux"))]
                {
                    let _ = bdf;
                    None
                }
            });
            let mut be = CudaBackend {
                api,
                ipc_failed_drain: AtomicBool::new(false),
                tmap_encode,
                param_info,
                ctx: ctx as usize,
                freer,
                capture_exclusion: capture_exclusion(dev),
                device_ordinal,
                driver_version,
                name,
                sm_count,
                warp_size,
                #[cfg(target_os = "linux")]
                max_copy_pitch,
                compute_capability,
                smem_optin,
                coherent_host_dma,
                pci_bdf,
                numa_node,
                modules: Mutex::new(FxHashMap::default()),
                module_images: Mutex::new(FxHashMap::default()),
                next_module: AtomicU64::new(1),
                slab_pool: Mutex::new(Vec::new()),
                copy_tier: Mutex::new(None),
                dtod_stream: Mutex::new(None),
                #[cfg(target_os = "linux")]
                stage_fences: Default::default(),
                vmm_provenance: Mutex::new(super::provenance::VmmProvenance::default()),
                mem_epoch: std::time::Instant::now(),
                cached_free_bytes: AtomicU64::new(0),
                cached_total_bytes: AtomicU64::new(0),
                cached_mem_ns: AtomicU64::new(0),
                poisoned,
                small_copy: None,
            };
            be.small_copy = be.load_small_copy();
            Ok(be)
        }
    }

    /// `plow_small_copy` from the embedded PTX; `None` (cuMemcpy for every copy) where the
    /// driver cannot JIT it.
    fn load_small_copy(&self) -> Option<KernelFn> {
        let mut image = SMALL_COPY_PTX.as_bytes().to_vec();
        image.push(0);
        let loaded = Backend::module_load(self, &image)
            .and_then(|m| self.get_function(&m, "plow_small_copy"));
        match loaded {
            Ok(f) => Some(f),
            Err(error) => {
                tracing::debug!(%error, "small-copy kernel unavailable; engine copies stay on cuMemcpy");
                None
            }
        }
    }

    /// The small-copy kernel for a copy of `bytes` between `dev` and the host range at `host`,
    /// when every condition holds: small, 4-byte aligned, host side inside a live pinned
    /// allocation.
    fn small_copy_for(&self, host: usize, dev: u64, bytes: usize, max: usize) -> Option<KernelFn> {
        let f = self.small_copy?;
        if bytes == 0 || bytes > max || (bytes | host | dev as usize) % 4 != 0 {
            return None;
        }
        let pinned = self.freer.pinned.lock();
        let (&start, &len) = pinned.range(..=host).next_back()?;
        (host + bytes <= start + len).then_some(f)
    }

    fn launch_small_copy(
        &self,
        f: KernelFn,
        src: u64,
        dst: u64,
        bytes: usize,
        stream: &CudaStream,
    ) -> Result<()> {
        let (mut src, mut dst, mut words) = (src, dst, (bytes / 4) as u32);
        let grid = words.div_ceil(128).min(2 * self.sm_count);
        let mut params = [
            &mut src as *mut u64 as *mut c_void,
            &mut dst as *mut u64 as *mut c_void,
            &mut words as *mut u32 as *mut c_void,
        ];
        self.launch_kernel(f, grid, 128, 0, &mut params, Some(stream))
    }

    /// H2D of up to 1 GiB from a live pinned allocation on the SMs, off the copy engines (bulk
    /// restores queue there); `false` = not eligible, nothing enqueued.
    ///
    /// # Safety
    /// As [`Self::memcpy_htod_async`]: `src` stays valid and unchanged until the stream
    /// reaches the copy's end.
    pub unsafe fn pinned_htod_on_sms(
        &self,
        dptr: u64,
        src: &[u8],
        stream: &CudaStream,
    ) -> Result<bool> {
        self.bind()?;
        let Some(f) = self.small_copy_for(src.as_ptr() as usize, dptr, src.len(), 1 << 30) else {
            return Ok(false);
        };
        self.launch_small_copy(f, src.as_ptr() as u64, dptr, src.len(), stream)?;
        Ok(true)
    }

    /// Encode the `tma_ws_gemm_bf16.cu` tensor-map recipe over a device tensor: rank-2
    /// `[rows][k]` bf16 K-major, box `{64, box_rows}`, 128 B swizzle, L2 128 B promotion,
    /// OOB zero-fill. Returns the 128 descriptor bytes for the loader to upload into the
    /// map tensor's buffer (`GEN_TMAP_BF16`). Errors on drivers older than CUDA 12.0.
    pub fn encode_tmap_bf16(
        &self,
        base: u64,
        rows: u32,
        k: u32,
        box_rows: u32,
    ) -> Result<[u8; 128]> {
        self.encode_tmap(base, rows, k, box_rows, false)
    }

    /// e4m3 twin: same 128 B swizzle, dtype UINT8, inner box 128 elems (= 128 B).
    pub fn encode_tmap_e4m3(
        &self,
        base: u64,
        rows: u32,
        k: u32,
        box_rows: u32,
    ) -> Result<[u8; 128]> {
        self.encode_tmap(base, rows, k, box_rows, true)
    }

    /// Any tiled tensor map (`cuTensorMapEncodeTiled`): `dims` / `boxes` / `elem_strides` of one
    /// rank, `strides` (bytes) of rank - 1; enum arguments as in cuda.h.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_tmap_tiled(
        &self,
        dtype: u32,
        base: u64,
        dims: &[u64],
        strides: &[u64],
        boxes: &[u32],
        elem_strides: &[u32],
        interleave: u32,
        swizzle: u32,
        l2_promotion: u32,
        oob_fill: u32,
    ) -> Result<[u8; 128]> {
        let f = self.tmap_encode.ok_or_else(|| {
            RuntimeError::Device("cuTensorMapEncodeTiled unresolved (driver < CUDA 12.0)".into())
        })?;
        let rank = dims.len();
        if !(1..=5).contains(&rank)
            || strides.len() + 1 != rank
            || boxes.len() != rank
            || elem_strides.len() != rank
        {
            return Err(RuntimeError::Rejected(format!(
                "tensor map rank {rank}: {} strides, {} boxes, {} element strides",
                strides.len(),
                boxes.len(),
                elem_strides.len()
            )));
        }
        #[repr(C, align(128))]
        struct Buf([u8; 128]);
        let mut m = Buf([0u8; 128]);
        self.check(
            unsafe { bind_context(&self.api, self.ctx, self.freer.context_id) },
            "cuCtxSetCurrent",
        )?;
        // SAFETY: driver call; the arrays hold `rank` (strides rank - 1) entries and outlive it;
        // out is 128 B and 128-aligned.
        let rc = unsafe {
            f(
                &mut m as *mut Buf as *mut c_void,
                dtype,
                rank as u32,
                base as *mut c_void,
                dims.as_ptr(),
                strides.as_ptr(),
                boxes.as_ptr(),
                elem_strides.as_ptr(),
                interleave,
                swizzle,
                l2_promotion,
                oob_fill,
            )
        };
        self.check(rc, "cuTensorMapEncodeTiled")?;
        Ok(m.0)
    }

    /// `f`'s kernel parameters as `(offset, size)` bytes, in order (`cuFuncGetParamInfo`);
    /// `None` on a driver without it (< CUDA 12.4).
    pub fn param_layout(&self, f: KernelFn) -> Result<Option<Vec<(usize, usize)>>> {
        let Some(info) = self.param_info else {
            return Ok(None);
        };
        self.bind()?;
        let mut out = Vec::new();
        loop {
            let (mut offset, mut size) = (0usize, 0usize);
            // SAFETY: live function handle; outputs are locals. Past the last parameter the
            // driver returns CUDA_ERROR_INVALID_VALUE; any other failure is an error.
            let rc = unsafe { info(f.0 as CUfunction, out.len(), &mut offset, &mut size) };
            if rc == 1 {
                return Ok(Some(out));
            }
            self.check(rc, "cuFuncGetParamInfo")?;
            out.push((offset, size));
        }
    }

    /// `cuFuncGetAttribute(attribute, f)` (CUfunction_attribute ids).
    pub fn function_attribute(&self, f: KernelFn, attribute: i32) -> Result<i32> {
        self.bind()?;
        let mut v = 0i32;
        // SAFETY: valid function handle; `v` outlives the call.
        self.check(
            unsafe { (self.api.cuFuncGetAttribute)(&mut v, attribute, f.0 as CUfunction) },
            "cuFuncGetAttribute",
        )?;
        Ok(v)
    }

    /// The device's per-block shared memory opt-in limit (static + dynamic).
    pub fn smem_optin(&self) -> u32 {
        self.smem_optin
    }

    /// `cuFuncSetAttribute(f, attribute, value)` (CUfunction_attribute ids).
    pub fn set_function_attribute(&self, f: KernelFn, attribute: i32, value: i32) -> Result<()> {
        self.bind()?;
        // SAFETY: valid function handle.
        self.check(
            unsafe { (self.api.cuFuncSetAttribute)(f.0 as CUfunction, attribute, value) },
            "cuFuncSetAttribute",
        )
    }

    /// `cuLaunchKernelEx` with a 3-D grid and block and int-valued launch attributes
    /// `(CUlaunchAttributeID, value)`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_ex(
        &self,
        f: KernelFn,
        grid: [u32; 3],
        block: [u32; 3],
        smem_bytes: u32,
        attributes: &[(i32, i32)],
        params: &mut [*mut c_void],
        stream: &CudaStream,
    ) -> Result<()> {
        self.bind()?;
        let mut attrs: smallvec::SmallVec<[CUlaunchAttribute; 4]> = attributes
            .iter()
            .map(|&(id, v)| {
                let mut value = [0u8; 64];
                value[..4].copy_from_slice(&v.to_ne_bytes());
                CUlaunchAttribute {
                    id,
                    pad: [0; 4],
                    value,
                }
            })
            .collect();
        let config = CUlaunchConfig {
            grid,
            block,
            shared_mem_bytes: smem_bytes,
            stream: stream.raw as CUstream,
            attrs: attrs.as_mut_ptr(),
            num_attrs: attrs.len() as u32,
        };
        // SAFETY: config, attrs and params live for the call; the driver copies arguments out.
        self.check(
            unsafe {
                (self.api.cuLaunchKernelEx)(
                    &config,
                    f.0 as CUfunction,
                    params.as_mut_ptr(),
                    std::ptr::null_mut(),
                )
            },
            "cuLaunchKernelEx",
        )
    }

    /// Rank-3 bf16 map over a `[n_kv_head][ring_rows][hd]` KV cache tensor: globalDim
    /// {hd, ring_rows, n_kv_head}, box {64, box_rows, 1}, 128 B swizzle — the flash-prefill
    /// TMA stager's recipe (`GEN_TMAP_KV_PAIR`, one such map per K and per V). `interleaved`:
    /// a `[ring_rows][n_kv_head][hd]` tensor as {hd, n_kv_head, ring_rows}, box {64, 1, box_rows}.
    pub fn encode_tmap_kv3(
        &self,
        base: u64,
        ring_rows: u32,
        hd: u32,
        n_kv_head: u32,
        box_rows: u32,
        interleaved: bool,
    ) -> Result<[u8; 128]> {
        let f = self.tmap_encode.ok_or_else(|| {
            RuntimeError::Device(
                "cuTensorMapEncodeTiled unresolved (driver < CUDA 12.0) but this packet \
                 carries GEN_TMAP tensors"
                    .into(),
            )
        })?;
        assert!(
            hd % 64 == 0 && hd > 0,
            "GEN_TMAP_KV_PAIR needs hd%64==0, got {hd}"
        );
        #[repr(C, align(128))]
        struct Buf([u8; 128]);
        let mut m = Buf([0u8; 128]);
        let (gd, gs, bd) = if interleaved {
            (
                [hd as u64, n_kv_head as u64, ring_rows as u64],
                [hd as u64 * 2, n_kv_head as u64 * hd as u64 * 2],
                [64u32, 1u32, box_rows],
            )
        } else {
            (
                [hd as u64, ring_rows as u64, n_kv_head as u64],
                [hd as u64 * 2, ring_rows as u64 * hd as u64 * 2],
                [64u32, box_rows, 1u32],
            )
        };
        let es = [1u32, 1u32, 1u32];
        self.check(
            unsafe { bind_context(&self.api, self.ctx, self.freer.context_id) },
            "cuCtxSetCurrent",
        )?;
        // SAFETY: as encode_tmap; rank 3.
        let rc = unsafe {
            f(
                &mut m as *mut Buf as *mut c_void,
                9,
                3,
                base as *mut c_void,
                gd.as_ptr(),
                gs.as_ptr(),
                bd.as_ptr(),
                es.as_ptr(),
                0,
                3,
                2,
                0,
            )
        };
        self.check(rc, "cuTensorMapEncodeTiled(kv3)")?;
        Ok(m.0)
    }

    fn encode_tmap(
        &self,
        base: u64,
        rows: u32,
        k: u32,
        box_rows: u32,
        e4m3: bool,
    ) -> Result<[u8; 128]> {
        let f = self.tmap_encode.ok_or_else(|| {
            RuntimeError::Device(
                "cuTensorMapEncodeTiled unresolved (driver < CUDA 12.0) but this packet \
                 carries GEN_TMAP tensors"
                    .into(),
            )
        })?;
        // globalStrides entries must be 16-byte multiples; devgen only mints maps for
        // K%16B==0 (the kernel traps otherwise), so this is a build bug, not input.
        assert!(
            k > 0 && (k as u64 * if e4m3 { 1 } else { 2 }) % 16 == 0,
            "GEN_TMAP K misaligned: {k}"
        );
        #[repr(C, align(128))]
        struct Buf([u8; 128]);
        let mut m = Buf([0u8; 128]);
        let gd = [k as u64, rows as u64];
        let gs = [k as u64 * if e4m3 { 1 } else { 2 }];
        let bd = [if e4m3 { 128u32 } else { 64u32 }, box_rows];
        let es = [1u32, 1u32];
        self.check(
            unsafe { bind_context(&self.api, self.ctx, self.freer.context_id) },
            "cuCtxSetCurrent",
        )?;
        // Constants transcribed from cuda.h, byte-for-byte the probe's make_map():
        // BFLOAT16=9 / UINT8=0, rank=2, INTERLEAVE_NONE=0, SWIZZLE_128B=3,
        // L2_PROMOTION_L2_128B=2, OOB_FILL_NONE=0.
        // SAFETY: driver call; buffers outlive it; out is 128 B and 128-aligned.
        let rc = unsafe {
            f(
                &mut m as *mut Buf as *mut c_void,
                if e4m3 { 0 } else { 9 },
                2,
                base as *mut c_void,
                gd.as_ptr(),
                gs.as_ptr(),
                bd.as_ptr(),
                es.as_ptr(),
                0,
                3,
                2,
                0,
            )
        };
        self.check(rc, "cuTensorMapEncodeTiled")?;
        Ok(m.0)
    }

    /// Map a nonzero CUresult to a typed error, resolving the driver's name
    /// and classifying it ([`is_cuda_fatal`]). A fatal status poisons the
    /// backend: `bind` then refuses further work up front.
    fn check(&self, rc: CUresult, what: &str) -> Result<()> {
        if rc == 0 {
            return Ok(());
        }
        let err = cu_fault(&self.api, rc, what);
        if let Some(info) = err.device_fault() {
            if info.fatal {
                self.mark_poisoned(info);
            }
        }
        Err(err)
    }

    pub(crate) fn quarantine_unretired(&self, error: &RuntimeError) -> RuntimeError {
        let info = unretired_work(error);
        self.mark_poisoned(&info);
        RuntimeError::DeviceFault { info }
    }

    /// Has a fatal driver status permanently poisoned this context?
    pub fn is_poisoned(&self) -> bool {
        self.poisoned.get().is_some()
    }

    #[cfg(target_os = "linux")]
    pub(crate) fn quarantine_staging(&self, error: &RuntimeError) -> RuntimeError {
        let info = super::host_region::unretired_copy(error);
        self.mark_poisoned(&info);
        RuntimeError::DeviceFault { info }
    }

    /// Record the fault that killed the context. Logs `error!` exactly once —
    /// every later dispatch is short-circuited by `bind`, not re-logged.
    fn mark_poisoned(&self, info: &DeviceErrorInfo) {
        if self.poisoned.set(info.clone()).is_ok() {
            // DEINITIALIZED is process teardown reaching a background thread (spill-ahead,
            // chunk frees) after `process::exit`, not a device fault.
            if info.code == 4 {
                tracing::info!(
                    error_op = %info.operation,
                    device = self.device_ordinal,
                    "CUDA driver deinitialized — rejecting further work on this device"
                );
                return;
            }
            tracing::error!(
                error_op = %info.operation,
                error_code = info.code,
                error_name = %info.name,
                device = self.device_ordinal,
                "CUDA context poisoned — rejecting further work on this device"
            );
        }
    }

    /// Re-bind the primary context on the calling thread (see module docs).
    /// Elides the driver call when this thread already has `self.ctx` bound.
    /// On a poisoned context this short-circuits with the recorded fault
    /// BEFORE calling the driver — every public entry point crosses here, so
    /// this is what stops a dead context from flooding the log.
    pub(crate) fn bind(&self) -> Result<()> {
        if let Some(info) = self.poisoned.get() {
            return Err(RuntimeError::DeviceFault { info: info.clone() });
        }
        self.check(
            unsafe { bind_context(&self.api, self.ctx, self.freer.context_id) },
            "cuCtxSetCurrent",
        )
    }

    /// GPUs the driver makes visible to this process.
    ///
    /// This is the post-`CUDA_VISIBLE_DEVICES` count — libcuda applies that
    /// mask at `cuInit`, so every ordinal plowrt passes to `cuDeviceGet` is
    /// already an index into the masked set. Callers enumerate against this
    /// instead of probing ordinals until one fails, which cannot tell "that
    /// was the last device" apart from "that device would not initialise".
    pub fn device_count(&self) -> Result<u32> {
        let mut n: i32 = 0;
        self.check(
            unsafe { (self.api.cuDeviceGetCount)(&mut n) },
            "cuDeviceGetCount",
        )?;
        Ok(n.max(0) as u32)
    }

    pub fn sm_count(&self) -> u32 {
        self.sm_count
    }

    pub fn compute_capability(&self) -> (u32, u32) {
        self.compute_capability
    }

    pub fn device_name(&self) -> &str {
        &self.name
    }

    pub(crate) fn shares_context(&self, other: &Self) -> bool {
        self.ctx == other.ctx && self.device_ordinal == other.device_ordinal
    }

    /// Resolve a kernel by (possibly mangled) name in a loaded module.
    pub fn get_function(&self, module: &Module, name: &str) -> Result<KernelFn> {
        self.bind()?;
        let raw = *self.modules.lock().get(&module.id).ok_or_else(|| {
            RuntimeError::Device(format!("get_function: module {} not loaded", module.id))
        })?;
        let cname = std::ffi::CString::new(name)
            .map_err(|_| RuntimeError::Device("kernel name contains NUL".into()))?;
        let mut f: CUfunction = std::ptr::null_mut();
        // SAFETY: module handle from cuModuleLoadData; name is NUL-terminated.
        self.check(
            unsafe { (self.api.cuModuleGetFunction)(&mut f, raw as CUmodule, cname.as_ptr()) },
            &format!("cuModuleGetFunction({name})"),
        )?;
        Ok(KernelFn(f as usize))
    }

    /// Read a `u32` module-scope global (`__constant__`/`__device__`) by
    /// name. `Ok(None)` when the module has no such symbol — older cubins
    /// predate the embedded metadata, and the caller keeps its fallback.
    pub fn module_global_u32(&self, module: &Module, name: &str) -> Result<Option<u32>> {
        self.bind()?;
        let raw = *self.modules.lock().get(&module.id).ok_or_else(|| {
            RuntimeError::Device(format!(
                "module_global_u32: module {} not loaded",
                module.id
            ))
        })?;
        let cname = std::ffi::CString::new(name)
            .map_err(|_| RuntimeError::Device("global name contains NUL".into()))?;
        let mut ptr: CUdeviceptr = 0;
        let mut bytes: usize = 0;
        // SAFETY: module handle from cuModuleLoadData; name is NUL-terminated.
        let rc = unsafe {
            (self.api.cuModuleGetGlobal_v2)(&mut ptr, &mut bytes, raw as CUmodule, cname.as_ptr())
        };
        if rc != 0 {
            if let Some(image) = self.module_images.lock().get(&module.id) {
                if let Some(val) = plow_asset::cubin::global_u32(image, name) {
                    return Ok(Some(val));
                }
            }
            return Ok(None); // CUDA_ERROR_NOT_FOUND: symbol absent from this object
        }
        if bytes != 4 {
            return Err(RuntimeError::Device(format!(
                "module global {name} is {bytes} B, want 4"
            )));
        }
        let mut v = 0u32;
        // SAFETY: 4-byte device-to-host copy from the symbol's device address.
        self.check(
            unsafe { (self.api.cuMemcpyDtoH_v2)(&mut v as *mut u32 as *mut c_void, ptr, 4) },
            &format!("cuMemcpyDtoH({name})"),
        )?;
        Ok(Some(v))
    }

    pub fn module_global_set_u32(&self, module: &Module, name: &str, val: u32) -> Result<bool> {
        self.bind()?;
        let raw = *self.modules.lock().get(&module.id).ok_or_else(|| {
            RuntimeError::Device(format!(
                "module_global_set_u32: module {} not loaded",
                module.id
            ))
        })?;
        let cname = std::ffi::CString::new(name)
            .map_err(|_| RuntimeError::Device("global name contains NUL".into()))?;
        let mut ptr: CUdeviceptr = 0;
        let mut bytes: usize = 0;
        let rc = unsafe {
            (self.api.cuModuleGetGlobal_v2)(&mut ptr, &mut bytes, raw as CUmodule, cname.as_ptr())
        };
        if rc != 0 {
            return Ok(false);
        }
        if bytes != 4 {
            return Err(RuntimeError::Device(format!(
                "module global {name} is {bytes} B, want 4"
            )));
        }
        self.check(
            unsafe { (self.api.cuMemcpyHtoD_v2)(ptr, &val as *const u32 as *const c_void, 4) },
            &format!("cuMemcpyHtoD({name})"),
        )?;
        Ok(true)
    }

    /// Read up to `max` bytes of a module-scope global (`__device__`/
    /// `__constant__`) by name into `out` (cleared first). `Ok(false)` when
    /// the symbol is absent — the caller keeps its fallback. Copies
    /// `min(max, symbol size)` bytes. Used by the PLOW_NV_TRACE readback
    /// (stage-7 profiling); never on the token critical path.
    pub fn module_global_bytes(
        &self,
        module: &Module,
        name: &str,
        max: usize,
        out: &mut Vec<u8>,
    ) -> Result<bool> {
        self.bind()?;
        let raw = *self.modules.lock().get(&module.id).ok_or_else(|| {
            RuntimeError::Device(format!(
                "module_global_bytes: module {} not loaded",
                module.id
            ))
        })?;
        let cname = std::ffi::CString::new(name)
            .map_err(|_| RuntimeError::Device("global name contains NUL".into()))?;
        let mut ptr: CUdeviceptr = 0;
        let mut bytes: usize = 0;
        // SAFETY: module handle from cuModuleLoadData; name is NUL-terminated.
        let rc = unsafe {
            (self.api.cuModuleGetGlobal_v2)(&mut ptr, &mut bytes, raw as CUmodule, cname.as_ptr())
        };
        if rc != 0 {
            return Ok(false); // symbol absent from this object
        }
        let n = bytes.min(max);
        out.clear();
        out.resize(n, 0);
        // SAFETY: n <= symbol size; host buffer holds n bytes.
        self.check(
            unsafe { (self.api.cuMemcpyDtoH_v2)(out.as_mut_ptr() as *mut c_void, ptr, n) },
            &format!("cuMemcpyDtoH({name})"),
        )?;
        Ok(true)
    }

    /// Zero the first `n` bytes of a module global by name. `Ok(false)` when
    /// the symbol is absent. Used to reset the PLOW_NV_TRACE counter between
    /// warmup and the measured window (stage-7 profiling); off the hot path.
    pub fn module_global_zero(&self, module: &Module, name: &str, n: usize) -> Result<bool> {
        self.bind()?;
        let raw = *self.modules.lock().get(&module.id).ok_or_else(|| {
            RuntimeError::Device(format!(
                "module_global_zero: module {} not loaded",
                module.id
            ))
        })?;
        let cname = std::ffi::CString::new(name)
            .map_err(|_| RuntimeError::Device("global name contains NUL".into()))?;
        let mut ptr: CUdeviceptr = 0;
        let mut bytes: usize = 0;
        // SAFETY: module handle from cuModuleLoadData; name is NUL-terminated.
        let rc = unsafe {
            (self.api.cuModuleGetGlobal_v2)(&mut ptr, &mut bytes, raw as CUmodule, cname.as_ptr())
        };
        if rc != 0 {
            return Ok(false);
        }
        self.memset_d8(ptr, 0, n.min(bytes))?;
        Ok(true)
    }

    /// Opt a kernel into > 48 KiB dynamic shared memory.
    pub fn set_max_dynamic_smem(&self, f: KernelFn, bytes: u32) -> Result<()> {
        self.bind()?;
        // The opt-in limit bounds static + dynamic; the setter alone reports an opaque
        // CUDA_ERROR_INVALID_VALUE when the kernel's static smem eats into it.
        let mut fixed: i32 = 0;
        // SAFETY: valid function handle; `fixed` outlives the call.
        self.check(
            unsafe {
                (self.api.cuFuncGetAttribute)(
                    &mut fixed,
                    FUNC_ATTR_SHARED_SIZE_BYTES,
                    f.0 as CUfunction,
                )
            },
            "cuFuncGetAttribute(static smem)",
        )?;
        let fixed = fixed.max(0) as u32;
        if u64::from(bytes) + u64::from(fixed) > u64::from(self.smem_optin) {
            return Err(RuntimeError::Device(format!(
                "dynamic smem {bytes} B + static {fixed} B exceeds device opt-in limit {}",
                self.smem_optin
            )));
        }
        // SAFETY: valid function handle.
        self.check(
            unsafe {
                (self.api.cuFuncSetAttribute)(
                    f.0 as CUfunction,
                    FUNC_ATTR_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                    bytes as i32,
                )
            },
            "cuFuncSetAttribute(max dynamic smem)",
        )
    }

    /// Set the preferred shared-memory / L1 cache carveout percentage (0..=100) for a kernel.
    /// Matching carveout across adjacent PDL kernels avoids Hopper SM carveout reconfiguration stalls.
    pub fn set_preferred_smem_carveout(&self, f: KernelFn, pct: u32) -> Result<()> {
        self.bind()?;
        // SAFETY: valid function handle.
        self.check(
            unsafe {
                (self.api.cuFuncSetAttribute)(
                    f.0 as CUfunction,
                    FUNC_ATTR_PREFERRED_SHARED_MEMORY_CARVEOUT,
                    pct.min(100) as i32,
                )
            },
            "cuFuncSetAttribute(preferred smem carveout)",
        )
    }

    /// Occupancy-derived resident blocks per SM for `(block, smem)` — the
    /// harness's grid rule is `blocks_per_sm * sm_count`, and co-residency is a
    /// correctness condition for the counter protocol, not a tuning knob.
    pub fn occupancy_blocks_per_sm(&self, f: KernelFn, block: u32, smem: usize) -> Result<u32> {
        self.bind()?;
        let mut n = 0i32;
        // SAFETY: valid function handle.
        self.check(
            unsafe {
                (self.api.cuOccupancyMaxActiveBlocksPerMultiprocessor)(
                    &mut n,
                    f.0 as CUfunction,
                    block as i32,
                    smem,
                )
            },
            "cuOccupancyMaxActiveBlocksPerMultiprocessor",
        )?;
        Ok(n as u32)
    }

    /// Cooperative launch (all blocks co-resident or the launch fails — which
    /// turns a would-be counter deadlock into a loud launch-time error).
    /// `params` is the driver's kernelParams array: one pointer per kernel
    /// parameter, each pointing at the host copy of that argument. `stream`
    /// orders the launch on an engine stream; `None` = the legacy default
    /// stream (harness-identical behavior).
    pub fn launch_cooperative(
        &self,
        f: KernelFn,
        grid: u32,
        block: u32,
        smem_bytes: u32,
        params: &mut [*mut c_void],
        stream: Option<&CudaStream>,
    ) -> Result<()> {
        self.bind()?;
        // SAFETY: function/param pointers valid for the duration of the call —
        // the driver copies kernel arguments out before returning.
        self.check(
            unsafe {
                (self.api.cuLaunchCooperativeKernel)(
                    f.0 as CUfunction,
                    grid,
                    1,
                    1,
                    block,
                    1,
                    1,
                    smem_bytes,
                    stream.map_or(std::ptr::null_mut(), |s| s.raw as CUstream),
                    params.as_mut_ptr(),
                )
            },
            "cuLaunchCooperativeKernel",
        )
    }

    /// [`Self::launch_cooperative`] with programmatic stream serialization when `pdl`: the
    /// kernel may start while its stream predecessor drains, so it MUST execute
    /// `griddepcontrol.wait` (`plow_pdl_wait()` in sm120_common.cuh) before reading anything the
    /// predecessor writes, and its object exports [`PDL_WAIT_MARKER`] (see
    /// [`Self::function_waits_on_pdl`]). Captured into a graph it becomes a programmatic edge.
    pub fn launch_cooperative_pdl(
        &self,
        f: KernelFn,
        grid: u32,
        block: u32,
        smem_bytes: u32,
        params: &mut [*mut c_void],
        stream: Option<&CudaStream>,
        pdl: bool,
    ) -> Result<()> {
        if !pdl {
            return self.launch_cooperative(f, grid, block, smem_bytes, params, stream);
        }
        self.bind()?;
        // CU_LAUNCH_ATTRIBUTE_COOPERATIVE = 2, _PROGRAMMATIC_STREAM_SERIALIZATION = 5; both
        // values are an int at offset 0.
        let attr = |id: i32| {
            let mut value = [0u8; 64];
            value[..4].copy_from_slice(&1i32.to_ne_bytes());
            CUlaunchAttribute {
                id,
                pad: [0; 4],
                value,
            }
        };
        let mut attrs = [attr(2), attr(5)];
        let config = CUlaunchConfig {
            grid: [grid, 1, 1],
            block: [block, 1, 1],
            shared_mem_bytes: smem_bytes,
            stream: stream.map_or(std::ptr::null_mut(), |s| s.raw as CUstream),
            attrs: attrs.as_mut_ptr(),
            num_attrs: attrs.len() as u32,
        };
        // SAFETY: config/attrs/params live for the call; the driver copies arguments out.
        self.check(
            unsafe {
                (self.api.cuLaunchKernelEx)(
                    &config,
                    f.0 as CUfunction,
                    params.as_mut_ptr(),
                    std::ptr::null_mut(),
                )
            },
            "cuLaunchKernelEx",
        )
    }

    /// Whether `f`'s object exports [`PDL_WAIT_MARKER`], i.e. every kernel in it runs
    /// `griddepcontrol.wait` before touching predecessor output.
    pub fn function_waits_on_pdl(&self, f: KernelFn) -> Result<bool> {
        self.bind()?;
        let mut module: CUmodule = std::ptr::null_mut();
        // SAFETY: f is a live function handle; outputs are valid locals.
        self.check(
            unsafe { (self.api.cuFuncGetModule)(&mut module, f.0 as CUfunction) },
            "cuFuncGetModule",
        )?;
        let name = std::ffi::CString::new(PDL_WAIT_MARKER).expect("no NUL");
        let (mut ptr, mut bytes): (CUdeviceptr, usize) = (0, 0);
        let rc =
            unsafe { (self.api.cuModuleGetGlobal_v2)(&mut ptr, &mut bytes, module, name.as_ptr()) };
        Ok(rc == 0)
    }

    /// Ordinary (non-cooperative) kernel launch on `stream` (`None` = default
    /// stream). Used by the standalone device sampler epilogue (stage 4),
    /// which is a plain grid launched after the cooperative decode kernel on
    /// the same ordered stream — not co-resident, so it needs no cooperative
    /// launch and no occupancy gate. `params` is the driver kernelParams
    /// array (one pointer per argument).
    pub fn launch_kernel(
        &self,
        f: KernelFn,
        grid: u32,
        block: u32,
        smem_bytes: u32,
        params: &mut [*mut c_void],
        stream: Option<&CudaStream>,
    ) -> Result<()> {
        self.launch_kernel_grid(f, [grid, 1, 1], block, smem_bytes, params, stream)
    }

    /// Ordinary (non-cooperative) kernel launch with Hopper programmatic stream serialization
    /// when `pdl` is true. The callee MUST execute `griddepcontrol.wait` (`plow_pdl_wait()`)
    /// before reading any output written by its stream predecessor.
    pub fn launch_kernel_pdl(
        &self,
        f: KernelFn,
        grid: u32,
        block: u32,
        smem_bytes: u32,
        params: &mut [*mut c_void],
        stream: Option<&CudaStream>,
        pdl: bool,
    ) -> Result<()> {
        if !pdl {
            return self.launch_kernel(f, grid, block, smem_bytes, params, stream);
        }
        self.bind()?;
        let mut value = [0u8; 64];
        value[..4].copy_from_slice(&1i32.to_ne_bytes());
        let mut attrs = [CUlaunchAttribute {
            id: 6, // CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
            pad: [0; 4],
            value,
        }];
        let config = CUlaunchConfig {
            grid: [grid, 1, 1],
            block: [block, 1, 1],
            shared_mem_bytes: smem_bytes,
            stream: stream.map_or(std::ptr::null_mut(), |s| s.raw as CUstream),
            attrs: attrs.as_mut_ptr(),
            num_attrs: attrs.len() as u32,
        };
        // SAFETY: config/attrs/params live for the call; the driver copies arguments out.
        self.check(
            unsafe {
                (self.api.cuLaunchKernelEx)(
                    &config,
                    f.0 as CUfunction,
                    params.as_mut_ptr(),
                    std::ptr::null_mut(),
                )
            },
            "cuLaunchKernelEx",
        )
    }

    pub fn launch_kernel_grid_pdl(
        &self,
        f: KernelFn,
        grid: [u32; 3],
        block: u32,
        smem_bytes: u32,
        params: &mut [*mut c_void],
        stream: Option<&CudaStream>,
        pdl: bool,
    ) -> Result<()> {
        if !pdl {
            return self.launch_kernel_grid(f, grid, block, smem_bytes, params, stream);
        }
        self.bind()?;
        let mut value = [0u8; 64];
        value[..4].copy_from_slice(&1i32.to_ne_bytes());
        let mut attrs = [CUlaunchAttribute {
            id: 6, // CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
            pad: [0; 4],
            value,
        }];
        let config = CUlaunchConfig {
            grid,
            block: [block, 1, 1],
            shared_mem_bytes: smem_bytes,
            stream: stream.map_or(std::ptr::null_mut(), |s| s.raw as CUstream),
            attrs: attrs.as_mut_ptr(),
            num_attrs: attrs.len() as u32,
        };
        // SAFETY: config/attrs/params live for the call; the driver copies arguments out.
        self.check(
            unsafe {
                (self.api.cuLaunchKernelEx)(
                    &config,
                    f.0 as CUfunction,
                    params.as_mut_ptr(),
                    std::ptr::null_mut(),
                )
            },
            "cuLaunchKernelEx",
        )
    }

    pub fn launch_kernel_grid(
        &self,
        f: KernelFn,
        grid: [u32; 3],
        block: u32,
        smem_bytes: u32,
        params: &mut [*mut c_void],
        stream: Option<&CudaStream>,
    ) -> Result<()> {
        self.bind()?;
        // SAFETY: param pointers valid for the call; the driver copies kernel
        // arguments out before returning.
        self.check(
            unsafe {
                (self.api.cuLaunchKernel)(
                    f.0 as CUfunction,
                    grid[0],
                    grid[1],
                    grid[2],
                    block,
                    1,
                    1,
                    smem_bytes,
                    stream.map_or(std::ptr::null_mut(), |s| s.raw as CUstream),
                    params.as_mut_ptr(),
                    std::ptr::null_mut(),
                )
            },
            "cuLaunchKernel",
        )
    }

    /// T35: build + instantiate a serial kernel-node chain (each node depends on its
    /// predecessor). `params_blobs[i]` is the by-value kernarg for node i (copied out by
    /// the driver during node creation). One `graph_launch` then replaces N submits.
    pub fn graph_build_chain(
        &self,
        nodes: &[(KernelFn, u32, u32, u32)],
        params_blobs: &mut [*mut c_void],
    ) -> Result<GraphExec> {
        self.bind()?;
        let mut graph: CUgraph = std::ptr::null_mut();
        self.check(
            unsafe { (self.api.cuGraphCreate)(&mut graph, 0) },
            "cuGraphCreate",
        )?;
        let mut prev: CUgraphNode = std::ptr::null_mut();
        for (i, &(f, grid, block, smem)) in nodes.iter().enumerate() {
            let mut kp = [params_blobs[i]];
            let np = CudaKernelNodeParams {
                func: f.0 as *mut c_void,
                grid_x: grid,
                grid_y: 1,
                grid_z: 1,
                block_x: block,
                block_y: 1,
                block_z: 1,
                shared_mem_bytes: smem,
                kernel_params: kp.as_mut_ptr(),
                extra: std::ptr::null_mut(),
                kern: std::ptr::null_mut(),
                ctx: std::ptr::null_mut(),
            };
            let deps = [prev];
            let ndeps = if prev.is_null() { 0 } else { 1 };
            let mut node: CUgraphNode = std::ptr::null_mut();
            let r = unsafe {
                (self.api.cuGraphAddKernelNode_v2)(
                    &mut node,
                    graph,
                    if ndeps == 0 {
                        std::ptr::null()
                    } else {
                        deps.as_ptr()
                    },
                    ndeps,
                    &np,
                )
            };
            if r != 0 {
                unsafe { (self.api.cuGraphDestroy)(graph) };
                self.check(r, "cuGraphAddKernelNode_v2")?;
            }
            prev = node;
        }
        let mut exec: CUgraphExec = std::ptr::null_mut();
        let r = unsafe { (self.api.cuGraphInstantiateWithFlags)(&mut exec, graph, 0) };
        unsafe { (self.api.cuGraphDestroy)(graph) };
        self.check(r, "cuGraphInstantiateWithFlags")?;
        Ok(GraphExec {
            exec,
            api: std::ptr::null(),
        })
    }

    pub(crate) fn graph_capture(
        &self,
        stream: &CudaStream,
        enqueue: impl FnOnce() -> Result<()>,
    ) -> Result<GraphExec> {
        self.graph_capture_hoisting(stream, &[], enqueue)
    }

    /// [`Self::graph_capture`], with every memset node whose only predecessor is one of
    /// `untouched`'s kernels moved up beside that kernel. cuBLASLt's grouped matmul captures a
    /// 4-byte workspace memset before each GEMM; serialized behind the glue kernel it costs
    /// ~3-5 us per GEMM. `untouched` = kernels that never touch a captured memset's target.
    pub(crate) fn graph_capture_hoisting(
        &self,
        stream: &CudaStream,
        untouched: &[KernelFn],
        enqueue: impl FnOnce() -> Result<()>,
    ) -> Result<GraphExec> {
        self.bind()?;
        let exclusive = self.capture_exclusion.write();
        let outer = CAPTURING.replace(Arc::as_ptr(&self.capture_exclusion) as usize);
        // Thread-local capture; callers enqueue only immutable same-stream operations.
        let begun = self.check(
            unsafe { (self.api.cuStreamBeginCapture)(stream.raw as CUstream, 1) },
            "cuStreamBeginCapture",
        );
        let result = begun.and_then(|()| enqueue());
        let mut graph = std::ptr::null_mut();
        let ended = unsafe { (self.api.cuStreamEndCapture)(stream.raw as CUstream, &mut graph) };
        CAPTURING.set(outer);
        drop(exclusive);
        if let Err(e) = result {
            if !graph.is_null() {
                unsafe {
                    (self.api.cuGraphDestroy)(graph);
                }
            }
            return Err(e);
        }
        self.check(ended, "cuStreamEndCapture")?;
        if !untouched.is_empty() {
            // SAFETY: `graph` is the live graph just captured; destroyed below on every path.
            if let Err(e) = unsafe { self.hoist_memsets(graph, untouched) } {
                unsafe { (self.api.cuGraphDestroy)(graph) };
                return Err(e);
            }
        }
        let mut exec = std::ptr::null_mut();
        let status = unsafe { (self.api.cuGraphInstantiateWithFlags)(&mut exec, graph, 0) };
        unsafe {
            (self.api.cuGraphDestroy)(graph);
        }
        self.check(status, "cuGraphInstantiateWithFlags")?;
        Ok(GraphExec {
            exec,
            api: self.api.as_ref() as *const _ as *const c_void,
        })
    }

    /// SAFETY: `graph` is a live, not yet instantiated graph.
    unsafe fn hoist_memsets(&self, graph: CUgraph, untouched: &[KernelFn]) -> Result<()> {
        const KERNEL: i32 = 0;
        const MEMSET: i32 = 2;
        type Edges =
            unsafe extern "C" fn(CUgraphNode, *mut CUgraphNode, *mut u64, *mut usize) -> CUresult;
        let api = &*self.api;
        // Edge data is 8 bytes; 0 = a full (default) dependency.
        let edges = |get: Edges, node: CUgraphNode| -> Result<(Vec<CUgraphNode>, Vec<u64>)> {
            let mut n = 0usize;
            self.check(
                get(node, std::ptr::null_mut(), std::ptr::null_mut(), &mut n),
                "graph edges",
            )?;
            let (mut nodes, mut data) = (vec![std::ptr::null_mut(); n], vec![0u64; n]);
            self.check(
                get(node, nodes.as_mut_ptr(), data.as_mut_ptr(), &mut n),
                "graph edges",
            )?;
            nodes.truncate(n);
            data.truncate(n);
            Ok((nodes, data))
        };
        let kind = |node: CUgraphNode| -> Result<i32> {
            let mut t = -1;
            self.check((api.cuGraphNodeGetType)(node, &mut t), "cuGraphNodeGetType")?;
            Ok(t)
        };
        let mut n = 0usize;
        self.check(
            (api.cuGraphGetNodes)(graph, std::ptr::null_mut(), &mut n),
            "cuGraphGetNodes",
        )?;
        let mut nodes = vec![std::ptr::null_mut(); n];
        self.check(
            (api.cuGraphGetNodes)(graph, nodes.as_mut_ptr(), &mut n),
            "cuGraphGetNodes",
        )?;
        nodes.truncate(n);
        let mut hoisted = 0usize;
        let mut refused = 0usize;
        // Every query runs before this node's first mutation, so a driver refusal can skip the node
        // and leave the graph exactly as captured. The hoist is an optimization and must not be
        // able to fail the launch; the three mutations below stay fatal, because a half-moved edge
        // is a race rather than a lost optimization.
        macro_rules! probe {
            ($e:expr) => {
                match $e {
                    Ok(v) => v,
                    Err(_) => {
                        refused += 1;
                        continue;
                    }
                }
            };
        }
        for &memset in &nodes {
            if probe!(kind(memset)) != MEMSET {
                continue;
            }
            let (pred, pred_data) = probe!(edges(api.cuGraphNodeGetDependencies_v2, memset));
            let (succ, succ_data) = probe!(edges(api.cuGraphNodeGetDependentNodes_v2, memset));
            let ([kernel], [0], [consumer], [0]) =
                (&pred[..], &pred_data[..], &succ[..], &succ_data[..])
            else {
                continue;
            };
            if probe!(kind(*kernel)) != KERNEL {
                continue;
            }
            let mut params: CudaKernelNodeParams = std::mem::zeroed();
            probe!(self.check(
                (api.cuGraphKernelNodeGetParams_v2)(*kernel, &mut params),
                "cuGraphKernelNodeGetParams",
            ));
            if !untouched.iter().any(|f| f.0 == params.func as usize) {
                continue;
            }
            let (above, _) = probe!(edges(api.cuGraphNodeGetDependencies_v2, *kernel));
            let null = std::ptr::null();
            self.check(
                (api.cuGraphRemoveDependencies_v2)(graph, kernel, &memset, null, 1),
                "cuGraphRemoveDependencies",
            )?;
            let targets = vec![memset; above.len()];
            if !above.is_empty() {
                self.check(
                    (api.cuGraphAddDependencies_v2)(
                        graph,
                        above.as_ptr(),
                        targets.as_ptr(),
                        null,
                        above.len(),
                    ),
                    "cuGraphAddDependencies",
                )?;
            }
            self.check(
                (api.cuGraphAddDependencies_v2)(graph, kernel, consumer, null, 1),
                "cuGraphAddDependencies",
            )?;
            hoisted += 1;
        }
        if refused > 0 {
            tracing::warn!(
                refused,
                hoisted,
                nodes = n,
                "graph memset hoist: driver refused a node query; those memsets left as captured"
            );
        }
        tracing::debug!(hoisted, nodes = n, "graph memsets hoisted");
        Ok(())
    }

    pub fn graph_launch(&self, g: &GraphExec, stream: &CudaStream) -> Result<()> {
        self.bind()?;
        self.check(
            unsafe { (self.api.cuGraphLaunch)(g.exec, stream.raw as CUstream) },
            "cuGraphLaunch",
        )
    }

    pub fn graph_destroy(&self, g: GraphExec) {
        unsafe {
            let _ = (self.api.cuGraphExecDestroy)(g.exec);
        }
        std::mem::forget(g);
    }

    /// Block until every queued launch/copy on the context has retired.
    /// Steady-state serving must never call this (the plan's gate) — it is the
    /// load/unload and error-path quiesce.
    pub fn synchronize(&self) -> Result<()> {
        self.bind()?;
        let lock = &self.capture_exclusion;
        let _shared = (CAPTURING.get() != Arc::as_ptr(lock) as usize).then(|| lock.read());
        let _wait = crate::obs::host::DriverWait::begin();
        // SAFETY: no arguments.
        self.check(unsafe { (self.api.cuCtxSynchronize)() }, "cuCtxSynchronize")
            .inspect_err(|_| self.ipc_failed_drain.store(true, Ordering::Relaxed))
    }

    /// One ordered execution stream (`CU_STREAM_NON_BLOCKING`) — the engine's
    /// device queue for every decode/prefill copy, memset, and launch.
    pub fn stream_create(&self) -> Result<CudaStream> {
        self.bind()?;
        let mut s: CUstream = std::ptr::null_mut();
        // SAFETY: out-pointer to a driver stream handle.
        self.check(
            unsafe { (self.api.cuStreamCreate)(&mut s, STREAM_NON_BLOCKING) },
            "cuStreamCreate",
        )?;
        Ok(CudaStream {
            raw: s as usize,
            keep: self.freer.clone(),
        })
    }

    /// High-priority non-blocking stream so latency-critical LLM/talker/depth work preempts
    /// background streams (e.g. concurrent speech codec vocoding) on Hopper/Blackwell SMs.
    pub fn stream_create_high_priority(&self) -> Result<CudaStream> {
        self.bind()?;
        let mut least: i32 = 0;
        let mut greatest: i32 = 0;
        // SAFETY: out-pointers for CUDA stream priority bounds.
        let rc = unsafe { (self.api.cuCtxGetStreamPriorityRange)(&mut least, &mut greatest) };
        if rc != 0 || greatest == least {
            return self.stream_create();
        }
        let mut s: CUstream = std::ptr::null_mut();
        // SAFETY: out-pointer to a driver stream handle with driver-reported greatest priority.
        self.check(
            unsafe { (self.api.cuStreamCreateWithPriority)(&mut s, STREAM_NON_BLOCKING, greatest) },
            "cuStreamCreateWithPriority",
        )?;
        Ok(CudaStream {
            raw: s as usize,
            keep: self.freer.clone(),
        })
    }

    /// Block until every operation queued on `stream` has retired. The
    /// steady-state serving sync point — narrower than [`Self::synchronize`].
    pub fn stream_synchronize(&self, stream: &CudaStream) -> Result<()> {
        self.bind()?;
        let _wait = crate::obs::host::DriverWait::begin();
        // SAFETY: live stream handle.
        self.check(
            unsafe { (self.api.cuStreamSynchronize)(stream.raw as CUstream) },
            "cuStreamSynchronize",
        )
        .inspect_err(|_| self.ipc_failed_drain.store(true, Ordering::Relaxed))
    }

    /// Async H2D on `stream`.
    ///
    /// # Safety
    /// The copy retires when the stream reaches it, not when this returns:
    /// `src` must stay valid (unmoved, undropped) until the stream is
    /// synchronized past this op, and `dptr..dptr+src.len()` must be a live
    /// device range. Pinned `src` ([`Self::host_alloc_pinned`]) makes the copy
    /// truly asynchronous; pageable degrades to a staged copy.
    pub unsafe fn memcpy_htod_async(
        &self,
        dptr: u64,
        src: &[u8],
        stream: &CudaStream,
    ) -> Result<()> {
        self.bind()?;
        if let Some(f) = self.small_copy_for(src.as_ptr() as usize, dptr, src.len(), SMALL_COPY_MAX)
        {
            return self.launch_small_copy(f, src.as_ptr() as u64, dptr, src.len(), stream);
        }
        self.check(
            // SAFETY: caller upholds the lifetime/range contract above.
            unsafe {
                (self.api.cuMemcpyHtoDAsync_v2)(
                    dptr,
                    src.as_ptr() as *const c_void,
                    src.len(),
                    stream.raw as CUstream,
                )
            },
            "cuMemcpyHtoDAsync",
        )
    }

    /// Async D2H on `stream`.
    ///
    /// # Safety
    /// As [`Self::memcpy_htod_async`], reversed: `dst` is written when the
    /// stream reaches the op and must stay valid until the synchronize.
    pub unsafe fn memcpy_dtoh_async(
        &self,
        dst: &mut [u8],
        dptr: u64,
        stream: &CudaStream,
    ) -> Result<()> {
        self.bind()?;
        if let Some(f) =
            self.small_copy_for(dst.as_mut_ptr() as usize, dptr, dst.len(), SMALL_COPY_MAX)
        {
            return self.launch_small_copy(f, dptr, dst.as_mut_ptr() as u64, dst.len(), stream);
        }
        self.check(
            // SAFETY: caller upholds the lifetime/range contract above.
            unsafe {
                (self.api.cuMemcpyDtoHAsync_v2)(
                    dst.as_mut_ptr() as *mut c_void,
                    dptr,
                    dst.len(),
                    stream.raw as CUstream,
                )
            },
            "cuMemcpyDtoHAsync",
        )
    }

    /// Both device ranges must remain mapped until `stream` completes the copy.
    pub fn memcpy_dtod_async(
        &self,
        dst: u64,
        src: u64,
        bytes: u64,
        stream: &CudaStream,
    ) -> Result<()> {
        self.bind()?;
        self.check(
            // SAFETY: caller keeps both device ranges live through stream completion.
            unsafe {
                (self.api.cuMemcpyDtoDAsync_v2)(dst, src, bytes as usize, stream.raw as CUstream)
            },
            "cuMemcpyDtoDAsync",
        )
    }

    /// Each `(base, pitch)` range must stay mapped through stream completion.
    pub fn memcpy_dtod_pitched_async(
        &self,
        dst: (u64, u64),
        src: (u64, u64),
        row_bytes: u64,
        rows: u32,
        stream: &CudaStream,
    ) -> Result<()> {
        if row_bytes == 0 || rows == 0 {
            return Ok(());
        }
        self.bind()?;
        // Depth one avoids cuMemcpy2DAsync's cuMemAllocPitch restriction.
        let copy = CUDA_MEMCPY3D {
            src_memory_type: 2,
            src_device: src.0,
            src_pitch: src.1 as usize,
            src_height: rows as usize,
            dst_memory_type: 2,
            dst_device: dst.0,
            dst_pitch: dst.1 as usize,
            dst_height: rows as usize,
            width_in_bytes: row_bytes as usize,
            height: rows as usize,
            depth: 1,
            ..Default::default()
        };
        self.check(
            // SAFETY: the descriptor has the driver ABI; callers retain both ranges.
            unsafe { (self.api.cuMemcpy3DAsync_v2)(&copy, stream.raw as CUstream) },
            "cuMemcpy3DAsync",
        )
    }

    /// Async fill of `n` bytes on `stream` (counter/cursor re-arm without a
    /// synchronous submission stall). `dptr..dptr+n` inside a live allocation
    /// (caller contract, as [`Self::memset_d8`]).
    pub fn memset_d8_async(
        &self,
        dptr: u64,
        value: u8,
        n: usize,
        stream: &CudaStream,
    ) -> Result<()> {
        self.bind()?;
        // SAFETY: device range contract above; no host memory involved.
        self.check(
            unsafe { (self.api.cuMemsetD8Async)(dptr, value, n, stream.raw as CUstream) },
            "cuMemsetD8Async",
        )
    }

    /// `poison-tables` builds: fill a per-launch device table with 0xFF before the launch writes
    /// its entries, so entries it leaves stale read as out-of-range ids. A no-op otherwise.
    pub fn poison_table(&self, dptr: u64, n: u64, stream: &CudaStream) -> Result<()> {
        #[cfg(feature = "poison-tables")]
        if n > 0 {
            return self.memset_d8_async(dptr, 0xFF, n as usize, stream);
        }
        let _ = (dptr, n, stream);
        Ok(())
    }

    /// A CUDA event. `timing = true` supports [`Self::event_elapsed_ms`]
    /// (device-timeline instrumentation); `false` records cheaper (sync-only).
    pub fn event_create(&self, timing: bool) -> Result<CudaEvent> {
        self.bind()?;
        let flags = if timing {
            EVENT_DEFAULT
        } else {
            EVENT_DISABLE_TIMING
        };
        let mut e: CUevent = std::ptr::null_mut();
        // SAFETY: out-pointer to a driver event handle.
        self.check(
            unsafe { (self.api.cuEventCreate)(&mut e, flags) },
            "cuEventCreate",
        )?;
        Ok(CudaEvent {
            raw: e as usize,
            keep: self.freer.clone(),
        })
    }

    /// Record `event` at the stream's current tail.
    pub fn event_record(&self, event: &CudaEvent, stream: &CudaStream) -> Result<()> {
        self.bind()?;
        // SAFETY: live event/stream handles.
        self.check(
            unsafe { (self.api.cuEventRecord)(event.raw as CUevent, stream.raw as CUstream) },
            "cuEventRecord",
        )
    }

    pub(crate) fn stream_wait_event(&self, stream: &CudaStream, event: &CudaEvent) -> Result<()> {
        self.bind()?;
        self.check(
            // SAFETY: both handles remain owned through completion of the wait.
            unsafe {
                (self.api.cuStreamWaitEvent)(stream.raw as CUstream, event.raw as CUevent, 0)
            },
            "cuStreamWaitEvent",
        )
    }

    /// Non-blocking completion poll: `Ok(true)` once every op preceding the
    /// event's record has retired.
    pub fn event_query(&self, event: &CudaEvent) -> Result<bool> {
        self.bind()?;
        // SAFETY: live event handle.
        match unsafe { (self.api.cuEventQuery)(event.raw as CUevent) } {
            0 => Ok(true),
            ERROR_NOT_READY => Ok(false),
            rc => self.check(rc, "cuEventQuery").map(|_| false),
        }
    }

    /// Block until the event's recorded point has retired.
    pub fn event_synchronize(&self, event: &CudaEvent) -> Result<()> {
        self.bind()?;
        let _wait = crate::obs::host::DriverWait::begin();
        // SAFETY: live event handle.
        self.check(
            unsafe { (self.api.cuEventSynchronize)(event.raw as CUevent) },
            "cuEventSynchronize",
        )
    }

    /// Device-timeline milliseconds between two retired timing events — the
    /// plan's instrumentation rule: CUDA events, not CPU timestamps around
    /// synchronous calls.
    pub fn event_elapsed_ms(&self, start: &CudaEvent, end: &CudaEvent) -> Result<f32> {
        self.bind()?;
        let mut ms = 0f32;
        // SAFETY: both events recorded with timing enabled (caller contract).
        self.check(
            unsafe {
                (self.api.cuEventElapsedTime)(&mut ms, start.raw as CUevent, end.raw as CUevent)
            },
            "cuEventElapsedTime",
        )?;
        Ok(ms)
    }

    /// Owned pinned host memory (portable) — staging for true-async copies
    /// and the checkpoint upload. RAII: freed on drop (pinned pages are a
    /// scarce OS resource, not just process memory).
    pub fn host_alloc_pinned(&self, bytes: usize) -> Result<PinnedHost> {
        let ptr = self.host_alloc(bytes)?;
        self.freer.pinned.lock().insert(ptr as usize, bytes);
        Ok(PinnedHost {
            ptr,
            len: bytes,
            keep: self.freer.clone(),
        })
    }

    /// H2D copy to a raw device pointer (the engine patches sub-ranges of its
    /// own allocations; `Backend::upload` wraps this for `DeviceMem`).
    pub fn memcpy_htod(&self, dptr: u64, src: &[u8]) -> Result<()> {
        self.bind()?;
        let _wait = crate::obs::host::DriverWait::begin();
        // SAFETY: dptr from cuMemAlloc with at least src.len() bytes (caller
        // contract); src outlives the synchronous copy.
        self.check(
            unsafe { (self.api.cuMemcpyHtoD_v2)(dptr, src.as_ptr() as *const c_void, src.len()) },
            "cuMemcpyHtoD",
        )
    }

    /// D2H copy from a raw device pointer.
    pub fn memcpy_dtoh(&self, dst: &mut [u8], dptr: u64) -> Result<()> {
        self.bind()?;
        let _wait = crate::obs::host::DriverWait::begin();
        // SAFETY: as memcpy_htod, reversed.
        self.check(
            unsafe { (self.api.cuMemcpyDtoH_v2)(dst.as_mut_ptr() as *mut c_void, dptr, dst.len()) },
            "cuMemcpyDtoH",
        )
    }

    /// Fill `n` bytes at a raw device pointer (counter zeroing each step).
    pub fn memset_d8(&self, dptr: u64, value: u8, n: usize) -> Result<()> {
        self.bind()?;
        // SAFETY: dptr..dptr+n inside a live allocation (caller contract).
        self.check(
            unsafe { (self.api.cuMemsetD8_v2)(dptr, value, n) },
            "cuMemsetD8",
        )
    }

    /// Raw pinned host memory (portable) — [`Self::host_alloc_pinned`]'s
    /// backing call; freed by `PinnedHost::drop`.
    fn host_alloc(&self, bytes: usize) -> Result<*mut u8> {
        self.host_alloc_flags(bytes, MEMHOSTALLOC_PORTABLE)
    }

    fn host_alloc_flags(&self, bytes: usize, flags: u32) -> Result<*mut u8> {
        self.bind()?;
        let mut p: *mut c_void = std::ptr::null_mut();
        // SAFETY: out-pointer to a driver allocation.
        self.check(
            unsafe { (self.api.cuMemHostAlloc)(&mut p, bytes, flags) },
            "cuMemHostAlloc",
        )?;
        Ok(p as *mut u8)
    }

    /// Unload a module loaded via [`Backend::module_load`], releasing its
    /// device-side storage (code, globals). Idempotent: the placeholder
    /// module (id 0) and an already-unloaded module are no-ops, so an
    /// explicit unload followed by the engine's Drop never double-unloads.
    /// Any `KernelFn` resolved from the module is invalid afterwards.
    pub fn module_unload(&self, module: &Module) -> Result<()> {
        if module.id == 0 {
            return Ok(());
        }
        let Some(raw) = self.modules.lock().remove(&module.id) else {
            return Ok(()); // already unloaded
        };
        self.module_images.lock().remove(&module.id);
        self.bind()?;
        // SAFETY: handle came from cuModuleLoadData and was removed from the
        // map above, so it is unloaded exactly once.
        self.check(
            unsafe { (self.api.cuModuleUnload)(raw as CUmodule) },
            "cuModuleUnload",
        )
    }

    /// Run `f` (an engine load) and, when it fails, unload every module this thread loaded
    /// inside it. Modules are not RAII, so a load refused after its first `module_load` (a
    /// rejected object, an OOM mid-load) otherwise pinned the cubins and their image copies
    /// until process exit, once per failed attempt. Modules a failed load's own teardown
    /// already unloaded are skipped.
    pub fn unload_modules_on_err<T>(&self, f: impl FnOnce() -> Result<T>) -> Result<T> {
        let outer = LOAD_SCOPE.with(|s| s.borrow_mut().replace(Vec::new()));
        // A panicking load is swept too, then resumes unwinding.
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f));
        let ids = LOAD_SCOPE.with(|s| std::mem::replace(&mut *s.borrow_mut(), outer));
        let ids = ids.unwrap_or_default();
        if let Ok(Ok(_)) = &r {
            LOAD_SCOPE.with(|s| {
                if let Some(outer) = s.borrow_mut().as_mut() {
                    outer.extend(ids);
                }
            });
        } else {
            let swept = ids
                .into_iter()
                .filter(|&id| self.module_unload(&Module { id }).is_ok())
                .count();
            tracing::debug!(swept, "unloaded the modules of a failed load");
        }
        r.unwrap_or_else(|panic| std::panic::resume_unwind(panic))
    }

    /// Modules currently loaded through this backend (lifecycle accounting).
    pub fn live_modules(&self) -> usize {
        self.modules.lock().len()
    }

    /// `(free, total)` device memory in bytes (`cuMemGetInfo`) — the VRAM
    /// ledger the unload/reload lifecycle tests assert against.
    pub fn mem_info(&self) -> Result<(u64, u64)> {
        self.bind()?;
        let (mut free, mut total) = (0usize, 0usize);
        // SAFETY: two out-pointers.
        self.check(
            unsafe { (self.api.cuMemGetInfo_v2)(&mut free, &mut total) },
            "cuMemGetInfo",
        )?;
        let (free, total) = (free as u64, total as u64);
        let now_ns = (self.mem_epoch.elapsed().as_nanos() as u64).max(1);
        self.cached_free_bytes.store(free, Ordering::Relaxed);
        self.cached_total_bytes.store(total, Ordering::Relaxed);
        self.cached_mem_ns.store(now_ns, Ordering::Release);
        Ok((free, total))
    }

    /// Cached `(free, total)` device memory (25 ms TTL, invalidated on VMM alloc/free) for
    /// high-frequency pressure polling without hammering `cuMemGetInfo_v2`.
    pub fn cached_mem_info(&self) -> Result<(u64, u64)> {
        const TTL_NS: u64 = 25_000_000;
        let ts = self.cached_mem_ns.load(Ordering::Acquire);
        if ts != 0 {
            let now_ns = (self.mem_epoch.elapsed().as_nanos() as u64).max(1);
            if now_ns.saturating_sub(ts) < TTL_NS {
                return Ok((
                    self.cached_free_bytes.load(Ordering::Relaxed),
                    self.cached_total_bytes.load(Ordering::Relaxed),
                ));
            }
        }
        self.mem_info()
    }

    #[inline]
    fn invalidate_mem_info_cache(&self) {
        self.cached_mem_ns.store(0, Ordering::Release);
    }

    /// This device's `CUmemAllocationProp` for pinned device-local VMM
    /// physical allocations (the shape both probes used).
    fn vmm_prop(&self) -> CUmemAllocationProp {
        CUmemAllocationProp {
            type_: MEM_ALLOCATION_TYPE_PINNED,
            requested_handle_types: 0,
            location: CUmemLocation {
                type_: MEM_LOCATION_TYPE_DEVICE,
                id: self.device_ordinal as i32,
            },
            win32_handle_meta_data: std::ptr::null_mut(),
            alloc_flags: [0; 8],
        }
    }

    pub fn memcpy_dtod(&self, dst: u64, src: u64, bytes: u64) -> Result<()> {
        self.bind()?;
        let _wait = crate::obs::host::DriverWait::begin();
        // SAFETY: both ranges inside live (mapped) allocations — caller contract.
        self.check(
            unsafe { (self.api.cuMemcpyDtoD_v2)(dst, src, bytes as usize) },
            "cuMemcpyDtoD",
        )
    }
}

/// The VMM driver surface as `crate::memory::vmm` consumes it. Thin, checked
/// pass-throughs; every entry re-binds the primary context (threads vary —
/// the pool's pre-mapper thread calls in from its own thread).
/// `CUDA_ERROR_HOST_MEMORY_ALREADY_REGISTERED`: a portable registration from another device's
/// context already covers the range.
const HOST_MEMORY_ALREADY_REGISTERED: CUresult = 712;

#[cfg(target_os = "linux")]
impl super::host_region::HostStaging for CudaBackend {
    fn staging_vendor(&self) -> hwspec::Vendor {
        hwspec::Vendor::Nvidia
    }

    unsafe fn host_register(&self, ptr: *mut u8, len: usize) -> Result<u64> {
        self.bind()?;
        // SAFETY: the caller keeps the range mapped until `host_unregister`. PORTABLE makes the
        // registration valid in every context of the process, so one call covers every device.
        let rc = unsafe {
            (self.api.cuMemHostRegister_v2)(
                ptr as *mut c_void,
                len,
                MEMHOSTREGISTER_PORTABLE | MEMHOSTREGISTER_DEVICEMAP,
            )
        };
        let ours = rc != HOST_MEMORY_ALREADY_REGISTERED;
        if ours {
            self.check(rc, "cuMemHostRegister(host region)")?;
        }
        // The alias is the address kernels dereference. The staging copies take the same value
        // as their host pointer, so it must equal the host address (unified addressing).
        let mut dp: CUdeviceptr = 0;
        // SAFETY: `ptr` is registered above (or by an earlier portable registration).
        let rc = unsafe { (self.api.cuMemHostGetDevicePointer_v2)(&mut dp, ptr as *mut c_void, 0) };
        let alias = self
            .check(rc, "cuMemHostGetDevicePointer(host region)")
            .and_then(|()| {
                if dp == ptr as u64 {
                    Ok(dp)
                } else {
                    Err(RuntimeError::Device(
                        "host region: registered memory is not device-addressable at its host \
                         address"
                            .into(),
                    ))
                }
            });
        if alias.is_err() && ours {
            // SAFETY: registered by this call; nothing has used it.
            unsafe { self.host_unregister(ptr) };
        }
        alias
    }

    unsafe fn host_unregister(&self, ptr: *mut u8) {
        // SAFETY: the caller's contract: registered here, no copy in flight.
        let rc = unsafe {
            let _ = bind_context(&self.api, self.ctx, self.freer.context_id);
            (self.api.cuMemHostUnregister)(ptr as *mut c_void)
        };
        if rc != 0 {
            tracing::warn!(rc, "cuMemHostUnregister(host region) failed");
        }
    }

    fn stage_d2h(&self, host: u64, src: u64, bytes: u64) -> Result<u64> {
        self.stage_fences
            .submit(|_| crate::memory::vmm::VmmOps::copy_dtoh_async(self, host, src, bytes))
    }

    fn stage_h2d(&self, dst: u64, host: u64, bytes: u64) -> Result<u64> {
        self.stage_fences.submit(|_| {
            self.bind()?;
            let mut tier = self.copy_tier.lock();
            let tier = self.copy_tier_mut(&mut tier)?;
            // Staging uses one ordered stream in both directions.
            self.copy_fenced(
                tier,
                CopyDir::Spill,
                "cuMemcpyHtoDAsync(staging)",
                |s| unsafe {
                    (self.api.cuMemcpyHtoDAsync_v2)(dst, host as *const c_void, bytes as usize, s)
                },
            )
        })
    }

    fn stage_batch(&self, spans: &[(u64, u64, u64)], export: bool) -> (Option<u64>, Result<()>) {
        if spans.is_empty() {
            return (None, Ok(()));
        }
        let timing = tracing::enabled!(tracing::Level::DEBUG).then(std::time::Instant::now);
        let copies = super::image_copy_rects(spans);
        let planned = timing.map(|t| t.elapsed());
        let mut queued = Ok(());
        let mut previous = None;
        let fence = self.stage_fences.submit(|dependency| {
            previous = dependency;
            self.bind()?;
            let mut tier = self.copy_tier.lock();
            self.bind()?;
            let tier = self.copy_tier_mut(&mut tier)?;
            let event = self.take_copy_event(tier)?;
            let stream = tier.stream.raw as CUstream;
            let setup = timing.map(|t| t.elapsed());
            let enqueued = std::cell::Cell::new(None);
            let (result, fence) = submit_copy_batch(
                copies.len(),
                |i| {
                    let copy = copies[i];
                    if let Some(rect) = staging_copy_rect(copy, export, self.max_copy_pitch) {
                        // SAFETY: the descriptor covers exactly the planned live spans;
                        // their owners remain retained through the batch fence.
                        unsafe { (self.api.cuMemcpy3DAsync_v2)(&rect, stream) }
                    } else {
                        // SAFETY: same registered host/device owners as the pitched route.
                        // Geometry ineligible for one rectangle stays linear and ordered.
                        for row in 0..copy.rows {
                            let host = copy.host + copy.bytes * u64::from(row);
                            let device = copy.device + copy.pitch as u64 * u64::from(row);
                            let rc = unsafe {
                                if export {
                                    (self.api.cuMemcpyDtoHAsync_v2)(
                                        host as *mut c_void,
                                        device,
                                        copy.bytes as usize,
                                        stream,
                                    )
                                } else {
                                    (self.api.cuMemcpyHtoDAsync_v2)(
                                        device,
                                        host as *const c_void,
                                        copy.bytes as usize,
                                        stream,
                                    )
                                }
                            };
                            if rc != 0 {
                                return rc;
                            }
                        }
                        0
                    }
                },
                || {
                    enqueued.set(timing.map(|t| t.elapsed()));
                    self.finish_copy_fence(tier, CopyDir::Spill, event, "CUDA staging batch")
                },
                |rc| self.check(rc, "CUDA staging batch enqueue"),
            );
            queued = result;
            if let (Some(start), Some(planned), Some(setup), Some(enqueued)) =
                (timing, planned, setup, enqueued.get())
            {
                tracing::debug!(
                    export,
                    plan_ms = planned.as_secs_f64() * 1e3,
                    setup_ms = (setup - planned).as_secs_f64() * 1e3,
                    enqueue_ms = (enqueued - setup).as_secs_f64() * 1e3,
                    fence_ms = (start.elapsed() - enqueued).as_secs_f64() * 1e3,
                    "CUDA staging submission phases"
                );
            }
            tracing::debug!(
                spans = spans.len(),
                export,
                events = 1,
                commands = copies
                    .iter()
                    .map(
                        |&c| if staging_copy_rect(c, export, self.max_copy_pitch).is_some() {
                            1
                        } else {
                            c.rows as usize
                        }
                    )
                    .sum::<usize>(),
                "CUDA staging batch"
            );
            fence
        });
        match fence {
            Ok(fence) => (Some(fence), queued),
            Err(error) => (previous, queued.and(Err(error))),
        }
    }

    fn stage_wait(&self, fence: u64) -> Result<()> {
        self.stage_fences.wait(
            fence,
            |f| crate::memory::vmm::VmmOps::fence_wait(self, f),
            |f| crate::memory::vmm::VmmOps::fence_done(self, f),
        )
    }
}

impl crate::memory::vmm::VmmOps for CudaBackend {
    fn allocation_provenance(
        &self,
        va: u64,
        bytes: u64,
    ) -> Option<super::provenance::MemoryRegion> {
        self.vmm_provenance.lock().region(va, bytes)
    }

    fn granularity(&self) -> Result<u64> {
        self.bind()?;
        let prop = self.vmm_prop();
        let mut g = 0usize;
        // SAFETY: out-pointer + prop transcribed from cuda.h.
        self.check(
            unsafe {
                (self.api.cuMemGetAllocationGranularity)(
                    &mut g,
                    &prop,
                    MEM_ALLOC_GRANULARITY_RECOMMENDED,
                )
            },
            "cuMemGetAllocationGranularity",
        )?;
        Ok(g as u64)
    }

    fn reserve(&self, bytes: u64) -> Result<u64> {
        self.bind()?;
        let mut va: CUdeviceptr = 0;
        // SAFETY: out-pointer; no alignment/fixed-address request.
        self.check(
            unsafe { (self.api.cuMemAddressReserve)(&mut va, bytes as usize, 0, 0, 0) },
            "cuMemAddressReserve",
        )?;
        Ok(va)
    }

    fn address_free(&self, va: u64, bytes: u64) {
        // SAFETY: va/bytes from a prior reserve; freed exactly once (pool
        // contract). Infallible teardown path — log, don't propagate.
        let rc = unsafe {
            let _ = bind_context(&self.api, self.ctx, self.freer.context_id);
            (self.api.cuMemAddressFree)(va, bytes as usize)
        };
        if rc != 0 {
            if self.is_poisoned() {
                tracing::debug!(rc, va, bytes, "cuMemAddressFree failed (context poisoned)");
            } else {
                tracing::warn!(rc, va, bytes, "cuMemAddressFree failed");
            }
        }
    }

    fn create(&self, bytes: u64) -> Result<u64> {
        self.bind()?;
        let prop = self.vmm_prop();
        let mut provenance = self.vmm_provenance.lock();
        let mut h = 0u64;
        // SAFETY: out-pointer; bytes is a granularity multiple (pool contract).
        let rc = unsafe { (self.api.cuMemCreate)(&mut h, bytes as usize, &prop, 0) };
        self.check(rc, "cuMemCreate")?;
        provenance.created(h, bytes);
        self.invalidate_mem_info_cache();
        Ok(h)
    }

    fn release(&self, handle: u64) {
        let mut provenance = self.vmm_provenance.lock();
        provenance.released(handle);
        // SAFETY: handle from create, released exactly once (pool refcount).
        let rc = unsafe {
            let _ = bind_context(&self.api, self.ctx, self.freer.context_id);
            (self.api.cuMemRelease)(handle)
        };
        if rc != 0 {
            if self.is_poisoned() {
                tracing::debug!(rc, handle, "cuMemRelease failed (context poisoned)");
            } else {
                tracing::warn!(rc, handle, "cuMemRelease failed");
            }
        }
        self.invalidate_mem_info_cache();
    }

    fn map(&self, va: u64, bytes: u64, handle: u64) -> Result<()> {
        self.bind()?;
        let mut provenance = self.vmm_provenance.lock();
        // SAFETY: va range inside a reservation, handle live, offset 0 —
        // multi-map of one handle into several ranges is legal (probe [2]).
        self.check(
            unsafe { (self.api.cuMemMap)(va, bytes as usize, 0, handle, 0) },
            "cuMemMap",
        )
        .map_err(|e| {
            RuntimeError::Device(format!("{e} (va={va:#x} bytes={bytes} handle={handle:#x})"))
        })?;
        provenance.mapped(va, bytes, handle);
        Ok(())
    }

    fn unmap(&self, va: u64, bytes: u64) {
        let mut provenance = self.vmm_provenance.lock();
        provenance.unmapped(va, bytes);
        // SAFETY: exactly the mapped range (pool contract).
        let rc = unsafe {
            let _ = bind_context(&self.api, self.ctx, self.freer.context_id);
            (self.api.cuMemUnmap)(va, bytes as usize)
        };
        if rc != 0 {
            if self.is_poisoned() {
                tracing::debug!(rc, va, bytes, "cuMemUnmap failed (context poisoned)");
            } else {
                tracing::warn!(rc, va, bytes, "cuMemUnmap failed");
            }
        }
    }

    fn set_access(&self, va: u64, bytes: u64) -> Result<()> {
        self.set_access_batch(&[(va, bytes)])
    }

    fn set_access_batch(&self, ranges: &[(u64, u64)]) -> Result<()> {
        if ranges.is_empty() {
            return Ok(());
        }
        self.bind()?;
        let desc = CUmemAccessDesc {
            location: CUmemLocation {
                type_: MEM_LOCATION_TYPE_DEVICE,
                id: self.device_ordinal as i32,
            },
            flags: MEM_ACCESS_FLAGS_PROT_READWRITE,
        };
        for &(va, bytes) in ranges {
            // SAFETY: range fully mapped (pool maps before granting access).
            self.check(
                unsafe { (self.api.cuMemSetAccess)(va, bytes as usize, &desc, 1) },
                "cuMemSetAccess",
            )?;
        }
        Ok(())
    }

    fn alloc(&self, bytes: u64) -> Result<u64> {
        self.bind()?;
        let t0 = crate::config::RuntimeConfig::get()
            .pf_packlog
            .then(std::time::Instant::now);
        let mut dptr: CUdeviceptr = 0;
        // SAFETY: out-pointer to a device allocation (store chunks, tables).
        let rc = unsafe { (self.api.cuMemAlloc_v2)(&mut dptr, bytes as usize) };
        self.check(rc, "cuMemAlloc(vmm)")
            // CUDA_ERROR_OUT_OF_MEMORY is memory pressure, not a fault: the pool evicts
            // and retries on `Oom` only.
            .map_err(|e| match e.device_code() {
                Some(2) => RuntimeError::Oom(e.to_string()),
                _ => e,
            })?;
        self.vmm_provenance.lock().allocated(dptr, bytes);
        self.invalidate_mem_info_cache();
        if let Some(t0) = t0 {
            eprintln!(
                "PACKLOG SNAPALLOC bytes={bytes} us={}",
                t0.elapsed().as_micros()
            );
        }
        Ok(dptr)
    }

    fn free_bytes(&self) -> Option<u64> {
        self.cached_mem_info().ok().map(|(free, _)| free)
    }

    fn quiesce(&self) -> Result<()> {
        self.synchronize()
    }

    fn free(&self, va: u64) {
        let t0 = crate::config::RuntimeConfig::get()
            .pf_packlog
            .then(std::time::Instant::now);
        let mut provenance = self.vmm_provenance.lock();
        provenance.freed(va);
        // SAFETY: va from VmmOps::alloc, freed exactly once (pool contract).
        let rc = unsafe {
            let _ = bind_context(&self.api, self.ctx, self.freer.context_id);
            (self.api.cuMemFree_v2)(va)
        };
        self.invalidate_mem_info_cache();
        if rc != 0 {
            if self.is_poisoned() {
                tracing::debug!(rc, va, "cuMemFree(vmm) failed (context poisoned)");
            } else {
                tracing::warn!(rc, va, "cuMemFree(vmm) failed");
            }
        }
        if let Some(t0) = t0 {
            eprintln!("PACKLOG SNAPFREE us={}", t0.elapsed().as_micros());
        }
    }

    fn copy_dtod(&self, dst: u64, src: u64, bytes: u64) -> Result<()> {
        self.memcpy_dtod(dst, src, bytes)
    }

    fn pool_take(&self) -> Vec<(u64, u64)> {
        std::mem::take(&mut *self.slab_pool.lock())
    }

    fn pool_put(&self, mut chunks: Vec<(u64, u64)>) {
        self.slab_pool.lock().append(&mut chunks);
    }

    fn pool_bytes(&self) -> u64 {
        self.slab_pool.lock().iter().map(|&(_, b)| b).sum()
    }

    fn pool_trim(&self, keep_bytes: u64) -> u64 {
        // Collect victims under the lock, release outside it — cuMemRelease
        // re-binds the context and can take ms-class time per chunk.
        let victims = {
            let mut pool = self.slab_pool.lock();
            let mut held: u64 = pool.iter().map(|&(_, b)| b).sum();
            let mut victims = Vec::new();
            while held > keep_bytes {
                let Some((h, b)) = pool.pop() else { break };
                held -= b;
                victims.push((h, b));
            }
            victims
        };
        let mut released = 0u64;
        for &(h, b) in &victims {
            crate::memory::vmm::VmmOps::release(self, h);
            released += b;
        }
        released
    }

    /// Device-mapped as well as pinned: a kernel reads a host-resident KV block in place (under
    /// unified addressing the device pointer is the host pointer). The pages are faulted in by
    /// an anonymous populated mapping first and registered after: `cuMemHostAlloc` does the
    /// faulting (page reclaim, zeroing) under the driver lock, and one 8 MiB chunk took up to
    /// 247 ms on a box whose page cache had to give way while every CUDA call of the engine
    /// thread waited behind it.
    fn host_tier_alloc(&self, bytes: u64) -> Result<u64> {
        let len = bytes as usize;
        // Fault pages outside the CUDA context lock; on Linux with a known GPU NUMA node or
        // large pre-pin regions (`>= 64 MiB`), map unpopulated, apply best-effort `MPOL_PREFERRED`
        // `mbind` to the GPU's PCIe socket, and fault pages in parallel before `cuMemHostRegister`.
        #[cfg(target_os = "linux")]
        let parallel_fault = self.numa_node.is_some() || len >= (64 << 20);
        #[cfg(not(target_os = "linux"))]
        let parallel_fault = false;
        let flags = if parallel_fault {
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS
        } else {
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_POPULATE
        };
        // SAFETY: a fresh anonymous private mapping; MAP_FAILED is checked.
        let p = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ | libc::PROT_WRITE,
                flags,
                -1,
                0,
            )
        };
        if p == libc::MAP_FAILED {
            return Err(RuntimeError::Oom(format!(
                "vmm host tier: mmap({bytes}): {}",
                std::io::Error::last_os_error()
            )));
        }
        #[cfg(target_os = "linux")]
        if parallel_fault {
            if let Some(node) = self.numa_node {
                if node < 64 {
                    const MPOL_PREFERRED: libc::c_ulong = 1;
                    let mask: libc::c_ulong = 1u64 << node;
                    // Best-effort: restricted containers or tight local sockets fall back cleanly.
                    unsafe {
                        let _ = libc::syscall(
                            libc::SYS_mbind,
                            p,
                            len,
                            MPOL_PREFERRED,
                            &mask as *const libc::c_ulong,
                            65 as libc::c_ulong,
                            0 as libc::c_uint,
                        );
                    }
                }
            }
            let base = p as usize;
            let threads = if len >= (64 << 20) { 4 } else { 1 };
            let stride = 4096usize;
            if threads == 1 {
                let mut off = 0usize;
                while off < len {
                    // SAFETY: `base + off` is inside the fresh `len`-byte writable mapping.
                    unsafe { std::ptr::write_volatile((base + off) as *mut u8, 0) };
                    off += stride;
                }
            } else {
                let slice_len = (len / threads) & !(stride - 1);
                std::thread::scope(|s| {
                    for t in 0..threads {
                        let lo = t * slice_len;
                        let hi = if t + 1 == threads {
                            len
                        } else {
                            lo + slice_len
                        };
                        s.spawn(move || {
                            let mut off = lo;
                            while off < hi {
                                // SAFETY: disjoint `[lo, hi)` ranges inside the fresh mapping.
                                unsafe { std::ptr::write_volatile((base + off) as *mut u8, 0) };
                                off += stride;
                            }
                        });
                    }
                });
            }
        }
        // SAFETY: `p` is the `len`-byte mapping above; on every error path it is unmapped once.
        let registered = self.bind().and_then(|()| {
            self.check(
                unsafe {
                    (self.api.cuMemHostRegister_v2)(
                        p,
                        len,
                        MEMHOSTREGISTER_PORTABLE | MEMHOSTREGISTER_DEVICEMAP,
                    )
                },
                "cuMemHostRegister(vmm host tier)",
            )
        });
        if let Err(e) = registered {
            unsafe { libc::munmap(p, len) };
            return Err(e);
        }
        let mut dp: CUdeviceptr = 0;
        // SAFETY: `p` is registered; out-pointer for the device address.
        let rc = unsafe { (self.api.cuMemHostGetDevicePointer_v2)(&mut dp, p, 0) };
        if rc != 0 || dp != p as u64 {
            // SAFETY: registered and mapped above, released once here.
            unsafe {
                let _ = (self.api.cuMemHostUnregister)(p);
                libc::munmap(p, len);
            }
            return Err(RuntimeError::Device(format!(
                "vmm host tier: registered memory is not device-addressable at its host address (rc={rc})"
            )));
        }
        Ok(p as u64)
    }

    fn host_tier_free(&self, ptr: u64, bytes: u64) {
        // SAFETY: ptr/bytes from `host_tier_alloc`, released exactly once (pool contract).
        let rc = unsafe {
            let _ = bind_context(&self.api, self.ctx, self.freer.context_id);
            let rc = (self.api.cuMemHostUnregister)(ptr as *mut c_void);
            libc::munmap(ptr as *mut c_void, bytes as usize);
            rc
        };
        if rc != 0 {
            if self.is_poisoned() {
                tracing::debug!(
                    rc,
                    bytes,
                    "cuMemHostUnregister(vmm host tier) failed (context poisoned)"
                );
            } else {
                tracing::warn!(rc, bytes, "cuMemHostUnregister(vmm host tier) failed");
            }
        }
    }

    fn copy_dtoh_async(&self, host_ptr: u64, va: u64, bytes: u64) -> Result<u64> {
        self.bind()?;
        let mut tier = self.copy_tier.lock();
        let tier = self.copy_tier_mut(&mut tier)?;
        // SAFETY: `va` stays allocated until the fence retires (`memory/vmm.rs`,
        // `SnapStore::Spilling`); `host_ptr` is inside a pinned tier chunk of at least `bytes`.
        self.copy_fenced(
            tier,
            CopyDir::Spill,
            "cuMemcpyDtoHAsync(vmm spill)",
            |s| unsafe {
                (self.api.cuMemcpyDtoHAsync_v2)(host_ptr as *mut c_void, va, bytes as usize, s)
            },
        )
    }

    fn copy_htod_async(&self, va: u64, host_ptr: u64, bytes: u64) -> Result<u64> {
        self.bind()?;
        let mut tier = self.copy_tier.lock();
        let tier = self.copy_tier_mut(&mut tier)?;
        // SAFETY: `va` is a live `bytes`-long device allocation nothing reads before the fence
        // (`memory/kv_store.rs`, `Where::Restoring`); `host_ptr` is inside a pinned tier chunk of
        // at least `bytes` that stays until the fence retires.
        self.copy_fenced(
            tier,
            CopyDir::Restore,
            "cuMemcpyHtoDAsync(kv store restore)",
            |s| unsafe {
                (self.api.cuMemcpyHtoDAsync_v2)(va, host_ptr as *const c_void, bytes as usize, s)
            },
        )
    }

    fn copy_dtoh_batch_async(&self, copies: &[(u64, u64, u64)]) -> Result<u64> {
        self.bind()?;
        let runs = coalesce_copy_runs(copies);
        let mut tier = self.copy_tier.lock();
        let tier = self.copy_tier_mut(&mut tier)?;
        self.copy_fenced(
            tier,
            CopyDir::Spill,
            "cuMemcpyDtoHAsync(kv store batch spill)",
            |s| {
                for &(host_ptr, va, bytes) in &runs {
                    // SAFETY: `va` stays allocated until the batch fence retires; `host_ptr` is
                    // inside a pinned tier chunk of at least `bytes`.
                    let rc = unsafe {
                        (self.api.cuMemcpyDtoHAsync_v2)(
                            host_ptr as *mut c_void,
                            va,
                            bytes as usize,
                            s,
                        )
                    };
                    if rc != 0 {
                        return rc;
                    }
                }
                0
            },
        )
    }

    fn copy_htod_batch_async(&self, copies: &[(u64, u64, u64)]) -> Result<u64> {
        self.bind()?;
        let runs = coalesce_copy_runs(copies);
        let mut tier = self.copy_tier.lock();
        let tier = self.copy_tier_mut(&mut tier)?;
        self.copy_fenced(
            tier,
            CopyDir::Restore,
            "cuMemcpyHtoDAsync(kv store batch restore)",
            |s| {
                for &(va, host_ptr, bytes) in &runs {
                    // SAFETY: `va` is a live device allocation nothing reads before the batch
                    // fence; `host_ptr` is inside a pinned tier chunk kept until the fence retires.
                    let rc = unsafe {
                        (self.api.cuMemcpyHtoDAsync_v2)(
                            va,
                            host_ptr as *const c_void,
                            bytes as usize,
                            s,
                        )
                    };
                    if rc != 0 {
                        return rc;
                    }
                }
                0
            },
        )
    }

    fn fence_done(&self, fence: u64) -> Result<bool> {
        let mut tier = self.copy_tier.lock();
        let Some(tier) = tier.as_mut() else {
            return Err(RuntimeError::Rejected("vmm spill: no copy stream".into()));
        };
        if tier.failed.contains(&fence) {
            return Err(RuntimeError::Device("vmm spill: unfenced copy".into()));
        }
        let Some(event) = tier.events.get(&fence) else {
            return Err(RuntimeError::Device("vmm spill: unknown fence".into()));
        };
        if !self.event_query(event)? {
            return Ok(false);
        }
        let event = tier.events.remove(&fence).expect("checked above");
        tier.spare.push(event);
        Ok(true)
    }

    fn fence_wait(&self, fence: u64) -> Result<()> {
        let event = {
            let mut tier = self.copy_tier.lock();
            let Some(tier) = tier.as_mut() else {
                return Err(RuntimeError::Rejected("vmm spill: no copy stream".into()));
            };
            let Some(event) = tier.events.remove(&fence) else {
                return Err(RuntimeError::Device("vmm spill: unknown fence".into()));
            };
            if tier.failed.remove(&fence) {
                // Never recorded: not reused.
                drop(event);
                return Err(RuntimeError::Device("vmm spill: unfenced copy".into()));
            }
            event
        };
        // Synchronize outside `copy_tier` so blocking waits never stall engine-thread
        // `fence_wait_on`, concurrent spills, or restores.
        let done = self.event_synchronize(&event);
        if let Some(tier) = self.copy_tier.lock().as_mut() {
            tier.spare.push(event);
        }
        done
    }

    /// Synchronous by design: from pinned memory `cuMemcpyHtoD` returns once the DMA
    /// completed, so the engine's next operation on `va` (its own non-blocking stream) reads
    /// the restored bytes without a cross-stream event.
    fn copy_htod(&self, va: u64, host_ptr: u64, bytes: u64) -> Result<()> {
        self.bind()?;
        // SAFETY: `va` is a live `bytes`-long device allocation from `alloc`; `host_ptr` is
        // inside a pinned tier chunk of at least `bytes`.
        self.check(
            unsafe { (self.api.cuMemcpyHtoD_v2)(va, host_ptr as *const c_void, bytes as usize) },
            "cuMemcpyHtoD(vmm restore)",
        )
    }

    fn copy_dtod_batch_sync(&self, copies: &[(u64, u64, u64)]) -> Result<()> {
        self.bind()?;
        let runs = coalesce_copy_runs(copies);
        let mut guard = self.dtod_stream.lock();
        if guard.is_none() {
            *guard = Some(self.stream_create()?);
        }
        let dtod = guard.as_ref().expect("set above");
        let mut queued = Ok(());
        for &(dst, src, bytes) in &runs {
            // SAFETY: both ranges are live `bytes`-long device allocations from `alloc` that no
            // stream touches until this returns (store contract); the copies are drained below.
            queued = self.check(
                unsafe {
                    (self.api.cuMemcpyDtoDAsync_v2)(dst, src, bytes as usize, dtod.raw as CUstream)
                },
                "cuMemcpyDtoDAsync(kv store compaction)",
            );
            if queued.is_err() {
                break;
            }
        }
        // Drained on every exit: the caller hands the destination slots out again as soon as
        // this returns, including after a failed enqueue with earlier copies still in flight.
        let drained = self.check(
            unsafe { (self.api.cuStreamSynchronize)(dtod.raw as CUstream) },
            "cuStreamSynchronize(kv store compaction)",
        );
        queued.and(drained)
    }
}

impl CudaBackend {
    /// Page-lock a caller-owned, page-aligned host mapping (shared between processes) and map
    /// it for device access; returns its device address. Pair with [`Self::host_unregister`].
    ///
    /// # Safety
    /// `p..p+len` must stay mapped until `host_unregister(p)`.
    pub unsafe fn host_register_shared(&self, p: *mut u8, len: usize) -> Result<u64> {
        self.bind()?;
        self.check(
            unsafe {
                (self.api.cuMemHostRegister_v2)(
                    p.cast(),
                    len,
                    MEMHOSTREGISTER_PORTABLE | MEMHOSTREGISTER_DEVICEMAP,
                )
            },
            "cuMemHostRegister(rank group)",
        )?;
        let mut dp: CUdeviceptr = 0;
        // SAFETY: `p` is registered above; out-pointer for its device address.
        let rc = unsafe { (self.api.cuMemHostGetDevicePointer_v2)(&mut dp, p.cast(), 0) };
        if let Err(e) = self.check(rc, "cuMemHostGetDevicePointer(rank group)") {
            // SAFETY: registered above, released once.
            unsafe { (self.api.cuMemHostUnregister)(p.cast()) };
            return Err(e);
        }
        Ok(dp)
    }

    /// Undo [`Self::host_register_shared`].
    ///
    /// # Safety
    /// `p` was registered by `host_register_shared` and no device work still uses it.
    pub unsafe fn host_unregister(&self, p: *mut u8) {
        if self.bind().is_ok() {
            // SAFETY: per the contract.
            unsafe { (self.api.cuMemHostUnregister)(p.cast()) };
        }
    }

    pub(crate) fn prepare_staging(&self) -> Result<()> {
        self.bind()?;
        let mut tier = self.copy_tier.lock();
        let tier = self.copy_tier_mut(&mut tier)?;
        if tier.spare.is_empty() {
            tier.spare.push(self.event_create(false)?);
        }
        Ok(())
    }

    fn copy_tier_mut<'a>(&self, tier: &'a mut Option<CopyTier>) -> Result<&'a mut CopyTier> {
        if tier.is_none() {
            *tier = Some(CopyTier {
                stream: self.stream_create()?,
                htod: self.stream_create()?,
                events: FxHashMap::default(),
                spare: Vec::new(),
                failed: Default::default(),
            });
        }
        Ok(tier.as_mut().expect("set above"))
    }

    /// Submit one copy on the tier's `dir` stream and fence it; the fence is the recorded
    /// event's handle.
    fn copy_fenced(
        &self,
        tier: &mut CopyTier,
        dir: CopyDir,
        what: &str,
        submit: impl FnOnce(CUstream) -> CUresult,
    ) -> Result<u64> {
        let stream = match dir {
            CopyDir::Spill => tier.stream.raw,
            CopyDir::Restore => tier.htod.raw,
        };
        // The event first: once the copy is submitted every failure must still name it.
        let event = self.take_copy_event(tier)?;
        if let Err(error) = self.check(submit(stream as CUstream), what) {
            tier.spare.push(event);
            return Err(error);
        }
        self.finish_copy_fence(tier, dir, event, what)
    }

    fn take_copy_event(&self, tier: &mut CopyTier) -> Result<CudaEvent> {
        match tier.spare.pop() {
            Some(event) => Ok(event),
            None => self.event_create(false),
        }
    }

    fn finish_copy_fence(
        &self,
        tier: &mut CopyTier,
        dir: CopyDir,
        event: CudaEvent,
        what: &str,
    ) -> Result<u64> {
        let stream = match dir {
            CopyDir::Spill => &tier.stream,
            CopyDir::Restore => &tier.htod,
        };
        let fence = event.raw as u64;
        record_copy_event(
            event,
            fence,
            &mut tier.events,
            &mut tier.spare,
            &mut tier.failed,
            |event| self.event_record(event, stream),
            || self.stream_synchronize(stream),
            what,
        )
    }

    /// Order `stream` after the copy behind `fence` without blocking the host; the fence stays
    /// for [`VmmOps::fence_done`] to retire.
    pub fn fence_wait_on(&self, fence: u64, stream: &CudaStream) -> Result<()> {
        let mut tier = self.copy_tier.lock();
        let Some(tier) = tier.as_mut() else {
            return Err(RuntimeError::Rejected(
                "vmm copy tier: no copy stream".into(),
            ));
        };
        if tier.failed.contains(&fence) {
            return Err(RuntimeError::Device("vmm copy tier: unfenced copy".into()));
        }
        let Some(event) = tier.events.get(&fence) else {
            return Err(RuntimeError::Device("vmm copy tier: unknown fence".into()));
        };
        // SAFETY: live stream and event handles.
        self.check(
            unsafe {
                (self.api.cuStreamWaitEvent)(stream.raw as CUstream, event.raw as CUevent, 0)
            },
            "cuStreamWaitEvent(kv store restore)",
        )
    }
}

impl Drop for CudaBackend {
    /// Unload any modules still registered. The primary-context release lives
    /// in `CudaFreer::drop` — it must wait for the last owned `DeviceMem`,
    /// which may outlive the backend. Errors are logged, not propagated.
    fn drop(&mut self) {
        // SAFETY: handles from cuModuleLoadData; the map is drained so each
        // is unloaded exactly once. Pooled slab chunks (PLOW_SLAB_KEEP) are
        // released here — the pool's whole point is to outlive engines, so
        // the backend is its terminal owner.
        let poisoned = self.is_poisoned();
        unsafe {
            bind_context(&self.api, self.ctx, self.freer.context_id);
            for (id, raw) in self.modules.lock().drain() {
                let rc = (self.api.cuModuleUnload)(raw as CUmodule);
                if rc != 0 {
                    if poisoned {
                        tracing::debug!(
                            id,
                            rc,
                            "cuModuleUnload at backend drop (context poisoned)"
                        );
                    } else {
                        tracing::warn!(id, rc, "cuModuleUnload at backend drop");
                    }
                }
            }
            for (h, bytes) in self.slab_pool.lock().drain(..) {
                let rc = (self.api.cuMemRelease)(h);
                if rc != 0 {
                    if poisoned {
                        tracing::debug!(rc, handle = h, bytes, "cuMemRelease at backend drop");
                    } else {
                        tracing::warn!(rc, handle = h, bytes, "cuMemRelease at backend drop");
                    }
                }
            }
        }
    }
}

impl Backend for CudaBackend {
    fn class(&self) -> ExecutorClass {
        ExecutorClass::SmNv
    }
    fn coherent_host_dma(&self) -> bool {
        self.coherent_host_dma
    }
    fn vendor(&self) -> Option<hwspec::Vendor> {
        Some(hwspec::Vendor::Nvidia)
    }
    /// NVIDIA reports a compute capability, not an arch string, so the ISA key
    /// is synthesised: `(9,0) -> sm_90a`. `cuDeviceGetName` gives a marketing
    /// name ("NVIDIA H100 80GB HBM3") that does not match a registry key, so the
    /// SKU comes from the capability + SM count + capacity, as on AMD.
    fn fingerprint(&self) -> Option<hwspec::isa::HardwareFingerprint> {
        let (major, minor) = self.compute_capability();
        let arch = format!("sm_{major}{minor}");
        let total = self.mem_info().ok().map(|(_, total)| total).unwrap_or(0);
        let driver = format!(
            "cuda-{}.{}",
            self.driver_version / 1000,
            (self.driver_version % 1000) / 10
        );
        // `sm_90` is spelled `sm_90a` as an ISA level; likewise 12.0 -> sm_120a.
        hwspec::isa::HardwareFingerprint::from_live(&arch, self.sm_count, total, Some(driver))
            .or_else(|| {
                hwspec::isa::HardwareFingerprint::from_live(
                    &format!("{arch}a"),
                    self.sm_count,
                    total,
                    None,
                )
            })
    }
    fn enumerate(&self) -> Vec<ExecutorTarget> {
        // One executor per SM: the persistent interpreter runs one 256-thread
        // block per SM (8 worker warps), and the compiler partitions packets
        // across exactly this many streams.
        (0..self.sm_count)
            .map(|i| ExecutorTarget {
                class: ExecutorClass::SmNv,
                instance_id: i,
                wave_width: self.warp_size,
                worker_count: 256 / self.warp_size,
                shmem_bytes: self.smem_optin,
                opcode_mask: !0,
            })
            .collect()
    }
    fn alloc(&self, _device: u8, bytes: u64) -> Result<DeviceMem> {
        self.bind()?;
        let mut dptr: CUdeviceptr = 0;
        // SAFETY: out-pointer to a device allocation.
        self.check(
            unsafe { (self.api.cuMemAlloc_v2)(&mut dptr, bytes as usize) },
            "cuMemAlloc",
        )?;
        // Owned: freed on Drop through the freer (which pins ctx + library).
        Ok(DeviceMem::owned(dptr, bytes, self.freer.clone()))
    }
    fn upload(&self, dst: &DeviceMem, off: u64, src: &[u8]) -> Result<()> {
        if off + src.len() as u64 > dst.len {
            return Err(RuntimeError::Device(format!(
                "upload out of range: off {off} + {} > {}",
                src.len(),
                dst.len
            )));
        }
        self.memcpy_htod(dst.base + off, src)
    }
    fn download(&self, src: &DeviceMem, off: u64, dst: &mut [u8]) -> Result<()> {
        if off + dst.len() as u64 > src.len {
            return Err(RuntimeError::Device(format!(
                "download out of range: off {off} + {} > {}",
                dst.len(),
                src.len
            )));
        }
        self.memcpy_dtoh(dst, src.base + off)
    }
    fn module_load(&self, image: &[u8]) -> Result<Module> {
        // Empty image: the placeholder module `ExecutorSet::bringup` asks for
        // before any real cubin exists. Real modules are loaded by the engine.
        if image.is_empty() {
            return Ok(Module { id: 0 });
        }
        self.bind()?;
        let mut m: CUmodule = std::ptr::null_mut();
        // SAFETY: image is a complete cubin/fatbin byte image.
        self.check(
            unsafe { (self.api.cuModuleLoadData)(&mut m, image.as_ptr() as *const c_void) },
            "cuModuleLoadData",
        )
        .map_err(|e| {
            // The classic version trap reads as an opaque INVALID_IMAGE: state
            // the driver's ceiling so it diagnoses itself (the sm90a build
            // script's header documents exactly this failure).
            RuntimeError::Device(format!(
                "{e} — this driver supports CUDA {}.{} at most; a cubin built by a \
                 newer nvcc fails here with CUDA_ERROR_INVALID_IMAGE. Rebuild the \
                 cubin with a toolkit the driver accepts (PLOW_NVCC), or upgrade \
                 the driver.",
                self.driver_version / 1000,
                (self.driver_version % 1000) / 10
            ))
        })?;
        let id = self.next_module.fetch_add(1, Ordering::Relaxed);
        self.modules.lock().insert(id, m as usize);
        self.module_images.lock().insert(id, image.to_vec());
        LOAD_SCOPE.with(|s| {
            if let Some(ids) = s.borrow_mut().as_mut() {
                ids.push(id);
            }
        });
        Ok(Module { id })
    }
    fn launch_persistent(&self, module: &Module, _cfg: LaunchCfg) -> Result<()> {
        // The persistent interpreter is launched per token step through
        // `launch_cooperative` (the harness-proven sequence); the bringup-time
        // placeholder module has nothing to launch.
        if module.id == 0 {
            return Ok(());
        }
        Err(RuntimeError::Device(
            "launch_persistent: use launch_cooperative for real modules".into(),
        ))
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn unretired_work_preserves_driver_details_and_forces_quarantine() {
        let original = crate::DeviceErrorInfo {
            operation: "cuStreamSynchronize".into(),
            code: 1,
            name: "CUDA_ERROR_INVALID_VALUE".into(),
            fatal: false,
        };
        let error = crate::RuntimeError::DeviceFault {
            info: original.clone(),
        };
        let info = super::unretired_work(&error);
        assert!(info.fatal);
        assert_eq!(info.code, original.code);
        assert_eq!(info.operation, original.operation);
        assert_eq!(info.name, original.name);
        let info = super::unretired_work(&crate::RuntimeError::Msg("untyped drain".into()));
        assert!(info.fatal);
        assert_eq!(info.code, -1);
        assert!(info.name.contains("untyped drain"));
    }

    /// A capture holds only its own device's exclusion; the same device shares one.
    #[test]
    fn capture_exclusion_is_per_device() {
        let (a, b) = (super::capture_exclusion(0), super::capture_exclusion(1));
        assert!(std::sync::Arc::ptr_eq(&a, &super::capture_exclusion(0)));
        let capturing = b.write();
        assert!(
            a.try_read().is_some(),
            "a capture on device 1 blocked a synchronize on device 0"
        );
        assert!(super::capture_exclusion(1).try_read().is_none());
        drop(capturing);
    }

    use super::is_cuda_fatal;

    #[test]
    #[ignore = "requires a CUDA GPU and real driver"]
    fn pitched_snapshot_wrap_roundtrip_preserves_padding() -> crate::Result<()> {
        use super::CudaBackend;
        use crate::device::Backend;

        let be = CudaBackend::new(0)?;
        let stream = be.stream_create()?;
        let (ring, window, heads, guard) = (2048usize, 1024usize, 16usize, 37usize);
        for row_bytes in [4, 256, 512] {
            let pitch = ring * row_bytes + guard;
            let source: Vec<u8> = (0..guard + heads * pitch)
                .map(|i| (i.wrapping_mul(31) ^ (i >> 9) ^ (i >> 17)) as u8)
                .collect();
            let src = be.alloc(0, source.len() as u64)?;
            let dst = be.alloc(0, source.len() as u64)?;
            be.upload(&src, 0, &source)?;
            for boundary in [0usize, 32, 1024, 1056, 2048, 2080, 3072, 4096, 4128] {
                let width = window.min(boundary);
                let snap_pitch = width * row_bytes;
                let mut expected = vec![0xa5; guard * 2 + heads * snap_pitch];
                let mut restored = vec![0x5a; source.len()];
                for head in 0..heads {
                    for row in 0..width {
                        let physical = (boundary - width + row) % ring;
                        let s = guard + head * pitch + physical * row_bytes;
                        let d = guard + head * snap_pitch + row * row_bytes;
                        expected[d..d + row_bytes].copy_from_slice(&source[s..s + row_bytes]);
                        restored[s..s + row_bytes].copy_from_slice(&source[s..s + row_bytes]);
                    }
                }
                let snapshot = be.alloc(0, expected.len() as u64)?;
                be.upload(&snapshot, 0, &vec![0xa5; expected.len()])?;
                be.upload(&dst, 0, &vec![0x5a; source.len()])?;
                // Pageable uploads may still be queued on the default stream.
                be.synchronize()?;
                let start = (boundary - width) % ring;
                let first = width.min(ring - start);
                for (physical, logical, rows) in [(start, 0, first), (0, first, width - first)] {
                    let snapshot_range = (
                        snapshot.base + (guard + logical * row_bytes) as u64,
                        snap_pitch as u64,
                    );
                    be.memcpy_dtod_pitched_async(
                        snapshot_range,
                        (
                            src.base + (guard + physical * row_bytes) as u64,
                            pitch as u64,
                        ),
                        (rows * row_bytes) as u64,
                        heads as u32,
                        &stream,
                    )?;
                    be.memcpy_dtod_pitched_async(
                        (
                            dst.base + (guard + physical * row_bytes) as u64,
                            pitch as u64,
                        ),
                        snapshot_range,
                        (rows * row_bytes) as u64,
                        heads as u32,
                        &stream,
                    )?;
                }
                be.stream_synchronize(&stream)?;
                let mut actual = vec![0; expected.len()];
                be.download(&snapshot, 0, &mut actual)?;
                assert_eq!(
                    actual.iter().zip(&expected).position(|(a, b)| a != b),
                    None,
                    "snapshot row_bytes={row_bytes} boundary={boundary}"
                );
                actual.resize(source.len(), 0);
                be.download(&dst, 0, &mut actual)?;
                assert_eq!(
                    actual.iter().zip(&restored).position(|(a, b)| a != b),
                    None,
                    "restore row_bytes={row_bytes} boundary={boundary}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn fatal_classification_matches_the_driver_contract() {
        // Context-poisoning statuses.
        for rc in [4, 214, 700, 702, 709, 710, 714, 715, 716, 717, 718, 719] {
            assert!(is_cuda_fatal(rc), "CUresult {rc} must be fatal");
        }
        // Transient / rejection statuses that must NOT kill the engine.
        for rc in [2, 701, 720, 600, 1, 100] {
            assert!(!is_cuda_fatal(rc), "CUresult {rc} must not be fatal");
        }
    }
}

impl crate::exec::device_api::PinnedBuf for PinnedHost {
    fn as_slice(&self) -> &[u8] {
        PinnedHost::as_slice(self)
    }
    fn as_mut_slice(&mut self) -> &mut [u8] {
        PinnedHost::as_mut_slice(self)
    }
    fn len(&self) -> usize {
        PinnedHost::len(self)
    }
}

/// Pure forwarding: the concrete `CudaBackend` methods stay the NVIDIA path
/// `exec::gpu` calls today, so nothing on it changes shape or cost. This impl is
/// what lets engine code be written once against `D: EngineDevice` and be
/// monomorphised for CUDA and HSA alike (the HSA twin is in `device::hsa`).
impl crate::exec::device_api::EngineDevice for CudaBackend {
    type Stream = CudaStream;
    type Event = CudaEvent;
    type Pinned = PinnedHost;
    type Function = KernelFn;

    fn device_name(&self) -> &str {
        CudaBackend::device_name(self)
    }
    /// The interpreter profile tag `exec::gpu` keys on (`interpreter_profile`):
    /// the two shipped objects by name, anything else as `sm<major><minor>`.
    fn arch(&self) -> String {
        match self.compute_capability() {
            (9, 0) => "sm90a".into(),
            (12, 0) => "sm120".into(),
            (major, minor) => format!("sm{major}{minor}"),
        }
    }
    fn sm_count(&self) -> u32 {
        CudaBackend::sm_count(self)
    }

    fn alloc(&self, bytes: u64) -> Result<DeviceMem> {
        Backend::alloc(self, 0, bytes)
    }
    fn upload(&self, dst: &DeviceMem, off: u64, src: &[u8]) -> Result<()> {
        Backend::upload(self, dst, off, src)
    }
    fn download(&self, src: &DeviceMem, off: u64, dst: &mut [u8]) -> Result<()> {
        Backend::download(self, src, off, dst)
    }
    fn memcpy_htod(&self, dptr: u64, src: &[u8]) -> Result<()> {
        CudaBackend::memcpy_htod(self, dptr, src)
    }
    fn memcpy_dtod(&self, dst: u64, src: u64, bytes: u64) -> Result<()> {
        CudaBackend::memcpy_dtod(self, dst, src, bytes)
    }
    /// `cuMemcpyHtoD` accepts page-locked sources directly; pinning is not a
    /// separate step on CUDA, so both entry points are the same call.
    fn memcpy_htod_pinned(&self, dptr: u64, src: &[u8]) -> Result<()> {
        CudaBackend::memcpy_htod(self, dptr, src)
    }
    fn memcpy_dtoh_pinned(&self, dst: &mut [u8], dptr: u64) -> Result<()> {
        CudaBackend::memcpy_dtoh(self, dst, dptr)
    }
    fn host_alloc_pinned(&self, bytes: usize) -> Result<PinnedHost> {
        CudaBackend::host_alloc_pinned(self, bytes)
    }
    fn memset_d8(&self, dptr: u64, value: u8, n: usize) -> Result<()> {
        CudaBackend::memset_d8(self, dptr, value, n)
    }
    fn memset_d8_async(&self, dptr: u64, value: u8, n: usize, stream: &CudaStream) -> Result<()> {
        CudaBackend::memset_d8_async(self, dptr, value, n, stream)
    }
    unsafe fn memcpy_htod_async(&self, dptr: u64, src: &[u8], stream: &CudaStream) -> Result<()> {
        CudaBackend::memcpy_htod_async(self, dptr, src, stream)
    }
    unsafe fn memcpy_dtoh_async(
        &self,
        dst: &mut [u8],
        dptr: u64,
        stream: &CudaStream,
    ) -> Result<()> {
        CudaBackend::memcpy_dtoh_async(self, dst, dptr, stream)
    }

    fn stream_create(&self) -> Result<CudaStream> {
        CudaBackend::stream_create(self)
    }
    fn stream_synchronize(&self, stream: &CudaStream) -> Result<()> {
        CudaBackend::stream_synchronize(self, stream)
    }
    fn synchronize(&self) -> Result<()> {
        CudaBackend::synchronize(self)
    }
    fn event_create(&self, timing: bool) -> Result<CudaEvent> {
        CudaBackend::event_create(self, timing)
    }
    fn event_record(&self, event: &CudaEvent, stream: &CudaStream) -> Result<()> {
        CudaBackend::event_record(self, event, stream)
    }
    fn event_synchronize(&self, event: &CudaEvent) -> Result<()> {
        CudaBackend::event_synchronize(self, event)
    }
    fn event_elapsed_ms(&self, start: &CudaEvent, end: &CudaEvent) -> Result<f32> {
        CudaBackend::event_elapsed_ms(self, start, end)
    }

    fn module_load(&self, image: &[u8]) -> Result<Module> {
        Backend::module_load(self, image)
    }
    fn module_unload(&self, module: &Module) -> Result<()> {
        CudaBackend::module_unload(self, module)
    }
    fn get_function(&self, module: &Module, name: &str) -> Result<KernelFn> {
        CudaBackend::get_function(self, module, name)
    }
    fn module_global_zero(&self, module: &Module, name: &str, n: usize) -> Result<bool> {
        CudaBackend::module_global_zero(self, module, name, n)
    }
    fn module_global_u32(&self, module: &Module, name: &str) -> Result<Option<u32>> {
        CudaBackend::module_global_u32(self, module, name)
    }
    fn module_global_bytes(
        &self,
        module: &Module,
        name: &str,
        max: usize,
        out: &mut Vec<u8>,
    ) -> Result<bool> {
        CudaBackend::module_global_bytes(self, module, name, max, out)
    }

    fn set_max_dynamic_smem(&self, f: KernelFn, bytes: u32) -> Result<()> {
        CudaBackend::set_max_dynamic_smem(self, f, bytes)
    }
    fn occupancy_blocks_per_sm(&self, f: KernelFn, block: u32, smem: usize) -> Result<u32> {
        CudaBackend::occupancy_blocks_per_sm(self, f, block, smem)
    }
    /// One POD argument block, exactly the engine's `[&mut arg as *mut _]` form.
    fn launch_cooperative(
        &self,
        f: KernelFn,
        grid: u32,
        block: u32,
        smem_bytes: u32,
        args: &[u8],
        stream: Option<&CudaStream>,
    ) -> Result<()> {
        let mut params = [args.as_ptr() as *mut c_void];
        CudaBackend::launch_cooperative(self, f, grid, block, smem_bytes, &mut params, stream)
    }
    fn launch_kernel(
        &self,
        f: KernelFn,
        grid: u32,
        block: u32,
        smem_bytes: u32,
        args: &[u8],
        stream: Option<&CudaStream>,
    ) -> Result<()> {
        let mut params = [args.as_ptr() as *mut c_void];
        CudaBackend::launch_kernel(self, f, grid, block, smem_bytes, &mut params, stream)
    }
}
