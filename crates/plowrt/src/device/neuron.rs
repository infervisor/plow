//! AWS Neuron runtime (feature `neuron`): FFI to `libnrt.so.1`, `dlopen`ed like the CUDA and ROCr
//! drivers so a build runs on a machine without it.
//!
//! A NEFF is a whole compiled program, so this is not a [`super::Backend`]: there are no kernel
//! launches or packet streams, only tensors bound by name and programs run on them, blocking or
//! queued ([`Program::submit`]). A program that runs across cores is loaded and launched once per
//! core ([`Nrt::load_ranked`]).
//!
//! Every `unsafe` call here goes through a symbol resolved once in [`Nrt::open`] against the
//! signature in the SDK's `nrt.h`, with handles the runtime returned and live out-parameters, and
//! checks the returned status.

use std::ffi::{c_char, c_void, CString};
use std::path::Path;
use std::ptr::null_mut;
use std::sync::{Arc, OnceLock, Weak};

use parking_lot::{Condvar, Mutex, MutexGuard};
use plow_asset::neuron_packet::IN_PLACE;

use crate::{DeviceErrorInfo, Result, RuntimeError};

const NRT_FRAMEWORK_TYPE_NO_FW: i32 = 1;
const NRT_QUEUE_FULL: i32 = 7;
const NRT_TENSOR_PLACEMENT_DEVICE: i32 = 0;
/// libnrt stores a write of up to this many bytes straight into device memory (about 1 us); above it,
/// each write sets up a DMA (about 50 us).
const DIRECT_WRITE: usize = 4096;
/// Up to this size, direct pieces beat one DMA.
const PIECEWISE_WRITE: usize = 64 << 10;
const SONAMES: [&str; 2] = ["libnrt.so.1", "/opt/aws/neuron/lib/libnrt.so.1"];

/// The `NRT_STATUS` name for `rc` (`nrt_status.h`).
fn status_name(rc: i32) -> &'static str {
    match rc {
        0 => "NRT_SUCCESS",
        1 => "NRT_FAILURE",
        2 => "NRT_INVALID",
        3 => "NRT_INVALID_HANDLE",
        4 => "NRT_RESOURCE",
        5 => "NRT_TIMEOUT",
        6 => "NRT_HW_ERROR",
        7 => "NRT_QUEUE_FULL",
        9 => "NRT_LOAD_NOT_ENOUGH_NC",
        10 => "NRT_UNSUPPORTED_NEFF_VERSION",
        13 => "NRT_UNINITIALIZED",
        14 => "NRT_CLOSED",
        101 => "NRT_EXEC_UNIT_UNRECOVERABLE",
        1002 => "NRT_EXEC_BAD_INPUT",
        1003 => "NRT_EXEC_COMPLETED_WITH_NUM_ERR",
        1004 => "NRT_EXEC_COMPLETED_WITH_ERR",
        1005 => "NRT_EXEC_NC_BUSY",
        1006 => "NRT_EXEC_OOB",
        1200 => "NRT_EXEC_HW_ERR_COLLECTIVES",
        1201 => "NRT_EXEC_HW_ERR_HBM_UE",
        1202 => "NRT_EXEC_HW_ERR_NC_UE",
        1203 => "NRT_EXEC_HW_ERR_DMA_ABORT",
        1204 => "NRT_EXEC_SW_NQ_OVERFLOW",
        1205 => "NRT_EXEC_HW_ERR_REPAIRABLE_HBM_UE",
        _ => "NRT_STATUS_UNKNOWN",
    }
}

/// The version of libnrt's asynchronous calls. Older ones have the same names and other arguments.
const ASYNC: &std::ffi::CStr = c"NRT_3.0.0";

/// `lib`, if it has each of `calls` (NUL-terminated) in `version`.
fn with_versions<'a>(
    lib: libloading::Library,
    calls: impl IntoIterator<Item = &'a str>,
    version: &std::ffi::CStr,
) -> Result<libloading::Library> {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    {
        use libloading::os::unix::Library;
        let handle = Library::from(lib).into_raw();
        // SAFETY: a live handle, which `lib` owns again; the names end in NUL.
        let lib = unsafe { Library::from_raw(handle) };
        for call in calls {
            if unsafe { libc::dlvsym(handle, call.as_ptr().cast(), version.as_ptr()) }.is_null() {
                let (call, version) = (call.trim_end_matches('\0'), version.to_string_lossy());
                return Err(RuntimeError::Device(format!(
                    "this Neuron runtime (libnrt) has no {call} of {version}: plowrt needs a newer one"
                )));
            }
        }
        Ok(lib.into())
    }
    #[cfg(not(all(target_os = "linux", target_env = "gnu")))]
    {
        let _ = (calls.into_iter(), version);
        Ok(lib)
    }
}

macro_rules! nrt_api {
    ( $( $name:ident: fn($($arg:ty),*) $(-> $ret:ty)?; )+ ) => {
        struct Api {
            _lib: libloading::Library,
            $( $name: unsafe extern "C" fn($($arg),*) $(-> $ret)?, )+
        }

        impl Api {
            fn resolve(lib: libloading::Library) -> Result<Api> {
                let calls = [$( concat!(stringify!($name), "\0") ),+];
                let lib = with_versions(lib, calls.into_iter().filter(|c| c.starts_with("nrta_")), ASYNC)?;
                $(
                    let $name = *unsafe {
                        lib.get::<unsafe extern "C" fn($($arg),*) $(-> $ret)?>(
                            concat!(stringify!($name), "\0").as_bytes(),
                        )
                    }
                    .map_err(|e| RuntimeError::Device(format!("resolve {}: {e}", stringify!($name))))?;
                )+
                Ok(Api { _lib: lib, $( $name, )+ })
            }

            /// Every call succeeds and does nothing.
            #[cfg(test)]
            fn fake() -> Api {
                $(
                    unsafe extern "C" fn $name($(_: $arg),*) $(-> $ret)? {
                        Default::default()
                    }
                )+
                Api { _lib: libloading::os::unix::Library::this().into(), $( $name, )+ }
            }
        }
    };
}

nrt_api! {
    nrt_get_version: fn(*mut Version, usize) -> i32;
    nrt_init: fn(i32, *const c_char, *const c_char) -> i32;
    nrt_close: fn();
    nrt_get_visible_vnc_count: fn(*mut u32) -> i32;
    nrt_get_total_vnc_count: fn(*mut u32) -> i32;
    nrt_build_global_comm: fn(i32, u32, u32) -> i32;
    nrt_load: fn(*const c_void, usize, i32, i32, *mut *mut c_void) -> i32;
    nrt_load_collectives: fn(*const c_void, usize, i32, i32, u32, u32, *mut *mut c_void) -> i32;
    nrt_unload: fn(*mut c_void) -> i32;
    nrt_execute: fn(*mut c_void, *const c_void, *mut c_void) -> i32;
    nrta_execute_schedule: fn(*mut c_void, *const c_void, *mut c_void, i32, *mut i32, *mut u64) -> i32;
    nrta_is_completed: fn(u64, *mut bool) -> i32;
    nrt_allocate_tensor_set: fn(*mut *mut c_void) -> i32;
    nrt_destroy_tensor_set: fn(*mut *mut c_void);
    nrt_add_tensor_to_tensor_set: fn(*mut c_void, *const c_char, *mut c_void) -> i32;
    nrt_tensor_allocate: fn(i32, i32, usize, *const c_char, *mut *mut c_void) -> i32;
    nrt_tensor_allocate_slice: fn(*const c_void, usize, usize, *const c_char, *mut *mut c_void) -> i32;
    nrt_tensor_free: fn(*mut *mut c_void);
    nrt_tensor_memset: fn(*mut c_void, u64, i32, usize) -> i32;
    nrt_tensor_read: fn(*const c_void, *mut c_void, usize, usize) -> i32;
    nrt_tensor_write: fn(*mut c_void, *const c_void, usize, usize) -> i32;
    nec_get_device_count: fn(*mut i32, u32) -> i32;
    nec_get_device_pci_bdf: fn(i32, *mut u32, *mut u32, *mut u8, *mut u8) -> i32;
    nrta_tensor_read: fn(*mut c_void, *mut c_void, u64, u64, i32, i32, *mut i32, *mut u64) -> i32;
}

fn check(call: &str, rc: i32) -> Result<()> {
    if rc == 0 {
        return Ok(());
    }
    Err(RuntimeError::DeviceFault {
        info: DeviceErrorInfo {
            operation: call.into(),
            code: rc,
            name: status_name(rc).into(),
            // Whoever had runs queued knows what is lost.
            fatal: false,
        },
    })
}

fn c_name(name: &str) -> Result<CString> {
    CString::new(name).map_err(|_| RuntimeError::Device(format!("NUL in tensor name {name:?}")))
}

/// Settings libnrt reads in `nrt_init`, unless the environment already has them. Call before threads
/// that read the environment start; [`Nrt::open`] does it for programs that have none. By default every
/// launch of a program that runs across cores waits on the host for the other cores' launches, so one
/// thread could not launch them all. The cores' first meeting needs an address of its own per process.
pub fn set_runtime_env() -> Result<()> {
    for (key, value) in missing_env(|key| std::env::var_os(key).is_some())? {
        std::env::set_var(key, value);
    }
    Ok(())
}

fn missing_env(has: impl Fn(&str) -> bool) -> Result<Vec<(&'static str, String)>> {
    const BARRIER: &str = "NEURON_RT_DISABLE_EXECUTION_BARRIER";
    /// Seconds until a run counts as hung. The longest run of any packet so far takes less than 50 ms; a
    /// program of seconds would need more.
    const TIMEOUT: &str = "NEURON_RT_EXEC_TIMEOUT";
    const MEETING: &str = "NEURON_RT_ROOT_COMM_ID";
    let fixed = [(BARRIER, "1"), (LOGICAL, "1"), (TIMEOUT, "2")];
    let fixed = fixed.into_iter().filter(|(key, _)| !has(key));
    let mut missing: Vec<_> = fixed.map(|(key, value)| (key, value.into())).collect();
    if !has(MEETING) {
        let port = port_for_meetings();
        let port = port.map_err(|e| RuntimeError::Device(format!("no local port: {e}")))?;
        missing.push((MEETING, port.to_string()));
    }
    Ok(missing)
}

/// A port for libnrt to bind, seconds from now, and again for each group of cores. It does so with
/// SO_REUSEPORT, so this process keeps the port bound until it ends: then nobody else gets it, not even for
/// an outgoing connection. Without that, core 0 would fail to bind, and its peers try to connect for ever.
fn port_for_meetings() -> std::io::Result<std::net::SocketAddr> {
    let socket = tokio::net::TcpSocket::new_v4()?;
    socket.set_reuseport(true)?;
    socket.bind((std::net::Ipv4Addr::LOCALHOST, 0).into())?;
    let port = socket.local_addr();
    std::mem::forget(socket);
    port
}

/// Physical cores of a logical one.
const LOGICAL: &str = "NEURON_LOGICAL_NC_CONFIG";

/// libnrt runs a program only with the logical cores that it was compiled for, and plow compiles for single ones.
fn check_logical(cores: Option<&std::ffi::OsStr>) -> Result<()> {
    match cores {
        Some(n) if n != "1" => Err(RuntimeError::Device(format!(
            "{LOGICAL}={}: plow's programs are compiled for 1. Unset it",
            n.to_string_lossy()
        ))),
        _ => Ok(()),
    }
}

/// The first core of a `NEURON_RT_VISIBLE_CORES`, which libnrt only takes as one run of cores.
fn first_visible(cores: &str) -> Option<u32> {
    cores.split([',', '-']).next()?.trim().parse().ok()
}

/// An input named `<x>.must_alias_input` and the output `x` are one tensor the program updates in
/// place. libnrt accepts two different ones and then writes only the output.
fn check_in_place(inputs: &[(&str, usize)], outputs: &[(&str, usize)]) -> Result<()> {
    for (name, tensor) in inputs {
        let Some(name) = name.strip_suffix(IN_PLACE) else {
            continue;
        };
        if !outputs.contains(&(name, *tensor)) {
            return Err(RuntimeError::Device(format!(
                "{name} is updated in place but bound to two tensors"
            )));
        }
    }
    Ok(())
}

/// The version of the host's libnrt. An error if the host has none, or one without a call that plowrt needs.
/// Takes no chip.
pub fn host_version() -> Result<String> {
    // libnrt crashes when it is unloaded without `nrt_init`.
    std::mem::ManuallyDrop::new(Api::load()?).version()
}

impl Api {
    fn load() -> Result<Self> {
        let mut last = String::new();
        for name in SONAMES {
            // SAFETY: loading runs the library's initializers; libnrt is the vendor's own runtime.
            match unsafe { libloading::Library::new(name) } {
                Ok(lib) => return Api::resolve(lib),
                Err(e) => last = e.to_string(),
            }
        }
        Err(RuntimeError::Device(format!(
            "no Neuron runtime (libnrt.so.1): {last}"
        )))
    }

    fn version(&self) -> Result<String> {
        let mut v = Version::default();
        let rc = unsafe { (self.nrt_get_version)(&mut v, size_of::<Version>()) };
        check("nrt_get_version", rc)?;
        Ok(v.number.map(|n| n.to_string()).join("."))
    }
}

/// `nrt_version_t`.
#[repr(C)]
#[derive(Default)]
struct Version {
    number: [u64; 4],
    detail: [[u64; 8]; 2],
    git_hash: [u64; 8],
}

/// The Trainium chips of this host, all of one kind, from the driver's sysfs: this takes no chip.
pub fn chips(sysfs: &Path) -> Option<(hwspec::isa::HardwareFingerprint, u32)> {
    let read = |chip: &Path, of: &str| {
        let text = std::fs::read_to_string(chip.join(of)).ok()?;
        Some(text.trim().to_string())
    };
    // Beside the chips are `platform`, `neuron_soc` and more.
    let is_chip = |name: &std::ffi::OsStr| {
        let n = name.to_str().and_then(|n| n.strip_prefix("neuron"));
        n.is_some_and(|n| n.parse::<u32>().is_ok())
    };
    let entries = std::fs::read_dir(sysfs).ok()?.flatten();
    let chips = entries.filter(|e| is_chip(&e.file_name()));
    let chips = chips.map(|e| e.path()).map(|c| {
        (
            read(&c, "info/architecture/device_name"),
            read(&c, "core_count"),
        )
    });
    let chips: Vec<_> = chips.collect();
    let (name, cores) = chips.first()?;
    if chips.iter().any(|c| (&c.0, &c.1) != (name, cores)) {
        tracing::warn!(?chips, "the Trainium chips of this host differ");
        return None;
    }
    let spec = hwspec::registry::lookup(name.as_deref()?)?;
    let found = spec.vendor == hwspec::Vendor::Aws
        && cores
            .as_deref()
            .is_some_and(|c| c.parse() == Ok(spec.sm_count));
    let fingerprint = hwspec::isa::HardwareFingerprint::from_spec(spec).filter(|_| found)?;
    Some((fingerprint, chips.len() as u32))
}

/// libnrt's state is the process's: an `nrt_close` ends whatever runs, whoever opened it.
struct Shared {
    nrt: Weak<Nrt>,
    open: bool,
}

static SHARED: Mutex<Shared> = Mutex::new(Shared {
    nrt: Weak::new(),
    open: false,
});
static CLOSED: Condvar = Condvar::new();

/// The process's connection to the Neuron runtime. `NEURON_RT_VISIBLE_CORES` picks its cores.
pub struct Nrt {
    api: Api,
    cores: u32,
    meeting: Mutex<()>,
    /// Why nothing can start in this process any more: some cores of an earlier start wait inside libnrt, and
    /// have the address of the meetings.
    pub(crate) stuck: OnceLock<DeviceErrorInfo>,
}

impl Nrt {
    /// The connection that the process has, or a new one.
    pub fn open() -> Result<Arc<Self>> {
        Self::shared(|| {
            check_logical(std::env::var_os(LOGICAL).as_deref())?;
            set_runtime_env()?;
            Api::load()
        })
    }

    pub fn version(&self) -> Result<String> {
        self.api.version()
    }

    fn shared(api: impl FnOnce() -> Result<Api>) -> Result<Arc<Self>> {
        let mut shared = SHARED.lock();
        while shared.open {
            if let Some(nrt) = shared.nrt.upgrade() {
                return Ok(nrt);
            }
            // Its last user is about to close it.
            CLOSED.wait(&mut shared);
        }
        let nrt = Arc::new(Self::start(api()?)?);
        *shared = Shared {
            nrt: Arc::downgrade(&nrt),
            open: true,
        };
        Ok(nrt)
    }

    fn start(api: Api) -> Result<Self> {
        let version = c"";
        check("nrt_init", unsafe {
            (api.nrt_init)(NRT_FRAMEWORK_TYPE_NO_FW, version.as_ptr(), version.as_ptr())
        })?;
        let mut cores = 0;
        let rc = unsafe { (api.nrt_get_visible_vnc_count)(&mut cores) };
        if let Err(e) = check("nrt_get_visible_vnc_count", rc) {
            unsafe { (api.nrt_close)() };
            return Err(e);
        }
        Ok(Nrt {
            api,
            cores,
            meeting: Mutex::new(()),
            stuck: OnceLock::new(),
        })
    }

    pub fn cores(&self) -> u32 {
        self.cores
    }

    /// The CPUs on the socket of logical core `core`'s chip. None if the host does not say.
    pub fn socket_cpus(&self, core: u32) -> Vec<usize> {
        let socket = || {
            let (mut total, mut chips) = (0, [0; 64]);
            // SAFETY: both fill in what they are given, at most `chips.len()` entries.
            let (rc, count) = unsafe {
                let rc = (self.api.nrt_get_total_vnc_count)(&mut total);
                let len = chips.len() as u32;
                (rc, (self.api.nec_get_device_count)(chips.as_mut_ptr(), len))
            };
            check("nrt_get_total_vnc_count", rc).ok()?;
            let per_chip = total.checked_div(u32::try_from(count).ok()?)?;
            let env = |key| std::env::var(key).ok();
            let first = match env("NEURON_RT_VISIBLE_CORES") {
                Some(cores) => first_visible(&cores)?,
                // libnrt then takes any that are free.
                None if env("NEURON_RT_NUM_CORES").is_some() => return None,
                None => 0,
            };
            let chip = (first + core).checked_div(per_chip)?;
            let (mut domain, mut bus, mut slot, mut function) = (0, 0, 0, 0);
            // SAFETY: live out-parameters.
            let rc = unsafe {
                (self.api.nec_get_device_pci_bdf)(
                    chip as i32,
                    &mut domain,
                    &mut bus,
                    &mut slot,
                    &mut function,
                )
            };
            check("nec_get_device_pci_bdf", rc).ok()?;
            let bdf = format!("{domain:04x}:{bus:02x}:{slot:02x}.{function:x}");
            crate::exec::engine_affinity::socket_cpus_of_pci(std::path::Path::new("/sys"), &bdf)
        };
        socket().map_or_else(Vec::new, |(_, _, cpus)| cpus)
    }

    /// Allocate device memory in the HBM stack of logical core `core`.
    pub fn alloc(self: &Arc<Self>, core: u32, name: &str, bytes: usize) -> Result<Tensor> {
        let label = c_name(name)?;
        let mut handle = null_mut();
        check("nrt_tensor_allocate", unsafe {
            (self.api.nrt_tensor_allocate)(
                NRT_TENSOR_PLACEMENT_DEVICE,
                core as i32,
                bytes,
                label.as_ptr(),
                &mut handle,
            )
        })?;
        Ok(Tensor {
            nrt: self.clone(),
            handle,
            bytes,
            core,
            _whole: None,
        })
    }

    /// `bytes` of `tensor` from `offset`, as a tensor of its own over the same memory.
    pub fn slice(
        self: &Arc<Self>,
        tensor: &Arc<Tensor>,
        offset: usize,
        bytes: usize,
    ) -> Result<Tensor> {
        tensor.range(offset, bytes)?;
        let mut handle = null_mut();
        check("nrt_tensor_allocate_slice", unsafe {
            (self.api.nrt_tensor_allocate_slice)(
                tensor.handle,
                offset,
                bytes,
                c"slice".as_ptr(),
                &mut handle,
            )
        })?;
        Ok(Tensor {
            nrt: self.clone(),
            handle,
            bytes,
            core: tensor.core,
            _whole: Some(tensor.clone()),
        })
    }

    /// Hold this while the cores of one group [`Self::meet`]. The process has one address for it
    /// (`NEURON_RT_ROOT_COMM_ID`): two groups at once take each other's cores and wait for ever.
    pub fn meeting(&self) -> MutexGuard<'_, ()> {
        self.meeting.lock()
    }

    /// Connect logical core `core`, as `rank` of `world`, with the others it runs programs with. Waits for
    /// them, so each needs its own thread. Without it, the group's first launch would do this.
    pub fn meet(&self, core: u32, rank: u32, world: u32) -> Result<()> {
        check("nrt_build_global_comm", unsafe {
            (self.api.nrt_build_global_comm)(core as i32, rank, world)
        })
    }

    /// Load a single-core NEFF.
    pub fn load(self: &Arc<Self>, core: u32, neff: &[u8]) -> Result<Program> {
        let mut handle = null_mut();
        check("nrt_load", unsafe {
            (self.api.nrt_load)(
                neff.as_ptr().cast(),
                neff.len(),
                core as i32,
                -1, // deprecated argument; the NEFF carries its core count
                &mut handle,
            )
        })?;
        Ok(Program {
            nrt: self.clone(),
            handle,
        })
    }

    /// Load `rank`'s copy of a NEFF that runs on `world` cores together. Load and first launch wait
    /// for the other ranks, so each rank needs its own thread for both; later launches do not.
    pub fn load_ranked(
        self: &Arc<Self>,
        core: u32,
        rank: u32,
        world: u32,
        neff: &[u8],
    ) -> Result<Program> {
        let mut handle = null_mut();
        check("nrt_load_collectives", unsafe {
            (self.api.nrt_load_collectives)(
                neff.as_ptr().cast(),
                neff.len(),
                core as i32,
                -1, // deprecated argument
                rank,
                world,
                &mut handle,
            )
        })?;
        Ok(Program {
            nrt: self.clone(),
            handle,
        })
    }

    /// Bind a program's inputs and outputs, with every in-place tensor on both sides.
    pub fn bind_io(
        self: &Arc<Self>,
        inputs: Vec<(String, Arc<Tensor>)>,
        outputs: Vec<(String, Arc<Tensor>)>,
    ) -> Result<Bound> {
        fn named(v: &[(String, Arc<Tensor>)]) -> Vec<(&str, usize)> {
            let tensor = |t: &Arc<Tensor>| t.handle as usize;
            v.iter().map(|(n, t)| (n.as_str(), tensor(t))).collect()
        }
        check_in_place(&named(&inputs), &named(&outputs))?;
        Ok(Bound {
            inputs: self.bind(inputs)?,
            outputs: self.bind(outputs)?,
        })
    }

    /// Bind tensors to the NEFF's names. The set keeps them alive.
    pub fn bind(
        self: &Arc<Self>,
        tensors: impl IntoIterator<Item = (String, Arc<Tensor>)>,
    ) -> Result<TensorSet> {
        let mut handle = null_mut();
        check("nrt_allocate_tensor_set", unsafe {
            (self.api.nrt_allocate_tensor_set)(&mut handle)
        })?;
        let mut set = TensorSet {
            nrt: self.clone(),
            handle,
            _tensors: Vec::new(),
        };
        for (name, tensor) in tensors {
            let name = c_name(&name)?;
            check("nrt_add_tensor_to_tensor_set", unsafe {
                (self.api.nrt_add_tensor_to_tensor_set)(set.handle, name.as_ptr(), tensor.handle)
            })?;
            set._tensors.push(tensor);
        }
        Ok(set)
    }
}

impl Drop for Nrt {
    fn drop(&mut self) {
        let mut shared = SHARED.lock();
        // SAFETY: tensors, sets and programs hold an `Arc<Nrt>`, so none outlives this call.
        unsafe { (self.api.nrt_close)() };
        shared.open = false;
        CLOSED.notify_all();
    }
}

// SAFETY: `nrt.h` handles are process-wide and not bound to the creating thread. Methods that
// change a tensor's contents through `&self` leave ordering against `execute` to the caller, as
// with any device pointer. A program and a bound set are only read by a launch.
unsafe impl Send for Tensor {}
unsafe impl Sync for Tensor {}
unsafe impl Send for TensorSet {}
unsafe impl Sync for TensorSet {}
unsafe impl Send for Program {}
unsafe impl Sync for Program {}

pub struct Tensor {
    nrt: Arc<Nrt>,
    handle: *mut c_void,
    bytes: usize,
    core: u32,
    /// The tensor whose memory a slice shares.
    _whole: Option<Arc<Tensor>>,
}

impl Tensor {
    pub fn bytes(&self) -> usize {
        self.bytes
    }

    fn range(&self, offset: usize, len: usize) -> Result<()> {
        if offset.checked_add(len).is_some_and(|end| end <= self.bytes) {
            return Ok(());
        }
        Err(RuntimeError::Device(format!(
            "{len} bytes at {offset} of a {}-byte tensor",
            self.bytes
        )))
    }

    pub fn write(&self, offset: usize, data: &[u8]) -> Result<()> {
        self.range(offset, data.len())?;
        let piece = match data.len() {
            0..=PIECEWISE_WRITE => DIRECT_WRITE,
            len => len,
        };
        for (i, part) in data.chunks(piece).enumerate() {
            let at = offset + i * piece;
            check("nrt_tensor_write", unsafe {
                (self.nrt.api.nrt_tensor_write)(self.handle, part.as_ptr().cast(), at, part.len())
            })?;
        }
        Ok(())
    }

    pub fn read(&self, offset: usize, out: &mut [u8]) -> Result<()> {
        self.range(offset, out.len())?;
        check("nrt_tensor_read", unsafe {
            (self.nrt.api.nrt_tensor_read)(self.handle, out.as_mut_ptr().cast(), offset, out.len())
        })
    }

    pub fn zero(&self) -> Result<()> {
        check("nrt_tensor_memset", unsafe {
            (self.nrt.api.nrt_tensor_memset)(self.handle, 0, 0, self.bytes)
        })
    }

    /// Queue a read of the whole tensor. It has its own queue: it does not wait for queued programs,
    /// where [`Self::read`] can stall while one runs, and it is not ordered after them.
    pub fn read_queued(self: &Arc<Self>) -> Result<Reading> {
        let mut out = vec![0u8; self.bytes].into_boxed_slice();
        // SAFETY: `Queued` keeps the buffer and the tensor until completion.
        let schedule = |status, sequence| unsafe {
            (self.nrt.api.nrta_tensor_read)(
                out.as_mut_ptr().cast(),
                self.handle,
                0,
                self.bytes as u64,
                self.core as i32,
                0,
                status,
                sequence,
            )
        };
        let mut run = Queued::post(&self.nrt, "nrta_tensor_read", self.clone(), schedule)?;
        run.out = out;
        Ok(Reading(run))
    }
}

/// A queued read. Dropping it waits for the read to end.
pub struct Reading(Queued);

impl Reading {
    pub fn wait(mut self) -> Result<Box<[u8]>> {
        self.0.finish()?;
        Ok(std::mem::take(&mut self.0.out))
    }
}

/// The tensors of one launch.
pub struct Bound {
    pub inputs: TensorSet,
    pub outputs: TensorSet,
}

impl Drop for Tensor {
    fn drop(&mut self) {
        unsafe { (self.nrt.api.nrt_tensor_free)(&mut self.handle) }
    }
}

pub struct TensorSet {
    nrt: Arc<Nrt>,
    handle: *mut c_void,
    _tensors: Vec<Arc<Tensor>>,
}

impl Drop for TensorSet {
    fn drop(&mut self) {
        // Runs before `_tensors` drops: the set is gone when its tensors are freed.
        unsafe { (self.nrt.api.nrt_destroy_tensor_set)(&mut self.handle) }
    }
}

pub struct Program {
    nrt: Arc<Nrt>,
    handle: *mut c_void,
}

impl Program {
    /// Run to completion.
    pub fn execute(&self, io: &Bound) -> Result<()> {
        check("nrt_execute", unsafe {
            (self.nrt.api.nrt_execute)(self.handle, io.inputs.handle, io.outputs.handle)
        })
    }

    /// Queue a run behind the core's earlier ones and return at once; the core starts it without
    /// the host. Waits only while the queue is full (`NEURON_RT_XU_COMPUTE_MAX_QUEUED_REQUESTS`).
    pub fn submit(self: &Arc<Self>, io: &Arc<Bound>) -> Result<Queued> {
        let keep = (self.clone(), io.clone());
        // SAFETY: `Queued` keeps the program, both sets and the boxed status until completion.
        let schedule = |status, sequence| unsafe {
            (self.nrt.api.nrta_execute_schedule)(
                self.handle,
                io.inputs.handle,
                io.outputs.handle,
                0,
                status,
                sequence,
            )
        };
        Queued::post(&self.nrt, "nrta_execute_schedule", keep, schedule)
    }
}

/// A queued run. Dropping it waits for the run to end.
pub struct Queued {
    nrt: Arc<Nrt>,
    sequence: u64,
    /// Written by the runtime before it reports completion.
    status: Box<i32>,
    /// Where a read goes.
    out: Box<[u8]>,
    /// What the run uses, dropped after `Drop` has waited for it.
    keep: Box<dyn std::any::Any + Send + Sync>,
}

impl Queued {
    fn post(
        nrt: &Arc<Nrt>,
        call: &str,
        keep: impl std::any::Any + Send + Sync,
        mut schedule: impl FnMut(*mut i32, *mut u64) -> i32,
    ) -> Result<Self> {
        let mut status = Box::new(0);
        let mut sequence = 0;
        loop {
            let rc = schedule(&mut *status, &mut sequence);
            if rc != NRT_QUEUE_FULL {
                check(call, rc)?;
                break;
            }
            std::hint::spin_loop();
        }
        Ok(Queued {
            nrt: nrt.clone(),
            sequence,
            status,
            out: Box::default(),
            keep: Box::new(keep),
        })
    }

    pub fn is_done(&self) -> Result<bool> {
        let mut done = false;
        check("nrta_is_completed", unsafe {
            (self.nrt.api.nrta_is_completed)(self.sequence, &mut done)
        })?;
        Ok(done)
    }

    pub fn wait(self) -> Result<()> {
        self.finish()
    }

    fn finish(&self) -> Result<()> {
        while !self.is_done()? {
            std::hint::spin_loop();
        }
        // SAFETY: complete, so the runtime has finished writing it.
        check("queued run", unsafe {
            std::ptr::read_volatile(&*self.status)
        })
    }
}

impl Drop for Queued {
    fn drop(&mut self) {
        loop {
            match self.is_done() {
                Ok(true) => return,
                Ok(false) => std::hint::spin_loop(),
                Err(_) => break,
            }
        }
        // The runtime may still write what it was given.
        std::mem::forget(std::mem::take(&mut self.status));
        std::mem::forget(std::mem::take(&mut self.out));
        std::mem::forget(std::mem::replace(&mut self.keep, Box::new(())));
    }
}

impl Drop for Program {
    fn drop(&mut self) {
        let rc = unsafe { (self.nrt.api.nrt_unload)(self.handle) };
        if let Err(e) = check("nrt_unload", rc) {
            tracing::warn!(%e, "NEFF unload failed");
        }
    }
}

/// A libnrt for tests: tensors are host memory, and a launch is a call of the test's [`fake::Run`].
#[cfg(test)]
pub(crate) mod fake {
    use std::collections::HashMap;

    use super::*;

    /// A test with a fake libnrt has the process's connection for itself.
    pub static ALONE: Mutex<()> = Mutex::new(());

    /// What the executable with this text does to the tensors bound to it.
    pub type Run = fn(&str, &Bindings);

    /// The queued launches so far, by the text of their executable.
    pub static RAN: Mutex<Vec<String>> = Mutex::new(Vec::new());
    static RUN: Mutex<Run> = Mutex::new(|_, _| ());

    /// What happens to a core when it meets the others.
    pub static MEETS: Mutex<fn(i32) -> i32> = Mutex::new(|_| 0);

    /// A launch is not done the next times somebody asks.
    pub static BUSY: Mutex<u32> = Mutex::new(0);

    struct Memory {
        data: *mut u8,
        bytes: usize,
        _own: Option<Box<[u32]>>,
    }

    #[derive(Default)]
    pub struct Bindings(HashMap<String, (*mut u8, usize)>);

    impl Bindings {
        pub fn read(&self, name: &str) -> Option<Vec<u32>> {
            let (data, bytes) = *self.0.get(name)?;
            // SAFETY: tensors are allocated as words, and a test launches from one thread.
            let words = unsafe { std::slice::from_raw_parts(data.cast::<u32>(), bytes / 4) };
            Some(words.to_vec())
        }

        pub fn write(&self, name: &str, words: &[u32]) {
            let (data, bytes) = self.0[name];
            assert_eq!(bytes, words.len() * 4);
            // SAFETY: as in `read`, and it has this many.
            unsafe { data.cast::<u32>().copy_from(words.as_ptr(), words.len()) };
        }
    }

    pub fn open(run: Run) -> Arc<Nrt> {
        *RUN.lock() = run;
        RAN.lock().clear();
        let api = Api {
            nrt_get_visible_vnc_count: count,
            nrt_build_global_comm: meet,
            nrt_load: load,
            nrt_unload: unload,
            nrt_execute: execute,
            nrta_execute_schedule: schedule,
            nrta_is_completed: completed,
            nrt_allocate_tensor_set: new_set,
            nrt_destroy_tensor_set: drop_set,
            nrt_add_tensor_to_tensor_set: add,
            nrt_tensor_allocate: allocate,
            nrt_tensor_allocate_slice: slice,
            nrt_tensor_free: free,
            nrt_tensor_memset: fill,
            nrt_tensor_read: read,
            nrt_tensor_write: write,
            nrta_tensor_read: read_queued,
            ..Api::fake()
        };
        Nrt::shared(|| Ok(api)).unwrap()
    }

    unsafe fn give<T>(to: *mut *mut c_void, value: T) -> i32 {
        *to = Box::into_raw(Box::new(value)).cast();
        0
    }
    unsafe extern "C" fn count(cores: *mut u32) -> i32 {
        *cores = 8;
        0
    }
    unsafe extern "C" fn meet(core: i32, _: u32, _: u32) -> i32 {
        let meets = *MEETS.lock();
        meets(core)
    }
    unsafe extern "C" fn load(
        neff: *const c_void,
        bytes: usize,
        _: i32,
        _: i32,
        to: *mut *mut c_void,
    ) -> i32 {
        let text = std::slice::from_raw_parts(neff.cast::<u8>(), bytes);
        give(to, String::from_utf8(text.to_vec()).unwrap())
    }
    unsafe extern "C" fn unload(program: *mut c_void) -> i32 {
        drop(Box::from_raw(program.cast::<String>()));
        0
    }
    unsafe extern "C" fn execute(
        program: *mut c_void,
        inputs: *const c_void,
        outputs: *mut c_void,
    ) -> i32 {
        let (inputs, outputs) = (
            &*inputs.cast::<Bindings>(),
            &*outputs.cast::<Bindings>().cast_const(),
        );
        let all = inputs.0.iter().chain(&outputs.0);
        let all = all.map(|(name, memory)| (name.clone(), *memory)).collect();
        let run = *RUN.lock();
        run(&*program.cast::<String>(), &Bindings(all));
        0
    }
    unsafe extern "C" fn schedule(
        program: *mut c_void,
        inputs: *const c_void,
        outputs: *mut c_void,
        _: i32,
        status: *mut i32,
        _: *mut u64,
    ) -> i32 {
        RAN.lock().push((*program.cast::<String>()).clone());
        *status = execute(program, inputs, outputs);
        0
    }
    unsafe extern "C" fn completed(_: u64, done: *mut bool) -> i32 {
        let mut asked = BUSY.lock();
        *done = *asked == 0;
        *asked = asked.saturating_sub(1);
        0
    }
    unsafe extern "C" fn new_set(to: *mut *mut c_void) -> i32 {
        give(to, Bindings::default())
    }
    unsafe extern "C" fn drop_set(set: *mut *mut c_void) {
        drop(Box::from_raw((*set).cast::<Bindings>()));
    }
    unsafe extern "C" fn add(set: *mut c_void, name: *const c_char, tensor: *mut c_void) -> i32 {
        let name = std::ffi::CStr::from_ptr(name).to_str().unwrap();
        let memory = &*tensor.cast::<Memory>();
        let set = &mut *set.cast::<Bindings>();
        set.0.insert(name.into(), (memory.data, memory.bytes));
        0
    }
    unsafe extern "C" fn allocate(
        _: i32,
        _: i32,
        bytes: usize,
        _: *const c_char,
        to: *mut *mut c_void,
    ) -> i32 {
        let mut own = vec![0u32; bytes.div_ceil(4)];
        let data = own.as_mut_ptr().cast();
        give(
            to,
            Memory {
                data,
                bytes,
                _own: Some(own.into()),
            },
        )
    }
    unsafe extern "C" fn slice(
        whole: *const c_void,
        offset: usize,
        bytes: usize,
        _: *const c_char,
        to: *mut *mut c_void,
    ) -> i32 {
        let data = (*whole.cast::<Memory>()).data.add(offset);
        let _own = None;
        give(to, Memory { data, bytes, _own })
    }
    unsafe extern "C" fn free(tensor: *mut *mut c_void) {
        drop(Box::from_raw((*tensor).cast::<Memory>()));
    }
    unsafe extern "C" fn fill(tensor: *mut c_void, at: u64, value: i32, bytes: usize) -> i32 {
        let data = (*tensor.cast::<Memory>()).data.add(at as usize);
        data.write_bytes(value as u8, bytes);
        0
    }
    unsafe extern "C" fn read(
        tensor: *const c_void,
        to: *mut c_void,
        at: usize,
        bytes: usize,
    ) -> i32 {
        let data = (*tensor.cast::<Memory>()).data.add(at);
        data.copy_to(to.cast(), bytes);
        0
    }
    unsafe extern "C" fn write(
        tensor: *mut c_void,
        from: *const c_void,
        at: usize,
        bytes: usize,
    ) -> i32 {
        let data = (*tensor.cast::<Memory>()).data.add(at);
        data.copy_from(from.cast(), bytes);
        0
    }
    unsafe extern "C" fn read_queued(
        to: *mut c_void,
        tensor: *mut c_void,
        at: u64,
        bytes: u64,
        _: i32,
        _: i32,
        status: *mut i32,
        _: *mut u64,
    ) -> i32 {
        *status = read(tensor, to, at as usize, bytes as usize);
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_in_place_tensor_must_be_the_same_on_both_sides() {
        let inputs = [("w", 1), ("kv.must_alias_input", 2)];
        check_in_place(&inputs, &[("kv", 2), ("out", 3)]).unwrap();
        for outputs in [&[("kv", 3)][..], &[("out", 2)], &[]] {
            let e = check_in_place(&inputs, outputs).unwrap_err();
            assert!(e.to_string().contains("kv is updated in place"), "{e}");
        }
    }

    #[test]
    fn a_process_opens_the_runtime_once_and_its_last_user_closes_it() {
        use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
        static OPENED: AtomicU32 = AtomicU32::new(0);
        static CLOSES: AtomicU32 = AtomicU32::new(0);
        unsafe extern "C" fn init(_: i32, _: *const c_char, _: *const c_char) -> i32 {
            assert_eq!(OPENED.fetch_add(1, Relaxed), CLOSES.load(Relaxed));
            0
        }
        unsafe extern "C" fn close() {
            std::thread::sleep(std::time::Duration::from_millis(2));
            CLOSES.fetch_add(1, Relaxed);
        }
        let _alone = fake::ALONE.lock();
        let open = || {
            Nrt::shared(|| {
                Ok(Api {
                    nrt_init: init,
                    nrt_close: close,
                    ..Api::fake()
                })
            })
        };
        let serving = open().unwrap();
        drop(open().unwrap());
        assert_eq!((OPENED.load(Relaxed), CLOSES.load(Relaxed)), (1, 0));
        drop(serving);
        // A new one waits until the old one is closed.
        std::thread::scope(|s| {
            for _ in 0..4 {
                s.spawn(|| (0..20).for_each(|_| drop(open().unwrap())));
            }
        });
        assert_eq!(OPENED.load(Relaxed), CLOSES.load(Relaxed));
        // One that cannot count its cores is closed, and is not in the way of the next.
        unsafe extern "C" fn no_count(_: *mut u32) -> i32 {
            1
        }
        let failed = Nrt::shared(|| {
            Ok(Api {
                nrt_init: init,
                nrt_close: close,
                nrt_get_visible_vnc_count: no_count,
                ..Api::fake()
            })
        });
        assert!(failed.is_err());
        drop(open().unwrap());
        assert_eq!(OPENED.load(Relaxed), CLOSES.load(Relaxed));
    }

    #[test]
    fn only_settings_that_are_missing_are_made() {
        let keys = |has: &[&str]| {
            let missing = missing_env(|key| has.contains(&key)).unwrap();
            missing.iter().map(|m| m.0).collect::<Vec<_>>()
        };
        let all = keys(&[]);
        assert_eq!(all.len(), 4);
        for (i, has) in all.iter().enumerate() {
            let mut rest = all.clone();
            rest.remove(i);
            assert_eq!(keys(&[has]), rest);
            assert_eq!(keys(&rest), [*has]);
        }
    }

    #[test]
    fn nobody_else_gets_the_port_of_a_meeting() {
        use std::net::{TcpListener, TcpStream};
        let [port, other] = [0; 2].map(|_| port_for_meetings().unwrap());
        assert_ne!(port, other);
        let e = TcpListener::bind(port).unwrap_err();
        assert_eq!(e.kind(), std::io::ErrorKind::AddrInUse);
        // libnrt does, once for each group of cores.
        for _ in 0..2 {
            let socket = tokio::net::TcpSocket::new_v4().unwrap();
            socket.set_reuseport(true).unwrap();
            socket.bind(port).unwrap();
            let listener: TcpListener = {
                use std::os::fd::{FromRawFd, IntoRawFd};
                let fd = socket.into_raw_fd();
                assert_eq!(unsafe { libc::listen(fd, 8) }, 0);
                // SAFETY: nobody else owns it.
                unsafe { FromRawFd::from_raw_fd(fd) }
            };
            let peer = TcpStream::connect(port).unwrap();
            let (_, from) = listener.accept().unwrap();
            assert_eq!(from, peer.local_addr().unwrap());
        }
        assert!(TcpStream::connect(port).is_err());
    }

    #[test]
    fn logical_cores_of_two_are_refused() {
        check_logical(None).unwrap();
        check_logical(Some("1".as_ref())).unwrap();
        let e = check_logical(Some("2".as_ref())).unwrap_err().to_string();
        assert!(e.contains("NEURON_LOGICAL_NC_CONFIG=2"), "{e}");
    }

    #[test]
    fn what_a_run_uses_stays_if_nobody_knows_whether_it_ended() {
        unsafe extern "C" fn lost(_: u64, _: *mut bool) -> i32 {
            1
        }
        unsafe extern "C" fn done(_: u64, done: *mut bool) -> i32 {
            *done = true;
            0
        }
        let _alone = fake::ALONE.lock();
        for (nrta_is_completed, kept) in [(lost as _, 2), (done as _, 1)] {
            let api = Api {
                nrta_is_completed,
                ..Api::fake()
            };
            let nrt = Nrt::shared(|| Ok(api)).unwrap();
            let used = Arc::new(());
            let run = Queued::post(&nrt, "run", used.clone(), |_, _| 0).unwrap();
            assert_eq!(run.wait().is_ok(), kept == 1);
            assert_eq!(Arc::strong_count(&used), kept);
        }
    }

    #[test]
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    fn a_call_of_another_version_is_refused() {
        let libc = || unsafe { libloading::Library::new("libc.so.6") }.unwrap();
        let version = c"GLIBC_2.34";
        let started = ["__libc_start_main\0"];
        assert!(with_versions(libc(), started, version).is_ok());
        let e = with_versions(libc(), started, ASYNC).err().unwrap();
        assert!(
            e.to_string().contains("no __libc_start_main of NRT_3.0.0"),
            "{e}"
        );
    }

    /// As a libnrt of before the calls that plowrt queues runs with.
    #[test]
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    fn a_runtime_without_a_call_that_plowrt_needs_is_refused() {
        let other = unsafe { libloading::Library::new("libc.so.6") }.unwrap();
        let e = Api::resolve(other).err().unwrap().to_string();
        assert!(e.contains("NRT_3.0.0"), "{e}");
    }

    #[test]
    fn the_chips_of_a_host_are_in_the_drivers_sysfs() {
        let root = std::env::temp_dir().join(format!("plow-chips-{}", std::process::id()));
        let chip = |n: u32, name: &str, cores: &str| {
            let chip = root.join(format!("neuron{n}"));
            std::fs::create_dir_all(chip.join("info/architecture")).unwrap();
            std::fs::write(chip.join("info/architecture/device_name"), name).unwrap();
            std::fs::write(chip.join("core_count"), cores).unwrap();
        };
        for other in ["efa", "neuron_soc", "platform"] {
            std::fs::create_dir_all(root.join(other)).unwrap();
        }
        std::fs::write(root.join("current_perf_profile"), "0").unwrap();
        assert!(chips(&root).is_none());
        chip(0, "Trainium2\n", "8");
        chip(1, "Trainium2", "8\n");
        let (found, n) = chips(&root).unwrap();
        assert_eq!((found.isa.arch_flag(), found.units, n), ("trn2", 8, 2));
        assert_eq!(found.mem_bytes, 96 << 30);
        chip(1, "Trainium2", "2");
        assert!(chips(&root).is_none());
        chip(0, "Trainium2", "2");
        assert!(chips(&root).is_none());
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn a_process_knows_its_first_core() {
        for (visible, first) in [
            ("32,33,34", Some(32)),
            ("32-47", Some(32)),
            ("40", Some(40)),
            ("all", None),
        ] {
            assert_eq!(first_visible(visible), first, "{visible}");
        }
    }

    #[test]
    fn a_machine_without_the_runtime_reports_it() {
        let _alone = fake::ALONE.lock();
        if SONAMES
            .iter()
            // libnrt crashes when it is unloaded without `nrt_init`.
            .any(|n| {
                unsafe { libloading::Library::new(n) }
                    .map(std::mem::forget)
                    .is_ok()
            })
        {
            return;
        }
        let Err(e) = Nrt::open() else {
            panic!("opened a missing library");
        };
        assert!(e.to_string().contains("libnrt.so.1"), "{e}");
    }
}
