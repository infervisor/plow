//! PJRT device layer for Google TPU (`libtpu.so`), feature `tpu`.
//!
//! A typed sibling of [`super::Backend`], not an implementation of it: a TPU offers buffer
//! handles, not addresses (docs/arch/32-tpu-backend.md §6.1). The library is `dlopen`ed and its
//! function table reached through `GetPjrtApi`.
//!
//! This module loads prebuilt executables only. The table's compile slots are never read
//! (rule R1); [`tests::no_compile_slot`] holds that.

use std::collections::{HashMap, HashSet};
use std::ffi::c_void;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock, Weak};

use sha2::{Digest, Sha256};

use crate::{Result, RuntimeError};

/// Function-table slots: `(offsetof(PJRT_Api, f) - 40) / 8` from `pjrt_c_api.h`. The table is append-only
/// across API versions, so a slot index is stable; [`Api::slot`] refuses one past the library's
/// reported `struct_size`.
mod slot {
    pub const ERROR_DESTROY: usize = 0;
    pub const ERROR_MESSAGE: usize = 1;
    pub const PLUGIN_INITIALIZE: usize = 3;
    pub const EVENT_DESTROY: usize = 5;
    pub const EVENT_IS_READY: usize = 6;
    pub const EVENT_AWAIT: usize = 8;
    pub const CLIENT_CREATE: usize = 10;
    pub const CLIENT_DESTROY: usize = 11;
    pub const CLIENT_PLATFORM_VERSION: usize = 14;
    pub const CLIENT_ADDRESSABLE_DEVICES: usize = 16;
    pub const CLIENT_BUFFER_FROM_HOST_BUFFER: usize = 22;
    pub const DEVICE_MEMORY_STATS: usize = 34;
    pub const EXECUTABLE_DESTROY: usize = 40;
    pub const EXECUTABLE_NUM_OUTPUTS: usize = 44;
    pub const LOADED_EXECUTABLE_DESTROY: usize = 50;
    pub const LOADED_EXECUTABLE_GET_EXECUTABLE: usize = 51;
    pub const LOADED_EXECUTABLE_EXECUTE: usize = 55;
    pub const EXECUTABLE_DESERIALIZE_AND_LOAD: usize = 56;
    pub const BUFFER_DESTROY: usize = 58;
    pub const BUFFER_DIMENSIONS: usize = 60;
    pub const BUFFER_TO_HOST_BUFFER: usize = 70;
    pub const BUFFER_READY_EVENT: usize = 72;

    /// Every slot this module may call.
    pub const USED: &[usize] = &[
        ERROR_DESTROY,
        ERROR_MESSAGE,
        PLUGIN_INITIALIZE,
        EVENT_DESTROY,
        EVENT_IS_READY,
        EVENT_AWAIT,
        CLIENT_CREATE,
        CLIENT_DESTROY,
        CLIENT_PLATFORM_VERSION,
        CLIENT_ADDRESSABLE_DEVICES,
        CLIENT_BUFFER_FROM_HOST_BUFFER,
        DEVICE_MEMORY_STATS,
        EXECUTABLE_DESTROY,
        EXECUTABLE_NUM_OUTPUTS,
        LOADED_EXECUTABLE_DESTROY,
        LOADED_EXECUTABLE_GET_EXECUTABLE,
        LOADED_EXECUTABLE_EXECUTE,
        EXECUTABLE_DESERIALIZE_AND_LOAD,
        BUFFER_DESTROY,
        BUFFER_DIMENSIONS,
        BUFFER_TO_HOST_BUFFER,
        BUFFER_READY_EVENT,
    ];
    /// `PJRT_Client_Compile` and `PJRT_Compile`: present in the table, never called here.
    #[cfg(test)]
    pub const COMPILE: &[usize] = &[20, 89];
}

/// Argument structs, mirrored field for field from `pjrt_c_api.h`. Every struct starts with
/// `struct_size` and an extension pointer; the library accepts a caller struct at least as
/// large as the one it was built with.
#[allow(dead_code)]
mod sys {
    use std::ffi::c_void;

    pub type Opaque = *mut c_void;
    pub type Call = unsafe extern "C" fn(*mut c_void) -> Opaque;
    pub type VoidCall = unsafe extern "C" fn(*mut c_void);

    #[repr(C)]
    pub struct ApiHeader {
        pub struct_size: usize,
        pub extension_start: Opaque,
        pub version_struct_size: usize,
        pub version_extension_start: Opaque,
        pub major: i32,
        pub minor: i32,
    }

    macro_rules! args {
        ($name:ident { $($field:ident : $ty:ty),* $(,)? }) => {
            #[repr(C)]
            pub struct $name {
                pub struct_size: usize,
                pub extension_start: Opaque,
                $(pub $field: $ty,)*
            }
            impl $name {
                pub fn zeroed() -> Self {
                    // Safety: every field is an integer, bool or raw pointer.
                    let mut a: Self = unsafe { std::mem::zeroed() };
                    a.struct_size = std::mem::size_of::<Self>();
                    a
                }
            }
        };
    }

    args!(Handle { handle: Opaque });
    args!(ErrorMessage { error: Opaque, message: *const u8, message_size: usize });
    args!(PluginInitialize {});
    args!(EventIsReady {
        event: Opaque,
        is_ready: bool
    });
    args!(ClientCreate {
        create_options: Opaque,
        num_options: usize,
        kv_get_callback: Opaque,
        kv_get_user_arg: Opaque,
        kv_put_callback: Opaque,
        kv_put_user_arg: Opaque,
        client: Opaque,
        kv_try_get_callback: Opaque,
        kv_try_get_user_arg: Opaque,
    });
    args!(ClientPlatformVersion { client: Opaque, version: *const u8, version_size: usize });
    args!(ClientAddressableDevices { client: Opaque, devices: *const Opaque, num_devices: usize });
    args!(BufferFromHostBuffer {
        client: Opaque,
        data: *const c_void,
        ty: u32,
        dims: *const i64,
        num_dims: usize,
        byte_strides: *const i64,
        num_byte_strides: usize,
        host_buffer_semantics: u32,
        device: Opaque,
        memory: Opaque,
        device_layout: Opaque,
        done_with_host_buffer: Opaque,
        buffer: Opaque,
    });
    args!(DeviceMemoryStats {
        device: Opaque,
        bytes_in_use: i64,
        peak_bytes_in_use: i64,
        peak_bytes_in_use_is_set: bool,
        num_allocs: i64,
        num_allocs_is_set: bool,
        largest_alloc_size: i64,
        largest_alloc_size_is_set: bool,
        bytes_limit: i64,
        bytes_limit_is_set: bool,
        bytes_reserved: i64,
        bytes_reserved_is_set: bool,
        peak_bytes_reserved: i64,
        peak_bytes_reserved_is_set: bool,
        bytes_reservable_limit: i64,
        bytes_reservable_limit_is_set: bool,
        largest_free_block_bytes: i64,
        largest_free_block_bytes_is_set: bool,
        pool_bytes: i64,
        pool_bytes_is_set: bool,
        peak_pool_bytes: i64,
        peak_pool_bytes_is_set: bool,
        peak_allocated_bytes: i64,
        peak_allocated_bytes_is_set: bool,
    });
    args!(ExecutableNumOutputs {
        executable: Opaque,
        num_outputs: usize
    });
    args!(GetExecutable {
        loaded_executable: Opaque,
        executable: Opaque
    });
    args!(DeserializeAndLoad {
        client: Opaque,
        serialized: *const u8,
        serialized_size: usize,
        loaded_executable: Opaque,
        overridden_compile_options: *const u8,
        overridden_compile_options_size: usize,
        load_options: Opaque,
    });
    args!(ExecuteOptions {
        send_callbacks: Opaque,
        recv_callbacks: Opaque,
        num_send_ops: usize,
        num_recv_ops: usize,
        launch_id: i32,
        non_donatable_input_indices: *const i64,
        num_non_donatable_input_indices: usize,
        context: Opaque,
        call_location: *const u8,
        num_tasks: usize,
        task_ids: *mut i32,
        incarnation_ids: *mut i64,
        multi_slice_config: Opaque,
        use_major_to_minor_data_layout_for_callbacks: bool,
        hlo_output_callbacks: Opaque,
        num_hlo_output_callbacks: usize,
        custom_options: Opaque,
        num_custom_options: usize,
    });
    args!(Execute {
        executable: Opaque,
        options: *mut ExecuteOptions,
        argument_lists: *const *const Opaque,
        num_devices: usize,
        num_args: usize,
        output_lists: *const *mut Opaque,
        device_complete_events: *mut Opaque,
        execute_device: Opaque,
    });
    args!(BufferDimensions { buffer: Opaque, dims: *const i64, num_dims: usize });
    args!(LayoutTiled {
        minor_to_major: *const i64, minor_to_major_size: usize,
        tile_dims: *const i64, tile_dim_sizes: *const usize, num_tiles: usize,
    });
    // The tiled member occupies the entire C union.
    args!(BufferLayout {
        tiled: LayoutTiled,
        ty: u32
    });
    args!(BufferToHost {
        src: Opaque,
        host_layout: Opaque,
        dst: *mut c_void,
        dst_size: usize,
        event: Opaque,
    });
    args!(BufferReadyEvent {
        buffer: Opaque,
        event: Opaque
    });
}

/// Element types this backend moves across the host boundary (`PJRT_Buffer_Type` codes).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum ElemTy {
    S8 = 2,
    S32 = 4,
    U8 = 6,
    U32 = 8,
    F32 = 11,
    Bf16 = 13,
    F8E4M3FN = 17,
    F8E4M3B11FNUZ = 18,
}

impl ElemTy {
    pub fn bytes(self) -> usize {
        match self {
            Self::S8 | Self::U8 | Self::F8E4M3FN | Self::F8E4M3B11FNUZ => 1,
            Self::Bf16 => 2,
            Self::S32 | Self::U32 | Self::F32 => 4,
        }
    }
}

struct Api {
    table: *const sys::ApiHeader,
    /// Never unloaded: the library keeps its own threads, and `dlclose` under them faults.
    _lib: std::mem::ManuallyDrop<libloading::Library>,
}

// Safety: the table is immutable static data of the mapped library.
unsafe impl Send for Api {}
unsafe impl Sync for Api {}

/// Convert a C `(ptr, len)` pair into a slice, safely handling null pointers or zero lengths.
unsafe fn c_slice<'a, T>(ptr: *const T, len: usize) -> &'a [T] {
    if len == 0 || ptr.is_null() {
        &[]
    } else {
        // Safety: caller guarantees `ptr` is valid for `len` elements.
        unsafe { std::slice::from_raw_parts(ptr, len) }
    }
}

fn sha256_file(path: &Path) -> Result<String> {
    let mut f = std::fs::File::open(path).map_err(|source| RuntimeError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = f.read(&mut buf).map_err(|source| RuntimeError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hasher
        .finalize()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect())
}

impl Api {
    fn slot_ptr(&self, index: usize) -> Result<*const c_void> {
        let header = std::mem::size_of::<sys::ApiHeader>();
        let end = header + (index + 1) * std::mem::size_of::<usize>();
        // Safety: `table` points at the library's PJRT_Api for the life of `_lib`.
        let size = unsafe { (*self.table).struct_size };
        if end > size {
            return Err(RuntimeError::Device(format!(
                "libtpu PJRT table has no slot {index} (table is {size} bytes)"
            )));
        }
        // Safety: bounds checked above.
        let p =
            unsafe { *((self.table as *const u8).add(header) as *const *const c_void).add(index) };
        if p.is_null() {
            return Err(RuntimeError::Device(format!(
                "libtpu PJRT slot {index} is null"
            )));
        }
        Ok(p)
    }

    fn slot(&self, index: usize) -> Result<sys::Call> {
        let p = self.slot_ptr(index)?;
        // Safety: slot `index` returns `PJRT_Error*`.
        Ok(unsafe { std::mem::transmute::<*const c_void, sys::Call>(p) })
    }

    fn void_slot(&self, index: usize) -> Result<sys::VoidCall> {
        let p = self.slot_ptr(index)?;
        // Safety: slot `index` returns `void` (`PJRT_Error_Destroy`, `PJRT_Error_Message`).
        Ok(unsafe { std::mem::transmute::<*const c_void, sys::VoidCall>(p) })
    }

    fn call<A>(&self, index: usize, args: &mut A, what: &str) -> Result<()> {
        let f = self.slot(index)?;
        // Safety: `A` is the argument struct of slot `index`, initialised with its size.
        let err = unsafe { f(args as *mut A as *mut c_void) };
        if err.is_null() {
            return Ok(());
        }
        let mut m = sys::ErrorMessage::zeroed();
        m.error = err;
        let text = match self.void_slot(slot::ERROR_MESSAGE) {
            // Safety: `err` is a live PJRT_Error; the message borrows it until destroy.
            Ok(msg) => unsafe {
                msg(&mut m as *mut _ as *mut c_void);
                String::from_utf8_lossy(c_slice(m.message, m.message_size)).into_owned()
            },
            Err(_) => String::new(),
        };
        if let Ok(destroy) = self.void_slot(slot::ERROR_DESTROY) {
            let mut d = sys::Handle::zeroed();
            d.handle = err;
            // Safety: `err` is owned by the caller and destroyed exactly once.
            unsafe { destroy(&mut d as *mut _ as *mut c_void) };
        }
        Err(RuntimeError::Device(format!("pjrt {what}: {text}")))
    }

    fn destroy(&self, index: usize, handle: sys::Opaque) {
        if handle.is_null() {
            return;
        }
        let mut d = sys::Handle::zeroed();
        d.handle = handle;
        let _ = self.call(index, &mut d, "destroy");
    }
}

struct Client {
    api: Api,
    client: sys::Opaque,
    devices: Vec<sys::Opaque>,
    lib_sha256: String,
    /// Per-device reserved HBM bytes across all live engines sharing this PJRT client.
    reserved: Mutex<Vec<u64>>,
}

/// RAII reservation against a PJRT device's HBM budget; released on drop.
pub struct HbmReservation {
    client: Arc<Client>,
    device: usize,
    bytes: u64,
}

impl HbmReservation {
    pub fn bytes(&self) -> u64 {
        self.bytes
    }
}

impl Drop for HbmReservation {
    fn drop(&mut self) {
        let mut guard = self
            .client
            .reserved
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        if let Some(slot) = guard.get_mut(self.device) {
            *slot = slot.saturating_sub(self.bytes);
        }
    }
}

fn check_hbm_budget(
    reserved: u64,
    bytes_in_use: u64,
    bytes_limit: Option<u64>,
    request: u64,
) -> std::result::Result<u64, String> {
    let used = reserved.max(bytes_in_use);
    let total = used
        .checked_add(request)
        .ok_or_else(|| format!("HBM request {request} overflows used {used}"))?;
    if let Some(limit) = bytes_limit {
        if total > limit {
            return Err(format!(
                "needs {:.2} GiB on top of {:.2} GiB used/reserved (device limit {:.2} GiB)",
                request as f64 / (1u64 << 30) as f64,
                used as f64 / (1u64 << 30) as f64,
                limit as f64 / (1u64 << 30) as f64,
            ));
        }
    }
    reserved
        .checked_add(request)
        .ok_or_else(|| format!("HBM reservation {request} overflows {reserved}"))
}

// Safety: PJRT client/device/executable/buffer handles are opaque thread-safe plugin pointers,
// and `reserved` is synchronized by a `Mutex`.
unsafe impl Send for Client {}
unsafe impl Sync for Client {}

impl Drop for Client {
    fn drop(&mut self) {
        self.api.destroy(slot::CLIENT_DESTROY, self.client);
    }
}

/// The process's one PJRT client. A TPU has a single owner, so every engine shares it.
#[derive(Clone)]
pub struct PjrtDevice {
    inner: Arc<Client>,
}

/// A loaded executable.
pub struct Exec {
    client: Arc<Client>,
    loaded: sys::Opaque,
    num_outputs: usize,
}

unsafe impl Send for Exec {}

impl Drop for Exec {
    fn drop(&mut self) {
        self.client
            .api
            .destroy(slot::LOADED_EXECUTABLE_DESTROY, self.loaded);
    }
}

impl Exec {
    pub fn num_outputs(&self) -> usize {
        self.num_outputs
    }
}

/// A device buffer handle.
pub struct Buf {
    client: Arc<Client>,
    buffer: sys::Opaque,
}

unsafe impl Send for Buf {}

impl Drop for Buf {
    fn drop(&mut self) {
        self.client.api.destroy(slot::BUFFER_DESTROY, self.buffer);
    }
}

/// Completion of an execution or transfer.
pub struct Event {
    client: Arc<Client>,
    event: sys::Opaque,
}

unsafe impl Send for Event {}

impl Drop for Event {
    fn drop(&mut self) {
        self.client.api.destroy(slot::EVENT_DESTROY, self.event);
    }
}

impl Event {
    /// Block until the event fires; an error is the failure of the work it tracks.
    pub fn wait(self) -> Result<()> {
        if self.event.is_null() {
            return Ok(());
        }
        let mut a = sys::Handle::zeroed();
        a.handle = self.event;
        self.client
            .api
            .call(slot::EVENT_AWAIT, &mut a, "event await")
    }

    pub fn is_ready(&self) -> Result<bool> {
        if self.event.is_null() {
            return Ok(true);
        }
        let mut a = sys::EventIsReady::zeroed();
        a.event = self.event;
        self.client
            .api
            .call(slot::EVENT_IS_READY, &mut a, "event is_ready")?;
        Ok(a.is_ready)
    }
}

/// One execution argument: borrowed, or handed to the program to update in place.
pub enum Arg<'a> {
    Keep(&'a Buf),
    Donate(Buf),
}

#[derive(Clone, Copy, Debug, Default)]
pub struct MemStats {
    pub bytes_in_use: u64,
    pub peak_bytes_in_use: Option<u64>,
    pub bytes_limit: Option<u64>,
}

impl PjrtDevice {
    /// Map `libtpu.so` and create (or reuse) the process's client for `lib`.
    /// Fails by name when another process holds the chip.
    pub fn open(lib: &Path) -> Result<Self> {
        static CLIENTS: OnceLock<Mutex<HashMap<PathBuf, Weak<Client>>>> = OnceLock::new();
        static INITIALIZED: OnceLock<Mutex<HashSet<PathBuf>>> = OnceLock::new();
        let key = std::fs::canonicalize(lib).unwrap_or_else(|_| lib.to_path_buf());
        let cache = CLIENTS.get_or_init(|| Mutex::new(HashMap::new()));
        let mut guard = cache
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(existing) = guard.get(&key).and_then(Weak::upgrade) {
            return Ok(Self { inner: existing });
        }
        let lib_sha256 = sha256_file(&key)?;
        // Safety: loading the vendor runtime; RTLD_LOCAL keeps its allocator symbols private.
        let library = unsafe {
            libloading::os::unix::Library::open(
                Some(lib),
                libloading::os::unix::RTLD_NOW | libloading::os::unix::RTLD_LOCAL,
            )
        }
        .map_err(|e| RuntimeError::Device(format!("dlopen {}: {e}", lib.display())))?;
        let library: libloading::Library = library.into();
        // Safety: the exported entry point has this signature in every PJRT plugin.
        let get = unsafe {
            library.get::<unsafe extern "C" fn() -> *const sys::ApiHeader>(b"GetPjrtApi\0")
        }
        .map_err(|e| RuntimeError::Device(format!("resolve GetPjrtApi: {e}")))?;
        // Safety: returns a pointer to static data inside the mapped library.
        let table = unsafe { get() };
        if table.is_null() {
            return Err(RuntimeError::Device("GetPjrtApi returned null".into()));
        }
        let api = Api {
            table,
            _lib: std::mem::ManuallyDrop::new(library),
        };
        for &s in slot::USED {
            api.slot_ptr(s)?;
        }
        {
            let mut init = INITIALIZED
                .get_or_init(|| Mutex::new(HashSet::new()))
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if !init.contains(&key) {
                api.call(
                    slot::PLUGIN_INITIALIZE,
                    &mut sys::PluginInitialize::zeroed(),
                    "plugin initialize",
                )?;
                init.insert(key.clone());
            }
        }
        let mut create = sys::ClientCreate::zeroed();
        api.call(slot::CLIENT_CREATE, &mut create, "client create")?;
        if create.client.is_null() {
            return Err(RuntimeError::Device(
                "pjrt client create returned null".into(),
            ));
        }
        // Construct `Client` immediately so any error below destroys the handle.
        let mut client = Client {
            api,
            client: create.client,
            devices: Vec::new(),
            lib_sha256,
            reserved: Mutex::new(Vec::new()),
        };
        let mut list = sys::ClientAddressableDevices::zeroed();
        list.client = client.client;
        client.api.call(
            slot::CLIENT_ADDRESSABLE_DEVICES,
            &mut list,
            "addressable devices",
        )?;
        // Safety: the library returns `num_devices` handles owned by the client.
        let devices = unsafe { c_slice(list.devices, list.num_devices) }.to_vec();
        if devices.is_empty() {
            return Err(RuntimeError::Device(
                "libtpu reports no addressable device".into(),
            ));
        }
        client.reserved = Mutex::new(vec![0u64; devices.len()]);
        client.devices = devices;
        let inner = Arc::new(client);
        guard.insert(key, Arc::downgrade(&inner));
        Ok(Self { inner })
    }

    /// SHA-256 hex digest of the opened `libtpu.so`.
    pub fn lib_sha256(&self) -> &str {
        &self.inner.lib_sha256
    }

    /// The client handle, for [`Self::call_slot`].
    pub fn client_handle(&self) -> *mut c_void {
        self.inner.client
    }

    /// Call a table slot this module has no wrapper for. For the object build (`plowc`), which
    /// owns the compile argument structs; nothing in plowrt calls it (rule R1).
    ///
    /// # Safety
    /// `args` is the `pjrt_c_api.h` argument struct of slot `index` with `struct_size` set.
    pub unsafe fn call_slot<A>(&self, index: usize, args: &mut A, what: &str) -> Result<()> {
        self.inner.api.call(index, args, what)
    }

    /// `(major, minor)` of the library's PJRT API.
    pub fn api_version(&self) -> (i32, i32) {
        // Safety: the table outlives the client.
        let h = unsafe { &*self.inner.api.table };
        (h.major, h.minor)
    }

    pub fn platform_version(&self) -> Result<String> {
        let mut a = sys::ClientPlatformVersion::zeroed();
        a.client = self.inner.client;
        self.inner
            .api
            .call(slot::CLIENT_PLATFORM_VERSION, &mut a, "platform version")?;
        // Safety: the string is owned by the client.
        Ok(String::from_utf8_lossy(unsafe { c_slice(a.version, a.version_size) }).into_owned())
    }

    pub fn device_count(&self) -> usize {
        self.inner.devices.len()
    }

    pub fn memory_stats(&self, device: usize) -> Result<MemStats> {
        let mut a = sys::DeviceMemoryStats::zeroed();
        a.device = self.device(device)?;
        self.inner
            .api
            .call(slot::DEVICE_MEMORY_STATS, &mut a, "memory stats")?;
        Ok(MemStats {
            bytes_in_use: u64::try_from(a.bytes_in_use).unwrap_or(0),
            peak_bytes_in_use: a
                .peak_bytes_in_use_is_set
                .then(|| u64::try_from(a.peak_bytes_in_use).ok())
                .flatten(),
            bytes_limit: a
                .bytes_limit_is_set
                .then(|| u64::try_from(a.bytes_limit).ok())
                .flatten(),
        })
    }

    /// Bytes currently reserved on `device` by live engines in this process.
    pub fn reserved_hbm(&self, device: usize) -> Result<u64> {
        let _ = self.device(device)?;
        let guard = self
            .inner
            .reserved
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        Ok(guard[device])
    }

    /// Reserve `bytes` of HBM on `device`, failing with [`RuntimeError::Oom`] if the reservation
    /// would exceed the device's reported `bytes_limit`. Released automatically on drop.
    pub fn reserve_hbm(&self, device: usize, bytes: u64) -> Result<HbmReservation> {
        let _ = self.device(device)?;
        let mut guard = self
            .inner
            .reserved
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let stats = self.memory_stats(device)?;
        let next = check_hbm_budget(guard[device], stats.bytes_in_use, stats.bytes_limit, bytes)
            .map_err(|why| RuntimeError::Oom(format!("tpu device {device}: {why}")))?;
        guard[device] = next;
        Ok(HbmReservation {
            client: self.inner.clone(),
            device,
            bytes,
        })
    }

    fn device(&self, device: usize) -> Result<sys::Opaque> {
        self.inner
            .devices
            .get(device)
            .copied()
            .ok_or_else(|| RuntimeError::Device(format!("no PJRT device {device}")))
    }

    /// Load a serialized executable. The blob must come from this library version and topology.
    pub fn load(&self, tpx: &[u8]) -> Result<Exec> {
        let mut a = sys::DeserializeAndLoad::zeroed();
        a.client = self.inner.client;
        a.serialized = tpx.as_ptr();
        a.serialized_size = tpx.len();
        self.inner.api.call(
            slot::EXECUTABLE_DESERIALIZE_AND_LOAD,
            &mut a,
            "deserialize and load",
        )?;
        if a.loaded_executable.is_null() {
            return Err(RuntimeError::Device(
                "pjrt deserialize and load returned null executable".into(),
            ));
        }
        let mut exec = Exec {
            client: self.inner.clone(),
            loaded: a.loaded_executable,
            num_outputs: 0,
        };
        let mut g = sys::GetExecutable::zeroed();
        g.loaded_executable = exec.loaded;
        self.inner.api.call(
            slot::LOADED_EXECUTABLE_GET_EXECUTABLE,
            &mut g,
            "get executable",
        )?;
        if g.executable.is_null() {
            return Err(RuntimeError::Device(
                "pjrt get executable returned null".into(),
            ));
        }
        let mut n = sys::ExecutableNumOutputs::zeroed();
        n.executable = g.executable;
        let res = self
            .inner
            .api
            .call(slot::EXECUTABLE_NUM_OUTPUTS, &mut n, "num outputs");
        self.inner
            .api
            .destroy(slot::EXECUTABLE_DESTROY, g.executable);
        res?;
        exec.num_outputs = n.num_outputs;
        Ok(exec)
    }

    /// Upload `src` as a new device buffer on `device`.
    ///
    /// Uses `kImmutableOnlyDuringCall` so PJRT copies/stages `src` before returning and the
    /// returned device `Buf` future can be passed directly to `execute` without stalling the
    /// host thread on `BUFFER_READY_EVENT`. Call [`Self::wait_ready`] when a caller explicitly
    /// needs the H2D transfer to have landed on device before continuing.
    pub fn buffer_from_host(
        &self,
        device: usize,
        ty: ElemTy,
        dims: &[i64],
        src: &[u8],
    ) -> Result<Buf> {
        let mut elems: usize = 1;
        for &d in dims {
            let d = usize::try_from(d)
                .map_err(|_| RuntimeError::Device(format!("negative dimension {d} in {dims:?}")))?;
            elems = elems.checked_mul(d).ok_or_else(|| {
                RuntimeError::Device(format!("shape {dims:?} overflows element count"))
            })?;
        }
        let need = elems.checked_mul(ty.bytes()).ok_or_else(|| {
            RuntimeError::Device(format!("shape {dims:?} of {ty:?} overflows byte count"))
        })?;
        if need != src.len() {
            return Err(RuntimeError::Device(format!(
                "host buffer is {} bytes, {dims:?} of {ty:?} needs {need}",
                src.len(),
            )));
        }
        let mut a = sys::BufferFromHostBuffer::zeroed();
        a.client = self.inner.client;
        a.data = if src.is_empty() {
            std::ptr::null()
        } else {
            src.as_ptr() as *const c_void
        };
        a.ty = ty as u32;
        a.dims = if dims.is_empty() {
            std::ptr::null()
        } else {
            dims.as_ptr()
        };
        a.num_dims = dims.len();
        a.device = self.device(device)?;
        self.inner.api.call(
            slot::CLIENT_BUFFER_FROM_HOST_BUFFER,
            &mut a,
            "buffer from host",
        )?;
        // Wrap `done_with_host_buffer` before any early return so it is always awaited/destroyed
        // while `src` is still live.
        let host_done = Event {
            client: self.inner.clone(),
            event: a.done_with_host_buffer,
        };
        host_done.wait()?;
        if a.buffer.is_null() {
            return Err(RuntimeError::Device(
                "pjrt buffer from host returned null buffer".into(),
            ));
        }
        Ok(Buf {
            client: self.inner.clone(),
            buffer: a.buffer,
        })
    }

    /// Block until `buf`'s pending device transfer or producer execution completes.
    pub fn wait_ready(&self, buf: &Buf) -> Result<()> {
        if !Arc::ptr_eq(&self.inner, &buf.client) {
            return Err(RuntimeError::Device(
                "pjrt wait_ready: buffer belongs to a different client".into(),
            ));
        }
        let mut r = sys::BufferReadyEvent::zeroed();
        r.buffer = buf.buffer;
        self.inner
            .api
            .call(slot::BUFFER_READY_EVENT, &mut r, "buffer ready event")?;
        Event {
            client: self.inner.clone(),
            event: r.event,
        }
        .wait()
    }

    /// Enqueue one execution on device 0 of the executable. Returns its results (futures: they
    /// may be passed to the next `execute` before the event fires) and its completion event.
    /// A donated argument is consumed; the program's aliased result replaces it.
    pub fn execute(&self, exec: &Exec, args: Vec<Arg<'_>>) -> Result<(Vec<Buf>, Event)> {
        self.execute_on(0, exec, args)
    }

    /// Enqueue one execution on addressable `device`.
    pub fn execute_on(
        &self,
        device: usize,
        exec: &Exec,
        args: Vec<Arg<'_>>,
    ) -> Result<(Vec<Buf>, Event)> {
        let mut handles: smallvec::SmallVec<[sys::Opaque; 64]> =
            smallvec::SmallVec::with_capacity(args.len());
        let mut keep: smallvec::SmallVec<[i64; 64]> = smallvec::SmallVec::new();
        for (i, a) in args.iter().enumerate() {
            let (client, handle) = match a {
                Arg::Keep(b) => {
                    keep.push(i as i64);
                    (&b.client, b.buffer)
                }
                Arg::Donate(b) => (&b.client, b.buffer),
            };
            if !Arc::ptr_eq(&self.inner, client) {
                return Err(RuntimeError::Device(
                    "pjrt execute: buffer belongs to a different client".into(),
                ));
            }
            handles.push(handle);
        }
        let (results, event) = self.execute_raw(device, exec, &handles, &keep, true)?;
        drop(args);
        Ok((results, event.expect("requested completion event")))
    }

    /// Fast-path execution for [`crate::exec::tpu::TpuPrograms`] with precomputed non-donatable
    /// indices and optional completion event. Caller validates that every handle belongs to `self`
    /// and retains `donated` buffers across the call.
    pub(crate) fn owns(&self, buf: &Buf) -> bool {
        Arc::ptr_eq(&self.inner, &buf.client)
    }

    pub(crate) fn buf_handle(buf: &Buf) -> *mut c_void {
        buf.buffer
    }

    pub(crate) fn execute_raw(
        &self,
        device: usize,
        exec: &Exec,
        handles: &[sys::Opaque],
        keep: &[i64],
        need_event: bool,
    ) -> Result<(Vec<Buf>, Option<Event>)> {
        if !Arc::ptr_eq(&self.inner, &exec.client) {
            return Err(RuntimeError::Device(
                "pjrt execute: executable belongs to a different client".into(),
            ));
        }
        let execute_device = if device == 0 {
            std::ptr::null_mut()
        } else {
            self.device(device)?
        };
        let mut options = sys::ExecuteOptions::zeroed();
        options.non_donatable_input_indices = if keep.is_empty() {
            std::ptr::null()
        } else {
            keep.as_ptr()
        };
        options.num_non_donatable_input_indices = keep.len();
        let mut outputs: smallvec::SmallVec<[sys::Opaque; 64]> =
            smallvec::smallvec![std::ptr::null_mut(); exec.num_outputs];
        let arg_list: *const sys::Opaque = if handles.is_empty() {
            std::ptr::null()
        } else {
            handles.as_ptr()
        };
        let out_list: *mut sys::Opaque = if outputs.is_empty() {
            std::ptr::null_mut()
        } else {
            outputs.as_mut_ptr()
        };
        let mut event: sys::Opaque = std::ptr::null_mut();
        let mut a = sys::Execute::zeroed();
        a.executable = exec.loaded;
        a.options = &mut options;
        a.argument_lists = &arg_list;
        a.num_devices = 1;
        a.num_args = handles.len();
        a.output_lists = &out_list;
        a.device_complete_events = if need_event {
            &mut event
        } else {
            std::ptr::null_mut()
        };
        a.execute_device = execute_device;
        self.inner
            .api
            .call(slot::LOADED_EXECUTABLE_EXECUTE, &mut a, "execute")?;
        let mut results = Vec::with_capacity(outputs.len());
        let mut any_null = false;
        for buffer in outputs {
            if buffer.is_null() {
                any_null = true;
            } else {
                results.push(Buf {
                    client: self.inner.clone(),
                    buffer,
                });
            }
        }
        let done = need_event.then(|| Event {
            client: self.inner.clone(),
            event,
        });
        if any_null {
            return Err(RuntimeError::Device(
                "pjrt execute returned null output buffer".into(),
            ));
        }
        Ok((results, done))
    }

    pub fn readback(&self, buf: &Buf) -> Result<Vec<u8>> {
        let size = self.transfer_to_host(buf, None, None)?;
        let mut data = vec![0; size];
        self.to_host(buf, &mut data)?;
        Ok(data)
    }

    /// Download a whole buffer into contiguous row-major host memory.
    pub fn to_host(&self, buf: &Buf, dst: &mut [u8]) -> Result<()> {
        self.transfer_to_host(buf, Some(dst), None).map(|_| ())
    }

    /// Download a known 1-D buffer into host memory without querying `BUFFER_DIMENSIONS`.
    pub fn to_host_1d(&self, buf: &Buf, dst: &mut [u8]) -> Result<()> {
        self.transfer_to_host(buf, Some(dst), Some(1)).map(|_| ())
    }

    fn transfer_to_host(
        &self,
        buf: &Buf,
        dst: Option<&mut [u8]>,
        known_rank: Option<usize>,
    ) -> Result<usize> {
        if !Arc::ptr_eq(&self.inner, &buf.client) {
            return Err(RuntimeError::Device(
                "pjrt to_host: buffer belongs to a different client".into(),
            ));
        }
        if let Some(d) = dst.as_ref() {
            if d.is_empty() {
                let need = self.transfer_to_host(buf, None, known_rank)?;
                return if need == 0 {
                    Ok(0)
                } else {
                    Err(RuntimeError::Device(format!(
                        "pjrt to_host: host buffer is 0 bytes, device buffer needs {need}"
                    )))
                };
            }
        }
        let rank = match known_rank {
            Some(r) => r,
            None => {
                let mut dims = sys::BufferDimensions::zeroed();
                dims.buffer = buf.buffer;
                self.inner
                    .api
                    .call(slot::BUFFER_DIMENSIONS, &mut dims, "buffer dimensions")?;
                dims.num_dims
            }
        };
        let order: smallvec::SmallVec<[i64; 8]> = (0..rank as i64).rev().collect();
        let mut layout = sys::BufferLayout::zeroed();
        layout.tiled = sys::LayoutTiled::zeroed();
        layout.tiled.minor_to_major = if order.is_empty() {
            std::ptr::null()
        } else {
            order.as_ptr()
        };
        layout.tiled.minor_to_major_size = order.len();
        let mut a = sys::BufferToHost::zeroed();
        a.src = buf.buffer;
        a.host_layout = (&mut layout as *mut sys::BufferLayout).cast();
        if let Some(dst) = dst {
            a.dst = dst.as_mut_ptr().cast();
            a.dst_size = dst.len();
        }
        self.inner
            .api
            .call(slot::BUFFER_TO_HOST_BUFFER, &mut a, "to host")?;
        if !a.event.is_null() {
            Event {
                client: self.inner.clone(),
                event: a.event,
            }
            .wait()?;
        }
        Ok(a.dst_size)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_compile_slot() {
        for c in slot::COMPILE {
            assert!(
                !slot::USED.contains(c),
                "plowrt must not call a PJRT compile entry point"
            );
        }
        // the one generic entry has no caller in this crate
        let mut callers = 0;
        let src = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        let mut dirs = vec![src];
        while let Some(dir) = dirs.pop() {
            for e in std::fs::read_dir(dir).unwrap() {
                let p = e.unwrap().path();
                if p.is_dir() {
                    dirs.push(p);
                } else if p.extension().is_some_and(|x| x == "rs") {
                    let text = std::fs::read_to_string(&p).unwrap();
                    callers += text.matches(concat!(".call_", "slot(")).count();
                }
            }
        }
        assert_eq!(
            callers, 0,
            "plowrt must not call a table slot it has no wrapper for"
        );
    }

    #[test]
    fn args_start_with_size() {
        let a = sys::Execute::zeroed();
        assert_eq!(a.struct_size, std::mem::size_of::<sys::Execute>());
        assert_eq!(std::mem::size_of::<sys::ApiHeader>(), 40);
    }

    #[test]
    fn hbm_budget_checks_reserved_and_live_usage() {
        let gib = 1u64 << 30;
        let limit = Some(31 * gib);
        // First model fits.
        assert_eq!(check_hbm_budget(0, 0, limit, 20 * gib).unwrap(), 20 * gib);
        // Second model of 10 GiB fits even if first is already resident (no double count).
        assert_eq!(
            check_hbm_budget(20 * gib, 20 * gib, limit, 10 * gib).unwrap(),
            30 * gib
        );
        // Second model of 12 GiB refused even before first finishes uploading.
        assert!(check_hbm_budget(20 * gib, 5 * gib, limit, 12 * gib).is_err());
        // Untracked device allocation above reserved is still honored.
        assert!(check_hbm_budget(0, 25 * gib, limit, 10 * gib).is_err());
        // Unknown limit still tracks reservations without overflowing.
        assert_eq!(
            check_hbm_budget(10 * gib, 0, None, 5 * gib).unwrap(),
            15 * gib
        );
        assert!(check_hbm_budget(u64::MAX, 0, None, 1).is_err());
    }

    /// Hardware test: `PLOW_TEST_LIBTPU` names `libtpu.so`, `PLOW_TEST_TPU_TPX` a serialized
    /// `(tensor<4xi32>) -> tensor<4xi32>` add-one program built for this chip.
    #[test]
    #[ignore = "requires a live TPU and a prebuilt executable"]
    fn loads_and_steps_a_prebuilt_object() {
        let (Ok(lib), Ok(tpx)) = (
            std::env::var("PLOW_TEST_LIBTPU"),
            std::env::var("PLOW_TEST_TPU_TPX"),
        ) else {
            panic!("required TPU test inputs unavailable");
        };
        let dev = PjrtDevice::open(Path::new(&lib)).unwrap();
        assert!(dev.device_count() >= 1);
        let exec = dev.load(&std::fs::read(tpx).unwrap()).unwrap();
        assert_eq!(exec.num_outputs(), 1);
        let zero = [0u8; 16];
        let mut state = dev.buffer_from_host(0, ElemTy::S32, &[4], &zero).unwrap();
        let mut last = None;
        for _ in 0..100 {
            let (mut out, event) = dev.execute(&exec, vec![Arg::Donate(state)]).unwrap();
            state = out.pop().unwrap();
            last = Some(event);
        }
        last.unwrap().wait().unwrap();
        let mut host = [0u8; 16];
        dev.to_host(&state, &mut host).unwrap();
        assert_eq!(i32::from_le_bytes(host[..4].try_into().unwrap()), 100);
    }
}
