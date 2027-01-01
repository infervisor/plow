//! AWS Neuron runtime (feature `neuron`): FFI to `libnrt.so.1`, `dlopen`ed like the CUDA and ROCr
//! drivers so a build runs on a machine without it.
//!
//! A NEFF is a whole compiled program, so this is not a [`super::Backend`]: there are no kernel
//! launches or packet streams, only tensors bound by name and programs run on them, blocking or
//! queued ([`Program::submit`]).
//!
//! Every `unsafe` call here goes through a symbol resolved once in [`Nrt::open`] against the
//! signature in the SDK's `nrt.h`, with handles the runtime returned and live out-parameters, and
//! checks the returned status.

use std::ffi::{c_char, c_void, CString};
use std::marker::PhantomData;
use std::ptr::null_mut;
use std::sync::Arc;

use crate::{Result, RuntimeError};

const NRT_FRAMEWORK_TYPE_NO_FW: i32 = 1;
const NRT_QUEUE_FULL: i32 = 7;
const NRT_TENSOR_PLACEMENT_DEVICE: i32 = 0;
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
        _ => "NRT_STATUS_UNKNOWN",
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
        }
    };
}

nrt_api! {
    nrt_init: fn(i32, *const c_char, *const c_char) -> i32;
    nrt_close: fn();
    nrt_get_visible_vnc_count: fn(*mut u32) -> i32;
    nrt_load: fn(*const c_void, usize, i32, i32, *mut *mut c_void) -> i32;
    nrt_unload: fn(*mut c_void) -> i32;
    nrt_execute: fn(*mut c_void, *const c_void, *mut c_void) -> i32;
    nrta_execute_schedule: fn(*mut c_void, *const c_void, *mut c_void, i32, *mut i32, *mut u64) -> i32;
    nrta_is_completed: fn(u64, *mut bool) -> i32;
    nrt_allocate_tensor_set: fn(*mut *mut c_void) -> i32;
    nrt_destroy_tensor_set: fn(*mut *mut c_void);
    nrt_add_tensor_to_tensor_set: fn(*mut c_void, *const c_char, *mut c_void) -> i32;
    nrt_tensor_allocate: fn(i32, i32, usize, *const c_char, *mut *mut c_void) -> i32;
    nrt_tensor_free: fn(*mut *mut c_void);
    nrt_tensor_read: fn(*const c_void, *mut c_void, usize, usize) -> i32;
    nrt_tensor_write: fn(*mut c_void, *const c_void, usize, usize) -> i32;
}

fn check(call: &str, rc: i32) -> Result<()> {
    if rc == 0 {
        return Ok(());
    }
    Err(RuntimeError::Device(format!(
        "{call}: {} ({rc})",
        status_name(rc)
    )))
}

fn c_name(name: &str) -> Result<CString> {
    CString::new(name).map_err(|_| RuntimeError::Device(format!("NUL in tensor name {name:?}")))
}

/// The process's connection to the Neuron runtime. `NEURON_RT_VISIBLE_CORES` picks its cores.
pub struct Nrt {
    api: Api,
    cores: u32,
}

impl Nrt {
    pub fn open() -> Result<Arc<Self>> {
        let mut last = String::new();
        for name in SONAMES {
            // SAFETY: loading runs the library's initializers; libnrt is the vendor's own runtime.
            match unsafe { libloading::Library::new(name) } {
                Ok(lib) => return Self::start(Api::resolve(lib)?),
                Err(e) => last = e.to_string(),
            }
        }
        Err(RuntimeError::Device(format!(
            "no Neuron runtime (libnrt.so.1): {last}"
        )))
    }

    fn start(api: Api) -> Result<Arc<Self>> {
        let version = c"";
        check("nrt_init", unsafe {
            (api.nrt_init)(NRT_FRAMEWORK_TYPE_NO_FW, version.as_ptr(), version.as_ptr())
        })?;
        // From here on `Drop` owns `nrt_close`.
        let mut nrt = Nrt { api, cores: 0 };
        check("nrt_get_visible_vnc_count", unsafe {
            (nrt.api.nrt_get_visible_vnc_count)(&mut nrt.cores)
        })?;
        Ok(Arc::new(nrt))
    }

    pub fn cores(&self) -> u32 {
        self.cores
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
        // SAFETY: tensors, sets and programs hold an `Arc<Nrt>`, so none outlives this call.
        unsafe { (self.api.nrt_close)() }
    }
}

// SAFETY: `nrt.h` handles are process-wide and not bound to the creating thread. Methods that
// change a tensor's contents through `&self` leave ordering against `execute` to the caller, as
// with any device pointer.
unsafe impl Send for Tensor {}
unsafe impl Sync for Tensor {}
unsafe impl Send for TensorSet {}
unsafe impl Send for Program {}

pub struct Tensor {
    nrt: Arc<Nrt>,
    handle: *mut c_void,
    bytes: usize,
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
        check("nrt_tensor_write", unsafe {
            (self.nrt.api.nrt_tensor_write)(self.handle, data.as_ptr().cast(), offset, data.len())
        })
    }

    pub fn read(&self, offset: usize, out: &mut [u8]) -> Result<()> {
        self.range(offset, out.len())?;
        check("nrt_tensor_read", unsafe {
            (self.nrt.api.nrt_tensor_read)(self.handle, out.as_mut_ptr().cast(), offset, out.len())
        })
    }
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
    pub fn execute(&self, inputs: &TensorSet, outputs: &mut TensorSet) -> Result<()> {
        check("nrt_execute", unsafe {
            (self.nrt.api.nrt_execute)(self.handle, inputs.handle, outputs.handle)
        })
    }

    /// Queue a run behind the core's earlier ones and return at once; the core starts it without
    /// the host. Waits only while the queue is full (`NEURON_RT_XU_COMPUTE_MAX_QUEUED_REQUESTS`).
    pub fn submit<'a>(&'a self, inputs: &'a TensorSet, outputs: &'a TensorSet) -> Result<Queued<'a>> {
        let mut status = Box::new(0);
        let mut sequence = 0;
        loop {
            // SAFETY: `Queued` keeps the program, both sets and the boxed status until completion.
            let rc = unsafe {
                (self.nrt.api.nrta_execute_schedule)(
                    self.handle,
                    inputs.handle,
                    outputs.handle,
                    0,
                    &mut *status,
                    &mut sequence,
                )
            };
            if rc != NRT_QUEUE_FULL {
                check("nrta_execute_schedule", rc)?;
                break;
            }
            std::hint::spin_loop();
        }
        Ok(Queued {
            nrt: &self.nrt,
            sequence,
            status,
            _borrows: PhantomData,
        })
    }
}

/// A queued run. Dropping it waits for the run to end.
pub struct Queued<'a> {
    nrt: &'a Nrt,
    sequence: u64,
    /// Written by the runtime before it reports completion.
    status: Box<i32>,
    _borrows: PhantomData<&'a TensorSet>,
}

impl Queued<'_> {
    pub fn is_done(&self) -> Result<bool> {
        let mut done = false;
        check("nrta_is_completed", unsafe {
            (self.nrt.api.nrta_is_completed)(self.sequence, &mut done)
        })?;
        Ok(done)
    }

    pub fn wait(self) -> Result<()> {
        while !self.is_done()? {
            std::hint::spin_loop();
        }
        // SAFETY: complete, so the runtime has finished writing it.
        check("queued run", unsafe { std::ptr::read_volatile(&*self.status) })
    }
}

impl Drop for Queued<'_> {
    fn drop(&mut self) {
        while matches!(self.is_done(), Ok(false)) {
            std::hint::spin_loop();
        }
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_machine_without_the_runtime_reports_it() {
        if SONAMES
            .iter()
            .any(|n| unsafe { libloading::Library::new(n) }.is_ok())
        {
            return;
        }
        let Err(e) = Nrt::open() else {
            panic!("opened a missing library");
        };
        assert!(e.to_string().contains("libnrt.so.1"), "{e}");
    }
}
