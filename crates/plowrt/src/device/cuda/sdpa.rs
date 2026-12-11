//! cuDNN unified forward SDPA for contiguous token-major BF16 queries, keys and values.
use std::ffi::c_void;
use std::sync::Arc;

use super::lt::{Bf16Cast, Lt};
use super::{CudaBackend, CudaStream};
use crate::device::{Backend, DeviceMem};
use crate::{Result, RuntimeError};

type Handle = *mut c_void;
type Status = i32;

// cudnn_graph_v9.h descriptor and attribute type codes used by this graph.
const ENGINE_CONFIG: i32 = 3;
const ENGINE_HEURISTIC: i32 = 4;
const EXECUTION_PLAN: i32 = 5;
const OPERATION_GRAPH: i32 = 15;
const VARIANT_PACK: i32 = 16;
const TENSOR: i32 = 17;
const SDPA_FORWARD: i32 = 41;
const TYPE_HANDLE: i32 = 0;
const TYPE_DATA_TYPE: i32 = 1;
const TYPE_INT64: i32 = 3;
const TYPE_VOID_PTR: i32 = 6;
const TYPE_HEUR_MODE: i32 = 8;
const TYPE_DESCRIPTOR: i32 = 15;

struct Api {
    _library: libloading::Library,
    create: unsafe extern "C" fn(*mut Handle) -> Status,
    destroy: unsafe extern "C" fn(Handle) -> Status,
    set_stream: unsafe extern "C" fn(Handle, Handle) -> Status,
    new_desc: unsafe extern "C" fn(i32, *mut Handle) -> Status,
    free_desc: unsafe extern "C" fn(Handle) -> Status,
    set: unsafe extern "C" fn(Handle, i32, i32, i64, *const c_void) -> Status,
    get: unsafe extern "C" fn(Handle, i32, i32, i64, *mut i64, *mut c_void) -> Status,
    finalize: unsafe extern "C" fn(Handle) -> Status,
    execute: unsafe extern "C" fn(Handle, Handle, Handle) -> Status,
}

fn check(code: Status, op: &str) -> Result<()> {
    if code == 0 {
        Ok(())
    } else {
        Err(RuntimeError::Device(format!("cuDNN {op}: status {code}")))
    }
}

pub(crate) struct Dnn {
    api: Api,
    handle: usize,
    be: Arc<CudaBackend>,
}

impl Dnn {
    pub(crate) fn load(be: &Arc<CudaBackend>, stream: &CudaStream) -> Result<Arc<Self>> {
        be.bind()?;
        // SAFETY: the vendor ABI uses opaque handles. The library outlives every symbol and descriptor.
        unsafe {
            let mut last = String::new();
            let lib = super::vendor_library_candidates(&["libcudnn.so.9"])
                .into_iter()
                .find_map(|path| {
                    libloading::Library::new(&path)
                        .map_err(|error| last = error.to_string())
                        .ok()
                })
                .ok_or_else(|| {
                    RuntimeError::Device(format!("load cuDNN 9 for packet SDPA: {last}"))
                })?;
            macro_rules! symbol {
                ($n:literal) => {
                    *lib.get(concat!($n, "\0").as_bytes())
                        .map_err(|e| RuntimeError::Device(format!("resolve {}: {e}", $n)))?
                };
            }
            let api = Api {
                create: symbol!("cudnnCreate"),
                destroy: symbol!("cudnnDestroy"),
                set_stream: symbol!("cudnnSetStream"),
                new_desc: symbol!("cudnnBackendCreateDescriptor"),
                free_desc: symbol!("cudnnBackendDestroyDescriptor"),
                set: symbol!("cudnnBackendSetAttribute"),
                get: symbol!("cudnnBackendGetAttribute"),
                finalize: symbol!("cudnnBackendFinalize"),
                execute: symbol!("cudnnBackendExecute"),
                _library: lib,
            };
            let mut handle = std::ptr::null_mut();
            check((api.create)(&mut handle), "create")?;
            let dnn = Self {
                api,
                handle: handle as usize,
                be: be.clone(),
            };
            check(
                (dnn.api.set_stream)(handle, stream.raw as Handle),
                "set stream",
            )?;
            Ok(Arc::new(dnn))
        }
    }
}

impl Drop for Dnn {
    fn drop(&mut self) {
        if self.be.bind().is_ok() {
            // SAFETY: this handle is owned by the context.
            unsafe {
                (self.api.destroy)(self.handle as Handle);
            }
        }
    }
}

struct Descriptors {
    dnn: Arc<Dnn>,
    handles: Vec<usize>,
}

impl Descriptors {
    fn new_desc(&mut self, kind: i32) -> Result<usize> {
        let mut raw = std::ptr::null_mut();
        // SAFETY: cuDNN initializes one handle for the given descriptor type.
        unsafe {
            check((self.dnn.api.new_desc)(kind, &mut raw), "create descriptor")?;
        }
        self.handles.push(raw as usize);
        Ok(raw as usize)
    }

    fn set<T>(&self, desc: usize, attr: i32, ty: i32, values: &[T]) -> Result<()> {
        // SAFETY: all calls below use the cudnn_graph_v9.h attribute element type and count.
        unsafe {
            check(
                (self.dnn.api.set)(
                    desc as Handle,
                    attr,
                    ty,
                    values.len() as i64,
                    values.as_ptr().cast(),
                ),
                "set attribute",
            )
        }
    }

    fn finish(&self, desc: usize) -> Result<()> {
        // SAFETY: desc belongs to this graph and all attributes have been set.
        unsafe {
            check(
                (self.dnn.api.finalize)(desc as Handle),
                "finalize descriptor",
            )
        }
    }

    fn get<T>(&self, desc: usize, attr: i32, ty: i32, value: &mut T) -> Result<()> {
        let mut count = 0i64;
        // SAFETY: caller supplies storage for one attribute of the declared type.
        unsafe {
            check(
                (self.dnn.api.get)(
                    desc as Handle,
                    attr,
                    ty,
                    1,
                    &mut count,
                    (value as *mut T).cast(),
                ),
                "get attribute",
            )?;
        }
        if count != 1 {
            return Err(RuntimeError::Device(format!(
                "cuDNN returned no value for attribute {attr}"
            )));
        }
        Ok(())
    }

    fn tensor(
        &mut self,
        uid: i64,
        dtype: i32,
        shape: [i64; 4],
        strides: [i64; 4],
    ) -> Result<usize> {
        let tensor = self.new_desc(TENSOR)?;
        self.set(tensor, 900, TYPE_INT64, &[16i64])?; // byte alignment
        self.set(tensor, 901, TYPE_DATA_TYPE, &[dtype])?;
        self.set(tensor, 902, TYPE_INT64, &shape)?;
        self.set(tensor, 903, TYPE_INT64, &strides)?;
        self.set(tensor, 906, TYPE_INT64, &[uid])?;
        self.finish(tensor)?;
        Ok(tensor)
    }
}

impl Drop for Descriptors {
    fn drop(&mut self) {
        if self.dnn.be.bind().is_ok() {
            // SAFETY: destroy users before their dependencies, also on partial construction.
            for h in self.handles.drain(..).rev() {
                unsafe {
                    (self.dnn.api.free_desc)(h as Handle);
                }
            }
        }
    }
}

pub(crate) struct Sdpa {
    descs: Descriptors,
    plan: usize,
    pack: usize,
    cast: Bf16Cast,
    kv_cast: Option<Bf16Cast>,
    wide: [u64; 4],
    narrow: [u64; 4],
    scratch: Arc<DeviceMem>,
    lt: Arc<Lt>,
    shape: [u32; 4],
    scale: f32,
    _scale: DeviceMem,
    _workspace: DeviceMem,
}

impl Sdpa {
    pub(crate) fn new(
        dnn: &Arc<Dnn>,
        lt: &Arc<Lt>,
        scratch: Arc<DeviceMem>,
        wide: [u64; 4],
        shape: [u32; 4],
        scale: f32,
    ) -> Result<Self> {
        let [tokens, kv_rows, heads, hd] = shape;
        let width = heads
            .checked_mul(hd)
            .ok_or_else(|| RuntimeError::Rejected("SDPA width overflow".into()))?;
        let q_bytes = u64::from(tokens) * u64::from(width) * 2;
        let kv_bytes = u64::from(kv_rows) * u64::from(width) * 2;
        if scratch.len < 2 * (q_bytes + kv_bytes) {
            return Err(RuntimeError::Rejected("short SDPA scratch".into()));
        }
        let narrow =
            [0, q_bytes, q_bytes + kv_bytes, q_bytes + 2 * kv_bytes].map(|off| scratch.base + off);
        let cast = Bf16Cast::new(lt, tokens, width)?;
        let kv_cast = (tokens != kv_rows)
            .then(|| Bf16Cast::new(lt, kv_rows, width))
            .transpose()?;
        let mut descs = Descriptors {
            dnn: dnn.clone(),
            handles: Vec::new(),
        };
        let mut tensors = Vec::new();
        for (uid, rows) in (1..=4).zip([tokens, kv_rows, kv_rows, tokens]) {
            tensors.push(descs.tensor(
                uid,
                9,
                [1, heads.into(), rows.into(), hd.into()],
                [
                    i64::from(rows) * i64::from(width),
                    hd.into(),
                    width.into(),
                    1,
                ],
            )?);
        }
        tensors.push(descs.tensor(5, 0, [1; 4], [1; 4])?);
        let op = descs.new_desc(SDPA_FORWARD)?; // unified SDPA forward
        for (attr, tensor) in [2800, 2801, 2802, 2803, 2805].into_iter().zip(tensors) {
            descs.set(op, attr, TYPE_DESCRIPTOR, &[tensor])?;
        }
        descs.finish(op)?;
        let graph = descs.new_desc(OPERATION_GRAPH)?;
        descs.set(graph, 800, TYPE_HANDLE, &[dnn.handle])?;
        descs.set(graph, 801, TYPE_DESCRIPTOR, &[op])?;
        descs.finish(graph)?;
        let heur = descs.new_desc(ENGINE_HEURISTIC)?;
        descs.set(heur, 200, TYPE_HEUR_MODE, &[3i32])?; // CUDNN_HEUR_MODE_A
        descs.set(heur, 201, TYPE_DESCRIPTOR, &[graph])?;
        descs.finish(heur)?;
        let mut config = descs.new_desc(ENGINE_CONFIG)?;
        descs.get(heur, 202, TYPE_DESCRIPTOR, &mut config)?;
        let plan = descs.new_desc(EXECUTION_PLAN)?;
        descs.set(plan, 400, TYPE_HANDLE, &[dnn.handle])?;
        descs.set(plan, 401, TYPE_DESCRIPTOR, &[config])?;
        descs.finish(plan)?;
        let mut bytes = 0i64;
        descs.get(plan, 402, TYPE_INT64, &mut bytes)?;
        let bytes = u64::try_from(bytes)
            .map_err(|_| RuntimeError::Device("invalid cuDNN workspace size".into()))?;
        let workspace = dnn.be.alloc(0, bytes.max(1))?;
        let scale_mem = dnn.be.alloc(0, 4)?;
        dnn.be.upload(&scale_mem, 0, &scale.to_le_bytes())?;
        let pack = descs.new_desc(VARIANT_PACK)?;
        descs.set(pack, 1000, TYPE_INT64, &[1i64, 2, 3, 4, 5])?;
        descs.set(
            pack,
            1001,
            TYPE_VOID_PTR,
            &[narrow[0], narrow[1], narrow[2], narrow[3], scale_mem.base],
        )?;
        descs.set(pack, 1003, TYPE_VOID_PTR, &[workspace.base])?;
        descs.finish(pack)?;
        Ok(Self {
            descs,
            plan,
            pack,
            cast,
            kv_cast,
            wide,
            narrow,
            scratch,
            lt: lt.clone(),
            shape,
            scale,
            _scale: scale_mem,
            _workspace: workspace,
        })
    }

    /// Padded text precedes the contiguous active text+image suffix. Token-major
    /// layout lets the same attention plan operate on that suffix as a dense view.
    pub(crate) fn suffix(&self, rows: u32, skip: u32) -> Result<Self> {
        let [tokens, kv_rows, heads, hd] = self.shape;
        if tokens != kv_rows || tokens != rows || skip >= rows {
            return Err(RuntimeError::Rejected(
                "joint attention geometry differs from conditioning bucket".into(),
            ));
        }
        let offset = u64::from(skip) * u64::from(heads) * u64::from(hd) * 4;
        Self::new(
            &self.descs.dnn,
            &self.lt,
            self.scratch.clone(),
            self.wide.map(|p| p + offset),
            [tokens - skip, tokens - skip, heads, hd],
            self.scale,
        )
    }

    pub(crate) fn run(&self, stream: &CudaStream) -> Result<()> {
        for i in 0..3 {
            let cast = if i == 0 {
                &self.cast
            } else {
                self.kv_cast.as_ref().unwrap_or(&self.cast)
            };
            cast.convert(self.wide[i], self.narrow[i], false, stream)?;
        }
        let dnn = &self.descs.dnn;
        // SAFETY: the variant pack references live device buffers on the context's one stream.
        unsafe {
            check(
                (dnn.api.execute)(
                    dnn.handle as Handle,
                    self.plan as Handle,
                    self.pack as Handle,
                ),
                "execute SDPA",
            )?;
        }
        self.cast
            .convert(self.narrow[3], self.wide[3], true, stream)
    }
}
