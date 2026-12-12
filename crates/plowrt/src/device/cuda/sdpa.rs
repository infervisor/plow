//! cuDNN unified forward SDPA for contiguous token-major BF16 queries, keys and values.
#[path = "causal.rs"]
pub(crate) mod causal;
#[path = "conv.rs"]
pub(crate) mod conv;

use std::ffi::c_void;
use std::sync::Arc;

use super::lt::{Bf16Cast, Lt};
use super::{CudaBackend, CudaStream, KernelFn};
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

    fn plan(&mut self, op: usize) -> Result<(usize, DeviceMem)> {
        self.plan_operations(&[op])
    }

    fn plan_operations(&mut self, ops: &[usize]) -> Result<(usize, DeviceMem)> {
        self.plan_for_mode(ops, 3)
    }

    fn plan_for_mode(&mut self, ops: &[usize], mode: i32) -> Result<(usize, DeviceMem)> {
        let graph = self.new_desc(OPERATION_GRAPH)?;
        self.set(graph, 800, TYPE_HANDLE, &[self.dnn.handle])?;
        self.set(graph, 801, TYPE_DESCRIPTOR, ops)?;
        self.finish(graph)?;
        let heur = self.new_desc(ENGINE_HEURISTIC)?;
        self.set(heur, 200, TYPE_HEUR_MODE, &[mode])?;
        self.set(heur, 201, TYPE_DESCRIPTOR, &[graph])?;
        self.finish(heur)?;
        let mut config = self.new_desc(ENGINE_CONFIG)?;
        self.get(heur, 202, TYPE_DESCRIPTOR, &mut config)?;
        let plan = self.new_desc(EXECUTION_PLAN)?;
        self.set(plan, 400, TYPE_HANDLE, &[self.dnn.handle])?;
        self.set(plan, 401, TYPE_DESCRIPTOR, &[config])?;
        self.finish(plan)?;
        let mut bytes = 0i64;
        self.get(plan, 402, TYPE_INT64, &mut bytes)?;
        let bytes = u64::try_from(bytes)
            .map_err(|_| RuntimeError::Device("invalid cuDNN workspace size".into()))?;
        let workspace = self.dnn.be.alloc(0, bytes.max(1))?;
        Ok((plan, workspace))
    }

    fn bind(&mut self, ids: &[i64], pointers: &[u64], workspace: u64) -> Result<usize> {
        let pack = self.new_desc(VARIANT_PACK)?;
        self.set(pack, 1000, TYPE_INT64, ids)?;
        self.set(pack, 1001, TYPE_VOID_PTR, pointers)?;
        self.set(pack, 1003, TYPE_VOID_PTR, &[workspace])?;
        self.finish(pack)?;
        Ok(pack)
    }

    fn tensor<const RANK: usize>(
        &mut self,
        uid: i64,
        dtype: i32,
        shape: [i64; RANK],
        strides: [i64; RANK],
    ) -> Result<usize> {
        self.tensor_internal(uid, dtype, shape, strides, false)
    }

    fn tensor_internal<const RANK: usize>(
        &mut self,
        uid: i64,
        dtype: i32,
        shape: [i64; RANK],
        strides: [i64; RANK],
        virtual_output: bool,
    ) -> Result<usize> {
        self.tensor_flags(uid, dtype, shape, strides, virtual_output, false)
    }

    fn tensor_flags<const RANK: usize>(
        &mut self,
        uid: i64,
        dtype: i32,
        shape: [i64; RANK],
        strides: [i64; RANK],
        virtual_output: bool,
        by_value: bool,
    ) -> Result<usize> {
        let tensor = self.new_desc(TENSOR)?;
        self.set(tensor, 900, TYPE_INT64, &[16i64])?; // byte alignment
        self.set(tensor, 901, TYPE_DATA_TYPE, &[dtype])?;
        self.set(tensor, 902, TYPE_INT64, &shape)?;
        self.set(tensor, 903, TYPE_INT64, &strides)?;
        self.set(tensor, 906, TYPE_INT64, &[uid])?;
        if by_value {
            self.set(tensor, 908, 2, &[true])?;
        }
        if virtual_output {
            self.set(tensor, 907, 2, &[true])?;
        }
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

#[repr(C)]
#[derive(Clone, Copy)]
struct JoinArgs {
    sources: [u64; 6],
    wide: [u64; 3],
    narrow: [u64; 3],
    vectors: u32,
    prefix: u32,
    skip: u32,
    blocks: u32,
}

const _: () = assert!(std::mem::size_of::<JoinArgs>() == 112);

#[repr(C)]
#[derive(Clone, Copy)]
struct SplitArgs {
    narrow: u64,
    wide: u64,
    text: u64,
    image: u64,
    packed: u64,
    vectors: u32,
    prefix: u32,
    skip: u32,
}

const _: () = assert!(std::mem::size_of::<SplitArgs>() == 56);

#[repr(C)]
#[derive(Clone, Copy)]
struct KvJoinArgs {
    prefix: [u64; 2],
    target: [u64; 2],
    wide: [u64; 2],
    narrow: [u64; 2],
    vectors: u32,
    prefix_vectors: u32,
    row_vectors: u32,
    blocks: u32,
}

const _: () = assert!(std::mem::size_of::<KvJoinArgs>() == 80);

pub(crate) struct KvInputs {
    kernel: KernelFn,
    args: KvJoinArgs,
}

pub(crate) struct SplitOutput {
    kernel: KernelFn,
    wide: u64,
    text: u64,
    image: u64,
    vectors: u32,
    prefix: u32,
}

impl SplitOutput {
    pub(crate) fn matches_outputs(&self, joint: u64, image: u64) -> bool {
        self.wide == joint && self.image == image
    }
}

#[derive(Clone, Copy)]
pub(crate) enum SplitPacking {
    Bf16(u64),
    RowE4m3 {
        kernel: KernelFn,
        codes: u64,
        scales: u64,
    },
}

#[repr(C)]
struct EditContextArgs {
    narrow: u64,
    joint: u64,
    text: u64,
    image: u64,
    codes: u64,
    scales: u64,
    skipped: u32,
}
const _: () = assert!(std::mem::size_of::<EditContextArgs>() == 56);

pub(crate) struct JoinedInputs {
    shape: [u32; 4],
    kernel: KernelFn,
    sources: [u64; 6],
    wide: [u64; 3],
    vectors: u32,
    prefix: u32,
}

impl JoinedInputs {
    pub(crate) fn matches_image_qkv(&self, image: [u64; 3]) -> bool {
        self.shape[2..] == [24, 128]
            && self.vectors <= u32::MAX / 4
            && self.vectors - self.prefix == 8192 * 3072 / 4
            && [self.sources[1], self.sources[3], self.sources[5]] == image
    }
}

enum Forward {
    Dnn {
        plan: usize,
        pack: usize,
        _scale: DeviceMem,
        _workspace: DeviceMem,
    },
    Fa3(Box<super::joint_fa3::Binding>),
}

struct SdpaPlan {
    descs: Descriptors,
    forward: Forward,
    cast: Bf16Cast,
    kv_cast: Option<Bf16Cast>,
}

struct CachedPrefix {
    join_fits: bool,
    cast: Bf16Cast,
    wide_target_offset: u64,
    narrow_target_offset: u64,
}

#[derive(Clone)]
pub(crate) struct Sdpa {
    cached_prefix: Option<Arc<CachedPrefix>>,
    shared: Arc<SdpaPlan>,
    casts: Option<[KernelFn; 2]>,
    wide: [u64; 4],
    narrow: [u64; 4],
    scratch: Arc<DeviceMem>,
    lt: Arc<Lt>,
    shape: [u32; 4],
    scale: f32,
}

fn join_geometry(shape: [u32; 4], wide: [u64; 3], copies: [[u64; 3]; 6]) -> Option<(u32, u32)> {
    let [rows, kv, heads, hd] = shape;
    let bytes = u64::from(rows)
        .checked_mul(u64::from(heads))?
        .checked_mul(u64::from(hd))?
        .checked_mul(4)?;
    let prefix = copies[0][2];
    if rows != kv
        || hd % 4 != 0
        || prefix == 0
        || prefix >= bytes
        || prefix % (u64::from(heads) * u64::from(hd) * 4) != 0
    {
        return None;
    }
    let ends = [
        wide[0].checked_add(bytes)?,
        wide[1].checked_add(bytes)?,
        wide[2].checked_add(bytes)?,
    ];
    for i in 0..wide.len() {
        if (0..i).any(|j| wide[i] < ends[j] && wide[j] < ends[i]) {
            return None;
        }
    }
    for (i, &[src, dst, n]) in copies.iter().enumerate() {
        let off = if i % 2 == 0 { 0 } else { prefix };
        let size = if i % 2 == 0 { prefix } else { bytes - prefix };
        let end = src.checked_add(n)?;
        if !src.is_multiple_of(16)
            || !dst.is_multiple_of(16)
            || size != n
            || dst != wide[i / 2].checked_add(off)?
            || wide
                .iter()
                .zip(ends)
                .any(|(&base, limit)| src < limit && base < end)
        {
            return None;
        }
    }
    Some((
        u32::try_from(bytes / 16).ok()?,
        u32::try_from(prefix / 16).ok()?,
    ))
}

#[test]
fn joint_cast_requires_complete_disjoint_vector_spans() {
    let wide = [800, 960, 1120];
    let copies = [
        [16, 800, 16],
        [64, 816, 48],
        [16, 960, 16],
        [64, 976, 48],
        [16, 1120, 16],
        [64, 1136, 48],
    ];
    let shape = [4, 4, 1, 4];
    assert_eq!(join_geometry(shape, wide, copies), Some((4, 1)));
    for (i, field, value) in [
        (1, 1, 800),
        (3, 2, 32),
        (0, 0, 17),
        (4, 0, 960),
        (0, 0, u64::MAX - 15),
    ] {
        let mut invalid = copies;
        invalid[i][field] = value;
        assert_eq!(join_geometry(shape, wide, invalid), None);
    }
    assert_eq!(join_geometry(shape, [800, 816, 1120], copies), None);
    assert_eq!(join_geometry([4, 3, 1, 4], wide, copies), None);
}

fn split_geometry(wide: u64, vectors: u32, copies: [[u64; 3]; 2]) -> Option<u32> {
    let [[src0, text, prefix], [src1, image, size]] = copies;
    let full = u64::from(vectors) * 16;
    if src0 != wide
        || prefix == 0
        || size == 0
        || prefix.checked_add(size)? != full
        || prefix % 16 != 0
        || src1 != wide.checked_add(prefix)?
        || [wide, text, image].iter().any(|p| p % 16 != 0)
    {
        return None;
    }
    let spans = [
        (wide, wide.checked_add(full)?),
        (text, text.checked_add(prefix)?),
        (image, image.checked_add(size)?),
    ];
    for (i, &(start, end)) in spans.iter().enumerate() {
        if spans[..i].iter().any(|&(a, b)| a < end && start < b) {
            return None;
        }
    }
    u32::try_from(prefix / 16).ok()
}

#[test]
fn attention_output_split_covers_both_destinations_once() {
    let copies = [[128, 512, 32], [160, 1024, 96]];
    assert_eq!(split_geometry(128, 8, copies), Some(2));
    for (i, field, value) in [
        (0, 1, 128),
        (0, 1, 1008),
        (0, 2, 48),
        (1, 0, 144),
        (1, 1, 1025),
        (1, 2, 80),
    ] {
        let mut invalid = copies;
        invalid[i][field] = value;
        assert_eq!(split_geometry(128, 8, invalid), None);
    }
}

impl Sdpa {
    pub(crate) fn with_wide(&self, wide: [u64; 4]) -> Self {
        Self {
            wide,
            ..self.clone()
        }
    }

    pub(crate) fn new(
        dnn: &Arc<Dnn>,
        lt: &Arc<Lt>,
        scratch: Arc<DeviceMem>,
        wide: [u64; 4],
        shape: [u32; 4],
        scale: f32,
        casts: Option<[KernelFn; 2]>,
        fa3: Option<&Arc<super::joint_fa3::JointFa3>>,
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
        let cast = Bf16Cast::new(lt, tokens, width, casts)?;
        let kv_cast = (tokens != kv_rows)
            .then(|| Bf16Cast::new(lt, kv_rows, width, casts))
            .transpose()?;
        let mut descs = Descriptors {
            dnn: dnn.clone(),
            handles: Vec::new(),
        };
        let forward = if let Some(fa3) = fa3 {
            if tokens != kv_rows
                || heads != 24
                || hd != 128
                || scale.to_bits() != 0.08838834764831845_f32.to_bits()
            {
                return Err(RuntimeError::Rejected(
                    "incompatible Edit FA3 dense attention geometry".into(),
                ));
            }
            Forward::Fa3(Box::new(fa3.bind(tokens, narrow)?))
        } else {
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
            let (plan, workspace) = descs.plan(op)?;
            let scale_mem = dnn.be.alloc(0, 4)?;
            dnn.be.upload(&scale_mem, 0, &scale.to_le_bytes())?;
            let pack = descs.bind(
                &[1, 2, 3, 4, 5],
                &[narrow[0], narrow[1], narrow[2], narrow[3], scale_mem.base],
                workspace.base,
            )?;
            Forward::Dnn {
                plan,
                pack,
                _scale: scale_mem,
                _workspace: workspace,
            }
        };
        Ok(Self {
            cached_prefix: None,
            shared: Arc::new(SdpaPlan {
                descs,
                forward,
                cast,
                kv_cast,
            }),
            casts,
            wide,
            narrow,
            scratch,
            lt: lt.clone(),
            shape,
            scale,
        })
    }

    /// Plans sharing the same full-length descriptors can also share a dense suffix
    /// on the packet's execution stream. Each stage retains its own wide buffers.
    pub(crate) fn suffixes<'a>(
        originals: impl Iterator<Item = &'a Self>,
        rows: u32,
        skip: u32,
    ) -> Result<Vec<Self>> {
        use std::collections::{hash_map::Entry, HashMap};

        let mut templates = HashMap::new();
        originals
            .map(|original| {
                let [tokens, kv_rows, heads, hd] = original.shape;
                if tokens != kv_rows || tokens != rows || skip >= rows {
                    return Err(RuntimeError::Rejected(
                        "joint attention geometry differs from conditioning bucket".into(),
                    ));
                }
                let offset = u64::from(skip) * u64::from(heads) * u64::from(hd) * 4;
                let wide = original.wide.map(|p| p + offset);
                let plan = match templates.entry(Arc::as_ptr(&original.shared)) {
                    Entry::Occupied(entry) => entry.into_mut(),
                    Entry::Vacant(entry) => entry.insert(Self::new(
                        &original.shared.descs.dnn,
                        &original.lt,
                        original.scratch.clone(),
                        wide,
                        [rows - skip, rows - skip, heads, hd],
                        original.scale,
                        original.casts,
                        match &original.shared.forward {
                            Forward::Fa3(binding) => Some(&binding.source),
                            Forward::Dnn { .. } => None,
                        },
                    )?),
                };
                Ok(plan.with_wide(wide))
            })
            .collect()
    }

    pub(crate) fn can_join_kv(&self) -> bool {
        self.cached_prefix
            .as_ref()
            .is_none_or(|prefix| prefix.join_fits)
    }

    pub(crate) fn can_join_active_rows(&self, active: u32) -> bool {
        let [q, kv, _, _] = self.shape;
        // The first launch preserves all padded rows in the wide joins. Its narrow
        // stores must fit before the target launch overwrites the discarded suffix.
        kv.checked_sub(q)
            .is_some_and(|capacity| capacity <= q.saturating_add(active))
    }

    pub(crate) fn has_prefix_capacity(&self, capacity: u32) -> bool {
        self.shape[1].checked_sub(self.shape[0]) == Some(capacity)
    }

    pub(crate) fn with_same_compaction(&self, original: &Self, compact: &Self) -> Option<Self> {
        Arc::ptr_eq(&self.shared, &original.shared).then(|| compact.with_wide(self.wide))
    }

    pub(crate) fn compact_prefix(&self, capacity: u32, active: u32) -> Result<Self> {
        if !(0 < active && active < capacity && self.has_prefix_capacity(capacity)) {
            return Err(RuntimeError::Rejected(
                "invalid cached attention prefix".into(),
            ));
        }
        let [q, _, heads, hd] = self.shape;
        let width = heads * hd;
        let mut plan = Self::new(
            &self.shared.descs.dnn,
            &self.lt,
            self.scratch.clone(),
            self.wide,
            [q, q + active, heads, hd],
            self.scale,
            self.casts,
            None,
        )?;
        plan.cached_prefix = Some(Arc::new(CachedPrefix {
            join_fits: self.can_join_active_rows(active),
            cast: Bf16Cast::new(&self.lt, active, width, self.casts)?,
            wide_target_offset: u64::from(capacity) * u64::from(width) * 4,
            narrow_target_offset: u64::from(active) * u64::from(width) * 2,
        }));
        Ok(plan)
    }

    pub(crate) fn image_rows_fit(&self, rows: u32) -> bool {
        self.shape[0] >= rows
    }

    pub(crate) fn joined_inputs(
        &self,
        kernel: KernelFn,
        copies: [[u64; 3]; 6],
    ) -> Option<JoinedInputs> {
        self.casts?;
        let wide = [self.wide[0], self.wide[1], self.wide[2]];
        let (vectors, prefix) = join_geometry(self.shape, wide, copies)?;
        Some(JoinedInputs {
            shape: self.shape,
            kernel,
            sources: copies.map(|c| c[0]),
            wide,
            vectors,
            prefix,
        })
    }

    pub(crate) fn kv_inputs(
        &self,
        kernel: KernelFn,
        prefix: [u64; 2],
        target: [u64; 2],
    ) -> Option<KvInputs> {
        self.casts?;
        let [q, kv, heads, hd] = self.shape;
        let width = heads.checked_mul(hd)?;
        if q >= kv || !width.is_multiple_of(4) {
            return None;
        }
        let row_vectors = width / 4;
        let vectors = kv.checked_mul(row_vectors)?;
        let args = KvJoinArgs {
            prefix,
            target,
            wide: [self.wide[1], self.wide[2]],
            narrow: [self.narrow[1], self.narrow[2]],
            vectors,
            prefix_vectors: (kv - q) * row_vectors,
            row_vectors,
            blocks: vectors.div_ceil(256),
        };
        Some(KvInputs { kernel, args })
    }

    pub(crate) fn split_output(
        &self,
        kernel: KernelFn,
        round: super::lt::VectorCast,
        copies: [[u64; 3]; 2],
    ) -> Option<SplitOutput> {
        self.casts?;
        let [rows, _, heads, hd] = self.shape;
        let count = rows.checked_mul(heads)?.checked_mul(hd)?;
        if round.src != self.wide[3]
            || round.dst != round.src
            || u64::from(round.vectors) * 4 != u64::from(count)
        {
            return None;
        }
        let prefix = split_geometry(round.src, round.vectors, copies)?;
        Some(SplitOutput {
            kernel,
            wide: round.src,
            text: copies[0][1],
            image: copies[1][1],
            vectors: round.vectors,
            prefix,
        })
    }

    pub(crate) fn supports_edit_context(&self, join: &JoinedInputs, split: &SplitOutput) -> bool {
        join.shape == [8406, 8406, 24, 128]
            && self.shape[0] == self.shape[1]
            && (8192..=8406).contains(&self.shape[0])
            && self.shape[2..] == [24, 128]
            && split.vectors == 8406 * 3072 / 4
            && split.prefix == 214 * 3072 / 4
            && join.prefix == split.prefix
    }

    pub(crate) fn run_joined(
        &self,
        join: &JoinedInputs,
        narrow_only: Option<KernelFn>,
        image_qkv: Option<(KernelFn, [u64; 7])>,
        output: Option<(&SplitOutput, SplitPacking)>,
        stream: &CudaStream,
    ) -> Result<()> {
        // A suffix plan has compact narrow buffers and wide pointers offset into the full joins.
        let invalid = || RuntimeError::Rejected("incompatible joint SDPA suffix buffers".into());
        let [rows, kv, heads, hd] = self.shape;
        let [full, _, full_heads, full_hd] = join.shape;
        let width = heads.checked_mul(hd).ok_or_else(invalid)?;
        let skip = full
            .checked_sub(rows)
            .and_then(|n| n.checked_mul(width / 4))
            .ok_or_else(invalid)?;
        let live = join
            .vectors
            .checked_sub(skip)
            .filter(|&n| n > 0)
            .ok_or_else(invalid)?;
        if rows != kv
            || heads != full_heads
            || hd != full_hd
            || (0..3).any(|i| {
                join.wide[i].checked_add(u64::from(skip) * 16) != Some(self.wide[i])
                    || self.narrow[i].checked_add(u64::from(live) * 8) != Some(self.narrow[i + 1])
            })
        {
            return Err(invalid());
        }
        let blocks = join.vectors.div_ceil(256);
        let mut args = JoinArgs {
            sources: join.sources,
            wide: join.wide,
            narrow: [self.narrow[0], self.narrow[1], self.narrow[2]],
            vectors: join.vectors,
            prefix: join.prefix,
            skip,
            blocks,
        };
        let be = &self.shared.descs.dnn.be;
        if let Some((kernel, mut params)) = image_qkv {
            if skip > join.prefix || join.vectors - join.prefix != 8192 * 3072 / 4 {
                return Err(invalid());
            }
            let mut wide = u32::from(narrow_only.is_none());
            be.launch_kernel(
                kernel,
                8192 * 24 / 2 + (3 * join.prefix).div_ceil(64),
                64,
                0,
                &mut [
                    std::ptr::from_mut(&mut args).cast(),
                    std::ptr::from_mut(&mut params).cast(),
                    std::ptr::from_mut(&mut wide).cast(),
                ],
                Some(stream),
            )?;
        } else {
            be.launch_kernel(
                narrow_only.unwrap_or(join.kernel),
                blocks * 3,
                256,
                0,
                &mut [std::ptr::from_mut(&mut args).cast()],
                Some(stream),
            )?;
        }
        if let Some((output, packing)) = output {
            if output.vectors != join.vectors
                || output.wide.checked_add(u64::from(skip) * 16) != Some(self.wide[3])
            {
                return Err(invalid());
            }
            self.execute(stream)?;
            let packed = match packing {
                SplitPacking::Bf16(packed) => packed,
                SplitPacking::RowE4m3 {
                    kernel,
                    codes,
                    scales,
                } => {
                    let mut args = EditContextArgs {
                        narrow: self.narrow[3],
                        joint: output.wide,
                        text: output.text,
                        image: output.image,
                        codes,
                        scales,
                        skipped: full - rows,
                    };
                    return be.launch_kernel(
                        kernel,
                        full,
                        256,
                        0,
                        &mut [std::ptr::from_mut(&mut args).cast()],
                        Some(stream),
                    );
                }
            };
            let mut split = SplitArgs {
                narrow: self.narrow[3],
                wide: output.wide,
                text: output.text,
                image: output.image,
                packed,
                vectors: output.vectors,
                prefix: output.prefix,
                skip,
            };
            self.shared.descs.dnn.be.launch_kernel(
                output.kernel,
                output.vectors.div_ceil(256),
                256,
                0,
                &mut [std::ptr::from_mut(&mut split).cast()],
                Some(stream),
            )
        } else {
            self.run_packed(stream)
        }
    }

    pub(crate) fn direct_inputs(
        &self,
        rotations: [(u64, u32); 2],
        value: super::lt::VectorCast,
    ) -> Option<[u64; 3]> {
        self.casts?;
        let [q, kv, heads, hd] = self.shape;
        let rows = q.checked_mul(heads)?;
        (q == kv
            && hd == 128
            && rotations == [(self.wide[0], rows), (self.wide[1], rows)]
            && value.src == self.wide[2]
            && value.dst == value.src
            && value.vectors.checked_mul(4)? == rows.checked_mul(hd)?)
        .then_some([self.narrow[0], self.narrow[1], self.narrow[2]])
    }

    pub(crate) fn projection_vectors(
        &self,
        round: super::lt::VectorCast,
        input: u64,
        elements: u64,
    ) -> Option<u32> {
        let [q, _, heads, hd] = self.shape;
        let count = q.checked_mul(heads)?.checked_mul(hd)?;
        (round.src == self.wide[3]
            && round.dst == round.src
            && input == round.src
            && u64::from(count) == elements
            && round.vectors.checked_mul(4)? == count)
            .then_some(round.vectors)
    }

    pub(crate) fn run_projection(
        &self,
        kernel: KernelFn,
        mut vectors: u32,
        mut packed: u64,
        stream: &CudaStream,
    ) -> Result<()> {
        self.execute(stream)?;
        let mut narrow = self.narrow[3];
        let mut wide = self.wide[3];
        self.shared.descs.dnn.be.launch_kernel(
            kernel,
            vectors.div_ceil(256),
            256,
            0,
            &mut [
                std::ptr::from_mut(&mut narrow).cast(),
                std::ptr::from_mut(&mut wide).cast(),
                std::ptr::from_mut(&mut packed).cast(),
                std::ptr::from_mut(&mut vectors).cast(),
            ],
            Some(stream),
        )
    }

    pub(crate) fn pack_inputs(&self, kv: Option<&KvInputs>, stream: &CudaStream) -> Result<()> {
        if let Some(join) = kv {
            self.shared
                .cast
                .convert(self.wide[0], self.narrow[0], false, stream)?;
            let launch = |mut args: KvJoinArgs| {
                self.shared.descs.dnn.be.launch_kernel(
                    join.kernel,
                    args.blocks * 2,
                    256,
                    0,
                    &mut [std::ptr::from_mut(&mut args).cast()],
                    Some(stream),
                )
            };
            if let Some(prefix) = &self.cached_prefix {
                let mut head = join.args;
                head.vectors = head.prefix_vectors;
                head.narrow = [self.narrow[1], self.narrow[2]];
                head.blocks = head.vectors.div_ceil(256);
                launch(head)?;
                let mut target = join.args;
                target.vectors -= target.prefix_vectors;
                target.prefix_vectors = 0;
                target.blocks = target.vectors.div_ceil(256);
                target.wide = head.wide.map(|addr| addr + prefix.wide_target_offset);
                target.narrow = head.narrow.map(|addr| addr + prefix.narrow_target_offset);
                return launch(target);
            }
            return launch(join.args);
        }
        if let Some(prefix) = &self.cached_prefix {
            let target = &self.shared.cast;
            target.convert(self.wide[0], self.narrow[0], false, stream)?;
            for i in [1, 2] {
                prefix
                    .cast
                    .convert(self.wide[i], self.narrow[i], false, stream)?;
                target.convert(
                    self.wide[i] + prefix.wide_target_offset,
                    self.narrow[i] + prefix.narrow_target_offset,
                    false,
                    stream,
                )?;
            }
            return Ok(());
        }
        for i in 0..3 {
            let cast = if i == 0 {
                &self.shared.cast
            } else {
                self.shared.kv_cast.as_ref().unwrap_or(&self.shared.cast)
            };
            cast.convert(self.wide[i], self.narrow[i], false, stream)?;
        }
        Ok(())
    }

    pub(crate) fn run_packed(&self, stream: &CudaStream) -> Result<()> {
        self.execute(stream)?;
        self.shared
            .cast
            .convert(self.narrow[3], self.wide[3], true, stream)
    }

    fn execute(&self, stream: &CudaStream) -> Result<()> {
        let (plan, pack) = match &self.shared.forward {
            Forward::Fa3(binding) => return binding.launch(stream),
            Forward::Dnn { plan, pack, .. } => (*plan, *pack),
        };
        let dnn = &self.shared.descs.dnn;
        // SAFETY: the variant pack references live device buffers on the context's one stream.
        unsafe {
            check(
                (dnn.api.execute)(dnn.handle as Handle, plan as Handle, pack as Handle),
                "execute SDPA",
            )
        }
    }
}
