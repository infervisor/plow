use std::ffi::c_void;
use std::sync::Arc;

use super::{CudaBackend, CudaStream, KernelFn};
use crate::device::{Backend, DeviceMem};
use crate::{Result, RuntimeError};

type Handle = *mut c_void;
type Status = i32;

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Algo {
    data: [u64; 8],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Heuristic {
    algo: Algo,
    workspace: usize,
    state: Status,
    waves: f32,
    reserved: [i32; 4],
}

/// cuBLASLt, first match wins: beside the binary (`<exe>/../lib`, `<exe>`: a deploy bundle ships it
/// there), the system loader's sonames, then the toolkit plowrt was built against.
fn cublaslt_candidates() -> Vec<std::path::PathBuf> {
    super::vendor_library_candidates(&["libcublasLt.so.13", "libcublasLt.so.12", "libcublasLt.so"])
}

/// The cuBLASLt this process binds (the first loadable [`cublaslt_candidates`] entry, as
/// [`Api::load`] picks it) and its `cublasLtGetVersion` (13.4.2 = 130402).
pub fn library() -> std::result::Result<(std::path::PathBuf, usize), String> {
    static LIB: std::sync::OnceLock<std::result::Result<(std::path::PathBuf, usize), String>> =
        std::sync::OnceLock::new();
    LIB.get_or_init(|| {
        let mut last = String::from("no candidate");
        for path in cublaslt_candidates() {
            // SAFETY: optional NVIDIA host library; only its version query is called.
            let lib = match unsafe { libloading::Library::new(&path) } {
                Ok(lib) => lib,
                Err(e) => {
                    last = e.to_string();
                    continue;
                }
            };
            // SAFETY: `size_t cublasLtGetVersion(void)`, every cuBLASLt release.
            let version =
                unsafe { lib.get::<unsafe extern "C" fn() -> usize>(b"cublasLtGetVersion\0") }
                    .map(|f| unsafe { f() })
                    .map_err(|e| format!("{}: cublasLtGetVersion: {e}", path.display()))?;
            return Ok((path, version));
        }
        Err(format!("no loadable cuBLASLt ({last})"))
    })
    .clone()
}

macro_rules! api {
    ($($name:ident: fn($($arg:ty),*) -> Status),+ ;
     optional $($oname:ident: fn($($oarg:ty),*) -> Status),+ $(,)?) => {
        #[allow(non_snake_case)]
        struct Api {
            _lib: libloading::Library,
            $($name: unsafe extern "C" fn($($arg),*) -> Status,)+
            $($oname: Option<unsafe extern "C" fn($($oarg),*) -> Status>,)+
        }
        impl Api {
            #[allow(non_snake_case)]
            fn load() -> Result<Self> {
                let mut last = String::new();
                for path in cublaslt_candidates() {
                    // SAFETY: optional NVIDIA host library, retained with its symbols.
                    let lib = match unsafe { libloading::Library::new(path) } {
                        Ok(lib) => lib,
                        Err(e) => { last = e.to_string(); continue; }
                    };
                    $(let $name = *unsafe {
                        lib.get::<unsafe extern "C" fn($($arg),*) -> Status>(
                            concat!(stringify!($name), "\0").as_bytes())
                    }.map_err(|e| RuntimeError::Device(format!("resolve {}: {e}", stringify!($name))))?;)+
                    $(let $oname = unsafe {
                        lib.get::<unsafe extern "C" fn($($oarg),*) -> Status>(
                            concat!(stringify!($oname), "\0").as_bytes())
                    }.ok().map(|symbol| *symbol);)+
                    return Ok(Self { _lib: lib, $($name,)+ $($oname,)+ });
                }
                Err(RuntimeError::Device(format!("load cuBLASLt: {last}")))
            }
        }
    };
}

api! {
    cublasLtCreate: fn(*mut Handle) -> Status,
    cublasLtDestroy: fn(Handle) -> Status,
    cublasLtMatmulDescCreate: fn(*mut Handle, i32, i32) -> Status,
    cublasLtMatmulDescDestroy: fn(Handle) -> Status,
    cublasLtMatmulDescSetAttribute: fn(Handle, i32, *const c_void, usize) -> Status,
    cublasLtMatrixTransformDescCreate: fn(*mut Handle, i32) -> Status,
    cublasLtMatrixTransformDescDestroy: fn(Handle) -> Status,
    cublasLtMatrixTransform: fn(Handle, Handle, *const f32, *const c_void, Handle, *const f32, *const c_void, Handle, *mut c_void, Handle, Handle) -> Status,
    cublasLtMatrixLayoutCreate: fn(*mut Handle, i32, u64, u64, i64) -> Status,
    cublasLtMatrixLayoutDestroy: fn(Handle) -> Status,
    cublasLtMatrixLayoutSetAttribute: fn(Handle, i32, *const c_void, usize) -> Status,
    cublasLtMatmulPreferenceCreate: fn(*mut Handle) -> Status,
    cublasLtMatmulPreferenceDestroy: fn(Handle) -> Status,
    cublasLtMatmulPreferenceSetAttribute: fn(Handle, i32, *const c_void, usize) -> Status,
    cublasLtMatmulAlgoGetHeuristic: fn(Handle, Handle, Handle, Handle, Handle, Handle, Handle, i32, *mut Heuristic, *mut i32) -> Status,
    cublasLtMatmulAlgoInit: fn(Handle, i32, i32, i32, i32, i32, i32, i32, *mut Algo) -> Status,
    cublasLtMatmulAlgoConfigSetAttribute: fn(*mut Algo, i32, *const c_void, usize) -> Status,
    cublasLtMatmulAlgoCheck: fn(Handle, Handle, Handle, Handle, Handle, Handle, *const Algo, *mut Heuristic) -> Status,
    cublasLtMatmul: fn(Handle, Handle, *const c_void, *const c_void, Handle, *const c_void, Handle, *const c_void, *const c_void, Handle, *mut c_void, Handle, *const Algo, *mut c_void, usize, Handle) -> Status;
    // Experimental in cuBLASLt 13.x (Hopper from 13.4): group shapes and matrix pointers are
    // DEVICE arrays, so a grouped matmul needs no host-side sizes.
    optional cublasLtGroupedMatrixLayoutCreate: fn(*mut Handle, i32, i32, *const c_void, *const c_void, *const c_void) -> Status,
}

fn check(status: Status, op: &str) -> Result<()> {
    if status == 0 {
        Ok(())
    } else {
        Err(RuntimeError::Device(format!(
            "{op}: cuBLASLt status {status}"
        )))
    }
}

/// One line of the per-shape algorithm table (`PLOW_LT_ALGOS`, JSONL). The algorithm is the
/// opaque 64-byte `cublasLtMatmulAlgo_t` the load-time selection picked for exactly this
/// `(m, n, k)` BF16 shape on this GPU; the runtime re-validates it with `cublasLtMatmulAlgoCheck`
/// before use, so a table from another GPU or library version degrades to the heuristic path,
/// never to a wrong launch. Written by the same runtime under `PLOW_LT_ALGOS_WRITE`, so a
/// build stage with a GPU can produce it once and every later load (or a GPU-less emit through
/// tunedb) reuses it instead of re-timing eight candidates per shape at serve start.
#[derive(serde::Serialize, serde::Deserialize, Clone, Debug)]
pub(crate) struct StoredAlgo {
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub dtype: String,
    pub gpu: String,
    /// The eight 64-bit words of `cublasLtMatmulAlgo_t`, hex.
    pub algo: [String; 8],
    pub workspace: usize,
    pub matmul_us: f32,
    /// A [`Lt::pair_plan`] selection (two projections of one input as a strided batch of 2). Its
    /// strides are not keyed: AlgoCheck validates the row against the live layout.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub pair: bool,
    /// The packet instructions' N this plan serves when it differs from `[n]`: a fused q|k|v
    /// plan (`n = nq + nk + nv`) or an lm_head served on its first `n & !15` columns. The build
    /// checks a bundle's projection shapes against these.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub ns: Vec<u32>,
    /// The decode rung widths the selection was timed across, ascending (a widest-rung plan
    /// pinned for every narrower rung, `PLOW_LT_RUNG_ALGOS` off); empty = `m` alone. A row pins
    /// only a plan timed over the same widths: a per-rung pick is not a cross-rung pick.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub rows: Vec<u32>,
}

/// [`StoredAlgo::rows`] of a plan at `m` timed across `rows`.
fn rung_key(m: u32, rows: &[u32]) -> Vec<u32> {
    let mut key = rows.to_vec();
    key.sort_unstable();
    key.dedup();
    if key == [m] {
        key.clear();
    }
    key
}

type StoredKey = (u32, u32, u32, bool, Vec<u32>);

impl StoredAlgo {
    fn to_algo(&self) -> Option<Algo> {
        let mut data = [0u64; 8];
        for (dst, src) in data.iter_mut().zip(&self.algo) {
            *dst = u64::from_str_radix(src, 16).ok()?;
        }
        Some(Algo { data })
    }
}

pub(crate) struct Lt {
    be: Arc<CudaBackend>,
    api: Api,
    handle: usize,
    workspace: DeviceMem,
    /// `PLOW_LT_ALGOS`: `(m, n, k, pair, rows)` whose algorithm is pinned by the table.
    stored: std::collections::HashMap<StoredKey, Algo>,
    /// `PLOW_LT_ALGOS_WRITE`: append every load-time selection here.
    write: Option<std::path::PathBuf>,
    /// Set once this engine has warned that it times a plan no table pins.
    unpinned_warned: std::sync::atomic::AtomicBool,
}

impl Lt {
    /// `assets_dir`: the engine's bundle, whose `cublaslt_algos.jsonl` pins its shapes unless
    /// `PLOW_LT_ALGOS` names a table (or `PLOW_LT_ALGOS_WRITE` is recording one). Per engine, not
    /// per process: two co-served bundles carry two tables.
    pub(crate) fn load(
        be: &Arc<CudaBackend>,
        assets_dir: Option<&std::path::Path>,
    ) -> Result<Arc<Self>> {
        be.bind()?;
        let api = Api::load()?;
        let workspace = be.alloc(0, 256 * 1024 * 1024)?;
        let mut handle = std::ptr::null_mut();
        // SAFETY: output handle valid; the library and CUDA context outlive it.
        unsafe {
            check((api.cublasLtCreate)(&mut handle), "cublasLtCreate")?;
        }
        let nv = &crate::config::RuntimeConfig::get().nv;
        let mut stored = std::collections::HashMap::new();
        let own = assets_dir
            .map(|d| d.join("cublaslt_algos.jsonl"))
            .filter(|p| nv.lt_algos_write.is_none() && p.is_file());
        if let Some(path) = nv.lt_algos.as_deref().map(std::path::PathBuf::from).or(own) {
            let text = std::fs::read_to_string(&path).map_err(|e| {
                RuntimeError::Device(format!("PLOW_LT_ALGOS {}: {e}", path.display()))
            })?;
            for line in text.lines().filter(|l| !l.trim().is_empty()) {
                let rec: StoredAlgo = serde_json::from_str(line)
                    .map_err(|e| RuntimeError::Device(format!("PLOW_LT_ALGOS: bad record: {e}")))?;
                if rec.dtype != "bf16" {
                    continue;
                }
                if let Some(algo) = rec.to_algo() {
                    let rows = rung_key(rec.m, &rec.rows);
                    stored.insert((rec.m, rec.n, rec.k, rec.pair, rows), algo);
                }
            }
            tracing::info!(
                path = %path.display(),
                shapes = stored.len(),
                "cuBLASLt algorithm table loaded"
            );
        }
        let write = nv.lt_algos_write.as_deref().map(std::path::PathBuf::from);
        Ok(Arc::new(Self {
            be: be.clone(),
            api,
            handle: handle as usize,
            workspace,
            stored,
            write,
            unpinned_warned: std::sync::atomic::AtomicBool::new(false),
        }))
    }

    #[allow(clippy::too_many_arguments)]
    fn record(
        &self,
        (m, n, k): (u32, u32, u32),
        pair: bool,
        ns: &[u32],
        rows: &[u32],
        algo: &Algo,
        workspace: usize,
        matmul_us: f32,
    ) {
        let Some(path) = &self.write else { return };
        let rec = StoredAlgo {
            m,
            n,
            k,
            dtype: "bf16".into(),
            gpu: self.be.device_name().to_string(),
            algo: std::array::from_fn(|i| format!("{:016x}", algo.data[i])),
            workspace,
            matmul_us,
            pair,
            ns: if ns == [n] { Vec::new() } else { ns.to_vec() },
            rows: rung_key(m, rows),
        };
        let line = match serde_json::to_string(&rec) {
            Ok(s) => s,
            Err(e) => {
                tracing::warn!(error = %e, "cuBLASLt algorithm record not serialized");
                return;
            }
        };
        use std::io::Write as _;
        let result = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
            .and_then(|mut f| writeln!(f, "{line}"));
        if let Err(e) = result {
            tracing::warn!(error = %e, path = %path.display(), "cuBLASLt algorithm record not written");
        }
    }

    /// `rows`: the routed decode rungs the plan's algorithm will serve (it is pinned for all of
    /// them); load-time timing then sums over those widths instead of timing `m` alone. `ns`: the
    /// packet instructions' N it serves (recorded with the selection, see [`StoredAlgo::ns`]).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn plan(
        self: &Arc<Self>,
        m: u32,
        n: u32,
        k: u32,
        weight: u64,
        template: Option<&Plan>,
        rows: &[u32],
        ns: &[u32],
    ) -> Result<Arc<Plan>> {
        self.plan_impl(m, n, k, weight, template, None, rows, ns)
    }

    pub(crate) fn fp8_plan(
        self: &Arc<Self>,
        m: u32,
        n: u32,
        k: u32,
        weight_scale: u64,
        input_scale: u64,
        fast_accum: bool,
        block: bool,
    ) -> Result<Arc<Plan>> {
        self.be.bind()?;
        let mut plan = Plan {
            lt: self.clone(),
            shape: (m, n, k),
            desc: 0,
            w: 0,
            a: 0,
            c: 0,
            algo: Algo::default(),
        };
        let mut raw = std::ptr::null_mut();
        // CUDA 12.9: E4M3=28, BF16=14, OUTER_VEC_32F=3, VEC128_32F=4, BLK128x128_32F=5. A is W^T,
        // B is X. Block route: weight scales [N/128][K/128], activation scales [K/128][m] (m
        // padded to 4), measured exact against an f64 dequant on cuBLASLt 13.4 (sm_90).
        let (a_mode, b_mode) = if block { (5, 4) } else { (3, 3) };
        // SAFETY: CUDA C ABI; Plan owns descriptors and the route retains the scale buffers.
        unsafe {
            check(
                (self.api.cublasLtMatmulDescCreate)(&mut raw, 68, 0),
                "FP8 Lt descriptor",
            )?;
            plan.desc = raw as usize;
            for (attr, value) in [(3, 1i32), (31, a_mode), (32, b_mode)] {
                check(
                    (self.api.cublasLtMatmulDescSetAttribute)(
                        raw,
                        attr,
                        &value as *const _ as *const c_void,
                        size_of::<i32>(),
                    ),
                    "FP8 Lt mode",
                )?;
            }
            // CUBLASLT_MATMUL_DESC_FAST_ACCUM = 25 (int8).
            if fast_accum {
                check(
                    (self.api.cublasLtMatmulDescSetAttribute)(
                        raw,
                        25,
                        &1i8 as *const _ as *const c_void,
                        size_of::<i8>(),
                    ),
                    "FP8 Lt fast accumulation",
                )?;
            }
            for (attr, value) in [(17, weight_scale), (18, input_scale)] {
                check(
                    (self.api.cublasLtMatmulDescSetAttribute)(
                        raw,
                        attr,
                        &value as *const _ as *const c_void,
                        size_of::<u64>(),
                    ),
                    "FP8 Lt scale",
                )?;
            }
            for (dst, dtype, rows, cols, ld) in [
                (&mut plan.w, 28, k as u64, n as u64, k as i64),
                (&mut plan.a, 28, k as u64, m as u64, k as i64),
                (&mut plan.c, 14, n as u64, m as u64, n as i64),
            ] {
                raw = std::ptr::null_mut();
                check(
                    (self.api.cublasLtMatrixLayoutCreate)(&mut raw, dtype, rows, cols, ld),
                    "FP8 Lt layout",
                )?;
                *dst = raw as usize;
            }
            let mut pref = std::ptr::null_mut();
            check(
                (self.api.cublasLtMatmulPreferenceCreate)(&mut pref),
                "FP8 Lt preference",
            )?;
            let result = (|| {
                let bytes = self.workspace.len as usize;
                check(
                    (self.api.cublasLtMatmulPreferenceSetAttribute)(
                        pref,
                        1,
                        &bytes as *const _ as *const c_void,
                        size_of::<usize>(),
                    ),
                    "FP8 Lt workspace",
                )?;
                let mut results = [Heuristic::default(); 32];
                let mut count = 0;
                check(
                    (self.api.cublasLtMatmulAlgoGetHeuristic)(
                        self.handle as Handle,
                        plan.desc as Handle,
                        plan.w as Handle,
                        plan.a as Handle,
                        plan.c as Handle,
                        plan.c as Handle,
                        pref,
                        results.len() as i32,
                        results.as_mut_ptr(),
                        &mut count,
                    ),
                    "FP8 Lt heuristic",
                )?;
                plan.algo = results
                    .get(..count as usize)
                    .unwrap_or(&[])
                    .iter()
                    .find(|r| r.state == 0 && r.workspace <= bytes)
                    .ok_or_else(|| {
                        RuntimeError::Device(
                            "no supported FP8 vector-scale cuBLASLt algorithm".into(),
                        )
                    })?
                    .algo;
                Ok(())
            })();
            (self.api.cublasLtMatmulPreferenceDestroy)(pref);
            result?;
        }
        Ok(Arc::new(plan))
    }

    /// Two same-shape projections of one input as a strided batch of 2 (input batch stride 0):
    /// `weight`/`output` are batch 0, `pair` gives batch 1's element offsets.
    pub(crate) fn pair_plan(
        self: &Arc<Self>,
        m: u32,
        n: u32,
        k: u32,
        weight: u64,
        pair: Pair,
        template: Option<&Plan>,
        rows: &[u32],
    ) -> Result<Arc<Plan>> {
        self.plan_impl(m, n, k, weight, template, Some(pair), rows, &[n])
    }

    #[allow(clippy::too_many_arguments)]
    fn plan_impl(
        self: &Arc<Self>,
        m: u32,
        n: u32,
        k: u32,
        weight: u64,
        template: Option<&Plan>,
        pair: Option<Pair>,
        rows: &[u32],
        ns: &[u32],
    ) -> Result<Arc<Plan>> {
        if template.is_some_and(|p| {
            !Arc::ptr_eq(self, &p.lt) || p.shape.0 < m || (p.shape.1, p.shape.2) != (n, k)
        }) {
            return Err(RuntimeError::Rejected(
                "cuBLASLt rung template geometry differs".into(),
            ));
        }
        self.be.bind()?;
        let mut plan = Plan {
            lt: self.clone(),
            shape: (m, n, k),
            desc: 0,
            w: 0,
            a: 0,
            c: 0,
            algo: Algo::default(),
        };
        let mut raw = std::ptr::null_mut();
        // CUDA headers: BF16=14, FP32=0, COMPUTE_32F=68, TRANSA attribute=3, OP_T=1.
        // SAFETY: exact CUDA 12/13 C ABI; Plan drops any descriptors created before an error.
        unsafe {
            check(
                (self.api.cublasLtMatmulDescCreate)(&mut raw, 68, 0),
                "Lt descriptor",
            )?;
            plan.desc = raw as usize;
            let trans = 1i32;
            check(
                (self.api.cublasLtMatmulDescSetAttribute)(
                    raw,
                    3,
                    &trans as *const _ as *const c_void,
                    size_of::<i32>(),
                ),
                "Lt transpose",
            )?;
            let strides = pair.map_or([0; 3], |p| [p.w_stride, 0, p.c_stride]);
            for ((dst, rows, cols, ld), stride) in [
                (&mut plan.w, k as u64, n as u64, k as i64),
                (&mut plan.a, k as u64, m as u64, k as i64),
                (&mut plan.c, n as u64, m as u64, n as i64),
            ]
            .into_iter()
            .zip(strides)
            {
                raw = std::ptr::null_mut();
                check(
                    (self.api.cublasLtMatrixLayoutCreate)(&mut raw, 14, rows, cols, ld),
                    "Lt layout",
                )?;
                *dst = raw as usize;
                if pair.is_some() {
                    let batch = 2i32;
                    // Layout attributes: BATCH_COUNT = 5 (i32), STRIDED_BATCH_OFFSET = 6 (i64).
                    check(
                        (self.api.cublasLtMatrixLayoutSetAttribute)(
                            raw,
                            5,
                            &batch as *const _ as *const c_void,
                            size_of::<i32>(),
                        ),
                        "Lt pair batch",
                    )?;
                    check(
                        (self.api.cublasLtMatrixLayoutSetAttribute)(
                            raw,
                            6,
                            &stride as *const i64 as *const c_void,
                            size_of::<i64>(),
                        ),
                        "Lt pair batch stride",
                    )?;
                }
            }
            // A rung template pins the widest rung's algorithm; a stored table pins the shape's.
            // Both go through AlgoCheck, so a stale or foreign entry is refused here rather
            // than at launch.
            let stored = self
                .stored
                .get(&(m, n, k, pair.is_some(), rung_key(m, rows)))
                .copied();
            let pinned = template.map(|t| t.algo).or(stored);
            if let Some(algo) = pinned {
                plan.algo = algo;
                let mut result = Heuristic::default();
                check(
                    (self.api.cublasLtMatmulAlgoCheck)(
                        self.handle as Handle,
                        plan.desc as Handle,
                        plan.w as Handle,
                        plan.a as Handle,
                        plan.c as Handle,
                        plan.c as Handle,
                        &plan.algo,
                        &mut result,
                    ),
                    "Lt rung algorithm",
                )?;
                let fits = result.state == 0 && result.workspace <= self.workspace.len as usize;
                if fits {
                    if template.is_none() {
                        tracing::info!(
                            m,
                            n,
                            k,
                            workspace = result.workspace,
                            "cuBLASLt stored algorithm pinned"
                        );
                    }
                    return Ok(Arc::new(plan));
                }
                if template.is_some() {
                    return Err(RuntimeError::Rejected(
                        "cuBLASLt widest algorithm cannot serve narrower rung".into(),
                    ));
                }
                // A stored entry from another GPU or library version: fall through to the
                // heuristic + load-time timing, which is exactly what produced the table.
                tracing::warn!(
                    m,
                    n,
                    k,
                    "cuBLASLt stored algorithm rejected by AlgoCheck; re-selecting"
                );
                plan.algo = Algo::default();
            }
            let mut pref = std::ptr::null_mut();
            check(
                (self.api.cublasLtMatmulPreferenceCreate)(&mut pref),
                "Lt preference",
            )?;
            let result = (|| {
                let bytes = self.workspace.len as usize;
                check(
                    (self.api.cublasLtMatmulPreferenceSetAttribute)(
                        pref,
                        1,
                        &bytes as *const _ as *const c_void,
                        size_of::<usize>(),
                    ),
                    "Lt workspace",
                )?;
                let mut results = [Heuristic::default(); 32];
                let mut count = 0;
                check(
                    (self.api.cublasLtMatmulAlgoGetHeuristic)(
                        self.handle as Handle,
                        plan.desc as Handle,
                        plan.w as Handle,
                        plan.a as Handle,
                        plan.c as Handle,
                        plan.c as Handle,
                        pref,
                        results.len() as i32,
                        results.as_mut_ptr(),
                        &mut count,
                    ),
                    "Lt heuristic",
                )?;
                let winner = results
                    .get(..count as usize)
                    .unwrap_or(&[])
                    .iter()
                    .find(|r| r.state == 0 && r.workspace <= bytes)
                    .ok_or_else(|| {
                        RuntimeError::Device("no supported BF16 cuBLASLt algorithm".into())
                    })?;
                plan.algo = winner.algo;
                // More than the top 8 only when timing spans several rungs.
                let count = if rows.len() > 1 { count } else { count.min(8) };
                plan.select(
                    results.get(..count as usize).unwrap_or(&[]),
                    m,
                    n,
                    k,
                    weight,
                    pair,
                    rows,
                    ns,
                )?;
                Ok(())
            })();
            (self.api.cublasLtMatmulPreferenceDestroy)(pref);
            result?;
        }
        Ok(Arc::new(plan))
    }

    /// `ld >= n` is the row pitch of the score matrix in ITS element type: `Scores` writes f32
    /// scores when `scores_f32` (bf16 x bf16 -> f32), `Values` always reads bf16 probabilities.
    /// The shape is only known at launch, so the algorithm is the first heuristic result: no
    /// load-time timing, no stored table.
    ///
    /// `group > 1` is the GQA form: a strided batch of `group` query heads sharing one K/V
    /// head (batch stride 0). Q, S and O rows then interleave `heads` heads: row `r` of batch
    /// `b` is `r * heads + b` in head units, so the score tile keeps the one-KV-head layout.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn attention_plan(
        self: &Arc<Self>,
        kind: AttentionGemm,
        scores_f32: bool,
        m: u32,
        n: u32,
        ld: u32,
        hd: u32,
        group: u32,
        heads: u32,
    ) -> Result<Plan> {
        self.be.bind()?;
        let mut plan = Plan {
            lt: self.clone(),
            shape: (m, n, hd),
            desc: 0,
            w: 0,
            a: 0,
            c: 0,
            algo: Algo::default(),
        };
        let (m, n, ld, hd) = (m as u64, n as u64, ld as i64, hd as u64);
        let (batch, rows) = if group > 1 {
            (group as i32, heads as i64)
        } else {
            (1, 1)
        };
        // (dtype, rows, cols, ld, batch stride); CUDA header dtypes: BF16 = 14, FP32 = 0.
        let layouts = match kind {
            AttentionGemm::Scores => [
                (14, hd, n, hd as i64, 0),
                (14, hd, m, rows * hd as i64, hd as i64),
                (if scores_f32 { 0 } else { 14 }, n, m, rows * ld, ld),
            ],
            AttentionGemm::Values => [
                (14, hd, n, hd as i64, 0),
                (14, n, m, rows * ld, ld),
                (14, hd, m, rows * hd as i64, hd as i64),
            ],
        };
        let mut raw = std::ptr::null_mut();
        // SAFETY: same CUDA C ABI constants as `plan`; Plan drops what was created on error.
        unsafe {
            check(
                (self.api.cublasLtMatmulDescCreate)(&mut raw, 68, 0),
                "Lt attention descriptor",
            )?;
            plan.desc = raw as usize;
            if kind == AttentionGemm::Scores {
                let trans = 1i32;
                check(
                    (self.api.cublasLtMatmulDescSetAttribute)(
                        raw,
                        3,
                        &trans as *const _ as *const c_void,
                        size_of::<i32>(),
                    ),
                    "Lt attention transpose",
                )?;
            }
            for (dst, (dtype, rows, cols, pitch, stride)) in [&mut plan.w, &mut plan.a, &mut plan.c]
                .into_iter()
                .zip(layouts)
            {
                raw = std::ptr::null_mut();
                check(
                    (self.api.cublasLtMatrixLayoutCreate)(&mut raw, dtype, rows, cols, pitch),
                    "Lt attention layout",
                )?;
                *dst = raw as usize;
                if batch > 1 {
                    // Layout attributes: BATCH_COUNT = 5 (i32), STRIDED_BATCH_OFFSET = 6 (i64).
                    check(
                        (self.api.cublasLtMatrixLayoutSetAttribute)(
                            raw,
                            5,
                            &batch as *const _ as *const c_void,
                            size_of::<i32>(),
                        ),
                        "Lt attention batch",
                    )?;
                    check(
                        (self.api.cublasLtMatrixLayoutSetAttribute)(
                            raw,
                            6,
                            &stride as *const i64 as *const c_void,
                            size_of::<i64>(),
                        ),
                        "Lt attention batch stride",
                    )?;
                }
            }
            let mut pref = std::ptr::null_mut();
            check(
                (self.api.cublasLtMatmulPreferenceCreate)(&mut pref),
                "Lt preference",
            )?;
            let bytes = self.workspace.len as usize;
            let mut results = [Heuristic::default(); 4];
            let mut count = 0;
            let status = check(
                (self.api.cublasLtMatmulPreferenceSetAttribute)(
                    pref,
                    1,
                    &bytes as *const _ as *const c_void,
                    size_of::<usize>(),
                ),
                "Lt workspace",
            )
            .and_then(|()| {
                check(
                    (self.api.cublasLtMatmulAlgoGetHeuristic)(
                        self.handle as Handle,
                        plan.desc as Handle,
                        plan.w as Handle,
                        plan.a as Handle,
                        plan.c as Handle,
                        plan.c as Handle,
                        pref,
                        results.len() as i32,
                        results.as_mut_ptr(),
                        &mut count,
                    ),
                    "Lt attention heuristic",
                )
            });
            (self.api.cublasLtMatmulPreferenceDestroy)(pref);
            status?;
            plan.algo = results
                .get(..count as usize)
                .unwrap_or(&[])
                .iter()
                .find(|r| r.state == 0 && r.workspace <= bytes)
                .ok_or_else(|| {
                    RuntimeError::Device("no supported BF16 cuBLASLt attention algorithm".into())
                })?
                .algo;
        }
        Ok(plan)
    }
}

#[derive(Clone, Copy)]
pub(crate) struct VectorCast {
    pub(crate) kernel: KernelFn,
    pub(crate) src: u64,
    pub(crate) dst: u64,
    pub(crate) vectors: u32,
}

impl VectorCast {
    pub(crate) fn run(&self, be: &CudaBackend, stream: &CudaStream) -> Result<()> {
        let (mut src, mut dst, mut vectors) = (self.src, self.dst, self.vectors);
        be.launch_kernel(
            self.kernel,
            vectors.div_ceil(256),
            256,
            0,
            &mut [
                std::ptr::from_mut(&mut src).cast(),
                std::ptr::from_mut(&mut dst).cast(),
                std::ptr::from_mut(&mut vectors).cast(),
            ],
            Some(stream),
        )
    }
}

pub(crate) struct Bf16Cast {
    native: Option<([KernelFn; 2], u32)>,
    lt: Arc<Lt>,
    transform: usize,
    wide: usize,
    narrow: usize,
}

impl Bf16Cast {
    pub(crate) fn new(
        lt: &Arc<Lt>,
        rows: u32,
        cols: u32,
        kernels: Option<[KernelFn; 2]>,
    ) -> Result<Self> {
        lt.be.bind()?;
        let mut plan = Self {
            lt: lt.clone(),
            native: kernels.zip(
                rows.checked_mul(cols)
                    .filter(|n| *n >= 65536 && *n % 4 == 0)
                    .map(|n| n / 4),
            ),
            transform: 0,
            wide: 0,
            narrow: 0,
        };
        let mut raw = std::ptr::null_mut();
        // SAFETY: each output handle is owned by this plan, including on partial failure.
        unsafe {
            check(
                (lt.api.cublasLtMatrixTransformDescCreate)(&mut raw, 0),
                "Lt cast descriptor",
            )?;
            plan.transform = raw as usize;
            for (ty, dst) in [(0, &mut plan.wide), (14, &mut plan.narrow)] {
                check(
                    (lt.api.cublasLtMatrixLayoutCreate)(
                        &mut raw,
                        ty,
                        cols.into(),
                        rows.into(),
                        cols.into(),
                    ),
                    "Lt cast layout",
                )?;
                *dst = raw as usize;
            }
        }
        Ok(plan)
    }

    pub(crate) fn convert(
        &self,
        src: u64,
        dst: u64,
        widen: bool,
        stream: &CudaStream,
    ) -> Result<()> {
        let lt = &self.lt;
        if let Some((kernels, vectors)) = self.native {
            let aligned = if widen {
                src % 8 == 0 && dst % 16 == 0
            } else {
                src % 16 == 0 && dst % 8 == 0
            };
            if aligned {
                return VectorCast {
                    kernel: kernels[usize::from(widen)],
                    src,
                    dst,
                    vectors,
                }
                .run(&lt.be, stream);
            }
        }
        lt.be.bind()?;
        let (a, b) = if widen {
            (self.narrow, self.wide)
        } else {
            (self.wide, self.narrow)
        };
        // SAFETY: the route validates both matrix extents before constructing this plan.
        unsafe {
            check(
                (lt.api.cublasLtMatrixTransform)(
                    lt.handle as Handle,
                    self.transform as Handle,
                    &1.0,
                    src as *const _,
                    a as Handle,
                    &0.0,
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    dst as *mut _,
                    b as Handle,
                    stream.raw as Handle,
                ),
                "Lt cast activation",
            )
        }
    }
}

impl Drop for Bf16Cast {
    fn drop(&mut self) {
        let lt = &self.lt;
        if lt.be.bind().is_ok() {
            // SAFETY: each nonzero handle belongs to this plan.
            unsafe {
                for layout in [self.wide, self.narrow] {
                    if layout != 0 {
                        (lt.api.cublasLtMatrixLayoutDestroy)(layout as Handle);
                    }
                }
                if self.transform != 0 {
                    (lt.api.cublasLtMatrixTransformDescDestroy)(self.transform as Handle);
                }
            }
        }
    }
}

pub(crate) struct SplitBiasProjection {
    gemm: Plan,
    input: Bf16Cast,
    bias: Bf16Cast,
    output: Bf16Cast,
    narrow: [u64; 3],
}

impl SplitBiasProjection {
    pub(crate) fn new(
        lt: &Arc<Lt>,
        m: u32,
        n: u32,
        k: u32,
        parts: u32,
        base: u64,
        kernels: Option<[KernelFn; 2]>,
    ) -> Result<Self> {
        let x = base;
        let y = x + 2 * u64::from(m) * u64::from(k);
        let bias = y + 2 * u64::from(m) * u64::from(n);
        let mut gemm = lt.attention_plan(AttentionGemm::Scores, false, m, n, n, k, 1, 1)?;
        let epilogue = 4i32;
        let api = &lt.api;
        let mut algo = Algo::default();
        unsafe {
            check(
                (api.cublasLtMatmulDescSetAttribute)(
                    gemm.desc as Handle,
                    7,
                    std::ptr::from_ref(&epilogue).cast(),
                    size_of::<i32>(),
                ),
                "Lt split projection bias epilogue",
            )?;
            check(
                (api.cublasLtMatmulDescSetAttribute)(
                    gemm.desc as Handle,
                    8,
                    std::ptr::from_ref(&bias).cast(),
                    size_of::<u64>(),
                ),
                "Lt split projection bias pointer",
            )?;
            check(
                (api.cublasLtMatmulAlgoInit)(
                    lt.handle as Handle,
                    68,
                    0,
                    14,
                    14,
                    14,
                    14,
                    23,
                    &mut algo,
                ),
                "Lt vision BF16 algorithm",
            )?;
            for (kind, value) in [(1, 24u32), (2, parts), (3, u32::from(parts > 1)), (6, 15)] {
                check(
                    (api.cublasLtMatmulAlgoConfigSetAttribute)(
                        &mut algo,
                        kind,
                        std::ptr::from_ref(&value).cast(),
                        size_of::<u32>(),
                    ),
                    "Lt vision BF16 reduction",
                )?;
            }
            let mut supported = Heuristic::default();
            check(
                (api.cublasLtMatmulAlgoCheck)(
                    lt.handle as Handle,
                    gemm.desc as Handle,
                    gemm.w as Handle,
                    gemm.a as Handle,
                    gemm.c as Handle,
                    gemm.c as Handle,
                    &algo,
                    &mut supported,
                ),
                "Lt check vision BF16 reduction",
            )?;
            if supported.state != 0 || supported.workspace as u64 > lt.workspace.len {
                return Err(RuntimeError::Device(
                    "unsupported vision BF16 workspace".into(),
                ));
            }
        }
        gemm.algo = algo;
        Ok(Self {
            gemm,
            input: Bf16Cast::new(lt, m, k, kernels)?,
            bias: Bf16Cast::new(lt, 1, n, kernels)?,
            output: Bf16Cast::new(lt, m, n, kernels)?,
            narrow: [x, y, bias],
        })
    }

    pub(crate) fn run(&self, [y, x, w, b]: [u64; 4], stream: &CudaStream) -> Result<()> {
        let [nx, ny, nb] = self.narrow;
        self.input.convert(x, nx, false, stream)?;
        self.bias.convert(b, nb, false, stream)?;
        self.gemm.run(nx, w, ny, stream)?;
        self.output.convert(ny, y, true, stream)
    }
}

pub(crate) struct Projection {
    gemm: Plan,
    cast: Bf16Cast,
}

impl Projection {
    pub(crate) fn new(
        lt: &Arc<Lt>,
        m: u32,
        n: u32,
        k: u32,
        kernels: Option<[KernelFn; 2]>,
    ) -> Result<Self> {
        // Scores has exactly the row-major X[m,k] W[n,k]^T -> Y[m,n] layout.
        let gemm = lt.attention_plan(AttentionGemm::Scores, true, m, n, n, k, 1, 1)?;
        Ok(Self {
            gemm,
            cast: Bf16Cast::new(lt, m, k, kernels)?,
        })
    }
    // Lt 13.1.1 algorithm 66, unsplit K.
    const KLEIN_SWIGLU_F32_ALGO: [u64; 8] = [
        0xd1_0000_0042,
        0x1_0000_0023,
        0,
        0x3_0000_0000_0004,
        0x1_fc35_0000_0001,
        0xe_0000_000e,
        0x44_0000_0000,
        0,
    ];

    pub(crate) fn supports_swiglu_bf16_output(&self) -> bool {
        let mut expected = Self::KLEIN_SWIGLU_F32_ALGO;
        match self.gemm.shape {
            (4176, 18432, 3072) => {}
            (4096, 24576, 4096) => {
                expected[0] = 0xf8_0000_0042;
                expected[3] = 0x5_0000_0000_0007;
            }
            _ => return false,
        }
        self.gemm.algo.data == expected
    }

    pub(crate) fn swiglu_bf16_output_plan(&self) -> Result<Option<Plan>> {
        let mut bf16 = self.gemm.algo.data;
        bf16[6] = 0x44_000e_000e;
        let (m, n, k) = self.gemm.shape;
        let narrow = self
            .gemm
            .lt
            .attention_plan(AttentionGemm::Scores, false, m, n, n, k, 1, 1)?;
        Ok((narrow.algo.data == bf16).then_some(narrow))
    }

    pub(crate) fn pack_input(&self, x: u64, packed: u64, stream: &CudaStream) -> Result<()> {
        self.cast.convert(x, packed, false, stream)
    }

    pub(crate) fn run(
        &self,
        x: u64,
        w: u64,
        y: u64,
        packed: u64,
        stream: &CudaStream,
    ) -> Result<()> {
        self.cast.convert(x, packed, false, stream)?;
        self.run_packed(packed, w, y, stream)
    }

    pub(crate) fn run_packed(
        &self,
        packed: u64,
        w: u64,
        y: u64,
        stream: &CudaStream,
    ) -> Result<()> {
        self.gemm.run(packed, w, y, stream)
    }
}

/// The two GEMMs of dense attention over row-major BF16 operands with one KV head.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum AttentionGemm {
    /// `S[m][ld] = alpha * Q[m][hd] . K[n][hd]^T`; `matmul` operands `(K, Q, S)`.
    Scores,
    /// `O[m][hd] = P[m][ld] . V[n][hd]`; `matmul` operands `(V, P, O)`.
    Values,
}

/// Device-side operands of a grouped matmul `C_g[m_g, n] = A_g[m_g, k] * W_g[n, k]^T` (row-major).
/// Every array has `groups` entries and lives on the device for the plan's lifetime.
pub(crate) struct GroupedDims {
    pub groups: u32,
    pub n: u32,
    pub k: u32,
    /// `i32`: `m_g`, rewritten on the device before each launch.
    pub rows: u64,
    /// `i32` constants: every entry `n`, every entry `k`.
    pub n_array: u64,
    pub k_array: u64,
    /// Expected `m_g`; only steers the heuristic.
    pub average_rows: u32,
    /// e4m3 `W` and `A` (unit scales, fast accumulation) instead of bf16; `C` stays bf16.
    pub fp8: bool,
}

/// Device `i32[groups]` arrays of a grouped attention GEMM's per-group shapes (see
/// [`AttentionGemm`]): `hd` every entry the head dim, `m` score rows, `n` the 8-aligned KV
/// extent, `ld_s` / `ld_p` the score row pitch in S / P elements. Rewritten on the device
/// before each launch; a group with `m = 0` does nothing.
pub(crate) struct GroupedAttention {
    pub groups: u32,
    pub head_dim: u32,
    pub hd: u64,
    pub m: u64,
    pub n: u64,
    pub ld_s: u64,
    pub ld_p: u64,
    /// Expected shapes; only steer the heuristic.
    pub average_m: u32,
    pub average_n: u32,
}

/// One column-major grouped layout: `(dtype, rows, cols, ld)` device `i32` arrays.
type GroupedLayout = (i32, u64, u64, u64);

impl Lt {
    pub(crate) fn has_grouped(&self) -> bool {
        self.api.cublasLtGroupedMatrixLayoutCreate.is_some()
    }

    /// The plan comes back unselected: every runnable heuristic candidate is a
    /// [`GroupedPlan::candidates`] entry, best-first by the heuristic.
    pub(crate) fn grouped_plan(self: &Arc<Self>, dims: &GroupedDims) -> Result<GroupedPlan> {
        // Column-major views of the row-major operands: W is k x n, A is k x m_g, C is n x m_g.
        // CUDA_R_8F_E4M3 = 28, CUDA_R_16BF = 14.
        let input = if dims.fp8 { 28 } else { 14 };
        let plan = self.grouped_plan_raw(
            true,
            dims.fp8,
            1.0,
            dims.groups,
            [
                (input, dims.k_array, dims.n_array, dims.k_array),
                (input, dims.k_array, dims.rows, dims.k_array),
                (14, dims.n_array, dims.rows, dims.n_array),
            ],
            [
                u64::from(dims.k),
                u64::from(dims.n),
                u64::from(dims.average_rows.max(1)),
            ],
        )?;
        Ok(plan)
    }

    /// The grouped form of [`Self::attention_plan`]: `alpha` scales the scores. The plan comes
    /// back unselected: every heuristic candidate is a [`GroupedPlan::candidates`] entry.
    pub(crate) fn grouped_attention_plan(
        self: &Arc<Self>,
        kind: AttentionGemm,
        scores_f32: bool,
        alpha: f32,
        dims: &GroupedAttention,
    ) -> Result<GroupedPlan> {
        let hd = u64::from(dims.head_dim);
        let (layouts, averages) = match kind {
            AttentionGemm::Scores => (
                [
                    (14, dims.hd, dims.n, dims.hd),
                    (14, dims.hd, dims.m, dims.hd),
                    (if scores_f32 { 0 } else { 14 }, dims.n, dims.m, dims.ld_s),
                ],
                [hd, u64::from(dims.average_n), u64::from(dims.average_m)],
            ),
            AttentionGemm::Values => (
                [
                    (14, dims.hd, dims.n, dims.hd),
                    (14, dims.n, dims.m, dims.ld_p),
                    (14, dims.hd, dims.m, dims.hd),
                ],
                [u64::from(dims.average_n), hd, u64::from(dims.average_m)],
            ),
        };
        self.grouped_plan_raw(
            kind == AttentionGemm::Scores,
            false,
            alpha,
            dims.groups,
            layouts,
            averages,
        )
    }

    /// `layouts` = `[W, A, C]`; `averages` = `[reduction dim, D rows, D cols]` for the heuristic.
    /// The plan's `candidates` are every runnable heuristic result, best-first by the heuristic.
    fn grouped_plan_raw(
        self: &Arc<Self>,
        transpose_w: bool,
        fast_accum: bool,
        alpha: f32,
        groups: u32,
        layouts: [GroupedLayout; 3],
        averages: [u64; 3],
    ) -> Result<GroupedPlan> {
        let create = self.api.cublasLtGroupedMatrixLayoutCreate.ok_or_else(|| {
            RuntimeError::Rejected(
                "cuBLASLt has no grouped matmul (Hopper needs cuBLAS 13.4 or newer)".into(),
            )
        })?;
        self.be.bind()?;
        let scalars = self.be.alloc(0, 8)?;
        let host: [f32; 2] = [alpha, 0.0];
        self.be.upload(&scalars, 0, bytemuck::cast_slice(&host))?;
        let mut plan = GroupedPlan {
            lt: self.clone(),
            desc: 0,
            w: 0,
            a: 0,
            c: 0,
            algo: Algo::default(),
            candidates: Vec::new(),
            scalars,
        };
        let mut raw = std::ptr::null_mut();
        // CUDA headers: BF16=14, FP32=0, COMPUTE_32F=68, scale FP32=0, POINTER_MODE attribute=2
        // (DEVICE=1), TRANSA attribute=3 (OP_T=1), preference MAX_WORKSPACE=1,
        // GROUPED_AVERAGE_REDUCTION_DIM=13, GROUPED_DESC_D_AVERAGE_ROWS=14 / _COLS=15.
        // SAFETY: exact CUDA 13 C ABI; GroupedPlan drops any descriptors created before an error.
        unsafe {
            check(
                (self.api.cublasLtMatmulDescCreate)(&mut raw, 68, 0),
                "Lt grouped descriptor",
            )?;
            plan.desc = raw as usize;
            let attributes: &[(i32, i32)] = if transpose_w {
                &[(3, 1), (2, 1)]
            } else {
                &[(2, 1)]
            };
            for &(attribute, value) in attributes {
                check(
                    (self.api.cublasLtMatmulDescSetAttribute)(
                        raw,
                        attribute,
                        &value as *const _ as *const c_void,
                        size_of::<i32>(),
                    ),
                    "Lt grouped descriptor attribute",
                )?;
            }
            // CUBLASLT_MATMUL_DESC_FAST_ACCUM = 25 (int8).
            if fast_accum {
                check(
                    (self.api.cublasLtMatmulDescSetAttribute)(
                        raw,
                        25,
                        &1i8 as *const _ as *const c_void,
                        size_of::<i8>(),
                    ),
                    "Lt grouped fast accumulation",
                )?;
            }
            for (dst, (dtype, rows, cols, ld)) in [&mut plan.w, &mut plan.a, &mut plan.c]
                .into_iter()
                .zip(layouts)
            {
                raw = std::ptr::null_mut();
                check(
                    create(
                        &mut raw,
                        dtype,
                        groups as i32,
                        rows as *const c_void,
                        cols as *const c_void,
                        ld as *const c_void,
                    ),
                    "Lt grouped layout",
                )?;
                *dst = raw as usize;
            }
            let mut pref = std::ptr::null_mut();
            check(
                (self.api.cublasLtMatmulPreferenceCreate)(&mut pref),
                "Lt preference",
            )?;
            let result = (|| {
                let bytes = self.workspace.len as usize;
                check(
                    (self.api.cublasLtMatmulPreferenceSetAttribute)(
                        pref,
                        1,
                        &bytes as *const _ as *const c_void,
                        size_of::<usize>(),
                    ),
                    "Lt workspace",
                )?;
                // The 13.4 header declares these `uint32_t`; the library's storage is 8 bytes
                // and a 4-byte write is rejected with CUBLAS_STATUS_INVALID_VALUE.
                for (attribute, value) in [13, 14, 15].into_iter().zip(averages) {
                    check(
                        (self.api.cublasLtMatmulPreferenceSetAttribute)(
                            pref,
                            attribute,
                            &value.max(1) as *const _ as *const c_void,
                            size_of::<u64>(),
                        ),
                        "Lt grouped average shape",
                    )?;
                }
                let mut results = [Heuristic::default(); 8];
                let mut count = 0;
                check(
                    (self.api.cublasLtMatmulAlgoGetHeuristic)(
                        self.handle as Handle,
                        plan.desc as Handle,
                        plan.w as Handle,
                        plan.a as Handle,
                        plan.c as Handle,
                        plan.c as Handle,
                        pref,
                        results.len() as i32,
                        results.as_mut_ptr(),
                        &mut count,
                    ),
                    "Lt grouped heuristic",
                )?;
                plan.candidates = results
                    .get(..count as usize)
                    .unwrap_or(&[])
                    .iter()
                    .filter(|r| r.state == 0 && r.workspace <= bytes)
                    .map(|r| r.algo)
                    .collect();
                if plan.candidates.is_empty() {
                    return Err(RuntimeError::Device(
                        "no supported BF16 cuBLASLt grouped algorithm".into(),
                    ));
                }
                tracing::debug!(
                    groups,
                    ?averages,
                    candidates = plan.candidates.len(),
                    "cuBLASLt grouped algorithms found"
                );
                Ok(())
            })();
            (self.api.cublasLtMatmulPreferenceDestroy)(pref);
            result?;
        }
        Ok(plan)
    }
}

impl Drop for Lt {
    fn drop(&mut self) {
        if self.be.bind().is_ok() {
            // SAFETY: engine unload synchronizes before its cached plans are dropped.
            unsafe {
                (self.api.cublasLtDestroy)(self.handle as Handle);
            }
        }
    }
}

/// Batch 1 of a [`Lt::pair_plan`]: element offsets from batch 0, and the live input/output
/// the load-time timing runs on (a strided pair cannot be copied into a scratch ring).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Pair {
    pub w_stride: i64,
    pub c_stride: i64,
    pub input: u64,
    pub output: u64,
    /// Time candidates on cold weights (decode: every layer's pair streams its weights from HBM).
    pub cold: bool,
}

pub(crate) struct Plan {
    lt: Arc<Lt>,
    shape: (u32, u32, u32),
    desc: usize,
    w: usize,
    a: usize,
    c: usize,
    algo: Algo,
}

/// Load-time selections by device model and problem: a second engine of the same model on a
/// same-model GPU (a DP rank) takes the first one's pick instead of re-timing. Timing picks among
/// near-tied candidates, and ranks timing concurrently picked differently, which made temperature-0
/// output differ by rank.
type Selection = (String, u32, u32, u32, Vec<u32>, Option<(i64, i64, bool)>);

fn selections() -> &'static parking_lot::Mutex<std::collections::HashMap<Selection, [u64; 8]>> {
    static S: std::sync::OnceLock<
        parking_lot::Mutex<std::collections::HashMap<Selection, [u64; 8]>>,
    > = std::sync::OnceLock::new();
    S.get_or_init(Default::default)
}

impl Plan {
    #[allow(clippy::too_many_arguments)]
    fn select(
        &mut self,
        candidates: &[Heuristic],
        m: u32,
        n: u32,
        k: u32,
        weight: u64,
        pair: Option<Pair>,
        rows: &[u32],
        ns: &[u32],
    ) -> Result<()> {
        let key: Selection = (
            self.lt.be.device_name().to_string(),
            m,
            n,
            k,
            rows.to_vec(),
            pair.as_ref().map(|p| (p.w_stride, p.c_stride, p.cold)),
        );
        let known = selections().lock().get(&key).copied();
        if let Some(c) = known.and_then(|data| {
            candidates.iter().find(|c| {
                c.algo.data == data && c.state == 0 && c.workspace <= self.lt.workspace.len as usize
            })
        }) {
            self.algo = c.algo;
            tracing::debug!(
                m,
                n,
                k,
                ?rows,
                "cuBLASLt algorithm reused from an earlier load"
            );
            return Ok(());
        }
        if self.lt.write.is_none()
            && !self
                .lt
                .unpinned_warned
                .swap(true, std::sync::atomic::Ordering::Relaxed)
        {
            tracing::warn!(
                m,
                n,
                k,
                pinned_shapes = self.lt.stored.len(),
                "cuBLASLt plan timed at load: no cublaslt_algos.jsonl row pins it, so the \
                 algorithm (and its reduction order) can differ between server starts; record \
                 the bundle's table (campaign probe)"
            );
        }
        match pair {
            Some(pair) => self.select_pair(candidates, m, n, k, weight, pair, rows)?,
            None => self.select_timed(candidates, m, n, k, weight, rows, ns)?,
        }
        selections().lock().entry(key).or_insert(self.algo.data);
        Ok(())
    }

    fn select_timed(
        &mut self,
        candidates: &[Heuristic],
        m: u32,
        n: u32,
        k: u32,
        weight: u64,
        rows: &[u32],
        ns: &[u32],
    ) -> Result<()> {
        let be = Arc::clone(&self.lt.be);
        let bytes_w = n as u64 * k as u64 * 2;
        let repeats = ((700 * 1024 * 1024u64).div_ceil(bytes_w)).clamp(2, 16);
        let copies = be.alloc(0, repeats * bytes_w)?;
        for i in 0..repeats {
            be.memcpy_dtod(copies.base + i * bytes_w, weight, bytes_w)?;
        }
        let input = be.alloc(0, m as u64 * k as u64 * 2)?;
        let output = be.alloc(0, m as u64 * n as u64 * 2)?;
        let stream = be.stream_create()?;
        be.memset_d8_async(input.base, 0x3c, input.len as usize, &stream)?;
        let start = be.event_create(true)?;
        let end = be.event_create(true)?;
        let mut best = f32::INFINITY;
        let mut selected = None;
        for (index, candidate) in candidates.iter().enumerate() {
            if candidate.state != 0 || candidate.workspace > self.lt.workspace.len as usize {
                continue;
            }
            self.algo = candidate.algo;
            // Complete a cold weight ring for every candidate; event timing excludes allocation/copy.
            let result = self.widths(rows, m, n, k, weight, None).and_then(|widths| {
                let mut total = 0.0;
                for plan in widths.iter().map(|w| w.as_deref().unwrap_or(&*self)) {
                    let run = |i: u64| {
                        plan.run(
                            input.base,
                            copies.base + i % repeats * bytes_w,
                            output.base,
                            &stream,
                        )
                    };
                    for i in 0..repeats {
                        run(i)?;
                    }
                    be.event_record(&start, &stream)?;
                    for i in 0..repeats * 2 {
                        run(i)?;
                    }
                    be.event_record(&end, &stream)?;
                    be.event_synchronize(&end)?;
                    total += be.event_elapsed_ms(&start, &end)?;
                }
                Ok(total)
            });
            match result {
                Ok(ms) if ms < best => {
                    best = ms;
                    selected = Some(index);
                }
                Ok(_) => {}
                Err(e) => {
                    // Drain before trying another algorithm or releasing its scratch.
                    be.stream_synchronize(&stream)?;
                    if e.is_fatal() {
                        return Err(e);
                    }
                    tracing::warn!(error = %e, index, "cuBLASLt candidate rejected");
                }
            }
        }
        be.stream_synchronize(&stream)?;
        let index = selected
            .ok_or_else(|| RuntimeError::Device("no runnable cuBLASLt candidate".into()))?;
        self.algo = candidates[index].algo;
        let matmul_ms = best / (repeats * 2) as f32 / rows.len().max(1) as f32;
        tracing::info!(
            m,
            n,
            k,
            ?rows,
            index,
            candidates = candidates.len(),
            workspace = candidates[index].workspace,
            cold_bytes = copies.len,
            matmul_ms,
            "cuBLASLt load-time algorithm selected"
        );
        self.lt.record(
            (m, n, k),
            false,
            ns,
            rows,
            &self.algo,
            candidates[index].workspace,
            matmul_ms * 1000.0,
        );
        Ok(())
    }

    /// Times each candidate on the live operands (warm weights, unlike [`Self::select`]).
    #[allow(clippy::too_many_arguments)]
    fn select_pair(
        &mut self,
        candidates: &[Heuristic],
        m: u32,
        n: u32,
        k: u32,
        weight: u64,
        pair: Pair,
        rows: &[u32],
    ) -> Result<()> {
        let be = Arc::clone(&self.lt.be);
        let stream = be.stream_create()?;
        let start = be.event_create(true)?;
        let end = be.event_create(true)?;
        // Cold: a ring of copies of the pair's weight span when it is small enough, else the live
        // (L2-warm) operands.
        let span = (pair.w_stride as u64 + n as u64 * k as u64) * 2;
        let repeats = if pair.cold {
            (700 * 1024 * 1024u64).div_ceil(span).clamp(2, 16)
        } else {
            4
        };
        let ring = if pair.cold && span <= 256 * 1024 * 1024 {
            let ring = be.alloc(0, repeats * span)?;
            for i in 0..repeats {
                be.memcpy_dtod(ring.base + i * span, weight, span)?;
            }
            Some(ring)
        } else {
            None
        };
        let weight_at = |i: u64| {
            ring.as_ref()
                .map_or(weight, |ring| ring.base + i % repeats * span)
        };
        let mut best = f32::INFINITY;
        let mut selected = None;
        for (index, candidate) in candidates.iter().enumerate() {
            if candidate.state != 0 || candidate.workspace > self.lt.workspace.len as usize {
                continue;
            }
            self.algo = candidate.algo;
            let result = self
                .widths(rows, m, n, k, weight, Some(pair))
                .and_then(|widths| {
                    let mut total = 0.0;
                    for plan in widths.iter().map(|w| w.as_deref().unwrap_or(&*self)) {
                        for i in 0..repeats {
                            plan.run(pair.input, weight_at(i), pair.output, &stream)?;
                        }
                        be.event_record(&start, &stream)?;
                        for i in 0..16 {
                            plan.run(pair.input, weight_at(i), pair.output, &stream)?;
                        }
                        be.event_record(&end, &stream)?;
                        be.event_synchronize(&end)?;
                        total += be.event_elapsed_ms(&start, &end)?;
                    }
                    Ok(total)
                });
            match result {
                Ok(ms) if ms < best => {
                    best = ms;
                    selected = Some(index);
                }
                Ok(_) => {}
                Err(e) => {
                    be.stream_synchronize(&stream)?;
                    if e.is_fatal() {
                        return Err(e);
                    }
                    tracing::warn!(error = %e, index, "cuBLASLt pair candidate rejected");
                }
            }
        }
        be.stream_synchronize(&stream)?;
        let index = selected
            .ok_or_else(|| RuntimeError::Device("no runnable cuBLASLt pair candidate".into()))?;
        self.algo = candidates[index].algo;
        let matmul_ms = best / 16.0 / rows.len().max(1) as f32;
        tracing::info!(
            m,
            n,
            k,
            index,
            w_stride = pair.w_stride,
            c_stride = pair.c_stride,
            ?rows,
            matmul_ms,
            "cuBLASLt pair algorithm selected"
        );
        self.lt.record(
            (m, n, k),
            true,
            &[n],
            rows,
            &self.algo,
            candidates[index].workspace,
            matmul_ms * 1000.0,
        );
        Ok(())
    }

    /// The current algorithm as a plan at each width of `rows` (`None` = this plan's own `m`),
    /// or an error when a width cannot run it.
    fn widths(
        &self,
        rows: &[u32],
        m: u32,
        n: u32,
        k: u32,
        weight: u64,
        pair: Option<Pair>,
    ) -> Result<Vec<Option<Arc<Plan>>>> {
        if rows.is_empty() {
            return Ok(vec![None]);
        }
        rows.iter()
            .map(|&r| match r == m {
                true => Ok(None),
                false => self
                    .lt
                    .plan_impl(r, n, k, weight, Some(self), pair, &[], &[])
                    .map(Some),
            })
            .collect()
    }

    pub(crate) fn run(&self, a: u64, w: u64, c: u64, stream: &CudaStream) -> Result<()> {
        self.matmul(1.0, w, a, c, stream)
    }

    /// `c = alpha * op(w) * a` in the plan's layouts (cuBLAS operand order).
    pub(crate) fn matmul(
        &self,
        alpha: f32,
        w: u64,
        a: u64,
        c: u64,
        stream: &CudaStream,
    ) -> Result<()> {
        self.matmul_beta(alpha, 0.0, w, a, c, stream)
    }

    /// `beta = 1` accumulates into `c` (C and D alias, same layout).
    pub(crate) fn matmul_beta(
        &self,
        alpha: f32,
        beta: f32,
        w: u64,
        a: u64,
        c: u64,
        stream: &CudaStream,
    ) -> Result<()> {
        self.lt.be.bind()?;
        // SAFETY: route validation established BF16 extents and nonaliasing at load.
        // All work is serialized on the engine stream, including shared workspace use.
        unsafe {
            check(
                (self.lt.api.cublasLtMatmul)(
                    self.lt.handle as Handle,
                    self.desc as Handle,
                    &alpha as *const _ as *const c_void,
                    w as *const c_void,
                    self.w as Handle,
                    a as *const c_void,
                    self.a as Handle,
                    &beta as *const _ as *const c_void,
                    c as *const c_void,
                    self.c as Handle,
                    c as *mut c_void,
                    self.c as Handle,
                    &self.algo,
                    self.lt.workspace.base as *mut c_void,
                    self.lt.workspace.len as usize,
                    stream.raw as Handle,
                ),
                "cublasLtMatmul",
            )
        }
    }
}

pub(crate) struct GroupedPlan {
    lt: Arc<Lt>,
    desc: usize,
    w: usize,
    a: usize,
    c: usize,
    algo: Algo,
    /// Heuristic results still to choose from (`select` empties it into `algo`).
    candidates: Vec<Algo>,
    /// Device `[alpha, beta]`: a grouped matmul runs in device pointer mode.
    scalars: DeviceMem,
}

impl GroupedPlan {
    pub(crate) fn candidates(&self) -> usize {
        self.candidates.len()
    }

    pub(crate) fn select(&mut self, index: usize) {
        self.algo = self.candidates[index];
        self.candidates.clear();
    }

    /// The opaque algorithm of candidate `index`, to hand another engine (see `select_algo`).
    pub(crate) fn candidate_algo(&self, index: usize) -> [u64; 8] {
        self.candidates[index].data
    }

    /// Select the candidate whose algorithm is `data`; `false` when the heuristic did not offer it.
    pub(crate) fn select_algo(&mut self, data: &[u64; 8]) -> bool {
        match self.candidates.iter().position(|c| c.data == *data) {
            Some(index) => {
                self.select(index);
                true
            }
            None => false,
        }
    }

    /// `a`, `w`, `c` are device arrays of `groups` matrix pointers.
    pub(crate) fn run(&self, a: u64, w: u64, c: u64, stream: &CudaStream) -> Result<()> {
        self.run_algo(&self.algo, a, w, c, stream)
    }

    pub(crate) fn run_candidate(
        &self,
        index: usize,
        a: u64,
        w: u64,
        c: u64,
        stream: &CudaStream,
    ) -> Result<()> {
        self.run_algo(&self.candidates[index], a, w, c, stream)
    }

    fn run_algo(&self, algo: &Algo, a: u64, w: u64, c: u64, stream: &CudaStream) -> Result<()> {
        self.lt.be.bind()?;
        // SAFETY: the route validated the pointer arrays' extents at load; the group shapes
        // are read on the device. All work is serialized on the engine stream.
        unsafe {
            check(
                (self.lt.api.cublasLtMatmul)(
                    self.lt.handle as Handle,
                    self.desc as Handle,
                    self.scalars.base as *const c_void,
                    w as *const c_void,
                    self.w as Handle,
                    a as *const c_void,
                    self.a as Handle,
                    (self.scalars.base + 4) as *const c_void,
                    c as *const c_void,
                    self.c as Handle,
                    c as *mut c_void,
                    self.c as Handle,
                    algo,
                    self.lt.workspace.base as *mut c_void,
                    self.lt.workspace.len as usize,
                    stream.raw as Handle,
                ),
                "cublasLtMatmul (grouped)",
            )
        }
    }
}

impl Drop for GroupedPlan {
    fn drop(&mut self) {
        if self.lt.be.bind().is_ok() {
            // SAFETY: each nonzero handle was created once and belongs to this plan.
            unsafe {
                for layout in [self.w, self.a, self.c] {
                    if layout != 0 {
                        (self.lt.api.cublasLtMatrixLayoutDestroy)(layout as Handle);
                    }
                }
                if self.desc != 0 {
                    (self.lt.api.cublasLtMatmulDescDestroy)(self.desc as Handle);
                }
            }
        }
    }
}

impl Drop for Plan {
    fn drop(&mut self) {
        if self.lt.be.bind().is_ok() {
            // SAFETY: each nonzero handle was created once and belongs to this plan.
            unsafe {
                for layout in [self.w, self.a, self.c] {
                    if layout != 0 {
                        (self.lt.api.cublasLtMatrixLayoutDestroy)(layout as Handle);
                    }
                }
                if self.desc != 0 {
                    (self.lt.api.cublasLtMatmulDescDestroy)(self.desc as Handle);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires a leased SM90 GPU and cuBLASLt 12.9 or newer"]
    fn fp8_vector_scales_follow_rows_channels_and_plan_identity() -> Result<()> {
        let be = Arc::new(CudaBackend::new(0)?);
        let lt = Lt::load(&be, None)?;
        let stream = be.stream_create()?;
        let (m, n, k) = (128usize, 512usize, 3840usize);
        let input = be.alloc(0, (m * k) as u64)?;
        let weight = be.alloc(0, (n * k) as u64)?;
        let output = be.alloc(0, (m * n * 2) as u64)?;
        let xs = be.alloc(0, (m * 4) as u64)?;
        let ws = be.alloc(0, (n * 4) as u64)?;
        let ws2 = be.alloc(0, (n * 4) as u64)?;
        let x: Vec<u8> = (0..m * k)
            .map(|i| if (i / k) % 2 == 0 { 0x38 } else { 0x40 })
            .collect();
        let w: Vec<u8> = (0..n * k)
            .map(|i| if (i / k) % 2 == 0 { 0x38 } else { 0xb8 })
            .collect();
        let scales: Vec<f32> = (0..n).map(|i| (1 + i % 4) as f32 / 8.0).collect();
        let scales2: Vec<f32> = scales.iter().map(|s| s * 2.0).collect();
        be.upload(&input, 0, &x)?;
        be.upload(&weight, 0, &w)?;
        be.upload(&ws, 0, bytemuck::cast_slice(&scales))?;
        be.upload(&ws2, 0, bytemuck::cast_slice(&scales2))?;
        let first = lt.fp8_plan(m as u32, n as u32, k as u32, ws.base, xs.base, false, false)?;
        let second = lt.fp8_plan(
            m as u32, n as u32, k as u32, ws2.base, xs.base, false, false,
        )?;
        for iteration in 1..=2 {
            let xscales: Vec<f32> = (0..m)
                .map(|i| (1 + i % 8) as f32 * iteration as f32 / 16.0)
                .collect();
            be.upload(&xs, 0, bytemuck::cast_slice(&xscales))?;
            be.synchronize()?;
            for (plan, multiplier) in [(&first, 1.0), (&second, 2.0), (&first, 1.0)] {
                plan.run(input.base, weight.base, output.base, &stream)?;
                be.synchronize()?;
                let mut values = vec![0u16; m * n];
                be.download(&output, 0, bytemuck::cast_slice_mut(&mut values))?;
                for row in 0..m {
                    for col in 0..n {
                        let expected = k as f32
                            * if row % 2 == 0 { 1.0 } else { 2.0 }
                            * if col % 2 == 0 { 1.0 } else { -1.0 }
                            * xscales[row]
                            * scales[col]
                            * multiplier;
                        let actual = f32::from_bits(u32::from(values[row * n + col]) << 16);
                        assert!(
                            (actual - expected).abs() <= expected.abs() / 256.0,
                            "row={row} col={col} actual={actual} expected={expected}"
                        );
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn cuda_header_layout() {
        assert_eq!(size_of::<Algo>(), 64);
        assert_eq!(align_of::<Algo>(), 8);
        assert_eq!(size_of::<Heuristic>(), 96);
        assert_eq!(std::mem::offset_of!(Heuristic, workspace), 64);
        assert_eq!(std::mem::offset_of!(Heuristic, state), 72);
        assert_eq!(std::mem::offset_of!(Heuristic, waves), 76);
        assert_eq!(std::mem::offset_of!(Heuristic, reserved), 80);
    }
}
