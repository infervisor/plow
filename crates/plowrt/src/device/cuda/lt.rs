use std::ffi::c_void;
use std::sync::Arc;

use super::{CudaBackend, CudaStream, KernelFn};
use crate::device::{Backend, DeviceMem, Module};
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
    use std::path::{Path, PathBuf};
    const NAMES: [&str; 3] = ["libcublasLt.so.13", "libcublasLt.so.12", "libcublasLt.so"];
    let beside: Vec<PathBuf> = std::env::current_exe()
        .ok()
        .and_then(|exe| exe.parent().map(Path::to_path_buf))
        .map(|dir| vec![dir.join("../lib"), dir])
        .unwrap_or_default();
    let mut paths: Vec<PathBuf> = beside
        .iter()
        .flat_map(|dir| NAMES.map(|n| dir.join(n)))
        .filter(|p| p.is_file())
        .collect();
    paths.extend(NAMES.map(PathBuf::from));
    if let Some(dir) = option_env!("PLOW_BUILD_CUDA_LIB") {
        paths.extend(NAMES.map(|n| Path::new(dir).join(n)));
    }
    paths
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
    cublasLtMatrixLayoutCreate: fn(*mut Handle, i32, u64, u64, i64) -> Status,
    cublasLtMatrixLayoutDestroy: fn(Handle) -> Status,
    cublasLtMatrixLayoutSetAttribute: fn(Handle, i32, *const c_void, usize) -> Status,
    cublasLtMatmulPreferenceCreate: fn(*mut Handle) -> Status,
    cublasLtMatmulPreferenceDestroy: fn(Handle) -> Status,
    cublasLtMatmulPreferenceSetAttribute: fn(Handle, i32, *const c_void, usize) -> Status,
    cublasLtMatmulAlgoGetHeuristic: fn(Handle, Handle, Handle, Handle, Handle, Handle, Handle, i32, *mut Heuristic, *mut i32) -> Status,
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

/// Ada (`sm_89`) post-matmul outer-vector FP8 scale epilogue: `C[r, c] *= a_scale[r] * w_scale[c]`
/// in-place on BF16 output (vectorized 8×BF16 per thread when `N % 8 == 0`). Ada cuBLASLt only
/// supports scalar FP8 scaling (`a_mode=0, b_mode=0`), so `Lt::fp8_plan` runs scalar FP8 cuBLASLt
/// (`101-126 TFLOPS` with `FAST_ACCUM`) and applies the per-row × per-channel scales here.
const ADA_FP8_OUTER_SCALE_PTX: &[u8] = concat!(
    ".version 8.0\n",
    ".target sm_89\n",
    ".address_size 64\n",
    ".visible .entry plow_fp8_outer_scale_bf16(\n",
    "  .param .u64 p0, .param .u64 p1, .param .u64 p2, .param .u32 p3, .param .u32 p4\n",
    ") {\n",
    "  .reg .pred %p<4>; .reg .b16 %rs<3>; .reg .f32 %f<39>; .reg .b32 %r<38>; .reg .b64 %rd<24>;\n",
    "  ld.param.u64 %rd4, [p0]; ld.param.u64 %rd2, [p1]; ld.param.u64 %rd3, [p2];\n",
    "  ld.param.u32 %r3, [p3]; ld.param.u32 %r4, [p4];\n",
    "  cvta.to.global.u64 %rd1, %rd4;\n",
    "  mov.u32 %r5, %ntid.x; mov.u32 %r6, %ctaid.x; mov.u32 %r7, %tid.x;\n",
    "  mad.lo.s32 %r1, %r6, %r5, %r7;\n",
    "  and.b32 %r8, %r4, 7; setp.eq.s32 %p1, %r8, 0; @%p1 bra $L__VEC;\n",
    "  mul.lo.s32 %r9, %r4, %r3; setp.ge.u32 %p2, %r1, %r9; @%p2 bra $L__END;\n",
    "  div.u32 %r10, %r1, %r4; mul.lo.s32 %r11, %r10, %r4; sub.s32 %r12, %r1, %r11;\n",
    "  mul.wide.u32 %rd7, %r10, %r4; cvt.u64.u32 %rd8, %r12; add.s64 %rd9, %rd7, %rd8;\n",
    "  shl.b64 %rd10, %rd9, 1; add.s64 %rd11, %rd1, %rd10; ld.global.u16 %rs1, [%rd11];\n",
    "  mov.b32 %f1, {0,%rs1};\n",
    "  mul.wide.u32 %rd12, %r10, 4; add.s64 %rd5, %rd2, %rd12; ld.global.nc.f32 %f2, [%rd5];\n",
    "  mul.f32 %f5, %f1, %f2;\n",
    "  mul.wide.u32 %rd13, %r12, 4; add.s64 %rd6, %rd3, %rd13; ld.global.nc.f32 %f3, [%rd6];\n",
    "  mul.f32 %f4, %f5, %f3; cvt.rn.bf16.f32 %rs2, %f4; st.global.u16 [%rd11], %rs2;\n",
    "  bra.uni $L__END;\n",
    "$L__VEC:\n",
    "  shr.u32 %r2, %r4, 3; mul.lo.s32 %r13, %r2, %r3; setp.ge.u32 %p3, %r1, %r13; @%p3 bra $L__END;\n",
    "  div.u32 %r18, %r1, %r2; mul.lo.s32 %r19, %r18, %r2; sub.s32 %r20, %r1, %r19; shl.b32 %r21, %r20, 3;\n",
    "  mul.wide.u32 %rd17, %r18, 4; add.s64 %rd14, %rd2, %rd17; ld.global.nc.f32 %f6, [%rd14];\n",
    "  cvt.u64.u32 %rd18, %r21; mul.wide.u32 %rd19, %r21, 4; add.s64 %rd15, %rd3, %rd19;\n",
    "  ld.global.nc.v4.f32 {%f7,%f8,%f9,%f10}, [%rd15];\n",
    "  add.s64 %rd16, %rd15, 16; ld.global.nc.v4.f32 {%f11,%f12,%f13,%f14}, [%rd16];\n",
    "  mul.wide.u32 %rd20, %r18, %r4; add.s64 %rd21, %rd20, %rd18; shl.b64 %rd22, %rd21, 1;\n",
    "  add.s64 %rd23, %rd1, %rd22; ld.global.v4.u32 {%r22,%r23,%r24,%r25}, [%rd23];\n",
    "  shl.b32 %r30, %r22, 16; mov.b32 %f23, %r30; mul.f32 %f24, %f6, %f7; mul.f32 %f15, %f24, %f23;\n",
    "  and.b32 %r31, %r22, -65536; mov.b32 %f25, %r31; mul.f32 %f26, %f6, %f8; mul.f32 %f16, %f26, %f25;\n",
    "  shl.b32 %r32, %r23, 16; mov.b32 %f27, %r32; mul.f32 %f28, %f6, %f9; mul.f32 %f17, %f28, %f27;\n",
    "  and.b32 %r33, %r23, -65536; mov.b32 %f29, %r33; mul.f32 %f30, %f6, %f10; mul.f32 %f18, %f30, %f29;\n",
    "  shl.b32 %r34, %r24, 16; mov.b32 %f31, %r34; mul.f32 %f32, %f6, %f11; mul.f32 %f19, %f32, %f31;\n",
    "  and.b32 %r35, %r24, -65536; mov.b32 %f33, %r35; mul.f32 %f34, %f6, %f12; mul.f32 %f20, %f34, %f33;\n",
    "  shl.b32 %r36, %r25, 16; mov.b32 %f35, %r36; mul.f32 %f36, %f6, %f13; mul.f32 %f21, %f36, %f35;\n",
    "  and.b32 %r37, %r25, -65536; mov.b32 %f37, %r37; mul.f32 %f38, %f6, %f14; mul.f32 %f22, %f38, %f37;\n",
    "  cvt.rn.bf16x2.f32 %r17, %f22, %f21; cvt.rn.bf16x2.f32 %r16, %f20, %f19;\n",
    "  cvt.rn.bf16x2.f32 %r15, %f18, %f17; cvt.rn.bf16x2.f32 %r14, %f16, %f15;\n",
    "  st.global.v4.u32 [%rd23], {%r14,%r15,%r16,%r17};\n",
    "$L__END:\n",
    "  ret;\n",
    "}\n\0"
).as_bytes();

pub(crate) struct Lt {
    be: Arc<CudaBackend>,
    api: Api,
    handle: usize,
    workspace: DeviceMem,
    /// Ada (`sm_89`) scalar FP8 cuBLASLt support: `(outer_scale_fn, module, device_one_f32)`.
    ada_fp8_scale: Option<(KernelFn, Module, DeviceMem)>,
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
    pub(crate) fn is_ada(&self) -> bool {
        self.ada_fp8_scale.is_some()
    }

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
                if rec.dtype != "bf16" && rec.dtype != "fp8" && rec.dtype != "e4m3" {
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
        let ada_fp8_scale = if be.compute_capability() == (8, 9) {
            let module = be.module_load(ADA_FP8_OUTER_SCALE_PTX)?;
            let func = be.get_function(&module, "plow_fp8_outer_scale_bf16")?;
            let one = be.alloc(0, 16)?;
            be.upload(&one, 0, &1.0f32.to_le_bytes())?;
            Some((func, module, one))
        } else {
            None
        };
        Ok(Arc::new(Self {
            be: be.clone(),
            api,
            handle: handle as usize,
            workspace,
            ada_fp8_scale,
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
        self.plan_impl(m, n, k, weight, template, None, rows, ns, false)
    }

    /// [`Self::plan`] of one shape among the algorithms that accumulate in FP32. The heuristic
    /// also offers split ones that round partial sums to BF16: a few percent faster, and enough to
    /// make a row's result depend on how many rows share the launch.
    pub(crate) fn plan_exact(
        self: &Arc<Self>,
        m: u32,
        n: u32,
        k: u32,
        weight: u64,
    ) -> Result<Arc<Plan>> {
        self.plan_impl(m, n, k, weight, None, None, &[], &[], true)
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
        let ada_scalar = !block && self.ada_fp8_scale.is_some();
        let mut plan = Plan {
            lt: self.clone(),
            shape: (m, n, k),
            desc: 0,
            w: 0,
            a: 0,
            c: 0,
            algo: Algo::default(),
            outer_scale: ada_scalar.then_some((input_scale, weight_scale)),
        };
        let mut raw = std::ptr::null_mut();
        // CUDA headers: E4M3=28, BF16=14, OUTER_VEC_32F=3, VEC128_32F=4, BLK128x128_32F=5. A is W^T,
        // B is X. On Ada (sm_89), cuBLASLt supports scalar scaling (mode 0) + FAST_ACCUM at
        // 101-126 TFLOPS; we apply per-row x per-channel outer scales in `Plan::run`.
        let (a_mode, b_mode) = if block { (5, 4) } else { (3, 3) };
        let (desc_w_scale, desc_a_scale) = match &self.ada_fp8_scale {
            Some((_, _, one)) if ada_scalar => (one.base, one.base),
            _ => (weight_scale, input_scale),
        };
        // SAFETY: CUDA C ABI; Plan owns descriptors and the route retains the scale buffers.
        unsafe {
            check(
                (self.api.cublasLtMatmulDescCreate)(&mut raw, 68, 0),
                "FP8 Lt descriptor",
            )?;
            plan.desc = raw as usize;
            let attrs: &[(i32, i32)] = if ada_scalar {
                &[(3, 1i32)]
            } else {
                &[(3, 1i32), (31, a_mode), (32, b_mode)]
            };
            for &(attr, value) in attrs {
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
            for (attr, value) in [(17, desc_w_scale), (18, desc_a_scale)] {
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
                if let Some(algo) = self
                    .stored
                    .get(&(m, n, k, false, rung_key(m, &[])))
                    .copied()
                {
                    plan.algo = algo;
                    let mut check_result = Heuristic::default();
                    if check(
                        (self.api.cublasLtMatmulAlgoCheck)(
                            self.handle as Handle,
                            plan.desc as Handle,
                            plan.w as Handle,
                            plan.a as Handle,
                            plan.c as Handle,
                            plan.c as Handle,
                            &plan.algo,
                            &mut check_result,
                        ),
                        "FP8 Lt stored algorithm check",
                    )
                    .is_ok()
                        && check_result.state == 0
                        && check_result.workspace <= bytes
                    {
                        tracing::info!(m, n, k, "cuBLASLt FP8 stored algorithm pinned");
                        return Ok(());
                    }
                    tracing::warn!(
                        m,
                        n,
                        k,
                        "cuBLASLt FP8 stored algorithm rejected; falling back"
                    );
                }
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
        self.plan_impl(m, n, k, weight, template, Some(pair), rows, &[n], false)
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
        exact: bool,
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
            outer_scale: None,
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
                    exact,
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
            outer_scale: None,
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
    /// Block-128 FP8 (`BLK128x128_32F` W scales, `VEC128_32F` A scales): `(w_scale_ptrs, a_scale_ptrs)`.
    pub fp8_blk: Option<(u64, u64)>,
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
        // CUDA 13.4 grouped BLK128x128_32F heuristics for average_m >= 64 select a 256-wide N
        // tile that aliases adjacent 128-row scale blocks; clamping to <= 32 selects the exact
        // 128-wide Hopper WGMMA kernel for all m_g >= 0.
        let input = if dims.fp8 || dims.fp8_blk.is_some() {
            28
        } else {
            14
        };
        let heuristic_m = if dims.fp8_blk.is_some() {
            dims.average_rows.clamp(1, 32)
        } else {
            dims.average_rows.max(1)
        };
        let plan = self.grouped_plan_raw(
            true,
            dims.fp8 && dims.fp8_blk.is_none(),
            dims.fp8_blk,
            1.0,
            dims.groups,
            [
                (input, dims.k_array, dims.n_array, dims.k_array),
                (input, dims.k_array, dims.rows, dims.k_array),
                (14, dims.n_array, dims.rows, dims.n_array),
            ],
            [u64::from(dims.k), u64::from(dims.n), u64::from(heuristic_m)],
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
            None,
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
        fp8_blk: Option<(u64, u64)>,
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
            if let Some((w_scale_ptrs, a_scale_ptrs)) = fp8_blk {
                // A_SCALE_POINTER=17, B_SCALE_POINTER=18, A_SCALE_MODE=31 (BLK128x128_32F=5),
                // B_SCALE_MODE=32 (VEC128_32F=4).
                for &(attr, mode) in &[(31i32, 5i32), (32i32, 4i32)] {
                    check(
                        (self.api.cublasLtMatmulDescSetAttribute)(
                            raw,
                            attr,
                            &mode as *const _ as *const c_void,
                            size_of::<i32>(),
                        ),
                        "Lt grouped FP8 block scale mode",
                    )?;
                }
                for &(attr, ptr) in &[(17i32, w_scale_ptrs), (18i32, a_scale_ptrs)] {
                    let p = ptr as *const c_void;
                    check(
                        (self.api.cublasLtMatmulDescSetAttribute)(
                            raw,
                            attr,
                            &p as *const _ as *const c_void,
                            size_of::<*const c_void>(),
                        ),
                        "Lt grouped FP8 block scale ptrs",
                    )?;
                }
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
        if let Some((_, module, _)) = self.ada_fp8_scale.take() {
            let _ = self.be.module_unload(&module);
        }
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
    /// Ada (`sm_89`) post-matmul outer scales `(a_scale_ptr, w_scale_ptr)` when cuBLASLt ran
    /// scalar FP8 mode.
    outer_scale: Option<(u64, u64)>,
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

/// The corner of a product an exact plan is checked on.
const EXACT_ROWS: usize = 8;
const EXACT_COLS: usize = 256;
/// Relative RMS error of an algorithm that accumulates in FP32: the final rounding's flips against
/// the FP64 product (at most 5.6e-4 over VoxCPM2's 190 shapes). BF16 partial sums add their own,
/// from 8e-4.
const EXACT_ERROR: f64 = 7e-4;
/// Where no candidate is that close, how much further than the closest one may land.
const EXACT_SPREAD: f64 = 1.5;
/// How long a candidate of an exact plan runs before it is timed: long enough for a power-capped
/// part to reach the clock it serves at.
const SUSTAINED: std::time::Duration = std::time::Duration::from_millis(80);

/// The largest error an exact plan accepts among its candidates'.
fn error_limit(errors: &[f64]) -> f64 {
    let closest = errors.iter().copied().fold(f64::INFINITY, f64::min);
    EXACT_ERROR.max(EXACT_SPREAD * closest)
}

fn from_bf16(bytes: &[u8]) -> impl Iterator<Item = f32> + '_ {
    bytes
        .chunks_exact(2)
        .map(|b| f32::from_bits(u32::from(u16::from_le_bytes([b[0], b[1]])) << 16))
}

fn bf16(x: f32) -> f32 {
    let bits = x.to_bits();
    f32::from_bits((bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff_0000)
}

/// BF16 values of a fixed normal sequence (Box-Muller over xorshift64*), scaled like activations.
fn normal_bf16(n: usize) -> Vec<u8> {
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut unit = || {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        (state.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40) as f32 / (1u64 << 24) as f32
    };
    // A prime period, so no two rows of any width align.
    let tile: Vec<[u8; 2]> = (0..65_521)
        .map(|_| {
            let (u, v) = (unit().max(1e-7), unit());
            let x = 0.1 * (-2.0 * u.ln()).sqrt() * (std::f32::consts::TAU * v).cos();
            ((bf16(x).to_bits() >> 16) as u16).to_le_bytes()
        })
        .collect();
    tile.iter().cycle().take(n).flatten().copied().collect()
}

/// Relative RMS error of BF16 `got` against `want` rounded to BF16.
fn relative_error(got: &[u8], want: &[f32]) -> f64 {
    let (mut err, mut sum) = (0.0f64, 0.0f64);
    for (g, &w) in from_bf16(got).zip(want) {
        err += f64::from(g - bf16(w)).powi(2);
        sum += f64::from(w).powi(2);
    }
    (err / sum.max(f64::MIN_POSITIVE)).sqrt()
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
        exact: bool,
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
            None => self.select_timed(candidates, m, n, k, weight, rows, ns, exact)?,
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
        exact: bool,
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
        // Exact plans: only the candidates that land on the true product up to final rounding.
        let errors = if exact {
            be.stream_synchronize(&stream)?;
            be.upload(&input, 0, &normal_bf16(input.len as usize / 2))?;
            self.candidate_errors(candidates, &input, &copies, &output, &stream)?
        } else {
            vec![0.0; candidates.len()]
        };
        let limit = error_limit(&errors);
        let start = be.event_create(true)?;
        let end = be.event_create(true)?;
        let mut best = f32::INFINITY;
        let mut selected = None;
        for (index, candidate) in candidates.iter().enumerate() {
            if candidate.state != 0 || candidate.workspace > self.lt.workspace.len as usize {
                continue;
            }
            self.algo = candidate.algo;
            if errors[index] > limit {
                continue;
            }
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
                    if exact {
                        // A power-capped part serves at the clock its load settles to, where the
                        // algorithm that costs least energy wins, not the one fastest when cool.
                        let warm = std::time::Instant::now();
                        while warm.elapsed() < SUSTAINED {
                            for i in 0..repeats {
                                run(i)?;
                            }
                            be.stream_synchronize(&stream)?;
                        }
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

    /// Each candidate's error on the corner of one product; infinite when it cannot run.
    fn candidate_errors(
        &mut self,
        candidates: &[Heuristic],
        a: &DeviceMem,
        w: &DeviceMem,
        out: &DeviceMem,
        stream: &CudaStream,
    ) -> Result<Vec<f64>> {
        let want = self.host_corner(a, w)?;
        candidates
            .iter()
            .map(|c| {
                if c.state != 0 || c.workspace > self.lt.workspace.len as usize {
                    return Ok(f64::INFINITY);
                }
                self.algo = c.algo;
                let ran = self.run(a.base, w.base, out.base, stream);
                self.lt.be.stream_synchronize(stream)?;
                match ran {
                    Ok(()) => Ok(relative_error(&self.corner(out)?, &want)),
                    Err(e) if e.is_fatal() => Err(e),
                    Err(_) => Ok(f64::INFINITY),
                }
            })
            .collect()
    }

    /// The leading [`EXACT_ROWS`] x [`EXACT_COLS`] corner of the plan's product, from the host in
    /// FP64: independent of the library whose algorithms it judges.
    fn host_corner(&self, a: &DeviceMem, w: &DeviceMem) -> Result<Vec<f32>> {
        let (m, n, k) = self.shape;
        let (rows, cols, k) = (
            (m as usize).min(EXACT_ROWS),
            (n as usize).min(EXACT_COLS),
            k as usize,
        );
        let read = |mem: &DeviceMem, rows: usize| -> Result<Vec<f64>> {
            let mut bytes = vec![0u8; rows * k * 2];
            self.lt.be.download(mem, 0, &mut bytes)?;
            Ok(from_bf16(&bytes).map(f64::from).collect())
        };
        let (a, w) = (read(a, rows)?, read(w, cols)?);
        let dot = |x: &[f64], y: &[f64]| x.iter().zip(y).map(|(x, y)| x * y).sum::<f64>() as f32;
        Ok(a.chunks_exact(k)
            .flat_map(|x| w.chunks_exact(k).map(move |y| (x, y)))
            .map(|(x, y)| dot(x, y))
            .collect())
    }

    /// The same corner of an output the plan just wrote.
    fn corner(&self, out: &DeviceMem) -> Result<Vec<u8>> {
        let (m, n, _) = self.shape;
        let (n, cols) = (n as usize, (n as usize).min(EXACT_COLS));
        let mut bytes = vec![0u8; (m as usize).min(EXACT_ROWS) * n * 2];
        self.lt.be.download(out, 0, &mut bytes)?;
        Ok(bytes
            .chunks_exact(n * 2)
            .flat_map(|row| &row[..cols * 2])
            .copied()
            .collect())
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
                    .plan_impl(r, n, k, weight, Some(self), pair, &[], &[], false)
                    .map(Some),
            })
            .collect()
    }

    pub(crate) fn run(&self, a: u64, w: u64, c: u64, stream: &CudaStream) -> Result<()> {
        self.matmul(1.0, w, a, c, stream)?;
        if let (Some((mut a_scale, mut w_scale)), Some((func, _, _))) =
            (self.outer_scale, &self.lt.ada_fp8_scale)
        {
            let (mut m, mut n, _) = self.shape;
            let mut out = c;
            let items = if n & 7 == 0 {
                u64::from(m) * u64::from(n >> 3)
            } else {
                u64::from(m) * u64::from(n)
            };
            let grid = items.div_ceil(256) as u32;
            let mut params = [
                &mut out as *mut u64 as *mut c_void,
                &mut a_scale as *mut u64 as *mut c_void,
                &mut w_scale as *mut u64 as *mut c_void,
                &mut m as *mut u32 as *mut c_void,
                &mut n as *mut u32 as *mut c_void,
            ];
            self.lt
                .be
                .launch_kernel(*func, grid, 256, 0, &mut params, Some(stream))?;
        }
        Ok(())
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
    fn exact_plans_separate_fp32_from_bf16_partial_sums() {
        let want: Vec<f32> = from_bf16(&normal_bf16(4096)).map(|x| x * 1.003).collect();
        let bytes = |v: f32| ((bf16(v).to_bits() >> 16) as u16).to_le_bytes();
        let whole: Vec<u8> = want.iter().flat_map(|&w| bytes(w)).collect();
        // Two halves of a sum, each rounded before they are added.
        let split: Vec<u8> = want
            .iter()
            .flat_map(|&w| bytes(bf16(w * 0.37) + bf16(w * 0.63)))
            .collect();
        assert!(relative_error(&whole, &want) < 1e-7);
        assert!(relative_error(&split, &want) > EXACT_ERROR);
        // One algorithm that rounds a little better does not rule out the ordinary ones.
        assert_eq!(error_limit(&[1e-4, 4.4e-4, 2.1e-3]), EXACT_ERROR);
        assert_eq!(error_limit(&[2e-3, 4e-3]), 3e-3);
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
