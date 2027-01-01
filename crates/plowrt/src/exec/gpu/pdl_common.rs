//! Shared Hopper PDL kernel library and load-time graph-capture dispatch helpers
//! used by both [`super::depth_pdl`] and [`super::talker_pdl`].
//!
//! All launch helpers here run strictly during CUDA-graph capture (never on the hot
//! replay path), so sharing them eliminates cubin duplication and dispatch drift
//! with zero steady-state serving overhead.

use std::collections::HashMap;
use std::ffi::c_void;
use std::path::Path;
use std::sync::Arc;

use crate::device::cuda::lt::{Lt, Pair, Plan};
use crate::device::cuda::{CudaBackend, CudaStream, KernelFn};
use crate::device::{Backend, DeviceMem, Module};
use crate::Result;

pub(super) const WS16_SMEM: u32 = 27648;
pub(super) const WS32_SMEM: u32 = 46080;
pub(super) const WS64_SMEM: u32 = 82944;
pub(super) const WS16N_M16_SMEM: u32 = 36864;
pub(super) const WS16N_M32_SMEM: u32 = 55296;
pub(super) const WS16N_M48_SMEM: u32 = 73728;
pub(super) const WS16N_3S_M16_SMEM: u32 = 55296;
pub(super) const WS16N_3S_M32_SMEM: u32 = 82944;
pub(super) const WS8K8_M16_SMEM: u32 = 55296;
pub(super) const WS8K8_M32_SMEM: u32 = 92160;
pub(super) const WS8K8_3S_M16_SMEM: u32 = 82944;
pub(super) const WS16K8_M48_SMEM: u32 = 147456;
pub(super) const WS16_GLU_SMEM: u32 = 36864;
pub(super) const WS32_GLU_SMEM: u32 = 55296;
pub(super) const WS64_GLU_SMEM: u32 = 92160;
pub(super) const WS16N_GLU_M16_SMEM: u32 = 55296;
pub(super) const WS16N_GLU_M32_SMEM: u32 = 73728;
pub(super) const WS16N_GLU_M48_SMEM: u32 = 92160;
pub(super) const WGMMA_QKV_SMEM: [u32; 5] = [56320, 62464, 74752, 87040, 66560];
pub(super) const WGMMA_GLU_SMEM: [u32; 5] = [105472, 111616, 123904, 91136, 99328];

pub(super) const FP8_WS16N_M16_SMEM: u32 = 28672;
pub(super) const FP8_WS16N_M32_SMEM: u32 = 47104;
pub(super) const FP8_WS16N_M48_SMEM: u32 = 65536;
pub(super) const FP8_WS16N_M64_SMEM: u32 = 83968;
pub(super) const FP8_WS8K8_M16_SMEM: u32 = 47104;
pub(super) const FP8_WS8K8_M32_SMEM: u32 = 83968;
pub(super) const FP8_GLU_M16_SMEM: u32 = 38912;
pub(super) const FP8_GLU_M32_SMEM: u32 = 57344;
pub(super) const FP8_GLU_M48_SMEM: u32 = 75776;
pub(super) const FP8_GLU_M64_SMEM: u32 = 94208;

/// Dynamic SMEM size for fallback `*_tc` kernels (`MT` tiles of 16 rows).
#[inline]
pub(super) fn tc_smem(rows: u32, is_glu: bool) -> u32 {
    let bm = rows.min(64).div_ceil(16) * 16;
    let sb = if is_glu { 13056u32 } else { 8704u32 };
    sb + bm * 544
}

pub(super) struct PdlGemmFns {
    /// An Ada part ([`ada_arm`]).
    pub ada: bool,
    pub rms_norm: KernelFn,
    pub add_norm: KernelFn,
    pub add_norm_tc: Option<KernelFn>,
    pub gemv_small: KernelFn,
    pub gemm_ws16: Option<KernelFn>,
    pub gemm_ws32: Option<KernelFn>,
    pub gemm_ws64: Option<KernelFn>,
    pub gemm_ws16n_m16: Option<KernelFn>,
    pub gemm_ws16n_m32: Option<KernelFn>,
    pub gemm_ws16n_3s_m16: Option<KernelFn>,
    pub gemm_ws16n_3s_m32: Option<KernelFn>,
    pub gemm_ws8k8_m16: Option<KernelFn>,
    pub gemm_ws8k8_m32: Option<KernelFn>,
    pub gemm_ws8k8_3s_m16: Option<KernelFn>,
    pub gemm_ws16k8_m48: Option<KernelFn>,
    pub gemm_ws16n_m48: Option<KernelFn>,
    pub gemm_tc: KernelFn,
    pub qkv_small: KernelFn,
    pub qkv_ws16: Option<KernelFn>,
    pub qkv_ws32: Option<KernelFn>,
    pub qkv_ws64: Option<KernelFn>,
    pub qkv_ws16n_m16: Option<KernelFn>,
    pub qkv_ws16n_m32: Option<KernelFn>,
    pub qkv_wgmma: [Option<KernelFn>; 5],
    pub qkv_tc: KernelFn,
    pub glu_small: KernelFn,
    pub glu_ws16: Option<KernelFn>,
    pub glu_ws32: Option<KernelFn>,
    pub glu_ws64: Option<KernelFn>,
    pub glu_ws16n_m16: Option<KernelFn>,
    pub glu_ws16n_m32: Option<KernelFn>,
    pub glu_ws16n_m48: Option<KernelFn>,
    pub glu_wgmma: [Option<KernelFn>; 5],
    pub glu_tc: KernelFn,
    pub silu_mul_pair: Option<KernelFn>,
    pub gemv_fp8_small: Option<KernelFn>,
    pub gemm_fp8_ws16n_m16: Option<KernelFn>,
    pub gemm_fp8_ws16n_m32: Option<KernelFn>,
    pub gemm_fp8_ws16n_m48: Option<KernelFn>,
    pub gemm_fp8_ws16n_m64: Option<KernelFn>,
    pub gemm_fp8_ws8k8_m16: Option<KernelFn>,
    pub gemm_fp8_ws8k8_m32: Option<KernelFn>,
    pub qkv_fp8_small: Option<KernelFn>,
    pub qkv_fp8_ws16n_m16: Option<KernelFn>,
    pub qkv_fp8_ws16n_m32: Option<KernelFn>,
    pub qkv_fp8_ws16n_m48: Option<KernelFn>,
    pub qkv_fp8_ws16n_m64: Option<KernelFn>,
    pub glu_fp8_small: Option<KernelFn>,
    pub glu_fp8_ws16n_m16: Option<KernelFn>,
    pub glu_fp8_ws16n_m32: Option<KernelFn>,
    pub glu_fp8_ws16n_m48: Option<KernelFn>,
    pub glu_fp8_ws16n_m64: Option<KernelFn>,
    pub rms_norm_q8: Option<KernelFn>,
    pub add_norm_q8: Option<KernelFn>,
    pub quant_row_fp8: Option<KernelFn>,
    pub gemm_e4m3_4w16: [Option<KernelFn>; 4],
    pub gemm_e4m3_8w8: [Option<KernelFn>; 3],
    pub gemm_e4m3_8w16: [Option<KernelFn>; 2],
    pub qkv_e4m3_4w16: [Option<KernelFn>; 4],
    pub glu_e4m3_4w16: [Option<KernelFn>; 4],
}

/// Shared arch-matched `interp_<arch>_depth_pdl.cubin` module + preconfigured GEMM/norm handles.
pub(super) struct PdlModule {
    be: Arc<CudaBackend>,
    pub module: Module,
    pub pdl: bool,
    pub has_tc_carve: bool,
    pub has_fp8_tc: bool,
    pub fns: PdlGemmFns,
}

impl Drop for PdlModule {
    fn drop(&mut self) {
        let _ = self.be.module_unload(&self.module);
    }
}

impl PdlModule {
    /// Load the arch-matched `interp_<arch>_depth_pdl.cubin` once for an engine (returns `None`
    /// when absent or ABI mismatch). Optional high-SMEM kernels downgrade to `None` on GPUs with
    /// smaller opt-in SMEM (e.g. 99 KB on `sm_89`/`sm_120a`) rather than aborting load.
    pub(super) fn try_load(be: &Arc<CudaBackend>, assets: &Path) -> Result<Option<Arc<Self>>> {
        let cc = be.compute_capability();
        let candidates: &[&str] = match cc {
            (12, _) => &["interp_sm120_depth_pdl.cubin"],
            (10, _) => &["interp_sm100a_depth_pdl.cubin"],
            (9, 0) => &["interp_sm90a_depth_pdl.cubin"],
            (8, 9) => &["interp_sm89_depth_pdl.cubin"],
            (8, _) => &["interp_sm80_depth_pdl.cubin"],
            _ => &[],
        };
        let Some(bytes) = candidates
            .iter()
            .find_map(|name| std::fs::read(assets.join(name)).ok())
        else {
            return Ok(None);
        };
        let module = be.module_load(&bytes)?;
        struct ModuleGuard<'a>(&'a CudaBackend, Option<Module>);
        impl Drop for ModuleGuard<'_> {
            fn drop(&mut self) {
                if let Some(m) = self.1.take() {
                    let _ = self.0.module_unload(&m);
                }
            }
        }
        let mut guard = ModuleGuard(be, Some(module));
        let module_ref = guard.1.as_ref().unwrap();
        let abi = be.module_global_u32(module_ref, "plow_depth_pdl_abi")?;
        if abi != Some(1) {
            return Ok(None);
        }
        let pdl = cc.0 >= 9
            && be
                .module_global_u32(module_ref, "plow_pdl_wait_1")?
                .is_some_and(|v| v != 0);
        let f = |name: &str| be.get_function(module_ref, name);
        let is_hopper = cc == (9, 0);
        let smem_limit = be.smem_optin();
        let has_tc_carve = is_hopper && f("plow_depth_add_norm_tc").is_ok();
        let opt_smem = |name: &str, max_smem: u32| -> Result<Option<KernelFn>> {
            let Some(k) = f(name).ok() else {
                return Ok(None);
            };
            if max_smem > 49152 {
                if (smem_limit > 0 && max_smem > smem_limit)
                    || be.set_max_dynamic_smem(k, max_smem).is_err()
                {
                    return Ok(None);
                }
            }
            if has_tc_carve {
                let _ = be.set_preferred_smem_carveout(k, 50);
            }
            Ok(Some(k))
        };
        let opt_carve = |name: &str| -> Option<KernelFn> {
            let k = f(name).ok();
            if let Some(k) = k {
                if has_tc_carve {
                    let _ = be.set_preferred_smem_carveout(k, 50);
                }
            }
            k
        };
        let fns = PdlGemmFns {
            ada: cc == (8, 9),
            rms_norm: f("plow_depth_rms_norm")?,
            add_norm: f("plow_depth_add_norm")?,
            add_norm_tc: opt_carve("plow_depth_add_norm_tc"),
            gemv_small: f("plow_depth_gemv_small")?,
            gemm_ws16: opt_carve("plow_depth_gemm_ws16"),
            gemm_ws32: opt_carve("plow_depth_gemm_ws32"),
            gemm_ws64: opt_smem("plow_depth_gemm_ws64", 98304)?,
            gemm_ws16n_m16: opt_carve("plow_depth_gemm_ws16n_m16"),
            gemm_ws16n_m32: opt_smem("plow_depth_gemm_ws16n_m32", 65536)?,
            gemm_ws16n_3s_m16: opt_smem("plow_depth_gemm_ws16n_3s_m16", 65536)?,
            gemm_ws16n_3s_m32: opt_smem("plow_depth_gemm_ws16n_3s_m32", 98304)?,
            gemm_ws8k8_m16: opt_smem("plow_depth_gemm_ws8k8_m16", 65536)?,
            gemm_ws8k8_m32: opt_smem("plow_depth_gemm_ws8k8_m32", 98304)?,
            gemm_ws8k8_3s_m16: opt_smem("plow_depth_gemm_ws8k8_3s_m16", 98304)?,
            gemm_ws16k8_m48: opt_smem("plow_depth_gemm_ws16k8_m48", 163840)?,
            gemm_ws16n_m48: opt_smem("plow_depth_gemm_ws16n_m48", 81920)?,
            gemm_tc: f("plow_depth_gemm_tc")?,
            qkv_small: f("plow_depth_qkv_small")?,
            qkv_ws16: opt_carve("plow_depth_qkv_ws16"),
            qkv_ws32: opt_carve("plow_depth_qkv_ws32"),
            qkv_ws64: opt_smem("plow_depth_qkv_ws64", 98304)?,
            qkv_ws16n_m16: opt_carve("plow_depth_qkv_ws16n_m16"),
            qkv_ws16n_m32: opt_smem("plow_depth_qkv_ws16n_m32", 65536)?,
            qkv_wgmma: [
                opt_smem("plow_depth_qkv_wgmma_m8", 65536)?,
                opt_smem("plow_depth_qkv_wgmma_m16", 65536)?,
                opt_smem("plow_depth_qkv_wgmma_m32", 81920)?,
                opt_smem("plow_depth_qkv_wgmma_m48", 98304)?,
                opt_smem("plow_depth_qkv_wgmma_m64", 81920)?,
            ],
            qkv_tc: f("plow_depth_qkv_tc")?,
            glu_small: f("plow_depth_glu_small")?,
            glu_ws16: opt_carve("plow_depth_glu_ws16"),
            glu_ws32: opt_smem("plow_depth_glu_ws32", 65536)?,
            glu_ws64: opt_smem("plow_depth_glu_ws64", 98304)?,
            glu_ws16n_m16: opt_smem("plow_depth_glu_ws16n_m16", 65536)?,
            glu_ws16n_m32: opt_smem("plow_depth_glu_ws16n_m32", 81920)?,
            glu_ws16n_m48: opt_smem("plow_depth_glu_ws16n_m48", 98304)?,
            glu_wgmma: [
                opt_smem("plow_depth_glu_wgmma_m8", 114688)?,
                opt_smem("plow_depth_glu_wgmma_m16", 114688)?,
                opt_smem("plow_depth_glu_wgmma_m32", 131072)?,
                opt_smem("plow_depth_glu_wgmma_m48", 98304)?,
                opt_smem("plow_depth_glu_wgmma_m64", 114688)?,
            ],
            glu_tc: f("plow_depth_glu_tc")?,
            silu_mul_pair: f("plow_depth_silu_mul_pair").ok(),
            gemv_fp8_small: f("plow_depth_gemv_fp8_small").ok(),
            gemm_fp8_ws16n_m16: opt_carve("plow_depth_gemm_fp8_ws16n_m16"),
            gemm_fp8_ws16n_m32: opt_carve("plow_depth_gemm_fp8_ws16n_m32"),
            gemm_fp8_ws16n_m48: opt_smem("plow_depth_gemm_fp8_ws16n_m48", 65536)?,
            gemm_fp8_ws16n_m64: opt_smem("plow_depth_gemm_fp8_ws16n_m64", 98304)?,
            gemm_fp8_ws8k8_m16: opt_carve("plow_depth_gemm_fp8_ws8k8_m16"),
            gemm_fp8_ws8k8_m32: opt_smem("plow_depth_gemm_fp8_ws8k8_m32", 98304)?,
            qkv_fp8_small: f("plow_depth_qkv_fp8_small").ok(),
            qkv_fp8_ws16n_m16: opt_carve("plow_depth_qkv_fp8_ws16n_m16"),
            qkv_fp8_ws16n_m32: opt_carve("plow_depth_qkv_fp8_ws16n_m32"),
            qkv_fp8_ws16n_m48: opt_smem("plow_depth_qkv_fp8_ws16n_m48", 65536)?,
            qkv_fp8_ws16n_m64: opt_smem("plow_depth_qkv_fp8_ws16n_m64", 98304)?,
            glu_fp8_small: f("plow_depth_glu_fp8_small").ok(),
            glu_fp8_ws16n_m16: opt_carve("plow_depth_glu_fp8_ws16n_m16"),
            glu_fp8_ws16n_m32: opt_smem("plow_depth_glu_fp8_ws16n_m32", 65536)?,
            glu_fp8_ws16n_m48: opt_smem("plow_depth_glu_fp8_ws16n_m48", 81920)?,
            glu_fp8_ws16n_m64: opt_smem("plow_depth_glu_fp8_ws16n_m64", 98304)?,
            rms_norm_q8: opt_carve("plow_depth_rms_norm_q8"),
            add_norm_q8: opt_carve("plow_depth_add_norm_q8"),
            quant_row_fp8: opt_carve("plow_depth_quant_row_fp8"),
            gemm_e4m3_4w16: [
                opt_carve("plow_depth_gemm_e4m3_4w16_m16"),
                opt_smem("plow_depth_gemm_e4m3_4w16_m32", 65536)?,
                opt_smem("plow_depth_gemm_e4m3_4w16_m48", 81920)?,
                opt_smem("plow_depth_gemm_e4m3_4w16_m64", 98304)?,
            ],
            gemm_e4m3_8w8: [
                opt_smem("plow_depth_gemm_e4m3_8w8_m16", 65536)?,
                opt_smem("plow_depth_gemm_e4m3_8w8_m32", 98304)?,
                opt_smem("plow_depth_gemm_e4m3_8w8_m48", 131072)?,
            ],
            gemm_e4m3_8w16: [
                opt_smem("plow_depth_gemm_e4m3_8w16_m48", 163840)?,
                opt_smem("plow_depth_gemm_e4m3_8w16_m64", 196608)?,
            ],
            qkv_e4m3_4w16: [
                opt_carve("plow_depth_qkv_e4m3_4w16_m16"),
                opt_smem("plow_depth_qkv_e4m3_4w16_m32", 65536)?,
                opt_smem("plow_depth_qkv_e4m3_4w16_m48", 81920)?,
                opt_smem("plow_depth_qkv_e4m3_4w16_m64", 98304)?,
            ],
            glu_e4m3_4w16: [
                opt_smem("plow_depth_glu_e4m3_4w16_m16", 65536)?,
                opt_smem("plow_depth_glu_e4m3_4w16_m32", 81920)?,
                opt_smem("plow_depth_glu_e4m3_4w16_m48", 98304)?,
                opt_smem("plow_depth_glu_e4m3_4w16_m64", 114688)?,
            ],
        };
        Ok(Some(Arc::new(Self {
            be: Arc::clone(be),
            module: guard.1.take().unwrap(),
            pdl,
            has_tc_carve,
            has_fp8_tc: cc >= (8, 9),
            fns,
        })))
    }

    pub(super) fn get_fn(&self, be: &CudaBackend, name: &str) -> Result<KernelFn> {
        be.get_function(&self.module, name)
    }

    pub(super) fn opt_carve(&self, be: &CudaBackend, name: &str) -> Option<KernelFn> {
        let k = be.get_function(&self.module, name).ok();
        if let Some(k) = k {
            if self.has_tc_carve {
                let _ = be.set_preferred_smem_carveout(k, 50);
            }
        }
        k
    }

    pub(super) fn opt_smem(
        &self,
        be: &CudaBackend,
        name: &str,
        max_smem: u32,
    ) -> Result<Option<KernelFn>> {
        let Some(k) = be.get_function(&self.module, name).ok() else {
            return Ok(None);
        };
        let smem_limit = be.smem_optin();
        if max_smem > 49152
            && ((smem_limit > 0 && max_smem > smem_limit)
                || be.set_max_dynamic_smem(k, max_smem).is_err())
        {
            return Ok(None);
        }
        if self.has_tc_carve {
            let _ = be.set_preferred_smem_carveout(k, 50);
        }
        Ok(Some(k))
    }

    pub(super) fn has_fp8_kernels(&self) -> bool {
        let f = &self.fns;
        f.gemv_fp8_small.is_some()
            && f.gemm_fp8_ws16n_m16.is_some()
            && f.gemm_fp8_ws16n_m32.is_some()
            && f.gemm_fp8_ws16n_m48.is_some()
            && f.gemm_fp8_ws16n_m64.is_some()
            && f.qkv_fp8_small.is_some()
            && f.qkv_fp8_ws16n_m16.is_some()
            && f.qkv_fp8_ws16n_m32.is_some()
            && f.qkv_fp8_ws16n_m48.is_some()
            && f.qkv_fp8_ws16n_m64.is_some()
            && f.glu_fp8_small.is_some()
            && f.glu_fp8_ws16n_m16.is_some()
            && f.glu_fp8_ws16n_m32.is_some()
            && f.glu_fp8_ws16n_m48.is_some()
            && f.glu_fp8_ws16n_m64.is_some()
    }

    pub(super) fn has_e4m3_kernels(&self) -> bool {
        if !self.has_fp8_tc {
            return false;
        }
        let f = &self.fns;
        f.rms_norm_q8.is_some()
            && f.add_norm_q8.is_some()
            && f.quant_row_fp8.is_some()
            && f.gemm_e4m3_4w16.iter().all(Option::is_some)
            && f.qkv_e4m3_4w16.iter().all(Option::is_some)
            && f.glu_e4m3_4w16[..3].iter().all(Option::is_some)
    }
}

/// Shared cuBLASLt pair-plan builder for Gate+Up and K+V paired projections.
#[allow(clippy::too_many_arguments)]
pub(super) fn prepare_lt_pair_plans(
    lt: &Arc<Lt>,
    lt_pair_plans: &mut HashMap<(u32, u32, u32, i64, i64), Arc<Plan>>,
    rows: u32,
    n: u32,
    k: u32,
    pair_in: u64,
    c_lo: u64,
    c_stride: i64,
    weight_pairs: impl IntoIterator<Item = (u64, u64)>,
) {
    let mut template: Option<Arc<Plan>> = None;
    for (w_lo, w_hi) in weight_pairs {
        if ((w_hi - w_lo) & 1) != 0 {
            continue;
        }
        let w_stride = ((w_hi - w_lo) >> 1) as i64;
        let key = (rows, n, k, w_stride, c_stride);
        if let Some(existing) = lt_pair_plans.get(&key) {
            if template.is_none() {
                template = Some(Arc::clone(existing));
            }
            continue;
        }
        let pair = Pair {
            w_stride,
            c_stride,
            input: pair_in,
            output: c_lo,
            cold: true,
        };
        if let Ok(plan) = lt.pair_plan(rows, n, k, w_lo, pair, template.as_deref(), &[rows]) {
            if template.is_none() {
                template = Some(Arc::clone(&plan));
            }
            lt_pair_plans.insert(key, plan);
        }
    }
}

/// Shared graph-capture launcher for GEMM / QKV / GLU / RMSNorm / AddNorm ops.
pub(super) struct PdlDispatch<'a> {
    pub be: &'a CudaBackend,
    pub fns: &'a PdlGemmFns,
    pub stream: &'a CudaStream,
    pub pdl: bool,
    /// Minimum row count where plain BF16 GEMM prefers `cuBLASLt` over native PDL (`49` Depth, `48` Talker).
    pub lt_min_rows: u32,
    pub lt_plans: &'a HashMap<(u32, u32, u32), Arc<Plan>>,
    pub lt_pair_plans: &'a HashMap<(u32, u32, u32, i64, i64), Arc<Plan>>,
    pub pair_buf: Option<&'a DeviceMem>,
    pub q8_ptr: u64,
    pub q8_sc_ptr: u64,
}

/// The BF16 product an Ada part runs at 3 to 32 rows. Reading the weights sets the pace on its narrow
/// bus, and these read them faster than the streaming tiles tuned on an H100 (L4, all products of a
/// Qwen3-TTS frame: 23.5 to 22.5 ms at 8 rows, 24.7 to 23.6 at 32, of 20.1 for the reads alone).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AdaArm {
    /// The kernel of one and two rows, which holds up to [`SMALL_ROWS`].
    Small,
    /// The cached-weight tile.
    Tc,
}

/// The `_small` kernels compute this many rows and leave any further ones unwritten.
const SMALL_ROWS: u32 = 4;

/// `cols`: output columns, of both products of a gated MLP. `None` keeps the common choice.
fn ada_arm(ada: bool, rows: u32, cols: u32, kind: PdlProduct) -> Option<AdaArm> {
    if !ada || !(3..=32).contains(&rows) {
        return None;
    }
    match kind {
        PdlProduct::Plain => (cols <= 1024).then_some(AdaArm::Tc),
        PdlProduct::Qkv if rows <= SMALL_ROWS => Some(AdaArm::Small),
        PdlProduct::Glu if rows <= SMALL_ROWS && cols >= 8192 => Some(AdaArm::Small),
        PdlProduct::Qkv | PdlProduct::Glu => Some(AdaArm::Tc),
    }
}

#[derive(Clone, Copy, Debug)]
enum PdlProduct {
    Plain,
    Qkv,
    Glu,
}

impl<'a> PdlDispatch<'a> {
    #[inline]
    pub(super) fn has_e4m3(&self) -> bool {
        self.q8_ptr != 0
    }

    pub(super) fn launch_quant_row(&self, x_in: u64, rows: u32, k: u32) -> Result<()> {
        let (mut o8, mut sc, mut x_p, mut r_v, mut k_v) =
            (self.q8_ptr, self.q8_sc_ptr, x_in, rows, k);
        let mut p: [*mut c_void; 5] = [
            &mut o8 as *mut _ as *mut c_void,
            &mut sc as *mut _ as *mut c_void,
            &mut x_p as *mut _ as *mut c_void,
            &mut r_v as *mut _ as *mut c_void,
            &mut k_v as *mut _ as *mut c_void,
        ];
        self.be.launch_kernel_pdl(
            self.fns.quant_row_fp8.unwrap(),
            rows,
            256,
            0,
            &mut p,
            Some(self.stream),
            self.pdl,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_rms_norm(
        &self,
        out: u64,
        x: u64,
        gamma: u64,
        rows: u32,
        hidden: u32,
        eps: f32,
        for_q8: bool,
    ) -> Result<()> {
        if for_q8 && self.has_e4m3() && rows >= 3 {
            let (mut ob, mut o8, mut osc, mut x_p, mut g_p, mut r_v, mut h_v, mut e_v) = (
                0u64,
                self.q8_ptr,
                self.q8_sc_ptr,
                x,
                gamma,
                rows,
                hidden,
                eps,
            );
            let mut p: [*mut c_void; 8] = [
                &mut ob as *mut _ as *mut c_void,
                &mut o8 as *mut _ as *mut c_void,
                &mut osc as *mut _ as *mut c_void,
                &mut x_p as *mut _ as *mut c_void,
                &mut g_p as *mut _ as *mut c_void,
                &mut r_v as *mut _ as *mut c_void,
                &mut h_v as *mut _ as *mut c_void,
                &mut e_v as *mut _ as *mut c_void,
            ];
            return self.be.launch_kernel_pdl(
                self.fns.rms_norm_q8.unwrap(),
                rows,
                128,
                0,
                &mut p,
                Some(self.stream),
                self.pdl,
            );
        }
        let (mut out_p, mut x_p, mut g_p, mut r_v, mut h_v, mut e_v) =
            (out, x, gamma, rows, hidden, eps);
        let mut p: [*mut c_void; 6] = [
            &mut out_p as *mut _ as *mut c_void,
            &mut x_p as *mut _ as *mut c_void,
            &mut g_p as *mut _ as *mut c_void,
            &mut r_v as *mut _ as *mut c_void,
            &mut h_v as *mut _ as *mut c_void,
            &mut e_v as *mut _ as *mut c_void,
        ];
        self.be.launch_kernel_pdl(
            self.fns.rms_norm,
            rows,
            128,
            0,
            &mut p,
            Some(self.stream),
            self.pdl,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_add_norm(
        &self,
        xn: u64,
        x: u64,
        delta: u64,
        gamma: u64,
        rows: u32,
        hidden: u32,
        eps: f32,
        for_q8: bool,
    ) -> Result<()> {
        if for_q8 && self.has_e4m3() && rows >= 3 {
            let (mut ob, mut o8, mut osc, mut x_p, mut d_p, mut g_p, mut r_v, mut h_v, mut e_v) = (
                0u64,
                self.q8_ptr,
                self.q8_sc_ptr,
                x,
                delta,
                gamma,
                rows,
                hidden,
                eps,
            );
            let mut p: [*mut c_void; 9] = [
                &mut ob as *mut _ as *mut c_void,
                &mut o8 as *mut _ as *mut c_void,
                &mut osc as *mut _ as *mut c_void,
                &mut x_p as *mut _ as *mut c_void,
                &mut d_p as *mut _ as *mut c_void,
                &mut g_p as *mut _ as *mut c_void,
                &mut r_v as *mut _ as *mut c_void,
                &mut h_v as *mut _ as *mut c_void,
                &mut e_v as *mut _ as *mut c_void,
            ];
            return self.be.launch_kernel_pdl(
                self.fns.add_norm_q8.unwrap(),
                rows,
                128,
                0,
                &mut p,
                Some(self.stream),
                self.pdl,
            );
        }
        let (mut xn_p, mut x_p, mut d_p, mut g_p, mut r_v, mut h_v, mut e_v) =
            (xn, x, delta, gamma, rows, hidden, eps);
        let mut p: [*mut c_void; 7] = [
            &mut xn_p as *mut _ as *mut c_void,
            &mut x_p as *mut _ as *mut c_void,
            &mut d_p as *mut _ as *mut c_void,
            &mut g_p as *mut _ as *mut c_void,
            &mut r_v as *mut _ as *mut c_void,
            &mut h_v as *mut _ as *mut c_void,
            &mut e_v as *mut _ as *mut c_void,
        ];
        let kfn = if rows >= 3 {
            self.fns.add_norm_tc.unwrap_or(self.fns.add_norm)
        } else {
            self.fns.add_norm
        };
        self.be
            .launch_kernel_pdl(kfn, rows, 128, 0, &mut p, Some(self.stream), self.pdl)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_gemv(
        &self,
        out: u64,
        x: u64,
        w: u64,
        scale: u64,
        bias: u64,
        rows: u32,
        n: u32,
        k: u32,
    ) -> Result<()> {
        let f = self.fns;
        let be = self.be;
        let stream = self.stream;
        let pdl = self.pdl;
        // Skip extra quant_row_fp8 launch on small Depth O/Down at rows <= 16 where ws8k8 W8A16 wins.
        if scale != 0 && self.has_e4m3() && (rows > 16 || (rows >= 3 && k >= 4096)) {
            self.launch_quant_row(x, rows, k)?;
            let (mut out, mut x8, mut xsc, mut w, mut wsc, mut bias, mut rows_v, mut n_v, mut k_v) =
                (out, self.q8_ptr, self.q8_sc_ptr, w, scale, bias, rows, n, k);
            let mut p: [*mut c_void; 9] = [
                &mut out as *mut _ as *mut c_void,
                &mut x8 as *mut _ as *mut c_void,
                &mut xsc as *mut _ as *mut c_void,
                &mut w as *mut _ as *mut c_void,
                &mut wsc as *mut _ as *mut c_void,
                &mut bias as *mut _ as *mut c_void,
                &mut rows_v as *mut _ as *mut c_void,
                &mut n_v as *mut _ as *mut c_void,
                &mut k_v as *mut _ as *mut c_void,
            ];
            let use_8w = n <= 2048 && (k & 1023) == 0;
            return if rows <= 16 && use_8w && f.gemm_e4m3_8w8[0].is_some() {
                be.launch_kernel_grid_pdl(
                    f.gemm_e4m3_8w8[0].unwrap(),
                    [n.div_ceil(8), 1, 1],
                    256,
                    55296,
                    &mut p,
                    Some(stream),
                    pdl,
                )
            } else if rows <= 32 && use_8w && f.gemm_e4m3_8w8[1].is_some() {
                be.launch_kernel_grid_pdl(
                    f.gemm_e4m3_8w8[1].unwrap(),
                    [n.div_ceil(8), 1, 1],
                    256,
                    92160,
                    &mut p,
                    Some(stream),
                    pdl,
                )
            } else if rows <= 48 && use_8w && n <= 1024 && f.gemm_e4m3_8w8[2].is_some() {
                be.launch_kernel_grid_pdl(
                    f.gemm_e4m3_8w8[2].unwrap(),
                    [n.div_ceil(8), 1, 1],
                    256,
                    129024,
                    &mut p,
                    Some(stream),
                    pdl,
                )
            } else if rows <= 48 && use_8w && f.gemm_e4m3_8w16[0].is_some() {
                be.launch_kernel_grid_pdl(
                    f.gemm_e4m3_8w16[0].unwrap(),
                    [n.div_ceil(16), 1, 1],
                    256,
                    147456,
                    &mut p,
                    Some(stream),
                    pdl,
                )
            } else if rows > 48 && use_8w && f.gemm_e4m3_8w16[1].is_some() {
                be.launch_kernel_grid_pdl(
                    f.gemm_e4m3_8w16[1].unwrap(),
                    [n.div_ceil(16), rows.div_ceil(64), 1],
                    256,
                    184320,
                    &mut p,
                    Some(stream),
                    pdl,
                )
            } else {
                let (idx, smem, gy) = if rows <= 16 {
                    (0, 36864, 1)
                } else if rows <= 32 {
                    (1, 55296, 1)
                } else if rows <= 48 {
                    (2, 73728, 1)
                } else {
                    (3, 92160, rows.div_ceil(64))
                };
                be.launch_kernel_grid_pdl(
                    f.gemm_e4m3_4w16[idx].unwrap(),
                    [n.div_ceil(16), gy, 1],
                    128,
                    smem,
                    &mut p,
                    Some(stream),
                    pdl,
                )
            };
        }
        if scale != 0 {
            let (mut out, mut x, mut w, mut scale, mut bias, mut rows_v, mut n_v, mut k_v) =
                (out, x, w, scale, bias, rows, n, k);
            let mut p: [*mut c_void; 8] = [
                &mut out as *mut _ as *mut c_void,
                &mut x as *mut _ as *mut c_void,
                &mut w as *mut _ as *mut c_void,
                &mut scale as *mut _ as *mut c_void,
                &mut bias as *mut _ as *mut c_void,
                &mut rows_v as *mut _ as *mut c_void,
                &mut n_v as *mut _ as *mut c_void,
                &mut k_v as *mut _ as *mut c_void,
            ];
            return if rows <= 2 {
                let grid = if n <= 1024 {
                    n.div_ceil(4)
                } else {
                    n.div_ceil(8)
                };
                be.launch_kernel_pdl(
                    f.gemv_fp8_small.unwrap(),
                    grid,
                    256,
                    0,
                    &mut p,
                    Some(stream),
                    pdl,
                )
            } else if rows <= 16 && n <= 1024 && (k & 511) == 0 && f.gemm_fp8_ws8k8_m16.is_some() {
                be.launch_kernel_grid_pdl(
                    f.gemm_fp8_ws8k8_m16.unwrap(),
                    [n.div_ceil(8), 1, 1],
                    256,
                    FP8_WS8K8_M16_SMEM,
                    &mut p,
                    Some(stream),
                    pdl,
                )
            } else if rows <= 16 {
                be.launch_kernel_grid_pdl(
                    f.gemm_fp8_ws16n_m16.unwrap(),
                    [n.div_ceil(16), 1, 1],
                    128,
                    FP8_WS16N_M16_SMEM,
                    &mut p,
                    Some(stream),
                    pdl,
                )
            } else if rows <= 32 && n <= 1024 && (k & 511) == 0 && f.gemm_fp8_ws8k8_m32.is_some() {
                be.launch_kernel_grid_pdl(
                    f.gemm_fp8_ws8k8_m32.unwrap(),
                    [n.div_ceil(8), 1, 1],
                    256,
                    FP8_WS8K8_M32_SMEM,
                    &mut p,
                    Some(stream),
                    pdl,
                )
            } else if rows <= 32 {
                be.launch_kernel_grid_pdl(
                    f.gemm_fp8_ws16n_m32.unwrap(),
                    [n.div_ceil(16), 1, 1],
                    128,
                    FP8_WS16N_M32_SMEM,
                    &mut p,
                    Some(stream),
                    pdl,
                )
            } else if rows <= 48 {
                be.launch_kernel_grid_pdl(
                    f.gemm_fp8_ws16n_m48.unwrap(),
                    [n.div_ceil(16), 1, 1],
                    128,
                    FP8_WS16N_M48_SMEM,
                    &mut p,
                    Some(stream),
                    pdl,
                )
            } else {
                be.launch_kernel_grid_pdl(
                    f.gemm_fp8_ws16n_m64.unwrap(),
                    [n.div_ceil(16), rows.div_ceil(64), 1],
                    128,
                    FP8_WS16N_M64_SMEM,
                    &mut p,
                    Some(stream),
                    pdl,
                )
            };
        }
        if bias == 0 && rows >= self.lt_min_rows {
            if let Some(plan) = self.lt_plans.get(&(rows, n, k)) {
                return plan.run(x, w, out, stream);
            }
        }
        let (mut out, mut x, mut w, mut bias, mut rows_v, mut n_v, mut k_v) =
            (out, x, w, bias, rows, n, k);
        let mut p: [*mut c_void; 7] = [
            &mut out as *mut _ as *mut c_void,
            &mut x as *mut _ as *mut c_void,
            &mut w as *mut _ as *mut c_void,
            &mut bias as *mut _ as *mut c_void,
            &mut rows_v as *mut _ as *mut c_void,
            &mut n_v as *mut _ as *mut c_void,
            &mut k_v as *mut _ as *mut c_void,
        ];
        let ada = ada_arm(f.ada, rows, n, PdlProduct::Plain);
        if rows <= 2 {
            let grid = if n <= 1024 && (k & 15) == 0 {
                n.div_ceil(4)
            } else {
                n.div_ceil(8)
            };
            be.launch_kernel_pdl(f.gemv_small, grid, 256, 0, &mut p, Some(stream), pdl)
        } else if ada == Some(AdaArm::Tc) {
            be.launch_kernel_grid_pdl(
                f.gemm_tc,
                [n.div_ceil(8), 1, 1],
                128,
                tc_smem(rows, false),
                &mut p,
                Some(stream),
                pdl,
            )
        } else if rows <= 16 && n <= 1024 && (k & 511) == 0 && f.gemm_ws8k8_3s_m16.is_some() {
            be.launch_kernel_grid_pdl(
                f.gemm_ws8k8_3s_m16.unwrap(),
                [n.div_ceil(8), 1, 1],
                256,
                WS8K8_3S_M16_SMEM,
                &mut p,
                Some(stream),
                pdl,
            )
        } else if rows <= 16 && n <= 1024 && (k & 511) == 0 && f.gemm_ws8k8_m16.is_some() {
            be.launch_kernel_grid_pdl(
                f.gemm_ws8k8_m16.unwrap(),
                [n.div_ceil(8), 1, 1],
                256,
                WS8K8_M16_SMEM,
                &mut p,
                Some(stream),
                pdl,
            )
        } else if rows <= 16 && n >= 2048 && (k & 255) == 0 && f.gemm_ws16n_3s_m16.is_some() {
            be.launch_kernel_grid_pdl(
                f.gemm_ws16n_3s_m16.unwrap(),
                [n.div_ceil(16), 1, 1],
                128,
                WS16N_3S_M16_SMEM,
                &mut p,
                Some(stream),
                pdl,
            )
        } else if rows <= 16 && n >= 2048 && (k & 255) == 0 && f.gemm_ws16n_m16.is_some() {
            be.launch_kernel_grid_pdl(
                f.gemm_ws16n_m16.unwrap(),
                [n.div_ceil(16), 1, 1],
                128,
                WS16N_M16_SMEM,
                &mut p,
                Some(stream),
                pdl,
            )
        } else if rows <= 16 && (k & 255) == 0 && f.gemm_ws16.is_some() {
            be.launch_kernel_grid_pdl(
                f.gemm_ws16.unwrap(),
                [n.div_ceil(8), 1, 1],
                128,
                WS16_SMEM,
                &mut p,
                Some(stream),
                pdl,
            )
        } else if rows <= 32 && n >= 1024 && (k & 255) == 0 && f.gemm_ws16n_3s_m32.is_some() {
            be.launch_kernel_grid_pdl(
                f.gemm_ws16n_3s_m32.unwrap(),
                [n.div_ceil(16), 1, 1],
                128,
                WS16N_3S_M32_SMEM,
                &mut p,
                Some(stream),
                pdl,
            )
        } else if rows <= 32 && n <= 1024 && (k & 511) == 0 && f.gemm_ws8k8_m32.is_some() {
            be.launch_kernel_grid_pdl(
                f.gemm_ws8k8_m32.unwrap(),
                [n.div_ceil(8), 1, 1],
                256,
                WS8K8_M32_SMEM,
                &mut p,
                Some(stream),
                pdl,
            )
        } else if rows <= 32 && n >= 2048 && (k & 255) == 0 && f.gemm_ws16n_m32.is_some() {
            be.launch_kernel_grid_pdl(
                f.gemm_ws16n_m32.unwrap(),
                [n.div_ceil(16), 1, 1],
                128,
                WS16N_M32_SMEM,
                &mut p,
                Some(stream),
                pdl,
            )
        } else if rows <= 32 && (k & 255) == 0 && f.gemm_ws32.is_some() {
            be.launch_kernel_grid_pdl(
                f.gemm_ws32.unwrap(),
                [n.div_ceil(8), 1, 1],
                128,
                WS32_SMEM,
                &mut p,
                Some(stream),
                pdl,
            )
        } else if rows <= 48 && n <= 1024 && (k & 511) == 0 && f.gemm_ws16k8_m48.is_some() {
            be.launch_kernel_grid_pdl(
                f.gemm_ws16k8_m48.unwrap(),
                [n.div_ceil(16), 1, 1],
                256,
                WS16K8_M48_SMEM,
                &mut p,
                Some(stream),
                pdl,
            )
        } else if rows <= 48 && (k & 255) == 0 && f.gemm_ws16n_m48.is_some() {
            be.launch_kernel_grid_pdl(
                f.gemm_ws16n_m48.unwrap(),
                [n.div_ceil(16), 1, 1],
                128,
                WS16N_M48_SMEM,
                &mut p,
                Some(stream),
                pdl,
            )
        } else if rows <= 64 && (k & 255) == 0 && f.gemm_ws64.is_some() {
            be.launch_kernel_grid_pdl(
                f.gemm_ws64.unwrap(),
                [n.div_ceil(8), 1, 1],
                128,
                WS64_SMEM,
                &mut p,
                Some(stream),
                pdl,
            )
        } else {
            be.launch_kernel_grid_pdl(
                f.gemm_tc,
                [n.div_ceil(8), rows.div_ceil(64), 1],
                128,
                tc_smem(rows, false),
                &mut p,
                Some(stream),
                pdl,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_qkv(
        &self,
        qg_out: u64,
        kg_out: u64,
        vg_out: u64,
        x: u64,
        wq_w: u64,
        wk_w: u64,
        wv_w: u64,
        sq_w: u64,
        sk_w: u64,
        sv_w: u64,
        fp8: bool,
        rows: u32,
        qd: u32,
        kd: u32,
        vd: u32,
        hidden: u32,
    ) -> Result<()> {
        let f = self.fns;
        let be = self.be;
        let stream = self.stream;
        let pdl = self.pdl;
        let ntot = qd + kd + vd;
        if fp8 && self.has_e4m3() && rows >= 3 {
            let (mut qg, mut kg, mut vg, mut x8, mut xsc, mut wq, mut wk, mut wv) = (
                qg_out,
                kg_out,
                vg_out,
                self.q8_ptr,
                self.q8_sc_ptr,
                wq_w,
                wk_w,
                wv_w,
            );
            let (mut sq, mut sk, mut sv) = (sq_w, sk_w, sv_w);
            let (mut rows_v, mut qd_v, mut kd_v, mut vd_v, mut k_v) = (rows, qd, kd, vd, hidden);
            let mut p: [*mut c_void; 16] = [
                &mut qg as *mut _ as *mut c_void,
                &mut kg as *mut _ as *mut c_void,
                &mut vg as *mut _ as *mut c_void,
                &mut x8 as *mut _ as *mut c_void,
                &mut xsc as *mut _ as *mut c_void,
                &mut wq as *mut _ as *mut c_void,
                &mut wk as *mut _ as *mut c_void,
                &mut wv as *mut _ as *mut c_void,
                &mut sq as *mut _ as *mut c_void,
                &mut sk as *mut _ as *mut c_void,
                &mut sv as *mut _ as *mut c_void,
                &mut rows_v as *mut _ as *mut c_void,
                &mut qd_v as *mut _ as *mut c_void,
                &mut kd_v as *mut _ as *mut c_void,
                &mut vd_v as *mut _ as *mut c_void,
                &mut k_v as *mut _ as *mut c_void,
            ];
            let (idx, smem, gy) = if rows <= 16 {
                (0, 36864, 1)
            } else if rows <= 32 {
                (1, 55296, 1)
            } else if rows <= 48 {
                (2, 73728, 1)
            } else {
                (3, 92160, rows.div_ceil(64))
            };
            return be.launch_kernel_grid_pdl(
                f.qkv_e4m3_4w16[idx].unwrap(),
                [ntot.div_ceil(16), gy, 1],
                128,
                smem,
                &mut p,
                Some(stream),
                pdl,
            );
        }
        if fp8 {
            let (mut qg, mut kg, mut vg, mut x, mut wq, mut wk, mut wv) =
                (qg_out, kg_out, vg_out, x, wq_w, wk_w, wv_w);
            let (mut sq, mut sk, mut sv) = (sq_w, sk_w, sv_w);
            let (mut rows_v, mut qd_v, mut kd_v, mut vd_v, mut k_v) = (rows, qd, kd, vd, hidden);
            let mut p: [*mut c_void; 15] = [
                &mut qg as *mut _ as *mut c_void,
                &mut kg as *mut _ as *mut c_void,
                &mut vg as *mut _ as *mut c_void,
                &mut x as *mut _ as *mut c_void,
                &mut wq as *mut _ as *mut c_void,
                &mut wk as *mut _ as *mut c_void,
                &mut wv as *mut _ as *mut c_void,
                &mut sq as *mut _ as *mut c_void,
                &mut sk as *mut _ as *mut c_void,
                &mut sv as *mut _ as *mut c_void,
                &mut rows_v as *mut _ as *mut c_void,
                &mut qd_v as *mut _ as *mut c_void,
                &mut kd_v as *mut _ as *mut c_void,
                &mut vd_v as *mut _ as *mut c_void,
                &mut k_v as *mut _ as *mut c_void,
            ];
            return if rows <= 2 {
                be.launch_kernel_pdl(
                    f.qkv_fp8_small.unwrap(),
                    ntot.div_ceil(8),
                    256,
                    0,
                    &mut p,
                    Some(stream),
                    pdl,
                )
            } else if rows <= 16 {
                be.launch_kernel_grid_pdl(
                    f.qkv_fp8_ws16n_m16.unwrap(),
                    [ntot.div_ceil(16), 1, 1],
                    128,
                    FP8_WS16N_M16_SMEM,
                    &mut p,
                    Some(stream),
                    pdl,
                )
            } else if rows <= 32 {
                be.launch_kernel_grid_pdl(
                    f.qkv_fp8_ws16n_m32.unwrap(),
                    [ntot.div_ceil(16), 1, 1],
                    128,
                    FP8_WS16N_M32_SMEM,
                    &mut p,
                    Some(stream),
                    pdl,
                )
            } else if rows <= 48 {
                be.launch_kernel_grid_pdl(
                    f.qkv_fp8_ws16n_m48.unwrap(),
                    [ntot.div_ceil(16), 1, 1],
                    128,
                    FP8_WS16N_M48_SMEM,
                    &mut p,
                    Some(stream),
                    pdl,
                )
            } else {
                be.launch_kernel_grid_pdl(
                    f.qkv_fp8_ws16n_m64.unwrap(),
                    [ntot.div_ceil(16), rows.div_ceil(64), 1],
                    128,
                    FP8_WS16N_M64_SMEM,
                    &mut p,
                    Some(stream),
                    pdl,
                )
            };
        }
        if rows >= 17 && (qd & 63) == 0 && (kd & 63) == 0 && (vd & 63) == 0 && (hidden & 127) == 0 {
            let (idx, gy) = if rows <= 32 {
                (2usize, 1u32)
            } else if rows <= 48 {
                (3usize, 1u32)
            } else {
                (4usize, rows.div_ceil(64))
            };
            if let Some(kfn) = f.qkv_wgmma[idx] {
                let (mut qg, mut kg, mut vg, mut x, mut wq, mut wk, mut wv) =
                    (qg_out, kg_out, vg_out, x, wq_w, wk_w, wv_w);
                let (mut rows_v, mut qd_v, mut kd_v, mut vd_v, mut k_v) =
                    (rows, qd, kd, vd, hidden);
                let mut p: [*mut c_void; 12] = [
                    &mut qg as *mut _ as *mut c_void,
                    &mut kg as *mut _ as *mut c_void,
                    &mut vg as *mut _ as *mut c_void,
                    &mut x as *mut _ as *mut c_void,
                    &mut wq as *mut _ as *mut c_void,
                    &mut wk as *mut _ as *mut c_void,
                    &mut wv as *mut _ as *mut c_void,
                    &mut rows_v as *mut _ as *mut c_void,
                    &mut qd_v as *mut _ as *mut c_void,
                    &mut kd_v as *mut _ as *mut c_void,
                    &mut vd_v as *mut _ as *mut c_void,
                    &mut k_v as *mut _ as *mut c_void,
                ];
                return be.launch_kernel_grid_pdl(
                    kfn,
                    [ntot.div_ceil(64), gy, 1],
                    256,
                    WGMMA_QKV_SMEM[idx],
                    &mut p,
                    Some(stream),
                    pdl,
                );
            }
        }
        if rows >= 48 {
            if let Some(pq) = self.lt_plans.get(&(rows, qd, hidden)) {
                let kv_pair = (kd == vd
                    && (wk_w <= wv_w) == (kg_out <= vg_out)
                    && ((wk_w.abs_diff(wv_w)) & 1) == 0
                    && ((kg_out.abs_diff(vg_out)) & 1) == 0)
                    .then(|| {
                        let w_stride = (wk_w.abs_diff(wv_w) >> 1) as i64;
                        let c_stride = (kg_out.abs_diff(vg_out) >> 1) as i64;
                        self.lt_pair_plans
                            .get(&(rows, kd, hidden, w_stride, c_stride))
                    })
                    .flatten();
                if let Some(pkv) = kv_pair {
                    pq.run(x, wq_w, qg_out, stream)?;
                    return pkv.run(x, wk_w.min(wv_w), kg_out.min(vg_out), stream);
                }
                if let (Some(pk), Some(pv)) = (
                    self.lt_plans.get(&(rows, kd, hidden)),
                    self.lt_plans.get(&(rows, vd, hidden)),
                ) {
                    pq.run(x, wq_w, qg_out, stream)?;
                    pk.run(x, wk_w, kg_out, stream)?;
                    return pv.run(x, wv_w, vg_out, stream);
                }
            }
        }
        let (mut qg, mut kg, mut vg, mut x, mut wq, mut wk, mut wv) =
            (qg_out, kg_out, vg_out, x, wq_w, wk_w, wv_w);
        let (mut rows_v, mut qd_v, mut kd_v, mut vd_v, mut k_v) = (rows, qd, kd, vd, hidden);
        let mut p: [*mut c_void; 12] = [
            &mut qg as *mut _ as *mut c_void,
            &mut kg as *mut _ as *mut c_void,
            &mut vg as *mut _ as *mut c_void,
            &mut x as *mut _ as *mut c_void,
            &mut wq as *mut _ as *mut c_void,
            &mut wk as *mut _ as *mut c_void,
            &mut wv as *mut _ as *mut c_void,
            &mut rows_v as *mut _ as *mut c_void,
            &mut qd_v as *mut _ as *mut c_void,
            &mut kd_v as *mut _ as *mut c_void,
            &mut vd_v as *mut _ as *mut c_void,
            &mut k_v as *mut _ as *mut c_void,
        ];
        let ada = ada_arm(f.ada, rows, ntot, PdlProduct::Qkv);
        if rows <= 2 || ada == Some(AdaArm::Small) {
            be.launch_kernel_pdl(
                f.qkv_small,
                ntot.div_ceil(8),
                256,
                0,
                &mut p,
                Some(stream),
                pdl,
            )
        } else if ada == Some(AdaArm::Tc) {
            be.launch_kernel_grid_pdl(
                f.qkv_tc,
                [ntot.div_ceil(8), 1, 1],
                128,
                tc_smem(rows, false),
                &mut p,
                Some(stream),
                pdl,
            )
        } else if rows <= 16 && ntot >= 2048 && (hidden & 255) == 0 && f.qkv_ws16n_m16.is_some() {
            be.launch_kernel_grid_pdl(
                f.qkv_ws16n_m16.unwrap(),
                [ntot.div_ceil(16), 1, 1],
                128,
                WS16N_M16_SMEM,
                &mut p,
                Some(stream),
                pdl,
            )
        } else if rows <= 16 && (hidden & 255) == 0 && f.qkv_ws16.is_some() {
            be.launch_kernel_grid_pdl(
                f.qkv_ws16.unwrap(),
                [ntot.div_ceil(8), 1, 1],
                128,
                WS16_SMEM,
                &mut p,
                Some(stream),
                pdl,
            )
        } else if rows <= 32 && ntot >= 2048 && (hidden & 255) == 0 && f.qkv_ws16n_m32.is_some() {
            be.launch_kernel_grid_pdl(
                f.qkv_ws16n_m32.unwrap(),
                [ntot.div_ceil(16), 1, 1],
                128,
                WS16N_M32_SMEM,
                &mut p,
                Some(stream),
                pdl,
            )
        } else if rows <= 32 && (hidden & 255) == 0 && f.qkv_ws32.is_some() {
            be.launch_kernel_grid_pdl(
                f.qkv_ws32.unwrap(),
                [ntot.div_ceil(8), 1, 1],
                128,
                WS32_SMEM,
                &mut p,
                Some(stream),
                pdl,
            )
        } else if rows <= 64 && (hidden & 255) == 0 && f.qkv_ws64.is_some() {
            be.launch_kernel_grid_pdl(
                f.qkv_ws64.unwrap(),
                [ntot.div_ceil(8), 1, 1],
                128,
                WS64_SMEM,
                &mut p,
                Some(stream),
                pdl,
            )
        } else {
            be.launch_kernel_grid_pdl(
                f.qkv_tc,
                [ntot.div_ceil(8), rows.div_ceil(64), 1],
                128,
                tc_smem(rows, false),
                &mut p,
                Some(stream),
                pdl,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_glu(
        &self,
        fu_out: u64,
        x: u64,
        wgate: u64,
        wup: u64,
        sg_w: u64,
        su_w: u64,
        fp8: bool,
        rows: u32,
        inter: u32,
        hidden: u32,
    ) -> Result<()> {
        let f = self.fns;
        let be = self.be;
        let stream = self.stream;
        let pdl = self.pdl;
        if fp8 && self.has_e4m3() && rows >= 3 {
            let (mut fu, mut x8, mut xsc, mut wg, mut wu, mut sg, mut su) =
                (fu_out, self.q8_ptr, self.q8_sc_ptr, wgate, wup, sg_w, su_w);
            let (mut rows_v, mut i_v, mut k_v) = (rows, inter, hidden);
            let mut p: [*mut c_void; 10] = [
                &mut fu as *mut _ as *mut c_void,
                &mut x8 as *mut _ as *mut c_void,
                &mut xsc as *mut _ as *mut c_void,
                &mut wg as *mut _ as *mut c_void,
                &mut wu as *mut _ as *mut c_void,
                &mut sg as *mut _ as *mut c_void,
                &mut su as *mut _ as *mut c_void,
                &mut rows_v as *mut _ as *mut c_void,
                &mut i_v as *mut _ as *mut c_void,
                &mut k_v as *mut _ as *mut c_void,
            ];
            let (idx, smem, gy) = if rows <= 16 {
                (0, 55296, 1)
            } else if rows <= 32 {
                (1, 73728, 1)
            } else if rows <= 48 || f.glu_e4m3_4w16[3].is_none() {
                (2, 92160, rows.div_ceil(48))
            } else {
                (3, 110592, rows.div_ceil(64))
            };
            return be.launch_kernel_grid_pdl(
                f.glu_e4m3_4w16[idx].unwrap(),
                [inter.div_ceil(16), gy, 1],
                128,
                smem,
                &mut p,
                Some(stream),
                pdl,
            );
        }
        if fp8 {
            let (mut fu, mut x, mut wg, mut wu, mut sg, mut su) =
                (fu_out, x, wgate, wup, sg_w, su_w);
            let (mut rows_v, mut i_v, mut k_v) = (rows, inter, hidden);
            let mut p: [*mut c_void; 9] = [
                &mut fu as *mut _ as *mut c_void,
                &mut x as *mut _ as *mut c_void,
                &mut wg as *mut _ as *mut c_void,
                &mut wu as *mut _ as *mut c_void,
                &mut sg as *mut _ as *mut c_void,
                &mut su as *mut _ as *mut c_void,
                &mut rows_v as *mut _ as *mut c_void,
                &mut i_v as *mut _ as *mut c_void,
                &mut k_v as *mut _ as *mut c_void,
            ];
            return if rows <= 2 {
                be.launch_kernel_pdl(
                    f.glu_fp8_small.unwrap(),
                    inter.div_ceil(8),
                    256,
                    0,
                    &mut p,
                    Some(stream),
                    pdl,
                )
            } else if rows <= 16 {
                be.launch_kernel_grid_pdl(
                    f.glu_fp8_ws16n_m16.unwrap(),
                    [inter.div_ceil(16), 1, 1],
                    128,
                    FP8_GLU_M16_SMEM,
                    &mut p,
                    Some(stream),
                    pdl,
                )
            } else if rows <= 32 {
                be.launch_kernel_grid_pdl(
                    f.glu_fp8_ws16n_m32.unwrap(),
                    [inter.div_ceil(16), 1, 1],
                    128,
                    FP8_GLU_M32_SMEM,
                    &mut p,
                    Some(stream),
                    pdl,
                )
            } else if rows <= 48 {
                be.launch_kernel_grid_pdl(
                    f.glu_fp8_ws16n_m48.unwrap(),
                    [inter.div_ceil(16), 1, 1],
                    128,
                    FP8_GLU_M48_SMEM,
                    &mut p,
                    Some(stream),
                    pdl,
                )
            } else {
                be.launch_kernel_grid_pdl(
                    f.glu_fp8_ws16n_m64.unwrap(),
                    [inter.div_ceil(16), rows.div_ceil(64), 1],
                    128,
                    FP8_GLU_M64_SMEM,
                    &mut p,
                    Some(stream),
                    pdl,
                )
            };
        }
        if rows > 32
            && rows <= 48
            && inter >= 2048
            && inter < 4096
            && (hidden & 255) == 0
            && f.glu_ws16n_m48.is_some()
        {
            let (mut fu, mut x, mut wg, mut wu) = (fu_out, x, wgate, wup);
            let (mut rows_v, mut i_v, mut k_v) = (rows, inter, hidden);
            let mut p: [*mut c_void; 7] = [
                &mut fu as *mut _ as *mut c_void,
                &mut x as *mut _ as *mut c_void,
                &mut wg as *mut _ as *mut c_void,
                &mut wu as *mut _ as *mut c_void,
                &mut rows_v as *mut _ as *mut c_void,
                &mut i_v as *mut _ as *mut c_void,
                &mut k_v as *mut _ as *mut c_void,
            ];
            return be.launch_kernel_grid_pdl(
                f.glu_ws16n_m48.unwrap(),
                [inter.div_ceil(16), 1, 1],
                128,
                WS16N_GLU_M48_SMEM,
                &mut p,
                Some(stream),
                pdl,
            );
        }
        if rows >= 3 && (inter & 63) == 0 && (hidden & 127) == 0 {
            let wgmma_pick = if rows <= 8 && inter >= 4096 {
                Some((0usize, 1u32))
            } else if rows <= 16 && inter >= 4096 {
                Some((1usize, 1u32))
            } else if rows > 16 && rows <= 32 {
                Some((2usize, 1u32))
            } else if rows > 32 && rows <= 48 {
                Some((3usize, 1u32))
            } else if rows > 48 {
                Some((4usize, rows.div_ceil(64)))
            } else {
                None
            };
            if let Some((idx, gy)) = wgmma_pick {
                if let Some(kfn) = f.glu_wgmma[idx] {
                    let (mut fu, mut x, mut wg, mut wu) = (fu_out, x, wgate, wup);
                    let (mut rows_v, mut i_v, mut k_v) = (rows, inter, hidden);
                    let mut p: [*mut c_void; 7] = [
                        &mut fu as *mut _ as *mut c_void,
                        &mut x as *mut _ as *mut c_void,
                        &mut wg as *mut _ as *mut c_void,
                        &mut wu as *mut _ as *mut c_void,
                        &mut rows_v as *mut _ as *mut c_void,
                        &mut i_v as *mut _ as *mut c_void,
                        &mut k_v as *mut _ as *mut c_void,
                    ];
                    return be.launch_kernel_grid_pdl(
                        kfn,
                        [inter.div_ceil(64), gy, 1],
                        256,
                        WGMMA_GLU_SMEM[idx],
                        &mut p,
                        Some(stream),
                        pdl,
                    );
                }
            }
        }
        if rows >= 48 {
            if let (Some(silu_fn), Some(pb)) = (f.silu_mul_pair, self.pair_buf) {
                let (w_lo, w_hi, swap_gu) = if wgate <= wup {
                    (wgate, wup, 0u32)
                } else {
                    (wup, wgate, 1u32)
                };
                if ((w_hi - w_lo) & 1) == 0 {
                    let w_stride = ((w_hi - w_lo) >> 1) as i64;
                    let c_stride = i64::from(rows) * i64::from(inter);
                    if let Some(plan) = self
                        .lt_pair_plans
                        .get(&(rows, inter, hidden, w_stride, c_stride))
                    {
                        plan.run(x, w_lo, pb.base, stream)?;
                        let (mut fu_p, mut pb_p, mut r_v, mut i_v, mut sw_v) =
                            (fu_out, pb.base, rows, inter, swap_gu);
                        let mut sp: [*mut c_void; 5] = [
                            &mut fu_p as *mut _ as *mut c_void,
                            &mut pb_p as *mut _ as *mut c_void,
                            &mut r_v as *mut _ as *mut c_void,
                            &mut i_v as *mut _ as *mut c_void,
                            &mut sw_v as *mut _ as *mut c_void,
                        ];
                        return be.launch_kernel_pdl(
                            silu_fn,
                            rows,
                            256,
                            0,
                            &mut sp,
                            Some(stream),
                            pdl,
                        );
                    }
                }
            }
        }
        let (mut fu, mut x, mut wg, mut wu) = (fu_out, x, wgate, wup);
        let (mut rows_v, mut i_v, mut k_v) = (rows, inter, hidden);
        let mut p: [*mut c_void; 7] = [
            &mut fu as *mut _ as *mut c_void,
            &mut x as *mut _ as *mut c_void,
            &mut wg as *mut _ as *mut c_void,
            &mut wu as *mut _ as *mut c_void,
            &mut rows_v as *mut _ as *mut c_void,
            &mut i_v as *mut _ as *mut c_void,
            &mut k_v as *mut _ as *mut c_void,
        ];
        let ada = ada_arm(f.ada, rows, 2 * inter, PdlProduct::Glu);
        if rows <= 2 || ada == Some(AdaArm::Small) {
            be.launch_kernel_pdl(
                f.glu_small,
                inter.div_ceil(8),
                256,
                0,
                &mut p,
                Some(stream),
                pdl,
            )
        } else if ada == Some(AdaArm::Tc) {
            be.launch_kernel_grid_pdl(
                f.glu_tc,
                [inter.div_ceil(8), 1, 1],
                128,
                tc_smem(rows, true),
                &mut p,
                Some(stream),
                pdl,
            )
        } else if rows <= 16 && inter >= 2048 && (hidden & 255) == 0 && f.glu_ws16n_m16.is_some() {
            be.launch_kernel_grid_pdl(
                f.glu_ws16n_m16.unwrap(),
                [inter.div_ceil(16), 1, 1],
                128,
                WS16N_GLU_M16_SMEM,
                &mut p,
                Some(stream),
                pdl,
            )
        } else if rows <= 16 && (hidden & 255) == 0 && f.glu_ws16.is_some() {
            be.launch_kernel_grid_pdl(
                f.glu_ws16.unwrap(),
                [inter.div_ceil(8), 1, 1],
                128,
                WS16_GLU_SMEM,
                &mut p,
                Some(stream),
                pdl,
            )
        } else if rows <= 32 && inter >= 2048 && (hidden & 255) == 0 && f.glu_ws16n_m32.is_some() {
            be.launch_kernel_grid_pdl(
                f.glu_ws16n_m32.unwrap(),
                [inter.div_ceil(16), 1, 1],
                128,
                WS16N_GLU_M32_SMEM,
                &mut p,
                Some(stream),
                pdl,
            )
        } else if rows <= 32 && (hidden & 255) == 0 && f.glu_ws32.is_some() {
            be.launch_kernel_grid_pdl(
                f.glu_ws32.unwrap(),
                [inter.div_ceil(8), 1, 1],
                128,
                WS32_GLU_SMEM,
                &mut p,
                Some(stream),
                pdl,
            )
        } else if rows <= 64 && (hidden & 255) == 0 && f.glu_ws64.is_some() {
            be.launch_kernel_grid_pdl(
                f.glu_ws64.unwrap(),
                [inter.div_ceil(8), 1, 1],
                128,
                WS64_GLU_SMEM,
                &mut p,
                Some(stream),
                pdl,
            )
        } else {
            be.launch_kernel_grid_pdl(
                f.glu_tc,
                [inter.div_ceil(8), rows.div_ceil(64), 1],
                128,
                tc_smem(rows, true),
                &mut p,
                Some(stream),
                pdl,
            )
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ada_arms_cover_their_rows() {
        let arm = |rows, cols, kind| ada_arm(true, rows, cols, kind);
        for rows in 1..=64 {
            for (cols, kind) in [
                (1024, PdlProduct::Plain),
                (2048, PdlProduct::Plain),
                (4096, PdlProduct::Qkv),
                (6144, PdlProduct::Glu),
                (12288, PdlProduct::Glu),
            ] {
                // A `_small` kernel leaves rows past its fourth unwritten.
                assert!(rows <= SMALL_ROWS || arm(rows, cols, kind) != Some(AdaArm::Small));
                assert!((3..=32).contains(&rows) || arm(rows, cols, kind).is_none());
                assert_eq!(ada_arm(false, rows, cols, kind), None);
            }
        }
        assert_eq!(arm(4, 12288, PdlProduct::Glu), Some(AdaArm::Small));
        assert_eq!(arm(5, 12288, PdlProduct::Glu), Some(AdaArm::Tc));
        assert_eq!(arm(32, 1024, PdlProduct::Plain), Some(AdaArm::Tc));
        assert_eq!(arm(32, 2048, PdlProduct::Plain), None);
    }
}
