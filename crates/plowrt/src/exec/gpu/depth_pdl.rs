//! Counter-free Hopper PDL CUDA-graph execution for speech depth / code-predictor stages
//! (`Qwen3-TTS`, `Breeze-TTS-2`, and `Fish S2 Pro`).
//!
//! Strictly honours the Packet ABI: extracts every weight pointer, scratch pointer, and geometry
//! solely through typed `packet::inst_views` overlays (`as_*()`) and `Manifest`, compacts active
//! slots (and Breeze CFG pairs) to `[0..M)`, fuses positions 0 and 1 into a single 2-token causal
//! pass across the depth layers (skipping position 0's dead final-layer O-proj/MLP), and executes
//! the entire multi-codebook depth stage as one cached Hopper PDL CUDA graph.

use std::collections::HashMap;
use std::ffi::c_void;
use std::path::Path;
use std::sync::Arc;

use packet::inst_views::DepthAttnFoldDesc;
use plow_asset::fish_depth::{Manifest, Sampler, FOLLOW, GUIDE};

use crate::asset::devblob::DevBlob;
use crate::device::cuda::lt::{Lt, Pair, Plan};
use crate::device::cuda::{CudaBackend, CudaStream, GraphExec, KernelFn, PinnedHost};
use crate::device::{Backend, DeviceMem, Module};
use crate::{Result, RuntimeError};

use super::{DevInst64, DevOp, FishRow, TENSOR_NONE16};

pub(super) const OBJECT_FILE: &str = "interp_sm90a_depth_pdl.cubin";

const BUCKETS: &[u32] = &[1, 2, 3, 4, 6, 8, 12, 16, 20, 24, 32, 40, 48, 64, 96, 128];

fn reject(msg: impl Into<String>) -> RuntimeError {
    RuntimeError::Rejected(format!("depth_pdl: {}", msg.into()))
}

#[derive(Clone, Copy)]
struct DepthLayer {
    fp8: bool,
    in_ln: u64,
    wq: u64,
    wk: u64,
    wv: u64,
    sq: u64,
    sk: u64,
    sv: u64,
    qn: u64,
    kn: u64,
    kc: u64,
    vc: u64,
    wo: u64,
    so: u64,
    post_ln: u64,
    wgate: u64,
    wup: u64,
    sg: u64,
    su: u64,
    wdown: u64,
    sd: u64,
}

enum SamplerSpec {
    Breeze {
        head_cb0: u64,
        blogits: u64,
        dlogits: u64,
        heads: Vec<u64>,
        force: u64,
        ctl: u64,
        bitmap_words: u32,
        min_frames: u32,
        bf16_logits: u32,
        cb_size: u32,
    },
    Fish {
        backbone_logits: u64,
        depth_logits: u64,
        depth_head: u64,
        top_k: u64,
        step: u64,
        ras_window: u32,
        ras_limit: u32,
    },
}

struct DepthSpec {
    hidden_c: u32,
    hidden_d: u32,
    inter: u32,
    qd: u32,
    kd: u32,
    vd: u32,
    q_heads: u32,
    kv_heads: u32,
    positions: u32,
    codebooks: u32,
    cb0_vocab: u32,
    depth_vocab: u32,
    max_hn_rows: u32,
    eps: f32,
    pair_cfg: bool,
    embed_tab: u64,
    embed_rows: u32,
    proj_w: u64,
    proj_b: u64,
    cos_tab: u64,
    sin_tab: u64,
    final_norm: u64,
    layers: Vec<DepthLayer>,
    hn: u64,
    xin: u64,
    x: u64,
    xn: u64,
    qg: u64,
    kg: u64,
    vg: u64,
    at: u64,
    og: u64,
    fu: u64,
    dg: u64,
    out_codes: u64,
    params: u64,
    seed: u64,
    history: u64,
    hrow: u64,
    sampler: SamplerSpec,
}

struct DepthFns {
    gather_rows: KernelFn,
    rms_norm: KernelFn,
    add_norm: KernelFn,
    add_norm_tc: Option<KernelFn>,
    gemv_small: KernelFn,
    gemm_ws16: Option<KernelFn>,
    gemm_ws32: Option<KernelFn>,
    gemm_ws64: Option<KernelFn>,
    gemm_ws16n_m16: Option<KernelFn>,
    gemm_ws16n_m32: Option<KernelFn>,
    gemm_ws16n_3s_m16: Option<KernelFn>,
    gemm_ws16n_3s_m32: Option<KernelFn>,
    gemm_ws8k8_m16: Option<KernelFn>,
    gemm_ws8k8_m32: Option<KernelFn>,
    gemm_ws8k8_3s_m16: Option<KernelFn>,
    gemm_ws16k8_m48: Option<KernelFn>,
    gemm_ws16n_m48: Option<KernelFn>,
    gemm_tc: KernelFn,
    qkv_small: KernelFn,
    qkv_ws16: Option<KernelFn>,
    qkv_ws32: Option<KernelFn>,
    qkv_ws64: Option<KernelFn>,
    qkv_ws16n_m16: Option<KernelFn>,
    qkv_ws16n_m32: Option<KernelFn>,
    qkv_wgmma: [Option<KernelFn>; 5],
    qkv_tc: KernelFn,
    glu_small: KernelFn,
    glu_ws16: Option<KernelFn>,
    glu_ws32: Option<KernelFn>,
    glu_ws64: Option<KernelFn>,
    glu_ws16n_m16: Option<KernelFn>,
    glu_ws16n_m32: Option<KernelFn>,
    glu_ws16n_m48: Option<KernelFn>,
    glu_wgmma: [Option<KernelFn>; 5],
    glu_tc: KernelFn,
    head_small: KernelFn,
    head_ws16: Option<KernelFn>,
    head_ws32: Option<KernelFn>,
    head_ws64: Option<KernelFn>,
    head_ws16n_m16: Option<KernelFn>,
    head_ws16n_m32: Option<KernelFn>,
    head_ws16n_m48: Option<KernelFn>,
    head_tc: KernelFn,
    attn_pos01: KernelFn,
    attn_step: KernelFn,
    attn_step_tc: Option<KernelFn>,
    sample_breeze: KernelFn,
    sample_breeze_tc: Option<KernelFn>,
    sample_breeze_proj: Option<KernelFn>,
    sample_breeze_proj_tc: Option<KernelFn>,
    sample_fish: Option<KernelFn>,
    silu_mul_pair: Option<KernelFn>,
    gemv_fp8_small: Option<KernelFn>,
    gemm_fp8_ws16n_m16: Option<KernelFn>,
    gemm_fp8_ws16n_m32: Option<KernelFn>,
    gemm_fp8_ws16n_m48: Option<KernelFn>,
    gemm_fp8_ws16n_m64: Option<KernelFn>,
    gemm_fp8_ws8k8_m16: Option<KernelFn>,
    gemm_fp8_ws8k8_m32: Option<KernelFn>,
    qkv_fp8_small: Option<KernelFn>,
    qkv_fp8_ws16n_m16: Option<KernelFn>,
    qkv_fp8_ws16n_m32: Option<KernelFn>,
    qkv_fp8_ws16n_m48: Option<KernelFn>,
    qkv_fp8_ws16n_m64: Option<KernelFn>,
    glu_fp8_small: Option<KernelFn>,
    glu_fp8_ws16n_m16: Option<KernelFn>,
    glu_fp8_ws16n_m32: Option<KernelFn>,
    glu_fp8_ws16n_m48: Option<KernelFn>,
    glu_fp8_ws16n_m64: Option<KernelFn>,
    rms_norm_q8: Option<KernelFn>,
    add_norm_q8: Option<KernelFn>,
    quant_row_fp8: Option<KernelFn>,
    gemm_e4m3_4w16: [Option<KernelFn>; 4],
    gemm_e4m3_8w8: [Option<KernelFn>; 3],
    gemm_e4m3_8w16: [Option<KernelFn>; 2],
    qkv_e4m3_4w16: [Option<KernelFn>; 4],
    glu_e4m3_4w16: [Option<KernelFn>; 4],
}

pub(super) struct DepthPdl {
    be: Arc<CudaBackend>,
    _module: Module,
    fns: DepthFns,
    spec: DepthSpec,
    max_rows: usize,
    /// Contiguous staging buffer `[seed(8m) | params(16m) | ctl/topk+step(8m) | hrow(4m) | owners(4m)]`.
    meta_dev: DeviceMem,
    meta_host: Arc<PinnedHost>,
    lt: Option<Arc<Lt>>,
    /// Scratch for `Lt::pair_plan` outputs `[2, max_rows, inter]` + timing input `[max_rows, max_k]`.
    pair_buf: Option<DeviceMem>,
    lt_plans: HashMap<(u32, u32, u32), Arc<Plan>>,
    lt_pair_plans: HashMap<(u32, u32, u32, i64, i64), Arc<Plan>>,
    graphs: HashMap<u32, GraphExec>,
    /// Contiguous scratch `[x8(max_rows * max_k) | xsc(max_rows * 4)]` for hardware FP8 MMA.
    e4m3_buf: Option<DeviceMem>,
    e4m3_sc_off: u64,
    /// Pre-projected static codebook table `[total_rows, hidden_d]` (when `proj_w != 0`).
    proj_cb_dev: Option<DeviceMem>,
    /// Pre-RMSNormed static codebook table `[total_rows, hidden_d]` for layer-0 `in_ln`.
    proj_cb_norm_dev: Option<DeviceMem>,
    pdl: bool,
}

impl DepthPdl {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_load(
        be: &Arc<CudaBackend>,
        devp: &[DeviceMem],
        blob: &DevBlob,
        manifest: &Manifest,
        insts: &[DevInst64],
        max_rows: usize,
        assets: &Path,
        lt: Option<Arc<Lt>>,
    ) -> Result<Option<Self>> {
        if !crate::config::RuntimeConfig::get().nv.depth_pdl {
            return Ok(None);
        }
        if !matches!(manifest.sampler, Sampler::Breeze | Sampler::Fish) {
            return Ok(None);
        }
        let path = assets.join(OBJECT_FILE);
        if !path.is_file() {
            return Ok(None);
        }
        let Some(spec) = parse_spec(devp, blob, manifest, insts, max_rows) else {
            return Ok(None);
        };
        let bytes =
            std::fs::read(&path).map_err(|e| reject(format!("read {}: {e}", path.display())))?;
        let module = be.module_load(&bytes)?;
        let abi = be.module_global_u32(&module, "plow_depth_pdl_abi")?;
        if abi != Some(1) {
            return Ok(None);
        }
        let pdl = be
            .module_global_u32(&module, "plow_pdl_wait_1")?
            .is_some_and(|v| v != 0);
        let f = |name: &str| be.get_function(&module, name);
        let sample_fish = f("plow_depth_sample_fish_embed").ok();
        if matches!(spec.sampler, SamplerSpec::Fish { .. }) && sample_fish.is_none() {
            return Ok(None);
        }
        let has_tc_carve = f("plow_depth_add_norm_tc").is_ok();
        let opt_smem = |name: &str, max_smem: u32| -> Result<Option<KernelFn>> {
            let k = f(name).ok();
            if let Some(k) = k {
                if max_smem > 49152 {
                    be.set_max_dynamic_smem(k, max_smem)?;
                }
                if has_tc_carve {
                    let _ = be.set_preferred_smem_carveout(k, 50);
                }
            }
            Ok(k)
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
        let fns = DepthFns {
            gather_rows: f("plow_depth_gather_rows")?,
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
            head_small: f("plow_depth_head_small")?,
            head_ws16: opt_carve("plow_depth_head_ws16"),
            head_ws32: opt_carve("plow_depth_head_ws32"),
            head_ws64: opt_smem("plow_depth_head_ws64", 98304)?,
            head_ws16n_m16: opt_carve("plow_depth_head_ws16n_m16"),
            head_ws16n_m32: opt_smem("plow_depth_head_ws16n_m32", 65536)?,
            head_ws16n_m48: opt_smem("plow_depth_head_ws16n_m48", 81920)?,
            head_tc: f("plow_depth_head_tc")?,
            attn_pos01: f("plow_depth_attn_pos01")?,
            attn_step: f("plow_depth_attn_step")?,
            attn_step_tc: opt_carve("plow_depth_attn_step_tc"),
            sample_breeze: f("plow_depth_sample_embed")?,
            sample_breeze_tc: opt_carve("plow_depth_sample_embed_tc"),
            sample_breeze_proj: f("plow_depth_sample_embed_proj").ok(),
            sample_breeze_proj_tc: opt_carve("plow_depth_sample_embed_proj_tc"),
            sample_fish,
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
        let has_fp8 = spec.layers.iter().any(|l| l.fp8);
        if has_fp8
            && (fns.gemv_fp8_small.is_none()
                || fns.gemm_fp8_ws16n_m16.is_none()
                || fns.gemm_fp8_ws16n_m32.is_none()
                || fns.gemm_fp8_ws16n_m48.is_none()
                || fns.gemm_fp8_ws16n_m64.is_none()
                || fns.qkv_fp8_small.is_none()
                || fns.qkv_fp8_ws16n_m16.is_none()
                || fns.qkv_fp8_ws16n_m32.is_none()
                || fns.qkv_fp8_ws16n_m48.is_none()
                || fns.qkv_fp8_ws16n_m64.is_none()
                || fns.glu_fp8_small.is_none()
                || fns.glu_fp8_ws16n_m16.is_none()
                || fns.glu_fp8_ws16n_m32.is_none()
                || fns.glu_fp8_ws16n_m48.is_none()
                || fns.glu_fp8_ws16n_m64.is_none())
        {
            return Ok(None);
        }
        let lt = if has_fp8 { None } else { lt };
        let meta_bytes = max_rows * 40;
        let meta_dev = be.alloc(0, meta_bytes as u64)?;
        let meta_host = Arc::new(be.host_alloc_pinned(meta_bytes)?);
        let pair_buf = if lt.is_some() {
            let max_pair_out = (max_rows as u64) * u64::from(spec.inter.max(spec.kd)) * 4;
            let max_pair_in = (max_rows as u64) * u64::from(spec.hidden_c.max(spec.hidden_d)) * 2;
            Some(be.alloc(0, max_pair_out + max_pair_in)?)
        } else {
            None
        };
        let can_e4m3 = crate::config::RuntimeConfig::get().nv.depth_fp8_tc
            && has_fp8
            && spec.layers.iter().all(|l| l.fp8)
            && (spec.hidden_d & 511) == 0
            && (spec.inter & 511) == 0
            && (spec.qd & 511) == 0
            && fns.rms_norm_q8.is_some()
            && fns.add_norm_q8.is_some()
            && fns.quant_row_fp8.is_some()
            && fns.gemm_e4m3_4w16.iter().all(Option::is_some)
            && fns.qkv_e4m3_4w16.iter().all(Option::is_some)
            && fns.glu_e4m3_4w16.iter().all(Option::is_some);
        let max_k = u64::from(spec.hidden_d.max(spec.inter).max(spec.qd));
        let e4m3_sc_off = (((max_rows as u64) * max_k) + 255) & !255;
        let e4m3_buf = if can_e4m3 {
            Some(be.alloc(0, e4m3_sc_off + (max_rows as u64) * 4)?)
        } else {
            None
        };
        tracing::info!(
            sampler = ?manifest.sampler,
            layers = spec.layers.len(),
            positions = spec.positions,
            hidden_d = spec.hidden_d,
            inter = spec.inter,
            fp8 = has_fp8,
            e4m3_tc = e4m3_buf.is_some(),
            pdl,
            lt = lt.is_some(),
            "depth PDL CUDA-graph route ready"
        );
        let mut route = Self {
            be: Arc::clone(be),
            _module: module,
            fns,
            spec,
            max_rows,
            meta_dev,
            meta_host,
            lt,
            pair_buf,
            lt_plans: HashMap::new(),
            lt_pair_plans: HashMap::new(),
            graphs: HashMap::new(),
            e4m3_buf,
            e4m3_sc_off,
            proj_cb_dev: None,
            proj_cb_norm_dev: None,
            pdl,
        };
        {
            let warm_stream = be.stream_create()?;
            // Precompute projected and layer-0-normed static codebook tables once at load time
            // to eliminate per-position projector and RMSNorm launches across positions 1..P.
            if let SamplerSpec::Breeze { cb_size, .. } = &route.spec.sampler {
                let s = &route.spec;
                let total_rows = ((s.positions - 1) * *cb_size)
                    .max(s.cb0_vocab)
                    .max((s.positions - 2) * *cb_size + s.depth_vocab);
                let has_proj = s.proj_w != 0;
                let proj_ok =
                    !has_proj || ((s.hidden_c & 255) == 0 && route.fns.gemm_ws16n_m32.is_some());
                if total_rows > 0 && s.embed_rows >= total_rows && (s.hidden_d & 7) == 0 && proj_ok
                {
                    let bytes = u64::from(total_rows) * u64::from(s.hidden_d) * 2;
                    let cb_src = if has_proj {
                        let proj_buf = be.alloc(0, bytes)?;
                        let (mut out, mut x, mut w, mut bias, mut m_v, mut n_v, mut k_v) = (
                            proj_buf.base,
                            s.embed_tab,
                            s.proj_w,
                            s.proj_b,
                            total_rows,
                            s.hidden_d,
                            s.hidden_c,
                        );
                        let mut p: [*mut c_void; 7] = [
                            &mut out as *mut _ as *mut c_void,
                            &mut x as *mut _ as *mut c_void,
                            &mut w as *mut _ as *mut c_void,
                            &mut bias as *mut _ as *mut c_void,
                            &mut m_v as *mut _ as *mut c_void,
                            &mut n_v as *mut _ as *mut c_void,
                            &mut k_v as *mut _ as *mut c_void,
                        ];
                        be.launch_kernel_grid_pdl(
                            route.fns.gemm_ws16n_m32.unwrap(),
                            [s.hidden_d.div_ceil(16), total_rows.div_ceil(32), 1],
                            128,
                            55296,
                            &mut p,
                            Some(&warm_stream),
                            false,
                        )?;
                        let base = proj_buf.base;
                        route.proj_cb_dev = Some(proj_buf);
                        base
                    } else {
                        s.embed_tab
                    };
                    if route.e4m3_buf.is_none() && route.fns.sample_breeze_proj.is_some() {
                        let norm_buf = be.alloc(0, bytes)?;
                        let (mut out, mut x, mut g, mut m_v, mut h_v, mut eps_v) = (
                            norm_buf.base,
                            cb_src,
                            s.layers[0].in_ln,
                            total_rows,
                            s.hidden_d,
                            s.eps,
                        );
                        let mut p: [*mut c_void; 6] = [
                            &mut out as *mut _ as *mut c_void,
                            &mut x as *mut _ as *mut c_void,
                            &mut g as *mut _ as *mut c_void,
                            &mut m_v as *mut _ as *mut c_void,
                            &mut h_v as *mut _ as *mut c_void,
                            &mut eps_v as *mut _ as *mut c_void,
                        ];
                        be.launch_kernel_pdl(
                            route.fns.rms_norm,
                            total_rows,
                            128,
                            0,
                            &mut p,
                            Some(&warm_stream),
                            false,
                        )?;
                        route.proj_cb_norm_dev = Some(norm_buf);
                    }
                    be.stream_synchronize(&warm_stream)?;
                }
            }
            if route.lt.is_some() {
                for &m in &[24u32, 32, 48, 64] {
                    if (m as usize) * 2 <= route.max_rows {
                        route.prepare_lt_plans(&warm_stream, m)?;
                    }
                }
            }
            // Pre-capture all active serving buckets at load time so burst arrivals never
            // stall mid-serve on CUDA graph capture/instantiation.
            for &m in BUCKETS {
                if (m as usize) * 2 <= route.max_rows && m <= 64 {
                    let g = route.capture_graph(&warm_stream, m)?;
                    route.graphs.insert(m, g);
                }
            }
        }
        Ok(Some(route))
    }

    pub(super) fn quarantine(&self) {
        std::mem::forget(self.meta_host.clone());
    }

    pub(super) fn supports(&self, rows: &[FishRow]) -> bool {
        if rows.is_empty() {
            return false;
        }
        if rows.iter().any(|r| r.cfg.is_some()) && !self.spec.pair_cfg {
            return false;
        }
        let m: u32 = rows.iter().map(|r| 1u32 + u32::from(r.cfg.is_some())).sum();
        Self::bucket(m).is_some_and(|mb| (mb as usize) * 2 <= self.max_rows)
    }

    fn bucket(m: u32) -> Option<u32> {
        BUCKETS.iter().copied().find(|&b| b >= m)
    }

    /// Stage compacted row controls + owners and launch the cached Hopper PDL CUDA graph.
    /// Returns `(slot_width, bucket_rows)`.
    pub(super) fn launch(
        &mut self,
        stream: &CudaStream,
        rows: &[FishRow],
    ) -> Result<(usize, usize)> {
        let k_active: u32 = rows.iter().map(|r| 1u32 + u32::from(r.cfg.is_some())).sum();
        let m = Self::bucket(k_active).ok_or_else(|| reject("batch exceeds buckets"))?;
        let n = m as usize;
        let width = rows
            .iter()
            .map(|r| r.slot + 1 + usize::from(r.cfg.is_some()))
            .max()
            .unwrap_or(0);
        let is_breeze = matches!(self.spec.sampler, SamplerSpec::Breeze { .. });
        {
            let s = Arc::get_mut(&mut self.meta_host)
                .map(PinnedHost::as_mut_slice)
                .ok_or_else(|| reject("meta staging transfer did not retire"))?;
            let (seeds_b, rest) = s.split_at_mut(n * 8);
            let (params_b, rest) = rest.split_at_mut(n * 16);
            let (ctl_b, rest) = rest.split_at_mut(n * 8);
            let (hrow_b, rest) = rest.split_at_mut(n * 4);
            let owners_b = &mut rest[..n * 4];
            let seeds: &mut [u64] = bytemuck::cast_slice_mut(seeds_b);
            let params: &mut [f32] = bytemuck::cast_slice_mut(params_b);
            let ctl_w: &mut [u32] = bytemuck::cast_slice_mut(ctl_b);
            let hrows: &mut [u32] = bytemuck::cast_slice_mut(hrow_b);
            let owners: &mut [u32] = bytemuck::cast_slice_mut(owners_b);
            seeds.fill(0);
            params.fill(1.0);
            ctl_w.fill(0);
            hrows.fill(0);
            owners.fill(0);
            let mut r = 0usize;
            for row in rows {
                if is_breeze {
                    params[r * 4..r * 4 + 4].copy_from_slice(&[
                        row.temperature,
                        row.top_p,
                        row.repetition_penalty,
                        1.0,
                    ]);
                    ctl_w[2 * r] = row.top_k;
                    ctl_w[2 * r + 1] = row.step;
                    hrows[r] = row.hidden_row;
                    seeds[r] = row.seed;
                    owners[r] = row.slot as u32;
                    if let Some((cs, uncond_hrow)) = row.cfg {
                        params[r * 4 + 3] = cs;
                        ctl_w[2 * r] |= GUIDE;
                        params.copy_within(r * 4..r * 4 + 4, (r + 1) * 4);
                        ctl_w[2 * (r + 1)] = row.top_k | FOLLOW;
                        ctl_w[2 * (r + 1) + 1] = row.step;
                        hrows[r + 1] = uncond_hrow;
                        seeds[r + 1] = row.seed;
                        owners[r + 1] = (row.slot + 1) as u32;
                        r += 2;
                    } else {
                        r += 1;
                    }
                } else {
                    params[r * 4..r * 4 + 4].copy_from_slice(&[
                        row.temperature,
                        row.top_p,
                        row.ras_temperature,
                        row.ras_top_p,
                    ]);
                    ctl_w[r] = row.top_k;
                    ctl_w[n + r] = row.step;
                    hrows[r] = row.hidden_row;
                    seeds[r] = row.seed;
                    owners[r] = row.slot as u32;
                    r += 1;
                }
            }
        }
        let bytes = &self.meta_host.as_slice()[..n * 40];
        // SAFETY: meta_host is rewritten only after this step's stream_synchronize.
        unsafe {
            self.be
                .memcpy_htod_async(self.meta_dev.base, bytes, stream)?;
        }
        if !self.graphs.contains_key(&m) {
            self.prepare_lt_plans(stream, m)?;
            let graph = self.capture_graph(stream, m)?;
            self.graphs.insert(m, graph);
        }
        let graph = self.graphs.get(&m).expect("graph just cached");
        self.be.graph_launch(graph, stream)?;
        Ok((width, n))
    }

    fn prepare_lt_plans(&mut self, stream: &CudaStream, m: u32) -> Result<()> {
        let Some(lt) = self.lt.clone() else {
            return Ok(());
        };
        let m2 = m * 2;
        if m2 < 48 {
            return Ok(());
        }
        // Drain in-flight work before load-time timing uses the shared cuBLASLt workspace.
        self.be.stream_synchronize(stream)?;
        let s = &self.spec;
        let hidden_c = s.hidden_c;
        let hidden_d = s.hidden_d;
        let inter = s.inter;
        let qd = s.qd;
        let kd = s.kd;
        let vd = s.vd;
        let pair_out = self.pair_buf.as_ref().map(|b| b.base).unwrap_or(0);
        let pair_in = pair_out + (self.max_rows as u64) * u64::from(inter.max(kd)) * 4;
        let wgmma_qkv_ok = (qd & 63) == 0
            && (kd & 63) == 0
            && (vd & 63) == 0
            && (hidden_d & 127) == 0
            && self.fns.qkv_wgmma[3].is_some()
            && self.fns.qkv_wgmma[4].is_some();
        let wgmma_glu_ok = (inter & 63) == 0
            && (hidden_d & 127) == 0
            && self.fns.glu_wgmma[3].is_some()
            && self.fns.glu_wgmma[4].is_some();
        for rows in [m, m2] {
            if rows < 48 {
                continue;
            }
            let mut ensure_plain = |n: u32, k: u32, w: u64| -> Result<()> {
                if !self.lt_plans.contains_key(&(rows, n, k)) {
                    if let Ok(plan) = lt.plan(rows, n, k, w, None, &[rows], &[n]) {
                        self.lt_plans.insert((rows, n, k), plan);
                    }
                }
                Ok(())
            };
            if s.proj_w != 0 && s.proj_b == 0 {
                ensure_plain(hidden_d, hidden_c, s.proj_w)?;
            }
            if let Some(l0) = s.layers.first() {
                ensure_plain(hidden_d, qd, l0.wo)?;
                ensure_plain(hidden_d, inter, l0.wdown)?;
                if !wgmma_qkv_ok {
                    ensure_plain(qd, hidden_d, l0.wq)?;
                    ensure_plain(kd, hidden_d, l0.wk)?;
                    if vd != kd {
                        ensure_plain(vd, hidden_d, l0.wv)?;
                    }
                }
            }
            if !wgmma_glu_ok && self.fns.silu_mul_pair.is_some() && pair_out != 0 {
                let c_stride = i64::from(rows) * i64::from(inter);
                let mut template: Option<Arc<Plan>> = None;
                for l in &s.layers {
                    let (w_lo, w_hi) = if l.wgate <= l.wup {
                        (l.wgate, l.wup)
                    } else {
                        (l.wup, l.wgate)
                    };
                    if ((w_hi - w_lo) & 1) != 0 {
                        continue;
                    }
                    let w_stride = ((w_hi - w_lo) >> 1) as i64;
                    let key = (rows, inter, hidden_d, w_stride, c_stride);
                    if let Some(existing) = self.lt_pair_plans.get(&key) {
                        if template.is_none() {
                            template = Some(Arc::clone(existing));
                        }
                        continue;
                    }
                    let pair = Pair {
                        w_stride,
                        c_stride,
                        input: pair_in,
                        output: pair_out,
                        cold: true,
                    };
                    if let Ok(plan) = lt.pair_plan(
                        rows,
                        inter,
                        hidden_d,
                        w_lo,
                        pair,
                        template.as_deref(),
                        &[rows],
                    ) {
                        if template.is_none() {
                            template = Some(Arc::clone(&plan));
                        }
                        self.lt_pair_plans.insert(key, plan);
                    }
                }
            }
            if !wgmma_qkv_ok && kd == vd && ((s.kg.abs_diff(s.vg)) & 1) == 0 {
                let c_stride = (s.kg.abs_diff(s.vg) >> 1) as i64;
                let c_lo = s.kg.min(s.vg);
                let mut template: Option<Arc<Plan>> = None;
                for l in &s.layers {
                    if (l.wk <= l.wv) != (s.kg <= s.vg) || ((l.wk.abs_diff(l.wv)) & 1) != 0 {
                        continue;
                    }
                    let w_lo = l.wk.min(l.wv);
                    let w_stride = (l.wk.abs_diff(l.wv) >> 1) as i64;
                    let key = (rows, kd, hidden_d, w_stride, c_stride);
                    if let Some(existing) = self.lt_pair_plans.get(&key) {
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
                    if let Ok(plan) =
                        lt.pair_plan(rows, kd, hidden_d, w_lo, pair, template.as_deref(), &[rows])
                    {
                        if template.is_none() {
                            template = Some(Arc::clone(&plan));
                        }
                        self.lt_pair_plans.insert(key, plan);
                    }
                }
            }
        }
        Ok(())
    }

    fn capture_graph(&self, stream: &CudaStream, m: u32) -> Result<GraphExec> {
        let be = &self.be;
        let f = &self.fns;
        let s = &self.spec;
        let pdl = self.pdl;
        let mu = u64::from(m);
        let seed_ptr = self.meta_dev.base;
        let params_ptr = seed_ptr + mu * 8;
        let ctl_ptr = params_ptr + mu * 16;
        let step_ptr = ctl_ptr + mu * 4;
        let hrow_ptr = ctl_ptr + mu * 8;
        let owners = hrow_ptr + mu * 4;
        let hidden_c = s.hidden_c;
        let hidden_d = s.hidden_d;
        let inter = s.inter;
        let qd = s.qd;
        let kd = s.kd;
        let vd = s.vd;
        let q_heads = s.q_heads;
        let kv_heads = s.kv_heads;
        let positions = s.positions;
        let eps = s.eps;
        let m2 = m * 2;
        let xin_pos1 = s.xin + u64::from(m) * u64::from(hidden_c) * 2;
        let x_pos1 = s.x + u64::from(m) * u64::from(hidden_d) * 2;
        let xn_pos1 = s.xn + u64::from(m) * u64::from(hidden_d) * 2;
        let n_layers = s.layers.len();

        let tc_smem = |rows: u32, is_glu: bool| -> u32 {
            let bm = rows.min(64).div_ceil(16) * 16;
            let sb = if is_glu { 13056u32 } else { 8704u32 };
            sb + bm * 544
        };
        const WS16_SMEM: u32 = 27648;
        const WS32_SMEM: u32 = 46080;
        const WS64_SMEM: u32 = 82944;
        const WS16N_M16_SMEM: u32 = 36864;
        const WS16N_M32_SMEM: u32 = 55296;
        const WS16N_M48_SMEM: u32 = 73728;
        const WS16N_3S_M16_SMEM: u32 = 55296;
        const WS16N_3S_M32_SMEM: u32 = 82944;
        const WS8K8_M16_SMEM: u32 = 55296;
        const WS8K8_M32_SMEM: u32 = 92160;
        const WS8K8_3S_M16_SMEM: u32 = 82944;
        const WS16K8_M48_SMEM: u32 = 147456;
        const WS16_GLU_SMEM: u32 = 36864;
        const WS32_GLU_SMEM: u32 = 55296;
        const WS64_GLU_SMEM: u32 = 92160;
        const WS16N_GLU_M16_SMEM: u32 = 55296;
        const WS16N_GLU_M32_SMEM: u32 = 73728;
        const WS16N_GLU_M48_SMEM: u32 = 92160;
        const WGMMA_QKV_SMEM: [u32; 5] = [56320, 62464, 74752, 87040, 66560];
        const WGMMA_GLU_SMEM: [u32; 5] = [105472, 111616, 123904, 91136, 99328];

        let has_e4m3 = self.e4m3_buf.is_some();
        let (q8_ptr, q8_sc_ptr) = self
            .e4m3_buf
            .as_ref()
            .map_or((0u64, 0u64), |b| (b.base, b.base + self.e4m3_sc_off));

        let launch_quant_row = |x_in: u64, rows: u32, k: u32| {
            let (mut o8, mut sc, mut x_p, mut r_v, mut k_v) = (q8_ptr, q8_sc_ptr, x_in, rows, k);
            let mut p: [*mut c_void; 5] = [
                &mut o8 as *mut _ as *mut c_void,
                &mut sc as *mut _ as *mut c_void,
                &mut x_p as *mut _ as *mut c_void,
                &mut r_v as *mut _ as *mut c_void,
                &mut k_v as *mut _ as *mut c_void,
            ];
            be.launch_kernel_pdl(
                f.quant_row_fp8.unwrap(),
                rows,
                256,
                0,
                &mut p,
                Some(stream),
                pdl,
            )
        };

        let launch_gemv =
            |out: u64, x: u64, w: u64, scale: u64, bias: u64, rows: u32, n: u32, k: u32| {
                // Skip extra quant_row_fp8 launch on small Depth O/Down at rows <= 16 where ws8k8 W8A16 wins.
                if scale != 0 && has_e4m3 && (rows > 16 || (rows >= 3 && k >= 4096)) {
                    launch_quant_row(x, rows, k)?;
                    let (
                        mut out,
                        mut x8,
                        mut xsc,
                        mut w,
                        mut wsc,
                        mut bias,
                        mut rows_v,
                        mut n_v,
                        mut k_v,
                    ) = (out, q8_ptr, q8_sc_ptr, w, scale, bias, rows, n, k);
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
                    if rows <= 16 && use_8w && f.gemm_e4m3_8w8[0].is_some() {
                        return be.launch_kernel_grid_pdl(
                            f.gemm_e4m3_8w8[0].unwrap(),
                            [n.div_ceil(8), 1, 1],
                            256,
                            55296,
                            &mut p,
                            Some(stream),
                            pdl,
                        );
                    } else if rows <= 32 && use_8w && f.gemm_e4m3_8w8[1].is_some() {
                        return be.launch_kernel_grid_pdl(
                            f.gemm_e4m3_8w8[1].unwrap(),
                            [n.div_ceil(8), 1, 1],
                            256,
                            92160,
                            &mut p,
                            Some(stream),
                            pdl,
                        );
                    } else if rows <= 48 && use_8w && n <= 1024 && f.gemm_e4m3_8w8[2].is_some() {
                        return be.launch_kernel_grid_pdl(
                            f.gemm_e4m3_8w8[2].unwrap(),
                            [n.div_ceil(8), 1, 1],
                            256,
                            129024,
                            &mut p,
                            Some(stream),
                            pdl,
                        );
                    } else if rows <= 48 && use_8w && f.gemm_e4m3_8w16[0].is_some() {
                        return be.launch_kernel_grid_pdl(
                            f.gemm_e4m3_8w16[0].unwrap(),
                            [n.div_ceil(16), 1, 1],
                            256,
                            147456,
                            &mut p,
                            Some(stream),
                            pdl,
                        );
                    } else if rows > 48 && use_8w && f.gemm_e4m3_8w16[1].is_some() {
                        return be.launch_kernel_grid_pdl(
                            f.gemm_e4m3_8w16[1].unwrap(),
                            [n.div_ceil(16), rows.div_ceil(64), 1],
                            256,
                            184320,
                            &mut p,
                            Some(stream),
                            pdl,
                        );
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
                        return be.launch_kernel_grid_pdl(
                            f.gemm_e4m3_4w16[idx].unwrap(),
                            [n.div_ceil(16), gy, 1],
                            128,
                            smem,
                            &mut p,
                            Some(stream),
                            pdl,
                        );
                    }
                }
                if scale != 0 {
                    const FP8_WS16N_M16: u32 = 28672;
                    const FP8_WS16N_M32: u32 = 47104;
                    const FP8_WS16N_M48: u32 = 65536;
                    const FP8_WS16N_M64: u32 = 83968;
                    const FP8_WS8K8_M16: u32 = 47104;
                    const FP8_WS8K8_M32: u32 = 83968;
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
                    } else if rows <= 16
                        && n <= 1024
                        && (k & 511) == 0
                        && f.gemm_fp8_ws8k8_m16.is_some()
                    {
                        be.launch_kernel_grid_pdl(
                            f.gemm_fp8_ws8k8_m16.unwrap(),
                            [n.div_ceil(8), 1, 1],
                            256,
                            FP8_WS8K8_M16,
                            &mut p,
                            Some(stream),
                            pdl,
                        )
                    } else if rows <= 16 {
                        be.launch_kernel_grid_pdl(
                            f.gemm_fp8_ws16n_m16.unwrap(),
                            [n.div_ceil(16), 1, 1],
                            128,
                            FP8_WS16N_M16,
                            &mut p,
                            Some(stream),
                            pdl,
                        )
                    } else if rows <= 32
                        && n <= 1024
                        && (k & 511) == 0
                        && f.gemm_fp8_ws8k8_m32.is_some()
                    {
                        be.launch_kernel_grid_pdl(
                            f.gemm_fp8_ws8k8_m32.unwrap(),
                            [n.div_ceil(8), 1, 1],
                            256,
                            FP8_WS8K8_M32,
                            &mut p,
                            Some(stream),
                            pdl,
                        )
                    } else if rows <= 32 {
                        be.launch_kernel_grid_pdl(
                            f.gemm_fp8_ws16n_m32.unwrap(),
                            [n.div_ceil(16), 1, 1],
                            128,
                            FP8_WS16N_M32,
                            &mut p,
                            Some(stream),
                            pdl,
                        )
                    } else if rows <= 48 {
                        be.launch_kernel_grid_pdl(
                            f.gemm_fp8_ws16n_m48.unwrap(),
                            [n.div_ceil(16), 1, 1],
                            128,
                            FP8_WS16N_M48,
                            &mut p,
                            Some(stream),
                            pdl,
                        )
                    } else {
                        be.launch_kernel_grid_pdl(
                            f.gemm_fp8_ws16n_m64.unwrap(),
                            [n.div_ceil(16), rows.div_ceil(64), 1],
                            128,
                            FP8_WS16N_M64,
                            &mut p,
                            Some(stream),
                            pdl,
                        )
                    };
                }
                if bias == 0 && rows > 48 {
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
                if rows <= 2 {
                    let grid = if n <= 1024 {
                        n.div_ceil(4)
                    } else {
                        n.div_ceil(8)
                    };
                    be.launch_kernel_pdl(f.gemv_small, grid, 256, 0, &mut p, Some(stream), pdl)
                } else if rows <= 16 && n <= 1024 && (k & 511) == 0 && f.gemm_ws8k8_3s_m16.is_some()
                {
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
                } else if rows <= 16 && n >= 2048 && (k & 255) == 0 && f.gemm_ws16n_3s_m16.is_some()
                {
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
                } else if rows <= 32 && n >= 1024 && (k & 255) == 0 && f.gemm_ws16n_3s_m32.is_some()
                {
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
            };

        let launch_qkv = |x: u64, l: &DepthLayer, rows: u32| {
            if l.fp8 && has_e4m3 && rows >= 3 {
                let (mut qg, mut kg, mut vg, mut x8, mut xsc, mut wq, mut wk, mut wv) =
                    (s.qg, s.kg, s.vg, q8_ptr, q8_sc_ptr, l.wq, l.wk, l.wv);
                let (mut sq, mut sk, mut sv) = (l.sq, l.sk, l.sv);
                let (mut rows_v, mut qd_v, mut kd_v, mut vd_v, mut k_v) =
                    (rows, qd, kd, vd, hidden_d);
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
                let ntot = qd + kd + vd;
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
            if l.fp8 {
                const FP8_WS16N_M16: u32 = 28672;
                const FP8_WS16N_M32: u32 = 47104;
                const FP8_WS16N_M48: u32 = 65536;
                const FP8_WS16N_M64: u32 = 83968;
                let (mut qg, mut kg, mut vg, mut x, mut wq, mut wk, mut wv) =
                    (s.qg, s.kg, s.vg, x, l.wq, l.wk, l.wv);
                let (mut sq, mut sk, mut sv) = (l.sq, l.sk, l.sv);
                let (mut rows_v, mut qd_v, mut kd_v, mut vd_v, mut k_v) =
                    (rows, qd, kd, vd, hidden_d);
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
                let ntot = qd + kd + vd;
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
                        FP8_WS16N_M16,
                        &mut p,
                        Some(stream),
                        pdl,
                    )
                } else if rows <= 32 {
                    be.launch_kernel_grid_pdl(
                        f.qkv_fp8_ws16n_m32.unwrap(),
                        [ntot.div_ceil(16), 1, 1],
                        128,
                        FP8_WS16N_M32,
                        &mut p,
                        Some(stream),
                        pdl,
                    )
                } else if rows <= 48 {
                    be.launch_kernel_grid_pdl(
                        f.qkv_fp8_ws16n_m48.unwrap(),
                        [ntot.div_ceil(16), 1, 1],
                        128,
                        FP8_WS16N_M48,
                        &mut p,
                        Some(stream),
                        pdl,
                    )
                } else {
                    be.launch_kernel_grid_pdl(
                        f.qkv_fp8_ws16n_m64.unwrap(),
                        [ntot.div_ceil(16), rows.div_ceil(64), 1],
                        128,
                        FP8_WS16N_M64,
                        &mut p,
                        Some(stream),
                        pdl,
                    )
                };
            }
            if rows >= 17
                && (qd & 63) == 0
                && (kd & 63) == 0
                && (vd & 63) == 0
                && (hidden_d & 127) == 0
            {
                let (idx, gy) = if rows <= 32 {
                    (2usize, 1u32)
                } else if rows <= 48 {
                    (3usize, 1u32)
                } else {
                    (4usize, rows.div_ceil(64))
                };
                if let Some(kfn) = f.qkv_wgmma[idx] {
                    let (mut qg, mut kg, mut vg, mut x, mut wq, mut wk, mut wv) =
                        (s.qg, s.kg, s.vg, x, l.wq, l.wk, l.wv);
                    let (mut rows_v, mut qd_v, mut kd_v, mut vd_v, mut k_v) =
                        (rows, qd, kd, vd, hidden_d);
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
                    let ntot = qd + kd + vd;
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
                if let Some(pq) = self.lt_plans.get(&(rows, qd, hidden_d)) {
                    let kv_pair = (kd == vd
                        && (l.wk <= l.wv) == (s.kg <= s.vg)
                        && ((l.wk.abs_diff(l.wv)) & 1) == 0
                        && ((s.kg.abs_diff(s.vg)) & 1) == 0)
                        .then(|| {
                            let w_stride = (l.wk.abs_diff(l.wv) >> 1) as i64;
                            let c_stride = (s.kg.abs_diff(s.vg) >> 1) as i64;
                            self.lt_pair_plans
                                .get(&(rows, kd, hidden_d, w_stride, c_stride))
                        })
                        .flatten();
                    if let Some(pkv) = kv_pair {
                        pq.run(x, l.wq, s.qg, stream)?;
                        return pkv.run(x, l.wk.min(l.wv), s.kg.min(s.vg), stream);
                    }
                    if let (Some(pk), Some(pv)) = (
                        self.lt_plans.get(&(rows, kd, hidden_d)),
                        self.lt_plans.get(&(rows, vd, hidden_d)),
                    ) {
                        pq.run(x, l.wq, s.qg, stream)?;
                        pk.run(x, l.wk, s.kg, stream)?;
                        return pv.run(x, l.wv, s.vg, stream);
                    }
                }
            }
            let (mut qg, mut kg, mut vg, mut x, mut wq, mut wk, mut wv) =
                (s.qg, s.kg, s.vg, x, l.wq, l.wk, l.wv);
            let (mut rows_v, mut qd_v, mut kd_v, mut vd_v, mut k_v) = (rows, qd, kd, vd, hidden_d);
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
            let ntot = qd + kd + vd;
            if rows <= 2 {
                be.launch_kernel_pdl(
                    f.qkv_small,
                    ntot.div_ceil(8),
                    256,
                    0,
                    &mut p,
                    Some(stream),
                    pdl,
                )
            } else if rows <= 16
                && ntot >= 2048
                && (hidden_d & 255) == 0
                && f.qkv_ws16n_m16.is_some()
            {
                be.launch_kernel_grid_pdl(
                    f.qkv_ws16n_m16.unwrap(),
                    [ntot.div_ceil(16), 1, 1],
                    128,
                    WS16N_M16_SMEM,
                    &mut p,
                    Some(stream),
                    pdl,
                )
            } else if rows <= 16 && (hidden_d & 255) == 0 && f.qkv_ws16.is_some() {
                be.launch_kernel_grid_pdl(
                    f.qkv_ws16.unwrap(),
                    [ntot.div_ceil(8), 1, 1],
                    128,
                    WS16_SMEM,
                    &mut p,
                    Some(stream),
                    pdl,
                )
            } else if rows <= 32
                && ntot >= 2048
                && (hidden_d & 255) == 0
                && f.qkv_ws16n_m32.is_some()
            {
                be.launch_kernel_grid_pdl(
                    f.qkv_ws16n_m32.unwrap(),
                    [ntot.div_ceil(16), 1, 1],
                    128,
                    WS16N_M32_SMEM,
                    &mut p,
                    Some(stream),
                    pdl,
                )
            } else if rows <= 32 && (hidden_d & 255) == 0 && f.qkv_ws32.is_some() {
                be.launch_kernel_grid_pdl(
                    f.qkv_ws32.unwrap(),
                    [ntot.div_ceil(8), 1, 1],
                    128,
                    WS32_SMEM,
                    &mut p,
                    Some(stream),
                    pdl,
                )
            } else if rows <= 64 && (hidden_d & 255) == 0 && f.qkv_ws64.is_some() {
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
        };

        let launch_glu = |x: u64, l: &DepthLayer, rows: u32| {
            if l.fp8 && has_e4m3 && rows >= 3 {
                let (mut fu, mut x8, mut xsc, mut wg, mut wu, mut sg, mut su) =
                    (s.fu, q8_ptr, q8_sc_ptr, l.wgate, l.wup, l.sg, l.su);
                let (mut rows_v, mut i_v, mut k_v) = (rows, inter, hidden_d);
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
                } else if rows <= 48 {
                    (2, 92160, 1)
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
            if l.fp8 {
                const FP8_GLU_M16: u32 = 38912;
                const FP8_GLU_M32: u32 = 57344;
                const FP8_GLU_M48: u32 = 75776;
                const FP8_GLU_M64: u32 = 94208;
                let (mut fu, mut x, mut wg, mut wu, mut sg, mut su) =
                    (s.fu, x, l.wgate, l.wup, l.sg, l.su);
                let (mut rows_v, mut i_v, mut k_v) = (rows, inter, hidden_d);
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
                        FP8_GLU_M16,
                        &mut p,
                        Some(stream),
                        pdl,
                    )
                } else if rows <= 32 {
                    be.launch_kernel_grid_pdl(
                        f.glu_fp8_ws16n_m32.unwrap(),
                        [inter.div_ceil(16), 1, 1],
                        128,
                        FP8_GLU_M32,
                        &mut p,
                        Some(stream),
                        pdl,
                    )
                } else if rows <= 48 {
                    be.launch_kernel_grid_pdl(
                        f.glu_fp8_ws16n_m48.unwrap(),
                        [inter.div_ceil(16), 1, 1],
                        128,
                        FP8_GLU_M48,
                        &mut p,
                        Some(stream),
                        pdl,
                    )
                } else {
                    be.launch_kernel_grid_pdl(
                        f.glu_fp8_ws16n_m64.unwrap(),
                        [inter.div_ceil(16), rows.div_ceil(64), 1],
                        128,
                        FP8_GLU_M64,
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
                && (hidden_d & 255) == 0
                && f.glu_ws16n_m48.is_some()
            {
                let (mut fu, mut x, mut wg, mut wu) = (s.fu, x, l.wgate, l.wup);
                let (mut rows_v, mut i_v, mut k_v) = (rows, inter, hidden_d);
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
            if rows >= 3 && (inter & 63) == 0 && (hidden_d & 127) == 0 {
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
                        let (mut fu, mut x, mut wg, mut wu) = (s.fu, x, l.wgate, l.wup);
                        let (mut rows_v, mut i_v, mut k_v) = (rows, inter, hidden_d);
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
                if let (Some(silu_fn), Some(pb)) = (f.silu_mul_pair, &self.pair_buf) {
                    let (w_lo, w_hi, swap_gu) = if l.wgate <= l.wup {
                        (l.wgate, l.wup, 0u32)
                    } else {
                        (l.wup, l.wgate, 1u32)
                    };
                    if ((w_hi - w_lo) & 1) == 0 {
                        let w_stride = ((w_hi - w_lo) >> 1) as i64;
                        let c_stride = i64::from(rows) * i64::from(inter);
                        if let Some(plan) = self
                            .lt_pair_plans
                            .get(&(rows, inter, hidden_d, w_stride, c_stride))
                        {
                            plan.run(x, w_lo, pb.base, stream)?;
                            let (mut fu_p, mut pb_p, mut r_v, mut i_v, mut sw_v) =
                                (s.fu, pb.base, rows, inter, swap_gu);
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
            let (mut fu, mut x, mut wg, mut wu) = (s.fu, x, l.wgate, l.wup);
            let (mut rows_v, mut i_v, mut k_v) = (rows, inter, hidden_d);
            let mut p: [*mut c_void; 7] = [
                &mut fu as *mut _ as *mut c_void,
                &mut x as *mut _ as *mut c_void,
                &mut wg as *mut _ as *mut c_void,
                &mut wu as *mut _ as *mut c_void,
                &mut rows_v as *mut _ as *mut c_void,
                &mut i_v as *mut _ as *mut c_void,
                &mut k_v as *mut _ as *mut c_void,
            ];
            if rows <= 2 {
                be.launch_kernel_pdl(
                    f.glu_small,
                    inter.div_ceil(8),
                    256,
                    0,
                    &mut p,
                    Some(stream),
                    pdl,
                )
            } else if rows <= 16
                && inter >= 2048
                && (hidden_d & 255) == 0
                && f.glu_ws16n_m16.is_some()
            {
                be.launch_kernel_grid_pdl(
                    f.glu_ws16n_m16.unwrap(),
                    [inter.div_ceil(16), 1, 1],
                    128,
                    WS16N_GLU_M16_SMEM,
                    &mut p,
                    Some(stream),
                    pdl,
                )
            } else if rows <= 16 && (hidden_d & 255) == 0 && f.glu_ws16.is_some() {
                be.launch_kernel_grid_pdl(
                    f.glu_ws16.unwrap(),
                    [inter.div_ceil(8), 1, 1],
                    128,
                    WS16_GLU_SMEM,
                    &mut p,
                    Some(stream),
                    pdl,
                )
            } else if rows <= 32
                && inter >= 2048
                && (hidden_d & 255) == 0
                && f.glu_ws16n_m32.is_some()
            {
                be.launch_kernel_grid_pdl(
                    f.glu_ws16n_m32.unwrap(),
                    [inter.div_ceil(16), 1, 1],
                    128,
                    WS16N_GLU_M32_SMEM,
                    &mut p,
                    Some(stream),
                    pdl,
                )
            } else if rows <= 32 && (hidden_d & 255) == 0 && f.glu_ws32.is_some() {
                be.launch_kernel_grid_pdl(
                    f.glu_ws32.unwrap(),
                    [inter.div_ceil(8), 1, 1],
                    128,
                    WS32_GLU_SMEM,
                    &mut p,
                    Some(stream),
                    pdl,
                )
            } else if rows <= 64 && (hidden_d & 255) == 0 && f.glu_ws64.is_some() {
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
        };

        let launch_head_f32 = |out: u64, x: u64, w: u64, rows: u32, n: u32, k: u32, rbf: u32| {
            let (mut out, mut x, mut w, mut rows_v, mut n_v, mut k_v, mut rbf) =
                (out, x, w, rows, n, k, rbf);
            let mut p: [*mut c_void; 7] = [
                &mut out as *mut _ as *mut c_void,
                &mut x as *mut _ as *mut c_void,
                &mut w as *mut _ as *mut c_void,
                &mut rows_v as *mut _ as *mut c_void,
                &mut n_v as *mut _ as *mut c_void,
                &mut k_v as *mut _ as *mut c_void,
                &mut rbf as *mut _ as *mut c_void,
            ];
            if rows <= 2 {
                be.launch_kernel_pdl(
                    f.head_small,
                    n.div_ceil(8),
                    256,
                    0,
                    &mut p,
                    Some(stream),
                    pdl,
                )
            } else if rows <= 16 && n >= 2048 && (k & 255) == 0 && f.head_ws16n_m16.is_some() {
                be.launch_kernel_grid_pdl(
                    f.head_ws16n_m16.unwrap(),
                    [n.div_ceil(16), 1, 1],
                    128,
                    WS16N_M16_SMEM,
                    &mut p,
                    Some(stream),
                    pdl,
                )
            } else if rows <= 16 && (k & 255) == 0 && f.head_ws16.is_some() {
                be.launch_kernel_grid_pdl(
                    f.head_ws16.unwrap(),
                    [n.div_ceil(8), 1, 1],
                    128,
                    WS16_SMEM,
                    &mut p,
                    Some(stream),
                    pdl,
                )
            } else if rows <= 32 && n >= 2048 && (k & 255) == 0 && f.head_ws16n_m32.is_some() {
                be.launch_kernel_grid_pdl(
                    f.head_ws16n_m32.unwrap(),
                    [n.div_ceil(16), 1, 1],
                    128,
                    WS16N_M32_SMEM,
                    &mut p,
                    Some(stream),
                    pdl,
                )
            } else if rows <= 32 && (k & 255) == 0 && f.head_ws32.is_some() {
                be.launch_kernel_grid_pdl(
                    f.head_ws32.unwrap(),
                    [n.div_ceil(8), 1, 1],
                    128,
                    WS32_SMEM,
                    &mut p,
                    Some(stream),
                    pdl,
                )
            } else if rows <= 48 && n >= 2048 && (k & 255) == 0 && f.head_ws16n_m48.is_some() {
                be.launch_kernel_grid_pdl(
                    f.head_ws16n_m48.unwrap(),
                    [n.div_ceil(16), 1, 1],
                    128,
                    WS16N_M48_SMEM,
                    &mut p,
                    Some(stream),
                    pdl,
                )
            } else if rows <= 64 && (k & 255) == 0 && f.head_ws64.is_some() {
                be.launch_kernel_grid_pdl(
                    f.head_ws64.unwrap(),
                    [n.div_ceil(8), 1, 1],
                    128,
                    WS64_SMEM,
                    &mut p,
                    Some(stream),
                    pdl,
                )
            } else {
                be.launch_kernel_grid_pdl(
                    f.head_tc,
                    [n.div_ceil(8), rows.div_ceil(64), 1],
                    128,
                    tc_smem(rows, false),
                    &mut p,
                    Some(stream),
                    pdl,
                )
            }
        };

        let launch_rms = |out: u64, x: u64, gamma: u64, rows: u32| {
            if has_e4m3 && rows >= 3 {
                let (mut ob, mut o8, mut osc, mut x, mut gamma, mut rows_v, mut h_v, mut eps_v) =
                    (0u64, q8_ptr, q8_sc_ptr, x, gamma, rows, hidden_d, eps);
                let mut p: [*mut c_void; 8] = [
                    &mut ob as *mut _ as *mut c_void,
                    &mut o8 as *mut _ as *mut c_void,
                    &mut osc as *mut _ as *mut c_void,
                    &mut x as *mut _ as *mut c_void,
                    &mut gamma as *mut _ as *mut c_void,
                    &mut rows_v as *mut _ as *mut c_void,
                    &mut h_v as *mut _ as *mut c_void,
                    &mut eps_v as *mut _ as *mut c_void,
                ];
                return be.launch_kernel_pdl(
                    f.rms_norm_q8.unwrap(),
                    rows,
                    128,
                    0,
                    &mut p,
                    Some(stream),
                    pdl,
                );
            }
            let (mut out, mut x, mut gamma, mut rows_v, mut h_v, mut eps_v) =
                (out, x, gamma, rows, hidden_d, eps);
            let mut p: [*mut c_void; 6] = [
                &mut out as *mut _ as *mut c_void,
                &mut x as *mut _ as *mut c_void,
                &mut gamma as *mut _ as *mut c_void,
                &mut rows_v as *mut _ as *mut c_void,
                &mut h_v as *mut _ as *mut c_void,
                &mut eps_v as *mut _ as *mut c_void,
            ];
            be.launch_kernel_pdl(f.rms_norm, rows, 128, 0, &mut p, Some(stream), pdl)
        };

        let launch_add_norm = |xn: u64, x: u64, delta: u64, gamma: u64, rows: u32, for_q8: bool| {
            if for_q8 && has_e4m3 && rows >= 3 {
                let (
                    mut ob,
                    mut o8,
                    mut osc,
                    mut x,
                    mut delta,
                    mut gamma,
                    mut rows_v,
                    mut h_v,
                    mut eps_v,
                ) = (
                    0u64, q8_ptr, q8_sc_ptr, x, delta, gamma, rows, hidden_d, eps,
                );
                let mut p: [*mut c_void; 9] = [
                    &mut ob as *mut _ as *mut c_void,
                    &mut o8 as *mut _ as *mut c_void,
                    &mut osc as *mut _ as *mut c_void,
                    &mut x as *mut _ as *mut c_void,
                    &mut delta as *mut _ as *mut c_void,
                    &mut gamma as *mut _ as *mut c_void,
                    &mut rows_v as *mut _ as *mut c_void,
                    &mut h_v as *mut _ as *mut c_void,
                    &mut eps_v as *mut _ as *mut c_void,
                ];
                return be.launch_kernel_pdl(
                    f.add_norm_q8.unwrap(),
                    rows,
                    128,
                    0,
                    &mut p,
                    Some(stream),
                    pdl,
                );
            }
            let (mut xn, mut x, mut delta, mut gamma, mut rows_v, mut h_v, mut eps_v) =
                (xn, x, delta, gamma, rows, hidden_d, eps);
            let mut p: [*mut c_void; 7] = [
                &mut xn as *mut _ as *mut c_void,
                &mut x as *mut _ as *mut c_void,
                &mut delta as *mut _ as *mut c_void,
                &mut gamma as *mut _ as *mut c_void,
                &mut rows_v as *mut _ as *mut c_void,
                &mut h_v as *mut _ as *mut c_void,
                &mut eps_v as *mut _ as *mut c_void,
            ];
            let kfn = if rows >= 3 {
                f.add_norm_tc.unwrap_or(f.add_norm)
            } else {
                f.add_norm
            };
            be.launch_kernel_pdl(kfn, rows, 128, 0, &mut p, Some(stream), pdl)
        };

        let has_proj = s.proj_w != 0;
        let has_preproj_cb = self.proj_cb_dev.is_some() || !has_proj;
        let has_preproj_norm =
            !has_e4m3 && self.proj_cb_norm_dev.is_some() && f.sample_breeze_proj.is_some();
        let use_preproj_only = has_proj && self.proj_cb_dev.is_some() && !has_preproj_norm;
        let preproj_cb_ptr = self.proj_cb_dev.as_ref().map_or(s.embed_tab, |b| b.base);
        let preproj_norm_ptr = self.proj_cb_norm_dev.as_ref().map_or(0u64, |b| b.base);

        let launch_sample = |col: u32, embed_dst: u64, embed_norm_dst: u64| -> Result<()> {
            match &s.sampler {
                SamplerSpec::Breeze {
                    blogits,
                    dlogits,
                    force,
                    ctl,
                    bitmap_words,
                    min_frames,
                    cb_size,
                    ..
                } => {
                    let is_cb0 = col == 0;
                    let use_dual = has_preproj_norm && embed_norm_dst != 0;
                    let use_preproj = use_dual || (use_preproj_only && has_preproj_cb);
                    let (mut out_codes, mut embed_dst, mut frame_cb, mut logits) = (
                        s.out_codes,
                        embed_dst,
                        if use_preproj {
                            preproj_cb_ptr
                        } else {
                            s.embed_tab
                        },
                        if is_cb0 { *blogits } else { *dlogits },
                    );
                    let (mut params, mut ctl_v, mut seed) = (params_ptr, ctl_ptr, seed_ptr);
                    let mut bitmap = if is_cb0 { s.history } else { 0u64 };
                    let (mut force_v, mut owners_v) = (*force, owners);
                    let (mut m_v, mut vocab_v, mut stride_v, mut col_v, mut coord_v) = (
                        m,
                        if is_cb0 { s.cb0_vocab } else { s.depth_vocab },
                        s.codebooks,
                        col,
                        col,
                    );
                    let (mut words_v, mut eoff_v, mut min_v, mut eh_v) = (
                        *bitmap_words,
                        col * *cb_size,
                        if is_cb0 { *min_frames } else { 0 },
                        if use_preproj { hidden_d } else { hidden_c },
                    );
                    if use_dual {
                        let (mut en_dst, mut fcb_norm) = (embed_norm_dst, preproj_norm_ptr);
                        let mut p: [*mut c_void; 21] = [
                            &mut out_codes as *mut _ as *mut c_void,
                            &mut embed_dst as *mut _ as *mut c_void,
                            &mut frame_cb as *mut _ as *mut c_void,
                            &mut en_dst as *mut _ as *mut c_void,
                            &mut fcb_norm as *mut _ as *mut c_void,
                            &mut logits as *mut _ as *mut c_void,
                            &mut params as *mut _ as *mut c_void,
                            &mut ctl_v as *mut _ as *mut c_void,
                            &mut seed as *mut _ as *mut c_void,
                            &mut bitmap as *mut _ as *mut c_void,
                            &mut force_v as *mut _ as *mut c_void,
                            &mut owners_v as *mut _ as *mut c_void,
                            &mut m_v as *mut _ as *mut c_void,
                            &mut vocab_v as *mut _ as *mut c_void,
                            &mut stride_v as *mut _ as *mut c_void,
                            &mut col_v as *mut _ as *mut c_void,
                            &mut coord_v as *mut _ as *mut c_void,
                            &mut words_v as *mut _ as *mut c_void,
                            &mut eoff_v as *mut _ as *mut c_void,
                            &mut min_v as *mut _ as *mut c_void,
                            &mut eh_v as *mut _ as *mut c_void,
                        ];
                        let kfn = if m >= 3 {
                            f.sample_breeze_proj_tc.or(f.sample_breeze_proj).unwrap()
                        } else {
                            f.sample_breeze_proj.unwrap()
                        };
                        be.launch_kernel_pdl(kfn, m, 256, 0, &mut p, Some(stream), pdl)
                    } else {
                        let mut p: [*mut c_void; 19] = [
                            &mut out_codes as *mut _ as *mut c_void,
                            &mut embed_dst as *mut _ as *mut c_void,
                            &mut frame_cb as *mut _ as *mut c_void,
                            &mut logits as *mut _ as *mut c_void,
                            &mut params as *mut _ as *mut c_void,
                            &mut ctl_v as *mut _ as *mut c_void,
                            &mut seed as *mut _ as *mut c_void,
                            &mut bitmap as *mut _ as *mut c_void,
                            &mut force_v as *mut _ as *mut c_void,
                            &mut owners_v as *mut _ as *mut c_void,
                            &mut m_v as *mut _ as *mut c_void,
                            &mut vocab_v as *mut _ as *mut c_void,
                            &mut stride_v as *mut _ as *mut c_void,
                            &mut col_v as *mut _ as *mut c_void,
                            &mut coord_v as *mut _ as *mut c_void,
                            &mut words_v as *mut _ as *mut c_void,
                            &mut eoff_v as *mut _ as *mut c_void,
                            &mut min_v as *mut _ as *mut c_void,
                            &mut eh_v as *mut _ as *mut c_void,
                        ];
                        let kfn = if m >= 3 {
                            f.sample_breeze_tc.unwrap_or(f.sample_breeze)
                        } else {
                            f.sample_breeze
                        };
                        be.launch_kernel_pdl(kfn, m, 256, 0, &mut p, Some(stream), pdl)
                    }
                }
                SamplerSpec::Fish {
                    backbone_logits,
                    depth_logits,
                    top_k,
                    step,
                    ras_window,
                    ras_limit,
                    ..
                } => {
                    let is_cb0 = col == 0;
                    let (mut out_codes, mut embed_dst, mut embed_tab, mut logits) = (
                        s.out_codes,
                        embed_dst,
                        s.embed_tab,
                        if is_cb0 {
                            *backbone_logits
                        } else {
                            *depth_logits
                        },
                    );
                    let (mut params, mut topk_v, mut seed, mut step_v) =
                        (params_ptr, ctl_ptr, seed_ptr, step_ptr);
                    let mut hist = if is_cb0 { s.history } else { 0u64 };
                    let mut owners_v = owners;
                    let (mut m_v, mut vocab_v, mut stride_v, mut col_v, mut coord_v) = (
                        m,
                        if is_cb0 { s.cb0_vocab } else { s.depth_vocab },
                        s.codebooks,
                        col,
                        col,
                    );
                    let (mut win_v, mut flags_v, mut ras_lim_v, mut eh_v, mut use_own_v) = (
                        if is_cb0 { *ras_window } else { 0 },
                        u32::from(is_cb0),
                        *ras_limit,
                        hidden_d,
                        u32::from(is_cb0),
                    );
                    let mut p: [*mut c_void; 20] = [
                        &mut out_codes as *mut _ as *mut c_void,
                        &mut embed_dst as *mut _ as *mut c_void,
                        &mut embed_tab as *mut _ as *mut c_void,
                        &mut logits as *mut _ as *mut c_void,
                        &mut params as *mut _ as *mut c_void,
                        &mut topk_v as *mut _ as *mut c_void,
                        &mut seed as *mut _ as *mut c_void,
                        &mut step_v as *mut _ as *mut c_void,
                        &mut hist as *mut _ as *mut c_void,
                        &mut owners_v as *mut _ as *mut c_void,
                        &mut m_v as *mut _ as *mut c_void,
                        &mut vocab_v as *mut _ as *mut c_void,
                        &mut stride_v as *mut _ as *mut c_void,
                        &mut col_v as *mut _ as *mut c_void,
                        &mut coord_v as *mut _ as *mut c_void,
                        &mut win_v as *mut _ as *mut c_void,
                        &mut flags_v as *mut _ as *mut c_void,
                        &mut ras_lim_v as *mut _ as *mut c_void,
                        &mut eh_v as *mut _ as *mut c_void,
                        &mut use_own_v as *mut _ as *mut c_void,
                    ];
                    let kfn = f
                        .sample_fish
                        .ok_or_else(|| reject("missing plow_depth_sample_fish_embed"))?;
                    be.launch_kernel_pdl(kfn, m, 256, 0, &mut p, Some(stream), pdl)
                }
            }
        };

        be.graph_capture(stream, || {
            // 1. Gather talker hidden rows -> xin[0..m) (or x[0..m) when no proj)
            {
                let (mut out, mut src, mut hrow, mut m_v, mut hc, mut max_r) =
                    (s.xin, s.hn, hrow_ptr, m, hidden_c, s.max_hn_rows);
                let mut p: [*mut c_void; 6] = [
                    &mut out as *mut _ as *mut c_void,
                    &mut src as *mut _ as *mut c_void,
                    &mut hrow as *mut _ as *mut c_void,
                    &mut m_v as *mut _ as *mut c_void,
                    &mut hc as *mut _ as *mut c_void,
                    &mut max_r as *mut _ as *mut c_void,
                ];
                be.launch_kernel_pdl(f.gather_rows, m, 256, 0, &mut p, Some(stream), pdl)?;
            }
            // 2. cb0 head (Breeze only; Fish reads backbone logits) + sample + fused embed into pos 1
            if let SamplerSpec::Breeze {
                head_cb0,
                blogits,
                bf16_logits,
                ..
            } = &s.sampler
            {
                launch_head_f32(
                    *blogits,
                    s.xin,
                    *head_cb0,
                    m,
                    s.cb0_vocab,
                    hidden_c,
                    *bf16_logits,
                )?;
            }
            if has_preproj_norm {
                launch_sample(0, x_pos1, xn_pos1)?;
            } else if use_preproj_only {
                launch_sample(0, x_pos1, 0)?;
            } else {
                launch_sample(0, if has_proj { xin_pos1 } else { x_pos1 }, 0)?;
            }

            // 3. Fused Pos 0 + Pos 1 pass (2*m rows; last layer skips pos 0's dead tail)
            if has_preproj_norm {
                if has_proj {
                    launch_gemv(s.x, s.xin, s.proj_w, 0, s.proj_b, m, hidden_d, hidden_c)?;
                }
                launch_rms(s.xn, s.x, s.layers[0].in_ln, m)?;
            } else if use_preproj_only {
                launch_gemv(s.x, s.xin, s.proj_w, 0, s.proj_b, m, hidden_d, hidden_c)?;
                launch_rms(s.xn, s.x, s.layers[0].in_ln, m2)?;
            } else {
                if has_proj {
                    launch_gemv(s.x, s.xin, s.proj_w, 0, s.proj_b, m2, hidden_d, hidden_c)?;
                }
                launch_rms(s.xn, s.x, s.layers[0].in_ln, m2)?;
            }
            for (li, l) in s.layers.iter().enumerate() {
                let last = li + 1 == n_layers;
                launch_qkv(s.xn, l, m2)?;
                {
                    let (mut at, mut kc, mut vc, mut qg, mut kg, mut vg) =
                        (s.at, l.kc, l.vc, s.qg, s.kg, s.vg);
                    let (mut qn, mut kn, mut cos, mut sin) = (l.qn, l.kn, s.cos_tab, s.sin_tab);
                    let (mut m_v, mut qh_v, mut kvh_v, mut pos_v, mut eps_v, mut w0) =
                        (m, q_heads, kv_heads, positions, eps, u32::from(!last));
                    let mut p: [*mut c_void; 16] = [
                        &mut at as *mut _ as *mut c_void,
                        &mut kc as *mut _ as *mut c_void,
                        &mut vc as *mut _ as *mut c_void,
                        &mut qg as *mut _ as *mut c_void,
                        &mut kg as *mut _ as *mut c_void,
                        &mut vg as *mut _ as *mut c_void,
                        &mut qn as *mut _ as *mut c_void,
                        &mut kn as *mut _ as *mut c_void,
                        &mut cos as *mut _ as *mut c_void,
                        &mut sin as *mut _ as *mut c_void,
                        &mut m_v as *mut _ as *mut c_void,
                        &mut qh_v as *mut _ as *mut c_void,
                        &mut kvh_v as *mut _ as *mut c_void,
                        &mut pos_v as *mut _ as *mut c_void,
                        &mut eps_v as *mut _ as *mut c_void,
                        &mut w0 as *mut _ as *mut c_void,
                    ];
                    be.launch_kernel_grid_pdl(
                        f.attn_pos01,
                        [kv_heads, m, 1],
                        128,
                        0,
                        &mut p,
                        Some(stream),
                        pdl,
                    )?;
                }
                let (tail_rows, tail_x) = if last { (m, x_pos1) } else { (m2, s.x) };
                launch_gemv(s.og, s.at, l.wo, l.so, 0, tail_rows, hidden_d, qd)?;
                launch_add_norm(s.xn, tail_x, s.og, l.post_ln, tail_rows, true)?;
                launch_glu(s.xn, l, tail_rows)?;
                launch_gemv(s.dg, s.fu, l.wdown, l.sd, 0, tail_rows, hidden_d, inter)?;
                let next_ln = s.layers.get(li + 1).map_or(s.final_norm, |n| n.in_ln);
                launch_add_norm(s.xn, tail_x, s.dg, next_ln, tail_rows, !last)?;
            }
            // Depth head + sample cb1 + fused embed into pos 2 input
            match &s.sampler {
                SamplerSpec::Breeze {
                    dlogits,
                    heads,
                    bf16_logits,
                    ..
                } => {
                    launch_head_f32(
                        *dlogits,
                        s.xn,
                        heads[0],
                        m,
                        s.depth_vocab,
                        hidden_d,
                        *bf16_logits,
                    )?;
                }
                SamplerSpec::Fish {
                    depth_logits,
                    depth_head,
                    ..
                } => {
                    launch_gemv(
                        *depth_logits,
                        s.xn,
                        *depth_head,
                        0,
                        0,
                        m,
                        s.depth_vocab,
                        hidden_d,
                    )?;
                }
            }
            let (next_embed, next_embed_norm) = if positions > 2 {
                if has_preproj_norm {
                    (s.x, s.xn)
                } else if use_preproj_only || !has_proj {
                    (s.x, 0u64)
                } else {
                    (s.xin, 0u64)
                }
            } else {
                (0u64, 0u64)
            };
            launch_sample(1, next_embed, next_embed_norm)?;

            // 4. Positions j = 2..positions
            for j in 2..positions {
                if !has_preproj_norm {
                    if has_proj && !use_preproj_only {
                        launch_gemv(s.x, s.xin, s.proj_w, 0, s.proj_b, m, hidden_d, hidden_c)?;
                    }
                    launch_rms(s.xn, s.x, s.layers[0].in_ln, m)?;
                }
                for (li, l) in s.layers.iter().enumerate() {
                    launch_qkv(s.xn, l, m)?;
                    {
                        let (mut at, mut kc, mut vc, mut qg, mut kg, mut vg) =
                            (s.at, l.kc, l.vc, s.qg, s.kg, s.vg);
                        let (mut qn, mut kn, mut cos, mut sin) = (l.qn, l.kn, s.cos_tab, s.sin_tab);
                        let (mut m_v, mut qh_v, mut kvh_v, mut p_v, mut j_v, mut eps_v) =
                            (m, q_heads, kv_heads, positions, j, eps);
                        let mut p: [*mut c_void; 16] = [
                            &mut at as *mut _ as *mut c_void,
                            &mut kc as *mut _ as *mut c_void,
                            &mut vc as *mut _ as *mut c_void,
                            &mut qg as *mut _ as *mut c_void,
                            &mut kg as *mut _ as *mut c_void,
                            &mut vg as *mut _ as *mut c_void,
                            &mut qn as *mut _ as *mut c_void,
                            &mut kn as *mut _ as *mut c_void,
                            &mut cos as *mut _ as *mut c_void,
                            &mut sin as *mut _ as *mut c_void,
                            &mut m_v as *mut _ as *mut c_void,
                            &mut qh_v as *mut _ as *mut c_void,
                            &mut kvh_v as *mut _ as *mut c_void,
                            &mut p_v as *mut _ as *mut c_void,
                            &mut j_v as *mut _ as *mut c_void,
                            &mut eps_v as *mut _ as *mut c_void,
                        ];
                        be.launch_kernel_grid_pdl(
                            if m >= 3 {
                                f.attn_step_tc.unwrap_or(f.attn_step)
                            } else {
                                f.attn_step
                            },
                            [kv_heads, m, 1],
                            128,
                            0,
                            &mut p,
                            Some(stream),
                            pdl,
                        )?;
                    }
                    launch_gemv(s.og, s.at, l.wo, l.so, 0, m, hidden_d, qd)?;
                    launch_add_norm(s.xn, s.x, s.og, l.post_ln, m, true)?;
                    launch_glu(s.xn, l, m)?;
                    launch_gemv(s.dg, s.fu, l.wdown, l.sd, 0, m, hidden_d, inter)?;
                    let last = li + 1 == n_layers;
                    let next_ln = s.layers.get(li + 1).map_or(s.final_norm, |n| n.in_ln);
                    launch_add_norm(s.xn, s.x, s.dg, next_ln, m, !last)?;
                }
                match &s.sampler {
                    SamplerSpec::Breeze {
                        dlogits,
                        heads,
                        bf16_logits,
                        ..
                    } => {
                        launch_head_f32(
                            *dlogits,
                            s.xn,
                            heads[(j - 1) as usize],
                            m,
                            s.depth_vocab,
                            hidden_d,
                            *bf16_logits,
                        )?;
                    }
                    SamplerSpec::Fish {
                        depth_logits,
                        depth_head,
                        ..
                    } => {
                        launch_gemv(
                            *depth_logits,
                            s.xn,
                            *depth_head,
                            0,
                            0,
                            m,
                            s.depth_vocab,
                            hidden_d,
                        )?;
                    }
                }
                let (emb_dst, emb_norm_dst) = if j + 1 < positions {
                    if has_preproj_norm {
                        (s.x, s.xn)
                    } else if use_preproj_only || !has_proj {
                        (s.x, 0u64)
                    } else {
                        (s.xin, 0u64)
                    }
                } else {
                    (0u64, 0u64)
                };
                launch_sample(j, emb_dst, emb_norm_dst)?;
            }
            Ok(())
        })
    }
}

impl Drop for DepthPdl {
    fn drop(&mut self) {
        for (_, g) in self.graphs.drain() {
            self.be.graph_destroy(g);
        }
        let _ = self.be.module_unload(&self._module);
    }
}

/// Extract the full depth-stage topology strictly from the packet's `fish_depth` program
/// using typed `packet::inst_views` overlays and `Manifest`.
fn parse_spec(
    devp: &[DeviceMem],
    blob: &DevBlob,
    manifest: &Manifest,
    insts: &[DevInst64],
    max_rows: usize,
) -> Option<DepthSpec> {
    let ptr = |h: u16| -> Option<u64> {
        if h == TENSOR_NONE16 {
            Some(0)
        } else {
            devp.get(usize::from(h)).map(|m| m.base)
        }
    };
    let req_ptr = |h: u16| -> Option<u64> {
        if h == TENSOR_NONE16 {
            None
        } else {
            devp.get(usize::from(h)).map(|m| m.base)
        }
    };

    // 1. RowGather: xin (Breeze) or x (Fish) = hn[hrow]
    let rg = insts.iter().find_map(DevInst64::as_row_gather)?;
    let xin = req_ptr(rg.out)?;
    let hn = req_ptr(rg.x)?;
    let hrow = req_ptr(rg.rows)?;
    let hidden_c = rg.hidden;
    let max_hn_rows = rg.max_rows;

    // 2. First Embed gives the codebook embedding table
    let emb = insts.iter().find_map(DevInst64::as_embed)?;
    let embed_tab = req_ptr(emb.table)?;
    let embed_rows = devp
        .get(usize::from(emb.table))
        .map(|m| (m.len / (u64::from(hidden_c) * 2)) as u32)
        .unwrap_or(0);

    // 3. First RmsNorm gives xn, x, hidden_d, eps, and layers[0].in_ln
    let rn0_idx = insts.iter().position(|i| i.as_rms_norm().is_some())?;
    let rn0 = insts[rn0_idx].as_rms_norm()?;
    let xn = req_ptr(rn0.out)?;
    let x = req_ptr(rn0.x)?;
    let hidden_d = rn0.feat;
    let eps = f32::from_bits(rn0.eps_bits);

    // 4. Optional projector (Breeze: Gemv before first RmsNorm)
    let (proj_w, proj_b) = if let Some(proj) = insts[..rn0_idx]
        .iter()
        .find_map(|i| (i.op == DevOp::Gemv as u16).then(|| i.as_gemm()).flatten())
    {
        if proj.c != rn0.x || proj.n != hidden_d || proj.k != hidden_c {
            return None;
        }
        (req_ptr(proj.b)?, ptr(proj.bias)?)
    } else {
        if xin != x || hidden_c != hidden_d {
            return None;
        }
        (0u64, 0u64)
    };

    // 5. Parse position 0's layers between rn0_idx and the next Nop / Embed / Head
    let mut layers = Vec::new();
    let mut qg = 0u64;
    let mut kg = 0u64;
    let mut vg = 0u64;
    let mut at = 0u64;
    let mut og = 0u64;
    let mut fu = 0u64;
    let mut dg = 0u64;
    let mut cos_tab = 0u64;
    let mut sin_tab = 0u64;
    let mut qd = 0u32;
    let mut kd = 0u32;
    let mut vd = 0u32;
    let mut q_heads = 0u32;
    let mut kv_heads = 0u32;
    let mut positions = 0u32;
    let mut inter = 0u32;
    let mut cur_in_ln = req_ptr(rn0.gamma)?;
    let mut final_norm = 0u64;

    let mut pc = rn0_idx + 1;
    while pc < insts.len() {
        let cur = &insts[pc];
        if cur.op == DevOp::Nop as u16
            || cur.as_embed().is_some()
            || cur.as_gemv_f32_out().is_some()
        {
            break;
        }
        let (fp8, wq, wk, wv, sq, sk, sv) = if let Some(qkv) = cur.as_gemv_qkv() {
            qg = req_ptr(qkv.qg)?;
            kg = req_ptr(qkv.kg)?;
            vg = req_ptr(qkv.vg)?;
            qd = qkv.qd;
            kd = qkv.kd;
            vd = qkv.vd;
            pc += 1;
            (
                false,
                req_ptr(qkv.wq)?,
                req_ptr(qkv.wk)?,
                req_ptr(qkv.wv)?,
                0u64,
                0u64,
                0u64,
            )
        } else if let Some(qkv) = cur.as_gemv_qkv_fp8() {
            qg = req_ptr(qkv.qg)?;
            kg = req_ptr(qkv.kg)?;
            vg = req_ptr(qkv.vg)?;
            qd = qkv.qd;
            kd = qkv.kd;
            vd = qkv.vd;
            let sq = req_ptr(u16::try_from(qkv.i5).ok()?)?;
            let sk = req_ptr(u16::try_from(qkv.i6).ok()?)?;
            let sv = req_ptr(u16::try_from(qkv.i7).ok()?)?;
            pc += 1;
            (
                true,
                req_ptr(qkv.wq)?,
                req_ptr(qkv.wk)?,
                req_ptr(qkv.wv)?,
                sq,
                sk,
                sv,
            )
        } else if let (Some(iq), Some(ik), Some(iv)) = (
            cur.as_gemv_fp8(),
            insts.get(pc + 1).and_then(DevInst64::as_gemv_fp8),
            insts.get(pc + 2).and_then(DevInst64::as_gemv_fp8),
        ) {
            qg = req_ptr(iq.out)?;
            kg = req_ptr(ik.out)?;
            vg = req_ptr(iv.out)?;
            qd = iq.n;
            kd = ik.n;
            vd = iv.n;
            pc += 3;
            // `fish_depth` emits a barrier `Nop` joining the 3 Q/K/V `GemvFp8` ops.
            if insts.get(pc).is_some_and(|i| i.op == DevOp::Nop as u16) {
                pc += 1;
            }
            (
                true,
                req_ptr(iq.w_fp8)?,
                req_ptr(ik.w_fp8)?,
                req_ptr(iv.w_fp8)?,
                req_ptr(iq.w_scale)?,
                req_ptr(ik.w_scale)?,
                req_ptr(iv.w_scale)?,
            )
        } else {
            return None;
        };

        let (qn, kn, kc, vc) = if let Some(h_q) = insts.get(pc)?.as_head_norm_rope() {
            let h_k = insts.get(pc + 1)?.as_head_norm_rope()?;
            let _h_v = insts.get(pc + 2)?.as_head_norm_rope()?;
            let fa = insts.get(pc + 3)?.as_flash_decode()?;
            let mg = insts.get(pc + 4)?.as_flash_merge()?;
            if fa.hd != 128 {
                return None;
            }
            cos_tab = req_ptr(h_q.cos)?;
            sin_tab = req_ptr(h_q.sin)?;
            let qn = ptr(h_q.gamma)?;
            let kn = ptr(h_k.gamma)?;
            let kc = req_ptr(fa.k)?;
            let vc = req_ptr(fa.v)?;
            q_heads = fa.n_head;
            kv_heads = fa.n_kv_head;
            positions = fa.kv_stride;
            at = req_ptr(mg.out)?;
            pc += 5;
            (qn, kn, kc, vc)
        } else if let Some(fa) = insts.get(pc)?.as_flash_decode() {
            if fa.hd != 128 {
                return None;
            }
            let range = blob.tensors.get(usize::from(fa.v_scale))?.init.clone()?;
            let desc = DepthAttnFoldDesc::decode(blob.init.get(range)?)?;
            let qn = ptr(desc.gamma_q)?;
            let kn = ptr(desc.gamma_k)?;
            cos_tab = req_ptr(desc.cos)?;
            sin_tab = req_ptr(desc.sin)?;
            let kc = req_ptr(fa.k)?;
            let vc = req_ptr(fa.v)?;
            q_heads = fa.n_head;
            kv_heads = fa.n_kv_head;
            positions = fa.kv_stride;
            at = req_ptr((fa.fj2 & 0xffff) as u16)?;
            pc += 1;
            (qn, kn, kc, vc)
        } else {
            return None;
        };

        let o_op = insts.get(pc)?;
        let (o_c, wo, so) = if let Some(g) = (o_op.op == DevOp::Gemv as u16)
            .then(|| o_op.as_gemm())
            .flatten()
        {
            if fp8 {
                return None;
            }
            (req_ptr(g.c)?, req_ptr(g.b)?, 0u64)
        } else if let Some(g) = o_op.as_gemv_fp8() {
            if !fp8 {
                return None;
            }
            (req_ptr(g.out)?, req_ptr(g.w_fp8)?, req_ptr(g.w_scale)?)
        } else {
            return None;
        };
        let r1 = insts.get(pc + 1)?.as_add_norm()?;
        let glu_op = insts.get(pc + 2)?;
        let glu_fp8 = glu_op.op == DevOp::GemvGluFp8 as u16;
        if (glu_op.op != DevOp::GemvGlu as u16 && !glu_fp8) || glu_fp8 != fp8 {
            return None;
        }
        let glu = glu_op.as_gemv_glu()?;
        let dn_op = insts.get(pc + 3)?;
        let (dn_c, wdown, sd) = if let Some(g) = (dn_op.op == DevOp::Gemv as u16)
            .then(|| dn_op.as_gemm())
            .flatten()
        {
            if fp8 {
                return None;
            }
            (req_ptr(g.c)?, req_ptr(g.b)?, 0u64)
        } else if let Some(g) = dn_op.as_gemv_fp8() {
            if !fp8 {
                return None;
            }
            (req_ptr(g.out)?, req_ptr(g.w_fp8)?, req_ptr(g.w_scale)?)
        } else {
            return None;
        };
        let r2 = insts.get(pc + 4)?.as_add_norm()?;

        og = o_c;
        let post_ln = req_ptr(r1.gamma)?;
        fu = req_ptr(glu.fu)?;
        let wgate = req_ptr(glu.w_gate)?;
        let wup = req_ptr(glu.w_up)?;
        let sg = if fp8 { req_ptr(glu.g_scale)? } else { 0 };
        let su = if fp8 { req_ptr(glu.u_scale)? } else { 0 };
        inter = glu.inter;
        dg = dn_c;
        let next_ln = req_ptr(r2.gamma)?;
        layers.push(DepthLayer {
            fp8,
            in_ln: cur_in_ln,
            wq,
            wk,
            wv,
            sq,
            sk,
            sv,
            qn,
            kn,
            kc,
            vc,
            wo,
            so,
            post_ln,
            wgate,
            wup,
            sg,
            su,
            wdown,
            sd,
        });
        cur_in_ln = next_ln;
        final_norm = next_ln;
        pc += 5;
    }

    // 6. Sampler & head extraction (typed per-sampler family)
    let (out_codes, params, seed, history, codebooks, cb0_vocab, depth_vocab, sampler) =
        match manifest.sampler {
            Sampler::Breeze => {
                let cb0_h = insts.iter().find_map(DevInst64::as_gemv_f32_out)?;
                let blogits = req_ptr(cb0_h.out)?;
                let head_cb0 = req_ptr(cb0_h.w)?;
                let cb0_vocab = cb0_h.n;
                let bf16_logits = u32::from(cb0_h.flags == 2048);
                if cb0_h.k != hidden_c || cb0_vocab > 2056 {
                    return None;
                }
                let mut samples = insts.iter().filter_map(DevInst64::as_sample_small_f32);
                let s0 = samples.next()?;
                let s1 = samples.next()?;
                let out_codes = req_ptr(s0.out_codes)?;
                let params = req_ptr(s0.params)?;
                let ctl = req_ptr(s0.ctl)?;
                let seed = req_ptr(s0.seed)?;
                let history = req_ptr(s0.history)?;
                let force = ptr(s0.force)?;
                let cb_size = s1.eoff;
                let depth_vocab = s1.vocab;
                if depth_vocab > 2056 || cb_size == 0 {
                    return None;
                }
                let mut heads = Vec::new();
                let mut dlogits = 0u64;
                for h in insts.iter().filter_map(DevInst64::as_gemv_f32_out).skip(1) {
                    if h.n != depth_vocab || h.k != hidden_d {
                        return None;
                    }
                    dlogits = req_ptr(h.out)?;
                    heads.push(req_ptr(h.w)?);
                }
                if heads.len() != (positions.saturating_sub(1)) as usize {
                    return None;
                }
                (
                    out_codes,
                    params,
                    seed,
                    history,
                    s0.codebooks,
                    cb0_vocab,
                    depth_vocab,
                    SamplerSpec::Breeze {
                        head_cb0,
                        blogits,
                        dlogits,
                        heads,
                        force,
                        ctl,
                        bitmap_words: s0.bitmap_words,
                        min_frames: s0.min_frames,
                        bf16_logits,
                        cb_size,
                    },
                )
            }
            Sampler::Fish => {
                let mut samples = insts.iter().filter_map(DevInst64::as_sample_fish_bf16);
                let s0 = samples.next()?;
                let s1 = samples.next()?;
                let out_codes = req_ptr(s0.out_codes)?;
                let backbone_logits = req_ptr(s0.logits)?;
                let params = req_ptr(s0.params)?;
                let top_k = req_ptr(s0.top_k)?;
                let seed = req_ptr(s0.seed)?;
                let step = req_ptr(s0.step)?;
                let history = req_ptr(s0.history)?;
                let cb0_vocab = s0.vocab;
                let depth_vocab = s1.vocab;
                if cb0_vocab > 4104 || depth_vocab > 4104 {
                    return None;
                }
                let depth_logits_h = s1.logits;
                let dh = insts
                    .iter()
                    .filter(|i| i.op == DevOp::Gemv as u16)
                    .filter_map(DevInst64::as_gemm)
                    .find(|g| g.c == depth_logits_h && g.n == depth_vocab && g.k == hidden_d)?;
                let depth_logits = req_ptr(dh.c)?;
                let depth_head = req_ptr(dh.b)?;
                (
                    out_codes,
                    params,
                    seed,
                    history,
                    s0.codebooks,
                    cb0_vocab,
                    depth_vocab,
                    SamplerSpec::Fish {
                        backbone_logits,
                        depth_logits,
                        depth_head,
                        top_k,
                        step,
                        ras_window: s0.ras_window,
                        ras_limit: s0.ras_limit,
                    },
                )
            }
            Sampler::Maya2 => return None,
        };

    let q_per_kv = if kv_heads > 0 { q_heads / kv_heads } else { 0 };
    if layers.is_empty()
        || positions < 2
        || positions > 16
        || positions != codebooks
        || kv_heads == 0
        || q_heads % kv_heads != 0
        || !(1..=8).contains(&q_per_kv)
        || qd != q_heads * 128
        || kd != kv_heads * 128
        || vd != kv_heads * 128
        || hidden_c % 256 != 0
        || hidden_d % 256 != 0
        || inter % 256 != 0
        || manifest.codebooks != codebooks
        || max_rows < 2
    {
        return None;
    }

    Some(DepthSpec {
        hidden_c,
        hidden_d,
        inter,
        qd,
        kd,
        vd,
        q_heads,
        kv_heads,
        positions,
        codebooks,
        cb0_vocab,
        depth_vocab,
        max_hn_rows,
        eps,
        pair_cfg: manifest.pair_cfg,
        embed_tab,
        embed_rows,
        proj_w,
        proj_b,
        cos_tab,
        sin_tab,
        final_norm,
        layers,
        hn,
        xin,
        x,
        xn,
        qg,
        kg,
        vg,
        at,
        og,
        fu,
        dg,
        out_codes,
        params,
        seed,
        history,
        hrow,
        sampler,
    })
}
