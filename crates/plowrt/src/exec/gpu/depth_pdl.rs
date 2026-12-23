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
use std::sync::Arc;

use packet::inst_views::DepthAttnFoldDesc;
use plow_asset::fish_depth::{Manifest, Sampler, FOLLOW, GUIDE};

use crate::asset::devblob::DevBlob;
use crate::device::cuda::lt::{Lt, Plan};
use crate::device::cuda::{CudaBackend, CudaStream, GraphExec, KernelFn, PinnedHost};
use crate::device::{Backend, DeviceMem};
use crate::{Result, RuntimeError};

use super::pdl_common::{
    prepare_lt_pair_plans, tc_smem, PdlDispatch, PdlModule, WS16N_M16_SMEM, WS16N_M32_SMEM,
    WS16N_M48_SMEM, WS16_SMEM, WS32_SMEM, WS64_SMEM,
};
use super::{DevInst64, DevOp, FishRow, TENSOR_NONE16};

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
}

pub(super) struct DepthPdl {
    be: Arc<CudaBackend>,
    pdl_mod: Arc<PdlModule>,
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
        pdl_mod: Option<&Arc<PdlModule>>,
        lt: Option<Arc<Lt>>,
    ) -> Result<Option<Self>> {
        if !crate::config::RuntimeConfig::get().nv.depth_pdl {
            return Ok(None);
        }
        if !matches!(manifest.sampler, Sampler::Breeze | Sampler::Fish) {
            return Ok(None);
        }
        let Some(pdl_mod) = pdl_mod else {
            return Ok(None);
        };
        let Some(spec) = parse_spec(devp, blob, manifest, insts, max_rows) else {
            return Ok(None);
        };
        let pdl = pdl_mod.pdl;
        let sample_fish = pdl_mod.get_fn(be, "plow_depth_sample_fish_embed").ok();
        if matches!(spec.sampler, SamplerSpec::Fish { .. }) && sample_fish.is_none() {
            return Ok(None);
        }
        let fns = DepthFns {
            gather_rows: pdl_mod.get_fn(be, "plow_depth_gather_rows")?,
            head_small: pdl_mod.get_fn(be, "plow_depth_head_small")?,
            head_ws16: pdl_mod.opt_carve(be, "plow_depth_head_ws16"),
            head_ws32: pdl_mod.opt_carve(be, "plow_depth_head_ws32"),
            head_ws64: pdl_mod.opt_smem(be, "plow_depth_head_ws64", 98304)?,
            head_ws16n_m16: pdl_mod.opt_carve(be, "plow_depth_head_ws16n_m16"),
            head_ws16n_m32: pdl_mod.opt_smem(be, "plow_depth_head_ws16n_m32", 65536)?,
            head_ws16n_m48: pdl_mod.opt_smem(be, "plow_depth_head_ws16n_m48", 81920)?,
            head_tc: pdl_mod.get_fn(be, "plow_depth_head_tc")?,
            attn_pos01: pdl_mod.get_fn(be, "plow_depth_attn_pos01")?,
            attn_step: pdl_mod.get_fn(be, "plow_depth_attn_step")?,
            attn_step_tc: pdl_mod.opt_carve(be, "plow_depth_attn_step_tc"),
            sample_breeze: pdl_mod.get_fn(be, "plow_depth_sample_embed")?,
            sample_breeze_tc: pdl_mod.opt_carve(be, "plow_depth_sample_embed_tc"),
            sample_breeze_proj: pdl_mod.get_fn(be, "plow_depth_sample_embed_proj").ok(),
            sample_breeze_proj_tc: pdl_mod.opt_carve(be, "plow_depth_sample_embed_proj_tc"),
            sample_fish,
        };
        let has_fp8 = spec.layers.iter().any(|l| l.fp8);
        if has_fp8 && !pdl_mod.has_fp8_kernels() {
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
            && pdl_mod.has_e4m3_kernels();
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
            pdl_mod: Arc::clone(pdl_mod),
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
                let gf = &route.pdl_mod.fns;
                let total_rows = ((s.positions - 1) * *cb_size)
                    .max(s.cb0_vocab)
                    .max((s.positions - 2) * *cb_size + s.depth_vocab);
                let has_proj = s.proj_w != 0;
                let proj_ok = !has_proj || ((s.hidden_c & 255) == 0 && gf.gemm_ws16n_m32.is_some());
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
                            gf.gemm_ws16n_m32.unwrap(),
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
                            gf.rms_norm,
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
        let gf = &self.pdl_mod.fns;
        let wgmma_qkv_ok = (qd & 63) == 0
            && (kd & 63) == 0
            && (vd & 63) == 0
            && (hidden_d & 127) == 0
            && gf.qkv_wgmma[3].is_some()
            && gf.qkv_wgmma[4].is_some();
        let wgmma_glu_ok = (inter & 63) == 0
            && (hidden_d & 127) == 0
            && gf.glu_wgmma[3].is_some()
            && gf.glu_wgmma[4].is_some();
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
            if !wgmma_glu_ok && gf.silu_mul_pair.is_some() && pair_out != 0 {
                let c_stride = i64::from(rows) * i64::from(inter);
                prepare_lt_pair_plans(
                    &lt,
                    &mut self.lt_pair_plans,
                    rows,
                    inter,
                    hidden_d,
                    pair_in,
                    pair_out,
                    c_stride,
                    s.layers
                        .iter()
                        .map(|l| (l.wgate.min(l.wup), l.wgate.max(l.wup))),
                );
            }
            if !wgmma_qkv_ok && kd == vd && ((s.kg.abs_diff(s.vg)) & 1) == 0 {
                let c_stride = (s.kg.abs_diff(s.vg) >> 1) as i64;
                let c_lo = s.kg.min(s.vg);
                prepare_lt_pair_plans(
                    &lt,
                    &mut self.lt_pair_plans,
                    rows,
                    kd,
                    hidden_d,
                    pair_in,
                    c_lo,
                    c_stride,
                    s.layers.iter().filter_map(|l| {
                        ((l.wk <= l.wv) == (s.kg <= s.vg))
                            .then_some((l.wk.min(l.wv), l.wk.max(l.wv)))
                    }),
                );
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

        let has_e4m3 = self.e4m3_buf.is_some();
        let (q8_ptr, q8_sc_ptr) = self
            .e4m3_buf
            .as_ref()
            .map_or((0u64, 0u64), |b| (b.base, b.base + self.e4m3_sc_off));
        let disp = PdlDispatch {
            be,
            fns: &self.pdl_mod.fns,
            stream,
            pdl,
            lt_min_rows: 49,
            lt_plans: &self.lt_plans,
            lt_pair_plans: &self.lt_pair_plans,
            pair_buf: self.pair_buf.as_ref(),
            q8_ptr,
            q8_sc_ptr,
        };
        let launch_gemv =
            |out: u64, x: u64, w: u64, scale: u64, bias: u64, rows: u32, n: u32, k: u32| {
                disp.launch_gemv(out, x, w, scale, bias, rows, n, k)
            };
        let launch_qkv = |x: u64, l: &DepthLayer, rows: u32| {
            disp.launch_qkv(
                s.qg, s.kg, s.vg, x, l.wq, l.wk, l.wv, l.sq, l.sk, l.sv, l.fp8, rows, qd, kd, vd,
                hidden_d,
            )
        };
        let launch_glu = |x: u64, l: &DepthLayer, rows: u32| {
            disp.launch_glu(
                s.fu, x, l.wgate, l.wup, l.sg, l.su, l.fp8, rows, inter, hidden_d,
            )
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
            disp.launch_rms_norm(out, x, gamma, rows, hidden_d, eps, true)
        };

        let launch_add_norm = |xn: u64, x: u64, delta: u64, gamma: u64, rows: u32, for_q8: bool| {
            disp.launch_add_norm(xn, x, delta, gamma, rows, hidden_d, eps, for_q8)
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
    if rn0.flags != 0 || rn0.norm_offset != 0 {
        return None;
    }
    let xn_h = rn0.out;
    let x_h = rn0.x;
    let xn = req_ptr(xn_h)?;
    let x = req_ptr(x_h)?;
    let hidden_d = rn0.feat;
    let eps = f32::from_bits(rn0.eps_bits);
    let expected_scale_bits = (1.0f32 / 128.0f32.sqrt()).to_bits();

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
            if qkv.x != xn_h || qkv.k != hidden_d {
                return None;
            }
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
            if qkv.x != xn_h || qkv.k != hidden_d {
                return None;
            }
            qg = req_ptr(qkv.qg)?;
            kg = req_ptr(qkv.kg)?;
            vg = req_ptr(qkv.vg)?;
            qd = qkv.qd;
            kd = qkv.kd;
            vd = qkv.vd;
            let (sq_h, sk_h, sv_h) = qkv.fp8_scale_handles()?;
            let sq = req_ptr(sq_h)?;
            let sk = req_ptr(sk_h)?;
            let sv = req_ptr(sv_h)?;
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
            if iq.x != xn_h
                || ik.x != xn_h
                || iv.x != xn_h
                || iq.k != hidden_d
                || ik.k != hidden_d
                || iv.k != hidden_d
            {
                return None;
            }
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
            if fa.hd != 128
                || fa.scale_bits != expected_scale_bits
                || fa.v_scale != TENSOR_NONE16
                || h_q.pair_mode != 0
                || h_k.pair_mode != 0
                || (h_q.flags & !1) != 0
                || (h_k.flags & !1) != 0
            {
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
            if fa.hd != 128 || fa.scale_bits != expected_scale_bits {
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
            at = req_ptr(fa.fold_out_handle())?;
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
            if fp8 || g.bias != TENSOR_NONE16 || g.n != hidden_d || g.k != qd {
                return None;
            }
            (req_ptr(g.c)?, req_ptr(g.b)?, 0u64)
        } else if let Some(g) = o_op.as_gemv_fp8() {
            if !fp8 || g.bias != TENSOR_NONE16 || g.n != hidden_d || g.k != qd {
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
        if glu.act != 1 || glu.k != hidden_d || glu.t6 != TENSOR_NONE16 || glu.t7 != TENSOR_NONE16 {
            return None;
        }
        let dn_op = insts.get(pc + 3)?;
        let (dn_c, wdown, sd) = if let Some(g) = (dn_op.op == DevOp::Gemv as u16)
            .then(|| dn_op.as_gemm())
            .flatten()
        {
            if fp8 || g.bias != TENSOR_NONE16 || g.n != hidden_d || g.k != glu.inter {
                return None;
            }
            (req_ptr(g.c)?, req_ptr(g.b)?, 0u64)
        } else if let Some(g) = dn_op.as_gemv_fp8() {
            if !fp8 || g.bias != TENSOR_NONE16 || g.n != hidden_d || g.k != glu.inter {
                return None;
            }
            (req_ptr(g.out)?, req_ptr(g.w_fp8)?, req_ptr(g.w_scale)?)
        } else {
            return None;
        };
        let r2 = insts.get(pc + 4)?.as_add_norm()?;
        if r1.out != xn_h
            || r1.resid != x_h
            || r1.a != x_h
            || r2.out != xn_h
            || r2.resid != x_h
            || r2.a != x_h
            || r1.eps_bits != eps.to_bits()
            || r2.eps_bits != eps.to_bits()
        {
            return None;
        }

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

    let has_fp8 = layers.iter().any(|l| l.fp8);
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
        || (has_fp8 && (qd & 255) != 0)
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
