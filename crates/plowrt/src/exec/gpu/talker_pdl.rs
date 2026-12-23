//! Counter-free Hopper PDL CUDA-graph decode route for dense BF16 speech talkers
//! (`Qwen3-TTS`, `Breeze-TTS-2`, etc.).
//!
//! Strictly honours the Packet ABI: extracts every weight pointer, KV-cache pointer, RoPE table,
//! norm weight, embed table, and geometry solely through typed `packet::inst_views` overlays
//! (`as_*()`), shares `interp_sm90a_depth_pdl.cubin` (`objects.depth_pdl`), compacts active
//! `feeds` into `[0..M)` (never touching idle slots' KV cache), skips dead `lm_head`/`argmax` on
//! `step_slots_unread`, and scatters the final normalized hidden state directly to `act.hn[slot]`.

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::Arc;

use crate::asset::devblob::DevBlob;
use crate::device::cuda::lt::{Lt, Plan};
use crate::device::cuda::{CudaBackend, CudaStream, GraphExec, KernelFn, PinnedHost};
use crate::device::{Backend, DeviceMem};
use crate::{Result, RuntimeError};

use super::pdl_common::{prepare_lt_pair_plans, PdlDispatch, PdlModule};
use super::{DevInst64, DevOp, TENSOR_NONE16};

const BUCKETS: &[u32] = &[1, 2, 3, 4, 6, 8, 12, 16, 20, 24, 32, 40, 48, 64, 96, 128];

fn reject(msg: impl Into<String>) -> RuntimeError {
    RuntimeError::Rejected(format!("talker_pdl: {}", msg.into()))
}

#[derive(Clone, Copy)]
struct EmbedSpec {
    table: u64,
    cb: u64,
    codes: u64,
    nw: u64,
    vocab: u32,
    k: u32,
    cb_size: u32,
    frame_lo: u32,
    frame_rows: u32,
    mode: u32,
    div: f32,
    eps: f32,
    tok_scale: f32,
}

#[derive(Clone, Copy)]
struct TalkerLayer {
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
    cos_tab: u64,
    sin_tab: u64,
    kc: u64,
    vc: u64,
    kv_stride: u32,
    kv_mask: u32,
    window: u32,
    attn_scale: f32,
    qk_eps: f32,
    wo: u64,
    so: u64,
    bo: u64,
    post_ln: u64,
    wgate: u64,
    wup: u64,
    sg: u64,
    su: u64,
    wdown: u64,
    sd: u64,
    bd: u64,
}

struct TalkerSpec {
    hidden: u32,
    inter: u32,
    qd: u32,
    kd: u32,
    vd: u32,
    q_heads: u32,
    kv_heads: u32,
    eps: f32,
    embed: EmbedSpec,
    layers: Vec<TalkerLayer>,
    final_norm: u64,
    x: u64,
    hn: u64,
    qg: u64,
    kg: u64,
    vg: u64,
    at: u64,
    og: u64,
    fu: u64,
    dg: u64,
    max_compact_rows: u32,
}

struct TalkerFns {
    embed_frame: KernelFn,
    add_norm_scatter: KernelFn,
    add_norm_scatter_tc: Option<KernelFn>,
    attn_decode: KernelFn,
    attn_decode_tc: Option<KernelFn>,
}

pub(super) struct TalkerPdl {
    be: Arc<CudaBackend>,
    pdl_mod: Arc<PdlModule>,
    fns: TalkerFns,
    spec: TalkerSpec,
    max_bucket: u32,
    /// Contiguous device buffer holding `[slots | toks_c | pos_c]`, each `m` u32s.
    meta_dev: DeviceMem,
    meta_host: Arc<PinnedHost>,
    lt: Option<Arc<Lt>>,
    /// Scratch for `Lt::pair_plan` outputs `[2, max_bucket, inter]` + timing input `[max_bucket, hidden]`.
    pair_buf: Option<DeviceMem>,
    lt_plans: HashMap<(u32, u32, u32), Arc<Plan>>,
    lt_pair_plans: HashMap<(u32, u32, u32, i64, i64), Arc<Plan>>,
    graphs: HashMap<u32, GraphExec>,
    /// Contiguous scratch `[x8(max_bucket * max_k) | xsc(max_bucket * 4)]` for hardware FP8 MMA.
    e4m3_buf: Option<DeviceMem>,
    e4m3_sc_off: u64,
    pdl: bool,
}

impl TalkerPdl {
    pub(super) fn try_load(
        be: &Arc<CudaBackend>,
        devp: &[DeviceMem],
        blob: &DevBlob,
        kv_interleaved: bool,
        batch: usize,
        pdl_mod: Option<&Arc<PdlModule>>,
        lt: Option<Arc<Lt>>,
    ) -> Result<Option<Self>> {
        if !crate::config::RuntimeConfig::get().nv.talker_pdl {
            return Ok(None);
        }
        if kv_interleaved {
            return Ok(None);
        }
        let Some(pdl_mod) = pdl_mod else {
            return Ok(None);
        };
        let Some(prog) = blob
            .progs
            .iter()
            .find(|p| p.role.is_decode_rung())
            .or_else(|| blob.progs.last())
        else {
            return Ok(None);
        };
        let Some(spec) = parse_spec(devp, blob, &prog.insts, batch) else {
            return Ok(None);
        };
        let pdl = pdl_mod.pdl;
        let Ok(embed_frame) = pdl_mod.get_fn(be, "plow_talker_embed_frame") else {
            return Ok(None);
        };
        let Ok(attn_decode) = pdl_mod.get_fn(be, "plow_talker_attn_decode") else {
            return Ok(None);
        };
        let Ok(add_norm_scatter) = pdl_mod.get_fn(be, "plow_depth_add_norm_scatter") else {
            return Ok(None);
        };
        let fns = TalkerFns {
            embed_frame,
            add_norm_scatter,
            add_norm_scatter_tc: pdl_mod.opt_carve(be, "plow_depth_add_norm_scatter_tc"),
            attn_decode,
            attn_decode_tc: pdl_mod.opt_carve(be, "plow_talker_attn_decode_tc"),
        };
        let has_fp8 = spec.layers.iter().any(|l| l.fp8);
        if has_fp8 && !pdl_mod.has_fp8_kernels() {
            return Ok(None);
        }
        let lt = if has_fp8 { None } else { lt };
        let max_bucket = BUCKETS
            .iter()
            .copied()
            .filter(|&b| b <= spec.max_compact_rows)
            .last()
            .unwrap_or(0);
        if max_bucket == 0 {
            return Ok(None);
        }
        let meta_bytes = (max_bucket as usize) * 12;
        let meta_dev = be.alloc(0, meta_bytes as u64)?;
        let meta_host = Arc::new(be.host_alloc_pinned(meta_bytes)?);
        let pair_buf = if lt.is_some() {
            let max_pair_out = u64::from(max_bucket) * u64::from(spec.inter.max(spec.kd)) * 4;
            let max_pair_in = u64::from(max_bucket) * u64::from(spec.hidden) * 2;
            Some(be.alloc(0, max_pair_out + max_pair_in)?)
        } else {
            None
        };
        let can_e4m3 = crate::config::RuntimeConfig::get().nv.depth_fp8_tc
            && has_fp8
            && spec.layers.iter().all(|l| l.fp8)
            && (spec.hidden & 511) == 0
            && (spec.inter & 511) == 0
            && (spec.qd & 511) == 0
            && pdl_mod.has_e4m3_kernels();
        let max_k = u64::from(spec.hidden.max(spec.inter).max(spec.qd));
        let e4m3_sc_off = ((u64::from(max_bucket) * max_k) + 255) & !255;
        let e4m3_buf = if can_e4m3 {
            Some(be.alloc(0, e4m3_sc_off + u64::from(max_bucket) * 4)?)
        } else {
            None
        };
        tracing::info!(
            layers = spec.layers.len(),
            hidden = spec.hidden,
            inter = spec.inter,
            q_heads = spec.q_heads,
            kv_heads = spec.kv_heads,
            max_bucket,
            fp8 = has_fp8,
            e4m3_tc = e4m3_buf.is_some(),
            pdl,
            lt = lt.is_some(),
            "talker PDL CUDA-graph decode route ready"
        );
        let mut route = Self {
            be: Arc::clone(be),
            pdl_mod: Arc::clone(pdl_mod),
            fns,
            spec,
            max_bucket,
            meta_dev,
            meta_host,
            lt,
            pair_buf,
            lt_plans: HashMap::new(),
            lt_pair_plans: HashMap::new(),
            graphs: HashMap::new(),
            e4m3_buf,
            e4m3_sc_off,
            pdl,
        };
        {
            let warm_stream = be.stream_create()?;
            if route.lt.is_some() {
                for &m in &[48u32, 64] {
                    if m <= route.max_bucket {
                        route.prepare_lt_plans(&warm_stream, m)?;
                    }
                }
            }
            // Pre-capture all active serving buckets at load time so burst arrivals never
            // stall mid-serve on CUDA graph capture/instantiation.
            for &m in BUCKETS {
                if m <= route.max_bucket && m <= 64 {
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

    pub(super) fn supports(&self, fed: usize) -> bool {
        fed > 0 && Self::bucket(fed as u32).is_some_and(|b| b <= self.max_bucket)
    }

    fn bucket(m: u32) -> Option<u32> {
        BUCKETS.iter().copied().find(|&b| b >= m)
    }

    /// Launch compacted dense talker decode on `stream`, scattering final normalized hidden states
    /// to `act.hn[slot]` for every fed slot. Does not synchronize `stream`.
    pub(super) fn launch(
        &mut self,
        stream: &CudaStream,
        feeds: &[(usize, u32)],
        pos: &[u32],
    ) -> Result<u32> {
        let m = Self::bucket(feeds.len() as u32).ok_or_else(|| reject("batch exceeds buckets"))?;
        let n = m as usize;
        {
            let words: &mut [u32] = bytemuck::cast_slice_mut(
                Arc::get_mut(&mut self.meta_host)
                    .map(PinnedHost::as_mut_slice)
                    .ok_or_else(|| reject("meta staging transfer did not retire"))?,
            );
            for r in 0..n {
                words[r] = u32::MAX;
                words[n + r] = 0;
                words[2 * n + r] = 0;
            }
            for (r, &(slot, tok)) in feeds.iter().enumerate() {
                words[r] = slot as u32;
                words[n + r] = tok;
                words[2 * n + r] = pos[slot];
            }
        }
        let bytes = &self.meta_host.as_slice()[..n * 12];
        // SAFETY: meta_host outlives the stream synchronization before the next step rewrites it.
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
        Ok(m)
    }

    fn prepare_lt_plans(&mut self, stream: &CudaStream, m: u32) -> Result<()> {
        let Some(lt) = self.lt.clone() else {
            return Ok(());
        };
        if m < 48 {
            return Ok(());
        }
        // Drain in-flight work before load-time timing uses the shared cuBLASLt workspace.
        self.be.stream_synchronize(stream)?;
        let s = &self.spec;
        let hidden = s.hidden;
        let inter = s.inter;
        let qd = s.qd;
        let kd = s.kd;
        let vd = s.vd;
        let gf = &self.pdl_mod.fns;
        let wgmma_qkv_ok = (qd & 63) == 0
            && (kd & 63) == 0
            && (vd & 63) == 0
            && (hidden & 127) == 0
            && gf.qkv_wgmma[3].is_some()
            && gf.qkv_wgmma[4].is_some();
        let wgmma_glu_ok = (inter & 63) == 0
            && (hidden & 127) == 0
            && gf.glu_wgmma[3].is_some()
            && gf.glu_wgmma[4].is_some();
        let mut ensure_plain = |n: u32, k: u32, w: u64| -> Result<()> {
            if !self.lt_plans.contains_key(&(m, n, k)) {
                if let Ok(plan) = lt.plan(m, n, k, w, None, &[m], &[n]) {
                    self.lt_plans.insert((m, n, k), plan);
                }
            }
            Ok(())
        };
        // At M >= 48, cuBLASLt beats native PDL on Talker O/Down while WGMMA + PDL handles GLU/QKV.
        if let Some(l) = s.layers.iter().find(|l| l.bd == 0) {
            ensure_plain(hidden, inter, l.wdown)?;
        }
        if let Some(l) = s.layers.iter().find(|l| l.bo == 0) {
            ensure_plain(hidden, qd, l.wo)?;
        }
        let pair_out = self.pair_buf.as_ref().map(|b| b.base).unwrap_or(0);
        let pair_in = pair_out + u64::from(self.max_bucket) * u64::from(inter.max(kd)) * 4;
        if m >= 48 && !wgmma_glu_ok && gf.silu_mul_pair.is_some() && pair_out != 0 {
            let c_stride = i64::from(m) * i64::from(inter);
            prepare_lt_pair_plans(
                &lt,
                &mut self.lt_pair_plans,
                m,
                inter,
                hidden,
                pair_in,
                pair_out,
                c_stride,
                s.layers
                    .iter()
                    .map(|l| (l.wgate.min(l.wup), l.wgate.max(l.wup))),
            );
        }
        // QKV: fallback to cuBLASLt at M >= 48 only when WGMMA is unavailable.
        if m >= 48 && !wgmma_qkv_ok {
            if let Some(l0) = s.layers.first() {
                ensure_plain(qd, hidden, l0.wq)?;
                ensure_plain(kd, hidden, l0.wk)?;
                if vd != kd {
                    ensure_plain(vd, hidden, l0.wv)?;
                }
            }
            if kd == vd && ((s.kg.abs_diff(s.vg)) & 1) == 0 {
                let c_stride = (s.kg.abs_diff(s.vg) >> 1) as i64;
                let c_lo = s.kg.min(s.vg);
                prepare_lt_pair_plans(
                    &lt,
                    &mut self.lt_pair_plans,
                    m,
                    kd,
                    hidden,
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
        let sb = (m as u64) * 4;
        let slots_ptr = self.meta_dev.base;
        let toks_ptr = self.meta_dev.base + sb;
        let pos_ptr = self.meta_dev.base + 2 * sb;
        let hidden = s.hidden;
        let inter = s.inter;
        let qd = s.qd;
        let kd = s.kd;
        let vd = s.vd;
        let q_heads = s.q_heads;
        let kv_heads = s.kv_heads;
        let eps = s.eps;
        let n_layers = s.layers.len();

        let (q8_ptr, q8_sc_ptr) = self
            .e4m3_buf
            .as_ref()
            .map_or((0u64, 0u64), |b| (b.base, b.base + self.e4m3_sc_off));
        let disp = PdlDispatch {
            be,
            fns: &self.pdl_mod.fns,
            stream,
            pdl,
            lt_min_rows: 48,
            lt_plans: &self.lt_plans,
            lt_pair_plans: &self.lt_pair_plans,
            pair_buf: self.pair_buf.as_ref(),
            q8_ptr,
            q8_sc_ptr,
        };
        let use_e4m3 = disp.has_e4m3() && m >= 3;

        be.graph_capture(stream, || {
            // 1. Compacted EmbedFrameBf16 / Embed -> act.x[0..m)
            {
                let e = &s.embed;
                let (mut out, mut tab, mut toks, mut cb, mut codes, mut nw, mut sl) =
                    (s.x, e.table, toks_ptr, e.cb, e.codes, e.nw, slots_ptr);
                let (
                    mut m_v,
                    mut w_v,
                    mut v_v,
                    mut k_v,
                    mut cbs_v,
                    mut flo_v,
                    mut frows_v,
                    mut mod_v,
                ) = (
                    m,
                    hidden,
                    e.vocab,
                    e.k,
                    e.cb_size,
                    e.frame_lo,
                    e.frame_rows,
                    e.mode,
                );
                let (mut div_v, mut eps_v, mut ts_v) = (e.div, e.eps, e.tok_scale);
                let mut p: [*mut c_void; 18] = [
                    &mut out as *mut _ as *mut c_void,
                    &mut tab as *mut _ as *mut c_void,
                    &mut toks as *mut _ as *mut c_void,
                    &mut cb as *mut _ as *mut c_void,
                    &mut codes as *mut _ as *mut c_void,
                    &mut nw as *mut _ as *mut c_void,
                    &mut sl as *mut _ as *mut c_void,
                    &mut m_v as *mut _ as *mut c_void,
                    &mut w_v as *mut _ as *mut c_void,
                    &mut v_v as *mut _ as *mut c_void,
                    &mut k_v as *mut _ as *mut c_void,
                    &mut cbs_v as *mut _ as *mut c_void,
                    &mut flo_v as *mut _ as *mut c_void,
                    &mut frows_v as *mut _ as *mut c_void,
                    &mut mod_v as *mut _ as *mut c_void,
                    &mut div_v as *mut _ as *mut c_void,
                    &mut eps_v as *mut _ as *mut c_void,
                    &mut ts_v as *mut _ as *mut c_void,
                ];
                be.launch_kernel_pdl(f.embed_frame, m, 256, 0, &mut p, Some(stream), pdl)?;
            }
            // 2. Initial RmsNorm -> act.hn[0..m) (or fused q8 when hardware FP8 TC active)
            disp.launch_rms_norm(s.hn, s.x, s.layers[0].in_ln, m, hidden, eps, use_e4m3)?;
            // 3. Transformer layers 0..n_layers
            for (li, l) in s.layers.iter().enumerate() {
                disp.launch_qkv(
                    s.qg, s.kg, s.vg, s.hn, l.wq, l.wk, l.wv, l.sq, l.sk, l.sv, l.fp8, m, qd, kd,
                    vd, hidden,
                )?;
                {
                    let (mut at, mut kc, mut vc, mut qg, mut kg, mut vg) =
                        (s.at, l.kc, l.vc, s.qg, s.kg, s.vg);
                    let (mut qn, mut kn, mut cos, mut sin, mut sl, mut pc) =
                        (l.qn, l.kn, l.cos_tab, l.sin_tab, slots_ptr, pos_ptr);
                    let (mut m_v, mut qh_v, mut kvh_v, mut kvs_v, mut kvm_v, mut win_v) =
                        (m, q_heads, kv_heads, l.kv_stride, l.kv_mask, l.window);
                    let (mut sc_v, mut qke_v) = (l.attn_scale, l.qk_eps);
                    let mut p: [*mut c_void; 20] = [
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
                        &mut sl as *mut _ as *mut c_void,
                        &mut pc as *mut _ as *mut c_void,
                        &mut m_v as *mut _ as *mut c_void,
                        &mut qh_v as *mut _ as *mut c_void,
                        &mut kvh_v as *mut _ as *mut c_void,
                        &mut kvs_v as *mut _ as *mut c_void,
                        &mut kvm_v as *mut _ as *mut c_void,
                        &mut win_v as *mut _ as *mut c_void,
                        &mut sc_v as *mut _ as *mut c_void,
                        &mut qke_v as *mut _ as *mut c_void,
                    ];
                    be.launch_kernel_grid_pdl(
                        if m >= 3 {
                            f.attn_decode_tc.unwrap_or(f.attn_decode)
                        } else {
                            f.attn_decode
                        },
                        [kv_heads, m, 1],
                        256,
                        0,
                        &mut p,
                        Some(stream),
                        pdl,
                    )?;
                }
                disp.launch_gemv(s.og, s.at, l.wo, l.so, l.bo, m, hidden, qd)?;
                disp.launch_add_norm(s.hn, s.x, s.og, l.post_ln, m, hidden, eps, use_e4m3)?;
                disp.launch_glu(
                    s.fu, s.hn, l.wgate, l.wup, l.sg, l.su, l.fp8, m, inter, hidden,
                )?;
                disp.launch_gemv(s.dg, s.fu, l.wdown, l.sd, l.bd, m, hidden, inter)?;
                if li + 1 < n_layers {
                    let next_ln = s.layers[li + 1].in_ln;
                    disp.launch_add_norm(s.hn, s.x, s.dg, next_ln, m, hidden, eps, use_e4m3)?;
                } else {
                    // Final layer: scatter normalized hidden states directly to act.hn[slots[r]].
                    let (mut xn_dst, mut x, mut d, mut g, mut sl, mut m_v, mut h_v, mut eps_v) =
                        (s.hn, s.x, s.dg, s.final_norm, slots_ptr, m, hidden, eps);
                    let mut p: [*mut c_void; 8] = [
                        &mut xn_dst as *mut _ as *mut c_void,
                        &mut x as *mut _ as *mut c_void,
                        &mut d as *mut _ as *mut c_void,
                        &mut g as *mut _ as *mut c_void,
                        &mut sl as *mut _ as *mut c_void,
                        &mut m_v as *mut _ as *mut c_void,
                        &mut h_v as *mut _ as *mut c_void,
                        &mut eps_v as *mut _ as *mut c_void,
                    ];
                    be.launch_kernel_pdl(
                        if m >= 3 {
                            f.add_norm_scatter_tc.unwrap_or(f.add_norm_scatter)
                        } else {
                            f.add_norm_scatter
                        },
                        m,
                        128,
                        0,
                        &mut p,
                        Some(stream),
                        pdl,
                    )?;
                }
            }
            Ok(())
        })
    }
}

impl Drop for TalkerPdl {
    fn drop(&mut self) {
        for (_, g) in self.graphs.drain() {
            self.be.graph_destroy(g);
        }
    }
}

/// Extract dense talker decode topology strictly via typed `packet::inst_views` overlays.
fn parse_spec(
    devp: &[DeviceMem],
    blob: &DevBlob,
    insts: &[DevInst64],
    batch: usize,
) -> Option<TalkerSpec> {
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

    if insts.len() < 12 {
        return None;
    }

    // 1. Entry embed: EmbedFrameBf16 or plain Embed
    let (x_h, hidden, embed) = if let Some(ef) = insts[0].as_embed_frame_bf16() {
        if ef.k > 64 {
            return None;
        }
        let nw = if (ef.mode & 2) != 0 {
            req_ptr(ef.nw)?
        } else {
            0
        };
        (
            ef.out,
            ef.width,
            EmbedSpec {
                table: req_ptr(ef.table)?,
                cb: req_ptr(ef.cb)?,
                codes: req_ptr(ef.codes)?,
                nw,
                vocab: ef.vocab,
                k: ef.k,
                cb_size: ef.cb_size,
                frame_lo: ef.frame_lo,
                frame_rows: ef.frame_rows,
                mode: ef.mode,
                div: f32::from_bits(ef.div_bits),
                eps: f32::from_bits(ef.eps_bits),
                tok_scale: 1.0,
            },
        )
    } else if let Some(em) = insts[0].as_embed() {
        let vocab =
            (blob.tensors.get(usize::from(em.table))?.bytes / (u64::from(em.hidden) * 2)) as u32;
        let scale = f32::from_bits(em.scale_bits);
        (
            em.out,
            em.hidden,
            EmbedSpec {
                table: req_ptr(em.table)?,
                cb: 0,
                codes: 0,
                nw: 0,
                vocab,
                k: 0,
                cb_size: 0,
                frame_lo: 0,
                frame_rows: 0,
                mode: 0,
                div: 1.0,
                eps: 0.0,
                tok_scale: if scale == 0.0 { 1.0 } else { scale },
            },
        )
    } else {
        return None;
    };

    // 2. Initial RmsNorm
    let rn0 = insts[1].as_rms_norm()?;
    if rn0.x != x_h || rn0.feat != hidden || rn0.flags != 0 || rn0.norm_offset != 0 {
        return None;
    }
    let hn_h = rn0.out;
    let x = req_ptr(x_h)?;
    let hn = req_ptr(hn_h)?;
    let eps = f32::from_bits(rn0.eps_bits);
    let mut cur_in_ln = req_ptr(rn0.gamma)?;
    let mut final_norm = 0u64;

    // 3. Parse uniform dense BF16/W8A16 transformer layers
    let mut layers = Vec::new();
    let mut qg_h = TENSOR_NONE16;
    let mut kg_h = TENSOR_NONE16;
    let mut vg_h = TENSOR_NONE16;
    let mut at_h = TENSOR_NONE16;
    let mut og_h = TENSOR_NONE16;
    let mut fu_h = TENSOR_NONE16;
    let mut dg_h = TENSOR_NONE16;
    let mut qg = 0u64;
    let mut kg = 0u64;
    let mut vg = 0u64;
    let mut at = 0u64;
    let mut og = 0u64;
    let mut fu = 0u64;
    let mut dg = 0u64;
    let mut qd = 0u32;
    let mut kd = 0u32;
    let mut vd = 0u32;
    let mut q_heads = 0u32;
    let mut kv_heads = 0u32;
    let mut inter = 0u32;

    let mut pc = 2usize;
    while pc < insts.len() {
        let (fp8, wq, wk, wv, sq, sk, sv) = if let Some(qkv) = insts[pc].as_gemv_qkv() {
            if qkv.x != hn_h || qkv.k != hidden {
                return None;
            }
            qg_h = qkv.qg;
            kg_h = qkv.kg;
            vg_h = qkv.vg;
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
                0,
                0,
                0,
            )
        } else if let Some(qkv) = insts[pc].as_gemv_qkv_fp8() {
            if qkv.x != hn_h || qkv.k != hidden {
                return None;
            }
            qg_h = qkv.qg;
            kg_h = qkv.kg;
            vg_h = qkv.vg;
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
            insts[pc].as_gemv_fp8(),
            insts.get(pc + 1).and_then(DevInst64::as_gemv_fp8),
            insts.get(pc + 2).and_then(DevInst64::as_gemv_fp8),
        ) {
            if iq.x != hn_h
                || ik.x != hn_h
                || iv.x != hn_h
                || iq.k != hidden
                || ik.k != hidden
                || iv.k != hidden
            {
                return None;
            }
            qg_h = iq.out;
            kg_h = ik.out;
            vg_h = iv.out;
            qg = req_ptr(iq.out)?;
            kg = req_ptr(ik.out)?;
            vg = req_ptr(iv.out)?;
            qd = iq.n;
            kd = ik.n;
            vd = iv.n;
            pc += 3;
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
            break;
        };

        let h_q = insts.get(pc)?.as_head_norm_rope()?;
        let h_k = insts.get(pc + 1)?.as_head_norm_rope()?;
        let h_v = insts.get(pc + 2)?.as_head_norm_rope()?;
        let fa = insts.get(pc + 3)?.as_flash_decode()?;
        if h_q.op != DevOp::HeadNormRope as u16
            || h_k.op != DevOp::HeadNormRope as u16
            || h_v.op != DevOp::HeadNormRope as u16
            || fa.op != DevOp::FlashDecode as u16
        {
            return None;
        }
        if fa.hd != 128
            || fa.v_scale != TENSOR_NONE16
            || h_q.hd != 128
            || h_k.hd != 128
            || h_v.hd != 128
            || h_q.pair_mode != 0
            || h_k.pair_mode != 0
            || (h_q.flags & !1) != 0
            || (h_k.flags & !1) != 0
            || (h_v.flags & 1) == 0
            || h_q.cos != h_k.cos
            || h_q.sin != h_k.sin
        {
            return None;
        }
        let qn = if (h_q.flags & 1) != 0 {
            0
        } else {
            ptr(h_q.gamma)?
        };
        let kn = if (h_k.flags & 1) != 0 {
            0
        } else {
            ptr(h_k.gamma)?
        };
        let cos_tab = req_ptr(h_q.cos)?;
        let sin_tab = req_ptr(h_q.sin)?;
        let kc = req_ptr(fa.k)?;
        let vc = req_ptr(fa.v)?;
        q_heads = fa.n_head;
        kv_heads = fa.n_kv_head;
        let kv_stride = fa.kv_stride;
        let kv_mask = h_k.kv_mask;
        let window = fa.window;
        let attn_scale = f32::from_bits(fa.scale_bits);
        let qk_eps = f32::from_bits(h_q.eps_bits);
        pc += 4;
        if insts.get(pc).and_then(DevInst64::as_flash_merge).is_some() {
            pc += 1;
        }

        let o_op = insts.get(pc)?;
        let (o_a_h, o_c_h, o_a, o_c, wo, so, bo) = if let Some(g) = (o_op.op == DevOp::Gemv as u16)
            .then(|| o_op.as_gemm())
            .flatten()
        {
            if fp8 || g.n != hidden || g.k != qd {
                return None;
            }
            (
                g.a,
                g.c,
                req_ptr(g.a)?,
                req_ptr(g.c)?,
                req_ptr(g.b)?,
                0u64,
                ptr(g.bias)?,
            )
        } else if let Some(g) = o_op.as_gemv_fp8() {
            if !fp8 || g.n != hidden || g.k != qd {
                return None;
            }
            (
                g.x,
                g.out,
                req_ptr(g.x)?,
                req_ptr(g.out)?,
                req_ptr(g.w_fp8)?,
                req_ptr(g.w_scale)?,
                ptr(g.bias)?,
            )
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
        if glu.act != 1 || glu.k != hidden || glu.t6 != TENSOR_NONE16 || glu.t7 != TENSOR_NONE16 {
            return None;
        }
        let dn_op = insts.get(pc + 3)?;
        let (dn_c_h, dn_c, wdown, sd, bd) = if let Some(g) = (dn_op.op == DevOp::Gemv as u16)
            .then(|| dn_op.as_gemm())
            .flatten()
        {
            if fp8 || g.n != hidden || g.k != glu.inter {
                return None;
            }
            (g.c, req_ptr(g.c)?, req_ptr(g.b)?, 0u64, ptr(g.bias)?)
        } else if let Some(g) = dn_op.as_gemv_fp8() {
            if !fp8 || g.n != hidden || g.k != glu.inter {
                return None;
            }
            (
                g.out,
                req_ptr(g.out)?,
                req_ptr(g.w_fp8)?,
                req_ptr(g.w_scale)?,
                ptr(g.bias)?,
            )
        } else {
            return None;
        };
        let r2 = insts.get(pc + 4)?.as_add_norm()?;
        if r1.out != hn_h
            || r1.resid != x_h
            || r1.a != x_h
            || r2.out != hn_h
            || r2.resid != x_h
            || r2.a != x_h
            || r1.eps_bits != eps.to_bits()
            || r2.eps_bits != eps.to_bits()
        {
            return None;
        }

        at_h = o_a_h;
        og_h = o_c_h;
        fu_h = glu.fu;
        dg_h = dn_c_h;
        at = o_a;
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

        layers.push(TalkerLayer {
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
            cos_tab,
            sin_tab,
            kc,
            vc,
            kv_stride,
            kv_mask,
            window,
            attn_scale,
            qk_eps,
            wo,
            so,
            bo,
            post_ln,
            wgate,
            wup,
            sg,
            su,
            wdown,
            sd,
            bd,
        });
        cur_in_ln = next_ln;
        final_norm = next_ln;
        pc += 5;
    }

    // Reject hybrid/non-uniform packets: instructions past the last dense layer must be decode-tail ops only.
    for tail in &insts[pc..] {
        let op = tail.op;
        if op != DevOp::Gemv as u16
            && op != DevOp::GemvFp8 as u16
            && op != DevOp::GemvF32Out as u16
            && op != DevOp::GemvArgmax as u16
            && op != DevOp::SoftCap as u16
            && op != DevOp::Argmax as u16
            && op != DevOp::ArgmaxFin as u16
            && op != DevOp::Nop as u16
        {
            return None;
        }
    }

    let has_fp8 = layers.iter().any(|l| l.fp8);
    let q_per_kv = if kv_heads > 0 { q_heads / kv_heads } else { 0 };
    if layers.is_empty()
        || kv_heads == 0
        || q_heads % kv_heads != 0
        || !matches!(q_per_kv, 1 | 2 | 4)
        || qd != q_heads * 128
        || kd != kv_heads * 128
        || vd != kv_heads * 128
        || (has_fp8 && (qd & 255) != 0)
        || hidden % 256 != 0
        || inter % 256 != 0
    {
        return None;
    }

    // Verify all compacted scratch buffers hold at least `max_compact_rows` rows.
    let rows_cap = |h: u16, cols: u32| -> u32 {
        blob.tensors
            .get(usize::from(h))
            .map_or(0, |t| (t.bytes / (u64::from(cols) * 2)) as u32)
    };
    let max_compact_rows = (batch as u32)
        .min(rows_cap(x_h, hidden))
        .min(rows_cap(hn_h, hidden))
        .min(rows_cap(qg_h, qd))
        .min(rows_cap(kg_h, kd))
        .min(rows_cap(vg_h, vd))
        .min(rows_cap(at_h, qd))
        .min(rows_cap(og_h, hidden))
        .min(rows_cap(fu_h, inter))
        .min(rows_cap(dg_h, hidden));
    if max_compact_rows == 0 {
        return None;
    }

    Some(TalkerSpec {
        hidden,
        inter,
        qd,
        kd,
        vd,
        q_heads,
        kv_heads,
        eps,
        embed,
        layers,
        final_norm,
        x,
        hn,
        qg,
        kg,
        vg,
        at,
        og,
        fu,
        dg,
        max_compact_rows,
    })
}
