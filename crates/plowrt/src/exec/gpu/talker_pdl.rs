//! Counter-free Hopper PDL CUDA-graph decode route for dense BF16 speech talkers
//! (`Qwen3-TTS`, `Breeze-TTS-2`, etc.).
//!
//! Strictly honours the Packet ABI: extracts every weight pointer, KV-cache pointer, RoPE table,
//! norm weight, embed table, and geometry solely through typed `packet::inst_views` overlays
//! (`as_*()`), shares `interp_<arch>_depth_pdl.cubin` (`objects.depth_pdl`), compacts active
//! `feeds` into `[0..M)` (never touching idle slots' KV cache), skips dead `lm_head`/`argmax` on
//! `step_slots_unread`, and scatters the final normalized hidden state directly to `act.hn[slot]`.

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::Arc;

use crate::asset::devblob::DevBlob;
use crate::device::cuda::lt::{Lt, Plan};
use crate::device::cuda::{CudaBackend, CudaStream, GraphExec, KernelFn, PinnedHost};
use crate::device::{Backend, DeviceMem};
use crate::exec::pdl_spec::{
    bucket_for, max_bucket_for, parse_talker_spec, TalkerSpec, BUCKETS,
};
use crate::{Result, RuntimeError};

use super::pdl_common::{prepare_lt_pair_plans, PdlDispatch, PdlModule};

fn reject(msg: impl Into<String>) -> RuntimeError {
    RuntimeError::Rejected(format!("talker_pdl: {}", msg.into()))
}

struct TalkerFns {
    embed_frame: KernelFn,
    add_norm_scatter: KernelFn,
    add_norm_scatter_tc: Option<KernelFn>,
    scatter_bf16: Option<KernelFn>,
    attn_decode: KernelFn,
    attn_decode_tc: Option<KernelFn>,
}

pub(super) struct TalkerPdl {
    be: Arc<CudaBackend>,
    pdl_mod: Arc<PdlModule>,
    fns: TalkerFns,
    spec: TalkerSpec,
    max_bucket: u32,
    emit_logits: bool,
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
        emit_logits: bool,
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
        let bases: Vec<u64> = devp.iter().map(|m| m.base).collect();
        let lens: Vec<u64> = devp.iter().map(|m| m.len).collect();
        let Some(spec) = parse_talker_spec(&bases, &lens, blob, &prog.insts, batch) else {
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
            scatter_bf16: pdl_mod.get_fn(be, "plow_talker_scatter_bf16").ok(),
            attn_decode,
            attn_decode_tc: pdl_mod.opt_carve(be, "plow_talker_attn_decode_tc"),
        };
        if emit_logits && (spec.lm_head.is_none() || fns.scatter_bf16.is_none()) {
            return Ok(None);
        }
        let has_fp8 = spec.layers.iter().any(|l| l.fp8)
            || (emit_logits && spec.lm_head.is_some_and(|h| h.scale != 0));
        if has_fp8 && !pdl_mod.has_fp8_kernels() {
            return Ok(None);
        }
        let lt = if has_fp8 { None } else { lt };
        let max_bucket = max_bucket_for(spec.max_compact_rows);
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
            emit_logits,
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
            emit_logits,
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
                for &m in BUCKETS {
                    if m >= 48 && m <= route.max_bucket {
                        route.prepare_lt_plans(&warm_stream, m)?;
                    }
                }
            }
            // Pre-capture all active serving buckets at load time so burst arrivals never stall
            // mid-serve on CUDA graph capture/instantiation.
            for &m in BUCKETS {
                if m <= route.max_bucket {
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

    pub(super) fn emits_logits(&self) -> bool {
        self.emit_logits
    }

    fn bucket(m: u32) -> Option<u32> {
        bucket_for(m)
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
        // Build any uncached graph BEFORE mutating `meta_host` or submitting async H2D DMA.
        if !self.graphs.contains_key(&m) {
            self.prepare_lt_plans(stream, m)?;
            let graph = self.capture_graph(stream, m)?;
            self.graphs.insert(m, graph);
        }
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
                } else if self.emit_logits {
                    let h = s.lm_head.expect("validated at load");
                    let scatter = f.scatter_bf16.expect("validated at load");
                    disp.launch_add_norm(s.og, s.x, s.dg, s.final_norm, m, hidden, eps, false)?;
                    {
                        let (mut dst, mut src, mut sl, mut m_v, mut cols_v) =
                            (s.hn, s.og, slots_ptr, m, hidden);
                        let mut p: [*mut c_void; 5] = [
                            &mut dst as *mut _ as *mut c_void,
                            &mut src as *mut _ as *mut c_void,
                            &mut sl as *mut _ as *mut c_void,
                            &mut m_v as *mut _ as *mut c_void,
                            &mut cols_v as *mut _ as *mut c_void,
                        ];
                        be.launch_kernel_pdl(scatter, m, 256, 0, &mut p, Some(stream), pdl)?;
                    }
                    disp.launch_gemv(s.fu, s.og, h.w, h.scale, h.bias, m, h.n, hidden)?;
                    {
                        let (mut dst, mut src, mut sl, mut m_v, mut cols_v) =
                            (h.out, s.fu, slots_ptr, m, h.n);
                        let mut p: [*mut c_void; 5] = [
                            &mut dst as *mut _ as *mut c_void,
                            &mut src as *mut _ as *mut c_void,
                            &mut sl as *mut _ as *mut c_void,
                            &mut m_v as *mut _ as *mut c_void,
                            &mut cols_v as *mut _ as *mut c_void,
                        ];
                        be.launch_kernel_pdl(scatter, m, 256, 0, &mut p, Some(stream), pdl)?;
                    }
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
