use super::*;

impl GpuEngine {
    /// Download row `b` of the `[B][vocab]` logits (bf16 → f32) into `out`.
    /// Used when the request wants stochastic sampling; the greedy path
    /// consumes the device argmax without ever moving the row. Prefill writes
    /// its logits to row 0 regardless of the slot (lm_head M == 1).
    /// OpenAI logprobs of logits row `b` on device (`plow_logprob_stats`): `out[..3 + 2k]` =
    /// `[logsumexp, row[tok], inexact, top-k ids (u32 bits), their logits]`. `Ok(false)` when the
    /// sampler object has no such kernel.
    pub fn logprob_stats(
        &mut self,
        b: usize,
        tok: u32,
        k: u32,
        out: &mut [f32; LOGPROB_STATS_MAX],
    ) -> Result<bool> {
        let Some((f, dev, threads)) = self
            .sampler
            .as_ref()
            .and_then(|s| s.lp.as_ref().map(|(f, d)| (*f, d.base, s.threads)))
        else {
            return Ok(false);
        };
        if b >= self.batch || tok as usize >= self.vocab || 3 + 2 * k as usize > LOGPROB_STATS_MAX {
            return Err(RuntimeError::Rejected(format!(
                "logprob_stats: row {b} tok {tok} k {k} out of range"
            )));
        }
        let mut a_logits = self.devp[self.t_logits].base;
        let mut a_out = dev;
        let (mut a_row, mut a_tok, mut a_v, mut a_k) = (b as u32, tok, self.vocab as u32, k);
        let mut a = [
            &mut a_logits as *mut u64 as *mut std::ffi::c_void,
            &mut a_out as *mut u64 as *mut std::ffi::c_void,
            &mut a_row as *mut u32 as *mut std::ffi::c_void,
            &mut a_tok as *mut u32 as *mut std::ffi::c_void,
            &mut a_v as *mut u32 as *mut std::ffi::c_void,
            &mut a_k as *mut u32 as *mut std::ffi::c_void,
        ];
        self.be
            .launch_kernel(f, 1, threads, 0, &mut a, Some(&self.stream))?;
        self.be.stream_synchronize(&self.stream)?;
        let n = 3 + 2 * k as usize;
        let mut raw = [0u8; LOGPROB_STATS_MAX * 4];
        self.be.memcpy_dtoh(&mut raw[..n * 4], dev)?;
        for (o, c) in out.iter_mut().zip(raw[..n * 4].chunks_exact(4)) {
            *o = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
        }
        Ok(true)
    }

    /// [`Self::logprob_stats`] for every request of a step in one launch and one readback:
    /// `reqs[i] = (logits row, token, k)`, `out[i]` its statistics. `Ok(false)` when the sampler
    /// object has no `plow_logprob_stats_rows`.
    pub fn logprob_stats_rows(
        &mut self,
        reqs: &[(u32, u32, u32)],
        out: &mut Vec<[f32; LOGPROB_STATS_MAX]>,
    ) -> Result<bool> {
        out.clear();
        let (batch, vocab) = (self.batch, self.vocab);
        let Some((threads, lp)) = self
            .sampler
            .as_mut()
            .and_then(|s| Some((s.threads, s.lp_rows.as_mut()?)))
        else {
            return Ok(false);
        };
        if reqs.is_empty() {
            return Ok(true);
        }
        if reqs.len() > batch
            || reqs.iter().any(|&(row, tok, k)| {
                row as usize >= batch
                    || tok as usize >= vocab
                    || 3 + 2 * k as usize > LOGPROB_STATS_MAX
            })
        {
            return Err(RuntimeError::Rejected(
                "logprob_stats_rows: request out of range".into(),
            ));
        }
        let n = reqs.len();
        {
            let req: &mut [u32] = bytemuck::cast_slice_mut(&mut lp.req.as_mut_slice()[..n * 12]);
            for (dst, &(row, tok, k)) in req.chunks_exact_mut(3).zip(reqs) {
                dst.copy_from_slice(&[row, tok, k]);
            }
        }
        let mut a_logits = self.devp[self.t_logits].base;
        let (mut a_out, mut a_req, mut a_ids) = (lp.d_out.base, lp.d_req.base, 0u64);
        let (mut a_v, mut a_stride) = (vocab as u32, LOGPROB_STATS_MAX as u32);
        let mut a = [
            &mut a_logits as *mut u64 as *mut std::ffi::c_void,
            &mut a_out as *mut u64 as *mut std::ffi::c_void,
            &mut a_req as *mut u64 as *mut std::ffi::c_void,
            &mut a_ids as *mut u64 as *mut std::ffi::c_void,
            &mut a_v as *mut u32 as *mut std::ffi::c_void,
            &mut a_stride as *mut u32 as *mut std::ffi::c_void,
        ];
        // SAFETY: both pinned slabs live on self past the synchronize below.
        unsafe {
            self.be
                .memcpy_htod_async(lp.d_req.base, &lp.req.as_slice()[..n * 12], &self.stream)?;
            self.be
                .launch_kernel(lp.f, n as u32, threads, 0, &mut a, Some(&self.stream))?;
            self.be.memcpy_dtoh_async(
                &mut lp.out.as_mut_slice()[..n * LOGPROB_STATS_MAX * 4],
                lp.d_out.base,
                &self.stream,
            )?;
        }
        self.be.stream_synchronize(&self.stream)?;
        let got: &[f32] = bytemuck::cast_slice(&lp.out.as_slice()[..n * LOGPROB_STATS_MAX * 4]);
        out.extend(got.chunks_exact(LOGPROB_STATS_MAX).map(|c| {
            let mut row = [0f32; LOGPROB_STATS_MAX];
            row.copy_from_slice(c);
            row
        }));
        Ok(true)
    }

    pub fn logits_row(&mut self, b: usize, out: &mut Vec<f32>) -> Result<()> {
        if b >= self.batch {
            return Err(RuntimeError::Rejected(format!(
                "slot {b} out of range (engine batch {})",
                self.batch
            )));
        }
        self.logits_raw.resize(self.vocab * 2, 0);
        self.be.download(
            &self.devp[self.t_logits],
            (b * self.vocab * 2) as u64,
            &mut self.logits_raw,
        )?;
        out.clear();
        out.resize(self.vocab, 0.0);
        bf16_to_f32_slice(&self.logits_raw, out);
        Ok(())
    }

    /// Handle (blob tensor index, = `devp` index) of the tensor named `name`,
    /// or `None`. Block-harness accessor; not a hot path.
    pub fn handle_of(&self, name: &str) -> Option<usize> {
        self.tensor_names.iter().position(|n| n == name)
    }

    pub fn kv_cache_for(&self, name: &str) -> Option<&plow_asset::live_kv::Cache> {
        let handle = u16::try_from(self.handle_of(name)?).ok()?;
        self.kv_image
            .as_ref()?
            .caches
            .iter()
            .find(|cache| cache.pair.contains(&handle))
    }

    /// DIAGNOSTIC (`PLOW_NV_DUMP_KV=<dir>`): write slot `b`'s KV to `<dir>/<n>-<tag>-s<b>.kv`
    /// with a JSON index: full-layer K/V and scales over rows `[0, rows)` per head (rows past it
    /// may be unmapped under VMM), the slot's whole sliding rings and ring scales.
    pub(crate) fn dump_slot_kv(&self, b: usize, tag: &str, rows: u32) {
        static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let (Some(dir), Some(g)) = (
            RuntimeConfig::get().nv.nv_dump_kv.as_ref(),
            self.dump_kv_geo.as_ref(),
        ) else {
            return;
        };
        let n = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let stem = dir.join(format!("{n:05}-{tag}-s{b}"));
        let dumped = (|| -> Result<serde_json::Value> {
            self.be.stream_synchronize(&self.stream)?;
            let mut data = Vec::new();
            let mut index = Vec::new();
            let groups = [
                (&g.full_layers, g.kv_heads_full, true),
                (&g.slide_layers, g.kv_heads_slide, false),
            ];
            for (layers, kvh, full) in groups {
                for &l in layers {
                    for t in ["k", "v", "k_scale", "v_scale"] {
                        let name = format!("kv.{l}.{t}");
                        let Some(i) = self.handle_of(&name) else {
                            continue;
                        };
                        let slot = self.devp[i].len / self.batch as u64;
                        let head = slot / u64::from(kvh);
                        let fp8 = self.handle_of(&format!("kv.{l}.k_scale")).is_some();
                        let row = match (t.ends_with("scale"), fp8) {
                            (true, _) => 4,
                            (false, true) => u64::from(g.head_dim_full),
                            (false, false) => 2 * u64::from(g.head_dim_full),
                        };
                        let take = if full {
                            (u64::from(rows) * row).min(head)
                        } else {
                            head
                        };
                        for h in 0..u64::from(kvh) {
                            let mut buf = vec![0u8; take as usize];
                            self.be.download(
                                &self.devp[i],
                                b as u64 * slot + h * head,
                                &mut buf,
                            )?;
                            index.push(serde_json::json!({
                                "name": name, "head": h, "offset": data.len(), "bytes": take,
                                "head_bytes": head, "full": full,
                            }));
                            data.extend_from_slice(&buf);
                        }
                    }
                }
            }
            std::fs::write(stem.with_extension("kv"), &data)
                .map_err(|e| RuntimeError::Rejected(e.to_string()))?;
            Ok(serde_json::json!({
                "tag": tag, "seq": n, "slot": b, "rows": rows, "pos": self.pos[b],
                "attached": self.vmm_attached[b], "max_ctx": self.max_ctx,
                "tokens": self.seq_tokens[b], "window": g.window, "segments": index,
            }))
        })();
        match dumped {
            Ok(meta) => {
                if let Err(e) = std::fs::write(stem.with_extension("json"), meta.to_string()) {
                    tracing::warn!(error = %e, "PLOW_NV_DUMP_KV index write failed");
                }
            }
            Err(e) => tracing::warn!(error = %e, slot = b, tag, "PLOW_NV_DUMP_KV dump failed"),
        }
    }

    /// DIAGNOSTIC (`PLOW_NV_DUMP_ACT`, see the knob): partial chains `0..=seg(pc)` of a packed
    /// launch, each followed by a dump of the matching request's activation rows. Every partial
    /// chain restarts at the embedding, so the full chain that follows recomputes the same state.
    /// Prompt lengths may be comma-separated; dumps include all real rows and their request spans.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn dump_prefill_acts(
        &mut self,
        bi: usize,
        arg: DevProgram,
        f_pf: KernelFn,
        reqs: &[PackedTokenReq<'_>],
        total: usize,
        tc: usize,
        ctr_base: u64,
        ctr_bytes: usize,
    ) -> Result<()> {
        let rt = RuntimeConfig::get();
        let (Some(dir), Some(spec)) = (rt.nv.nv_dump_kv.as_ref(), rt.nv.nv_dump_act.as_ref())
        else {
            return Ok(());
        };
        let Some((len, pcs)) = spec.split_once(':') else {
            return Ok(());
        };
        let Some(lengths) = len
            .split(',')
            .map(|s| s.trim().parse::<usize>().ok())
            .collect::<Option<Vec<_>>>()
        else {
            return Ok(());
        };
        let mut q0 = 0usize;
        let Some(r) = reqs.iter().find(|r| {
            q0 += r.tokens.len();
            lengths.contains(&r.prompt_len)
        }) else {
            return Ok(());
        };
        let len = r.prompt_len;
        let (row0, rows) = (q0 - r.tokens.len(), r.tokens.len());
        let mut packed_row = 0;
        let requests: Vec<_> = reqs.iter().map(|r| {
            let row = packed_row;
            packed_row += r.tokens.len();
            serde_json::json!({"slot": r.slot, "row0": row, "rows": r.tokens.len(), "c0": r.c0, "prompt_len": r.prompt_len})
        }).collect();
        let max_t = self.prefill.iter().map(|b| b.t as u64).max().unwrap_or(1);
        for pc in pcs.split(',').filter_map(|p| p.parse::<usize>().ok()) {
            let Some(seg) = self.prefill[bi]
                .segment_sites
                .iter()
                .position(|sites| sites.iter().any(|&(i, _)| i == pc))
            else {
                tracing::warn!(
                    pc,
                    bucket = bi,
                    "PLOW_NV_DUMP_ACT: no segment holds this pc"
                );
                continue;
            };
            self.be
                .memset_d8_async(ctr_base, 0, ctr_bytes, &self.stream)?;
            self.pf_seg_window = Some(0..seg + 1);
            let chain = self.launch_prefill_chain(bi, arg, f_pf, r.slot, r.c0, total, tc, true);
            self.pf_seg_window = None;
            chain?;
            let mut data = Vec::new();
            let mut index = Vec::new();
            for name in [
                "act.x",
                "act.hn",
                "act.q",
                "act.at",
                "act.og",
                "act.dg",
                "act.moe.h1",
                "act.moe.xn2",
                "act.moe.comb",
                // {u32 expert, f32 gate} x top-k per row: real routing for block rooflines
                // (scripts/bench/router_table.py).
                "act.moe.table",
            ] {
                let Some(i) = self.handle_of(name) else {
                    continue;
                };
                // All real rows at the tensor's widest stride: a layer narrower than
                // the tensor's row width packs its rows densely.
                let row_bytes = self.devp[i].len / max_t;
                let mut buf = vec![0u8; (row_bytes * total as u64) as usize];
                self.be.download(&self.devp[i], 0, &mut buf)?;
                index.push(serde_json::json!({
                    "name": name, "offset": data.len(), "row_bytes": row_bytes, "rows": rows,
                }));
                data.extend_from_slice(&buf);
            }
            let stem = dir.join(format!("act-p{len}-pc{pc}-c{}", r.c0));
            std::fs::write(stem.with_extension("bin"), &data)
                .map_err(|e| RuntimeError::Rejected(e.to_string()))?;
            let meta = serde_json::json!({
                "prompt_len": len, "pc": pc, "segment": seg, "segment_sites": self.prefill[bi].segment_sites[seg],
                "bucket_t": self.prefill[bi].t, "c0": r.c0, "rows": rows, "row0": row0, "tensors": index,
                "capture_rows": total, "packed_requests": &requests,
            });
            std::fs::write(stem.with_extension("json"), meta.to_string())
                .map_err(|e| RuntimeError::Rejected(e.to_string()))?;
        }
        self.be
            .memset_d8_async(ctr_base, 0, ctr_bytes, &self.stream)
    }

    /// Library prefill attention launches of every engine in this process (served, fallback);
    /// `None` when none loaded the route. For the shutdown audit line.
    pub fn library_attention_process_launches() -> Option<(u64, u64)> {
        lib_attention::process_launch_counts()
    }

    /// Library prefill attention launches since load: (served by the library, fell back to the
    /// native role). `None` when the packet declares no library route.
    pub fn library_attention_launches(&self) -> Option<(u64, u64)> {
        self.lib_attention.as_ref().map(|lib| lib.launch_counts())
    }

    /// Read a named tensor as raw bytes for diagnostics.
    pub fn read_tensor(&self, name: &str, dst: &mut [u8]) -> Result<()> {
        let i = self.handle_of(name).ok_or_else(|| {
            RuntimeError::Rejected(format!("no tensor named {name:?} in the blob"))
        })?;
        self.be.download(&self.devp[i], 0, dst)
    }

    /// Read a byte range from a named tensor for block-harness diagnostics.
    pub fn read_tensor_range(&self, name: &str, offset: u64, dst: &mut [u8]) -> Result<()> {
        let i = self.handle_of(name).ok_or_else(|| {
            RuntimeError::Rejected(format!("no tensor named {name:?} in the blob"))
        })?;
        let end = offset
            .checked_add(dst.len() as u64)
            .ok_or_else(|| RuntimeError::Rejected("tensor read range overflow".into()))?;
        if end > self.devp[i].len {
            return Err(RuntimeError::Rejected(format!(
                "read_tensor_range {name}: range {offset}..{end} exceeds {} bytes",
                self.devp[i].len
            )));
        }
        self.be.download(&self.devp[i], offset, dst)
    }

    /// Write raw bytes into a named tensor at `offset` (host-owned pipeline inputs: embedding
    /// overlay rows, per-slot scalars). Synchronous with respect to the engine stream.
    pub fn write_tensor(&mut self, name: &str, offset: u64, src: &[u8]) -> Result<()> {
        let i = self.handle_of(name).ok_or_else(|| {
            RuntimeError::Rejected(format!("no tensor named {name:?} in the blob"))
        })?;
        let end = offset
            .checked_add(src.len() as u64)
            .ok_or_else(|| RuntimeError::Rejected("tensor write range overflow".into()))?;
        if end > self.devp[i].len {
            return Err(RuntimeError::Rejected(format!(
                "write_tensor {name}: range {offset}..{end} exceeds {} bytes",
                self.devp[i].len
            )));
        }
        self.be.upload(&self.devp[i], offset, src)?;
        // Pageable H2D can return before DMA completes; kernels use a nonblocking stream.
        self.be.synchronize()
    }

    /// [`Self::write_tensor`] in the engine's stream order: retires before this returns and before
    /// any later launch, without the context-wide synchronize (an encoder on another stream of
    /// the device keeps running).
    pub fn write_tensor_ordered(&mut self, name: &str, offset: u64, src: &[u8]) -> Result<()> {
        let i = self.handle_of(name).ok_or_else(|| {
            RuntimeError::Rejected(format!("no tensor named {name:?} in the blob"))
        })?;
        if offset
            .checked_add(src.len() as u64)
            .is_none_or(|end| end > self.devp[i].len)
        {
            return Err(RuntimeError::Rejected(format!(
                "write_tensor_ordered {name}: range exceeds the tensor"
            )));
        }
        // SAFETY: the range is inside the allocation (checked above) and `src` outlives the
        // stream synchronize below.
        unsafe {
            self.be
                .memcpy_htod_async(self.devp[i].base + offset, src, &self.stream)?
        };
        self.be.stream_synchronize(&self.stream)
    }

    /// Byte size of a named tensor's device allocation.
    pub fn tensor_bytes(&self, name: &str) -> Option<u64> {
        self.handle_of(name).map(|i| self.devp[i].len)
    }

    /// Download an activation tensor by name as f32 (bf16 → f32, the same
    /// widening [`Self::logits_row`] does). Length = the tensor's byte size / 2
    /// (bf16). Used by the block harness to read `act.x` out. Not a hot path.
    pub fn download_activation(&self, name: &str) -> Result<Vec<f32>> {
        let i = self.handle_of(name).ok_or_else(|| {
            RuntimeError::Rejected(format!("no tensor named {name:?} in the blob"))
        })?;
        let bytes = self.devp[i].len as usize;
        let mut raw = vec![0u8; bytes];
        self.be.download(&self.devp[i], 0, &mut raw)?;
        let mut out = vec![0.0f32; bytes / 2];
        bf16_to_f32_slice(&raw, &mut out);
        Ok(out)
    }

    /// Move planned head KV rows from a source buffer into this engine's device slots.
    pub(crate) fn write_kv_rows<'a>(
        &self,
        plan: &[crate::exec::kv_handoff::CopySpan],
        src: impl Fn(&crate::exec::kv_handoff::CopySpan) -> Result<&'a [u8]>,
    ) -> Result<u64> {
        let mut moved = 0u64;
        for span in plan {
            let dst = self.devp.get(span.handle).ok_or_else(|| {
                RuntimeError::Device(format!(
                    "head handoff names tensor {}, past this packet's {}",
                    span.handle,
                    self.devp.len()
                ))
            })?;
            let end = span
                .dst_off
                .checked_add(span.bytes)
                .ok_or_else(|| RuntimeError::Device("head handoff span overflows".into()))?;
            if end > dst.len {
                return Err(RuntimeError::Device(format!(
                    "head handoff writes {}+{} of `{}`, which holds {} bytes",
                    span.dst_off, span.bytes, self.tensor_names[span.handle], dst.len
                )));
            }
            let bytes = src(span)?;
            if bytes.len() as u64 != span.bytes {
                return Err(RuntimeError::Device(format!(
                    "head handoff source for `{}` is {} bytes, plan says {}",
                    self.tensor_names[span.handle],
                    bytes.len(),
                    span.bytes
                )));
            }
            crate::exec::device_api::EngineDevice::upload(&*self.be, dst, span.dst_off, bytes)?;
            moved += span.bytes;
        }
        Ok(moved)
    }

    /// Upload an f32 slice into a bf16 activation tensor by name (f32 → bf16 by
    /// truncating the low 16 mantissa bits, `(bits >> 16) as u16`). Used by the
    /// block harness to feed `act.x` in. Not a hot path.
    pub fn upload_activation(&mut self, name: &str, data: &[f32]) -> Result<()> {
        let i = self.handle_of(name).ok_or_else(|| {
            RuntimeError::Rejected(format!("no tensor named {name:?} in the blob"))
        })?;
        let cap = self.devp[i].len as usize / 2;
        if data.len() > cap {
            return Err(RuntimeError::Rejected(format!(
                "upload_activation {name}: {} f32 > tensor capacity {cap} bf16",
                data.len()
            )));
        }
        let mut bytes = Vec::with_capacity(data.len() * 2);
        for &v in data {
            let h = (v.to_bits() >> 16) as u16;
            bytes.extend_from_slice(&h.to_le_bytes());
        }
        self.be.upload(&self.devp[i], 0, &bytes)?;
        // Pageable H2D can return before DMA completes; kernels use a nonblocking stream.
        self.be.synchronize()?;
        Ok(())
    }

    /// Skip every decode instruction at or past `limit` (profiling by instruction caps: the
    /// marginal step time of instruction i is time(limit = i + 1) - time(limit = i)).
    /// `active_slots` describes occupied slots 0..active_slots in the benchmark.
    pub fn set_debug_max_inst(&self, limit: u32, active_slots: usize) -> Result<bool> {
        if active_slots == 0 || active_slots > self.batch() {
            return Err(RuntimeError::Rejected(
                "invalid instruction-cap active slot count".into(),
            ));
        }
        if limit != u32::MAX && self.decode_contexts.is_some() {
            return Err(RuntimeError::Rejected(
                "instruction caps do not cover context-specific decode objects".into(),
            ));
        }
        // External routes do not consult the interpreter's instruction-cap global.
        let rung = self.decode_rung(active_slots - 1);
        if limit != u32::MAX
            && rung.map_or_else(
                || {
                    self.cublaslt_decode.iter().any(Option::is_some)
                        || self.moe_lt_decode
                        || self.routed_decode.is_some()
                },
                |index| self.decode_rungs[index].library.is_some(),
            )
        {
            return Err(RuntimeError::Rejected(
                "instruction caps cannot profile library-routed decode; use segment kernel timing"
                    .into(),
            ));
        }
        for gw in self.gemv_wide_modules.iter().flatten() {
            self.be
                .module_global_set_u32(gw.module(), "plow_debug_max_inst_gw", limit)?;
        }
        self.be
            .module_global_set_u32(&self.module, "plow_debug_max_inst", limit)
    }

    /// [`Self::set_debug_max_inst`] for the depth stage alone: its programs run in the interpreter
    /// objects whatever route serves the backbone rung, so a library-routed backbone does not
    /// refuse the cap. The caller steps only the depth stage while a cap is set.
    pub fn set_depth_debug_max_inst(&self, limit: u32) -> Result<bool> {
        if !self.has_depth_stage() {
            return Err(RuntimeError::Rejected("packet has no depth stage".into()));
        }
        for gw in self.gemv_wide_modules.iter().flatten() {
            self.be
                .module_global_set_u32(gw.module(), "plow_debug_max_inst_gw", limit)?;
        }
        self.be
            .module_global_set_u32(&self.module, "plow_debug_max_inst", limit)
    }

    /// Reset the PLOW_NV_TRACE packet counter so [`Self::trace_summary`]
    /// reports only launches after this call (drop prefill/warmup). No-op on
    /// a normal cubin.
    pub fn trace_reset(&self) -> Result<()> {
        for m in self.decode_trace_modules() {
            self.be.module_global_zero(m, "g_tr_n", 4)?;
            self.be.module_global_zero(m, "g_tl_cnt", 160 * 4)?;
            self.be.module_global_zero(m, "g_tl_ph", 160 * 3 * 8)?;
        }
        Ok(())
    }

    /// The main decode object, then the routed and wide-rung objects a rung may launch instead.
    pub(super) fn decode_trace_modules(&self) -> Vec<&Module> {
        let mut v: Vec<&Module> = vec![&self.module];
        if let Some(r) = &self._routed_object {
            v.push(r.module());
        }
        v.extend(
            self.gemv_wide_modules
                .iter()
                .flatten()
                .map(|gw| gw.module()),
        );
        v
    }

    /// [`Self::trace_summary`] against the PREFILL module (`-DPLOW_NV_TRACE=1`
    /// on the `_pf` build): block-0 per-packet gate/body/signal by opcode.
    /// `Ok(None)` when there is no prefill module or it carries no trace.
    pub fn trace_summary_pf(&self) -> Result<Option<String>> {
        // Segmented mode: the bundle's _pf module never launches — the trace lives in the
        // SegPf pair's FAT module (the lean ws role loop is not instrumented).
        if let Some(sp) = &self.seg_pf {
            let mut s = self.trace_summary_of(&sp._m_flash)?.unwrap_or_default();
            // The FA object runs the same instrumented loop — append its block-0 profile.
            if let Some(m3) = &sp._m_fa512 {
                if let Some(fa) = self.trace_summary_of(m3)? {
                    s.push_str("\n  [FA object] ");
                    s.push_str(&fa);
                }
            }
            return Ok(Some(s));
        }
        let Some(m) = &self.module_pf else {
            return Ok(None);
        };
        self.trace_summary_of(m)
    }

    /// Stage-7 profiling (plan §Instrumentation): if the decode cubin was
    /// built `-DPLOW_NV_TRACE=1`, read back block 0's per-packet gate/body/
    /// signal cycle attribution (device globals `g_tr_*`) and aggregate it by
    /// opcode. `Ok(None)` on a normal cubin (no trace globals). The trace
    /// accumulates across launches, so this reports the whole run up to the
    /// 4096-entry cap — read the SHAPE (gate vs body vs signal per op), not
    /// the absolute total (clock64 in the recording thread over-reports). See
    /// the trace header in interp_sm120.cu.
    pub fn trace_summary(&self) -> Result<Option<String>> {
        let mut out: Option<String> = None;
        for (i, m) in self.decode_trace_modules().into_iter().enumerate() {
            if let Some(s) = self.trace_summary_of(m)? {
                let s = if i == 0 {
                    s
                } else {
                    format!("\n  [decode object {i}] {s}")
                };
                out.get_or_insert_with(String::new).push_str(&s);
            }
        }
        Ok(out)
    }

    pub(super) fn trace_summary_of(&self, module: &Module) -> Result<Option<String>> {
        let mut raw = Vec::new();
        if !self.be.module_global_bytes(module, "g_tr_n", 4, &mut raw)? {
            return Ok(None);
        }
        // PLOW_NV_TRACE=2: the all-block timeline. File = u32 per-block counts [160], then the
        // per-block slots (160 x 1536 x 8 little-endian u64).
        if let Some(path) = crate::config::RuntimeConfig::get().amd.trace_raw.as_ref() {
            let mut cnt = Vec::new();
            // A module that recorded nothing (FA after FAT) must not overwrite the other's file.
            if self
                .be
                .module_global_bytes(module, "g_tl_cnt", 160 * 4, &mut cnt)?
                && cnt.iter().any(|&b| b != 0)
            {
                let mut tl = Vec::new();
                self.be
                    .module_global_bytes(module, "g_tl", 160 * 1536 * 64, &mut tl)?;
                cnt.extend_from_slice(&tl);
                let p = format!("{path}.tl");
                std::fs::write(&p, &cnt).map_err(|e| RuntimeError::Device(format!("{p}: {e}")))?;
            }
        }
        let n = u32::from_le_bytes(raw[..4].try_into().expect("4B")) as usize;
        if n == 0 {
            return Ok(Some("trace: no packets recorded".into()));
        }
        let cap = n.min(4096);
        let read_u32 = |name: &str, out: &mut Vec<u32>| -> Result<()> {
            let mut b = Vec::new();
            self.be.module_global_bytes(module, name, cap * 4, &mut b)?;
            *out = b
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes(c.try_into().expect("4B")))
                .collect();
            Ok(())
        };
        let read_u64 = |name: &str, out: &mut Vec<u64>| -> Result<()> {
            let mut b = Vec::new();
            self.be.module_global_bytes(module, name, cap * 8, &mut b)?;
            *out = b
                .chunks_exact(8)
                .map(|c| u64::from_le_bytes(c.try_into().expect("8B")))
                .collect();
            Ok(())
        };
        let (mut op, mut wait) = (Vec::new(), Vec::new());
        let (mut gate, mut body, mut sig) = (Vec::new(), Vec::new(), Vec::new());
        read_u32("g_tr_op", &mut op)?;
        read_u32("g_tr_wait", &mut wait)?;
        read_u64("g_tr_gate", &mut gate)?;
        read_u64("g_tr_body", &mut body)?;
        read_u64("g_tr_sig", &mut sig)?;
        // The ordered packet records, for the questions the per-op sums cannot answer (what a
        // gate waits behind).
        if let Some(path) = crate::config::RuntimeConfig::get().amd.trace_raw.as_ref() {
            let mut raw = String::new();
            for i in 0..cap {
                raw += &format!(
                    "{i} {} wait={} gate={} body={} sig={}\n",
                    devop_name(op[i]),
                    wait[i],
                    gate[i],
                    body[i],
                    sig[i]
                );
            }
            std::fs::write(path, raw).map_err(|e| RuntimeError::Device(format!("{path}: {e}")))?;
        }

        // Per-opcode accumulation: (count, Σgate, Σbody, Σsig, Σwait_edges).
        let mut acc: rustc_hash::FxHashMap<u32, (u64, u64, u64, u64, u64)> =
            rustc_hash::FxHashMap::default();
        let (mut tg, mut tb, mut ts) = (0u64, 0u64, 0u64);
        for i in 0..cap {
            let e = acc.entry(op[i]).or_default();
            e.0 += 1;
            e.1 += gate[i];
            e.2 += body[i];
            e.3 += sig[i];
            e.4 += wait[i] as u64;
            tg += gate[i];
            tb += body[i];
            ts += sig[i];
        }
        let total = (tg + tb + ts).max(1) as f64;
        let mut rows: Vec<_> = acc.into_iter().collect();
        rows.sort_by_key(|(_, v)| std::cmp::Reverse(v.1 + v.2 + v.3));
        let mut s = format!(
            "PLOW_NV_TRACE block-0 profile: {cap} packets | gate {:.1}% body {:.1}% \
             signal {:.1}% of {} kcyc\n  {:<16} {:>5} {:>10} {:>10} {:>10} {:>8}\n",
            100.0 * tg as f64 / total,
            100.0 * tb as f64 / total,
            100.0 * ts as f64 / total,
            (tg + tb + ts) / 1000,
            "op",
            "n",
            "gate_kcyc",
            "body_kcyc",
            "sig_kcyc",
            "waits",
        );
        for (op, (cnt, g, b, sg, w)) in rows {
            s += &format!(
                "  {:<16} {:>5} {:>10} {:>10} {:>10} {:>8}\n",
                devop_name(op),
                cnt,
                g / 1000,
                b / 1000,
                sg / 1000,
                w,
            );
        }
        Ok(Some(s))
    }
}
