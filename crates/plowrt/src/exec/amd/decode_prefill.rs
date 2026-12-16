use super::*;

impl AmdEngine {
    /// Patch the KV-append row into every `kvrow` site and push ONE contiguous
    /// slice of the instruction stream.
    ///
    /// The sites are scattered in k/v pairs across all layers (Gemma-31B:
    /// `[4,664]` of 676), so one contiguous slice beats a per-site scatter:
    /// fewer bytes than the whole stream and, more importantly, ONE h2d
    /// submission instead of `n_kvrow` of them. Submission overhead, not bytes,
    /// is what costs here. Patched in the PINNED copy so the slice is
    /// contiguous in pinned memory and needs no per-call page pin.
    pub(super) fn patch_kvrow(&mut self, dp: usize, pos: u32) -> Result<()> {
        let Some((lo, hi)) = self.kvrow_span else {
            return Ok(());
        };
        let sz = std::mem::size_of::<DevInst64>();
        {
            let slab = self.h_inst.as_mut_slice();
            let n = slab.len() / sz;
            // SAFETY: the slab was allocated as `n_inst * size_of::<DevInst64>()`
            // and seeded from a `&[DevInst64]`, so it is exactly `n` live,
            // aligned, initialised records. `DevInst64` is `#[repr(C)]` POD.
            let insts: &mut [DevInst64] =
                unsafe { std::slice::from_raw_parts_mut(slab.as_mut_ptr() as *mut DevInst64, n) };
            for (sites, field) in [(&self.kvrow, 3usize), (&self.kvrow_i2, 2)] {
                for &idx in sites {
                    let i = idx as usize;
                    if i >= n {
                        return Err(RuntimeError::Device(format!(
                            "kvrow site {i} past the decode program's {n} instructions"
                        )));
                    }
                    insts[i].i[field] = pos;
                }
            }
        }
        let src = &self.h_inst.as_slice()[lo * sz..(hi + 1) * sz];
        // NOT `upload`: that pins its source, and pinning an already
        // device-visible pinned slab is invalid (HSA 4096) as well as
        // syscall-class. This is the whole reason `h_inst` is pinned.
        self.be
            .memcpy_htod_pinned(self.progs[dp].d_inst.base + (lo * sz) as u64, src)
    }

    /// Re-point the MLA decode's KV-split count at the LIVE `kv_len`
    /// (`PLOW_MLA_NS_LIVE`), and push the sites if it moved.
    ///
    /// The emitter sizes `nsplit` for `max_ctx`, which over-splits every shorter
    /// context it serves; the kernel reads it as a runtime argument, so the fix
    /// is a field, not a rebuild. Both the flash and its merge carry the count in
    /// `i[4]` and are patched together — the partials are strided by it.
    ///
    /// No dispatch or counter change: `blocks` stays at the emitted value and the
    /// flash grid-strides `n_work = n_batch*n_tok*n_grp*nsplit` from `slice` by
    /// `nblk`, so the workgroups a smaller split count no longer needs simply find
    /// no work item and retire. Buffers keep their `baked` sizing and the live
    /// count only ever uses a prefix of them.
    ///
    /// EVERY decode rung is written, not just the dispatched one: which rung the
    /// mux picks is a per-step decision this function does not see, and a rung left
    /// on its baked count would be a silent no-op. See [`MlaNsplitProg`].
    /// Native sparse decode attention runs only when every row of a rung holds all 2048
    /// selected keys; otherwise that rung's segment runs the interpreter arm this step.
    pub(super) fn arm_sparse_mla_decode(&mut self, kvlen: &[u32]) {
        if self.sparse_mla_decode.is_none() && self.mla_bf16.is_none() {
            return;
        }
        if let Some(kernel) = &self.mla_bf16 {
            kernel.reset_metadata();
        }
        let hoist = crate::config::RuntimeConfig::get()
            .amd
            .mla_bf16_metadata_hoist;
        for prog in &mut self.progs {
            let mut previous_metadata = None;
            for route in &mut prog.decode_routes {
                if let DecodeSegmentRoute::SparseMlaDecode(route) = route {
                    route.arm(kvlen);
                } else if let DecodeSegmentRoute::MlaBf16(route) = route {
                    route.arm(kvlen);
                    route.plan_metadata(&mut previous_metadata, hoist);
                }
            }
        }
    }

    pub(super) fn arm_index_fp8_decode(&mut self, positions: &[u32], lengths: &[u32]) {
        if self.index_fp8.is_none() {
            return;
        }
        for prog in &mut self.progs {
            for route in &mut prog.decode_routes {
                if let DecodeSegmentRoute::IndexFp8(route) = route {
                    route.arm(positions, lengths);
                }
            }
        }
    }

    pub(super) fn patch_mla_nsplit(&mut self, kvlen: u32) -> Result<()> {
        let Some(ns) = &mut self.mla_nsplit else {
            return Ok(());
        };
        let (baked, from) = (ns.baked, ns.cur);
        let want = mla_live_nsplit(baked, kvlen);
        if want == from {
            return Ok(());
        }
        for r in &mut ns.progs {
            for &i in &r.sites {
                r.image[i].i[4] = want;
            }
        }
        // A policy change the operator asked for should be VISIBLE, and this fires
        // at most a handful of times per generation (the live count is a step
        // function of `kv_len`), so it is not a hot-path log.
        tracing::info!(
            baked,
            from,
            to = want,
            kvlen,
            "MLA split count re-pointed at the live kv_len"
        );
        let sz = std::mem::size_of::<DevInst64>();
        // MIRROR THE EDIT INTO `h_inst` for the widest decode program.
        //
        // `image` above and `h_inst` are DIFFERENT host buffers for the same device
        // instructions, and `decode_prepare` calls `patch_kvrow` immediately after this.
        // That function uploads `insts[lo ..= hi]` of the widest decode program FROM
        // `h_inst`, so every site the two ranges share is written back at its BAKED split
        // count microseconds after this one uploaded the live count — the rung actually
        // dispatched then runs a policy this function has already logged it out of, which
        // is worse than not patching at all because the log says otherwise.
        let dp = self.decode;
        {
            let slab = self.h_inst.as_mut_slice();
            let n = slab.len() / sz;
            // SAFETY: as in `patch_kvrow` — the slab was allocated as
            // `n_dec_inst * size_of::<DevInst64>()` and seeded from a `&[DevInst64]`, so it
            // is exactly `n` live, aligned, initialised `#[repr(C)]` POD records.
            let insts: &mut [DevInst64] =
                unsafe { std::slice::from_raw_parts_mut(slab.as_mut_ptr() as *mut DevInst64, n) };
            for r in self
                .mla_nsplit
                .as_ref()
                .expect("checked")
                .progs
                .iter()
                .filter(|r| r.prog == dp)
            {
                for &site in &r.sites {
                    let i = r.lo + site;
                    if i < n {
                        insts[i].i[4] = want;
                    }
                }
            }
        }
        for r in &self.mla_nsplit.as_ref().expect("checked").progs {
            self.be.upload(
                &self.progs[r.prog].d_inst,
                (r.lo * sz) as u64,
                as_bytes(&r.image),
            )?;
        }
        // AFTER the uploads: `cur` is what the DEVICE holds, so a failed push must
        // leave it stale rather than claim a value that never landed.
        self.mla_nsplit.as_mut().expect("checked").cur = want;
        Ok(())
    }

    /// One decode step at absolute position `pos`, with `kvlen` valid KV rows
    /// after it. Returns the token id the DEVICE sampled.
    ///
    /// Per-step host work is deliberately tiny: patch the KV-append row into the
    /// instructions, push one contiguous slice of them, push two 4-byte scalars,
    /// launch, wait, read 4 bytes back.
    ///
    /// `in.ids` is NOT uploaded. The device's argmax wrote the sampled token
    /// there at the end of the previous launch, which is exactly where this
    /// step's embed reads it; writing a host copy over it would feed the model
    /// last step's token twice.
    pub fn decode_step(&mut self, pos: u32, kvlen: u32) -> Result<u32> {
        use crate::obs::dstep;
        dstep::timed(&dstep::PREPARE, || self.decode_prepare(pos, kvlen))?;
        self.run(self.decode, self.decode_kernel_for(self.decode))?;
        let id = dstep::timed(&dstep::READ, || self.read_sampled())?;
        if let Some(v) = &self.vmm {
            v.advise(self.kv_slot, pos + 1);
        }
        Ok(id)
    }

    /// Everything a decode step does BEFORE the dispatch: patch the KV-append
    /// row and push the two scalars. No launch, no wait.
    ///
    /// Separate because a TP group must prepare and re-arm every rank before
    /// dispatching any of them — see [`AmdEngine::enqueue`].
    pub fn decode_prepare(&mut self, pos: u32, kvlen: u32) -> Result<()> {
        if pos as usize >= self.max_ctx {
            return Err(RuntimeError::Device(format!(
                "position {pos} past max_ctx {}",
                self.max_ctx
            )));
        }
        self.vmm_ensure(self.kv_slot, pos + 1)?;
        self.sync_kda_conv_alt(self.kv_slot)?;
        let dp = self.decode;
        self.patch_mla_nsplit(kvlen)?;
        self.patch_kvrow(dp, pos)?;
        self.arm_sparse_mla_decode(&[kvlen]);
        self.arm_index_fp8_decode(&[pos], &[kvlen]);

        // Stage both scalars in pinned memory for the same reason.
        {
            let s = self.h_scalar.as_mut_slice();
            s[..4].copy_from_slice(&pos.to_le_bytes());
            s[4..8].copy_from_slice(&kvlen.to_le_bytes());
        }
        let ptr_pos = self.devp[self.need(self.t_pos, "in.pos")?].base;
        let ptr_kvlen = self.devp[self.need(self.t_kvlen, "in.kvlen")?].base;
        self.be.memcpy_htod_pinned_batch(&[
            (ptr_pos, &self.h_scalar.as_slice()[..4]),
            (ptr_kvlen, &self.h_scalar.as_slice()[4..8]),
        ])?;
        Ok(())
    }

    /// The token the DEVICE sampled into `in.ids`, read after a drain.
    ///
    /// 4 bytes, not the logit row — and read back through the PINNED slab.
    /// `download` pins its destination per call, so a 4-byte readback paid a
    /// page-lock syscall every single decode step.
    pub fn read_sampled(&mut self) -> Result<u32> {
        let src = self.devp[self.need(self.t_ids, "in.ids")?].base;
        let slab = self.h_scalar.as_mut_slice();
        self.be.memcpy_dtoh_pinned(&mut slab[..4], src)?;
        Ok(u32::from_le_bytes(
            self.h_scalar.as_slice()[..4].try_into().expect("4 bytes"),
        ))
    }

    /// The bucket width to shrink prefill row counts against, or `None` when
    /// `PLOW_RAGGED_CHUNK` is off (or this is the decode program).
    ///
    /// ONE function, read by both `patch_prefill` and `prefill_prepare`, because
    /// the instruction shrink and the `in.kvlen` upload are the same decision
    /// taken in two places — see `rebase_chunk_rows` for what happens when they
    /// disagree.
    pub(super) fn ragged_bucket(&self, prog: usize) -> Option<u32> {
        (crate::config::RuntimeConfig::get().amd.ragged_chunk && prog != self.decode)
            .then(|| self.progs[prog].t)
    }

    /// Refuse `PLOW_RAGGED_CHUNK` on a packet whose prefill is ROW-BANDED.
    ///
    /// `PLOW_GLM_XR_BAND=K` splits each `[T, hidden]` collective into K row bands,
    /// giving the producing `Gemm` `M = T/K` at `a_row0 = i*T/K` and the
    /// `XReduce` `n = (T/K)*hidden` at its own offset. The row shrink's guard
    /// then declines the `Gemm` (its M is not `T`) but ACCEPTS the `XReduce` (its
    /// n IS a multiple of `T`), which would reduce the wrong element range —
    /// exactly the silent half-application the guard exists to prevent.
    ///
    /// Detected by the signature banding leaves and nothing else does: a non-lm_head
    /// matmul with `a_row0 != 0`, or a `MoeCombinePf` with `t_row0 != 0`. The
    /// shipped GLM-5.2 blob is unbanded (the axis is emit-time, default OFF and
    /// measured net-negative), so this is a guard, not a limitation in practice.
    pub(super) fn refuse_unraggable(&self) -> Result<()> {
        if !crate::config::RuntimeConfig::get().amd.ragged_chunk {
            return Ok(());
        }
        // Say so ONCE, at the first prefill. An A/B whose two arms differ only by
        // an environment variable needs a positive signal in the log that the
        // variable reached the process; "the number moved" is not that signal.
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::info!(
                buckets = ?(0..self.decode).map(|p| self.progs[p].t).collect::<Vec<_>>(),
                "PLOW_RAGGED_CHUNK: fewest-launch cover, last chunk runs at its real row count"
            )
        });
        for p in 0..self.decode {
            for (i, d) in self.pf_src[p].iter().enumerate() {
                let banded_gemm = is_lm_head_matmul(d.op)
                    && d.i[4] != 0
                    && Some(d.t[0] as usize) != self.t_logits;
                let banded_combine = d.op == DevOp::MoeCombinePf as u16 && d.i[3] != 0;
                if banded_gemm || banded_combine {
                    return Err(RuntimeError::Device(format!(
                        "PLOW_RAGGED_CHUNK cannot serve this packet: prefill bucket T={} \
                         instruction #{i} (op {}) carries a non-zero row-band offset, which is \
                         the PLOW_GLM_XR_BAND layout. The ragged row shrink would rescale the \
                         banded collective without shrinking the band's GEMM. Re-emit without \
                         PLOW_GLM_XR_BAND, or serve without PLOW_RAGGED_CHUNK.",
                        self.progs[p].t, d.op
                    )));
                }
            }
        }
        Ok(())
    }

    /// Patch a prefill program's instructions for the chunk at `[c0, c0+clen)`.
    ///
    /// The row/window families live in [`rebase_chunk`] (which is where their
    /// identities are argued and where the unit test drives them). What stays
    /// here is the one site that needs the ENGINE's state:
    ///
    /// * lm_head — the FIRST matmul writing `act.logits` → `i[4] = clen - 1`,
    ///   the chunk's last REAL row, so the sampled logits come from the last
    ///   prompt token and not from a padded one.
    pub(super) fn patch_prefill_rows(
        &mut self,
        prog: usize,
        c0: u32,
        clen: u32,
        bucket: Option<u32>,
    ) -> Result<()> {
        let sz = std::mem::size_of::<DevInst64>();
        let n = self.pf_src[prog].len();
        // Rebuild from the pristine copy every chunk: patches must not
        // accumulate across chunks, and c0 changes every time.
        self.h_pf_inst.as_mut_slice()[..n * sz].copy_from_slice(as_bytes(&self.pf_src[prog]));
        // SAFETY: the slab holds exactly `n` live `DevInst64` records, just
        // written from a `&[DevInst64]`. `DevInst64` is `#[repr(C)]` POD.
        let insts: &mut [DevInst64] = unsafe {
            std::slice::from_raw_parts_mut(self.h_pf_inst.as_mut_ptr() as *mut DevInst64, n)
        };
        if let Err(pool) = crate::exec::kvrow::dsa_pool_chunk_base_aligned(insts, c0) {
            return Err(RuntimeError::Device(format!(
                "DSA chunk base {c0} is not a multiple of the key-pool size {pool}: \
                 DsaPoolCompress files rows under chunk_base / pool_size (op_dsa_pool.h), so \
                 this chunk's leading rows would land in the previous pool. Prefix snapshots \
                 and chunk boundaries must stay pool-aligned (serve::engine::prefix_plan)."
            )));
        }

        rebase_chunk_rows(
            insts,
            &self.tensor_names,
            c0,
            clen,
            self.progs[prog].t,
            bucket.or_else(|| self.ragged_bucket(prog)),
        );
        self.dsa_pf_dense_chunk = false;
        if crate::config::RuntimeConfig::get()
            .amd
            .dsa_pf_min_ctx
            .is_some_and(|min| c0 + clen <= min)
        {
            for d in insts.iter_mut() {
                let op = d.op;
                // The indexer query side (projection, rope, head weights) feeds only the
                // selection; the key side still writes the pool cache later chunks score.
                let q_side = self.tensor_names.get(d.t[0] as usize).is_some_and(|n| {
                    n.starts_with("act.qidx_pf") || n.starts_with("act.widx_f32_pf")
                });
                let skip = op == DevOp::DsaQQuant as u16
                    || (op == DevOp::IndexScoreKpool as u16 && d.i[5] != 0)
                    || op == DevOp::IndexSelectPf as u16
                    || (op == DevOp::DsaPoolExpand as u16 && d.i[3] != 1)
                    || op == DevOp::IndexUnionPf as u16
                    || q_side;
                if skip {
                    d.op = DevOp::Nop as u16;
                    self.dsa_pf_dense_chunk = true;
                }
            }
        }
        if let (true, Some(tp)) = (
            crate::config::RuntimeConfig::get().amd_ragged_seams(),
            self.tp,
        ) {
            let t = self.progs[prog].t;
            let ragged = bucket
                .or_else(|| self.ragged_bucket(prog))
                .is_some_and(|b| clen < b);
            let b = if ragged && t > 1 && t % tp.n_gpu == 0 {
                rebase_band_rows(insts, &self.tensor_names, clen, t, tp.n_gpu);
                ragged_band_rows(clen, t, tp.n_gpu)
            } else {
                t / tp.n_gpu.max(1)
            };
            self.rebind_band_views(prog, b)?;
        }
        rebase_kda_key_factor_routes(&mut self.progs[prog].prefill_routes, clen);
        // The same `rows`/`kv_len` pair [`AmdEngine::prefill_prepare`] uploads to `in.kvlen`.
        let rows = if bucket.is_some_and(|t| clen < t) {
            clen
        } else {
            self.progs[prog].t
        };
        mla_prefill::rebase(&self.progs[prog].small_mla_split_sites, insts, c0 + rows)?;
        let row_split = crate::config::RuntimeConfig::get().amd.mla_pf_row_split;
        let native_lo = crate::config::RuntimeConfig::get()
            .amd
            .mla_pf_row_split_native_lo;
        for route in &mut self.progs[prog].prefill_routes {
            if let PrefillSegmentRoute::IndexFp8(route) = route {
                route.arm_for_program(c0, clen, rows)?;
            }
            if let PrefillSegmentRoute::SparseMla(route) = route {
                route.rebase(rows, c0, row_split, native_lo)?;
                // The union header and the flash's query tiles must agree on the row count.
                if let Some((flash, union, n)) = route.split_patch() {
                    insts[flash].i[4] = n;
                    insts[union].i[0] = n;
                }
            }
            if let PrefillSegmentRoute::MoeAiter(route) = route {
                route.rebase(rows)?;
            }
            if let PrefillSegmentRoute::HcAiter { ix, inst, .. } = route {
                // Band rows follow the chunk (rebase_band_rows patched the live record).
                *inst = insts[*ix as usize];
            }
            if let PrefillSegmentRoute::IndexTp(route) = route {
                route.rebase(rows)?;
            }
            if let PrefillSegmentRoute::GemmGroup { args, .. } = route {
                args.t = rows;
            }
            if let PrefillSegmentRoute::GemmLt(route) = route {
                route.rebase(rows)?;
            }
            if let PrefillSegmentRoute::Gemma4Glu(route) = route {
                route.rebase(rows)?;
            }
            if let PrefillSegmentRoute::GemmBlk(route) = route {
                route.rebase(rows)?;
            }
            if let PrefillSegmentRoute::MlaFold(route) = route {
                route.rebase(rows)?;
            }
            // The interpreter reads the flash's (ragged-patched) `i[4]`; read the same word.
            if let PrefillSegmentRoute::MlaPfDense(route) = route {
                let n_tok = insts.get(route.inst).map(|d| d.i[4]).ok_or_else(|| {
                    RuntimeError::Device("dense MLA prefill instruction out of range".into())
                })?;
                route.rebase(n_tok);
            }
        }
        rebase_mla_materialized_routes(
            insts,
            &self.tensor_names,
            &mut self.progs[prog].prefill_routes,
            rows,
            c0 + rows,
        )?;

        let mut lm = None;
        for (i, d) in insts.iter().enumerate() {
            let is_matmul = is_lm_head_matmul(d.op);
            if Some(d.t[0] as usize) == self.t_logits && is_matmul {
                lm = Some(i);
                break;
            }
        }
        // A BLOCK has no lm_head; there is no a_row0 to place and that is not
        // an error. A MODEL without one is, because the sampled logits would
        // then come from whatever row the compiler baked in.
        match (lm, self.t_logits) {
            // A token-batch body samples its whole slot band `[0, band)` through a tiled
            // GEMM; there is no last-row a_row0 to place and `i[4]` is not that field there.
            (Some(_), _) if self.progs[prog].role.is_token_batch_body() => {}
            // A span-sampling packed tail: its head GEMM reads the gathered rows from row 0.
            (Some(_), _) if self.progs[prog].packed_terms > 0 => {}
            (Some(lm), _) => insts[lm].i[4] = clen - 1,
            (None, Some(_)) => {
                // A BLOCK can DECLARE act.logits and never write it — the
                // tensor table is emitted from the model's vocabulary of names,
                // not from what this program actually produces. Refusing here
                // rejected the layer-0 A/B asset outright. Warn, because on a
                // real model the same shape means the sampled logits come from
                // whatever row the compiler baked in.
                tracing::warn!(
                    prog,
                    "act.logits is declared but no matmul writes it — no a_row0 to place \
                     (expected for a block asset, WRONG for a model)"
                );
            }
            (None, None) => {}
        }

        self.be.memcpy_htod_pinned(
            self.progs[prog].d_inst.base,
            &self.h_pf_inst.as_slice()[..n * sz],
        )
    }

    /// `PLOW_AMD_RAGGED_SEAMS`: bind the `@band{t}` views for bands of `b` rows per rank, where
    /// `t` is `prog`'s bucket rows. One table upload when the binding changes; a full chunk after
    /// a ragged one restores the load-time layout. Runs where `patch_prefill_rows` runs: after the
    /// previous chunk has drained, and decode programs read no band view.
    ///
    /// The views are global, shared by every program at the same `t` — so the memo is keyed by
    /// `t`. See `band_rows_bound`.
    pub(super) fn rebind_band_views(&mut self, prog: usize, b: u32) -> Result<()> {
        let Some(tp) = self.tp else {
            return Ok(());
        };
        let t = self.progs[prog].t;
        let loaded = t / tp.n_gpu.max(1);
        if self.band_rows_bound.get(&t).copied().unwrap_or(loaded) == b
            || t < 2
            || t % tp.n_gpu != 0
        {
            return Ok(());
        }
        let bases: Vec<u64> = self.devp.iter().map(|m| m.base).collect();
        let lens: Vec<u64> = self.devp.iter().map(|m| m.len).collect();
        let views = ragged_band_views(&self.tensor_names, &bases, &lens, t, tp.n_gpu, tp.rank, b);
        if views.is_empty() {
            return Ok(());
        }
        let updates =
            crate::exec::tensor_bindings::band_bindings(&self.devp, &self.tensor_names, &views)?;
        self.tens_table = self.tensor_bindings.rebind(updates, |bytes| {
            EngineDevice::upload(&*self.be, &self.d_tens, 0, bytes)
        })?;
        self.band_rows_bound.insert(t, b);
        Ok(())
    }

    pub(super) fn patch_prefill(&mut self, prog: usize, c0: u32, clen: u32) -> Result<()> {
        self.patch_prefill_rows(prog, c0, clen, self.ragged_bucket(prog))
    }

    /// `step` resolved to the program that executes it ([`rowsplit_chunk_prog`]). The sibling
    /// has no native route without the sparse AITER MLA kernels, so it is never picked then.
    pub fn chunk_program(&self, step: ChunkStep) -> ChunkStep {
        let sibling = self
            .rowsplit_sibling
            .get(step.prog)
            .copied()
            .flatten()
            .filter(|&s| self.sparse_mla.is_some() || self.a2a_sibling[s])
            .filter(|_| self.rowband_on);
        let rowband = sibling.is_some_and(|s| self.rowband_sibling[s]);
        let mut prog = rowsplit_chunk_prog(step, self.progs[step.prog].t, sibling, rowband);
        // The A2A sibling also takes a ragged chunk: its bands follow PLOW_AMD_RAGGED_SEAMS.
        if let Some(s) = sibling.filter(|&s| {
            self.a2a_sibling[s]
                && step.c0 >= amd_sparse_mla::SPAN_MIN_PRIOR
                && step.clen < self.progs[step.prog].t
                && crate::config::RuntimeConfig::get().amd_ragged_seams()
        }) {
            prog = s;
        }
        // PLOW_GLM_DSA_PF_A2A: chunks ending at or below PLOW_DSA_PF_MIN_CTX stay dense.
        if self.a2a_sibling.get(prog).copied().unwrap_or(false)
            && crate::config::RuntimeConfig::get()
                .amd
                .dsa_pf_min_ctx
                .is_some_and(|min| step.c0 + step.clen <= min)
        {
            prog = step.prog;
        }
        if prog != step.prog {
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| {
                tracing::info!(prog, "PLOW_GLM_ROWSPLIT_ATTN: row-split sibling selected")
            });
        }
        ChunkStep { prog, ..step }
    }

    /// Resolve a chunk plan to the programs and ranges that run it.
    ///
    /// Shared by the single-GPU prefill and the TP one, so both walk the prompt
    /// identically — a TP prefill that chunked differently from tp=1 would not
    /// be comparable token-for-token, which is the whole acceptance test.
    pub fn chunk_steps(&self, chunks: &[u32], n_prompt: u32) -> Result<Vec<ChunkStep>> {
        let mut out = Vec::with_capacity(chunks.len());
        let mut c0 = 0u32;
        for &ch in chunks {
            // The DP's cover is >= the prompt (buckets are a ladder, so the
            // last chunk usually overshoots), and it can overshoot by a whole
            // bucket. A chunk starting past the end has clen == 0, and
            // `a_row0 = clen - 1` would then wrap to u32::MAX and index the
            // logits off a row that does not exist. Stop instead.
            if c0 >= n_prompt {
                break;
            }
            let prog = self
                .prefill_rungs()
                .find(|&(_, rows)| rows == ch)
                .map(|(prog, _)| prog)
                .ok_or_else(|| {
                    RuntimeError::Device(format!("no compiled bucket for chunk T={ch}"))
                })?;
            out.push(ChunkStep {
                prog,
                c0,
                clen: (n_prompt - c0).min(ch),
            });
            c0 += ch;
        }
        Ok(out)
    }

    /// Upload one chunk's `ids`/`pos`/`kvlen` and patch its bucket program. No
    /// dispatch.
    pub fn prefill_prepare(&mut self, prompt: &[u32], step: ChunkStep) -> Result<()> {
        let rows = self.chunk_rows(step);
        if step.c0 as usize + rows as usize > self.max_ctx {
            return Err(RuntimeError::Rejected(format!(
                "prefill chunk at {} writes {rows} rows past max_ctx {}",
                step.c0, self.max_ctx
            )));
        }
        let tick = crate::obs::tick::on().then(std::time::Instant::now);
        self.vmm_ensure(self.kv_slot, step.c0 + rows)?;
        if let Some(t) = tick {
            crate::obs::tick::prepare_vmm(t.elapsed().as_nanos() as u64);
        }
        if !self.kda_conv_bank_pairs.is_empty() {
            self.kda_conv_alt_stale[self.kv_slot] = true;
        }
        let ch = self.progs[step.prog].t;
        // in.kvlen FIRST, so it can borrow the head of the staging slab before
        // ids/pos fill it — the slab is sized for exactly `ids + pos` at the
        // widest bucket and has no spare word past them.
        //
        // This is the MLA prefill's QUERY BASE, and the only place it comes
        // from. `d_flash_mla_decode` (the body `d_flash_mla_prefill` wraps)
        // computes `qpos = kv_len[b] - n_tok + t` with `n_tok = i[4]`, which
        // devgen bakes at the BUCKET width — so `kv_len` must be `c0 + ch`, not
        // `c0 + clen`, or every query in the chunk shifts down by the padding.
        // The pad rows really are part of the cache: they write `ckv`/`krot` at
        // rows `c0+clen .. c0+ch`, and a real row `i` is causally bounded at
        // `c0+i`, so it never reads one.
        //
        // Nothing wrote this during prefill before. The dense-GQA path does not
        // need it (`FlashPrefill` takes n_kv as the `i[1]` immediate that
        // [`rebase_chunk`] patches), so the omission was invisible until MLA
        // prefill landed — at which point `qpos` came out of an uninitialised
        // device word. The CUDA engine has uploaded it since it gained MLA
        // prefill ([`super::gpu`], `run_one_prefill_chunk`).
        // Under RAGGED-M the flash's `n_tok` was shrunk to `clen`, so the query
        // base `qpos = kv_len - n_tok + t` needs `kv_len = c0 + clen` to land on
        // the same absolute positions. The two are one decision, taken once by
        // `ragged_bucket`; see `rebase_chunk_rows`.
        let kv_rows = if self.ragged_bucket(step.prog).is_some() {
            step.c0 + step.clen
        } else {
            step.c0 + ch
        };
        if let Some(t) = self.t_kvlen {
            let d_kvlen = self.devp[t].base;
            self.h_scalar.as_mut_slice()[..4].copy_from_slice(&kv_rows.to_le_bytes());
            self.be
                .memcpy_htod_pinned(d_kvlen, &self.h_scalar.as_slice()[..4])?;
        }
        // ids: the chunk's tokens, ZERO-PADDED past clen. Padded rows write
        // KV nothing reads — `n_kv` bounds every later read at c0+clen.
        // pos: ABSOLUTE positions, so RoPE and the KV row agree with what
        // the decode steps will later assume.
        {
            let s = self.h_scalar.as_mut_slice();
            for i in 0..ch as usize {
                let id = if (i as u32) < step.clen {
                    prompt[(step.c0 + i as u32) as usize]
                } else {
                    0
                };
                s[i * 4..i * 4 + 4].copy_from_slice(&id.to_le_bytes());
            }
            let off = ch as usize * 4;
            for i in 0..ch as usize {
                let p = step.c0 + i as u32;
                s[off + i * 4..off + i * 4 + 4].copy_from_slice(&p.to_le_bytes());
            }
        }
        let (d_ids, d_pos) = (
            self.devp[self.need(self.t_ids, "in.ids")?].base,
            self.devp[self.need(self.t_pos, "in.pos")?].base,
        );
        let nb = ch as usize * 4;
        self.be.memcpy_htod_pinned_batch(&[
            (d_ids, &self.h_scalar.as_slice()[..nb]),
            (d_pos, &self.h_scalar.as_slice()[nb..nb * 2]),
        ])?;
        let tick = crate::obs::tick::on().then(std::time::Instant::now);
        let patched = self.patch_prefill(step.prog, step.c0, step.clen);
        if let Some(t) = tick {
            crate::obs::tick::prepare_patch(t.elapsed().as_nanos() as u64);
        }
        patched
    }

    /// Stage one dense packed-prefill row set. Dispatch remains the TP wrapper's job so no rank
    /// can launch until every rank has accepted the same descriptor and input rows.
    pub fn packed_prefill_prepare(
        &mut self,
        prog: usize,
        spans: &[PrefillSpan],
        prompt_slices: &[&[u32]],
        parked: &[u32],
    ) -> Result<()> {
        if self.kv_slot != 0 {
            return Err(RuntimeError::Device(format!(
                "packed prefill requires the shared KV base, currently rebased to slot {}",
                self.kv_slot
            )));
        }
        let rung = self.check_packed_prefill_program(prog)?;
        let rows = validate_packed_prompt_slices(rung, spans, prompt_slices)?;
        self.stage_packed_prefill(prog, spans, parked)?;

        for span in spans {
            self.vmm_ensure(span.slot as usize, span.kv_len)?;
            if !self.kda_conv_bank_pairs.is_empty() {
                self.kda_conv_alt_stale[span.slot as usize] = true;
            }
        }

        if let Some(t) = self.t_kvlen {
            let stage = self.h_scalar.as_mut_slice();
            for slot in 0..self.batch {
                stage[slot * 4..slot * 4 + 4].copy_from_slice(&1u32.to_le_bytes());
            }
            for span in spans {
                let slot = span.slot as usize;
                stage[slot * 4..slot * 4 + 4].copy_from_slice(&span.kv_len.to_le_bytes());
            }
            self.be.memcpy_htod_pinned(
                self.devp[t].base,
                &self.h_scalar.as_slice()[..self.batch * 4],
            )?;
        }

        let terms = self.progs[prog].packed_terms as usize;
        if terms > 0 {
            if spans.len() > terms {
                return Err(RuntimeError::Rejected(format!(
                    "packed prefill carries {} spans; program {prog} samples at most {terms}",
                    spans.len()
                )));
            }
            let t = self.need(self.t_pf_term, "in.pf_term")?;
            // Unused entries repeat span 0's last row: in range, and never read back.
            let last = |s: &PrefillSpan| s.row0 + s.n_rows - 1;
            let stage = self.h_scalar.as_mut_slice();
            for i in 0..terms {
                let row = spans.get(i).map_or_else(|| last(&spans[0]), last);
                stage[i * 4..i * 4 + 4].copy_from_slice(&row.to_le_bytes());
            }
            self.be
                .memcpy_htod_pinned(self.devp[t].base, &self.h_scalar.as_slice()[..terms * 4])?;
        }
        stage_packed_prompt_rows(self.h_scalar.as_mut_slice(), rung, spans, prompt_slices)?;
        let bytes = rung as usize * 4;
        let d_ids = self.devp[self.need(self.t_ids, "in.ids")?].base;
        let d_pos = self.devp[self.need(self.t_pos, "in.pos")?].base;
        self.be.memcpy_htod_pinned_batch(&[
            (d_ids, &self.h_scalar.as_slice()[..bytes]),
            (d_pos, &self.h_scalar.as_slice()[bytes..bytes * 2]),
        ])?;
        self.patch_prefill_rows(prog, 0, rows, Some(rung))
    }

    /// The chunk plan for a prompt, from the compiled bucket ladder.
    pub fn plan_for(&self, n_prompt: u32) -> Result<Vec<u32>> {
        self.plan_for_at_most(n_prompt, u32::MAX)
    }

    /// The chunk plan using only compiled rungs no wider than `max_bucket`.
    pub fn plan_for_at_most(&self, n_prompt: u32, max_bucket: u32) -> Result<Vec<u32>> {
        // Here rather than at load: it is the ONE call every prefill path goes
        // through (`prefill`, `prefill_span`, `AmdTpGroup::plan_for`), so a
        // banded packet cannot reach the row shrink by some other door.
        self.refuse_unraggable()?;
        // THE BUCKET LADDER BY ROLE, not a leading index range: offering a decode rung to
        // `plan_chunks` as a prefill bucket would cover a prompt with a decode program, and a
        // packed sibling or token-batch body is not a rung the planner may pick either.
        let buckets: Vec<u32> = self.prefill_rungs().map(|(_, rows)| rows).collect();
        // Same reason `refuse_unraggable` announces itself: an A/B whose arms
        // differ only by `PLOW_LAUNCH_ROWS` needs a positive signal that the
        // variable reached the process. "The number moved" is not that signal,
        // and neither is "the number did not move".
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            let cfg = &crate::config::RuntimeConfig::get().amd;
            tracing::info!(
                launch_rows = cfg.launch_rows.unwrap_or(LAUNCH_ROWS),
                overridden = cfg.launch_rows.is_some(),
                ragged = cfg.ragged_chunk,
                // The packet's own cap, not a constant: this line is the only
                // positive signal that a blob's widest rung reached the planner.
                max_chunk = buckets.iter().copied().max().unwrap_or(0),
                requested_max_chunk = max_bucket,
                ?buckets,
                "prefill chunk policy"
            )
        });
        plan_chunks_capped(&buckets, n_prompt, max_bucket)
    }

    /// Declare the prefill buckets to `buckets` and count prefill launches into it.
    pub fn observe_buckets(&mut self, buckets: Arc<crate::obs::bucket::BucketDemand>) {
        let rungs = self.prefill_rungs().map(|(_, rows)| rows as usize);
        buckets.declare(crate::obs::bucket::Family::Prefill, rungs);
        self.buckets = buckets;
    }

    pub(super) fn record_prefill(&self, bucket: usize, rows: usize) {
        if let Some(t) = self.prefill_prog_t(bucket) {
            self.buckets
                .record(crate::obs::bucket::Family::Prefill, rows, t as usize, None);
        }
    }

    pub(crate) fn prefill_chunk(&mut self, prompt: &[u32], step: ChunkStep) -> Result<()> {
        let bucket = step.prog;
        let step = self.chunk_program(step);
        self.prefill_prepare(prompt, step)?;
        self.run_segmented(step.prog)?;
        self.record_prefill(bucket, step.clen as usize);
        Ok(())
    }

    pub(crate) fn prefill_packed_chunk(
        &mut self,
        spans: &[PrefillSpan],
        prompts: &[&[u32]],
        parked: &[u32],
    ) -> Result<()> {
        self.clear_packed_prefill();
        let result = (|| {
            let first = spans.first().ok_or_else(|| {
                RuntimeError::Rejected("packed prefill requires at least one span".into())
            })?;
            if spans.iter().any(|s| s.program != first.program) {
                return Err(RuntimeError::Rejected(
                    "packed prefill spans do not share one compiled program".into(),
                ));
            }
            let prog = self
                .packed_prefill_prog_for(first.program as usize)
                .ok_or_else(|| {
                    RuntimeError::Rejected("prefill program has no packed topology".into())
                })?;
            let mut routed = spans.to_vec();
            for span in &mut routed {
                span.program = prog as u32;
            }
            self.packed_prefill_prepare(prog, &routed, prompts, parked)?;
            self.run_segmented(prog)?;
            let rows = spans.iter().map(|s| s.n_rows as usize).sum();
            self.record_prefill(first.program as usize, rows);
            Ok(())
        })();
        self.clear_packed_prefill();
        result
    }

    /// Prefill `prompt`, leaving the KV cache populated for `[0, prompt.len())`
    /// and the first sampled token in `in.ids`.
    ///
    /// Returns the token the device sampled from the last real prompt row.
    pub fn prefill(&mut self, prompt: &[u32]) -> Result<u32> {
        if prompt.is_empty() {
            return Err(RuntimeError::Device("prefill of an empty prompt".into()));
        }
        if prompt.len() > self.max_ctx {
            return Err(RuntimeError::ContextLength(format!(
                "prompt of {} tokens exceeds max_ctx {}",
                prompt.len(),
                self.max_ctx
            )));
        }
        // The padded cover, not the prompt length, is what the kernels write —
        // refuse before allocating rather than clamping and writing past it.
        self.refuse_overlong_cover(prompt.len() as u32)?;
        // Back the rows this prefill writes, in whichever slot the KV base is
        // rebased onto. Here rather than in `prefill_slot` so the direct
        // single-sequence path (`amd-bench`, `AmdServe` at batch 1) is covered
        // by the same line.
        self.vmm_ensure(self.kv_slot, self.prefill_rows(prompt.len() as u32))?;

        let t_plan = std::time::Instant::now();
        let chunks = self.plan_for(prompt.len() as u32)?;
        let steps = self.chunk_steps(&chunks, prompt.len() as u32)?;
        crate::obs::ttft::PF_PLAN.add(t_plan.elapsed().as_nanos() as u64);
        crate::obs::ttft::set_cover(&chunks);
        tracing::info!(
            tokens = prompt.len(),
            chunks = ?chunks,
            "prefill plan"
        );

        for step in steps {
            let bucket = step.prog;
            let step = self.chunk_program(step);
            let t = std::time::Instant::now();
            self.prefill_prepare(prompt, step)?;
            crate::obs::ttft::PF_PREPARE.add(t.elapsed().as_nanos() as u64);
            self.run_segmented(step.prog)?;
            self.record_prefill(bucket, step.clen as usize);
        }

        // The device sampled into in.ids itself; the first decode step will
        // embed it from there without the host touching it.
        let t_read = std::time::Instant::now();
        let src = self.devp[self.need(self.t_ids, "in.ids")?].base;
        let slab = self.h_scalar.as_mut_slice();
        self.be.memcpy_dtoh_pinned(&mut slab[..4], src)?;
        crate::obs::ttft::PF_READ.add(t_read.elapsed().as_nanos() as u64);
        Ok(u32::from_le_bytes(
            self.h_scalar.as_slice()[..4].try_into().expect("4 bytes"),
        ))
    }

    /// Sequences one decode dispatch advances.
    pub fn batch(&self) -> usize {
        self.batch
    }

    /// Point every `kv.*` tensor at sequence `slot`'s block of the cache.
    ///
    /// THE PREFILL PROGRAM IS SINGLE-SEQUENCE and always will be: its
    /// `HeadNormRope` runs with `n_batch_kv == 0`, so it writes at
    /// `hh * out_stride + row` — the *first* sequence's block relative to
    /// whatever base the pointer table hands it. Rebasing the pointer is
    /// therefore the whole of "prefill into slot s": exact, one 8-byte edit per
    /// KV buffer, and it needs no second prefill program and no kernel change.
    ///
    /// The decode program must always run at slot 0 (it derives each
    /// sequence's block itself from `n_batch_kv`), so every prefill restores
    /// the base before returning. A stale rebase would put ALL sequences'
    /// decode KV inside one slot's block — hence the invariant is enforced in
    /// [`AmdEngine::decode_step_batched`] rather than left to callers.
    /// Write a CPU prefill head's KV rows into this engine's caches.
    ///
    /// `plan` addresses the device side by tensor handle and byte offset;
    /// `src` yields the matching bytes out of the head engine's host tensors.
    /// The two agree because the packets' KV contracts were checked equal at
    /// load, and that check is exactly what makes this a byte copy rather than
    /// a translation.
    ///
    /// One upload per span, not a pinned-staging batch. The head engine's
    /// tensors are ordinary host allocations rather than agent-visible memory,
    /// so `memcpy_htod_pinned_batch` would need them staged into a pinned slab
    /// first. That is worth doing once the transfer is measured and not before:
    /// this runs while the request is still waiting for a slot, off the
    /// per-token path.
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
            EngineDevice::upload(&*self.be, dst, span.dst_off, bytes)?;
            moved += span.bytes;
        }
        Ok(moved)
    }

    pub fn kv_rebase(&mut self, slot: usize) -> Result<()> {
        if self.kv_slot == slot || self.kv_slot_stride.is_empty() {
            return Ok(());
        }
        if slot >= self.batch {
            return Err(RuntimeError::Device(format!(
                "kv_rebase to slot {slot} past batch {}",
                self.batch
            )));
        }
        let updates =
            crate::exec::tensor_bindings::slot_bindings(&self.devp, &self.kv_slot_stride, slot)?;
        // One upload of the whole table (a few KiB) beats one per KV buffer:
        // there are 2-4 per layer and the submission, not the bytes, is the
        // cost. This is off the per-token path — it happens once per prefill.
        self.tens_table = self.tensor_bindings.rebind(updates, |bytes| {
            EngineDevice::upload(&*self.be, &self.d_tens, 0, bytes)
        })?;
        self.kv_slot = slot;
        if tracing::enabled!(tracing::Level::DEBUG) {
            let (i, stride) = self.kv_slot_stride[0];
            let mut back = [0u8; 8];
            EngineDevice::download(&*self.be, &self.d_tens, i as u64 * 8, &mut back)?;
            tracing::debug!(
                slot,
                tensor = %self.tensor_names[i],
                want = format_args!("{:#x}", self.devp[i].base + stride * slot as u64),
                got = format_args!("{:#x}", u64::from_le_bytes(back)),
                "kv rebase readback"
            );
        }
        Ok(())
    }

    /// Prefill `prompt` into sequence slot `slot`, restoring the decode base.
    pub fn prefill_slot(&mut self, slot: usize, prompt: &[u32]) -> Result<u32> {
        self.kv_rebase(slot)?;
        let r = self.prefill(prompt);
        // Restore even on failure: a half-prefilled slot is recoverable, a
        // pointer table left pointing at slot s is not.
        self.kv_rebase(0)?;
        r
    }

    pub(crate) fn prefill_slot_cached(
        &mut self,
        slot: usize,
        prompt: &[u32],
        resume: u32,
        arm: u32,
    ) -> Result<u32> {
        self.kv_rebase(slot)?;
        let result = (|| {
            let mut from = resume;
            if resume > 0 {
                self.restore_carried(slot)?;
            } else if arm > 0 {
                let chunks = self.plan_for(arm)?;
                for step in self.chunk_steps_from(&chunks, 0, arm)? {
                    self.prefill_chunk(prompt, step)?;
                }
                self.snapshot_carried(slot, arm)?;
                from = arm;
            }
            let end = prompt.len() as u32;
            let chunks = self.plan_for(end - from)?;
            for step in self.chunk_steps_from(&chunks, from, end)? {
                self.prefill_chunk(prompt, step)?;
            }
            self.read_sampled()
        })();
        self.kv_rebase(0)?;
        result
    }

    /// Rows a prefill of `n_prompt` tokens WRITES, which is the padded bucket
    /// cover, not `n_prompt`. `prefill_prepare` zero-pads the last chunk out to
    /// its bucket width and those pad rows write KV (nothing reads them —
    /// `n_kv` bounds every later read at `c0 + clen`), so the backing has to
    /// cover them or the pad write faults.
    ///
    /// NOT CLAMPED TO `max_ctx`, and it used to be. `.min(self.max_ctx)` made this
    /// function contradict its own doc comment: the cover is exactly the count of
    /// rows the kernels WILL write, so clamping it returns a number that is not
    /// that, and the caller then backs fewer rows than the hardware touches. See
    /// [`AmdEngine::refuse_overlong_cover`] for what the caller does about it.
    pub(super) fn prefill_rows(&self, n_prompt: u32) -> u32 {
        let cover: u32 = self
            .plan_for(n_prompt)
            .map(|c| c.iter().sum())
            .unwrap_or(n_prompt);
        cover.max(n_prompt)
    }

    /// Refuse a prompt whose PADDED cover runs past the compiled context.
    ///
    /// `plan_chunks` covers a prompt with compiled bucket widths, so the last
    /// chunk is rounded UP: at `max_ctx = 1500` a 1499-token prompt plans as
    /// `1024 + 512 = 1536`. Every admission check upstream tests `n_prompt`
    /// (`prefill` here, `EngineServe::prefill` at `>= max_ctx`), and 1499 passes
    /// all of them — but the kernels execute the full bucket and write padded KV
    /// rows through 1535, into a cache whose geometry is `max_ctx` rows.
    ///
    /// The old code hid this by clamping [`AmdEngine::prefill_rows`] to `max_ctx`,
    /// which does not make the writes stop — it only stops the ROWS FROM BEING
    /// BACKED. Under `PLOW_VMM_KV` that is a fault on unmapped VA; without VMM it
    /// is a silent write past the end of the KV tensor into whatever the allocator
    /// placed next. The second is the one worth refusing for: it corrupts a
    /// neighbour and reports nothing.
    ///
    /// A refusal rather than a bigger allocation, because the allocation is not
    /// this layer's to grow: `max_ctx` is read out of the compiled `in.pos` tensor
    /// and `VmmPool::ensure_rows` clamps to `geo.max_ctx` independently, so both
    /// the reservation and the mapping are sized by the PACKET. Making the padded
    /// cover fit is an emitter-side decision (pad the KV geometry to the worst
    /// bucket overshoot, or compile a terminal context-sized bucket); until it is
    /// made, this is the boundary that says so instead of writing past it.
    ///
    /// The refused band is narrow — only prompts within one bucket-rounding of
    /// `max_ctx` — and the message names all four numbers so the fix is obvious.
    pub(super) fn refuse_overlong_cover(&self, n_prompt: u32) -> Result<()> {
        let cover = self.prefill_rows(n_prompt);
        if cover as usize > self.max_ctx {
            return Err(RuntimeError::ContextLength(format!(
                "prompt of {n_prompt} tokens plans as {:?} = {cover} padded rows, past max_ctx \
                 {}. The kernels write every row of the last bucket, so this would write KV rows \
                 [{}, {cover}) outside the cache. Shorten the prompt, or recompile with a \
                 prefill bucket that lands on {} without overshooting.",
                self.plan_for(n_prompt).unwrap_or_default(),
                self.max_ctx,
                self.max_ctx,
                self.max_ctx,
            )));
        }
        Ok(())
    }

    /// Map physical backing for `seq` out to `rows`. No-op without VMM.
    pub(super) fn vmm_ensure(&self, seq: usize, rows: u32) -> Result<()> {
        if let Some(v) = &self.vmm {
            v.ensure_rows(seq, rows)?;
        }
        if let Some(v) = &self.shared_prefix {
            v.ensure_rows(seq, rows)?;
        }
        Ok(())
    }

    /// KV rows the chunk's kernels write: the whole bucket, or `clen` on a ragged bucket.
    pub(super) fn chunk_rows(&self, step: ChunkStep) -> u32 {
        if self.ragged_bucket(step.prog).is_some() {
            step.clen
        } else {
            self.progs[step.prog].t
        }
    }

    /// PCI address of this rank's GPU, `dddd:bb:dd.f`.
    pub fn pci_bdf(&self) -> Option<String> {
        self.be.pci_bdf()
    }

    /// Dispatches this rank has published that have not completed (diagnostic).
    pub(crate) fn in_flight(&self) -> i64 {
        self.be.in_flight()
    }

    /// Driver mappings `ensure_rows` has made on this rank so far (one `map` call each).
    pub(crate) fn kv_mappings(&self) -> u64 {
        let vmm = self.vmm.as_ref().map_or(0, |v| {
            let s = v.stats();
            s.blocks_created + s.blocks_reused
        });
        vmm + self.shared_prefix.as_ref().map_or(0, |v| v.mappings())
    }

    /// Map the block holding the row after `step`'s last KV row, if it is not mapped yet.
    ///
    /// Called between a chunk's enqueue and its drain: the mapping then overlaps the chunk's
    /// GPU time instead of running inside the next decode's `decode_prepare`, which ensures
    /// `frontier + 1` for the same slot in the same tick and would otherwise map the block
    /// synchronously on the engine thread (~40 ms at TP8 for the 99-block MLA boundary). The
    /// mapped set is exactly what that decode maps, so the memory budget is unchanged; when the
    /// next chunk covers the row, it is what its `prefill_prepare` would map. `ensure_rows`
    /// clamps at `max_ctx`, so the last row of the context maps nothing.
    ///
    /// Mapping VA the GPU is not touching while it runs is what the pre-mapper thread already
    /// does; here it stays on the engine thread. Failures are not fatal here: the decode's
    /// `vmm_ensure` is the correctness backstop and surfaces the real error.
    ///
    /// With `--amd-kv-map-next-chunk`, `next` (the same prompt's following chunk) extends the
    /// range to that chunk's `c0 + rows`: exactly the rows its `prefill_prepare` ensures one
    /// chunk later on the same slot, so that call becomes a frontier read. The rows lie past
    /// everything the running chunk writes (`c0 + rows`, pad included) or reads, and the plan
    /// covers them, so the slot holds no block it would not hold one chunk later.
    pub fn prefill_map_ahead(&self, step: ChunkStep, next: Option<ChunkStep>) {
        let rt = &crate::config::RuntimeConfig::get().amd;
        let end = step.c0.saturating_add(self.chunk_rows(step));
        let next_end = next
            .filter(|_| rt.kv_map_next_chunk)
            .map(|n| n.c0.saturating_add(self.chunk_rows(n)));
        let Some(rows) = map_ahead_rows(end, rt.kv_map_ahead, next_end, self.max_ctx) else {
            return;
        };
        if let Err(e) = self.vmm_ensure(self.kv_slot, rows) {
            tracing::warn!(error = %e, slot = self.kv_slot, end, rows, "kv map-ahead failed");
        }
    }

    /// Release slot `seq`'s physical backing, remap its row 0, and CLEAR any
    /// carried recurrent state.
    ///
    /// Called when a slot is handed to a NEW sequence: the outgoing sequence's
    /// blocks are what a growable pool exists to reclaim. Row 0 goes straight
    /// back because an idle row still writes KV at `pos = 0`.
    ///
    /// # The clear, and why the KV cache does not need one but KDA does
    ///
    /// An append-only KV cache carries nothing between sequences: `kvlen` returns
    /// to 0, every row the new sequence reads is a row it wrote, and the stale
    /// bytes underneath are unreachable. That is the whole argument behind
    /// [`kv_skips_zeroing`], and it is why handing over a slot costs a pointer
    /// remap and no memset.
    ///
    /// [`is_carried_state`] tensors break that argument: the KDA recurrence READS
    /// `state` on its very first token, and the conv arms read a window that is
    /// supposed to hold the `W - 1` tokens before the sequence began. With no
    /// clear, "the tokens before this sequence began" were the previous REQUEST's
    /// — so a second prompt started from the first one's accumulated state.
    ///
    /// THE CLEAR IS WHOLE-TENSOR, AND AT `batch > 1` THAT IS NOW WRONG. This comment
    /// used to say the state was not per-slot; it is, since `declare_kda_state` gained
    /// `slots` and `k3.rs` passes `slots = t` for a sequence-rows program
    /// (`crates/devgen/src/k3.rs`, `RowKind::Sequences`). So `kv.{layer}.state` and the
    /// conv states hold B INDEPENDENT recurrences, and the `memset` below zeroes ALL of
    /// them — admitting into slot 2 would wipe slots 0/1/3 mid-stream.
    ///
    /// That is latent rather than live only because this function used to be called ONLY on
    /// the single-GPU path, and the shipped K3 config is TP8 — so on TP nothing cleared
    /// carried state at all and every request after the first on a slot inherited the
    /// previous one's recurrence across 69 of K3's 93 layers.
    ///
    /// # BOTH HALVES ARE FIXED HERE
    ///
    /// The clear is now PER SLOT, and [`AmdTpGroup::begin_slot`] calls it on every rank.
    ///
    /// The stride is `len / batch`, which is right because these tensors are SLOT-MAJOR by
    /// construction: `declare_kda_state` sizes `state` as `state_elems * 4 * slots` and
    /// `conv_state` as `proj * conv_w * 4 * slots`, and the kernels index them as
    /// `st_h + t*bstride` with `bstride = H*D*D` (state) and `C*W` (conv) — the same
    /// `[slot][...]` layout the memset now assumes. `slots` is `t` for a sequence-rows
    /// program and 1 otherwise, so at `batch == 1` this is byte-identical to the old
    /// whole-tensor clear.
    ///
    /// `kv.blkres` is EXCLUDED at `batch > 1`, and that is deliberate rather than an
    /// oversight. It is `[T][nb_cap][hidden]` sized at `max(T_max, B)` rows — T_max being
    /// the widest PREFILL bucket — so `len / batch` is NOT its row stride and a per-slot
    /// memset would clear the wrong bytes. It also carries nothing across steps: layer 0
    /// is a snapshot layer that resets the ring every forward pass, so each pass
    /// re-establishes it. Clearing it was always belt-and-braces; skipping it at `batch > 1`
    /// is strictly safer than clearing every live slot's rows.
    pub fn begin_slot(&mut self, seq: usize) -> Result<()> {
        if self.k_state_clear.is_some() {
            self.prepare_device_state_clear(seq)?;
            self.enqueue_state_clear(seq)?;
            return self.drain();
        }
        self.clear_state_serial(seq)
    }

    pub fn device_state_clear_enabled(&self) -> bool {
        self.k_state_clear.is_some()
    }

    pub fn prepare_device_state_clear(&mut self, seq: usize) -> Result<()> {
        if seq >= self.batch {
            return Err(RuntimeError::Device(format!(
                "prepare_device_state_clear {seq} past batch {}",
                self.batch
            )));
        }
        if let Some(v) = &self.vmm {
            v.begin_seq(seq);
            v.ensure_rows(seq, 1)?;
        }
        self.reset_shared_prefix(seq)?;
        self.kda_conv_alt_stale[seq] = false;
        Ok(())
    }

    pub fn enqueue_state_clear(&self, seq: usize) -> Result<()> {
        if seq >= self.batch {
            return Err(RuntimeError::Device(format!(
                "enqueue_state_clear {seq} past batch {}",
                self.batch
            )));
        }
        let Some(k) = self.k_state_clear else {
            return Err(RuntimeError::Device(
                "device recurrent-state clear kernel was not loaded".into(),
            ));
        };
        let Some(ranges) = &self.d_state_clear else {
            return Ok(());
        };
        let arg = StateClearArgs {
            ranges: ranges.base,
            n_ranges: self.n_state_clear,
            slot: seq as u32,
        };
        EngineDevice::launch_kernel(
            &*self.be,
            k,
            self.n_state_clear,
            256,
            0,
            as_bytes(std::slice::from_ref(&arg)),
            None,
        )
    }

    pub(super) fn clear_state_serial(&mut self, seq: usize) -> Result<()> {
        if seq >= self.batch {
            return Err(RuntimeError::Device(format!(
                "begin_slot {seq} past batch {}",
                self.batch
            )));
        }
        if let Some(v) = &self.vmm {
            v.begin_seq(seq);
            v.ensure_rows(seq, 1)?;
        }
        self.reset_shared_prefix(seq)?;
        for (i, name) in self.tensor_names.iter().enumerate() {
            if !is_carried_state(name) {
                continue;
            }
            let m = &self.devp[i];
            if m.base == 0 || m.len == 0 {
                continue;
            }
            if self.batch == 1 {
                EngineDevice::memset_d8(&*self.be, m.base, 0, m.len as usize)?;
                continue;
            }
            // See the doc above: only the slot-major carried tensors can be strided.
            if name.contains("blkres") {
                continue;
            }
            let b = self.batch as u64;
            if m.len % b != 0 {
                return Err(RuntimeError::Device(format!(
                    "carried-state tensor {name} is {} bytes, not divisible by batch {b} — \
                     its slot stride is unknown, so clearing it would corrupt live slots",
                    m.len
                )));
            }
            let stride = m.len / b;
            EngineDevice::memset_d8(&*self.be, m.base + stride * seq as u64, 0, stride as usize)?;
        }
        self.kda_conv_alt_stale[seq] = false;
        Ok(())
    }

    pub(super) fn sync_kda_conv_alt(&mut self, slot: usize) -> Result<()> {
        if !self.kda_conv_alt_stale.get(slot).copied().unwrap_or(false) {
            return Ok(());
        }
        self.be.memcpy_dtod_batch(&self.kda_conv_bank_pairs)?;
        self.kda_conv_alt_stale[slot] = false;
        Ok(())
    }

    /// Bytes one slot's carried recurrent state occupies.
    pub fn carried_bytes(&self) -> u64 {
        self.carried_slot.iter().map(|&(_, n)| n).sum()
    }

    /// The DSA key-pool size the prefill programs group rows by (non-packed `DsaPoolCompress`,
    /// `i[6] != 1`, pool size `i[1]`), or 1. Every chunk base and prefix snapshot keeps this
    /// alignment (`serve::engine::prefix_plan`, [`crate::exec::kvrow::dsa_pool_chunk_base_aligned`]).
    pub fn dsa_pool_align(&self) -> u32 {
        self.pf_src
            .iter()
            .flatten()
            .filter(|d| d.op == DevOp::DsaPoolCompress as u16 && d.i[6] != 1)
            .map(|d| d.i[1].max(1))
            .max()
            .unwrap_or(1)
    }

    /// Has slot `slot` got a prefix snapshot armed?
    pub fn has_snapshot(&self, slot: usize) -> bool {
        self.prefix_rows.get(slot).copied().unwrap_or(0) > 0
            && (self.prefix_regions.as_ref().is_some_and(Vec::is_empty)
                || self.prefix_snap.get(slot).is_some_and(Option::is_some))
    }

    /// Snapshot budget for this rank: an explicit `--vmm-cache-mib` or 0 (no fixed cap).
    /// `vram_bytes` is a ROCr pool attribute read, not a device round trip, and this runs per
    /// admission, not per step.
    pub(super) fn prefix_cache_cap(&self) -> u64 {
        crate::config::RuntimeConfig::get().prefix_cache_cap_bytes(self.be.vram_bytes())
    }

    pub fn prefix_cache_capable(&self) -> bool {
        let cap = self.prefix_cache_cap();
        self.shared_prefix.is_some()
            || (self.vmm.is_none()
                && self.prefix_regions.as_ref().is_some_and(|regions| {
                    cap == 0 || regions.iter().map(prefix::Region::bytes).sum::<u64>() <= cap
                }))
    }

    pub fn shared_prefix_enabled(&self) -> bool {
        self.shared_prefix.is_some()
    }

    pub fn attach_shared_prefixes(ranks: &mut [Self], slot: usize, prompt: &[u32]) -> Result<u32> {
        if ranks.is_empty()
            || ranks
                .iter()
                .any(|e| !e.shared_prefix_enabled() || slot >= e.batch)
        {
            return Err(RuntimeError::Device(
                "shared prefix attachment requires every rank and a valid slot".into(),
            ));
        }
        shared_prefix::attach_ranks(ranks, slot, prompt, |rank| {
            rank.shared_prefix.as_mut().expect("validated above")
        })
    }

    pub fn reset_shared_prefix(&mut self, slot: usize) -> Result<()> {
        if let Some(cache) = &mut self.shared_prefix {
            cache.begin_slot(slot)?;
        }
        Ok(())
    }

    pub fn publish_shared_prefix(
        &mut self,
        slot: usize,
        prompt: &[u32],
        frontier: u32,
    ) -> Result<()> {
        if let Some(cache) = &mut self.shared_prefix {
            cache.publish_completed_chunk(slot, prompt, frontier)?;
        }
        Ok(())
    }

    pub fn shared_prefix_publishes_at(&self, prompt_len: usize, frontier: u32) -> bool {
        self.shared_prefix
            .as_ref()
            .is_some_and(|cache| cache.publishes_at(prompt_len, frontier))
    }

    /// Stash a completed chunk's publish; `SharedPrefix::defer_publish` states the invariant.
    pub fn defer_shared_prefix_publish(
        &mut self,
        slot: usize,
        prompt: &Arc<[u32]>,
        frontier: u32,
    ) -> Result<()> {
        if let Some(cache) = &mut self.shared_prefix {
            cache.defer_publish(slot, Arc::clone(prompt), frontier)?;
        }
        Ok(())
    }

    pub fn flush_shared_prefix_publish(&mut self) -> Result<()> {
        if let Some(cache) = &mut self.shared_prefix {
            cache.flush_publish()?;
        }
        Ok(())
    }

    pub fn release_shared_prefix(&mut self, slot: usize) {
        if let Some(cache) = &mut self.shared_prefix {
            cache.release(slot);
        }
    }

    pub fn vmm_prefix_probe(&self) -> Option<crate::memory::vmm::PrefixProbe> {
        self.shared_prefix.as_ref().and_then(|p| p.prefix_probe())
    }

    pub fn vmm_stats_handle(&self) -> Option<crate::memory::vmm::VmmStatsHandle> {
        self.shared_prefix.as_ref().and_then(|p| p.stats_handle())
    }

    pub fn kv_row_bytes(&self) -> u64 {
        if let Some(shared) = &self.shared_prefix {
            shared.row_bytes()
        } else if let Some(vmm) = &self.vmm {
            vmm.geometry().row_bytes()
        } else {
            0
        }
    }

    pub(super) fn evict_prefix_snapshot(&mut self, keep: usize, also_keep: usize) -> bool {
        let victim = (0..self.batch)
            .filter(|&slot| slot != keep && slot != also_keep && self.prefix_snap[slot].is_some())
            .min_by_key(|&slot| self.prefix_used[slot]);
        if let Some(slot) = victim {
            self.prefix_snap[slot] = None;
            self.prefix_rows[slot] = 0;
            true
        } else {
            false
        }
    }

    /// Capture slot `slot`'s recurrent state and sliding KV, so a later prompt sharing the prefix that
    /// produced it can resume from here instead of re-prefilling those tokens.
    ///
    /// This is the half of prefix caching that a KV cache alone cannot provide. Reusing KV rows
    /// `[0, P)` is positional and free — identical tokens at identical positions give identical
    /// K/V. The KDA recurrence is not positional: resuming at `P` requires the STATE at `P`, and
    /// there is no way to rewind it. So the state at `P` is copied out and copied back.
    ///
    /// The snapshot is exact rather than approximate because `rebase_chunk` sets every KDA op's
    /// row count to `clen`, not to the padded bucket width — so a chunk with `clen == P` leaves
    /// the recurrence at exactly `P` and the split point needs no bucket alignment.
    pub fn snapshot_carried(&mut self, slot: usize, rows: u32) -> Result<()> {
        if slot >= self.batch {
            return Err(RuntimeError::Device(format!(
                "snapshot_carried {slot} past batch {}",
                self.batch
            )));
        }
        self.sync_kda_conv_alt(slot)?;
        let total = self.prefix_regions.as_ref().map_or_else(
            || self.carried_bytes(),
            |regions| regions.iter().map(prefix::Region::bytes).sum(),
        );
        if total == 0 {
            self.prefix_rows[slot] = rows;
            return Ok(());
        }
        if !self.alloc_prefix_snap(slot, slot, total)? {
            return Ok(());
        }
        self.prefix_tick += 1;
        self.prefix_used[slot] = self.prefix_tick;
        let dst_base = self.prefix_snap[slot]
            .as_ref()
            .expect("just allocated")
            .base;
        let pairs = self.prefix_copy_pairs(slot, rows, dst_base, false, None);
        // ONE completion wait for all 276 tensors. Per-copy `memcpy_dtod` blocks the host on its
        // own signal, and at this count that synchronisation — not the 56 MiB — is the cost.
        let t = std::time::Instant::now();
        self.copy_dtod_batch(&pairs)?;
        self.prefix_rows[slot] = rows;
        crate::obs::pfx::SNAP.add(t.elapsed().as_nanos() as u64);
        Ok(())
    }

    /// [`Self::snapshot_carried`] for several slots behind ONE completion wait (a packed
    /// launch finishes up to eight prompts). Buffers are allocated first, so an eviction that
    /// lands on an earlier slot of the batch drops that slot before any copy targets it.
    pub fn snapshot_carried_many(&mut self, items: &[(usize, u32)]) -> Result<()> {
        if let Some(&(slot, _)) = items.iter().find(|&&(slot, _)| slot >= self.batch) {
            return Err(RuntimeError::Device(format!(
                "snapshot_carried {slot} past batch {}",
                self.batch
            )));
        }
        let total = self.prefix_regions.as_ref().map_or_else(
            || self.carried_bytes(),
            |regions| regions.iter().map(prefix::Region::bytes).sum(),
        );
        let mut armed = Vec::with_capacity(items.len());
        for &(slot, rows) in items {
            self.sync_kda_conv_alt(slot)?;
            if total == 0 {
                self.prefix_rows[slot] = rows;
            } else if self.alloc_prefix_snap(slot, slot, total)? {
                self.prefix_tick += 1;
                self.prefix_used[slot] = self.prefix_tick;
                armed.push((slot, rows));
            }
        }
        let mut pairs = Vec::new();
        armed.retain(|&(slot, _)| self.prefix_snap[slot].is_some());
        for &(slot, rows) in &armed {
            let dst_base = self.prefix_snap[slot]
                .as_ref()
                .expect("retained above")
                .base;
            pairs.extend(self.prefix_copy_pairs(slot, rows, dst_base, false, None));
        }
        let t = std::time::Instant::now();
        if !pairs.is_empty() {
            self.copy_dtod_batch(&pairs)?;
        }
        for &(slot, rows) in &armed {
            self.prefix_rows[slot] = rows;
        }
        crate::obs::pfx::SNAP.add(t.elapsed().as_nanos() as u64);
        Ok(())
    }

    /// Device-to-device copies for prefix snapshots. With `PLOW_AMD_SNAP_KERNEL` they are one
    /// dispatch on this engine's queue, ordered after the prefill that produced the state and
    /// before any later launch that mutates it, so the host does not wait. The piece table
    /// alternates halves: a tick drains its own launches before the next snapshot, so the half
    /// being rewritten is never one a pending dispatch still reads.
    pub(super) fn copy_dtod_batch(&mut self, pairs: &[(u64, u64, u64)]) -> Result<()> {
        let Some(kernel) = self.k_copy_pairs else {
            return self.be.memcpy_dtod_batch(pairs);
        };
        const PIECE: u64 = 1 << 20;
        let mut pieces: Vec<[u64; 3]> = Vec::with_capacity(pairs.len() * 2);
        for &(dst, src, bytes) in pairs {
            let mut off = 0;
            while off < bytes {
                let n = PIECE.min(bytes - off);
                pieces.push([dst + off, src + off, n]);
                off += n;
            }
        }
        if pieces.is_empty() {
            return Ok(());
        }
        let need = pieces.len() * 24;
        if self
            .copy_pieces
            .as_ref()
            .is_none_or(|&(_, _, cap)| cap < need)
        {
            let cap = need.next_power_of_two().max(1 << 16);
            let d = EngineDevice::alloc(&*self.be, 2 * cap as u64)?;
            let h = EngineDevice::host_alloc_pinned(&*self.be, cap)?;
            self.copy_pieces = Some((d, h, cap));
        }
        self.copy_flip = !self.copy_flip;
        let (d, h, cap) = self.copy_pieces.as_mut().expect("allocated above");
        let dst = d.base + if self.copy_flip { *cap as u64 } else { 0 };
        h.as_mut_slice()[..need].copy_from_slice(as_bytes(&pieces));
        self.be.memcpy_htod_pinned(dst, &h.as_slice()[..need])?;
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct Args {
            pieces: u64,
            n: u32,
            _pad: u32,
        }
        let args = Args {
            pieces: dst,
            n: pieces.len() as u32,
            _pad: 0,
        };
        EngineDevice::launch_kernel(
            &*self.be,
            kernel,
            pieces.len() as u32,
            256,
            0,
            as_bytes(std::slice::from_ref(&args)),
            None,
        )
    }

    /// Give `slot` a snapshot buffer of `total` bytes, evicting least recently used snapshots
    /// other than `slot`'s and `also_keep`'s. `false` when nothing more can be evicted.
    pub(super) fn alloc_prefix_snap(
        &mut self,
        slot: usize,
        also_keep: usize,
        total: u64,
    ) -> Result<bool> {
        if self.prefix_snap[slot].is_some() {
            return Ok(true);
        }
        let cap = self.prefix_cache_cap();
        while cap > 0
            && self
                .prefix_snap
                .iter()
                .flatten()
                .map(|m| m.len)
                .sum::<u64>()
                + total
                > cap
        {
            if !self.evict_prefix_snapshot(slot, also_keep) {
                return Ok(false);
            }
        }
        loop {
            match EngineDevice::alloc(&*self.be, total) {
                Ok(mem) => {
                    self.prefix_snap[slot] = Some(mem);
                    return Ok(true);
                }
                Err(RuntimeError::Oom(_)) => {
                    if !self.evict_prefix_snapshot(slot, also_keep) {
                        return Ok(false);
                    }
                }
                Err(error) => return Err(error),
            }
        }
    }

    /// Can a prefix move between slots ([`AmdEngine::clone_prefix`])?
    pub fn prefix_clone_capable(&self) -> bool {
        self.prefix_clone.is_some() && self.shared_prefix.is_none()
    }

    /// Copy `src`'s armed prefix into `dst`: its snapshot of the carried state (into `dst`'s own
    /// snapshot buffer) and the first `prefix_rows[src]` rows of every full-context KV cache. The
    /// live carried state of `dst` is untouched, so a `false` (no snapshot to copy, no buffer, no
    /// clone geometry) leaves `dst` exactly as a miss would. On `true`, `dst` holds `src`'s
    /// prefix as if it had prefilled it, and the usual resume restores the state.
    ///
    /// Safe against a live `src`: its rows below the snapshot are never written again (decode and
    /// throwaway rows land at or past its position, and a reprefill invalidates the snapshot
    /// first), and the snapshot buffer only changes on `src`'s own arm.
    pub fn clone_prefix(&mut self, src: usize, dst: usize) -> Result<bool> {
        if src == dst || src >= self.batch || dst >= self.batch || !self.has_snapshot(src) {
            return Ok(false);
        }
        let Some(spans) = self.prefix_clone.clone() else {
            return Ok(false);
        };
        let rows = self.prefix_rows[src];
        self.prefix_rows[dst] = 0;
        let mut pairs = Vec::new();
        if let Some(src_mem) = &self.prefix_snap[src] {
            let (src_base, total) = (src_mem.base, src_mem.len);
            if !self.alloc_prefix_snap(dst, src, total)? {
                return Ok(false);
            }
            let dst_mem = self.prefix_snap[dst].as_ref().expect("just allocated");
            if dst_mem.len != total {
                return Ok(false);
            }
            pairs.push((dst_mem.base, src_base, total));
        }
        for span in &spans {
            let base = self.devp[span.tensor].base;
            let (from, to) = (
                base + span.slot_bytes * src as u64,
                base + span.slot_bytes * dst as u64,
            );
            span.copy_spans(rows, |offset, bytes| {
                pairs.push((to + offset, from + offset, bytes))
            });
        }
        let t = std::time::Instant::now();
        self.be.memcpy_dtod_batch(&pairs)?;
        crate::obs::pfx::SNAP.add(t.elapsed().as_nanos() as u64);
        self.prefix_tick += 1;
        self.prefix_used[src] = self.prefix_tick;
        self.prefix_used[dst] = self.prefix_tick;
        self.prefix_rows[dst] = rows;
        Ok(true)
    }

    pub(super) fn prefix_copy_pairs(
        &self,
        slot: usize,
        rows: u32,
        buffer: u64,
        restore: bool,
        dirty_rows: Option<u32>,
    ) -> Vec<(u64, u64, u64)> {
        let capacity = self
            .prefix_regions
            .as_ref()
            .map_or(self.carried_slot.len(), |regions| {
                regions.iter().map(prefix::Region::max_copies).sum()
            });
        let mut pairs = Vec::with_capacity(capacity);
        let mut offset = 0;
        if let Some(regions) = &self.prefix_regions {
            for region in regions {
                let base = self.devp[region.tensor].base + region.slot_bytes * slot as u64;
                let mut add = |dst, src, bytes| {
                    let (snapshot, live) = (buffer + offset + dst, base + src);
                    pairs.push(if restore {
                        (live, snapshot, bytes)
                    } else {
                        (snapshot, live, bytes)
                    });
                };
                if restore {
                    if let Some(dirty) = dirty_rows {
                        region.restore_spans(rows, dirty, &mut add);
                    } else {
                        region.copy_spans(rows, &mut add);
                    }
                } else {
                    region.copy_spans(rows, &mut add);
                }
                offset += region.bytes();
            }
        } else {
            for &(index, stride) in &self.carried_slot {
                let (snapshot, live) = (
                    buffer + offset,
                    self.devp[index].base + stride * slot as u64,
                );
                pairs.push(if restore {
                    (live, snapshot, stride)
                } else {
                    (snapshot, live, stride)
                });
                offset += stride;
            }
        }
        pairs
    }

    /// Put slot `slot`'s carried state back to its snapshot. The inverse of
    /// [`AmdEngine::snapshot_carried`]; a no-op refusal if nothing is armed.
    pub fn restore_carried(&mut self, slot: usize) -> Result<()> {
        if !self.has_snapshot(slot) {
            return Err(RuntimeError::Device(format!(
                "restore_carried: slot {slot} has no snapshot"
            )));
        }
        if self.prefix_regions.as_ref().is_some_and(Vec::is_empty) {
            return Ok(());
        }
        self.prefix_tick += 1;
        self.prefix_used[slot] = self.prefix_tick;
        let src_base = self.prefix_snap[slot].as_ref().expect("checked").base;
        let pairs = self.prefix_copy_pairs(slot, self.prefix_rows[slot], src_base, true, None);
        let t = std::time::Instant::now();
        self.be.memcpy_dtod_batch(&pairs)?;
        self.kda_conv_alt_stale[slot] = false;
        crate::obs::pfx::RESTORE.add(t.elapsed().as_nanos() as u64);
        Ok(())
    }

    /// Restore the saved recurrent state and only the sliding-cache rows that the outgoing
    /// request could have overwritten after this snapshot.
    pub fn restore_carried_since(&mut self, slot: usize, dirty_until: u32) -> Result<()> {
        if !self.has_snapshot(slot) {
            return Err(RuntimeError::Device(format!(
                "restore_carried_since: slot {slot} has no snapshot"
            )));
        }
        if self.prefix_regions.as_ref().is_some_and(Vec::is_empty) {
            return Ok(());
        }
        let rows = self.prefix_rows[slot];
        let actual = dirty_until.saturating_sub(rows).saturating_add(1);
        let dirty_rows = self
            .plan_for(actual)
            .ok()
            .and_then(|chunks| chunks.into_iter().try_fold(0u32, u32::checked_add))
            .unwrap_or(u32::MAX);
        self.prefix_tick += 1;
        self.prefix_used[slot] = self.prefix_tick;
        let src_base = self.prefix_snap[slot].as_ref().expect("checked").base;
        let pairs = self.prefix_copy_pairs(slot, rows, src_base, true, Some(dirty_rows));
        let t = std::time::Instant::now();
        self.be.memcpy_dtod_batch(&pairs)?;
        self.kda_conv_alt_stale[slot] = false;
        crate::obs::pfx::RESTORE.add(t.elapsed().as_nanos() as u64);
        Ok(())
    }

    /// [`AmdEngine::chunk_steps`] starting at an arbitrary token offset.
    ///
    /// `from > 0` is a prefix-cache resume: the KV for `[0, from)` is already resident and this
    /// covers `[from, n_prompt)`. Nothing about the chunk itself is special — an ordinary second
    /// chunk is already in exactly this position, attending over KV it did not write.
    pub fn chunk_steps_from(
        &self,
        chunks: &[u32],
        from: u32,
        n_prompt: u32,
    ) -> Result<Vec<ChunkStep>> {
        chunk_steps_over(
            |ch| {
                self.prefill_rungs()
                    .find(|&(_, rows)| rows == ch)
                    .map(|(prog, _)| prog)
            },
            chunks,
            from,
            n_prompt,
        )
    }

    /// Pool counters (`blocks_live` is the HBM the KV cache actually holds).
    pub fn vmm_stats(&self) -> Option<crate::memory::vmm::VmmStats> {
        self.vmm.as_ref().map(|v| v.stats())
    }

    /// Stage the per-sequence `pos` and `kvlen` for a batched decode step.
    ///
    /// Factored out of [`Self::decode_step_batched`] because the TENSOR-PARALLEL path needs the
    /// same staging without the launch: `AmdTpGroup::submit_decode` owns
    /// zero-all-then-launch-all across ranks, so it must prepare every rank first and launch them
    /// together. Duplicating this there is how the two would drift — and the failure would be a
    /// rank feeding one sequence a stale position, which is silent.
    ///
    /// `patch_kvrow` runs only at `batch == 1`. Above it, `i[3]` is dead: `devgen` arms
    /// `i[6] = n_batch_kv` on the decode `HeadNormRope` and the kernel takes BOTH the write row
    /// and the RoPE angle from `pos[t]`, so the host must not patch a single write row it no
    /// longer owns.
    pub fn decode_prepare_batched(&mut self, pos: &[u32], kvlen: &[u32]) -> Result<()> {
        let b = self.batch;
        check_decode_rows(b, pos, kvlen)?;
        // The bound lives HERE, not only in `decode_step_batched`: the TP path
        // (`amd_tp::submit_decode_batched`) calls this directly, so a guard one
        // level up left tensor-parallel decode with no refusal at all — an
        // over-long `pos` walked past the KV geometry. Every other decode entry
        // (B=1 `decode_prepare`, batched, both CUDA paths) checks it.
        if let Some(&p) = pos.iter().find(|&&p| p as usize >= self.max_ctx) {
            return Err(RuntimeError::Device(format!(
                "position {p} past max_ctx {}",
                self.max_ctx
            )));
        }
        if self.vmm.is_some() || self.shared_prefix.is_some() {
            let tick =
                crate::obs::tick::on().then(|| (std::time::Instant::now(), self.kv_mappings()));
            for (slot, &position) in pos.iter().enumerate() {
                self.vmm_ensure(slot, position + 1)?;
            }
            if let Some((t, maps)) = tick {
                crate::obs::tick::decode_vmm(
                    t.elapsed().as_nanos() as u64,
                    self.kv_mappings() - maps,
                );
            }
        }
        self.sync_kda_conv_alt(self.kv_slot)?;
        // ONE split count covers every row of the dispatch. Any count is CORRECT
        // for any row (a split is a partition of that row's own KV window), so
        // this is purely policy: size it for the LONGEST sequence, the one whose
        // latent stream the splits exist to parallelise.
        if let Some(&k) = kvlen.iter().max() {
            self.patch_mla_nsplit(k)?;
        }
        if b == 1 {
            self.patch_kvrow(self.decode, pos[0])?;
        }
        self.arm_sparse_mla_decode(kvlen);
        self.arm_index_fp8_decode(pos, kvlen);
        {
            let s = self.h_scalar.as_mut_slice();
            for (i, p) in pos.iter().enumerate() {
                s[i * 4..i * 4 + 4].copy_from_slice(&p.to_le_bytes());
            }
            for (i, k) in kvlen.iter().enumerate() {
                s[(b + i) * 4..(b + i) * 4 + 4].copy_from_slice(&k.to_le_bytes());
            }
        }
        let d_pos = self.devp[self.need(self.t_pos, "in.pos")?].base;
        let d_kvlen = self.devp[self.need(self.t_kvlen, "in.kvlen")?].base;
        self.be.memcpy_htod_pinned_batch(&[
            (d_pos, &self.h_scalar.as_slice()[..b * 4]),
            (d_kvlen, &self.h_scalar.as_slice()[b * 4..b * 8]),
        ])?;
        Ok(())
    }

    /// One decode step for ALL `batch` sequences, returning each one's sampled
    /// token.
    ///
    /// `pos` and `kvlen` are per-sequence and may be RAGGED at `batch > 1`.
    ///
    /// Ragged used to be refused here on the grounds that the KV write row is
    /// one host-patched immediate (`i[3]`). That is only true of a `batch == 1`
    /// program. `devgen` arms `i[6] = n_batch_kv` on every decode `HeadNormRope`
    /// when `t > 1`, and the kernel then takes BOTH the write row and the RoPE
    /// angle from `pos[t]` — `op_norm.h`:
    ///   `obase = (t*nhead + hh) * out_stride + (pos[t] & kv_mask)`, `p = pos[t] * H2`
    /// — while `flash_decode` reads `kv_len[b]` and bases K/V/Q at
    /// `b * n_kv_head`. So every position-dependent term is already
    /// per-sequence; nothing about a common `pos` was load-bearing. `i[3]` is
    /// dead on this arm, and `patch_kvrow` is skipped rather than fed a lie.
    ///
    /// At `batch == 1` the legacy single-ring formula still applies and `i[3]`
    /// is still the write row, so that path is unchanged.
    pub fn decode_step_batched(&mut self, pos: &[u32], kvlen: &[u32]) -> Result<Vec<u32>> {
        self.decode_step_batched_at(pos, kvlen, self.decode)
    }

    /// [`Self::decode_step_batched`] on a NAMED decode rung (`decode_prog_for`).
    ///
    /// `pos`/`kvlen` still carry all `batch` slots — the tensors are sized at the widest rung
    /// and a narrow rung simply reads the prefix it advances. Rows the rung does not cover are
    /// NOT stepped on the device, which is exactly the wasted work the ladder exists to skip;
    /// the caller guarantees they hold no live sequence.
    pub fn decode_step_batched_at(
        &mut self,
        pos: &[u32],
        kvlen: &[u32],
        dp: usize,
    ) -> Result<Vec<u32>> {
        self.run_decode_batched_at(pos, kvlen, dp, None)?;
        let rows = (self.progs[dp].t as usize).min(self.batch);
        let mut ids = self.read_sampled_batched(rows)?;
        ids.resize(self.batch, 0);
        Ok(ids)
    }

    pub(crate) fn decode_batched_deferred_at(
        &mut self,
        pos: &[u32],
        kvlen: &[u32],
        dp: usize,
        step: usize,
        quantum: usize,
    ) -> Result<()> {
        if !self.deferred_token_capture_available()
            || step >= quantum
            || quantum > DEFERRED_TOKEN_MAX_STEPS
        {
            return Err(RuntimeError::Rejected(
                "invalid deferred decode quantum".into(),
            ));
        }
        self.run_decode_batched_at(pos, kvlen, dp, Some((step, quantum)))
    }

    pub(super) fn run_decode_batched_at(
        &mut self,
        pos: &[u32],
        kvlen: &[u32],
        dp: usize,
        capture: Option<(usize, usize)>,
    ) -> Result<()> {
        let b = self.batch;
        if pos.len() != b || kvlen.len() != b {
            return Err(RuntimeError::Device(format!(
                "decode_step_batched wants {b} positions and {b} kvlens, got {} and {}",
                pos.len(),
                kvlen.len()
            )));
        }
        if let Some(&p) = pos.iter().find(|&&p| p as usize >= self.max_ctx) {
            return Err(RuntimeError::Device(format!(
                "position {p} past max_ctx {}",
                self.max_ctx
            )));
        }
        // Decode derives each sequence's own block; a base left rebased by a
        // prefill would funnel all B into one slot's cache.
        if self.kv_slot != 0 {
            return Err(RuntimeError::Device(format!(
                "decode with the KV base rebased onto slot {} — prefill_slot must \
                 restore it",
                self.kv_slot
            )));
        }
        self.decode_prepare_batched(pos, kvlen)?;

        self.run_with_capture(dp, self.decode_kernel_for(dp), capture)?;

        // Hand the pre-mapper the new frontier so the next block is mapped
        // BEFORE a step needs it. Never blocks; `vmm_ensure` above is the
        // correctness backstop if it falls behind.
        if let Some(v) = &self.vmm {
            for (i, &p) in pos.iter().enumerate() {
                v.advise(i, p + 1);
            }
        }
        Ok(())
    }

    /// The `b` tokens the DEVICE sampled into `in.ids`, one per sequence slot.
    ///
    /// The batched twin of [`AmdEngine::read_sampled`], and factored out of `decode_step_batched`
    /// so the TP group can read per-slot ids too: `AmdTpGroup::complete_decode` returns one id per
    /// RANK (it is an agreement check across shards), which at B>1 collapses B sequences to one.
    pub fn read_sampled_batched(&mut self, b: usize) -> Result<Vec<u32>> {
        let src = self.devp[self.need(self.t_ids, "in.ids")?].base;
        let slab = self.h_scalar.as_mut_slice();
        self.be.memcpy_dtoh_pinned(&mut slab[..b * 4], src)?;
        Ok(self.h_scalar.as_slice()[..b * 4]
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().expect("4")))
            .collect())
    }

    /// Seed `in.ids` with a starting token.
    ///
    /// Needed exactly once, before the first decode step. After that the device
    /// writes its own sampled token there and the host must NOT touch it — see
    /// the module note on why `in.ids` is absent from the per-step uploads.
    ///
    /// Decoding from position 0 with a seeded id is a genuinely self-contained
    /// forward pass: the step writes KV row 0 and attends over exactly `[0,1)`,
    /// so nothing is read that was not written. Starting mid-context without a
    /// prefill would attend over KV rows nobody ever wrote, which is how a run
    /// samples the same id every step and looks like a working decoder.
    pub fn seed_ids(&mut self, ids: &[u32]) -> Result<()> {
        let n = ids.len().min(self.h_scalar.len() / 4);
        {
            let s = self.h_scalar.as_mut_slice();
            for (i, id) in ids[..n].iter().enumerate() {
                s[i * 4..i * 4 + 4].copy_from_slice(&id.to_le_bytes());
            }
        }
        let dst = self.devp[self.need(self.t_ids, "in.ids")?].base;
        self.be
            .memcpy_htod_pinned(dst, &self.h_scalar.as_slice()[..n * 4])
    }

    /// Publish the per-row participation mask for the next decode dispatch.
    ///
    /// `parked[s] != 0` parks row `s`: its KDA recurrence and conv window are left ALONE for that
    /// dispatch. The sense is inverted deliberately — an all-zero (or never-written) mask means
    /// every row participates, so a caller that does not know about the mask cannot break the
    /// model by omitting it. `amd-bench` is exactly such a caller. Everything else about the row still runs — `t` is compiled, so the GEMVs and the
    /// KV write happen regardless — and that is fine, because those are the parts an idle or
    /// mid-prefill row can safely redo. The recurrence is the part it cannot.
    ///
    /// Native FP8 indexer packets require a complete mask and suppress parked cache appends.
    /// Other blobs without `in.parked` ignore this.
    pub fn upload_parked(&mut self, parked: &[u32]) -> Result<()> {
        if self.index_fp8.is_some() {
            for prog in &mut self.progs {
                for route in &mut prog.decode_routes {
                    if let DecodeSegmentRoute::IndexFp8(route) = route {
                        route.set_parked(&[]);
                    }
                }
            }
            if parked.len() != self.batch || self.t_active.is_none() {
                return Err(RuntimeError::Device(
                    "native FP8 indexer requires a complete parked mask".into(),
                ));
            }
        }
        let Some(t) = self.t_active else {
            return Ok(());
        };
        let n = parked.len().min(self.batch);
        {
            let s = self.h_scalar.as_mut_slice();
            for (i, a) in parked[..n].iter().enumerate() {
                s[i * 4..i * 4 + 4].copy_from_slice(&a.to_le_bytes());
            }
        }
        let dst = self.devp[t].base;
        self.be
            .memcpy_htod_pinned(dst, &self.h_scalar.as_slice()[..n * 4])?;
        if self.index_fp8.is_some() {
            for prog in &mut self.progs {
                for route in &mut prog.decode_routes {
                    if let DecodeSegmentRoute::IndexFp8(route) = route {
                        route.set_parked(parked);
                    }
                }
            }
        }
        Ok(())
    }

    /// Whether model weights were bound at load. A `false` here means the
    /// timings are real and the tokens are not.
    pub fn weights_bound(&self) -> bool {
        self.weights_bound
    }

    /// The decode program's index, for callers that want [`AmdEngine::run`]. This is the
    /// WIDEST rung, which is the one whose `t` matches `in.kvlen` and therefore the only
    /// safe answer for a caller that does not know the ladder exists (`amd-bench`, the TP
    /// audit, `patch_kvrow`).
    pub fn decode_prog(&self) -> usize {
        self.decode
    }

    /// Does this blob carry a prefill bucket ladder? `false` means the prompt has to be
    /// walked through a decode program one token at a time.
    ///
    /// Was `n_programs() == 1` at the call site, which a DECODE LADDER breaks: five rungs
    /// and no prefill is five programs and still decode-only.
    pub fn has_prefill(&self) -> bool {
        !self.prefill_ladder.is_empty()
    }

    /// Whether prefill program `prog` runs the gathered (DSA) attention arm: the indexer plus the
    /// sparse flash, whose cost is set by the selection width and not by the prior context.
    pub fn prefill_prog_sparse(&self, prog: usize) -> bool {
        self.progs[prog].role.is_prefill_side() && self.progs[prog].sparse_prefill
    }

    /// Compiled row count for a prefill program. Decode program indices are rejected.
    pub fn prefill_prog_t(&self, prog: usize) -> Option<u32> {
        match self.progs.get(prog).map(|p| p.role) {
            Some(ProgramRole::PrefillBucket { rows }) => Some(rows),
            _ => None,
        }
    }

    /// The decode rung widths, ascending. One entry without a ladder.
    pub fn decode_rungs(&self) -> Vec<u32> {
        self.decode_ladder
            .iter()
            .map(|&p| self.progs[p].t)
            .collect()
    }

    /// THE LADDER SELECTION: the program index of the NARROWEST decode rung that advances
    /// at least `rows` sequence slots.
    ///
    /// `rows` is a SLOT COUNT, not a live-request count, and the difference is the whole
    /// correctness argument: slot `s` is only advanced by a rung whose width exceeds `s`, so
    /// the caller must pass `highest_live_slot + 1`. A sequence parked in slot 5 while rung 4
    /// runs would have its position stepped on the host and never on the device.
    ///
    /// Saturates at the widest rung, so an out-of-range `rows` degrades to today's behaviour
    /// rather than refusing — the slot itself is bounded by `batch` elsewhere.
    pub fn decode_prog_for(&self, rows: usize) -> usize {
        let rows = if self.tp.is_some() {
            rows.max(crate::config::RuntimeConfig::get().amd_decode_min_rung())
        } else {
            rows
        };
        self.decode_ladder
            .iter()
            .copied()
            .find(|&p| self.progs[p].t as usize >= rows)
            .unwrap_or(self.decode)
    }

    /// The armed dense-exact rung of ladder program `dp`'s width.
    pub fn dense_exact_for(&self, dp: usize) -> Option<usize> {
        let t = self.progs[dp].t;
        let min_rung = if crate::config::RuntimeConfig::get()
            .amd
            .amd_decode_dense_max_ctx
            .is_some()
        {
            1
        } else {
            Self::DENSE_EXACT_MIN_RUNG
        };
        if t < min_rung || !self.decode_ladder.contains(&dp) {
            return None;
        }
        self.dense_exact_ladder
            .iter()
            .copied()
            .find(|&p| self.progs[p].t == t)
    }

    /// Narrower dense-exact rungs an older packet may carry are never dispatched (the emitter's
    /// `GLM_DENSE_EXACT_MIN_RUNG`).
    const DENSE_EXACT_MIN_RUNG: u32 = 8;

    /// The DSA selection width the dense-exact rungs stand in for.
    pub fn dense_exact_select_width(&self) -> u32 {
        self.dense_exact_select
    }

    /// The decode kernel handle.
    pub fn decode_kernel(&self) -> HsaKernel {
        self.k_decode
    }

    /// Task-13 per-rung object selection: the tier ladder from
    /// PLOW_HSACO_LOWRUNG (each entry pairing-checked at its own max) serves a
    /// rung on the NARROWEST object that fits it — the dead-lane cost of a
    /// GEMV bucket is paid per compiled MM, not per live row (r14/r15: rung 1
    /// on MM16 measured +35% TPOT over MM1). Everything wider than the last
    /// tier runs the primary object. Without tiers this is `decode_kernel()`.
    pub fn decode_kernel_for(&self, dp: usize) -> HsaKernel {
        let t = self.progs[dp].t;
        for &(max, k) in &self.decode_tiers {
            if t <= max {
                return k;
            }
        }
        self.k_decode
    }

    /// Task-9 round-7 data audit: the head of sequence slot `slot`'s region of
    /// every layer-0 KV ring buffer (via the same `kv_slot_stride` table the
    /// rebase uses, so the addressing under test is the addressing measured),
    /// plus any tensor by name via [`AmdEngine::snapshot_tensor`]. Debug
    /// instrument, only reachable under PLOW_TENS_SNAP.
    pub fn snapshot_kv_slot(
        &mut self,
        slot: usize,
        bytes: usize,
    ) -> Result<Vec<(String, Vec<u8>)>> {
        if slot >= self.batch {
            return Err(RuntimeError::Device(format!(
                "snapshot slot {slot} past engine batch {}",
                self.batch
            )));
        }
        let mut out = Vec::new();
        let picks: Vec<(usize, u64)> = self
            .kv_slot_stride
            .iter()
            .filter(|&&(i, _)| self.tensor_names[i].starts_with("kv.0."))
            .copied()
            .collect();
        for (i, stride) in picks {
            let len = bytes.min(stride as usize);
            let mut buf = vec![0u8; len];
            let name = self.tensor_names[i].clone();
            EngineDevice::download(&*self.be, &self.devp[i], stride * slot as u64, &mut buf)?;
            out.push((name, buf));
        }
        Ok(out)
    }

    /// Full download of a named tensor. Production callers validate the
    /// aggregate selection against a bounded byte budget before dispatch.
    pub fn snapshot_tensor(&mut self, name: &str) -> Result<Vec<u8>> {
        let i = self.need(self.tensor_names.iter().position(|x| x == name), name)?;
        let len = self.devp[i].len as usize;
        let mut buf = vec![0u8; len];
        EngineDevice::download(&*self.be, &self.devp[i], 0, &mut buf)?;
        Ok(buf)
    }

    /// Word 0 of every counter line of program `p`'s current bank — the task-9
    /// differential audit. A deterministic program must leave the IDENTICAL
    /// counter end-state every step; a per-tick diff on the same rung names the
    /// corrupted counter and therefore the packet. Debug instrument, off the
    /// hot path (only called under PLOW_CTR_SNAP).
    pub fn ctr_word0_snapshot(&mut self, p: usize) -> Result<Vec<u32>> {
        let g = &self.progs[p];
        let span = g.n_counter as usize * CTR_STRIDE_U32 * 4;
        let mut buf = vec![0u8; span];
        EngineDevice::download(
            &*self.be,
            &g.d_ctr,
            g.bank.current() as u64 * g.ctr_span,
            &mut buf,
        )?;
        Ok(buf
            .chunks_exact(CTR_STRIDE_U32 * 4)
            .map(|c| u32::from_le_bytes(c[..4].try_into().expect("4")))
            .collect())
    }

    /// Per-program compiled `T` (decode is 1).
    pub fn prog_t(&self, p: usize) -> u32 {
        self.progs[p].t
    }

    pub fn prog_dense_exact(&self, p: usize) -> bool {
        self.progs[p].role.is_dense_exact_rung()
    }

    /// Segment count for program `p`.
    pub fn prog_segments(&self, p: usize) -> usize {
        self.progs[p].seg_class.len()
    }

    pub fn prefill_launches(&self, p: usize) -> usize {
        self.prog_dispatch(p).launches()
    }

    /// Ordered host launches and their device-side XCD queue layout.
    pub(crate) fn segment_ops(&self, p: usize, seg: usize) -> &str {
        self.progs[p].seg_ops.get(seg).map_or("", String::as_str)
    }

    pub(crate) fn prog_dispatch(&self, p: usize) -> ProgramDispatch {
        let g = &self.progs[p];
        ProgramDispatch::classify(
            g.l2_domains,
            g.seg_class.len(),
            g.gq.as_ref().map_or(0, |q| q.n_seg as usize),
        )
    }

    pub fn schedulers(&self) -> (Sched, Sched) {
        (self.sched_prefill, self.sched_decode)
    }
}
