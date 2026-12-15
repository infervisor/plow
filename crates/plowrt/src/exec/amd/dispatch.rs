use super::*;

impl AmdEngine {
    pub fn arch(&self) -> &str {
        &self.arch
    }

    /// This rank's KV admission budget, or `None` when free memory was unreadable at load.
    pub fn kv_admission(&self) -> Option<crate::sched::admission::KvBudget> {
        self.kv_admission
    }

    pub fn max_ctx(&self) -> usize {
        self.max_ctx
    }

    pub fn n_programs(&self) -> usize {
        self.progs.len()
    }

    /// Device memory backing tensor `name`, for a weight loader to fill.
    pub fn tensor_slot(&self, name: &str) -> Option<&DeviceMem> {
        self.tensor_names
            .iter()
            .position(|x| x == name)
            .map(|i| &self.devp[i])
    }

    /// A model-only tensor handle, or a clear error naming what this asset is.
    pub(super) fn need(&self, h: Option<usize>, what: &str) -> Result<usize> {
        h.ok_or_else(|| {
            RuntimeError::Device(format!(
                "this blob has no `{what}` — it is a BLOCK asset (act.x in, act.x out), \
                 not a model, so token-level entry points do not apply to it"
            ))
        })
    }

    /// The lm_head instruction's tensor operands, as `(handle, name)`.
    ///
    /// The diagnostic for an all-zero `act.logits` with a healthy `act.hn`: a
    /// matmul whose WEIGHT operand resolved to nothing is memset to zero, and
    /// zero times a healthy activation is exactly all-zero logits with no error
    /// anywhere. Naming the operands is the difference between "the lm_head is
    /// wrong" and "the lm_head's B operand is a tensor nobody filled".
    pub fn lm_head_operands(&self, prog: usize) -> Option<(usize, u16, Vec<(usize, String)>)> {
        let insts = self.pf_src.get(prog)?;
        let t_logits = self.t_logits?;
        for (i, d) in insts.iter().enumerate() {
            let is_matmul = is_lm_head_matmul(d.op);
            if is_matmul && d.t[0] as usize == t_logits {
                let ops =
                    d.t.iter()
                        .enumerate()
                        .filter(|(_, &h)| (h as usize) < self.tensor_names.len())
                        .map(|(k, &h)| (k, self.tensor_names[h as usize].clone()))
                        .collect();
                // How many STREAM entries reference it, and in which segments.
                // An instruction the compiler emitted but no stream entry
                // schedules never runs, and its output tensor stays exactly as
                // the loader left it — zero. That is indistinguishable from a
                // broken kernel unless you look here.
                let mut n_ent = 0usize;
                let mut segs: Vec<u16> = Vec::new();
                for e in &self.pf_stream[prog] {
                    if e.inst as usize == i {
                        n_ent += 1;
                        if !segs.contains(&e.seg) {
                            segs.push(e.seg);
                        }
                    }
                }
                segs.sort_unstable();
                *self.lm_detail.borrow_mut() = Some((d.blocks, d.i, n_ent, segs));
                return Some((i, d.op, ops));
            }
        }
        None
    }

    /// `(blocks, i[8])` of the lm_head, valid after [`AmdEngine::lm_head_operands`].
    pub fn lm_head_detail(&self) -> Option<(u16, [u32; 8], usize, Vec<u16>)> {
        self.lm_detail.borrow().clone()
    }

    /// Every tensor the blob declares, in handle order.
    pub fn tensor_names(&self) -> &[String] {
        &self.tensor_names
    }

    pub(super) fn check_packed_prefill_program(&self, prog: usize) -> Result<u32> {
        let program = self.progs.get(prog).ok_or_else(|| {
            RuntimeError::Device(format!("packed-prefill program {prog} is out of range"))
        })?;
        if program.role.is_decode_rung() {
            return Err(RuntimeError::Device(format!(
                "program {prog} is a decode rung, not a packed-prefill program"
            )));
        }
        check_packed_prefill_abi(self.packed_prefill_prefill_abi, false, false)?;
        if program.role.is_token_batch_body() {
            program
                .token_batch_native_routes
                .as_ref()
                .map_err(|e| RuntimeError::Device(e.clone()))?;
        }
        if program.prefill_routes.iter().any(|r| {
            matches!(
                r,
                PrefillSegmentRoute::MlaMaterializePack { .. }
                    | PrefillSegmentRoute::MlaMaterializedPrefill { .. }
            )
        }) {
            return Err(RuntimeError::Device(
                "materialized MLA prefill currently supports one exact initial sequence, not packed spans"
                    .into(),
            ));
        }
        if matches!(self.prog_dispatch(prog), ProgramDispatch::L2Domains(_)) {
            return Err(RuntimeError::Device(
                "packed-prefill family routing requires independent ordered segments; this legacy \
                 packet stores L2 domains in the segment field"
                    .into(),
            ));
        }
        if program.packed_dense {
            if !self.packed_prefill_dense {
                return Err(RuntimeError::Device(
                    "packed dense prefill requires plow_packed_prefill_dense_consumers_1 in every routed object".into(),
                ));
            }
            if let Some(error) = &program.packed_dense_error {
                return Err(RuntimeError::Device(error.clone()));
            }
        }
        if let Some(error) = &program.packed_sparse_error {
            return Err(RuntimeError::Device(error.clone()));
        }
        if program.packed_needs_mla && !program.packed_dense {
            if !program.packed_mla_compatible {
                return Err(RuntimeError::Device(
                    "packed-prefill MLA does not support NoPE or gathered/per-query selector packets"
                        .into(),
                ));
            }
            if !program.packed_mla_segmented {
                return Err(RuntimeError::Device(
                    "packed-prefill MLA consumer is in a mixed segment; re-emit with \
                     PLOW_EMIT_PACKED_PREFILL=1"
                        .into(),
                ));
            }
            // A body's MLA family segments run on the `_tb` twins (slot-band resolver); an
            // ordinary packed program on the shipped family objects. Each needs only its own.
            let (norm, flash, suffix) = if program.role.is_token_batch_body() {
                (
                    self.k_packed_mla_norm_tb.is_some(),
                    self.k_packed_mla_flash_tb.is_some(),
                    "_tb (PLOW_TOKEN_BATCH_TP_OBJECTS=1)",
                )
            } else {
                (
                    self.k_packed_mla_norm.is_some(),
                    self.k_packed_mla_flash.is_some(),
                    "",
                )
            };
            if program.packed_seg_family.contains(&5) && !norm {
                return Err(RuntimeError::Device(format!(
                    "packed-prefill MLA norm/cache segment requires interp_packed_mla_norm{suffix}"
                )));
            }
            // A flash segment on the dense MLA prefill route never reaches the family object.
            let interp_flash = program
                .packed_seg_family
                .iter()
                .zip(&program.prefill_routes)
                .any(|(&f, r)| f == 6 && !matches!(r, PrefillSegmentRoute::MlaPfDense(_)));
            if interp_flash && !flash {
                return Err(RuntimeError::Device(format!(
                    "packed-prefill MLA flash segment requires interp_packed_mla_flash{suffix}"
                )));
            }
        }
        if program.packed_needs_kda {
            if !program.packed_kda_compatible {
                return Err(RuntimeError::Device(
                    "packed-prefill KDA supports serial Conv3/state or complete BT64/BC16 chunk \
                     operator groups; gathered or double-buffered layouts remain disabled"
                        .into(),
                ));
            }
            if !program.packed_kda_segmented || self.k_packed_kda.is_none() {
                return Err(RuntimeError::Device(
                    "packed-prefill KDA requires pure family segments and \
                     interp_packed_kda; re-emit with PLOW_EMIT_PACKED_PREFILL=1 and build the \
                     optional family objects"
                        .into(),
                ));
            }
        }
        // The recurrent (D-class) audit. It is LAST because the family-specific refusals above
        // give a more useful message when they apply; it is a DEFAULT-DENY because everything
        // above is a series of "if this family, check that", and an operator family none of them
        // recognises used to fall straight through to `Ok`. On AMD that is not a slow path:
        // the interpreter's dispatch `default:` writes nothing and does not trap.
        program
            .packed_recurrent_spans
            .as_ref()
            .map_err(|error| RuntimeError::Device(error.clone()))?;
        Ok(program.t)
    }

    /// The most request spans one packed launch of this program may carry (§5.4's D-class limit),
    /// or `None` when the program cannot take the packed route at all. The scheduler asks BEFORE
    /// it touches cursors, so a legal plan is chosen rather than an illegal one refused.
    pub fn packed_prefill_span_limit(&self, prog: usize) -> Option<u32> {
        let recurrent = self
            .progs
            .get(prog)?
            .packed_recurrent_spans
            .as_ref()
            .ok()
            .copied()?;
        Some(match self.packed_prefill_terms(prog) {
            0 => recurrent,
            terms => recurrent.min(terms),
        })
    }

    /// Spans whose last row the packed sibling of rung `prog` samples (0 = none: a pack then
    /// carries only intermediate chunks).
    pub fn packed_prefill_terms(&self, prog: usize) -> u32 {
        packed_prefill_topology_index(prog, self.progs.len(), |candidate| {
            self.progs.get(candidate).map(|p| p.role)
        })
        .and_then(|sibling| self.progs.get(sibling))
        .map_or(0, |p| p.packed_terms)
    }

    /// Resolve an ordinary prefill rung to its packed-only sibling. Legacy
    /// single-topology blobs continue to validate the requested program itself.
    pub fn packed_prefill_prog_for(&self, prog: usize) -> Option<usize> {
        packed_prefill_topology_index(prog, self.progs.len(), |candidate| {
            self.progs.get(candidate).map(|p| p.role)
        })
        .filter(|&candidate| self.check_packed_prefill_program(candidate).is_ok())
    }

    /// Whether this exact prefill program has the packet ABI and every operator-family object
    /// needed by the packed route.
    pub fn packed_prefill_prog_capable(&self, prog: usize) -> bool {
        self.packed_prefill_prog_for(prog).is_some()
    }

    /// THE PREFILL BUCKET LADDER as `(program, rows)`, ascending by rows. Packed siblings and
    /// token-batch bodies share those widths but are not rungs, so the ROLE decides.
    pub(crate) fn prefill_rungs(&self) -> impl Iterator<Item = (usize, u32)> + '_ {
        self.prefill_ladder.iter().map(|&i| (i, self.progs[i].t))
    }

    /// Validate and upload one ragged packed-prefill descriptor. The binding is program-exact:
    /// every other program continues to receive null metadata in its kernarg.
    pub fn stage_packed_prefill(
        &mut self,
        prog: usize,
        spans: &[PrefillSpan],
        parked: &[u32],
    ) -> Result<()> {
        self.packed_prefill = None;
        let rung = self.check_packed_prefill_program(prog)?;
        // REFUSED, NOT TRUNCATED (plans/unified-token-batch.md §9, "Recurrent"). Executing the
        // first `limit` spans of a plan that asked for more is a silently short answer: the
        // requests whose spans were dropped keep their cursors and their KV frontiers are
        // committed by the caller on the strength of a launch that never covered them.
        let limit = self
            .progs
            .get(prog)
            .and_then(|p| p.packed_recurrent_spans.as_ref().ok().copied())
            .unwrap_or(u32::MAX);
        if spans.len() as u64 > u64::from(limit) {
            return Err(RuntimeError::Device(format!(
                "packed prefill plan has {} spans but program {prog} carries a recurrent operator                  limited to {limit} span(s) per launch (plans/unified-token-batch.md §5.4). The                  plan is refused, not truncated.",
                spans.len()
            )));
        }
        let binding = validate_packed_prefill(prog, rung, self.batch, spans, parked)?;
        if spans.len() > self.prefill_span_capacity || parked.len() > self.prefill_row_capacity {
            return Err(RuntimeError::Device(format!(
                "packed-prefill metadata exceeds staging capacity: spans {}/{}, rows {}/{}",
                spans.len(),
                self.prefill_span_capacity,
                parked.len(),
                self.prefill_row_capacity
            )));
        }

        let span_bytes = std::mem::size_of_val(spans);
        let parked_bytes = std::mem::size_of_val(parked);
        let parked_off = self.prefill_span_capacity * std::mem::size_of::<PrefillSpan>();
        self.h_prefill_meta.as_mut_slice()[..span_bytes].copy_from_slice(as_bytes(spans));
        self.h_prefill_meta.as_mut_slice()[parked_off..parked_off + parked_bytes]
            .copy_from_slice(as_bytes(parked));
        self.be.memcpy_htod_pinned_batch(&[
            (
                self.d_prefill_spans.base,
                &self.h_prefill_meta.as_slice()[..span_bytes],
            ),
            (
                self.d_prefill_parked.base,
                &self.h_prefill_meta.as_slice()[parked_off..parked_off + parked_bytes],
            ),
        ])?;
        self.stage_kv_spans(prog, spans)?;
        self.packed_prefill = Some(binding);
        Ok(())
    }

    /// Remove the current packed-prefill binding. Device buffers remain allocated for reuse.
    pub fn clear_packed_prefill(&mut self) {
        self.packed_prefill = None;
        self.packed_spans.clear();
    }

    /// Whether a span whose first row sits at absolute position `kv_row0` may be packed onto
    /// `prog` (an ordinary rung, its sibling, or a body): a sparse (DSA) rung's fixed-width CSR
    /// needs every row to own 2048 causal keys. Backend-neutral callers ask this before they
    /// plan; the staging path refuses the same spans by name.
    pub fn packed_span_admissible(&self, prog: usize, kv_row0: u32) -> bool {
        self.progs
            .get(prog)
            .is_none_or(|p| !p.sparse_prefill || kv_row0 >= amd_sparse_mla::SPAN_MIN_PRIOR)
    }

    /// Keep the staged spans on the host and upload their `PlowKvSpan` table for the
    /// host-launched sparse chain. Refuses spans the sparse rung cannot attend.
    pub(super) fn stage_kv_spans(&mut self, prog: usize, spans: &[PrefillSpan]) -> Result<()> {
        if self.progs[prog].sparse_prefill {
            if let Some(s) = spans
                .iter()
                .find(|s| s.kv_row0 < amd_sparse_mla::SPAN_MIN_PRIOR)
            {
                return Err(RuntimeError::Rejected(format!(
                    "packed span slot {} starts at position {} but program {prog} is a sparse \
                     (DSA) rung whose 2048-key selection needs kv_row0 >= {}; run this chunk isolated",
                    s.slot,
                    s.kv_row0,
                    amd_sparse_mla::SPAN_MIN_PRIOR
                )));
            }
        }
        let table = kv_span_table(spans, self.max_ctx as u32)?;
        let bytes = std::mem::size_of_val(table.as_slice());
        if bytes > self.h_kv_spans.as_slice().len() {
            return Err(RuntimeError::Device(format!(
                "KV span table of {} spans exceeds staging capacity {}",
                spans.len(),
                self.prefill_span_capacity
            )));
        }
        self.h_kv_spans.as_mut_slice()[..bytes].copy_from_slice(as_bytes(&table));
        self.be
            .memcpy_htod_pinned(self.d_kv_spans.base, &self.h_kv_spans.as_slice()[..bytes])?;
        self.packed_spans.clear();
        self.packed_spans.extend_from_slice(spans);
        Ok(())
    }

    /// The token-batch BODY programs of this blob as `(program, rows, band)`, ascending by
    /// rows (`packet::devbuild::TOKEN_BATCH_PROG`). Empty on a blob emitted without
    /// `PLOW_TOKEN_BATCH_TP`.
    /// Whether the blob carries any token-batch body program at all (refused or not).
    pub fn has_token_batch_bodies(&self) -> bool {
        self.progs.iter().any(|p| p.role.is_token_batch_body())
    }

    pub fn token_batch_bodies(&self) -> Vec<(usize, u32, u32)> {
        let mut out: Vec<(usize, u32, u32)> = self
            .progs
            .iter()
            .enumerate()
            .filter(|(_, p)| p.role.is_token_batch_body())
            .filter(|&(i, _)| {
                // Armed is not fires: a body the packed route would refuse at dispatch is left
                // out HERE, by name, so the serve layer never plans a step onto it.
                match self.check_packed_prefill_program(i) {
                    Ok(_) => true,
                    Err(e) => {
                        tracing::warn!(program = i, rows = self.progs[i].t, error = %e,
                            "token-batch body refused; not offered to the route");
                        false
                    }
                }
            })
            // Band 0 is not a band: the body carries no `Argmax` to sample it with.
            .filter_map(|(i, p)| {
                p.role
                    .token_batch_band()
                    .filter(|&b| b > 0)
                    .map(|b| (i, p.t, b))
            })
            .collect();
        out.sort_by_key(|&(_, rows, _)| rows);
        out
    }

    /// Stage one token-batch body step (`plans/unified-token-batch.md`, "AMD TP8 lowering
    /// decision"): a [`plow_asset::mixed_step::SpanCover::SlotBand`] plan whose band rows are
    /// this engine's KV slots. Uploads the span table and parked mask (the packed-prefill
    /// binding the body's family segments resolve rows through), grows VMM per mapped end,
    /// stages per-slot `in.kvlen` (band rows and spans share it — row t IS slot t), the
    /// plan's `in.ids`/`in.pos` for every row, and shrinks the T-row packets to the live row
    /// count. Dispatch is the caller's: on TP no rank may launch before every rank accepted the
    /// same plan.
    pub fn token_batch_body_prepare(
        &mut self,
        prog: usize,
        plan: &plow_asset::mixed_step::Plan,
    ) -> Result<()> {
        use plow_asset::mixed_step::SpanCover;
        let program = self.progs.get(prog).ok_or_else(|| {
            RuntimeError::Device(format!("token-batch body {prog} is out of range"))
        })?;
        if !program.role.is_token_batch_body() {
            return Err(RuntimeError::Device(format!(
                "program {prog} is not a token-batch body"
            )));
        }
        let rung = program.t;
        let SpanCover::SlotBand { band } = plan.cover else {
            return Err(RuntimeError::Rejected(
                "token-batch body needs a slot-band plan".into(),
            ));
        };
        let body_band = program.role.token_batch_band().filter(|&b| b > 0);
        if body_band != Some(band) {
            return Err(RuntimeError::Rejected(format!(
                "plan band {band} does not match token-batch body {prog}'s band {body_band:?}"
            )));
        }
        if plan.rows.len() != rung as usize {
            return Err(RuntimeError::Rejected(format!(
                "plan has {} rows, token-batch body {prog} is {rung} rows wide",
                plan.rows.len()
            )));
        }
        if self.kv_slot != 0 {
            return Err(RuntimeError::Device(format!(
                "token batch requires the shared KV base, currently rebased to slot {}",
                self.kv_slot
            )));
        }
        plow_asset::mixed_step::validate_slot_band(plan, self.batch, self.max_ctx as u32)
            .map_err(RuntimeError::Rejected)?;
        self.check_packed_prefill_program(prog)?;
        let spans = plan.prefill_spans.as_slice();
        let parked = plan.parked.as_slice();
        if spans.iter().any(|span| span.program as usize != prog) {
            return Err(RuntimeError::Rejected(
                "token-batch span names a program other than the staged body".into(),
            ));
        }
        if spans.len() > self.prefill_span_capacity || parked.len() > self.prefill_row_capacity {
            return Err(RuntimeError::Device(format!(
                "token-batch metadata exceeds staging capacity: spans {}/{}, rows {}/{}",
                spans.len(),
                self.prefill_span_capacity,
                parked.len(),
                self.prefill_row_capacity
            )));
        }
        self.packed_prefill = None;
        let span_bytes = std::mem::size_of_val(spans);
        let parked_bytes = std::mem::size_of_val(parked);
        let parked_off = self.prefill_span_capacity * std::mem::size_of::<PrefillSpan>();
        self.h_prefill_meta.as_mut_slice()[..span_bytes].copy_from_slice(as_bytes(spans));
        self.h_prefill_meta.as_mut_slice()[parked_off..parked_off + parked_bytes]
            .copy_from_slice(as_bytes(parked));
        self.be.memcpy_htod_pinned_batch(&[
            (
                self.d_prefill_spans.base,
                &self.h_prefill_meta.as_slice()[..span_bytes],
            ),
            (
                self.d_prefill_parked.base,
                &self.h_prefill_meta.as_slice()[parked_off..parked_off + parked_bytes],
            ),
        ])?;
        self.stage_kv_spans(prog, spans)?;
        self.packed_prefill = Some(PackedPrefillBinding {
            prog,
            n_spans: spans.len() as u32,
            n_rows: rung,
            token_batch: true,
        });
        self.upload_token_batch_descriptor(plan, rung, band)?;

        for &(slot, end) in &plan.mapped_ends {
            self.vmm_ensure(slot as usize, end)?;
            if !self.kda_conv_bank_pairs.is_empty() {
                self.kda_conv_alt_stale[slot as usize] = true;
            }
        }

        // Per-slot `in.kvlen`: the band's decode attention reads `kv_len[t]` for row t and the
        // packed flash reads `kv_len[span.slot]`, so one array serves both. A slot that is both
        // a parked band row and a live span takes the span's length.
        if let Some(t) = self.t_kvlen {
            let stage = self.h_scalar.as_mut_slice();
            for slot in 0..self.batch {
                stage[slot * 4..slot * 4 + 4].copy_from_slice(&1u32.to_le_bytes());
            }
            for (slot, row) in plan.rows.iter().take(band as usize).enumerate() {
                if plan.parked[slot] == 0 {
                    stage[slot * 4..slot * 4 + 4].copy_from_slice(&row.kv_len.to_le_bytes());
                }
            }
            for span in spans {
                let slot = span.slot as usize;
                let current =
                    u32::from_le_bytes(stage[slot * 4..slot * 4 + 4].try_into().expect("4"));
                stage[slot * 4..slot * 4 + 4]
                    .copy_from_slice(&current.max(span.kv_len).to_le_bytes());
            }
            self.be.memcpy_htod_pinned(
                self.devp[t].base,
                &self.h_scalar.as_slice()[..self.batch * 4],
            )?;
        }

        // `in.ids` / `in.pos` for every compiled row, straight from the plan: band rows carry
        // their token at their own position, span rows their prompt tokens, parked rows zero.
        let bytes = rung as usize * 4;
        {
            let s = self.h_scalar.as_mut_slice();
            s[..bytes * 2].fill(0);
            for (row, r) in plan.rows.iter().enumerate() {
                s[row * 4..row * 4 + 4].copy_from_slice(&r.token.to_le_bytes());
                let off = bytes + row * 4;
                s[off..off + 4].copy_from_slice(&r.position.to_le_bytes());
            }
        }
        let d_ids = self.devp[self.need(self.t_ids, "in.ids")?].base;
        let d_pos = self.devp[self.need(self.t_pos, "in.pos")?].base;
        self.be.memcpy_htod_pinned_batch(&[
            (d_ids, &self.h_scalar.as_slice()[..bytes]),
            (d_pos, &self.h_scalar.as_slice()[bytes..bytes * 2]),
        ])?;
        // Shrink the T-row packets to the live rows (band + spans). Band-width packets
        // (`i0 == band`) are not bucket-width and are left alone by the rebase.
        self.patch_prefill_rows(prog, 0, plan.real_rows, Some(rung))
    }

    /// Upload bytes into a named tensor (block I/O, and weight loaders).
    pub fn write_tensor(&mut self, name: &str, src: &[u8]) -> Result<()> {
        self.write_tensor_at(name, 0, src)
    }

    pub fn write_tensor_at(&mut self, name: &str, offset: u64, src: &[u8]) -> Result<()> {
        let capacity = self
            .tensor_bytes(name)
            .ok_or_else(|| RuntimeError::Device(format!("no tensor {name:?}")))?;
        if offset
            .checked_add(src.len() as u64)
            .is_none_or(|end| end > capacity)
        {
            return Err(RuntimeError::Device(format!(
                "upload exceeds tensor {name:?}"
            )));
        }
        let i = self
            .tensor_names
            .iter()
            .position(|x| x == name)
            .ok_or_else(|| RuntimeError::Device(format!("no tensor {name:?}")))?;
        EngineDevice::upload(&*self.be, &self.devp[i], offset, src)
    }

    /// Dump the decode program's `PlowTraceRec[n_stream]` to `path`.
    ///
    /// A no-op unless `PLOW_TRACE_RAW` was set when the engine was built — the
    /// buffer is not allocated otherwise. The records are the LAST launch's, so
    /// call this after a steady-state step, never after the warmup.
    ///
    /// The file is the raw device buffer: `n_stream` 40-byte records, slot
    /// `stream_ofs[cu] + pc`, each carrying `(cu, pc, inst, op, slice,
    /// t_arrive, t_ready, t_end)` in `s_memrealtime` ticks (100 MHz). An entry
    /// no workgroup reached is all-zero. `scripts/k3_trace_report.py` reads it.
    pub fn trace_write(&self, path: &Path) -> Result<()> {
        let Some(m) = &self.d_trace else {
            return Err(RuntimeError::Device(
                "trace buffer was not allocated — set PLOW_TRACE_RAW before loading".into(),
            ));
        };
        let bytes = self.trace_write_bytes.get();
        if bytes == 0 || bytes > self.trace_bytes {
            return Err(RuntimeError::Device(
                "trace buffer has no completed program extent".into(),
            ));
        }
        let mut buf = vec![0u8; bytes];
        EngineDevice::download(&*self.be, m, 0, &mut buf)?;
        std::fs::write(path, &buf)
            .map_err(|e| RuntimeError::Device(format!("{}: {e}", path.display())))
    }

    /// Read a named tensor back.
    pub fn read_tensor(&self, name: &str, dst: &mut [u8]) -> Result<()> {
        let i = self
            .tensor_names
            .iter()
            .position(|x| x == name)
            .ok_or_else(|| RuntimeError::Device(format!("no tensor {name:?}")))?;
        EngineDevice::download(&*self.be, &self.devp[i], 0, dst)
    }

    #[cfg(target_os = "linux")]
    pub fn kv_image_staging(&self) -> Arc<dyn crate::device::host_region::HostStaging> {
        self.be.clone()
    }

    pub fn kv_image_key(&self) -> Option<String> {
        self.kv_image_key.clone()
    }

    pub(super) fn kv_image_manifest(&self) -> Result<&plow_asset::live_kv::Manifest> {
        self.kv_image.as_ref().ok_or_else(|| {
            RuntimeError::Rejected("AMD KV image requires supported flat, single-rank KV".into())
        })
    }

    #[cfg(target_os = "linux")]
    pub(super) fn transfer_kv_image(
        &mut self,
        image: &crate::exec::kv_image::KvBytes,
        spans: &[crate::exec::kv_image::ImageSpan],
        export: bool,
    ) -> Result<bool> {
        match image.transfer(&*self.be, spans, &self.devp, export) {
            Ok(staged) => Ok(staged),
            Err(failure) if failure.unretired => {
                image.quarantine(
                    &mut self.devp,
                    &mut self._weight_slab,
                    &mut self.vmm,
                    self.be.clone(),
                );
                self.kv_image_key = None;
                Err(self.be.quarantine_staging(&failure.error))
            }
            Err(failure) => Err(failure.error),
        }
    }

    pub fn export_kv_image(
        &mut self,
        slot: usize,
        n: u32,
        out: &mut crate::serve::pd::KvBytes,
    ) -> Result<()> {
        self.export_kv_image_with(slot, n, out, None)
    }

    pub fn export_kv_image_stream(
        &mut self,
        slot: usize,
        n: u32,
        out: &mut crate::serve::pd::KvBytes,
        publish: &mut dyn FnMut(crate::serve::pd::KvBytes),
    ) -> Result<()> {
        self.export_kv_image_with(slot, n, out, Some(publish))
    }

    pub(super) fn export_kv_image_with(
        &mut self,
        slot: usize,
        n: u32,
        out: &mut crate::serve::pd::KvBytes,
        publish: Option<&mut dyn FnMut(crate::serve::pd::KvBytes)>,
    ) -> Result<()> {
        let slot = u32::try_from(slot)
            .map_err(|_| RuntimeError::Rejected("KV image: slot out of range".into()))?;
        let (spans, total) = crate::exec::kv_image::plan(self.kv_image_manifest()?, slot, n)?;
        self.drain()?;
        out.prepare(total as usize, hwspec::Vendor::Amd);
        out.export_with(publish, |out| {
            #[cfg(target_os = "linux")]
            if self.transfer_kv_image(out, &spans, true)? {
                return Ok(());
            }
            let crate::serve::pd::KvBytes::Pageable(out) = out else {
                return Err(RuntimeError::Device(
                    "KV image: unregistered export slab".into(),
                ));
            };
            for s in spans {
                EngineDevice::download(
                    &*self.be,
                    &self.devp[s.handle],
                    s.native_off,
                    &mut out[s.image_off as usize..(s.image_off + s.bytes) as usize],
                )?;
            }
            Ok(())
        })
    }

    pub fn import_kv_image(
        &mut self,
        slot: usize,
        n: u32,
        image: &crate::serve::pd::KvBytes,
    ) -> Result<()> {
        if !self.carried_slot.is_empty() || self.kv_image_has_drafter {
            return Err(RuntimeError::Rejected(
                "KV image import: packets with recurrent state or a drafter are not supported"
                    .into(),
            ));
        }
        if n as usize >= self.max_ctx {
            return Err(RuntimeError::ContextLength(
                "KV image import leaves no room for decode".into(),
            ));
        }
        let slot = u32::try_from(slot)
            .map_err(|_| RuntimeError::Rejected("KV image: slot out of range".into()))?;
        let (spans, total) = crate::exec::kv_image::plan(self.kv_image_manifest()?, slot, n)?;
        if total != image.len() as u64 {
            return Err(RuntimeError::Rejected(format!(
                "KV image import: image is {} bytes, this packet's is {total}",
                image.len()
            )));
        }
        self.drain()?;
        #[cfg(target_os = "linux")]
        if self.transfer_kv_image(image, &spans, false)? {
            return Ok(());
        }
        for s in spans {
            EngineDevice::upload(
                &*self.be,
                &self.devp[s.handle],
                s.native_off,
                &image[s.image_off as usize..(s.image_off + s.bytes) as usize],
            )?;
        }
        self.drain()
    }

    /// Read `dst.len()` bytes of a named tensor from byte `offset`.
    pub fn read_tensor_range(&self, name: &str, offset: u64, dst: &mut [u8]) -> Result<()> {
        let i = self
            .tensor_names
            .iter()
            .position(|x| x == name)
            .ok_or_else(|| RuntimeError::Device(format!("no tensor {name:?}")))?;
        if offset + dst.len() as u64 > self.devp[i].len {
            return Err(RuntimeError::Device(format!(
                "{name}: range {offset}+{} past {} bytes",
                dst.len(),
                self.devp[i].len
            )));
        }
        EngineDevice::download(&*self.be, &self.devp[i], offset, dst)
    }

    /// Byte size the blob declares for a tensor.
    pub fn tensor_bytes(&self, name: &str) -> Option<u64> {
        self.tensor_names
            .iter()
            .position(|x| x == name)
            .map(|i| self.devp[i].len)
    }

    /// DIAGNOSTIC: one slot's KV rows `[0, kv_len)` on the first and last layer (latent, rope,
    /// FP8 scale, index keys) as raw files `dir/<tag>.slot<slot>.kv.<layer>.<kind>.bin`.
    pub fn dump_slot_kv(&self, dir: &Path, tag: &str, slot: usize, kv_len: u32) -> Result<()> {
        if slot >= self.batch || kv_len as usize > self.max_ctx {
            return Err(RuntimeError::Device(
                "kv dump: slot or length past capacity".into(),
            ));
        }
        let io = |e: std::io::Error| RuntimeError::Device(format!("kv dump: {e}"));
        std::fs::create_dir_all(dir).map_err(io)?;
        let mut layers: Vec<u32> = self
            .tensor_names
            .iter()
            .filter_map(|n| n.strip_prefix("kv.")?.strip_suffix(".ckv")?.parse().ok())
            .collect();
        layers.sort_unstable();
        let layers: Vec<u32> = match (layers.first(), layers.last()) {
            (Some(&a), Some(&b)) if a != b => vec![a, b],
            (Some(&a), _) => vec![a],
            _ => Vec::new(),
        };
        for &l in &layers {
            for kind in ["ckv", "krot", "scale", "kidx", "kidx_fp8"] {
                let name = format!("kv.{l}.{kind}");
                let Some(i) = self.tensor_names.iter().position(|n| *n == name) else {
                    continue;
                };
                let slot_bytes = self.devp[i].len / self.batch as u64;
                let row_bytes = slot_bytes / self.max_ctx as u64;
                let bytes = if kind == "kidx_fp8" {
                    packet::ctx_bound::indexer_prefix_bytes(kv_len)
                } else {
                    row_bytes * kv_len as u64
                };
                if bytes > slot_bytes {
                    return Err(RuntimeError::Device(
                        "kv dump: packed prefix past slot".into(),
                    ));
                }
                let mut buf = vec![0u8; bytes as usize];
                EngineDevice::download(
                    &*self.be,
                    &self.devp[i],
                    slot as u64 * slot_bytes,
                    &mut buf,
                )?;
                std::fs::write(
                    dir.join(format!("{tag}.slot{slot}.kv.{l}.{kind}.bin")),
                    &buf,
                )
                .map_err(io)?;
            }
        }
        Ok(())
    }

    /// The KV slot the pointer table is currently rebased to (0 = the shared base).
    pub fn kv_slot(&self) -> usize {
        self.kv_slot
    }

    /// Build the kernarg block for program `p` at segment `seg`.
    pub(super) fn kernarg(&self, p: usize, seg: u32) -> DevProgram {
        let g = &self.progs[p];
        let binding = self.packed_prefill.filter(|_| {
            !g.packed_plain_segment
                .get(seg as usize)
                .copied()
                .unwrap_or(false)
        });
        let (prefill_spans, prefill_parked, n_prefill_spans, n_prefill_rows) =
            packed_prefill_kernarg(
                binding,
                p,
                self.d_prefill_spans.base,
                self.d_prefill_parked.base,
            );
        // PLOW_AMD_RIDER_KDA: the KDA family object sees the spans past the leading riders.
        let riders = if g.packed_seg_family.get(seg as usize) == Some(&7) {
            self.kda_rider_skip(p) as u32
        } else {
            0
        };
        let prefill_spans =
            prefill_spans + u64::from(riders) * std::mem::size_of::<PrefillSpan>() as u64;
        let n_prefill_spans = n_prefill_spans - riders;
        DevProgram {
            insts: g.d_inst.base,
            stream: g.d_stream.base,
            stream_ofs: g.d_sofs.base,
            stream_len: g.d_slen.base,
            waits: g.d_waits.base,
            succs: g.d_succs.base,
            // BANKED. `bank` is 0 for the whole life of a single-buffered
            // program, so this is the old expression there.
            counters: g.d_ctr.base + g.bank.current() as u64 * g.ctr_span,
            tensors: self.d_tens.base,
            // EVERY program traces, not just decode. The buffer is sized for the widest one
            // (see `d_trace`'s allocation), and each dispatch writes slot `base + ix` of its own
            // stream, so a run that prefills and then decodes leaves DECODE records behind —
            // which is why `amd-bench` dumps the prefill trace before the decode loop starts.
            trace: self.d_trace.as_ref().map_or(0, |m| m.base),
            cur_seg: seg,
            l2_domains: g.l2_domains,
            // Two-level cache maintenance. Handed to the device only when the OBJECT was built
            // for it; a stale object reads the field as ordinary padding, so an old cubin on a
            // new blob is inert rather than wrong.
            hier_base: g.hier_base,
            n_seg: g.seg_class.len() as u32,
            // Static-path segment windows. Set for every program: an unsegmented
            // one has a single window covering the whole stream, so the decode
            // path does exactly what the old full scan did.
            seg_ofs: if self.seg_window { g.d_seg_ofs.base } else { 0 },
            // Set unconditionally: they are 0 without a GQ appendix, and the
            // static kernel never reads them, so one path serves both.
            gq_stream: g.gq.as_ref().map_or(0, |q| q.d_stream.base),
            gq_seg_ofs: g.gq.as_ref().map_or(0, |q| q.d_seg_ofs.base),
            gq_cursor: g.gq.as_ref().map_or(0, |q| {
                q.d_cursor.base + g.bank.current() as u64 * q.cur_span
            }),
            // Single-GPU leaves all four at zero, and `n_gpu == 0` is the
            // interpreter's "not a group" convention (`tp_decode.c:551` fills
            // them only when `n_gpu > 1`). The collective opcodes never appear
            // in an unsharded program, so nothing reads them there.
            xctr: self.tp.map_or(0, |t| t.xctr),
            peer_scratch: self.tp.map_or(0, |t| t.peer_table),
            rank: self.tp.map_or(0, |t| t.rank),
            n_gpu: self.tp.map_or(0, |t| t.n_gpu),
            prefill_spans,
            prefill_parked,
            n_prefill_spans,
            n_prefill_rows,
            // Unified token batch: the shared descriptor, only while a slot-band body is staged
            // for THIS program. NULL is the documented "every existing path, bit for bit" value.
            token_batch: match (binding, self.d_token_batch.as_ref()) {
                (Some(b), Some(d)) if b.prog == p && b.token_batch => d.base,
                _ => 0,
            },
        }
    }

    /// Re-arm program `p`'s counters and GQ cursor.
    ///
    /// ONCE per dispatch group, NEVER per segment. A segment's producers ran in
    /// an earlier launch, so zeroing between segments unsatisfies them and the
    /// next segment waits on a count that will never come again.
    pub(super) fn rearm(&self, p: usize) -> Result<()> {
        self.rearm_bank(p, self.progs[p].bank.current())
    }

    /// Zero ONE bank of program `p`'s counters and GQ cursor.
    ///
    /// Split out of [`AmdEngine::rearm`] for the double-buffered [`AmdEngine::run`],
    /// which clears the bank the PREVIOUS dispatch dirtied rather than the one
    /// the next dispatch will read.
    pub(super) fn rearm_bank(&self, p: usize, bank: u32) -> Result<()> {
        let g = &self.progs[p];
        let n = g.n_counter as usize * CTR_STRIDE_U32 * 4;
        let mut zeroing: Vec<(u64, &[u8])> = Vec::with_capacity(2);
        if n > 0 {
            zeroing.push((
                g.d_ctr.base + bank as u64 * g.ctr_span,
                &self.h_zero.as_slice()[..n],
            ));
        }
        if let Some(q) = &g.gq {
            let n = q.n_seg.max(1) as usize * CTR_STRIDE_U32 * 4;
            zeroing.push((
                q.d_cursor.base + bank as u64 * q.cur_span,
                &self.h_zero.as_slice()[..n],
            ));
        }
        self.be.memcpy_htod_pinned_batch(&zeroing)?;
        Ok(())
    }

    /// Re-arm program `p`'s counters and cursor. Used by prefill and by TP's
    /// synchronous single-bank fallback.
    pub fn rearm_prog(&self, p: usize) -> Result<()> {
        self.rearm(p)
    }

    /// Pinned D2H of `bytes` from this rank's xctr base: the gates, then the status line.
    pub fn read_xstate_pinned(&mut self, xctr: u64, bytes: usize) -> Result<&[u8]> {
        let h = self
            .h_xctr
            .as_mut()
            .ok_or_else(|| RuntimeError::Device("rank has no TP xctr readback buffer".into()))?;
        let dst = h
            .as_mut_slice()
            .get_mut(..bytes)
            .ok_or_else(|| RuntimeError::Device("xctr readback past its buffer".into()))?;
        self.be.memcpy_dtoh_pinned(dst, xctr)?;
        Ok(&h.as_slice()[..bytes])
    }

    /// Whether TP may select this program's inactive local-counter bank.
    ///
    /// The preflight is separate so a group checks EVERY rank before changing
    /// any rank's bank selection.
    pub fn tp_counter_bank_ready(&self, p: usize) -> bool {
        !ctr_dbuf() || self.progs[p].bank.inactive_ready()
    }

    /// Whether TP should use the post-launch inactive-bank re-arm path.
    pub fn tp_counter_double_buffered(&self) -> bool {
        ctr_dbuf()
    }

    /// Select a clean counter bank for the next TP dispatch.
    ///
    /// With double-buffering disabled this performs the original synchronous
    /// current-bank re-arm. The caller must invoke it on every rank only after
    /// all rank preparation has succeeded.
    pub fn tp_begin_counter_bank(&self, p: usize) -> Result<()> {
        match self.progs[p].bank.begin_tp(ctr_dbuf()) {
            Ok(true) => Ok(()),
            Ok(false) => self.rearm(p),
            Err(()) => Err(RuntimeError::Device(format!(
                "program {p} inactive counter bank is stale: its previous post-launch re-arm \
                 did not complete; refusing to dispatch with uncleared local counters"
            ))),
        }
    }

    /// Re-arm the inactive TP counter/cursor bank after every rank has launched.
    ///
    /// The blocking SDMA copy overlaps the resident megakernels. The bank is
    /// marked reusable only after both its counter and optional GQ-cursor clears
    /// complete successfully.
    pub fn tp_rearm_inactive_counter_bank(&self, p: usize) -> Result<()> {
        if !ctr_dbuf() {
            return Ok(());
        }
        let bank = self.progs[p].bank.inactive();
        self.rearm_bank(p, bank)?;
        self.progs[p].bank.mark_inactive_ready();
        Ok(())
    }

    /// Number of segments in program `p`, and whether segment `seg` is class 4.
    pub fn segment_class(&self, p: usize, seg: usize) -> u8 {
        self.progs[p].seg_class[seg]
    }

    /// Enqueue ONE segment of program `p`. No re-arm, no drain.
    ///
    /// The building block of both the single-GPU segmented run and the TP
    /// per-segment rendezvous. Each launch memcpy's its own kernarg slot, so
    /// mutating `cur_seg` between launches is safe — every packet has already
    /// captured its own copy. An L2-placed program launches each ordered host
    /// segment once; all per-XCD queues for that segment drain concurrently.
    pub fn enqueue_segment(&mut self, p: usize, seg: usize) -> Result<()> {
        if self.segment_needs_prepare(p, seg)? {
            self.be.synchronize()?;
            self.prepare_segment_quiescent(p, seg)?;
        }
        self.enqueue_segment_prepared(p, seg)
    }

    pub(crate) fn enqueue_segment_prepared(&mut self, p: usize, seg: usize) -> Result<()> {
        check_packed_prefill_dispatch(self.packed_prefill, p)?;
        self.trace_write_bytes
            .set(self.progs[p].trace_records * TRACE_REC_BYTES);
        if let Some(PrefillSegmentRoute::XReduceAttnRes {
            device_args, grid, ..
        }) = self.progs[p].prefill_routes.get(seg).copied()
        {
            let kernel = self.k_xr_attnres.ok_or_else(|| {
                RuntimeError::Device(
                    "XReduceTwoShot+AttnRes segment has no exact capability object".into(),
                )
            })?;
            if device_args == 0 {
                return Err(RuntimeError::Device(
                    "XReduceTwoShot+AttnRes route has no device argument block".into(),
                ));
            }
            EngineDevice::launch_cooperative(
                &*self.be,
                kernel,
                grid,
                WG_THREADS_8,
                0,
                as_bytes(std::slice::from_ref(&device_args)),
                None,
            )?;
            self.seg_launches += 1;
            return Ok(());
        }
        if matches!(
            self.progs[p].prefill_routes.get(seg),
            Some(PrefillSegmentRoute::XReduceWaveRs | PrefillSegmentRoute::GraphPhaseXReduceWaveRs)
        ) {
            let kernel = self.k_xreduce_wave_rs.ok_or_else(|| {
                RuntimeError::Device(
                    "marked XReduceTwoShot segment has no packet-paired wave-RS object".into(),
                )
            })?;
            let arg = self.kernarg(p, seg as u32);
            EngineDevice::launch_cooperative(
                &*self.be,
                kernel,
                self.n_cu,
                WG_THREADS_8,
                0,
                kernarg_bytes(&arg),
                None,
            )?;
            self.seg_launches += 1;
            return Ok(());
        }
        if !prefill_segment_specialization_allowed(self.prog_dispatch(p)) {
            let arg = self.kernarg(p, seg as u32);
            EngineDevice::launch_cooperative(
                &*self.be,
                self.k_prefill,
                self.n_cu,
                WG_THREADS_8,
                0,
                kernarg_bytes(&arg),
                None,
            )?;
            self.seg_launches += 1;
            return Ok(());
        }
        if self.union_unread(p, seg) {
            return Ok(());
        }
        let active = self.packed_prefill.is_some_and(|b| b.prog == p);
        // The class-A native routes (fold, hipBLASLt, AITER MoE) run over the dense live rows
        // whether or not a packed binding is staged; the two sparse routes take the staged
        // spans (`stage_kv_spans`). An active binding used to skip every native route here and
        // hand the segment to the primary interpreter, which has no arm for these opcodes.
        if let Some(PrefillSegmentRoute::IndexFp8(route)) =
            self.progs[p].prefill_routes.get(seg).copied()
        {
            if active {
                return Err(RuntimeError::Device(
                    "FP8 prefill indexer has no packed-span route".into(),
                ));
            }
            let kernel = self.index_fp8_prefill.as_ref().ok_or_else(|| {
                RuntimeError::Device("FP8 prefill indexer has no loaded kernels".into())
            })?;
            kernel.enqueue(&self.be, route, &self.tens_table)?;
            self.seg_launches += route.launches() as u64;
            return Ok(());
        }
        if let Some(PrefillSegmentRoute::MlaPfDense(route)) =
            self.progs[p].prefill_routes.get(seg).copied()
        {
            let kernel = self.k_mla_pf_dense.ok_or_else(|| {
                RuntimeError::Device("dense MLA prefill segment has no loaded object".into())
            })?;
            if let Some(mut g) = route.gather_args().filter(|_| !self.dsa_pf_dense_chunk) {
                if active {
                    return Err(RuntimeError::Device(
                        "sparse MLA prefill gather has no packed-span form".into(),
                    ));
                }
                let gk = self.k_mla_pf_gather.ok_or_else(|| {
                    RuntimeError::Device("sparse MLA prefill gather entry not loaded".into())
                })?;
                if self.kv_slot != 0 {
                    let uni_ten = route
                        .gather
                        .map_or(packet::dev::TENSOR_NONE16, |(_, t, _)| t);
                    let fields: [(&mut u64, u16); 5] = [
                        (&mut g.opart, route.tens[0]),
                        (&mut g.mlpart, route.tens[1]),
                        (&mut g.q, route.tens[2]),
                        (&mut g.ckv, route.tens[3]),
                        (&mut g.uni, uni_ten),
                    ];
                    for (field, id) in fields {
                        if let Some(&(_, stride)) =
                            self.kv_slot_stride.iter().find(|(i, _)| *i == id as usize)
                        {
                            *field += stride * self.kv_slot as u64;
                        }
                    }
                }
                EngineDevice::launch_kernel(
                    &*self.be,
                    gk,
                    g.n_tok.div_ceil(8).max(1),
                    amd_mla_pf_dense::THREADS,
                    0,
                    as_bytes(std::slice::from_ref(&g)),
                    None,
                )?;
                self.seg_launches += 1;
                return Ok(());
            }
            let mut args = route.args;
            let grid = if active {
                // Span rows address the slot-0-based cache through `kv_base = slot * max_ctx`.
                if args.kv_stride as usize != self.max_ctx {
                    return Err(RuntimeError::Device(format!(
                        "dense MLA prefill spans need kv_stride {} == max_ctx {}",
                        args.kv_stride, self.max_ctx
                    )));
                }
                args.spans = self.d_kv_spans.base;
                args.n_spans = self.packed_spans.len() as u32;
                // No spans must not fall back to the kernel's single-sequence form.
                args.n_tok = 0;
                amd_mla_pf_dense::span_grid(&self.packed_spans, args.ns)
            } else {
                if self.kv_slot != 0 {
                    let fields: [&mut u64; 5] = [
                        &mut args.opart,
                        &mut args.mlpart,
                        &mut args.q,
                        &mut args.ckv,
                        &mut args.kv_len,
                    ];
                    for (id, field) in route.tens.iter().zip(fields) {
                        if let Some(&(_, stride)) =
                            self.kv_slot_stride.iter().find(|(i, _)| *i == *id as usize)
                        {
                            *field += stride * self.kv_slot as u64;
                        }
                    }
                }
                route.grid()
            };
            // Always one packet (the chain reservation counts it); an empty chunk launches one
            // workgroup that finds no work item.
            EngineDevice::launch_kernel(
                &*self.be,
                kernel,
                grid.max(1),
                amd_mla_pf_dense::THREADS,
                0,
                as_bytes(std::slice::from_ref(&args)),
                None,
            )?;
            self.seg_launches += 1;
            return Ok(());
        }
        if let Some(PrefillSegmentRoute::MlaFold(route)) =
            self.progs[p].prefill_routes.get(seg).copied()
        {
            let kernel = self.mla_fold.as_ref().ok_or_else(|| {
                RuntimeError::Device("native MLA fold has no loaded kernels".into())
            })?;
            kernel.enqueue(&self.be, route, &self.tens_table)?;
            self.seg_launches += 3;
            return Ok(());
        }
        // Class A (row-pure over the dense live rows): runs whether or not a packed binding is
        // staged, like the hipBLASLt route below.
        if let Some(PrefillSegmentRoute::HcAiter { inst, words, .. }) =
            self.progs[p].prefill_routes.get(seg).copied()
        {
            let [k16, k32, kpre] = self.k_hc_aiter.ok_or_else(|| {
                RuntimeError::Device("HcAiter prefill segment has no validated object".into())
            })?;
            let tens = &self.tens_table;
            let r = hc_aiter_build(&inst, &words, &|h| {
                let at = h as usize * 8;
                tens.get(at..at + 8)
                    .map(|b| u64::from_le_bytes(b.try_into().unwrap()))
            })?;
            let tm = if r.tile32 { 32 } else { 16 };
            self.be.launch_3d(
                if r.tile32 { k32 } else { k16 },
                [(r.post.m as u32).div_ceil(tm), 1, HC_AITER_SPLIT_K],
                256,
                as_bytes(std::slice::from_ref(&r.post)),
            )?;
            self.be.launch_3d_lds(
                kpre,
                [r.pre.m as u32, 1, 1],
                320,
                8192,
                as_bytes(std::slice::from_ref(&r.pre)),
            )?;
            self.seg_launches += 2;
            return Ok(());
        }
        if let Some(PrefillSegmentRoute::GemmGroup { args, grid, tens }) =
            self.progs[p].prefill_routes.get(seg).copied()
        {
            let kernel = self.k_gemm_group.ok_or_else(|| {
                RuntimeError::Device("grouped GEMM segment has no validated object".into())
            })?;
            let grid = self.seg_route_grid(p, seg, grid);
            let addr = |h: u16| {
                let at = usize::from(h) * 8;
                u64::from_le_bytes(self.tens_table[at..at + 8].try_into().unwrap())
            };
            let mut args = args;
            args.x = addr(tens[0]);
            args.w = addr(tens[1]);
            for g in 0..6 {
                if args.n[g] != 0 {
                    args.c[g] = addr(tens[2 + g]);
                }
            }
            let groups = self.gemm_group_groups(&args);
            if let Some(lt) = self.gemm_lt.as_ref().filter(|_| groups > 0) {
                lt.enqueue_group(
                    &self.be, args.x, args.w, &args.c, &args.n, groups, args.t, args.k,
                )?;
                self.seg_launches += groups as u64;
                if groups == 6 || args.n[groups] == 0 {
                    return Ok(());
                }
                // The unpinned tail groups stay on the grouped kernel.
                let skipped: u32 = args.n[..groups].iter().sum();
                args.w += u64::from(skipped) * u64::from(args.k) * 2;
                args.c.copy_within(groups.., 0);
                args.n.copy_within(groups.., 0);
                args.c[6 - groups..].fill(0);
                args.n[6 - groups..].fill(0);
                let grid = gemm_group_grid(args.t, &args.n);
                EngineDevice::launch_kernel(
                    &*self.be,
                    kernel,
                    grid,
                    512,
                    0,
                    as_bytes(std::slice::from_ref(&args)),
                    None,
                )?;
                self.seg_launches += 1;
                return Ok(());
            }
            EngineDevice::launch_kernel(
                &*self.be,
                kernel,
                grid,
                512,
                0,
                as_bytes(std::slice::from_ref(&args)),
                None,
            )?;
            self.seg_launches += 1;
            return Ok(());
        }
        if let Some(PrefillSegmentRoute::GemmLt(route)) =
            self.progs[p].prefill_routes.get(seg).copied()
        {
            let kernel = self.gemm_lt.as_ref().ok_or_else(|| {
                RuntimeError::Device("hipBLASLt projection route has no loaded kernel".into())
            })?;
            kernel.enqueue(&self.be, route, &self.tens_table)?;
            self.seg_launches += 1;
            return Ok(());
        }
        if let Some(PrefillSegmentRoute::Gemma4Glu(route)) =
            self.progs[p].prefill_routes.get(seg).copied()
        {
            let kernel = self.gemma4_glu.as_ref().ok_or_else(|| {
                RuntimeError::Device("native Gemma-4 dense GEMM route has no loaded kernel".into())
            })?;
            kernel.enqueue(&self.be, route, &self.tens_table)?;
            self.seg_launches += 1;
            return Ok(());
        }
        if let Some(PrefillSegmentRoute::GemmBlk(route)) =
            self.progs[p].prefill_routes.get(seg).copied()
        {
            let kernel = self.gemm_blk.as_ref().ok_or_else(|| {
                RuntimeError::Device("block-scale FP8 projection route has no loaded kernel".into())
            })?;
            kernel.enqueue(&self.be, route, &self.tens_table)?;
            for _ in 0..route.launches() {
                self.seg_launches += 1;
            }
            return Ok(());
        }
        if let Some(PrefillSegmentRoute::IndexTp(route)) =
            self.progs[p].prefill_routes.get(seg).copied()
        {
            let kernel = self.index_tp.as_ref().ok_or_else(|| {
                RuntimeError::Device("TP indexer route has no loaded kernels".into())
            })?;
            let spans = active.then(|| amd_index_tp::KvSpanTable {
                base: self.d_kv_spans.base,
                n: self.packed_spans.len() as u32,
            });
            kernel.enqueue(&self.be, route, &self.tens_table, self.tp.unwrap(), spans)?;
            self.seg_launches += route.launches() as u64;
            return Ok(());
        }
        if let Some(PrefillSegmentRoute::MoeAiter(route)) =
            self.progs[p].prefill_routes.get(seg).copied()
        {
            let kernel = self.moe_aiter.as_ref().ok_or_else(|| {
                RuntimeError::Device("AITER MoE route has no loaded kernels".into())
            })?;
            kernel.enqueue(&self.be, route, &self.tens_table)?;
            self.seg_launches += route.launches();
            return Ok(());
        }
        if let Some(PrefillSegmentRoute::SparseMla(route)) =
            self.progs[p].prefill_routes.get(seg).copied()
        {
            if active {
                let sparse = self.sparse_mla.as_ref().ok_or_else(|| {
                    RuntimeError::Device("sparse MLA route has no loaded kernels".into())
                })?;
                let launches =
                    sparse.enqueue_spans(&self.be, route, &self.tens_table, &self.packed_spans)?;
                self.seg_launches += launches as u64;
                return Ok(());
            }
            if route.active {
                let sparse = self.sparse_mla.as_ref().ok_or_else(|| {
                    RuntimeError::Device("sparse MLA route has no loaded kernels".into())
                })?;
                self.seg_launches += sparse.enqueue(
                    &self.be,
                    route,
                    &self.tens_table,
                    self.tp.map_or(0, |t| t.rank),
                )? as u64;
                return Ok(());
            }
            if route.split_row0 != 0 {
                let sparse = self.sparse_mla.as_ref().ok_or_else(|| {
                    RuntimeError::Device("sparse MLA route has no loaded kernels".into())
                })?;
                if route.native_lo {
                    let lo = sparse.enqueue_split_lo(&self.be, route, &self.tens_table)?;
                    let hi = sparse.enqueue_split(&self.be, route, &self.tens_table)?;
                    self.seg_launches += (lo + hi) as u64;
                    return Ok(());
                }
                // The interpreter launch below runs the segment's rows [0, split_row0).
                self.seg_launches +=
                    sparse.enqueue_split(&self.be, route, &self.tens_table)? as u64;
            }
        }
        if active && self.packed_lean_kda_segment(p, seg) {
            self.enqueue_packed_lean_kda(p, seg)?;
            self.seg_launches += self.kda_spans(p).len() as u64;
            return Ok(());
        }
        // Packed (active) programs too: MoE has no cross-row state, so one launch covers
        // every span (PLOW_MOE_FP8_PF_PACKED).
        if let Some(ks) = self.k_moe_fp8_pf {
            let route = self.progs[p].prefill_routes.get(seg).copied();
            let launched = match route {
                Some(PrefillSegmentRoute::MoeFp8Glu { args, grid, w8a8 }) => {
                    EngineDevice::launch_kernel(
                        &*self.be,
                        ks[if w8a8 { 2 } else { 0 }],
                        grid,
                        512,
                        0,
                        as_bytes(std::slice::from_ref(&args)),
                        None,
                    )?;
                    true
                }
                Some(PrefillSegmentRoute::MoeFp8Down { args, grid, w8a8 }) => {
                    EngineDevice::launch_kernel(
                        &*self.be,
                        ks[if args.reserved != 0 {
                            4
                        } else if w8a8 {
                            3
                        } else {
                            1
                        }],
                        grid,
                        512,
                        0,
                        as_bytes(std::slice::from_ref(&args)),
                        None,
                    )?;
                    true
                }
                _ => false,
            };
            if launched {
                self.seg_launches += 1;
                return Ok(());
            }
        }
        if !active {
            if let Some(PrefillSegmentRoute::MlaMaterializePack {
                args,
                grid,
                k_rope_ten,
                ..
            }) = self.progs[p].prefill_routes.get(seg).copied()
            {
                let kernel = self.k_mla_materialize_pack.ok_or_else(|| {
                    RuntimeError::Device(
                        "materialized MLA pack segment has no validated object".into(),
                    )
                })?;
                let mut args = args;
                if self.kv_slot != 0 {
                    if let Some(&(_, stride)) = self
                        .kv_slot_stride
                        .iter()
                        .find(|(i, _)| *i == k_rope_ten as usize)
                    {
                        args.k_rope += stride * self.kv_slot as u64;
                    }
                }
                EngineDevice::launch_kernel(
                    &*self.be,
                    kernel,
                    grid,
                    256,
                    0,
                    as_bytes(std::slice::from_ref(&args)),
                    None,
                )?;
                self.seg_launches += 1;
                return Ok(());
            }
            if let Some(PrefillSegmentRoute::MlaMaterializedPrefill { args, grid }) =
                self.progs[p].prefill_routes.get(seg).copied()
            {
                let kernel = self.k_mla_materialized_prefill.ok_or_else(|| {
                    RuntimeError::Device(
                        "materialized MLA prefill segment has no validated object".into(),
                    )
                })?;
                EngineDevice::launch_kernel(
                    &*self.be,
                    kernel,
                    grid,
                    512,
                    0,
                    as_bytes(std::slice::from_ref(&args)),
                    None,
                )?;
                self.seg_launches += 1;
                return Ok(());
            }
            // Like the regstate carry, the intra objects cover `t >= 512` only (the kernels
            // return early below it); a shorter chunk stays on the interpreter.
            if let (Some(kernel), Some(PrefillSegmentRoute::KdaChunkIntraCached { args, grid })) = (
                self.k_kda_chunk_intra_cached,
                self.progs[p].prefill_routes.get(seg).copied().filter(|r| {
                    matches!(r, PrefillSegmentRoute::KdaChunkIntraCached { args, .. } if args.t >= 512)
                }),
            ) {
                EngineDevice::launch_kernel(
                    &*self.be,
                    kernel,
                    grid,
                    WG_THREADS_8,
                    0,
                    as_bytes(std::slice::from_ref(&args)),
                    None,
                )?;
                self.seg_launches += 1;
                return Ok(());
            }
            if let Some(PrefillSegmentRoute::KdaChunkIntraWaveItems { args, grid }) =
                self.progs[p].prefill_routes.get(seg).copied().filter(|r| {
                    matches!(r, PrefillSegmentRoute::KdaChunkIntraWaveItems { args, .. } if args.t >= 512)
                })
            {
                let kernel = self.k_kda_chunk_intra_wave_items.ok_or_else(|| {
                    RuntimeError::Device(
                        "marked KDA-intra wave-item segment has no validated object".into(),
                    )
                })?;
                let grid = self.seg_route_grid(p, seg, grid);
                EngineDevice::launch_kernel(
                    &*self.be,
                    kernel,
                    grid,
                    WG_THREADS_8,
                    0,
                    as_bytes(std::slice::from_ref(&args)),
                    None,
                )?;
                self.seg_launches += 1;
                return Ok(());
            }
            // The regstate object only covers full BT64 rungs (`t >= 512`, mirrored by the
            // kernel's early return); a shorter ragged tail chunk stays on the interpreter.
            if let Some(PrefillSegmentRoute::KdaChunkCarryRegstate { args, grid, tens }) = self
                .progs[p]
                .prefill_routes
                .get(seg)
                .copied()
                .filter(|r| {
                    matches!(r, PrefillSegmentRoute::KdaChunkCarryRegstate { args, .. } if args.t >= 512)
                })
            {
                let kernel = self.k_kda_chunk_carry_regstate.ok_or_else(|| {
                    RuntimeError::Device(
                        "marked KDA carry regstate segment has no validated object".into(),
                    )
                })?;
                let mut args = args;
                if self.kv_slot != 0 {
                    let fields: [&mut u64; 8] = [
                        &mut args.out,
                        &mut args.state,
                        &mut args.q,
                        &mut args.k,
                        &mut args.w,
                        &mut args.u,
                        &mut args.aqk,
                        &mut args.g,
                    ];
                    for (id, field) in tens.iter().zip(fields) {
                        if let Some(&(_, stride)) =
                            self.kv_slot_stride.iter().find(|(i, _)| *i == *id as usize)
                        {
                            *field += stride * self.kv_slot as u64;
                        }
                    }
                }
                EngineDevice::launch_kernel(
                    &*self.be,
                    kernel,
                    grid,
                    256,
                    0,
                    as_bytes(std::slice::from_ref(&args)),
                    None,
                )?;
                self.seg_launches += 1;
                return Ok(());
            }
            if let Some(PrefillSegmentRoute::KdaChunkCarryKeyfeed { args, grid, tens }) = self
                .progs[p]
                .prefill_routes
                .get(seg)
                .copied()
                .filter(|r| {
                    matches!(r, PrefillSegmentRoute::KdaChunkCarryKeyfeed { args, .. } if args.t >= 512)
                })
            {
                let kernel = self.k_kda_chunk_carry_keyfeed.ok_or_else(|| {
                    RuntimeError::Device(
                        "marked KDA carry keyfeed segment has no validated object".into(),
                    )
                })?;
                let mut args = args;
                if self.kv_slot != 0 {
                    let fields: [&mut u64; 8] = [
                        &mut args.out,
                        &mut args.state,
                        &mut args.q,
                        &mut args.k,
                        &mut args.w,
                        &mut args.u,
                        &mut args.aqk,
                        &mut args.g,
                    ];
                    for (id, field) in tens.iter().zip(fields) {
                        if let Some(&(_, stride)) =
                            self.kv_slot_stride.iter().find(|(i, _)| *i == *id as usize)
                        {
                            *field += stride * self.kv_slot as u64;
                        }
                    }
                }
                if !self.launch_kda_carry_split(&args)? {
                    EngineDevice::launch_kernel(
                        &*self.be,
                        kernel,
                        grid,
                        256,
                        0,
                        as_bytes(std::slice::from_ref(&args)),
                        None,
                    )?;
                }
                self.seg_launches += 1;
                return Ok(());
            }
            if let Some(PrefillSegmentRoute::KdaChunkWuLean { args, grid, tens }) =
                self.progs[p].prefill_routes.get(seg).copied()
            {
                let kernel = if args.key_hi != 0 {
                    self.k_kda_chunk_wu_lean_keys
                } else {
                    self.k_kda_chunk_wu_lean
                }
                .ok_or_else(|| {
                    RuntimeError::Device(
                        "marked KDA Wu lean segment has no validated object".into(),
                    )
                })?;
                let grid = self.seg_route_grid(p, seg, grid);
                let mut args = args;
                if self.kv_slot != 0 {
                    let fields: [&mut u64; 8] = [
                        &mut args.w,
                        &mut args.u,
                        &mut args.q,
                        &mut args.ainv,
                        &mut args.k,
                        &mut args.v,
                        &mut args.g,
                        &mut args.beta,
                    ];
                    for (id, field) in tens.iter().zip(fields) {
                        if let Some(&(_, stride)) =
                            self.kv_slot_stride.iter().find(|(i, _)| *i == *id as usize)
                        {
                            *field += stride * self.kv_slot as u64;
                        }
                    }
                }
                EngineDevice::launch_kernel(
                    &*self.be,
                    kernel,
                    grid,
                    256,
                    0,
                    as_bytes(std::slice::from_ref(&args)),
                    None,
                )?;
                self.seg_launches += 1;
                return Ok(());
            }
            if let (Some(kernel), Some(PrefillSegmentRoute::KdaChunkKeyFactorWu { args, grid })) = (
                self.k_kda_key_factor_wu,
                self.progs[p].prefill_routes.get(seg).copied(),
            ) {
                EngineDevice::launch_kernel(
                    &*self.be,
                    kernel,
                    grid,
                    256,
                    0,
                    as_bytes(std::slice::from_ref(&args)),
                    None,
                )?;
                self.seg_launches += 1;
                return Ok(());
            }
            if let (
                Some(kernel),
                Some(PrefillSegmentRoute::KdaChunkKeyFactorCarry { args, grid }),
            ) = (
                self.k_kda_key_factor_carry,
                self.progs[p].prefill_routes.get(seg).copied(),
            ) {
                EngineDevice::launch_kernel(
                    &*self.be,
                    kernel,
                    grid,
                    256,
                    0,
                    as_bytes(std::slice::from_ref(&args)),
                    None,
                )?;
                self.seg_launches += 1;
                return Ok(());
            }
            if let (Some(kernel), Some(PrefillSegmentRoute::MoeStage1Mxfp4(route))) = (
                self.k_moe_stage1_mxfp4,
                self.progs[p].prefill_routes.get(seg).copied(),
            ) {
                EngineDevice::launch_kernel(
                    &*self.be,
                    kernel,
                    route.grid,
                    WG_THREADS_8,
                    119_808,
                    as_bytes(std::slice::from_ref(&route.args)),
                    None,
                )?;
                self.seg_launches += 1;
                return Ok(());
            }
            if let (Some(kernel), Some(PrefillSegmentRoute::MoeEpAlign(route))) = (
                self.k_moe_ep_align,
                self.progs[p].prefill_routes.get(seg).copied(),
            ) {
                for (phase, grid) in [(1, 64), (2, 1), (3, 64), (4, 64)] {
                    let mut args = route.args;
                    args.phase = phase;
                    EngineDevice::launch_kernel(
                        &*self.be,
                        kernel,
                        grid,
                        256,
                        0,
                        as_bytes(std::slice::from_ref(&args)),
                        None,
                    )?;
                }
                self.seg_launches += 4;
                return Ok(());
            }
            if let (
                Some(quant),
                Some((kernel, args_bytes)),
                Some(PrefillSegmentRoute::MoeStage1A4Reuse(route)),
            ) = (
                self.k_moe_stage1_a4_quant,
                self.k_moe_stage1_a4_reuse,
                self.progs[p].prefill_routes.get(seg).copied(),
            ) {
                EngineDevice::launch_kernel(
                    &*self.be,
                    quant,
                    route.quant_grid,
                    256,
                    0,
                    as_bytes(std::slice::from_ref(&route.quant_args)),
                    None,
                )?;
                EngineDevice::launch_kernel(
                    &*self.be,
                    kernel,
                    route.grid,
                    256,
                    32_768,
                    &as_bytes(std::slice::from_ref(&route.args))[..args_bytes],
                    None,
                )?;
                self.seg_launches += 2;
                return Ok(());
            }
            if let (Some(kernel), Some(PrefillSegmentRoute::MoeStage2Mxfp4(route))) = (
                self.k_moe_stage2_mxfp4,
                self.progs[p].prefill_routes.get(seg).copied(),
            ) {
                EngineDevice::launch_kernel(
                    &*self.be,
                    kernel,
                    route.grid,
                    256,
                    4_352,
                    as_bytes(std::slice::from_ref(&route.args)),
                    None,
                )?;
                self.seg_launches += 1;
                return Ok(());
            }
            if let (Some(kernel), Some(PrefillSegmentRoute::MoeEpStage2(route))) = (
                self.k_moe_ep_stage2,
                self.progs[p].prefill_routes.get(seg).copied(),
            ) {
                EngineDevice::launch_kernel(
                    &*self.be,
                    kernel,
                    route.grid,
                    256,
                    4_352,
                    as_bytes(std::slice::from_ref(&route.args)),
                    None,
                )?;
                self.seg_launches += 1;
                return Ok(());
            }
            if let (Some(kernel), Some(PrefillSegmentRoute::MoeCombine(route))) = (
                self.k_moe_combine,
                self.progs[p].prefill_routes.get(seg).copied(),
            ) {
                EngineDevice::launch_kernel(
                    &*self.be,
                    kernel,
                    route.grid,
                    256,
                    0,
                    as_bytes(std::slice::from_ref(&route.args)),
                    None,
                )?;
                self.seg_launches += 1;
                return Ok(());
            }
            if let Some(PrefillSegmentRoute::AttnResF32Mix { args, grid }) =
                self.progs[p].prefill_routes.get(seg).copied()
            {
                let (kernel, threads) = self.k_attn_res_f32mix.ok_or_else(|| {
                    RuntimeError::Device("f32-mix AttnRes segment has no validated object".into())
                })?;
                EngineDevice::launch_kernel(
                    &*self.be,
                    kernel,
                    grid,
                    threads,
                    0,
                    as_bytes(std::slice::from_ref(&args)),
                    None,
                )?;
                self.seg_launches += 1;
                return Ok(());
            }
            if let (Some(kernel), Some(PrefillSegmentRoute::MoeEpCombine(route))) = (
                self.k_moe_ep_combine,
                self.progs[p].prefill_routes.get(seg).copied(),
            ) {
                EngineDevice::launch_kernel(
                    &*self.be,
                    kernel,
                    route.grid,
                    256,
                    0,
                    as_bytes(std::slice::from_ref(&route.args)),
                    None,
                )?;
                self.seg_launches += 1;
                return Ok(());
            }
        }
        let (k, threads, family) = self.prefill_interpreter_kernel(p, seg)?;
        if !self.kda_family_idle(p, seg) {
            let (k, grid) = self.seg_interp_geom(p, seg, k, family);
            let arg = self.kernarg(p, seg as u32);
            EngineDevice::launch_cooperative(
                &*self.be,
                k,
                grid,
                threads,
                0,
                kernarg_bytes(&arg),
                None,
            )?;
            self.seg_launches += 1;
        }
        if active && self.kda_rider_launch(p, seg) {
            if let Some(mut args) = self.kda_rider_args(p, seg) {
                args.spans = self.d_prefill_spans.base;
                args.n_spans = self.packed_spans.len() as u32;
                EngineDevice::launch_kernel(
                    &*self.be,
                    self.k_kda_rider.expect("kda_rider_skip checked the object"),
                    args.n_spans * args.heads,
                    WG_THREADS_8,
                    0,
                    as_bytes(std::slice::from_ref(&args)),
                    None,
                )?;
                self.seg_launches += 1;
            }
        }
        Ok(())
    }

    /// `PLOW_AMD_RIDER_KDA`: the active pack's leading one-row spans, which the rider chain runs
    /// instead of the packed KDA arms (0 when the route is off or the program has no rider chain).
    pub(super) fn kda_rider_skip(&self, p: usize) -> usize {
        if !self.kda_rider_mode(p) {
            return 0;
        }
        self.packed_spans
            .iter()
            .take_while(|s| s.n_rows == 1)
            .count()
    }

    /// A KDA family segment of a pack that is all riders has nothing left for the family object.
    pub(super) fn kda_family_idle(&self, p: usize, seg: usize) -> bool {
        self.progs[p].packed_seg_family.get(seg) == Some(&7)
            && self.kda_rider_mode(p)
            && self.kda_rider_skip(p) == self.packed_spans.len()
    }

    pub(super) fn kda_rider_mode(&self, p: usize) -> bool {
        self.k_kda_rider.is_some()
            && self.progs[p].kda_rider.is_some()
            && self
                .packed_prefill
                .is_some_and(|b| b.prog == p && !b.token_batch)
    }

    /// Whether segment `seg` of the active pack launches the rider chain after its family object.
    pub(super) fn kda_rider_launch(&self, p: usize, seg: usize) -> bool {
        self.kda_rider_mode(p)
            && self.kda_rider_args(p, seg).is_some()
            && self.packed_spans.iter().any(|s| s.n_rows == 1)
    }

    /// The spans the packed KDA arms and lean KDA objects run.
    pub(super) fn kda_spans(&self, p: usize) -> &[PrefillSpan] {
        &self.packed_spans[self.kda_rider_skip(p)..]
    }

    pub(super) fn kda_rider_args(&self, p: usize, seg: usize) -> Option<KdaRiderArgs> {
        self.progs[p]
            .kda_rider
            .as_ref()?
            .get(seg)
            .copied()
            .flatten()
    }

    /// Number of ordered segment steps in a decode program. A grouped-MoE step owns two
    /// back-to-back raw launches; other raw boundaries and interpreter segments own one.
    pub(crate) fn decode_launches(&self, p: usize) -> usize {
        self.prog_dispatch(p).launches()
    }

    pub(super) fn launch_xr_native(&self, inst: &packet::dev::DevInst64) -> Result<()> {
        let kernel = self.k_xr_native.ok_or_else(|| {
            RuntimeError::Device("PLOW_AMD_XR_NATIVE segment has no loaded object".into())
        })?;
        let tp = self
            .tp
            .ok_or_else(|| RuntimeError::Device("PLOW_AMD_XR_NATIVE needs a TP group".into()))?;
        let at = usize::from(inst.t[0]) * 8;
        let out = u64::from_le_bytes(self.tens_table[at..at + 8].try_into().unwrap());
        let two_shot = inst.op == DevOp::XReduceTwoShot as u16;
        // The compact audit's status line, as `patch_tp_xaudit` points the interpreter's
        // collectives at it (xctr lines are 128 B apart).
        let status = tp.xctr + u64::from(tp.xstatus_id) * 128;
        let args = XrNativeArgs {
            out,
            peers: tp.peer_table,
            status,
            xoff: tp.xctr - tp.scratch_base,
            n: inst.i[0],
            slot_bytes: inst.i[2],
            gate_rs: inst.i[3],
            gate_ag: if two_shot { inst.i[4] } else { 0 },
            rank: tp.rank,
            nranks: inst.i[1],
            // 2 = the peer-parallel two-shot in xr_native.hip (op_collective.h's is 1).
            two_shot: u32::from(two_shot) * 2,
            ag_count: u32::from(inst.blocks),
        };
        // The peer-parallel two-shot moves one 16-byte pack per lane per peer: one
        // 64-lane group per 64 packs of this rank's slice.
        let grid = if two_shot {
            (inst.i[0] / 64).div_ceil(64).max(1)
        } else {
            crate::config::RuntimeConfig::get()
                .amd
                .xr_native_grid
                .unwrap_or(u32::from(inst.blocks))
                .clamp(1, 1024)
        };
        EngineDevice::launch_kernel(
            &*self.be,
            kernel,
            grid,
            512,
            0,
            as_bytes(std::slice::from_ref(&args)),
            None,
        )?;
        Ok(())
    }

    pub(super) fn decode_segment_launches(&self, p: usize, seg: usize) -> usize {
        match self.progs[p].decode_routes.get(seg) {
            Some(DecodeSegmentRoute::IndexFp8(_)) => 2,
            Some(DecodeSegmentRoute::MlaBf16(route)) => route.launches(),
            Some(DecodeSegmentRoute::SparseMlaDecode(route)) if route.active => 3,
            Some(DecodeSegmentRoute::MoeAiter(route)) => route.launches() as usize,
            Some(DecodeSegmentRoute::GroupedMoeMxfp4 { .. }) => 2,
            Some(DecodeSegmentRoute::MoeW8a8Dec { .. }) => 2,
            Some(DecodeSegmentRoute::HcAiter(_)) => 2,
            Some(DecodeSegmentRoute::RouterNative { .. }) => {
                if self.k_router_fused.is_some() {
                    1
                } else {
                    2
                }
            }
            Some(DecodeSegmentRoute::LtFused(_)) => 2,
            Some(DecodeSegmentRoute::DenseNative(_)) => 5,
            Some(DecodeSegmentRoute::Skip) => 0,
            Some(DecodeSegmentRoute::MoeW8a8DecPair { .. }) => 1,
            Some(_) => 1,
            None => 0,
        }
    }

    pub(crate) fn preflight_decode_replay(
        &self,
        p: usize,
        extra: usize,
    ) -> Result<crate::device::kernarg_retirement::Admission> {
        if self.index_fp8.is_some() {
            // Refuse an unqualified domain before reserving otherwise unfillable AQL slots.
            for route in &self.progs[p].decode_routes {
                if let DecodeSegmentRoute::IndexFp8(route) = route {
                    route.check_domain()?;
                }
            }
        }
        let packets = (0..self.decode_launches(p))
            .map(|seg| self.decode_segment_launches(p, seg))
            .sum::<usize>()
            + extra;
        self.be.preflight_dispatch_chain(packets)
    }

    pub(crate) fn begin_decode_replay_admitted(
        &self,
        ticket: crate::device::kernarg_retirement::Admission,
    ) -> Result<()> {
        if let Some(kernel) = &self.mla_bf16 {
            kernel.reset_metadata();
        }
        self.be.begin_dispatch_chain_admitted(ticket)
    }

    pub(crate) fn abort_replay(&self) {
        self.be.abort_dispatch_replay();
    }

    pub(crate) fn preflight_replay_commit(&self) -> Result<()> {
        self.be.preflight_dispatch_chain_commit()
    }

    pub(crate) fn commit_decode_replay(&self) -> Result<()> {
        self.be.commit_dispatch_chain()
    }

    pub(crate) fn graph_phase_replay(&self, p: usize) -> bool {
        self.progs[p]
            .prefill_routes
            .iter()
            .any(|r| matches!(r, PrefillSegmentRoute::GraphPhaseXReduceWaveRs))
    }

    pub(crate) fn begin_graph_phase_replay(&self, p: usize) -> Result<()> {
        let ticket = self.preflight_graph_phase_replay(p)?;
        self.begin_graph_phase_replay_admitted(ticket)
    }

    pub(crate) fn preflight_graph_phase_replay(
        &self,
        p: usize,
    ) -> Result<crate::device::kernarg_retirement::Admission> {
        if !self.graph_phase_replay(p) {
            return Err(RuntimeError::Device(format!(
                "program {p} has no graph-derived phase-object route"
            )));
        }
        for route in &self.progs[p].prefill_routes {
            if let PrefillSegmentRoute::IndexFp8(route) = route {
                route.check_domain()?;
            }
        }
        let packets = (0..self.prog_dispatch(p).launches())
            .map(|seg| self.prefill_segment_launches(p, seg))
            .sum();
        self.be.preflight_dispatch_chain(packets)
    }

    pub(crate) fn begin_graph_phase_replay_admitted(
        &self,
        ticket: crate::device::kernarg_retirement::Admission,
    ) -> Result<()> {
        self.be.begin_dispatch_chain_admitted(ticket)
    }

    /// `PLOW_AMD_PACKED_LEAN_KDA`: the staged packed binding runs this marked lean KDA chunk
    /// segment as its single-sequence object once per span. The objects return early below 512
    /// rows, so a pack with any shorter span (decode riders, short tails) keeps the packed
    /// interpreter arms for every KDA segment, which keeps the lean Wu and its key-fed carry
    /// paired.
    pub(super) fn packed_lean_kda_segment(&self, p: usize, seg: usize) -> bool {
        if !crate::config::RuntimeConfig::get().amd.packed_lean_kda
            || !self
                .packed_prefill
                .is_some_and(|b| b.prog == p && !b.token_batch)
            || self.kda_spans(p).is_empty()
            || self.kda_spans(p).iter().any(|s| s.n_rows < 512)
        {
            return false;
        }
        match self.progs[p].prefill_routes.get(seg) {
            Some(PrefillSegmentRoute::KdaChunkIntraWaveItems { .. }) => {
                self.k_kda_chunk_intra_wave_items.is_some()
            }
            // The keyed Wu and the key-fed carry run lean together or not at all.
            Some(PrefillSegmentRoute::KdaChunkWuLean { args, .. }) if args.key_hi != 0 => {
                self.k_kda_chunk_wu_lean_keys.is_some() && self.k_kda_chunk_carry_keyfeed.is_some()
            }
            Some(PrefillSegmentRoute::KdaChunkWuLean { .. }) => self.k_kda_chunk_wu_lean.is_some(),
            Some(PrefillSegmentRoute::KdaChunkCarryKeyfeed { .. }) => {
                self.k_kda_chunk_wu_lean_keys.is_some() && self.k_kda_chunk_carry_keyfeed.is_some()
            }
            Some(PrefillSegmentRoute::KdaChunkCarryRegstate { .. }) => {
                self.k_kda_chunk_carry_regstate.is_some()
            }
            _ => false,
        }
    }

    /// AQL packets of one key-fed carry launch over `t` rows (see `launch_kda_carry_split`).
    pub(super) fn kda_carry_split_launches(&self, t: u32) -> usize {
        match (
            self.k_kda_carry_split,
            kda_carry_split_plan(t, self.kda_carry_split_max),
        ) {
            (Some(_), Some(_)) => 3,
            _ => 1,
        }
    }

    /// `PLOW_KDA_CARRY_SPLIT`: run a key-fed carry as the split segment/combine/fix launches.
    /// `false` (nothing enqueued) when the split is off or `a.t` is too short to split.
    pub(super) fn launch_kda_carry_split(&self, a: &KdaChunkCarryKeyfeedArgs) -> Result<bool> {
        let Some([seg_k, combine_k, fix_k]) = self.k_kda_carry_split else {
            return Ok(false);
        };
        let Some((nseg, seg_len)) = kda_carry_split_plan(a.t, self.kda_carry_split_max) else {
            return Ok(false);
        };
        let s = KdaCarrySplitArgs {
            out: a.out,
            state: a.state,
            q: a.q,
            k: a.k,
            w: a.w,
            u: a.u,
            aqk: a.aqk,
            g: a.g,
            key_hi: a.key_hi,
            key_lo: a.key_lo,
            scratch: self.kda_carry_split_scratch,
            t: a.t,
            heads: a.heads,
            nseg,
            seg_len,
        };
        let bytes = as_bytes(std::slice::from_ref(&s));
        let tiles = (a.t - seg_len).div_ceil(64);
        for (kernel, grid) in [
            (seg_k, kda_carry_regstate_grid(a.heads) * (2 * nseg - 1)),
            (combine_k, a.heads * 64),
            (fix_k, a.heads * tiles),
        ] {
            EngineDevice::launch_kernel(&*self.be, kernel, grid, 256, 0, bytes, None)?;
        }
        Ok(true)
    }

    /// `PLOW_KDA_CARRY_MULTI`: the packed spans' key-fed carries, split spans as their own
    /// split launches and the rest batched 16 per multi-span launch (same per-span operands as
    /// the per-span arm below).
    pub(super) fn enqueue_packed_kda_carry_multi(
        &self,
        p: usize,
        multi: HsaKernel,
        args: KdaChunkCarryKeyfeedArgs,
    ) -> Result<()> {
        let (h, d, v) = (
            u64::from(args.heads),
            u64::from(args.dim),
            u64::from(args.value_dim),
        );
        let mut m = KdaCarryMultiArgs {
            out: args.out,
            state: args.state,
            q: args.q,
            k: args.k,
            w: args.w,
            u: args.u,
            aqk: args.aqk,
            g: args.g,
            key_hi: args.key_hi,
            key_lo: args.key_lo,
            heads: args.heads,
            n: 0,
            span: [[0; 3]; KDA_CARRY_MULTI_SPANS],
        };
        let flush = |m: &mut KdaCarryMultiArgs| -> Result<()> {
            if m.n != 0 {
                EngineDevice::launch_kernel(
                    &*self.be,
                    multi,
                    kda_carry_regstate_grid(m.heads) * m.n,
                    256,
                    0,
                    as_bytes(std::slice::from_ref(m)),
                    None,
                )?;
                m.n = 0;
            }
            Ok(())
        };
        for span in self.kda_spans(p) {
            if span.n_rows == 1 && self.kda_rider_mode(p) {
                continue;
            }
            if self.kda_carry_split_launches(span.n_rows) > 1 {
                let r = u64::from(span.row0);
                let mut a = args;
                a.out += r * h * v * 2;
                a.state += u64::from(span.state_slot) * h * v * d * 4;
                a.q += r * h * d * 2;
                a.k += r * h * d * 2;
                a.w += r * h * d * 2;
                a.u += r * h * v * 2;
                a.aqk += r * h * 64 * 4;
                a.g += r * h * d * 4;
                a.key_hi += r * h * d * 2;
                a.key_lo += r * h * d * 2;
                a.t = span.n_rows;
                self.launch_kda_carry_split(&a)?;
                continue;
            }
            m.span[m.n as usize] = [span.row0, span.n_rows, span.state_slot];
            m.n += 1;
            if m.n as usize == KDA_CARRY_MULTI_SPANS {
                flush(&mut m)?;
            }
        }
        flush(&mut m)
    }

    /// `PLOW_AMD_PACKED_LEAN_KDA_BATCH`: the all-spans object for this lean KDA segment.
    pub(super) fn packed_lean_kda_spans_kernel(&self, p: usize, seg: usize) -> Option<HsaKernel> {
        let cfg = &crate::config::RuntimeConfig::get().amd;
        if !cfg.packed_lean_kda_batch {
            return None;
        }
        let k = &self.k_kda_spans;
        let route = self.progs[p].prefill_routes.get(seg)?;
        // PLOW_KDA_CARRY_SPLIT: a pack with a splittable span runs its carry per span (split
        // spans) or batched (PLOW_KDA_CARRY_MULTI), never through the all-spans carry.
        // Spans under 512 rows (riders) have no per-span or split carry: they stay all-spans.
        if matches!(route, PrefillSegmentRoute::KdaChunkCarryKeyfeed { .. })
            && self.kda_spans(p).iter().all(|s| s.n_rows >= 512)
            && self
                .kda_spans(p)
                .iter()
                .any(|s| self.kda_carry_split_launches(s.n_rows) > 1)
        {
            return None;
        }
        match route {
            PrefillSegmentRoute::KdaChunkIntraWaveItems { .. } => k.intra_wave_items,
            PrefillSegmentRoute::KdaChunkWuLean { args, .. } if args.key_hi != 0 => k.wu_lean_keys,
            PrefillSegmentRoute::KdaChunkWuLean { .. } => k.wu_lean,
            PrefillSegmentRoute::KdaChunkCarryKeyfeed { .. } => k.carry_keyfeed,
            PrefillSegmentRoute::KdaChunkCarryRegstate { .. } => k.carry_regstate,
            _ => None,
        }
    }

    /// One dispatch for every packed span: workgroup `b` serves span `b / per_span` with the
    /// per-span launch's geometry and operand rebasing (done on the device from the staged span
    /// table, `d_prefill_spans`).
    /// Consecutive span groups of one all-spans dispatch each: the leading decode riders (one-row
    /// spans, `advance_packed` puts them first) and the rest. Each group is sized for its own
    /// widest span; one grid sized for a prompt span over 100+ riders launched ~100k empty
    /// workgroups per lean segment (isl4096 c128: +38 ms per pack).
    pub(super) fn lean_span_groups(&self, p: usize) -> ([(usize, usize); 2], usize) {
        let spans = self.kda_spans(p);
        let n = spans.len();
        let short = spans.iter().take_while(|s| s.n_rows <= 64).count();
        if short == 0 || short == n {
            ([(0, n), (0, 0)], 1)
        } else {
            ([(0, short), (short, n - short)], 2)
        }
    }

    /// One dispatch per span group: workgroup `b` serves the group's span `b / per_span` with the
    /// per-span launch's geometry and operand rebasing (done on the device from the staged span
    /// table, `d_prefill_spans`).
    pub(super) fn enqueue_packed_lean_kda_spans(
        &self,
        p: usize,
        seg: usize,
        route: PrefillSegmentRoute,
        kernel: HsaKernel,
    ) -> Result<()> {
        let (groups, n_groups) = self.lean_span_groups(p);
        let skip = self.kda_rider_skip(p);
        // PLOW_AMD_RIDER_KDA: one-row spans belong to the rider chain wherever they sit.
        let min_rows = 1 + u32::from(self.kda_rider_mode(p));
        for &(first, count) in &groups[..n_groups] {
            let group = &self.kda_spans(p)[first..first + count];
            let n = count as u32;
            let spans = self.d_prefill_spans.base
                + ((skip + first) * std::mem::size_of::<PrefillSpan>()) as u64;
            let widest = group.iter().map(|s| s.n_rows).max().unwrap_or(1);
            let launch = |args: &[u8], per_span: u32, block: u32| -> Result<()> {
                // The kernel's explicit segment ends at `min_rows`; the struct's tail pad is not sent.
                let args = &args[..args.len() - 4];
                EngineDevice::launch_kernel(
                    &*self.be,
                    kernel,
                    per_span.checked_mul(n).ok_or_else(|| {
                        RuntimeError::Device("all-spans lean KDA grid overflows".into())
                    })?,
                    block,
                    0,
                    args,
                    None,
                )
            };
            macro_rules! spans_args {
                ($base:expr, $per:expr) => {
                    KdaSpansArgs {
                        base: $base,
                        spans,
                        n_spans: n,
                        per_span: $per,
                        min_rows,
                        _pad: 0,
                    }
                };
            }
            match route {
                PrefillSegmentRoute::KdaChunkIntraWaveItems { args, grid } => {
                    let full = self.seg_route_grid(p, seg, grid);
                    let chunks = args.t.div_ceil(64).max(1);
                    let per = (u64::from(full) * u64::from(widest.div_ceil(64)))
                        .div_ceil(u64::from(chunks))
                        .clamp(1, u64::from(full)) as u32;
                    let a = spans_args!(args, per);
                    launch(as_bytes(std::slice::from_ref(&a)), per, WG_THREADS_8)?;
                }
                PrefillSegmentRoute::KdaChunkWuLean { args, .. } => {
                    let per = kda_wu_lean_grid(widest, args.heads);
                    let a = spans_args!(args, per);
                    launch(as_bytes(std::slice::from_ref(&a)), per, 256)?;
                }
                PrefillSegmentRoute::KdaChunkCarryKeyfeed { args, grid, .. } => {
                    let a = spans_args!(args, grid);
                    launch(as_bytes(std::slice::from_ref(&a)), grid, 256)?;
                }
                PrefillSegmentRoute::KdaChunkCarryRegstate { args, grid, .. } => {
                    let a = spans_args!(args, grid);
                    launch(as_bytes(std::slice::from_ref(&a)), grid, 256)?;
                }
                _ => unreachable!("packed_lean_kda_spans_kernel admitted only lean KDA routes"),
            }
        }
        Ok(())
    }

    /// One lean-object launch per packed span, operands rebased to the span's rows (`row0`)
    /// and its recurrent state slot exactly as the packed interpreter arms address them
    /// (`d_kda_chunk_*_packed_bt64`). A fresh span's state was cleared at admission.
    pub(super) fn enqueue_packed_lean_kda(&self, p: usize, seg: usize) -> Result<()> {
        let route = self.progs[p].prefill_routes[seg];
        if let Some(kernel) = self.packed_lean_kda_spans_kernel(p, seg) {
            return self.enqueue_packed_lean_kda_spans(p, seg, route, kernel);
        }
        if let (PrefillSegmentRoute::KdaChunkCarryKeyfeed { args, .. }, Some(multi)) =
            (route, self.k_kda_carry_multi)
        {
            return self.enqueue_packed_kda_carry_multi(p, multi, args);
        }
        for span in self.kda_spans(p) {
            if span.n_rows == 1 && self.kda_rider_mode(p) {
                continue;
            }
            let r = u64::from(span.row0);
            let t = span.n_rows;
            match route {
                PrefillSegmentRoute::KdaChunkIntraWaveItems { args, grid } => {
                    let h = u64::from(args.heads);
                    let d = u64::from(args.dim);
                    let mut a = args;
                    a.aqk += r * h * 64 * 4;
                    a.ainv += r * h * 64 * 4;
                    a.q += r * h * d * 2;
                    a.k += r * h * d * 2;
                    a.g_prefix += r * h * d * 4;
                    a.beta += r * h * 4;
                    a.t = t;
                    EngineDevice::launch_kernel(
                        &*self.be,
                        self.k_kda_chunk_intra_wave_items
                            .expect("checked by caller"),
                        self.seg_route_grid(p, seg, grid),
                        WG_THREADS_8,
                        0,
                        as_bytes(std::slice::from_ref(&a)),
                        None,
                    )?;
                }
                PrefillSegmentRoute::KdaChunkWuLean { args, .. } => {
                    let h = u64::from(args.heads);
                    let d = u64::from(args.dim);
                    let v = u64::from(args.value_dim);
                    let mut a = args;
                    a.w += r * h * d * 2;
                    a.u += r * h * v * 2;
                    a.q += r * h * d * 2;
                    if a.key_hi != 0 {
                        a.key_hi += r * h * d * 2;
                        a.key_lo += r * h * d * 2;
                    }
                    a.ainv += r * h * 64 * 4;
                    a.k += r * h * d * 2;
                    a.v += r * h * v * 2;
                    a.g += r * h * d * 4;
                    a.beta += r * h * 4;
                    a.t = t;
                    let kernel = if args.key_hi != 0 {
                        self.k_kda_chunk_wu_lean_keys
                    } else {
                        self.k_kda_chunk_wu_lean
                    }
                    .expect("checked by caller");
                    EngineDevice::launch_kernel(
                        &*self.be,
                        kernel,
                        kda_wu_lean_grid(t, args.heads),
                        256,
                        0,
                        as_bytes(std::slice::from_ref(&a)),
                        None,
                    )?;
                }
                PrefillSegmentRoute::KdaChunkCarryKeyfeed { args, grid, .. } => {
                    let h = u64::from(args.heads);
                    let d = u64::from(args.dim);
                    let v = u64::from(args.value_dim);
                    let mut a = args;
                    a.out += r * h * v * 2;
                    a.state += u64::from(span.state_slot) * h * v * d * 4;
                    a.q += r * h * d * 2;
                    a.k += r * h * d * 2;
                    a.w += r * h * d * 2;
                    a.u += r * h * v * 2;
                    a.aqk += r * h * 64 * 4;
                    a.g += r * h * d * 4;
                    a.key_hi += r * h * d * 2;
                    a.key_lo += r * h * d * 2;
                    a.t = t;
                    if !self.launch_kda_carry_split(&a)? {
                        EngineDevice::launch_kernel(
                            &*self.be,
                            self.k_kda_chunk_carry_keyfeed.expect("checked by caller"),
                            grid,
                            256,
                            0,
                            as_bytes(std::slice::from_ref(&a)),
                            None,
                        )?;
                    }
                }
                PrefillSegmentRoute::KdaChunkCarryRegstate { args, grid, .. } => {
                    let h = u64::from(args.heads);
                    let d = u64::from(args.dim);
                    let v = u64::from(args.value_dim);
                    let mut a = args;
                    a.out += r * h * v * 2;
                    a.state += u64::from(span.state_slot) * h * v * d * 4;
                    a.q += r * h * d * 2;
                    a.k += r * h * d * 2;
                    a.w += r * h * d * 2;
                    a.u += r * h * v * 2;
                    a.aqk += r * h * 64 * 4;
                    a.g += r * h * d * 4;
                    a.t = t;
                    EngineDevice::launch_kernel(
                        &*self.be,
                        self.k_kda_chunk_carry_regstate.expect("checked by caller"),
                        grid,
                        256,
                        0,
                        as_bytes(std::slice::from_ref(&a)),
                        None,
                    )?;
                }
                _ => unreachable!("packed_lean_kda_segment admitted only lean KDA routes"),
            }
        }
        Ok(())
    }

    /// An `IndexUnionPf` segment whose only reader is a sparse flash on its active native route.
    pub(super) fn union_unread(&self, p: usize, seg: usize) -> bool {
        let g = &self.progs[p];
        !self.packed_prefill.is_some_and(|b| b.prog == p)
            && g.union_skip.get(seg).copied().flatten().is_some_and(|flash| {
                matches!(g.prefill_routes.get(flash), Some(PrefillSegmentRoute::SparseMla(r))
                    if r.native_lo || r.active && crate::config::RuntimeConfig::get().amd.union_skip)
            })
    }

    /// Exact AQL packets `enqueue_segment` emits for one prefill segment. A phase
    /// chain reserves this many before ringing, so the count must track the
    /// multi-launch route branches in `enqueue_segment`; the commit check refuses
    /// a chain whose emission disagrees, so a drift fails closed rather than
    /// overrunning the queue.
    /// `PLOW_AMD_GEMM_GROUP_LT`: the hipBLASLt groups that have a pinned kernel, then one grouped
    /// launch for any unpinned tail. Only above 4096 live rows: at 1024/2048-token prompts the
    /// separate launches lost 1.9/2.3 ms to the grouped kernel, at 8192/16384 they won 1.3/2.7 ms.
    pub(super) fn gemm_group_groups(&self, args: &GemmGroupArgs) -> usize {
        self.gemm_lt
            .as_ref()
            .filter(|_| crate::config::RuntimeConfig::get().amd.gemm_group_lt && args.t > 4096)
            .map_or(0, |lt| lt.group_prefix(&args.n, args.k))
    }

    pub(super) fn gemm_group_launches(&self, args: &GemmGroupArgs) -> usize {
        let groups = self.gemm_group_groups(args);
        groups + usize::from(groups == 0 || (groups < 6 && args.n[groups] != 0))
    }

    pub(crate) fn prefill_segment_launches(&self, p: usize, seg: usize) -> usize {
        let active = self.packed_prefill.is_some_and(|b| b.prog == p);
        if !prefill_segment_specialization_allowed(self.prog_dispatch(p)) {
            return 1;
        }
        if self.union_unread(p, seg) {
            return 0;
        }
        if active && self.packed_lean_kda_segment(p, seg) {
            if self.packed_lean_kda_spans_kernel(p, seg).is_some() {
                return self.lean_span_groups(p).1;
            }
            return match self.progs[p].prefill_routes.get(seg) {
                Some(PrefillSegmentRoute::KdaChunkCarryKeyfeed { .. }) => {
                    let split: usize = self
                        .kda_spans(p)
                        .iter()
                        .map(|s| self.kda_carry_split_launches(s.n_rows))
                        .filter(|&n| n > 1)
                        .sum();
                    let serial = self
                        .kda_spans(p)
                        .iter()
                        .filter(|s| self.kda_carry_split_launches(s.n_rows) == 1)
                        .count();
                    split
                        + if self.k_kda_carry_multi.is_some() {
                            serial.div_ceil(KDA_CARRY_MULTI_SPANS)
                        } else {
                            serial
                        }
                }
                _ => self.kda_spans(p).len(),
            };
        }
        if active && self.progs[p].packed_seg_family.get(seg) == Some(&7) && self.kda_rider_mode(p)
        {
            return usize::from(!self.kda_family_idle(p, seg))
                + usize::from(self.kda_rider_launch(p, seg));
        }
        if active {
            return match self.progs[p].prefill_routes.get(seg) {
                Some(PrefillSegmentRoute::SparseMla(route)) => self
                    .sparse_mla
                    .as_ref()
                    .map_or(1, |s| s.span_launches(*route, &self.packed_spans)),
                Some(PrefillSegmentRoute::GemmLt(_)) => 1,
                Some(PrefillSegmentRoute::GemmGroup { args, .. }) => self.gemm_group_launches(args),
                Some(PrefillSegmentRoute::Gemma4Glu(_)) => 1,
                Some(PrefillSegmentRoute::GemmBlk(route)) => route.launches(),
                Some(PrefillSegmentRoute::MlaFold(_)) => 3,
                Some(PrefillSegmentRoute::MoeAiter(route)) => route.launches() as usize,
                Some(PrefillSegmentRoute::IndexTp(route)) => route.launches(),
                Some(PrefillSegmentRoute::IndexFp8(route)) => route.launches(),
                Some(PrefillSegmentRoute::HcAiter { .. }) => 2,
                _ => 1,
            };
        }
        match self.progs[p].prefill_routes.get(seg) {
            Some(PrefillSegmentRoute::SparseMla(route)) if route.active => self
                .sparse_mla
                .as_ref()
                .map_or(1, |s| s.active_launches(*route)),
            Some(PrefillSegmentRoute::SparseMla(route)) if route.native_lo => self
                .sparse_mla
                .as_ref()
                .map_or(1, |s| s.native_lo_launches(*route)),
            Some(PrefillSegmentRoute::SparseMla(route)) if route.split_row0 != 0 => self
                .sparse_mla
                .as_ref()
                .map_or(1, |s| s.split_launches(*route)),
            Some(PrefillSegmentRoute::GemmLt(_)) => 1,
            Some(PrefillSegmentRoute::HcAiter { .. }) => 2,
            Some(PrefillSegmentRoute::GemmGroup { args, .. }) => self.gemm_group_launches(args),
            Some(PrefillSegmentRoute::Gemma4Glu(_)) => 1,
            Some(PrefillSegmentRoute::GemmBlk(route)) => route.launches(),
            Some(PrefillSegmentRoute::MlaFold(_)) => 3,
            Some(PrefillSegmentRoute::MoeAiter(route)) => route.launches() as usize,
            Some(PrefillSegmentRoute::IndexTp(route)) => route.launches(),
            Some(PrefillSegmentRoute::IndexFp8(route)) => route.launches(),
            Some(PrefillSegmentRoute::KdaChunkCarryKeyfeed { args, .. }) if args.t >= 512 => {
                self.kda_carry_split_launches(args.t)
            }
            Some(PrefillSegmentRoute::MoeEpAlign(_)) if self.k_moe_ep_align.is_some() => 4,
            Some(PrefillSegmentRoute::MoeStage1A4Reuse(_))
                if self.k_moe_stage1_a4_quant.is_some() && self.k_moe_stage1_a4_reuse.is_some() =>
            {
                2
            }
            _ => 1,
        }
    }

    pub(crate) fn commit_graph_phase_replay(&self) -> Result<()> {
        self.be.commit_dispatch_chain()
    }

    pub(crate) fn preflight_segment_batch(
        &self,
        p: usize,
        seg: usize,
    ) -> Result<crate::device::kernarg_retirement::Admission> {
        check_packed_prefill_dispatch(self.packed_prefill, p)?;
        if seg >= self.prog_dispatch(p).launches() {
            return Err(RuntimeError::Rejected(
                "prefill segment outside program".into(),
            ));
        }
        self.be
            .preflight_dispatch_chain(self.prefill_segment_launches(p, seg))
    }

    pub(super) fn segment_csr_route(&self, p: usize, seg: usize) -> Option<amd_sparse_mla::Route> {
        if !prefill_segment_specialization_allowed(self.prog_dispatch(p))
            || self.packed_prefill.is_some_and(|b| b.prog == p)
            || self.union_unread(p, seg)
        {
            return None;
        }
        match self.progs[p].prefill_routes.get(seg).copied() {
            Some(PrefillSegmentRoute::SparseMla(route)) => Some(route),
            _ => None,
        }
    }

    pub(crate) fn segment_needs_prepare(&self, p: usize, seg: usize) -> Result<bool> {
        match self.segment_csr_route(p, seg) {
            Some(route) => self
                .sparse_mla
                .as_ref()
                .ok_or_else(|| {
                    RuntimeError::Rejected("sparse MLA route has no loaded kernels".into())
                })?
                .needs_prepare(route, self.tp.map_or(0, |t| t.rank)),
            None => Ok(false),
        }
    }

    pub(crate) fn prepare_segment_quiescent(&self, p: usize, seg: usize) -> Result<()> {
        if let Some(route) = self.segment_csr_route(p, seg) {
            self.sparse_mla
                .as_ref()
                .ok_or_else(|| {
                    RuntimeError::Rejected("sparse MLA route has no loaded kernels".into())
                })?
                .prepare_quiescent(&self.be, route, self.tp.map_or(0, |t| t.rank))?;
        }
        Ok(())
    }

    pub(crate) fn replay_without_prepare(&self, p: usize) -> Result<bool> {
        for seg in 0..self.prog_dispatch(p).launches() {
            if self.segment_needs_prepare(p, seg)? {
                return Ok(false);
            }
        }
        Ok(true)
    }

    pub(crate) fn begin_segment_batch(
        &self,
        ticket: crate::device::kernarg_retirement::Admission,
    ) -> Result<()> {
        self.be.begin_dispatch_batch_admitted(ticket)
    }

    /// Enqueue one ordered decode segment without rearming or draining.
    pub(crate) fn enqueue_decode_segment(
        &mut self,
        p: usize,
        seg: usize,
        interpreter: HsaKernel,
    ) -> Result<()> {
        self.trace_write_bytes
            .set(self.progs[p].trace_records * TRACE_REC_BYTES);
        let route = *self.progs[p].decode_routes.get(seg).ok_or_else(|| {
            RuntimeError::Device(format!(
                "decode segment {seg} is outside {} segments for program {p}",
                self.progs[p].decode_routes.len()
            ))
        })?;
        let is_last_seg = seg + 1 == self.progs[p].decode_routes.len();
        let lt_follows = self.lt_group.0 == Some((p, seg.wrapping_sub(1)));
        let after_signal = self.router_signal_seg.take() == Some((p, seg.wrapping_sub(1)));
        if !matches!(route, DecodeSegmentRoute::GemmLt(_)) {
            self.lt_group.1.clear();
        }
        self.lt_group.0 = Some((p, seg));
        match route {
            DecodeSegmentRoute::IndexFp8(route) => {
                self.index_fp8
                    .as_ref()
                    .ok_or_else(|| {
                        RuntimeError::Device("FP8 indexer route has no loaded kernels".into())
                    })?
                    .enqueue(&self.be, route, &self.tens_table)?;
                self.seg_launches += 1;
            }
            DecodeSegmentRoute::MlaBf16(route) => {
                let kernel = self.mla_bf16.as_ref().ok_or_else(|| {
                    RuntimeError::Device("BF16 MLA route has no loaded kernels".into())
                })?;
                kernel.enqueue(&self.be, route, &self.tens_table)?;
                self.seg_launches += route.launches() as u64 - 1;
            }
            DecodeSegmentRoute::SparseMlaDecode(route) if route.active => {
                let kernel = self.sparse_mla_decode.as_ref().ok_or_else(|| {
                    RuntimeError::Device("sparse MLA decode route has no loaded kernels".into())
                })?;
                kernel.enqueue(&self.be, route, &self.tens_table)?;
                self.seg_launches += 2;
            }
            DecodeSegmentRoute::Interpreter | DecodeSegmentRoute::SparseMlaDecode(_) => {
                if !is_last_seg && after_signal {
                    // Its MoE consumers wait on the router's counter; the shared expert need not.
                    self.be.skip_next_barrier();
                }
                let arg = self.kernarg(p, seg as u32);
                let res = EngineDevice::launch_cooperative(
                    &*self.be,
                    interpreter,
                    self.n_cu,
                    WG_THREADS_8,
                    0,
                    kernarg_bytes(&arg),
                    None,
                );
                if res.is_err() {
                    self.be.clear_skip_barrier();
                }
                res?;
            }
            DecodeSegmentRoute::MlaAttention => {
                let kernel = self.k_decode_mla.ok_or_else(|| {
                    RuntimeError::Device(
                        "decode MLA segment has no validated packet-paired object".into(),
                    )
                })?;
                let arg = self.kernarg(p, seg as u32);
                EngineDevice::launch_cooperative(
                    &*self.be,
                    kernel,
                    self.n_cu,
                    WG_THREADS_8,
                    0,
                    kernarg_bytes(&arg),
                    None,
                )?;
            }
            DecodeSegmentRoute::MoeAiter(route) => {
                let kernel = self.moe_aiter.as_ref().ok_or_else(|| {
                    RuntimeError::Device("AITER decode route has no loaded kernels".into())
                })?;
                kernel.enqueue(&self.be, route, &self.tens_table)?;
                self.seg_launches += route.launches() - 1;
            }
            DecodeSegmentRoute::GemmLt(route) => {
                let kernel = self.gemm_lt.as_ref().ok_or_else(|| {
                    RuntimeError::Device("native decode GEMM has no loaded kernels".into())
                })?;
                if crate::config::RuntimeConfig::get().amd.lt_concurrent {
                    let at = |h: u16| {
                        let o = usize::from(h) * 8;
                        u64::from_le_bytes(self.tens_table[o..o + 8].try_into().unwrap())
                    };
                    let [out, x] = route.io().map(at);
                    if !is_last_seg
                        && lt_follows
                        && !self.lt_group.1.is_empty()
                        && self
                            .lt_group
                            .1
                            .iter()
                            .all(|&(o, i)| o != x && o != out && i != out)
                    {
                        self.be.skip_next_barrier();
                    } else {
                        self.lt_group.1.clear();
                    }
                    self.lt_group.1.push((out, x));
                }
                if let Err(err) = kernel.enqueue(&self.be, route, &self.tens_table) {
                    self.be.clear_skip_barrier();
                    return Err(err);
                }
            }
            DecodeSegmentRoute::Skip => {}
            DecodeSegmentRoute::LtFused(r) => {
                let [kp, kr, _, _] = self.k_inproj.ok_or_else(|| {
                    RuntimeError::Device("PLOW_AMD_LT_FUSE segment has no loaded kernels".into())
                })?;
                let scratch = self.d_inproj.as_ref().map(|m| m.base).ok_or_else(|| {
                    RuntimeError::Device("PLOW_AMD_LT_FUSE has no scratch".into())
                })?;
                let addr = |h: u16| {
                    let at = usize::from(h) * 8;
                    u64::from_le_bytes(self.tens_table[at..at + 8].try_into().unwrap())
                };
                let mut parts = [InprojPartArgs::default(); LT_FUSE_PARTS];
                let mut blk0 = 0;
                for (dst, &(w, out, n)) in parts.iter_mut().zip(&r.parts[..r.n_parts as usize]) {
                    *dst = InprojPartArgs {
                        w: addr(w),
                        out: addr(out),
                        s: 0,
                        n,
                        blk0,
                    };
                    blk0 += n.div_ceil(16);
                }
                let args = InprojArgs {
                    x: addr(r.x),
                    partial: scratch,
                    parts,
                    m: r.m,
                    k: r.k,
                    nparts: r.n_parts,
                    blocks: lt_fuse_blocks(&r),
                    act: 0,
                    limit: 0.0,
                };
                // runtime/amd/glm_inproj.hip: m rows of (KS + 8) bf16.
                self.be.launch_3d_lds(
                    kp,
                    [args.blocks.div_ceil(LT_FUSE_WAVES), r.k / LT_FUSE_KS, 1],
                    (LT_FUSE_WAVES * 64) as u16,
                    r.m * (LT_FUSE_KS + 8) * 2,
                    as_bytes(std::slice::from_ref(&args)),
                )?;
                EngineDevice::launch_kernel(
                    &*self.be,
                    kr,
                    (r.m * args.blocks * 16).div_ceil(256),
                    256,
                    0,
                    as_bytes(std::slice::from_ref(&args)),
                    None,
                )?;
                self.seg_launches += 1;
            }
            DecodeSegmentRoute::RouterNative { gemm, topk } => {
                let [kg, kt] = self.k_router_native.ok_or_else(|| {
                    RuntimeError::Device(
                        "PLOW_AMD_ROUTER_NATIVE segment has no loaded kernels".into(),
                    )
                })?;
                let addr = |h: u16| {
                    let at = usize::from(h) * 8;
                    u64::from_le_bytes(self.tens_table[at..at + 8].try_into().unwrap())
                };
                let ga = RouterGemmArgs {
                    logit: addr(gemm.t[0]),
                    x: addr(gemm.t[1]),
                    w: addr(gemm.t[2]),
                    rows: gemm.i[0],
                    n_exp: gemm.i[1],
                    k: gemm.i[2],
                    pad: 0,
                };
                let ta = RouterTopkArgs {
                    table: addr(topk.t[0]),
                    logit: addr(topk.t[1]),
                    bias: addr(topk.t[3]),
                    rows: topk.i[4],
                    n_exp: topk.i[1],
                    k: topk.i[2],
                    norm: 1,
                    shared_tail: topk.i[5],
                    route_scale: f32::from_bits(topk.fj[0]),
                };
                if let Some((kf, ctr)) = self.k_router_fused.as_ref() {
                    if gemm.i[0].div_ceil(16) as usize > ROUTER_FUSED_TILES {
                        return Err(RuntimeError::Device(
                            "PLOW_AMD_ROUTER_FUSED: too many rows".into(),
                        ));
                    }
                    let fa = RouterFusedArgs {
                        g: ga,
                        t: ta,
                        ctr: ctr.base,
                    };
                    EngineDevice::launch_kernel(
                        &*self.be,
                        *kf,
                        gemm.i[0].div_ceil(16) * gemm.i[1].div_ceil(16),
                        512,
                        0,
                        as_bytes(std::slice::from_ref(&fa)),
                        None,
                    )?;
                    self.seg_launches += 1;
                    return Ok(());
                }
                EngineDevice::launch_kernel(
                    &*self.be,
                    kg,
                    gemm.i[0].div_ceil(16) * gemm.i[1].div_ceil(16),
                    // Eight waves split K (`plow_moe_router_gemm`'s launch bound).
                    512,
                    0,
                    as_bytes(std::slice::from_ref(&ga)),
                    None,
                )?;
                EngineDevice::launch_kernel(
                    &*self.be,
                    kt,
                    topk.i[4].div_ceil(4),
                    256,
                    0,
                    as_bytes(std::slice::from_ref(&ta)),
                    None,
                )?;
                self.seg_launches += 1;
            }
            DecodeSegmentRoute::XrNative(inst) => self.launch_xr_native(&inst)?,
            DecodeSegmentRoute::DenseNative(r) => {
                let [_, kr, kf, kg] = self.k_inproj.ok_or_else(|| {
                    RuntimeError::Device("PLOW_AMD_DENSE_NATIVE has no loaded kernels".into())
                })?;
                let scratch = self.d_inproj.as_ref().map(|m| m.base).ok_or_else(|| {
                    RuntimeError::Device("PLOW_AMD_DENSE_NATIVE has no scratch".into())
                })?;
                let addr = |h: u16| {
                    let at = usize::from(h) * 8;
                    u64::from_le_bytes(self.tens_table[at..at + 8].try_into().unwrap())
                };
                let hrows = scratch + DENSE_H_OFFSET;
                let mut parts = [InprojPartArgs::default(); LT_FUSE_PARTS];
                parts[0] = InprojPartArgs {
                    w: r.w[0],
                    out: hrows,
                    s: r.s[0],
                    n: r.inter,
                    blk0: 0,
                };
                parts[1] = InprojPartArgs {
                    w: r.w[1],
                    out: 0,
                    s: r.s[1],
                    n: r.inter,
                    blk0: r.inter / 16,
                };
                let glu = InprojArgs {
                    x: addr(r.x),
                    partial: scratch,
                    parts,
                    m: r.m,
                    k: r.h,
                    nparts: 2,
                    blocks: r.inter / 8,
                    act: r.act,
                    limit: r.limit,
                };
                let lds = r.m * (LT_FUSE_KS + 8) * 2;
                let wg = (LT_FUSE_WAVES * 64) as u16;
                self.be.launch_3d_lds(
                    kf,
                    [glu.blocks.div_ceil(LT_FUSE_WAVES), r.h / LT_FUSE_KS, 1],
                    wg,
                    lds,
                    as_bytes(std::slice::from_ref(&glu)),
                )?;
                EngineDevice::launch_kernel(
                    &*self.be,
                    kg,
                    (r.m * r.inter).div_ceil(256),
                    256,
                    0,
                    as_bytes(std::slice::from_ref(&glu)),
                    None,
                )?;
                let mut parts = [InprojPartArgs::default(); LT_FUSE_PARTS];
                parts[0] = InprojPartArgs {
                    w: r.w[2],
                    out: addr(r.out),
                    s: r.s[2],
                    n: r.h,
                    blk0: 0,
                };
                let dn = InprojArgs {
                    x: hrows,
                    partial: scratch,
                    parts,
                    m: r.m,
                    k: r.inter,
                    nparts: 1,
                    blocks: r.h / 16,
                    act: 0,
                    limit: 0.0,
                };
                self.be.launch_3d_lds(
                    kf,
                    [dn.blocks.div_ceil(LT_FUSE_WAVES), r.inter / LT_FUSE_KS, 1],
                    wg,
                    lds,
                    as_bytes(std::slice::from_ref(&dn)),
                )?;
                EngineDevice::launch_kernel(
                    &*self.be,
                    kr,
                    (r.m * r.h).div_ceil(256),
                    256,
                    0,
                    as_bytes(std::slice::from_ref(&dn)),
                    None,
                )?;
                self.launch_xr_native(&r.xr)?;
                self.seg_launches += 4;
            }
            DecodeSegmentRoute::KdaDecodeFused(args) => {
                let kernel = self.k_kda_decode_fused.ok_or_else(|| {
                    RuntimeError::Device(
                        "KdaDecodeFused segment has no validated standalone object".into(),
                    )
                })?;
                EngineDevice::launch_kernel(
                    &*self.be,
                    kernel,
                    args.rows * args.heads,
                    256,
                    0,
                    as_bytes(std::slice::from_ref(&args)),
                    None,
                )?;
            }
            DecodeSegmentRoute::MoeW8a8DecPair { args, grid } => {
                let [_, _, kp] = self.k_moe_w8a8_dec.ok_or_else(|| {
                    RuntimeError::Device("W8A8 decode MoE segment has no validated object".into())
                })?;
                EngineDevice::launch_kernel(
                    &*self.be,
                    kp,
                    grid,
                    256,
                    0,
                    as_bytes(std::slice::from_ref(&args)),
                    None,
                )?;
            }
            DecodeSegmentRoute::MoeW8a8Dec {
                glu,
                down,
                grid_glu,
                grid_down,
            } => {
                let [kg, kd, _] = self.k_moe_w8a8_dec.ok_or_else(|| {
                    RuntimeError::Device("W8A8 decode MoE segment has no validated object".into())
                })?;
                EngineDevice::launch_kernel(
                    &*self.be,
                    kg,
                    grid_glu,
                    256,
                    0,
                    as_bytes(std::slice::from_ref(&glu)),
                    None,
                )?;
                EngineDevice::launch_kernel(
                    &*self.be,
                    kd,
                    grid_down,
                    256,
                    0,
                    as_bytes(std::slice::from_ref(&down)),
                    None,
                )?;
                self.seg_launches += 1;
            }
            DecodeSegmentRoute::HcAiter(r) => {
                let [k16, k32, kpre] = self.k_hc_aiter.ok_or_else(|| {
                    RuntimeError::Device("HcAiterDecode segment has no validated object".into())
                })?;
                let tm = if r.tile32 { 32 } else { 16 };
                self.be.launch_3d(
                    if r.tile32 { k32 } else { k16 },
                    [(r.post.m as u32).div_ceil(tm), 1, r.post.split_k as u32],
                    256,
                    as_bytes(std::slice::from_ref(&r.post)),
                )?;
                // Dynamic LDS: max(one bf16 row, reduce partials) = 8192 B at hidden 4096.
                self.be.launch_3d_lds(
                    kpre,
                    [r.pre.m as u32, 1, 1],
                    320,
                    8192,
                    as_bytes(std::slice::from_ref(&r.pre)),
                )?;
                self.seg_launches += 1;
            }
            DecodeSegmentRoute::Router(mut args) => {
                let kernel = self.k_router.ok_or_else(|| {
                    RuntimeError::Device("RouterDecode segment has no validated object".into())
                })?;
                if args.signal_add != 0 {
                    let g = &self.progs[p];
                    args.signal = g.d_ctr.base
                        + g.bank.current() as u64 * g.ctr_span
                        + args.signal * (CTR_STRIDE_U32 * 4) as u64;
                    self.router_signal_seg = Some((p, seg));
                }
                EngineDevice::launch_kernel(
                    &*self.be,
                    kernel,
                    args.rows * args.per_row,
                    WG_THREADS_8,
                    0,
                    as_bytes(std::slice::from_ref(&args)),
                    None,
                )?;
            }
            DecodeSegmentRoute::HcMix(args) => {
                let kernel = self.k_hc_mix.ok_or_else(|| {
                    RuntimeError::Device("HcMixDecode segment has no validated object".into())
                })?;
                EngineDevice::launch_kernel(
                    &*self.be,
                    kernel,
                    24,
                    WG_THREADS_8,
                    0,
                    as_bytes(std::slice::from_ref(&args)),
                    None,
                )?;
            }
            DecodeSegmentRoute::KdaDecodeWide(args) => {
                let kernel = self.k_kda_decode_wide.ok_or_else(|| {
                    RuntimeError::Device(
                        "KdaDecodeFused v3 segment has no validated standalone object".into(),
                    )
                })?;
                EngineDevice::launch_kernel(
                    &*self.be,
                    kernel,
                    args.base.rows * args.base.heads,
                    WG_THREADS_8,
                    0,
                    as_bytes(std::slice::from_ref(&args)),
                    None,
                )?;
            }
            DecodeSegmentRoute::GroupedMoeMxfp4 { glu, down, grid } => {
                let glu_kernel = self.k_grouped_moe_glu.ok_or_else(|| {
                    RuntimeError::Device(
                        "grouped MoE segment has no validated standalone GLU object".into(),
                    )
                })?;
                let down_kernel = self.k_grouped_moe_down.ok_or_else(|| {
                    RuntimeError::Device(
                        "grouped MoE segment has no validated standalone DOWN object".into(),
                    )
                })?;
                EngineDevice::launch_kernel(
                    &*self.be,
                    glu_kernel,
                    grid,
                    WG_THREADS_8,
                    0,
                    as_bytes(std::slice::from_ref(&glu)),
                    None,
                )?;
                EngineDevice::launch_kernel(
                    &*self.be,
                    down_kernel,
                    grid,
                    WG_THREADS_8,
                    0,
                    as_bytes(std::slice::from_ref(&down)),
                    None,
                )?;
                self.seg_launches += 1;
            }
        }
        self.seg_launches += 1;
        Ok(())
    }

    /// Enqueue the single-launch (decode) dispatch of program `p`. No drain.
    ///
    /// Split out of [`AmdEngine::run`] so a TP driver can launch EVERY rank
    /// before waiting on any: the ranks rendezvous on the device through their
    /// cross-GPU counters, inside their own dispatches, so a host wait between
    /// two ranks' launches would make rank 0 spin on a partial rank 1 has not
    /// been dispatched to produce — reintroducing exactly the launched-collective
    /// latency the inline design exists to avoid.
    pub fn enqueue(&mut self, p: usize, k: HsaKernel) -> Result<()> {
        check_packed_prefill_dispatch(self.packed_prefill, p)?;
        self.trace_write_bytes
            .set(self.progs[p].trace_records * TRACE_REC_BYTES);
        let arg = self.kernarg(p, 0);
        EngineDevice::launch_cooperative(
            &*self.be,
            k,
            self.n_cu,
            WG_THREADS_8,
            0,
            kernarg_bytes(&arg),
            None,
        )?;
        self.seg_launches += 1;
        Ok(())
    }

    pub(crate) fn deferred_token_capture_available(&self) -> bool {
        self.k_token_capture.is_some() && self.d_token_ring.is_some()
    }

    /// Queue a copy of the sampled ids after the current decode dispatch.
    /// No drain: the caller owns the existing per-token drain/audit boundary.
    pub(crate) fn enqueue_token_capture(
        &self,
        step: usize,
        quantum: usize,
        batch: usize,
    ) -> Result<()> {
        if step >= quantum || quantum > DEFERRED_TOKEN_MAX_STEPS || batch > self.batch || batch == 0
        {
            return Err(RuntimeError::Device(format!(
                "invalid deferred token capture step={step} quantum={quantum} batch={batch}"
            )));
        }
        let kernel = self.k_token_capture.ok_or_else(|| {
            RuntimeError::Rejected("decode object has no plow_token_capture helper".into())
        })?;
        let ring = self
            .d_token_ring
            .as_ref()
            .ok_or_else(|| RuntimeError::Device("deferred token ring is absent".into()))?;
        let args = TokenCaptureArgs {
            ids: self.devp[self.need(self.t_ids, "in.ids")?].base,
            ring: ring.base,
            step: step as u32,
            quantum: quantum as u32,
            batch: batch as u32,
        };
        EngineDevice::launch_kernel(
            &*self.be,
            kernel,
            (batch as u32).div_ceil(256),
            256,
            0,
            as_bytes(std::slice::from_ref(&args)),
            None,
        )
    }

    /// Read one completed row-major `[batch][quantum]` capture into `out`.
    pub(crate) fn read_token_capture(
        &mut self,
        batch: usize,
        quantum: usize,
        out: &mut Vec<u32>,
    ) -> Result<()> {
        if quantum == 0 || quantum > DEFERRED_TOKEN_MAX_STEPS || batch > self.batch {
            return Err(RuntimeError::Device(format!(
                "invalid deferred token read quantum={quantum} batch={batch}"
            )));
        }
        let bytes = batch * quantum * 4;
        let src = self
            .d_token_ring
            .as_ref()
            .ok_or_else(|| RuntimeError::Device("deferred token ring is absent".into()))?
            .base;
        self.be
            .memcpy_dtoh_pinned(&mut self.h_scalar.as_mut_slice()[..bytes], src)?;
        out.clear();
        out.extend(
            self.h_scalar.as_slice()[..bytes]
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes(c.try_into().expect("4"))),
        );
        Ok(())
    }

    /// Wait for everything this rank has enqueued.
    pub fn drain(&self) -> Result<()> {
        EngineDevice::synchronize(&*self.be)
    }

    /// Enqueue the post-drain exact xctr scan used by compact TP audit.
    pub fn enqueue_xaudit(
        &self,
        p: usize,
        xctr: u64,
        n_xctr: u32,
        n_gpu: u32,
        status: u64,
    ) -> Result<()> {
        let k = self
            .k_xaudit
            .ok_or_else(|| RuntimeError::Device("compact TP audit kernel was not loaded".into()))?;
        let prog = &self.progs[p];
        let arg = XAuditArgs {
            insts: prog.d_xaudit_inst.base,
            n_inst: prog.n_xaudit_inst,
            _pad: 0,
            xctr,
            n_xctr,
            n_gpu,
            status,
        };
        EngineDevice::launch_kernel(
            &*self.be,
            k,
            1,
            256,
            0,
            as_bytes(std::slice::from_ref(&arg)),
            None,
        )
    }

    /// Run every segment of program `p`, then drain ONCE.
    ///
    /// The single drain is correct only because each dispatch carries the AQL
    /// barrier bit, which chains segment k+1 behind segment k on the packet
    /// processor with no host round-trip.
    ///
    /// # This shape is WRONG under TP, and that is not a performance opinion
    ///
    /// `tp_decode.c` records the failure: enqueueing all of one rank's segments
    /// and only then moving to the next rank let the ranks **desync — a lagging
    /// rank made peers time out and bail, giving a WRONG, 100x-slow reduction at
    /// TP>=4.** A class-8 segment holds both of a layer's all-reduces, and the
    /// inline system-scope gate only rendezvouses cheaply if every rank is
    /// inside that segment at the same time. So a TP prefill goes PER-SEGMENT,
    /// ALL-RANKS, with a host barrier between segments — see
    /// [`crate::exec::amd_tp::AmdTpGroup::prefill`]. This method stays as it is
    /// because on ONE GPU there is no peer to desync from.
    ///
    pub fn run_segmented(&mut self, p: usize) -> Result<()> {
        self.rearm(p)?;
        let n_seg = self.prog_dispatch(p).launches();
        let t0 = std::time::Instant::now();
        let replay = self.graph_phase_replay(p) && self.replay_without_prepare(p)?;
        if replay {
            self.begin_graph_phase_replay(p)?;
        }
        for seg in 0..n_seg {
            self.enqueue_segment(p, seg)?;
        }
        if replay {
            self.commit_graph_phase_replay()?;
        }
        let t1 = std::time::Instant::now();
        if let Err(e) = self.drain() {
            tracing::warn!(
                error = %e,
                error_code = ?e.device_code(),
                fatal = e.is_fatal(),
                program = p,
                segments = n_seg,
                grid = self.n_cu,
                "segmented run failed at drain"
            );
            return Err(e);
        }
        let t2 = std::time::Instant::now();
        self.seg_enq_us += (t1 - t0).as_secs_f64() * 1e6;
        self.seg_drain_us += (t2 - t1).as_secs_f64() * 1e6;
        crate::obs::ttft::PF_SEGMENTS.tally(n_seg as u64);
        crate::obs::ttft::PF_ENQUEUE.add((t1 - t0).as_nanos() as u64);
        crate::obs::ttft::PF_DRAIN.add((t2 - t1).as_nanos() as u64);
        Ok(())
    }

    /// Single-launch run — the decode path, which is not segmented.
    /// # The re-arm is BEHIND the enqueue, not in front of it
    ///
    /// With [`ctr_dbuf`] on, the bank this dispatch reads was already zeroed —
    /// by the PREVIOUS dispatch, while the GPU was busy. So the order is
    /// enqueue, then clear the stale bank, then drain: the clear's two blocking
    /// SDMA round trips (56 µs measured, §`ctr_dbuf`) overlap 11.6 ms of
    /// megakernel instead of delaying its start. Flipping `bank` after the
    /// enqueue is safe because `enqueue` memcpy'd its own kernarg slot, so the
    /// launch already captured the address it will use.
    ///
    /// Correctness rests on one thing: the bank being cleared is not the one
    /// the in-flight dispatch is reading. That holds because `run` drains
    /// before it returns, so dispatch N-1 (which dirtied `stale`) has retired
    /// before dispatch N is even staged.
    pub fn run(&mut self, p: usize, k: HsaKernel) -> Result<()> {
        self.run_with_capture(p, k, None)
    }

    pub(super) fn run_with_capture(
        &mut self,
        p: usize,
        k: HsaKernel,
        capture: Option<(usize, usize)>,
    ) -> Result<()> {
        use crate::obs::dstep;
        if requires_segmented_decode(&self.progs[p].decode_routes) {
            if !ctr_dbuf() {
                dstep::timed(&dstep::REARM, || self.rearm(p))?;
            }
            let t0 = std::time::Instant::now();
            let n = self.decode_launches(p);
            dstep::timed(&dstep::ENQUEUE, || {
                for seg in 0..n {
                    self.enqueue_decode_segment(p, seg, k)?;
                }
                Ok(())
            })?;
            if ctr_dbuf() {
                let cur = self.progs[p].bank.current();
                dstep::timed(&dstep::REARM, || self.rearm_bank(p, 1 - cur))?;
                self.progs[p].bank.select_rearmed_inactive();
            }
            if let Some((step, quantum)) = capture {
                self.enqueue_token_capture(step, quantum, self.progs[p].t as usize)?;
            }
            dstep::timed(&dstep::DRAIN, || self.drain())?;
            self.seg_drain_us += t0.elapsed().as_secs_f64() * 1e6;
            return Ok(());
        }
        if !ctr_dbuf() {
            dstep::timed(&dstep::REARM, || self.rearm(p))?;
        }
        let t0 = std::time::Instant::now();
        if let Err(e) = dstep::timed(&dstep::ENQUEUE, || self.enqueue(p, k)) {
            tracing::warn!(
                error = %e,
                error_code = ?e.device_code(),
                fatal = e.is_fatal(),
                program = p,
                grid = self.n_cu,
                block = WG_THREADS_8,
                "program dispatch failed at enqueue"
            );
            return Err(e);
        }
        if ctr_dbuf() {
            let cur = self.progs[p].bank.current();
            dstep::timed(&dstep::REARM, || self.rearm_bank(p, 1 - cur))?;
            self.progs[p].bank.select_rearmed_inactive();
        }
        if let Some((step, quantum)) = capture {
            self.enqueue_token_capture(step, quantum, self.progs[p].t as usize)?;
        }
        // The drain is where an async kernel trap surfaces — capture the
        // dispatch shape at the site before propagating.
        if let Err(e) = dstep::timed(&dstep::DRAIN, || self.drain()) {
            tracing::warn!(
                error = %e,
                error_code = ?e.device_code(),
                fatal = e.is_fatal(),
                program = p,
                grid = self.n_cu,
                block = WG_THREADS_8,
                "program dispatch failed at drain"
            );
            return Err(e);
        }
        self.seg_drain_us += t0.elapsed().as_secs_f64() * 1e6;
        Ok(())
    }
}
