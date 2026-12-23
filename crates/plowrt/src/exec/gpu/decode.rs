use super::*;

impl GpuEngine {
    pub fn vocab(&self) -> usize {
        self.vocab
    }

    pub fn max_ctx(&self) -> usize {
        self.max_ctx
    }

    /// Decode batch B — how many independent sequence slots this engine
    /// drives (the compiled `PLOW_DECODE_BATCH`).
    pub fn batch(&self) -> usize {
        self.batch
    }

    pub fn kv_row_bytes(&self) -> u64 {
        self.kv_row_bytes
    }

    /// With live KV, re-derived from device memory now: what this engine holds (the block-
    /// granular cache's live blocks, or the slot rings' mapped slots plus recycled units) plus
    /// what is free above the load-time reserve, so buffers other models or this engine's own
    /// routes allocate after load (lazily, on their first launch) shrink the budget instead of
    /// competing with it. At least one unit, so a request never looks larger than the device.
    ///
    /// Derived from `free + held` (the device as if this cache held nothing), never `held` plus a
    /// clamped `free - reserve`: once mapping dipped into the reserve the clamp made the budget
    /// track `held`, and every block mapped past the commitments admitted another sequence
    /// (Qwen3.8-27B 4K c32 at PLOW_KV_MEM_UTIL 0.91: an 11.3 GiB budget ratcheted to 15.9 GiB).
    pub fn kv_admission(&self) -> Option<crate::sched::admission::KvBudget> {
        // A co-resident cap is the budget itself, not a bound on `free + held - reserve`: that
        // reserve was sized while this engine was alone, and the other engines' own allocations
        // take free memory the manager already split, so the dynamic budget would fall under
        // the cap (and under one request) while the device still holds this engine's share.
        if let Some(cap) = self.kv_budget_cap {
            let mut budget = self.kv_admission?;
            budget.budget_bytes = cap;
            return Some(budget);
        }
        self.kv_admission_uncapped()
    }

    /// Device bytes only this engine's admitted sequences hold now (pool blocks the prefix cache
    /// does not reference, mapped ring slots), less the row-zero columns every slot keeps. Cache
    /// blocks, pool spares and the block store are left out: they shrink only under this engine's
    /// own pressure. Parked ring units are returned before shares are taken (`enter_co_tenancy`).
    pub fn kv_live_held(&self) -> u64 {
        self.kv_held_now().saturating_sub(self.kv_row_zero_bytes)
    }

    pub(super) fn kv_held_now(&self) -> u64 {
        let Some(vmm) = self.vmm.as_ref() else {
            return 0;
        };
        let rings = vmm.rings.as_ref().map_or(0, |rings| {
            rings.stats().mapped_slots as u64 * rings.slot_charge()
        });
        let blocks = vmm.kv.as_ref().map_or(0, |kv| {
            let st = kv.stats();
            st.blocks_live.saturating_sub(st.cache_blocks) * kv.block_bytes()
        });
        blocks + rings
    }

    /// Co-residency: cap the admission budget at `cap` and keep `keep_free` bytes free of this
    /// engine's prefix caches, the room the other engines' caps and the shared reserve need.
    /// `(None, 0)` restores the solo budget and floors.
    pub fn set_co_tenant(&mut self, cap: Option<u64>, keep_free: u64) {
        self.kv_budget_cap = cap;
        if cap.is_none() {
            if let (Some(solo), Some(rings)) = (
                self.solo_ring_retention.take(),
                self.vmm.as_mut().and_then(|v| v.rings.as_mut()),
            ) {
                rings.set_retention(solo);
            }
        }
        if self.cache_floor == 0 {
            return;
        }
        let floor = self.cache_floor.max(keep_free);
        let Some(vmm) = self.vmm.as_mut() else {
            return;
        };
        if let Some(kv) = vmm.kv.as_mut() {
            kv.enable_pressure_eviction(floor);
        }
        if let Some(bs) = vmm.blocks.as_ref() {
            match self.store_floor_band {
                Some(band) => bs.set_device_floor(floor + band),
                None => bs.set_device_floor(if keep_free > 0 { floor } else { 0 }),
            }
        }
    }

    /// Before co-resident shares are taken: released slots' rings go back to the driver instead
    /// of parking or recycling, so every byte they held is free memory the shares can split and
    /// none is retained outside a request while co-resident. Queued work may still write a
    /// parked slot's idle lane, so the stream drains first. `set_co_tenant(None, _)` restores.
    pub fn enter_co_tenancy(&mut self) -> Result<()> {
        if self.solo_ring_retention.is_some() {
            return Ok(());
        }
        let Some(rings) = self.vmm.as_ref().and_then(|v| v.rings.as_ref()) else {
            return Ok(());
        };
        let solo = rings.retention();
        self.be.stream_synchronize(&self.stream)?;
        if let Some(rings) = self.vmm.as_mut().and_then(|v| v.rings.as_mut()) {
            rings.set_retention((true, true, 0));
        }
        self.solo_ring_retention = Some(solo);
        Ok(())
    }

    pub(super) fn kv_admission_uncapped(&self) -> Option<crate::sched::admission::KvBudget> {
        let mut budget = self.kv_admission?;
        let Some(vmm) = self.vmm.as_ref() else {
            return Some(budget);
        };
        // `held` is read before the device query: a block the pre-mapper maps between the two
        // reads then counts in neither (free already shrank, held not yet grown), never in both.
        // A hybrid packet holds both: block-pool KV for its full layers and live sliding rings.
        // Rings left out of `held` were charged twice, once as used device memory and again per
        // request (`request_bytes`): 26B BF16 admitted ~21 of 32 slots under overload.
        let rings_held = vmm.rings.as_ref().map(|rings| {
            let slot = rings.slot_charge();
            (rings.dynamic_committed_bytes(), slot)
        });
        let (held, floor) = match (vmm.kv.as_ref(), rings_held) {
            (Some(kv), rings) => (
                kv.mapped_bytes() + rings.map_or(0, |(bytes, _)| bytes),
                kv.block_bytes(),
            ),
            (None, Some(rings)) => rings,
            (None, None) => return Some(budget),
        };
        // The block store's slabs are cache the pool takes back on demand (`shrink` on the
        // OOM path), so they count as held like the multi-mapped cache blocks did; left out,
        // the budget collapsed to the floor once the store filled the device and admission
        // queued every request (TTFT p50 68 ms -> 137 ms, p99 645 ms -> 3 s at rate 2.7).
        let held = held
            + vmm
                .blocks
                .as_ref()
                .map_or(0, |bs| bs.device_reserved_bytes());
        let Ok((free, total)) = self.be.cached_mem_info() else {
            return Some(budget);
        };
        budget.budget_bytes = RuntimeConfig::get()
            .kv_admit_live(free + held, total, self.kv_admit_reserve)
            .max(floor);
        if tracing::enabled!(target: "plowrt::kv_budget", tracing::Level::DEBUG) {
            if let Some(kv) = vmm.kv.as_ref() {
                let st = kv.stats();
                tracing::debug!(
                    target: "plowrt::kv_budget",
                    mapped_mib = held >> 20,
                    live = st.blocks_live,
                    pooled = st.blocks_pooled,
                    stale = st.blocks_stale,
                    cache = st.cache_blocks,
                    seq_cols = ?kv.seq_blocks_hist(),
                    active = self.vmm_active.iter().filter(|&&a| a).count(),
                    free_mib = free >> 20,
                    budget_mib = budget.budget_bytes >> 20,
                    "kv admission budget"
                );
            }
        }
        Some(budget)
    }

    /// Free device memory this engine's KV admission leaves unbudgeted (fixed at load).
    pub fn kv_admit_reserve(&self) -> u64 {
        self.kv_admit_reserve
    }

    pub fn auto_nominal_slots(&self) -> Option<u32> {
        self.auto_nominal_slots
    }

    /// Give `bytes` of device memory back from this engine's caches for another model's load:
    /// parked live rings, then the prefix cache above its floor. Waits for this engine's queued
    /// work first (an idle lane of a parked ring may still be written by it). Returns whether
    /// anything was released or queued for release.
    pub fn reclaim_device(&mut self, bytes: u64) -> Result<bool> {
        if self.vmm.is_none() {
            return Ok(false);
        }
        self.be.stream_synchronize(&self.stream)?;
        let mut released = false;
        if let Some(rings) = self.vmm.as_mut().and_then(|v| v.rings.as_mut()) {
            released = rings.release_parked_upto(RECLAIM_PARK_SLOTS);
        }
        // Parked rings first: the caller re-reads free memory and asks again if still short.
        if !released {
            if let Some((_, kv)) = self.vmm_prefix() {
                released = kv.reclaim_above_floor(bytes);
            }
        }
        Ok(released)
    }

    pub fn kv_pressure_events(&self) -> u64 {
        self.kv_pressure_events
    }

    /// A slot could not begin for device memory and waits.
    pub fn note_kv_pressure(&mut self) {
        self.kv_pressure_events += 1;
    }

    /// Decode widths this loaded engine can execute, in ascending order.
    ///
    /// `decode_rungs` contains only the narrow programs; the main program is
    /// the widest rung. Lt and multi-step execution use the main program, so
    /// advertise only that width when either path is active.
    pub fn effective_decode_rungs(&self) -> Box<[u32]> {
        effective_decode_widths(
            self.decode_rungs.iter().map(|r| r.rows),
            self.batch,
            self.decode_rungs.is_empty(),
        )
    }

    /// Shared handle to the stop-token set (checkpoint `eos_token_id`).
    pub fn stop_ids(&self) -> &std::sync::Arc<Vec<u32>> {
        &self.stop_ids
    }

    /// Take the reusable f32 logits buffer (leaves an empty Vec in its place).
    /// Caller must return it via [`Self::return_logits_buf`] after use.
    pub fn take_logits_buf(&mut self) -> Vec<f32> {
        std::mem::take(&mut self.logits_f32)
    }

    /// Return the reusable f32 logits buffer previously taken.
    pub fn return_logits_buf(&mut self, buf: Vec<f32>) {
        self.logits_f32 = buf;
    }

    /// Start a new sequence in slot `b`: `total` tokens (prompt + generation
    /// budget) must fit the compiled context. The KV cache needs no explicit
    /// reset — `in.kvlen` bounds what the attention reads, so rewinding
    /// `pos[b]` to 0 makes the slot's old cache rows unreachable.
    pub fn begin_slot(&mut self, b: usize, total: usize) -> Result<()> {
        let mut keep = self.resume_rows.get_mut(b).map_or(0, std::mem::take);
        if b >= self.batch {
            return Err(RuntimeError::Rejected(format!(
                "slot {b} out of range (engine batch {})",
                self.batch
            )));
        }
        if total > self.max_ctx {
            return Err(RuntimeError::ContextLength(format!(
                "prompt + max_tokens = {total} exceeds the compiled context {}",
                self.max_ctx
            )));
        }
        if keep > 0 && !self.can_resume_slot(b, keep as usize) {
            keep = 0;
        }
        let attach_off = self.prefix_attach_off[b];
        self.slot_prefixes.clear(b);
        self.reset_packed_admission(b);
        self.prefix_attach_off[b] = attach_off;
        self.state_drop(b);
        // A retirement deferred behind a step that then failed (queue cleared) must not fire
        // against the request seated here now.
        if let Some(p) = self.pipe.as_mut() {
            p.queue.forget(b);
        }
        self.slot_generations[b] = self.slot_generations[b].wrapping_add(1);
        self.kv_hw[b] = 0;
        if let Some(state) = &self.recurrent {
            for &(index, stride) in &state.tensors {
                self.be.memset_d8_async(
                    self.devp[index].base + b as u64 * stride,
                    0,
                    stride as usize,
                    &self.stream,
                )?;
            }
        }
        let t0 = pf_packlog_on().then(std::time::Instant::now);
        if let Some(rings) = self.vmm.as_mut().and_then(|v| v.rings.as_mut()) {
            rings.ensure_slot(b)?;
        }
        let t_ring = t0.map(|t| t.elapsed());
        // VMM: if this slot was not already retired (`vmm_active[b]` or `pos[b] > 0`), publish
        // its finished blocks first. Always quiesce slot `b`'s pending store copies (O(1) no-op
        // when slot `b` has none) and call `v.begin_seq(b)` because idle decode lanes may have
        // mapped row 0 while the slot was retired.
        if self.vmm_active[b] || self.pos[b] > 0 {
            self.vmm_publish(b, self.pos[b]);
        }
        self.publish_off[b] = false;
        self.blocks_quiesce_slot(Some(b))?;
        self.trace_finish(b);
        let t_publish = t0.map(|t| t.elapsed());
        self.pos[b] = keep;
        self.vmm_attached[b] = 0;
        self.speech_prefix[b] = self.staged_speech_prefix[b].take();
        if let Some(v) = &self.vmm {
            self.vmm_active[b] = true;
            self.seq_tokens[b].clear();
            self.seq_tokens[b].reserve(total);
            v.begin_seq(b);
            if v.prefix_kv().is_none() {
                v.ensure_rows(b, 1)?;
            }
        }
        if let (Some(t0), Some(ring), Some(publish)) = (t0, t_ring, t_publish) {
            eprintln!(
                "PACKLOG BEGIN slot={b} ring_us={} publish_us={} seq_us={}",
                ring.as_micros(),
                (publish - ring).as_micros(),
                (t0.elapsed() - publish).as_micros()
            );
        }
        Ok(())
    }

    /// Bench-only: move slot `b` back to position `len` (at most its current one), keeping the
    /// cache rows below it, so repeated timed steps read the same kv length.
    pub fn rewind_slot(&mut self, b: usize, len: usize) -> Result<()> {
        if len > self.pos[b] as usize {
            return Err(RuntimeError::Rejected(
                "rewind_slot: unsupported slot state".into(),
            ));
        }
        // Recurrent state only exists at the slot's current position: a rewind needs the
        // snapshot `snapshot_slot` took at exactly `len`.
        if let Some(rec) = &self.recurrent {
            let Some((pos, copies)) = &self.rewind_snapshots[b] else {
                return Err(RuntimeError::Rejected(
                    "rewind_slot: no recurrent snapshot".into(),
                ));
            };
            if *pos as usize != len {
                return Err(RuntimeError::Rejected(
                    "rewind_slot: snapshot position differs".into(),
                ));
            }
            // On the engine stream: the legacy-stream copy does not order against the
            // non-blocking stream, and the next step would read slots still being restored.
            for (&(index, per_slot), mem) in rec.tensors.iter().zip(copies) {
                self.be.memcpy_dtod_async(
                    self.devp[index].base + b as u64 * per_slot,
                    mem.base,
                    per_slot,
                    &self.stream,
                )?;
            }
        }
        // VMM rows below the old position stay mapped; only the prefix history shrinks with it.
        if let Some(s) = &mut self.spec {
            s.end_pending()?;
        }
        self.seq_tokens[b].truncate(len);
        self.pos[b] = len as _;
        self.spec_hidden_forget(b);
        Ok(())
    }

    /// Bench-only: remember slot `b`'s recurrent state at its current position for `rewind_slot`.
    /// A no-op without recurrent state.
    pub fn snapshot_slot(&mut self, b: usize) -> Result<()> {
        let Some(rec) = &self.recurrent else {
            return Ok(());
        };
        let mut copies = Vec::with_capacity(rec.tensors.len());
        for &(index, per_slot) in &rec.tensors {
            let mem = self.be.alloc(0, per_slot)?;
            self.be.memcpy_dtod_async(
                mem.base,
                self.devp[index].base + b as u64 * per_slot,
                per_slot,
                &self.stream,
            )?;
            copies.push(mem);
        }
        self.rewind_snapshots[b] = Some((self.pos[b], copies));
        Ok(())
    }

    /// Whether a finished sequence's cache rows survive in its slot until the next `begin_slot`:
    /// static per-slot KV (no VMM mappings to drop, no recurrent state to reset).
    pub fn slot_resume_supported(&self) -> bool {
        self.vmm.is_none() && self.recurrent.is_none()
    }

    pub(super) fn live_slot_prefix_supported(&self) -> bool {
        self.resume_ring_slack.is_none()
            && self
                .vmm
                .as_ref()
                .is_some_and(|v| v.kv.is_none() && v.rings.is_some())
    }

    pub(super) fn slot_prefix_backing(&self, b: usize) -> Option<u64> {
        self.vmm.as_ref()?.rings.as_ref()?.residency(b)
    }

    pub fn reuse_slot_prefix(&mut self, b: usize, keys: &[u64]) -> usize {
        let backing = self.slot_prefix_backing(b);
        let rows = self.slot_prefixes.take(b, keys, backing);
        let tail = (self.pf_compact() && self.packed_padding_limit().is_none())
            .then(|| self.prefill.first().map(|p| p.t as usize))
            .flatten();
        let rows = prefix::prefix_with_tail_room(rows, self.max_ctx, tail);
        if !self.slot_prefix_reuse_supported() {
            return 0;
        }
        if self.can_resume_slot(b, rows) {
            rows
        } else {
            0
        }
    }

    pub fn keep_slot_prefix(&mut self, b: usize, epoch: u64, keys: Vec<u64>) {
        if epoch == self.slot_prefix_epoch()
            && self.slot_prefix_reuse_supported()
            && self.pos[b] as usize >= keys.len().saturating_sub(1)
        {
            let backing = self.slot_prefix_backing(b);
            if self.live_slot_prefix_supported() {
                if backing.is_none() {
                    return;
                }
                let rings = self.vmm.as_mut().unwrap().rings.as_mut().unwrap();
                let (recycle, bounded, cap) = rings.retention();
                if recycle && !bounded {
                    rings.enable_bounded_park(cap);
                }
            }
            self.slot_prefixes.publish(b, keys, backing);
        }
    }

    pub fn forget_slot_prefix(&mut self, b: usize) {
        self.slot_prefixes.clear(b);
    }

    pub fn slot_prefix_epoch(&self) -> u64 {
        self.slot_prefixes.epoch
    }

    pub fn slot_prefix_reuse_supported(&self) -> bool {
        (self.slot_resume_supported()
            || (self.recurrent.is_none() && self.live_slot_prefix_supported()))
            && self.resume_ring_slack.is_none()
            && !self.drain_before_unmap
    }

    /// Make the next `begin_slot(b, ..)` keep slot `b`'s first `rows` cache rows (a retained
    /// session prefix) and start its sequence there. Returns the rows kept: `rows`, or 0 (the
    /// sequence starts cold) unless the slot still holds that many rows.
    pub fn resume_slot(&mut self, b: usize, rows: usize) -> usize {
        let ok = self.can_resume_slot(b, rows);
        if let Some(r) = self.resume_rows.get_mut(b) {
            *r = if ok { rows as u32 } else { 0 };
        }
        if ok {
            rows
        } else {
            0
        }
    }

    pub(super) fn can_resume_slot(&self, b: usize, rows: usize) -> bool {
        (self.slot_resume_supported()
            || (self.recurrent.is_none() && self.live_slot_prefix_supported()))
            && b < self.batch
            && (!self.live_slot_prefix_supported() || self.slot_prefix_backing(b).is_some())
            && self
                .slot_prefixes
                .backing_matches(b, self.slot_prefix_backing(b))
            && rows <= self.pos[b] as usize
            && rows < self.max_ctx
            && self
                .resume_ring_slack
                .is_none_or(|s| self.pos[b].max(self.kv_hw[b]) as usize - rows <= s as usize)
            && self.pipe.as_ref().is_none_or(|p| !p.holds(b))
    }

    /// Slot `b`'s current sequence belongs to a session (`X-Session-Id`): the VMM prefix cache
    /// protects its newest boundary for `PLOW_PREFIX_SESSION_TTL_S` (0 = none). `_ttl` is the
    /// static-slot retention TTL, which the VMM path does not use.
    pub fn hold_session_prefix(&mut self, b: usize, _ttl: std::time::Duration) {
        if self.vmm_prefix_enabled() && b < self.batch {
            if let Some(kv) = self.vmm.as_ref().and_then(|v| v.kv.as_ref()) {
                let ttl = crate::config::RuntimeConfig::get().prefix_session_ttl();
                kv.hold_session(b, ttl);
            }
        }
    }

    /// Slot `b`'s request is its session's last turn (`X-Session-End`).
    pub fn set_session_end(&mut self, b: usize, end: bool) {
        if b < self.batch {
            self.session_end[b] = end;
        }
    }

    /// Slot `b`'s client disconnected before its response completed.
    pub fn note_disconnect(&mut self, b: usize) {
        if b < self.batch {
            self.disconnected[b] = true;
        }
    }

    /// Step entry points report their outcome: a failed step may leave kernels queued.
    pub(super) fn note_step_result(&mut self, failed: bool) {
        self.drain_before_unmap |= failed;
        if failed {
            self.slot_prefixes.clear_all();
            self.forget_depth_memory();
        }
    }

    pub fn retire_slot(&mut self, b: usize, cache_output: bool) {
        if RuntimeConfig::get().nv.pf_trace_log {
            if let Ok(Some(s)) = self.trace_summary() {
                tracing::info!("decode {s}");
            }
        }
        // Rows not keyed by their ids (speech frame rows) are never published.
        let cache_output = cache_output && !self.prefix_attach_off[b];
        self.staged_prefix[b] = None;
        self.staged_speech_prefix[b] = None;
        self.prefix_attach_off[b] = false;
        if let Some(p) = self.pipe.as_mut() {
            if p.queue.defer_retire(b, cache_output) {
                return;
            }
            p.queue.forget(b);
        }
        // The unmaps below are host-side, outside stream order. A step that returned an error
        // can leave kernels queued that still write this slot (an unfed row writes its KV at
        // `pos`); a launch window's work never touches a slot it retires. A successful step has
        // read its ids back and a pipelined one defers the retirement above, so only the error
        // case drains: draining every retirement stalled the decode pipeline behind the next
        // queued launch (26B BF16 at 2.7 sessions/s: +30 ms on 40% of prefill ticks).
        if self.drain_before_unmap && !self.window_open {
            match self.be.stream_synchronize(&self.stream) {
                Ok(()) => self.drain_before_unmap = false,
                Err(e) => tracing::warn!(slot = b, error = %e, "retire: stream drain failed"),
            }
        }
        if self.pos[b] > 0 {
            self.dump_slot_kv(b, "retire", self.pos[b]);
        }
        self.slot_generations[b] = self.slot_generations[b].wrapping_add(1);
        self.reset_packed_admission(b);
        let session_end = std::mem::take(&mut self.session_end[b]);
        let disconnected = std::mem::take(&mut self.disconnected[b]);
        if !self.vmm_active[b] {
            if let Some(rings) = self.vmm.as_mut().and_then(|v| v.rings.as_mut()) {
                rings.release_idle(b);
            }
            return;
        }
        // The turn-end pass: restores or touches the prompt end (the next turn's attach point).
        // On abort/disconnect, preserve whatever prefill or decode work was already computed.
        if cache_output || disconnected {
            self.vmm_publish(b, self.pos[b]);
        }
        // After the publish, so the signal demotes the boundary this turn just touched and the
        // request cannot re-protect it.
        let signal = if session_end {
            Some(crate::memory::vmm::DemoteSignal::Header)
        } else {
            // Client cancel-and-resend waves re-send immediately; do not demote to cold LRU
            None
        };
        if let (Some(signal), Some((_, kv))) = (signal, self.vmm_prefix()) {
            kv.demote_session(b, signal);
        }
        self.trace_finish(b);
        // Idle decode lanes must write past the retained prefix, including parked live slots.
        self.pos[b] = if self.live_slot_prefix_supported() && self.slot_prefix_reuse_supported() {
            self.slot_prefixes
                .retained_rows(b, self.slot_prefix_backing(b)) as u32
        } else {
            0
        };
        self.vmm_attached[b] = 0;
        // A retired row decodes as an idle lane from position 0: a stale learned-position base
        // above it traps `EmbedPosBf16` (`in.pos_base`, speech packets). The mux writes bases in
        // the same stream order (`write_tensor_ordered`), so this reset never lands after a
        // later base.
        if let Some(base) = self
            .handle_of("in.pos_base")
            .map(|i| self.devp[i].base + b as u64 * 4)
        {
            if let Err(e) = self.be.memset_d8_async(base, 0, 4, &self.stream) {
                tracing::warn!(slot = b, error = %e, "retire: pos_base reset failed");
            }
        }
        if let Err(e) = self.blocks_quiesce_slot(Some(b)) {
            // A store copy may still read the rings: they stay mapped (leaked).
            tracing::error!(slot = b, error = %e, "retire: store copy drain failed, rings kept");
            return;
        }
        // The live ring goes back first: `begin_seq`'s pressure trim then sees that memory free
        // instead of evicting cached boundaries for it.
        if let Some(rings) = self.vmm.as_mut().and_then(|v| v.rings.as_mut()) {
            rings.release_slot(b);
        }
        // Decode's backstop maps row zero before any inactive-row write.
        self.vmm.as_ref().unwrap().begin_seq(b);
        self.seq_tokens[b].clear();
        self.vmm_active[b] = false;
        self.speech_prefix[b] = None;
    }

    pub(super) fn reset_packed_admission(&mut self, b: usize) {
        self.staged_prefix[b] = None;
        self.prefix_attach_off[b] = false;
        if self.packed_admission[b] == PackedAdmission::Ready {
            self.kv_admission_epoch = self.kv_admission_epoch.wrapping_add(1);
        }
        // A wait on an in-flight prefix that ends here (cancelled before admission) drops its
        // reservation; an admitted one is replaced by its attach.
        if self.packed_admission[b] != PackedAdmission::Pending {
            if let Some(kv) = self.vmm.as_ref().and_then(|v| v.kv.as_ref()) {
                kv.clear_await(b);
            }
        }
        self.packed_admission[b] = PackedAdmission::Pending;
    }

    pub(crate) fn packed_slot_ready(&self, b: usize) -> bool {
        self.packed_admission[b] == PackedAdmission::Ready
    }

    pub(crate) fn admit_packed_slot(
        &mut self,
        b: usize,
        prompt: &[u32],
        total: usize,
    ) -> Result<Option<usize>> {
        match self.packed_admission.get(b) {
            Some(PackedAdmission::Ready) => return Ok(Some(self.pos[b] as usize)),
            Some(PackedAdmission::Waiting(epoch, since))
                if *epoch == self.kv_admission_epoch && since.elapsed() < KV_MEMORY_RETRY =>
            {
                return Ok(None);
            }
            Some(PackedAdmission::Pending)
                if self.packed_admission.iter().any(|state| {
                    matches!(state, PackedAdmission::Waiting(epoch, since)
                        if *epoch != self.kv_admission_epoch || since.elapsed() >= KV_MEMORY_RETRY)
                }) =>
            {
                // Retry older waiters before a new arrival takes released pages.
                return Ok(None);
            }
            None => return Err(RuntimeError::Rejected(format!("slot {b} out of range"))),
            _ => {}
        }
        let identities = self.staged_speech_prefix[b].clone();
        let cache_prompt = identities.as_deref().unwrap_or(prompt);
        let keyed = !self.prefix_needs_row_keys || identities.is_some();
        // In-flight sharing: another slot is prefilling this prompt's shared prefix. Wait
        // for its whole-block checkpoint (one attach + the tail) instead of recomputing the
        // shared rows beside it; bounded, and released when the owner publishes or retires.
        if self.vmm_prefix_enabled()
            && keyed
            && !self.prefix_attach_off[b]
            && crate::config::RuntimeConfig::get().prefix_inflight_wait()
        {
            // One deadline for both waits: alternating them must not restart either.
            let since = match self.packed_admission[b] {
                PackedAdmission::WaitingPrefix(since) | PackedAdmission::WaitingRestore(since) => {
                    since
                }
                _ => std::time::Instant::now(),
            };
            if since.elapsed() < INFLIGHT_WAIT_LIMIT {
                if let Some((owner, rows)) = self.vmm_inflight_prefix(b, cache_prompt) {
                    if self.packed_admission[b] != PackedAdmission::WaitingPrefix(since) {
                        tracing::info!(
                            slot = b,
                            owner,
                            rows,
                            prompt = prompt.len(),
                            "gpu: packed admission waiting on in-flight prefix"
                        );
                    }
                    self.packed_admission[b] = PackedAdmission::WaitingPrefix(since);
                    return Ok(None);
                }
            }
        }
        if self.vmm_prefix_enabled() && keyed && self.pos[b] == 0 && !self.prefix_attach_off[b] {
            let since = match self.packed_admission[b] {
                PackedAdmission::WaitingPrefix(since) | PackedAdmission::WaitingRestore(since) => {
                    since
                }
                _ => std::time::Instant::now(),
            };
            let restoring = since.elapsed() < RESTORE_WAIT_LIMIT
                && self
                    .vmm_prefix()
                    .and_then(|(_, kv)| {
                        kv.attach_handle(
                            cache_prompt,
                            if identities.is_some() {
                                None
                            } else {
                                self.staged_prefix[b].as_ref()
                            },
                        )
                    })
                    .is_some_and(|handle| self.blocks_restoring(handle));
            if restoring {
                self.packed_admission[b] = PackedAdmission::WaitingRestore(since);
                return Ok(None);
            }
        }
        let host_t = pf_packlog_on().then(std::time::Instant::now);
        let mut marks = [0u64; 3];
        // `begin_slot` resets the slot's admission state, staged key included: carry the key
        // across it to the attach (a failed attempt drops it; the mux keeps its own copy).
        let staged = self.staged_prefix[b].take();
        // So is a refused attach (`set_prefix_attach`): rows not keyed by their ids.
        let attach_off = self.prefix_attach_off[b];
        let started = (|| {
            self.begin_slot(b, total)?;
            self.prefix_attach_off[b] = attach_off;
            if let Some(t) = host_t {
                marks[0] = t.elapsed().as_nanos() as u64;
            }
            let frontier = self.attach_prompt_keyed(b, prompt, staged)?;
            if let Some(t) = host_t {
                marks[1] = t.elapsed().as_nanos() as u64;
            }
            if let Some(v) = self.vmm.as_ref().filter(|v| v.prefix_kv().is_some()) {
                // Wider decode rungs write idle rows too. Reserve those before
                // one request can consume their remaining physical pages.
                for slot in 0..self.batch {
                    v.ensure_rows(slot, 1)?;
                }
                if let Some(t) = host_t {
                    marks[2] = t.elapsed().as_nanos() as u64;
                }
                let rows = self.admission_rows(total, prompt.len());
                v.ensure_rows(b, rows as u32)?;
            }
            Ok(frontier)
        })();
        if let Some(t) = host_t {
            let us = |ns: u64| ns as f64 / 1e3;
            let end = t.elapsed().as_nanos() as u64;
            eprintln!(
                "PACKLOG ADMIT slot={} begin_us={:.0} attach_us={:.0} ensure_all_us={:.0} ensure_rows_us={:.0}",
                b,
                us(marks[0]),
                us(marks[1].saturating_sub(marks[0])),
                us(marks[2].saturating_sub(marks[1])),
                us(end.saturating_sub(marks[2].max(marks[1])))
            );
        }
        match started {
            Ok(frontier) => {
                self.packed_admission[b] = PackedAdmission::Ready;
                Ok(Some(frontier))
            }
            Err(error) => {
                // A restore deferred inside a launch window may still be copying into this slot:
                // drain it (and release its hold) before the slot's mappings go.
                if self.deferred_attach.contains(&b) {
                    if let Err(drain) = self.flush_deferred_attach() {
                        return Err(drain);
                    }
                }
                // A failed admission may have queued restores into this slot before it failed.
                self.drain_before_unmap = true;
                self.retire_slot(b, false);
                let oom = matches!(error, RuntimeError::Oom(_)) || error.device_code() == Some(2);
                // Parked live rings hold device memory no request owns; when
                // releasing them freed memory, the request waits and retries even with no other
                // request live.
                let mut reclaimed = false;
                if oom {
                    let mut need = 0;
                    if let Some(rings) = self.vmm.as_mut().and_then(|v| v.rings.as_mut()) {
                        reclaimed = rings.release_parked();
                        need = rings.slot_max_commit();
                    }
                    // The cache grew into the memory a new slot commits: give it back (store
                    // chunks, then LRU boundaries) before the request waits for it.
                    if !reclaimed {
                        if let Some((_, kv)) = self.vmm_prefix() {
                            reclaimed = kv.reclaim_above_floor(need.max(kv.block_bytes()));
                        }
                    }
                }
                // Slot-granular KV waits even with no other request live: memory comes back
                // from other models (retired slots, evictions), not only from this one.
                let slot_kv = self.vmm.as_ref().is_some_and(|v| v.kv.is_none());
                if (self.vmm_prefix_enabled() || slot_kv)
                    && oom
                    && !error.is_fatal()
                    && (slot_kv
                        || reclaimed
                        || self.packed_admission.contains(&PackedAdmission::Ready))
                {
                    self.vmm.as_ref().unwrap().ensure_rows(b, 1)?;
                    self.kv_pressure_events += 1;
                    self.packed_admission[b] = PackedAdmission::Waiting(
                        self.kv_admission_epoch,
                        std::time::Instant::now(),
                    );
                    tracing::debug!(slot = b, total, "gpu: packed KV admission waiting");
                    Ok(None)
                } else {
                    Err(error)
                }
            }
        }
    }

    pub(super) fn upload_active_slots(&mut self, slots: impl Iterator<Item = usize>) -> Result<()> {
        let Some(state) = &self.recurrent else {
            return Ok(());
        };
        let mask: &mut [i32] = bytemuck::cast_slice_mut(self.stage.section_mut(3));
        mask.fill(0);
        for slot in slots {
            mask[slot] = 1;
        }
        // The pinned mask survives until the step sync or prompt H2D event.
        unsafe {
            self.be.memcpy_htod_async(
                self.devp[state.active].base,
                self.stage.section(3),
                &self.stream,
            )?;
        }
        Ok(())
    }

    pub(super) fn patch_nv_nsplit(&mut self, kvlen: u32) -> Result<()> {
        let kvlen = self.debug_nsplit_kvlen.unwrap_or(kvlen);
        if let Some(launch) = &self.gen_decode_launch {
            launch
                .max_kv
                .store(kvlen, std::sync::atomic::Ordering::Relaxed);
        }
        let Some(ns) = &mut self.nv_nsplit else {
            return Ok(());
        };
        let (baked, from) = (ns.baked, ns.cur);
        let want = crate::exec::kvrow::nv_dense_live_nsplit(baked, kvlen);
        if want == from {
            return Ok(());
        }
        let sz = std::mem::size_of::<DevInst64>();
        for prog in &mut ns.progs {
            match &mut prog.image {
                Some(image) => {
                    for site in &prog.sites {
                        let off = site.inst_idx as usize - prog.lo;
                        if site.is_merge {
                            image[off].i[2] = want;
                        } else {
                            image[off].i[5] = want;
                        }
                    }
                    unsafe {
                        let bytes = std::slice::from_raw_parts(
                            image.as_ptr() as *const u8,
                            image.len() * sz,
                        );
                        self.be.memcpy_htod_async(
                            prog.d_inst + (prog.lo * sz) as u64,
                            bytes,
                            &self.stream,
                        )?;
                    }
                }
                None => {
                    for site in &prog.sites {
                        let idx = site.inst_idx as usize;
                        if site.is_merge {
                            self.h_inst[idx].i[2] = want;
                        } else {
                            self.h_inst[idx].i[5] = want;
                        }
                    }
                    unsafe {
                        let slice = &self.h_inst[prog.lo..=prog._hi];
                        let bytes = std::slice::from_raw_parts(
                            slice.as_ptr() as *const u8,
                            slice.len() * sz,
                        );
                        self.be.memcpy_htod_async(
                            prog.d_inst + (prog.lo * sz) as u64,
                            bytes,
                            &self.stream,
                        )?;
                    }
                }
            }
        }
        tracing::info!(
            baked,
            from,
            to = want,
            kvlen,
            "NV dense split count re-pointed at the live kv_len"
        );
        ns.cur = want;
        Ok(())
    }

    /// One batched decode step: feed `(slot, token)` for every live slot,
    /// advance each fed slot's KV cache by one row, and write the
    /// device-argmax next token per feed (same order) into `toks` — cleared
    /// first; caller-provided so the per-token hot path allocates nothing.
    /// Port of the harness `run_step` (kv-row patch + ids/pos/kvlen + counter
    /// zero + cooperative launch + `in.ids` readback), generalized to B rows:
    /// every row `b` carries its own `pos[b]`/`kvlen[b]`; rows not fed this
    /// step get `kvlen = 1` and their own `pos[b]` (the row a garbage KV
    /// write lands in is exactly the row the slot's next real step
    /// overwrites, so idle rows never corrupt a live sequence).
    ///
    /// Submission is asynchronous on the engine stream: patch, uploads,
    /// counter re-arm, launch, and the token D2H are enqueued back-to-back
    /// and retired by ONE `cuStreamSynchronize` — no `cuCtxSynchronize`.
    pub fn step_slots(&mut self, feeds: &[(usize, u32)], toks: &mut Vec<u32>) -> Result<()> {
        self.step_slots_sampled(feeds, None, toks)
    }

    /// [`Self::step_slots`] with optional per-slot device sampling (plan
    /// stage 4). `specs`, if given, is indexed by slot (len == batch); a row
    /// with `temp > 0` is sampled on-device (the `plow_sample` kernel launches
    /// after the decode kernel and overwrites `in.ids[b]` with the sampled
    /// token, so `toks[b]` is the final token — no vocab-row D2H). `temp <= 0`
    /// rows keep the greedy `ARGMAX_FIN` token. `None`, an all-greedy `specs`,
    /// or no loaded sampler → the greedy path, byte-identical to before.
    pub fn step_slots_sampled(
        &mut self,
        feeds: &[(usize, u32)],
        specs: Option<&[DevSample]>,
        toks: &mut Vec<u32>,
    ) -> Result<()> {
        let r = self.step_slots_sampled_unchecked(feeds, specs, toks, true);
        self.note_step_result(r.is_err());
        r
    }

    /// One decode step whose tokens nobody reads: every fed row's token comes from the depth
    /// stage launched next on the same stream ([`Self::fish_depth_step`]), whose synchronize is
    /// the tick's only one. `toks` gets a 0 per feed. Callers must run that depth step (or
    /// [`Self::sync_stream`]) before the next host write to the step's pinned staging.
    pub fn step_slots_unread(&mut self, feeds: &[(usize, u32)], toks: &mut Vec<u32>) -> Result<()> {
        let r = self.step_slots_sampled_unchecked(feeds, None, toks, false);
        self.note_step_result(r.is_err());
        r
    }

    /// Wait for the engine stream (after [`Self::step_slots_unread`] when no depth step follows).
    pub fn sync_stream(&mut self) -> Result<()> {
        self.be.stream_synchronize(&self.stream)
    }

    pub fn record_stream_event(&self, event: &CudaEvent) -> Result<()> {
        self.be.event_record(event, &self.stream)
    }

    pub(crate) fn quarantine_unretired(&self, error: &RuntimeError) -> RuntimeError {
        self.quarantine_depth_source();
        self.be.quarantine_unretired(error)
    }

    pub(super) fn step_slots_sampled_unchecked(
        &mut self,
        feeds: &[(usize, u32)],
        specs: Option<&[DevSample]>,
        toks: &mut Vec<u32>,
        readback: bool,
    ) -> Result<()> {
        toks.clear();
        if feeds.is_empty() {
            return Ok(());
        }
        let bsz = self.batch;
        for &(b, _) in feeds {
            if b >= bsz {
                return Err(RuntimeError::Rejected(format!(
                    "slot {b} out of range (engine batch {bsz})"
                )));
            }
            if self.pos[b] as usize >= self.max_ctx {
                return Err(RuntimeError::Rejected(format!(
                    "context exhausted at {} (compiled max {})",
                    self.pos[b], self.max_ctx
                )));
            }
        }

        // Counter-free Hopper PDL dense talker decode: compacts active feeds into `[0..M)`
        // (never touching idle slots' KV cache), skips dead `lm_head`/`argmax` on unread steps,
        // and scatters final normalized hidden states directly to `act.hn[slot]`.
        if !readback
            && specs.is_none()
            && self.ple.is_none()
            && self.recurrent.is_none()
            && self.spec.is_none()
            && !self.fish_needs_backbone_logits()
            && self
                .talker_pdl
                .as_ref()
                .is_some_and(|t| t.supports(feeds.len()))
        {
            if let Some(v) = &mut self.vmm {
                for &(b, _) in feeds {
                    if let Some(rings) = &mut v.rings {
                        rings.ensure_slot(b)?;
                    }
                    v.ensure_rows(b, self.pos[b] + 1)?;
                }
            }
            if let Some(t) = self.talker_pdl.as_mut() {
                let bucket = match t.launch(&self.stream, feeds, &self.pos) {
                    Ok(bucket) => bucket,
                    Err(e) => {
                        if let Err(sync_err) = self.be.stream_synchronize(&self.stream) {
                            t.quarantine();
                            return Err(sync_err);
                        }
                        return Err(e);
                    }
                };
                self.buckets.record(
                    crate::obs::bucket::Family::Decode,
                    feeds.len(),
                    bucket as usize,
                    None,
                );
            }
            toks.resize(feeds.len(), 0);
            for &(b, tok) in feeds {
                self.pos[b] += 1;
                if self.vmm_prefix_enabled() {
                    self.seq_tokens[b].push(tok);
                }
            }
            if let Some(v) = &self.vmm {
                for &(b, _) in feeds {
                    v.advise(b, self.pos[b]);
                }
            }
            return Ok(());
        }

        let rung = self.select_decode(feeds.iter().map(|&(slot, _)| slot))?;
        let launch_rows = self.selected_decode(rung).map_or(bsz, |r| r.rows);

        // VMM backstop: every row this launch writes (fed rows at pos, idle
        // rows' garbage write at their own pos) must be mapped. The
        // pre-mapper keeps this a lock-free frontier check in steady state.
        if let Some(v) = &mut self.vmm {
            if let Some(rings) = &mut v.rings {
                rings.ensure_prefix(launch_rows)?;
            }
            for b in 0..launch_rows {
                let need = self.pos[b] + 1;
                v.ensure_rows(b, need)?;
            }
        }

        let timed = self.timing.is_some();
        let now = || std::time::Instant::now();
        let t_enter = timed.then(now);
        if let Some(t) = &self.timing {
            self.be.event_record(&t.ev[0], &self.stream)?;
        }

        let max_kvlen = feeds
            .iter()
            .map(|&(b, _)| self.pos[b] + 1)
            .max()
            .unwrap_or(1);
        self.patch_nv_nsplit(max_kvlen)?;

        // B == 1 program: the KV write row is the host-patched `i[3]` (the
        // legacy single-ring formula). B > 1 programs ignore `i[3]` — the
        // kernel derives each row from `pos[b]` (`n_batch_kv > 1`).
        if bsz == 1 && !self.kvrow.is_empty() {
            let pos = self.pos[feeds[0].0];
            for &ix in &self.kvrow {
                self.h_inst[ix as usize].i[3] = pos;
            }
            let lo = self.kvrow_lo;
            let n = self.kvrow_hi - lo + 1;
            let sz = std::mem::size_of::<DevInst64>();
            // SAFETY: DevInst64 is a #[repr(C)] POD mirror; range within
            // h_inst, which lives on `self` past the stream synchronize.
            unsafe {
                let bytes =
                    std::slice::from_raw_parts(self.h_inst[lo..].as_ptr() as *const u8, n * sz);
                self.be.memcpy_htod_async(
                    self.d_inst.base + (lo * sz) as u64,
                    bytes,
                    &self.stream,
                )?;
            }
        }

        // Pinned staging (sized once at load) — no per-step allocation, and
        // the copies below are truly asynchronous.
        {
            let (ids, pos, kvlen) = self.stage.parts_mut();
            for b in 0..bsz {
                ids[b] = 0;
                kvlen[b] = 1;
                pos[b] = self.pos[b] as i32;
            }
            for &(b, token) in feeds {
                ids[b] = token as i32;
                kvlen[b] = self.pos[b] as i32 + 1;
            }
        }
        // SAFETY: the pinned slab lives on `self` past the stream synchronize;
        // each section matches its [B]-sized i32 tensor.
        unsafe {
            self.be.memcpy_htod_async(
                self.devp[self.t_ids].base,
                self.stage.section(0),
                &self.stream,
            )?;
            self.be.memcpy_htod_async(
                self.devp[self.t_pos].base,
                self.stage.section(1),
                &self.stream,
            )?;
            self.be.memcpy_htod_async(
                self.devp[self.t_kvlen].base,
                self.stage.section(2),
                &self.stream,
            )?;
        }
        self.upload_active_slots(feeds.iter().map(|&(slot, _)| slot))?;
        if let (Some(ple), Some(t_ple)) = (self.ple.as_mut(), self.t_ple_emb) {
            let ed = ple.table.embed_dim;
            let ple_rows = launch_rows.max(feeds.iter().map(|&(b, _)| b + 1).max().unwrap_or(0));
            if self.ple_buf.len() < ple_rows * ed {
                self.ple_buf.resize(ple_rows * ed, 0);
            }
            for &(b, token) in feeds {
                ple.gather_slot_token(b, token, &mut self.ple_buf[b * ed..(b + 1) * ed]);
            }
            // SAFETY: self.ple_buf lives on self past the stream synchronize.
            unsafe {
                self.be.memcpy_htod_async(
                    self.devp[t_ple].base,
                    bytemuck::cast_slice(&self.ple_buf[..ple_rows * ed]),
                    &self.stream,
                )?;
            }
        }
        // Counters and the GQ cursor have the same lifecycle (one launch
        // consumes them) and share one allocation — one fill re-arms both.
        self.reset_selected_decode_counters(rung)?;
        if let Some(t) = &self.timing {
            self.be.event_record(&t.ev[1], &self.stream)?;
        }

        if crate::config::RuntimeConfig::get().nv.pf_trace_log {
            let mapped: Vec<u32> = feeds
                .iter()
                .map(|&(b, _)| {
                    self.vmm
                        .as_ref()
                        .and_then(|v| v.kv.as_ref())
                        .map_or(u32::MAX, |kv| kv.mapped_rows(b))
                })
                .collect();
            let pos: Vec<u32> = feeds.iter().map(|&(b, _)| self.pos[b]).collect();
            tracing::info!(
                target: "pf_trace",
                ?feeds,
                ?pos,
                ?mapped,
                launch_rows,
                rung = ?rung,
                "decode step"
            );
        }
        self.launch_selected_decode(rung).map_err(|e| {
            let pos: Vec<u32> = feeds.iter().map(|&(b, _)| self.pos[b]).collect();
            tracing::warn!(launch_rows, ?feeds, ?pos, error = %e, "decode launch failed");
            e
        })?;
        self.spec_hidden_save_plain(feeds, 1)?;
        if let Some(t) = &self.timing {
            self.be.event_record(&t.ev[2], &self.stream)?;
        }

        // Device sampling (plan stage 4): if any fed row wants stochastic
        // sampling and the sampler is loaded, launch `plow_sample` on the
        // stream after the decode kernel. It reads act.logits (written by the
        // decode program; PLOW_FUSE_ARGMAX must be off, the default) and
        // OVERWRITES in.ids[b] for temp>0 rows; greedy rows keep the
        // ARGMAX_FIN token (the sampler's temp<=0 branch reproduces it).
        let want_sample =
            specs.is_some_and(|s| self.sampler.is_some() && s.iter().any(|x| x.temp > 0.0));
        if want_sample {
            let specs = specs.expect("checked");
            debug_assert_eq!(specs.len(), bsz, "specs must be batch-wide");
            // Fill the pinned param slab [temp|topk|topp|minp|rng], each B.
            let smp = self.sampler.as_mut().expect("checked");
            {
                let raw = smp.params.as_mut_slice();
                let (s_temp, r) = raw.split_at_mut(bsz * 4);
                let (s_topk, r) = r.split_at_mut(bsz * 4);
                let (s_topp, r) = r.split_at_mut(bsz * 4);
                let (s_minp, s_rng) = r.split_at_mut(bsz * 4);
                let temp: &mut [f32] = bytemuck::cast_slice_mut(s_temp);
                let topk: &mut [i32] = bytemuck::cast_slice_mut(s_topk);
                let topp: &mut [f32] = bytemuck::cast_slice_mut(s_topp);
                let minp: &mut [f32] = bytemuck::cast_slice_mut(s_minp);
                let rng: &mut [f32] = bytemuck::cast_slice_mut(s_rng);
                for b in 0..bsz {
                    temp[b] = specs[b].temp;
                    topk[b] = specs[b].top_k;
                    topp[b] = specs[b].top_p;
                    minp[b] = specs[b].min_p;
                    rng[b] = specs[b].rng01;
                }
            }
            let (sf, sdp, ses, sthreads) =
                (smp.f, smp.d_params.base, smp.d_escratch.base, smp.threads);
            // SAFETY: pinned slab lives on self past the synchronize.
            unsafe {
                self.be.memcpy_htod_async(
                    sdp,
                    &smp.params.as_slice()[..5 * bsz * 4],
                    &self.stream,
                )?;
            }
            let penalized = self.stage_penalty(specs, |b| b as u32)?;
            if penalized {
                self.launch_penalty(false, bsz)?;
            }
            let dp = |k: u64| sdp + k * (bsz * 4) as u64;
            let mut a_logits = self.devp[self.t_logits].base;
            let mut a_ids = self.devp[self.t_ids].base;
            let (mut a_temp, mut a_topk, mut a_topp) = (dp(0), dp(1), dp(2));
            let (mut a_minp, mut a_rng, mut a_es) = (dp(3), dp(4), ses);
            let (mut a_v, mut a_b) = (self.vocab as u32, bsz as u32);
            let mut a = [
                &mut a_logits as *mut u64 as *mut std::ffi::c_void,
                &mut a_ids as *mut u64 as *mut std::ffi::c_void,
                &mut a_temp as *mut u64 as *mut std::ffi::c_void,
                &mut a_topk as *mut u64 as *mut std::ffi::c_void,
                &mut a_topp as *mut u64 as *mut std::ffi::c_void,
                &mut a_minp as *mut u64 as *mut std::ffi::c_void,
                &mut a_rng as *mut u64 as *mut std::ffi::c_void,
                &mut a_es as *mut u64 as *mut std::ffi::c_void,
                &mut a_v as *mut u32 as *mut std::ffi::c_void,
                &mut a_b as *mut u32 as *mut std::ffi::c_void,
            ];
            self.be
                .launch_kernel(sf, bsz as u32, sthreads, 0, &mut a, Some(&self.stream))?;
            if penalized {
                self.launch_penalty(true, bsz)?;
            }
        }

        // Token readback: `in.ids` (rewritten by `ARGMAX_FIN`, or by the
        // device sampler above) round-trips through the pinned ids section.
        // SAFETY: as the uploads — the slab outlives the synchronize.
        if readback {
            unsafe {
                let base = self.devp[self.t_ids].base;
                self.be
                    .memcpy_dtoh_async(self.stage.section_mut(0), base, &self.stream)?;
            }
        }
        if let Some(t) = &self.timing {
            self.be.event_record(&t.ev[3], &self.stream)?;
        }
        let t_submit = timed.then(now);
        if !readback {
            toks.resize(feeds.len(), 0);
            for &(b, tok) in feeds {
                self.pos[b] += 1;
                if self.vmm_prefix_enabled() {
                    self.seq_tokens[b].push(tok);
                }
            }
            if let Some(v) = &self.vmm {
                for &(b, _) in feeds {
                    v.advise(b, self.pos[b]);
                }
            }
            return Ok(());
        }

        // The step's single sync point (the whole queue retires in order).
        // A failure here is where an async kernel trap surfaces — capture the
        // launch shape at the site before propagating.
        if let Err(e) = self.be.stream_synchronize(&self.stream) {
            tracing::warn!(
                error = %e,
                error_code = ?e.device_code(),
                fatal = e.is_fatal(),
                fed = feeds.len(),
                batch = bsz,
                launch_rows,
                grid = self.grid,
                block = BLOCK,
                smem = self.smem,
                "decode step: stream sync failed"
            );
            return Err(e);
        }
        let t_sync = timed.then(now);

        toks.reserve(feeds.len());
        for &(b, tok) in feeds {
            toks.push(self.stage.token(b));
            self.pos[b] += 1;
            if self.vmm_prefix_enabled() {
                self.seq_tokens[b].push(tok);
            }
        }
        // VMM: hint the pre-mapper so the next block is mapped before the
        // frontier reaches it (map-during-decode is safe — probe [5]).
        if let Some(v) = &self.vmm {
            for &(b, _) in feeds {
                v.advise(b, self.pos[b]);
            }
        }

        if let Some(t) = self.timing.as_mut() {
            let (e, s0, s1) = (
                t_enter.expect("timed"),
                t_submit.expect("timed"),
                t_sync.expect("timed"),
            );
            t.upload_ms += self.be.event_elapsed_ms(&t.ev[0], &t.ev[1])? as f64;
            t.kernel_ms += self.be.event_elapsed_ms(&t.ev[1], &t.ev[2])? as f64;
            t.download_ms += self.be.event_elapsed_ms(&t.ev[2], &t.ev[3])? as f64;
            if let Some(prev) = t.last_end {
                t.gap_ns += (e - prev).as_nanos() as u64;
            }
            t.submit_ns += (s0 - e).as_nanos() as u64;
            t.sync_ns += (s1 - s0).as_nanos() as u64;
            t.last_end = Some(std::time::Instant::now());
            t.steps += 1;
            t.log_every(128);
        }
        Ok(())
    }

    /// Decode-loop prompt consumption: one T=1 launch per token, D2H + stream
    /// sync only after the last. Token-identical to calling [`Self::step_slots`]
    /// once per id. This is the TTFT fallback when no compatible prefill
    /// object is available. Pinned staging is reused; an H2D-complete event
    /// (not a kernel wait) gates overwrite so kernels stay overlapped.
    pub fn consume_prompt(
        &mut self,
        slot: usize,
        tokens: &[u32],
        toks: &mut Vec<u32>,
    ) -> Result<u32> {
        toks.clear();
        if tokens.is_empty() {
            return Err(RuntimeError::Rejected("empty prompt".into()));
        }
        let bsz = self.batch;
        if slot >= bsz {
            return Err(RuntimeError::Rejected(format!(
                "slot {slot} out of range (engine batch {bsz})"
            )));
        }
        if self.pos[slot] as usize + tokens.len() > self.max_ctx {
            return Err(RuntimeError::Rejected(format!(
                "context exhausted at {} (compiled max {})",
                self.pos[slot], self.max_ctx
            )));
        }
        // Map the whole prompt span once. Per-token `step_slots` only needs
        // `pos+1`; a cold walk of L tokens would otherwise ensure L times.
        if self.vmm.is_some() {
            let launch_rows = self
                .decode_rung(slot)
                .map_or(bsz, |ix| self.decode_rungs[ix].rows);
            let v = self.vmm.as_mut().expect("checked");
            if let Some(rings) = &mut v.rings {
                rings.ensure_prefix(launch_rows)?;
            }
            let need = self.pos[slot] + tokens.len() as u32;
            v.ensure_rows(slot, need)?;
            for b in 0..launch_rows {
                if b == slot {
                    continue;
                }
                let n = self.pos[b] + 1;
                v.ensure_rows(b, n)?;
            }
        }

        let last = tokens.len() - 1;
        for (i, &token) in tokens.iter().enumerate() {
            if i > 0 {
                self.be.event_synchronize(&self.h2d_ev)?;
            }
            self.enqueue_prompt_token(slot, token)?;
            if i == last {
                self.retire_prompt_token(slot, token, toks)?;
            } else {
                self.pos[slot] += 1;
                if self.vmm_prefix_enabled() {
                    self.seq_tokens[slot].push(token);
                }
                if let Some(v) = &self.vmm {
                    v.advise(slot, self.pos[slot]);
                }
            }
        }
        Ok(toks[0])
    }

    /// Patch + H2D + memset + cooperative launch for one prompt token.
    /// Records `h2d_ev` after the copies so the next fill may reuse `stage`
    /// without waiting on the interpreter.
    pub(super) fn enqueue_prompt_token(&mut self, slot: usize, token: u32) -> Result<()> {
        let bsz = self.batch;
        let rung = self.select_decode(std::iter::once(slot))?;
        let kvlen = self.pos[slot] + 1;
        self.patch_nv_nsplit(kvlen)?;
        if bsz == 1 && !self.kvrow.is_empty() {
            let pos = self.pos[slot];
            for &ix in &self.kvrow {
                self.h_inst[ix as usize].i[3] = pos;
            }
            let lo = self.kvrow_lo;
            let n = self.kvrow_hi - lo + 1;
            let sz = std::mem::size_of::<DevInst64>();
            // SAFETY: DevInst64 is a #[repr(C)] POD mirror; range within
            // h_inst, which lives on `self` past the stream synchronize.
            unsafe {
                let bytes =
                    std::slice::from_raw_parts(self.h_inst[lo..].as_ptr() as *const u8, n * sz);
                self.be.memcpy_htod_async(
                    self.d_inst.base + (lo * sz) as u64,
                    bytes,
                    &self.stream,
                )?;
            }
        }
        {
            let (ids, pos, kvlen) = self.stage.parts_mut();
            for b in 0..bsz {
                ids[b] = 0;
                kvlen[b] = 1;
                pos[b] = self.pos[b] as i32;
            }
            ids[slot] = token as i32;
            kvlen[slot] = self.pos[slot] as i32 + 1;
        }
        // SAFETY: the pinned slab lives on `self` past the stream synchronize;
        // each section matches its [B]-sized i32 tensor.
        unsafe {
            self.be.memcpy_htod_async(
                self.devp[self.t_ids].base,
                self.stage.section(0),
                &self.stream,
            )?;
            self.be.memcpy_htod_async(
                self.devp[self.t_pos].base,
                self.stage.section(1),
                &self.stream,
            )?;
            self.be.memcpy_htod_async(
                self.devp[self.t_kvlen].base,
                self.stage.section(2),
                &self.stream,
            )?;
        }
        self.upload_active_slots(std::iter::once(slot))?;
        if let (Some(ple), Some(t_ple)) = (self.ple.as_mut(), self.t_ple_emb) {
            let ed = ple.table.embed_dim;
            self.ple_buf.clear();
            self.ple_buf.resize(bsz * ed, 0);
            ple.gather_slot_token(slot, token, &mut self.ple_buf[slot * ed..(slot + 1) * ed]);
            // SAFETY: self.ple_buf lives on self past the stream synchronize.
            unsafe {
                self.be.memcpy_htod_async(
                    self.devp[t_ple].base,
                    bytemuck::cast_slice(&self.ple_buf),
                    &self.stream,
                )?;
            }
        }
        self.be.event_record(&self.h2d_ev, &self.stream)?;
        self.reset_selected_decode_counters(rung)?;
        self.launch_selected_decode(rung)?;
        Ok(())
    }

    pub(super) fn decode_rung(&self, highest_slot: usize) -> Option<usize> {
        decode_rung_index(self.decode_rungs.iter().map(|r| r.rows), highest_slot)
    }

    pub(super) fn select_decode(
        &mut self,
        slots: impl Iterator<Item = usize> + Clone,
    ) -> Result<DecodeSelection> {
        let highest = slots
            .clone()
            .max()
            .ok_or_else(|| RuntimeError::Rejected("empty decode selection".into()))?;
        self.decode_extent = highest + 1;
        let band = self
            .decode_contexts
            .as_ref()
            .map(|contexts| contexts.select(&self.pos, slots))
            .transpose()?
            .flatten();
        let highest = highest.max(self.debug_min_rows.saturating_sub(1));
        Ok(decode_selection(self.decode_rung(highest), band))
    }

    pub(super) fn selected_decode(&self, selection: DecodeSelection) -> Option<&DecodeRung> {
        match selection {
            DecodeSelection::Base(index) => index.map(|i| &self.decode_rungs[i]),
            DecodeSelection::Context(index) => Some(
                self.decode_contexts
                    .as_ref()
                    .expect("selected loaded context")
                    .rung(index),
            ),
        }
    }

    pub(super) fn reset_selected_decode_counters(&self, selection: DecodeSelection) -> Result<()> {
        if let Some(r) = self.selected_decode(selection) {
            if !r.needs_counters() {
                return Ok(());
            }
            self.be
                .memset_d8_async(r.counters.base, 0, r.counter_bytes, &self.stream)
        } else {
            self.reset_decode_counters()
        }
    }

    /// A plain decode launch: reads the identity row map and ends any pending verify.
    pub(super) fn launch_selected_decode(&mut self, selection: DecodeSelection) -> Result<()> {
        if let Some(s) = &mut self.spec {
            s.end_pending()?;
        }
        if self.rank_bind.as_ref().is_some_and(|r| r.tp > 1) {
            let sel = match selection {
                DecodeSelection::Base(r) => r.map_or(0, |r| r as u64 + 1),
                DecodeSelection::Context(i) => (1 << 32) | i as u64,
            };
            let mut plan = vec![1, sel];
            plan.extend(self.pos.iter().map(|&p| u64::from(p)));
            self.rank_arm(&plan)?;
        }
        self.launch_decode_program(selection)?;
        let cap = if self.decode_rungs.is_empty() {
            self.batch
        } else {
            self.decode_rungs
                .iter()
                .map(|r| r.rows)
                .filter(|&w| w >= self.decode_extent)
                .min()
                .unwrap_or(self.batch)
        };
        self.buckets.record(
            crate::obs::bucket::Family::Decode,
            self.decode_extent,
            cap,
            None,
        );
        Ok(())
    }

    /// Start a tensor-parallel launch unit: the previous unit has retired (stream drained),
    /// then every rank of the subgroup zeroes its gates and agrees on `plan`.
    pub(super) fn rank_arm(&mut self, plan: &[u64]) -> Result<()> {
        let t0 = std::time::Instant::now();
        if let Some(r) = self.rank_bind.as_ref().filter(|r| r.is_p2p()) {
            self.be
                .stream_synchronize(&self.stream)
                .inspect_err(|_| r.failed_drain())?;
            // Peer flags remain readable until every rank's previous launch has retired.
            r.group().barrier(std::time::Duration::from_secs(600))?;
        }
        if let Some(r) = &self.rank_bind {
            r.reset(&self.stream)?;
        }
        self.be.stream_synchronize(&self.stream).inspect_err(|_| {
            if let Some(r) = &self.rank_bind {
                r.failed_drain();
            }
        })?;
        let t1 = std::time::Instant::now();
        let r = match self.rank_bind.as_mut() {
            Some(r) => r.arm(plan),
            None => Ok(()),
        };
        tracing::trace!(
            kind = plan.first().copied().unwrap_or(0),
            drain_us = (t1 - t0).as_micros() as u64,
            barrier_us = t1.elapsed().as_micros() as u64,
            "rank arm"
        );
        r
    }

    /// Fail the last launch unit if one of its collectives bailed. Drains the stream first.
    pub fn rank_audit(&self) -> Result<()> {
        match self.rank_bind.as_ref().filter(|r| r.tp > 1) {
            Some(r) => {
                self.be
                    .stream_synchronize(&self.stream)
                    .inspect_err(|_| r.failed_drain())?;
                r.audit()
            }
            None => Ok(()),
        }
    }

    /// This engine's rank binding, when it is one rank of a process group.
    pub fn rank_bind(&self) -> Option<&rank::RankBind> {
        self.rank_bind.as_ref()
    }

    pub(super) fn launch_decode_program(&mut self, selection: DecodeSelection) -> Result<()> {
        if let Some(r) = self.selected_decode(selection) {
            if let Some(library) = &r.library {
                if self.span_launch {
                    return library.launch_row_slot(&self.stream);
                }
                return library.launch(&self.stream);
            }
            let mut arg = r.kernarg;
            let mut params = [&mut arg as *mut DevProgram as *mut std::ffi::c_void];
            if self.span_launch && r.object.is_some() {
                return Err(RuntimeError::Rejected(
                    "speculative launch on a sibling decode object".into(),
                ));
            }
            let twin = match (&self.row_slot_twin, self.span_launch) {
                (Some((full, narrow)), true) => Some(if r.group_arena { full } else { narrow }),
                _ => None,
            };
            let object = twin.map(|o| &**o).or(r.object.as_deref());
            self.be.launch_cooperative(
                object.map_or(self.f, |o| o.function),
                object.map_or(self.grid, |o| o.grid),
                object.map_or(BLOCK, |o| o.block),
                object.map_or(
                    if r.group_arena {
                        self.smem
                    } else {
                        self.smem_narrow
                    },
                    |o| o.smem,
                ),
                &mut params,
                Some(&self.stream),
            )
        } else if self.span_launch {
            Err(RuntimeError::Rejected(
                "speculative launch on the widest rung".into(),
            ))
        } else {
            self.launch_decode()
        }
    }

    /// The widest verify launch a speculative tick may use: interpreter-only rungs and
    /// library-routed rungs that carry a row-slot graph (such as `MOE_DECODE_CUBLASLT`).
    /// Other library routes (projection/light attention) and sibling objects run on the
    /// identity map only.
    pub fn spec_max_rows(&self) -> usize {
        decode_rung::spec_max_rows_from(self.decode_rungs.iter().map(|r| {
            (
                r.rows,
                r.object.is_none() && r.library.as_ref().is_none_or(|l| l.has_row_slot()),
            )
        }))
    }

    pub(super) fn widest_decode_needs_counters(&self) -> bool {
        self.cublaslt_decode.is_empty() || self.cublaslt_decode.iter().any(Option::is_none)
    }

    pub(super) fn reset_decode_counters(&self) -> Result<()> {
        if !self.widest_decode_needs_counters() {
            return Ok(());
        }
        let bytes = self.ctr_bytes.max(4) + self.cursor_bytes;
        self.be
            .memset_d8_async(self.d_ctr.base, 0, bytes, &self.stream)
    }

    pub(super) fn retire_prompt_token(
        &mut self,
        slot: usize,
        token: u32,
        toks: &mut Vec<u32>,
    ) -> Result<()> {
        // SAFETY: as the uploads — the slab outlives the synchronize.
        unsafe {
            let base = self.devp[self.t_ids].base;
            self.be
                .memcpy_dtoh_async(self.stage.section_mut(0), base, &self.stream)?;
        }
        if let Err(e) = self.be.stream_synchronize(&self.stream) {
            tracing::warn!(
                error = %e,
                error_code = ?e.device_code(),
                fatal = e.is_fatal(),
                slot,
                grid = self.grid,
                block = BLOCK,
                smem = self.smem,
                "consume_prompt: stream sync failed"
            );
            return Err(e);
        }
        toks.clear();
        toks.push(self.stage.token(slot));
        self.pos[slot] += 1;
        if self.vmm_prefix_enabled() {
            self.seq_tokens[slot].push(token);
        }
        if let Some(v) = &self.vmm {
            v.advise(slot, self.pos[slot]);
        }
        Ok(())
    }

    /// Bounded device multi-step decode (plan stage 5; `PLOW_MULTISTEP=K`).
    /// Greedy here; [`Self::multi_step_sampled_at_most`] adds device sampling.
    /// Runs a K-token quantum for every fed row with ONE host
    /// sync: the host uploads ids/pos/kvlen ONCE, then enqueues
    /// `[memset → decode → advance] × K` on the stream — the `plow_advance`
    /// kernel advances each row's device-owned pos/kvlen and appends its token
    /// to the ring between launches, so no per-token host round trip happens.
    /// `out` is filled row-major (`feeds.len() × K`, fed row r → `out[r*K..]`)
    /// and the executed `K` is returned, capped by remaining context.
    /// Token-identical to K [`Self::step_slots`] calls.
    pub fn multi_step(&mut self, feeds: &[(usize, u32)], out: &mut Vec<u32>) -> Result<usize> {
        self.multi_step_at_most(feeds, usize::MAX, out)
    }

    /// Cap a quantum by the caller's remaining output budget and live context.
    pub fn multi_step_at_most(
        &mut self,
        feeds: &[(usize, u32)],
        requested: usize,
        out: &mut Vec<u32>,
    ) -> Result<usize> {
        self.multi_step_sampled_at_most(feeds, requested, None, None, out)
    }

    /// Whether a quantum can sample on the device (sampler loaded).
    pub fn multistep_sampling(&self) -> bool {
        self.sampler.is_some() && self.multistep.is_some()
    }

    /// [`Self::multi_step_at_most`] with device sampling: `sample = (specs, rng)` where `specs`
    /// is batch-wide ([`Self::step_slots_sampled`]'s contract; `rng01` ignored) and `rng(slot,
    /// k)` is the uniform for the row's k-th token of this quantum. `plow_sample` runs between
    /// each decode and `plow_advance`, so the sampled token is what advance appends and feeds.
    ///
    /// `cut`: polled after each step retires (the next one already queued, so the device never
    /// waits on it); `true` ends the quantum there. A CFG quantum is not cut.
    pub fn multi_step_sampled_at_most(
        &mut self,
        feeds: &[(usize, u32)],
        requested: usize,
        sample: Option<(&[DevSample], &dyn Fn(usize, usize) -> f32)>,
        cut: Option<&dyn Fn() -> bool>,
        out: &mut Vec<u32>,
    ) -> Result<usize> {
        let r = self.multi_step_sampled_at_most_unchecked(feeds, requested, sample, cut, out);
        self.note_step_result(r.is_err());
        r
    }

    pub(super) fn multi_step_sampled_at_most_unchecked(
        &mut self,
        feeds: &[(usize, u32)],
        requested: usize,
        sample: Option<(&[DevSample], &dyn Fn(usize, usize) -> f32)>,
        cut: Option<&dyn Fn() -> bool>,
        out: &mut Vec<u32>,
    ) -> Result<usize> {
        out.clear();
        let sample = sample.filter(|(specs, _)| specs.iter().any(|s| s.temp > 0.0));
        if sample.is_some() && self.sampler.is_none() {
            return Err(RuntimeError::Rejected(
                "sampled multi-step needs the device sampler".into(),
            ));
        }
        let Some(ms) = self.multistep.as_ref() else {
            return Err(RuntimeError::Rejected("multi-step not enabled".into()));
        };
        let f_adv = ms.f_advance;
        let k = crate::sched::multistep::decode_quantum(
            feeds.iter().map(|&(slot, _)| slot),
            &self.pos,
            self.max_ctx,
            requested,
            if sample.is_some() {
                ms.quantum.min(SAMPLE_RNG_STEPS)
            } else {
                ms.quantum
            },
        )
        .map_err(|error| RuntimeError::Rejected(error.to_string()))?;
        if k == 0 {
            return Ok(k);
        }
        let bsz = self.batch;
        let rung = self.select_decode(feeds.iter().map(|&(slot, _)| slot))?;
        let launch_rows = self.selected_decode(rung).map_or(bsz, |r| r.rows);
        // VMM: map every row this quantum will write. Fed rows need the full
        // quantum; idle rows in the selected rung need their one garbage row.
        if let Some(v) = &mut self.vmm {
            if let Some(rings) = &mut v.rings {
                rings.ensure_prefix(launch_rows)?;
            }
            let mut active_mask = [false; 256];
            if launch_rows <= active_mask.len() {
                for &(slot, _) in feeds {
                    if slot < launch_rows {
                        active_mask[slot] = true;
                    }
                }
                for b in 0..launch_rows {
                    let need = self.pos[b] + if active_mask[b] { k as u32 } else { 1 };
                    v.ensure_rows(b, need)?;
                }
            } else {
                for b in 0..launch_rows {
                    let active = feeds.iter().any(|&(slot, _)| slot == b);
                    let need = self.pos[b] + if active { k as u32 } else { 1 };
                    v.ensure_rows(b, need)?;
                }
            }
        }

        // Active-row flags (advance only touches fed rows; idle pos must not drift).
        {
            let fed: &mut [i32] = bytemuck::cast_slice_mut(self.mst_fed_host_mut());
            fed[..bsz].fill(0);
            for &(b, _) in feeds {
                fed[b] = 1;
            }
        }
        // Step-0 run state (subsequent steps advance device-side).
        {
            let (ids, pos, kvlen) = self.stage.parts_mut();
            for b in 0..bsz {
                ids[b] = 0;
                kvlen[b] = 1;
                pos[b] = self.pos[b] as i32;
            }
            for &(b, token) in feeds {
                ids[b] = token as i32;
                kvlen[b] = self.pos[b] as i32 + 1;
            }
        }
        // Uploads (once). fed + ids/pos/kvlen.
        let (ring_base, fed_base) = {
            let ms = self.multistep.as_ref().expect("checked");
            (ms.d_ring.base, ms.d_fed.base)
        };
        // SAFETY: pinned slabs live on self past the synchronize; sections match
        // their [B]-sized i32 tensors.
        unsafe {
            let ms = self.multistep.as_ref().expect("checked");
            self.be
                .memcpy_htod_async(fed_base, ms.fed_host.as_slice(), &self.stream)?;
            self.be.memcpy_htod_async(
                self.devp[self.t_ids].base,
                self.stage.section(0),
                &self.stream,
            )?;
            self.be.memcpy_htod_async(
                self.devp[self.t_pos].base,
                self.stage.section(1),
                &self.stream,
            )?;
            self.be.memcpy_htod_async(
                self.devp[self.t_kvlen].base,
                self.stage.section(2),
                &self.stream,
            )?;
        }

        // Sampled quantum: params and all K rows of uniforms go up once.
        let sampler_args = if let Some((specs, rng)) = sample {
            debug_assert_eq!(specs.len(), bsz, "specs must be batch-wide");
            let smp = self.sampler.as_mut().expect("checked");
            {
                let raw = smp.params.as_mut_slice();
                let (s_temp, r) = raw.split_at_mut(bsz * 4);
                let (s_topk, r) = r.split_at_mut(bsz * 4);
                let (s_topp, r) = r.split_at_mut(bsz * 4);
                let (s_minp, s_rng) = r.split_at_mut(bsz * 4);
                let temp: &mut [f32] = bytemuck::cast_slice_mut(s_temp);
                let topk: &mut [i32] = bytemuck::cast_slice_mut(s_topk);
                let topp: &mut [f32] = bytemuck::cast_slice_mut(s_topp);
                let minp: &mut [f32] = bytemuck::cast_slice_mut(s_minp);
                let rngs: &mut [f32] = bytemuck::cast_slice_mut(&mut s_rng[..k * bsz * 4]);
                for b in 0..bsz {
                    temp[b] = specs[b].temp;
                    topk[b] = specs[b].top_k;
                    topp[b] = specs[b].top_p;
                    minp[b] = specs[b].min_p;
                    for step in 0..k {
                        rngs[step * bsz + b] = if specs[b].temp > 0.0 {
                            rng(b, step)
                        } else {
                            0.0
                        };
                    }
                }
            }
            // SAFETY: pinned slab lives on self past the synchronize.
            unsafe {
                self.be.memcpy_htod_async(
                    smp.d_params.base,
                    &smp.params.as_slice()[..(4 + k) * bsz * 4],
                    &self.stream,
                )?;
            }
            Some((smp.f, smp.d_params.base, smp.d_escratch.base, smp.threads))
        } else {
            None
        };
        let penalized = match sample {
            Some((specs, _)) => self.stage_penalty(specs, |b| b as u32)?,
            None => false,
        };

        // Enqueue [memset → decode → (sample) → advance] × K on the stream — no sync.
        let advance_grid = (bsz as u32).div_ceil(256);
        let cut = cut.filter(|_| k > 1);
        let mut done = k;
        for step in 0..k {
            self.reset_selected_decode_counters(rung)?;
            self.launch_selected_decode(rung)?;
            if let Some((sf, sdp, ses, sthreads)) = sampler_args {
                if penalized {
                    self.launch_penalty(false, bsz)?;
                }
                let dp = |j: u64| sdp + j * (bsz * 4) as u64;
                let mut a_logits = self.devp[self.t_logits].base;
                let mut a_ids = self.devp[self.t_ids].base;
                let (mut a_temp, mut a_topk, mut a_topp, mut a_minp) = (dp(0), dp(1), dp(2), dp(3));
                let (mut a_rng, mut a_es) = (dp(4 + step as u64), ses);
                let (mut a_v, mut a_b) = (self.vocab as u32, bsz as u32);
                let mut a = [
                    &mut a_logits as *mut u64 as *mut std::ffi::c_void,
                    &mut a_ids as *mut u64 as *mut std::ffi::c_void,
                    &mut a_temp as *mut u64 as *mut std::ffi::c_void,
                    &mut a_topk as *mut u64 as *mut std::ffi::c_void,
                    &mut a_topp as *mut u64 as *mut std::ffi::c_void,
                    &mut a_minp as *mut u64 as *mut std::ffi::c_void,
                    &mut a_rng as *mut u64 as *mut std::ffi::c_void,
                    &mut a_es as *mut u64 as *mut std::ffi::c_void,
                    &mut a_v as *mut u32 as *mut std::ffi::c_void,
                    &mut a_b as *mut u32 as *mut std::ffi::c_void,
                ];
                self.be
                    .launch_kernel(sf, bsz as u32, sthreads, 0, &mut a, Some(&self.stream))?;
                if penalized {
                    self.launch_penalty(true, bsz)?;
                }
            }
            let mut a_ids = self.devp[self.t_ids].base;
            let mut a_pos = self.devp[self.t_pos].base;
            let mut a_kvl = self.devp[self.t_kvlen].base;
            let mut a_ring = ring_base;
            let mut a_fed = fed_base;
            let (mut a_step, mut a_k, mut a_b) = (step as u32, k as u32, bsz as u32);
            let mut a = [
                &mut a_ids as *mut u64 as *mut std::ffi::c_void,
                &mut a_pos as *mut u64 as *mut std::ffi::c_void,
                &mut a_kvl as *mut u64 as *mut std::ffi::c_void,
                &mut a_ring as *mut u64 as *mut std::ffi::c_void,
                &mut a_fed as *mut u64 as *mut std::ffi::c_void,
                &mut a_step as *mut u32 as *mut std::ffi::c_void,
                &mut a_k as *mut u32 as *mut std::ffi::c_void,
                &mut a_b as *mut u32 as *mut std::ffi::c_void,
            ];
            self.be
                .launch_kernel(f_adv, advance_grid, 256, 0, &mut a, Some(&self.stream))?;
            if let Some(cut) = cut {
                let ms = self.multistep.as_ref().expect("checked");
                self.be
                    .event_record(&ms.step_done[step % 2], &self.stream)?;
                if step >= 1 && step + 1 < k {
                    self.be.event_synchronize(&ms.step_done[(step - 1) % 2])?;
                    if cut() {
                        done = step + 1;
                        break;
                    }
                }
            }
        }
        let k_ring = k;
        let k = done;

        // One D2H of the whole ring, then the single sync.
        // SAFETY: ring_host lives on self past the synchronize.
        unsafe {
            let ms = self.multistep.as_mut().expect("checked");
            let ring_slice = ms.ring_host.as_mut_slice();
            self.be
                .memcpy_dtoh_async(ring_slice, ring_base, &self.stream)?;
        }
        if let Err(e) = self.be.stream_synchronize(&self.stream) {
            tracing::warn!(
                error = %e,
                error_code = ?e.device_code(),
                fatal = e.is_fatal(),
                fed = feeds.len(),
                quantum = k,
                grid = self.grid,
                block = BLOCK,
                smem = self.smem,
                "multi-step: stream sync failed"
            );
            return Err(e);
        }

        // Extract each fed row's K tokens (row-major) and advance host pos.
        {
            let ms = self.multistep.as_ref().expect("checked");
            let ring: &[i32] = bytemuck::cast_slice(ms.ring_host.as_slice());
            out.reserve(feeds.len() * k);
            for &(b, _) in feeds {
                for step in 0..k {
                    out.push(ring[b * k_ring + step] as u32);
                }
            }
        }
        for (ri, &(b, tok)) in feeds.iter().enumerate() {
            self.pos[b] += k as u32;
            // Rows written this quantum: the fed token, then the device's own
            // feed chain (the first k-1 produced tokens).
            if self.vmm_prefix_enabled() {
                self.seq_tokens[b].push(tok);
                self.seq_tokens[b].extend_from_slice(&out[ri * k..ri * k + (k - 1)]);
            }
            if let Some(v) = &self.vmm {
                v.advise(b, self.pos[b]);
            }
        }
        Ok(k)
    }

    /// Mutable pinned active-flag staging for [`Self::multi_step`].
    pub(super) fn mst_fed_host_mut(&mut self) -> &mut [u8] {
        self.multistep
            .as_mut()
            .expect("multi-step enabled")
            .fed_host
            .as_mut_slice()
    }

    /// Whether bounded device multi-step is enabled, and its quantum K.
    pub fn multistep_quantum(&self) -> Option<usize> {
        self.multistep
            .as_ref()
            .filter(|m| m.k_step)
            .map(|m| m.quantum)
    }

    /// Whether the lookahead decode pipeline (`PLOW_DECODE_PIPELINE`) serves decode.
    pub fn pipe_enabled(&self) -> bool {
        self.pipe.is_some() && self.timing.is_none()
    }

    /// Whether a pipelined decode step is still in flight.
    pub fn pipe_busy(&self) -> bool {
        self.pipe.as_ref().is_some_and(|p| !p.queue.is_empty())
    }

    /// Whether the in-flight step feeds exactly `feeds`' rows, the only shape
    /// [`Self::pipe_step`] continues without a drain. A mixed step is matched on its decode rows:
    /// a prompt it finished has a token nobody has read, so the mux cannot be feeding that slot.
    pub fn pipe_covers(&self, feeds: &[(usize, u32)]) -> bool {
        self.pipe
            .as_ref()
            .and_then(|p| p.queue.last())
            .is_some_and(|s| {
                let mut rows = s.rows.iter().filter(|r| r.carry);
                feeds
                    .iter()
                    .all(|&(b, _)| rows.next().is_some_and(|r| r.slot == b))
                    && rows.next().is_none()
            })
    }

    /// One pipelined decode tick: enqueue the next step, then wait for the one in flight.
    /// With nothing in flight the first step starts from the host's `feeds`; otherwise `feeds`
    /// must be the in-flight rows ([`Self::pipe_covers`]) and their tokens are already on the
    /// device. `lookahead` is false when a row has no token to produce past the completed step.
    /// `out` receives the completed step's `(slot, token)`.
    pub fn pipe_step(
        &mut self,
        feeds: &[(usize, u32)],
        lookahead: bool,
        out: &mut Vec<(usize, u32)>,
    ) -> Result<()> {
        let r = self.pipe_step_unchecked(feeds, lookahead, out);
        self.note_step_result(r.is_err());
        r
    }

    pub(super) fn pipe_step_unchecked(
        &mut self,
        feeds: &[(usize, u32)],
        lookahead: bool,
        out: &mut Vec<(usize, u32)>,
    ) -> Result<()> {
        out.clear();
        if feeds.is_empty() {
            return Ok(());
        }
        let mut fed: smallvec::SmallVec<[(usize, u32); 32]> = feeds.iter().copied().collect();
        if self.pipe_busy() && !self.pipe_covers(feeds) {
            if lookahead {
                // Dynamic slot transition: step N-1 is in flight.
                // Enqueue step N with PipeUpload::State: held slots stream from d_last on device,
                // newly arrived slots stage from host.
                self.pipe_enqueue(feeds, PipeUpload::State)?;
                // Now complete step N-1, leaving step N in flight.
                return self.pipe_complete(out);
            } else {
                // Lookahead disabled: drain the in-flight step first.
                self.pipe_drain(out)?;
                for (b, token) in fed.iter_mut() {
                    if let Some(&(_, fresh)) = out.iter().rev().find(|&&(slot, _)| slot == *b) {
                        *token = fresh;
                    }
                }
                let feeds: &[(usize, u32)] = &fed;
                self.pipe_enqueue(feeds, PipeUpload::All)?;
                return self.pipe_complete(out);
            }
        }
        let feeds: &[(usize, u32)] = &fed;
        if !self.pipe_busy() {
            self.pipe_enqueue(feeds, PipeUpload::All)?;
        }
        if lookahead {
            // After a mixed launch the device's positions are the packed rows', so the
            // continuation re-uploads them and takes only the tokens from the device.
            let after_mixed = self
                .pipe
                .as_ref()
                .and_then(|p| p.queue.last())
                .is_some_and(|s| s.compact);
            let upload = if after_mixed {
                PipeUpload::State
            } else {
                PipeUpload::None
            };
            self.pipe_enqueue(feeds, upload)?;
        }
        self.pipe_complete(out)
    }

    /// Complete every queued pipelined step; `out` receives their `(slot, token)` in order.
    pub fn pipe_drain(&mut self, out: &mut Vec<(usize, u32)>) -> Result<()> {
        let r = self.pipe_drain_unchecked(out);
        self.note_step_result(r.is_err());
        r
    }

    pub(super) fn pipe_drain_unchecked(&mut self, out: &mut Vec<(usize, u32)>) -> Result<()> {
        out.clear();
        while self.pipe_busy() {
            self.pipe_complete(out)?;
        }
        Ok(())
    }

    pub(super) fn pipe_enqueue(
        &mut self,
        feeds: &[(usize, u32)],
        upload: PipeUpload,
    ) -> Result<()> {
        let bsz = self.batch;
        for &(b, _) in feeds {
            if b >= bsz {
                return Err(RuntimeError::Rejected(format!(
                    "slot {b} out of range (engine batch {bsz})"
                )));
            }
            // `pos` already counts every queued step, so this row's next write is `pos`.
            if self.pos[b] as usize >= self.max_ctx {
                return Err(RuntimeError::Rejected(format!(
                    "context exhausted at {} (compiled max {})",
                    self.pos[b], self.max_ctx
                )));
            }
        }
        // Decode-context bands disable the pipeline (as they do multi-step), so the rung
        // depends only on the fed slots, not on the positions queued steps have advanced.
        let rung = self.select_decode(feeds.iter().map(|&(slot, _)| slot))?;
        let launch_rows = self.selected_decode(rung).map_or(bsz, |r| r.rows);
        if let Some(v) = &mut self.vmm {
            if let Some(rings) = &mut v.rings {
                rings.ensure_prefix(launch_rows)?;
            }
            for b in 0..launch_rows {
                let need = self.pos[b] + 1;
                v.ensure_rows(b, need)?;
            }
        }
        let max_kvlen = feeds
            .iter()
            .map(|&(b, _)| self.pos[b] + 1)
            .max()
            .unwrap_or(1);
        self.patch_nv_nsplit(max_kvlen)?;

        let (f_adv, ring_base, fed_base, quantum) = {
            let ms = self
                .multistep
                .as_ref()
                .expect("the pipeline loads with multi-step");
            (ms.f_advance, ms.d_ring.base, ms.d_fed.base, ms.quantum)
        };
        if upload != PipeUpload::None {
            // A fresh start stages every row from the host, as `step_slots_sampled` does. After a
            // mixed launch only positions and the fed mask come from the host: the tokens these
            // rows feed back are the ones that launch sampled, which nobody has read yet.
            {
                let (ids, pos, kvlen) = self.stage.parts_mut();
                for b in 0..bsz {
                    ids[b] = 0;
                    kvlen[b] = 1;
                    pos[b] = self.pos[b] as i32;
                }
                for &(b, token) in feeds {
                    ids[b] = token as i32;
                    kvlen[b] = self.pos[b] as i32 + 1;
                }
            }
            {
                let fed: &mut [i32] = bytemuck::cast_slice_mut(self.mst_fed_host_mut());
                fed[..bsz].fill(0);
                for &(b, _) in feeds {
                    fed[b] = 1;
                }
            }
            {
                // A row the pipe still owes a token consumes that token, not this one: its
                // history entry is written when the owed step completes.
                let pipe = self.pipe.as_mut().expect("pipe");
                for &(b, token) in feeds {
                    if !pipe.holds(b) {
                        pipe.last_in[b] = token;
                    }
                }
            }
            // SAFETY: pinned slabs live on self past the step's event; sections match their
            // [B]-sized i32 tensors.
            unsafe {
                let ms = self.multistep.as_ref().expect("checked");
                self.be
                    .memcpy_htod_async(fed_base, ms.fed_host.as_slice(), &self.stream)?;
                self.be.memcpy_htod_async(
                    self.devp[self.t_ids].base,
                    self.stage.section(0),
                    &self.stream,
                )?;
                self.be.memcpy_htod_async(
                    self.devp[self.t_pos].base,
                    self.stage.section(1),
                    &self.stream,
                )?;
                self.be.memcpy_htod_async(
                    self.devp[self.t_kvlen].base,
                    self.stage.section(2),
                    &self.stream,
                )?;
            }
            if upload == PipeUpload::State {
                let (d_last, held) = {
                    let pipe = self.pipe.as_ref().expect("pipe");
                    let held: smallvec::SmallVec<[usize; 32]> = feeds
                        .iter()
                        .map(|&(b, _)| b)
                        .filter(|&b| pipe.holds(b))
                        .collect();
                    (pipe.d_last.base, held)
                };
                let ids_base = self.devp[self.t_ids].base;
                for b in held {
                    self.be.memcpy_dtod_async(
                        ids_base + (b * 4) as u64,
                        d_last + (b * 4) as u64,
                        4,
                        &self.stream,
                    )?;
                }
            }
        }
        self.reset_selected_decode_counters(rung)?;
        self.launch_selected_decode(rung)?;
        self.spec_hidden_save_plain(feeds, 1)?;
        let mut a_ids = self.devp[self.t_ids].base;
        let mut a_pos = self.devp[self.t_pos].base;
        let mut a_kvl = self.devp[self.t_kvlen].base;
        let (mut a_ring, mut a_fed) = (ring_base, fed_base);
        let (mut a_step, mut a_k, mut a_b) = (0u32, quantum as u32, bsz as u32);
        let mut a = [
            &mut a_ids as *mut u64 as *mut std::ffi::c_void,
            &mut a_pos as *mut u64 as *mut std::ffi::c_void,
            &mut a_kvl as *mut u64 as *mut std::ffi::c_void,
            &mut a_ring as *mut u64 as *mut std::ffi::c_void,
            &mut a_fed as *mut u64 as *mut std::ffi::c_void,
            &mut a_step as *mut u32 as *mut std::ffi::c_void,
            &mut a_k as *mut u32 as *mut std::ffi::c_void,
            &mut a_b as *mut u32 as *mut std::ffi::c_void,
        ];
        self.be.launch_kernel(
            f_adv,
            (bsz as u32).div_ceil(256),
            256,
            0,
            &mut a,
            Some(&self.stream),
        )?;
        let ids_base = self.devp[self.t_ids].base;
        // Publish this step's samples for whatever is enqueued next.
        let d_last = self.pipe.as_ref().expect("pipe").d_last.base;
        self.be
            .memcpy_dtod_async(d_last, ids_base, (bsz * 4) as u64, &self.stream)?;
        let pipe = self.pipe.as_mut().expect("pipe");
        let buf = pipe.next;
        pipe.next ^= 1;
        // SAFETY: at most two steps are queued, so this buffer's previous step has completed
        // and been read; the slab lives on self past this step's event.
        unsafe {
            self.be
                .memcpy_dtoh_async(pipe.ids_host[buf].as_mut_slice(), ids_base, &self.stream)?;
        }
        self.be.event_record(&pipe.done[buf], &self.stream)?;
        pipe.queue.push(PipeStep {
            buf,
            rows: feeds
                .iter()
                .map(|&(b, _)| PipeRow {
                    slot: b,
                    carry: true,
                })
                .collect(),
            compact: false,
        });
        // This step is now in flight, so the frontier it writes belongs to it: every later
        // launch — decode, mixed, or a fresh upload — stages from the advanced value.
        for &(b, _) in feeds {
            self.pos[b] += 1;
            if let Some(v) = &self.vmm {
                v.advise(b, self.pos[b]);
            }
        }
        Ok(())
    }

    /// Wait for the oldest queued step and account its tokens. Rows the mux retired while it
    /// was queued get no token; their deferred retirement runs once the queue is empty.
    pub(super) fn pipe_complete(&mut self, out: &mut Vec<(usize, u32)>) -> Result<()> {
        let Some(step) = self.pipe.as_mut().and_then(|p| p.queue.pop()) else {
            return Ok(());
        };
        let synced = {
            let pipe = self.pipe.as_ref().expect("pipe");
            self.be.event_synchronize(&pipe.done[step.buf])
        };
        if let Err(e) = synced {
            tracing::warn!(
                error = %e,
                error_code = ?e.device_code(),
                fatal = e.is_fatal(),
                fed = step.rows.len(),
                grid = self.grid,
                "decode pipeline: step failed"
            );
            // The newer queued step may still run (a non-sticky failure): the queue empties, and
            // with it the deferred retirements unmap, only once the stream is idle.
            let _ = self.be.stream_synchronize(&self.stream);
            self.pipe.as_mut().expect("pipe").queue.clear();
            return Err(e);
        }
        let prefix = self.vmm_prefix_enabled();
        let pipe = self.pipe.as_mut().expect("pipe");
        let ids: &[i32] = bytemuck::cast_slice(pipe.ids_host[step.buf].as_slice());
        let vocab = self.vocab;
        for (j, row) in step.rows.iter().enumerate() {
            let b = row.slot;
            let token = ids[if step.compact { j } else { b }] as u32;
            if token as usize >= vocab {
                // As above: the newer queued step still writes every launch row's KV.
                let _ = self.be.stream_synchronize(&self.stream);
                pipe.queue.clear();
                return Err(RuntimeError::Device(
                    "decode pipeline: step produced an invalid token".into(),
                ));
            }
            if pipe.queue.retiring(b) {
                // The mux retired this row while the step was queued, so its token is dropped.
                // The frontier advanced when the step was enqueued, so take that back: the KV
                // this step wrote is not part of the sequence any published prefix describes.
                self.pos[b] = self.pos[b].saturating_sub(1);
                continue;
            }
            out.push((b, token));
            if prefix && row.carry {
                self.seq_tokens[b].push(pipe.last_in[b]);
            }
            pipe.last_in[b] = token;
        }
        for (b, cache_output) in pipe.queue.take_retired() {
            self.retire_slot(b, cache_output);
        }
        Ok(())
    }

    /// Whether the prefill object + bucket programs are loaded.
    pub fn has_prefill(&self) -> bool {
        self.f_pf.is_some() && !self.prefill.is_empty()
    }

    /// Whether the device stochastic sampler is loaded (`PLOW_DEV_SAMPLE=1` +
    /// a sampler cubin). When true the mux routes eligible `temperature>0`
    /// rows through [`Self::step_slots_sampled`] instead of the vocab-row D2H.
    pub fn dev_sample_enabled(&self) -> bool {
        self.sampler.is_some()
    }

    /// Whether rows with a repetition penalty can draw on the device ([`DevSample::penalty`]).
    pub fn dev_penalty(&self) -> bool {
        self.sampler.as_ref().is_some_and(|s| s.pen.is_some())
    }

    /// The `[batch][vocab]` penalty history, zeroed on first use.
    pub(super) fn pen_counts(&mut self) -> Result<u64> {
        let bytes = self.batch * self.vocab * 4;
        let pen = self
            .sampler
            .as_mut()
            .and_then(|s| s.pen.as_mut())
            .ok_or_else(|| RuntimeError::Rejected("no device repetition penalty".into()))?;
        if pen.counts.is_none() {
            let counts = self.be.alloc(0, bytes as u64)?;
            self.be
                .memset_d8_async(counts.base, 0, bytes, &self.stream)?;
            pen.counts = Some(counts);
        }
        Ok(pen.counts.as_ref().expect("allocated").base)
    }

    /// Allocate the penalty history now; on failure (KV already holds the memory) drop the device
    /// penalty so [`Self::dev_penalty`] is false and penalized rows draw on the host.
    pub fn pen_reserve(&mut self) {
        if let Err(error) = self.pen_counts() {
            tracing::warn!(%error, bytes = self.batch * self.vocab * 4, "device repetition penalty off: history allocation failed; penalized rows use the host sampler");
            if let Some(s) = self.sampler.as_mut() {
                s.pen = None;
            }
        }
    }

    /// Reset `slot`'s device repetition-penalty history to the tokens of `history` (empty: an
    /// async clear; otherwise one synchronous upload).
    pub fn pen_seed_history(&mut self, slot: usize, history: &[u32]) -> Result<()> {
        let vocab = self.vocab;
        if slot >= self.batch {
            return Err(RuntimeError::Rejected(format!(
                "penalty slot {slot} out of range"
            )));
        }
        let base = self.pen_counts()? + (slot * vocab * 4) as u64;
        if history.is_empty() {
            return self.be.memset_d8_async(base, 0, vocab * 4, &self.stream);
        }
        let bytes = vocab * 4;
        let slot_buf = self.pf_stage.acquire(&self.be, bytes)?;
        {
            let slice = &mut slot_buf.host.as_mut_slice()[..bytes];
            slice.fill(0);
            let row: &mut [u32] = bytemuck::cast_slice_mut(slice);
            for &t in history {
                if let Some(c) = row.get_mut(t as usize) {
                    *c += 1;
                }
            }
        }
        // SAFETY: `slot_buf.host` is pinned and stays untouched until `slot_buf.done` fires.
        unsafe {
            self.be
                .memcpy_htod_async(base, &slot_buf.host.as_slice()[..bytes], &self.stream)?;
        }
        self.be.event_record(&slot_buf.done, &self.stream)?;
        slot_buf.pending = true;
        Ok(())
    }

    /// Stage `specs`' repetition penalties (row r's history row `hist(r)`) for
    /// [`Self::launch_penalty`]; `false` (nothing staged) when no row is penalized.
    pub(super) fn stage_penalty(
        &mut self,
        specs: &[DevSample],
        hist: impl Fn(usize) -> u32,
    ) -> Result<bool> {
        if specs.iter().all(|s| s.penalty == 1.0) {
            return Ok(false);
        }
        self.pen_counts()?;
        let bsz = self.batch;
        let pen = self
            .sampler
            .as_mut()
            .and_then(|s| s.pen.as_mut())
            .expect("pen_counts checked");
        {
            let (p, h) = pen.host.as_mut_slice().split_at_mut(bsz * 4);
            let p: &mut [f32] = bytemuck::cast_slice_mut(p);
            let h: &mut [u32] = bytemuck::cast_slice_mut(h);
            for (r, s) in specs.iter().enumerate() {
                p[r] = s.penalty;
                h[r] = hist(r);
            }
        }
        // SAFETY: the pinned slab lives on self; every caller synchronizes the stream before the
        // slab is written again.
        unsafe {
            self.be
                .memcpy_htod_async(pen.dev.base, pen.host.as_slice(), &self.stream)?;
        }
        Ok(true)
    }

    /// Enqueue `plow_penalize` (before `plow_sample`) or `plow_count` (after it) over the first
    /// `rows` rows staged by [`Self::stage_penalty`].
    pub(super) fn launch_penalty(&mut self, count: bool, rows: usize) -> Result<()> {
        let smp = self.sampler.as_ref().expect("staged");
        let pen = smp.pen.as_ref().expect("staged");
        let mut a_x = if count {
            self.devp[self.t_ids].base
        } else {
            self.devp[self.t_logits].base
        };
        let mut a_pen = pen.dev.base;
        let mut a_hist = pen.dev.base + (self.batch * 4) as u64;
        let mut a_cnt = pen.counts.as_ref().expect("staged").base;
        let (mut a_v, mut a_b) = (self.vocab as u32, rows as u32);
        let mut a = [
            &mut a_x as *mut u64 as *mut std::ffi::c_void,
            &mut a_pen as *mut u64 as *mut std::ffi::c_void,
            &mut a_hist as *mut u64 as *mut std::ffi::c_void,
            &mut a_cnt as *mut u64 as *mut std::ffi::c_void,
            &mut a_v as *mut u32 as *mut std::ffi::c_void,
            &mut a_b as *mut u32 as *mut std::ffi::c_void,
        ];
        let (f, grid, block) = if count {
            (pen.f_count, (rows as u32).div_ceil(256), 256)
        } else {
            (pen.f_pen, rows as u32, smp.threads)
        };
        self.be
            .launch_kernel(f, grid, block, 0, &mut a, Some(&self.stream))
    }

    /// Enqueue `plow_sample` over the first `specs.len()` rows of `act.logits`, overwriting those
    /// `in.ids` entries (the compact terminal's layout: sample row r at logits row r). Row r's
    /// repetition-penalty history is slot `slots[r]`'s. The caller reads `in.ids` back after it,
    /// on the same stream.
    pub(crate) fn launch_sampler_rows(&mut self, specs: &[DevSample], slots: &[u32]) -> Result<()> {
        let bsz = self.batch;
        let rows = specs.len();
        let Some(smp) = self.sampler.as_mut() else {
            return Err(RuntimeError::Rejected("device sampler not loaded".into()));
        };
        if rows == 0 || rows > bsz {
            return Err(RuntimeError::Rejected(format!(
                "sampler rows {rows} outside 1..={bsz}"
            )));
        }
        if slots.len() != rows || slots.iter().any(|&s| s as usize >= bsz) {
            return Err(RuntimeError::Rejected("sampler rows: bad slot map".into()));
        }
        {
            let raw = smp.params.as_mut_slice();
            let (s_temp, r) = raw.split_at_mut(bsz * 4);
            let (s_topk, r) = r.split_at_mut(bsz * 4);
            let (s_topp, r) = r.split_at_mut(bsz * 4);
            let (s_minp, s_rng) = r.split_at_mut(bsz * 4);
            let temp: &mut [f32] = bytemuck::cast_slice_mut(s_temp);
            let topk: &mut [i32] = bytemuck::cast_slice_mut(s_topk);
            let topp: &mut [f32] = bytemuck::cast_slice_mut(s_topp);
            let minp: &mut [f32] = bytemuck::cast_slice_mut(s_minp);
            let rng: &mut [f32] = bytemuck::cast_slice_mut(s_rng);
            for (b, s) in specs.iter().enumerate() {
                temp[b] = s.temp;
                topk[b] = s.top_k;
                topp[b] = s.top_p;
                minp[b] = s.min_p;
                rng[b] = s.rng01;
            }
        }
        let (sf, sdp, ses, sthreads) = (smp.f, smp.d_params.base, smp.d_escratch.base, smp.threads);
        // SAFETY: the pinned slab lives on self; every caller synchronizes the stream before the
        // slab is written again.
        unsafe {
            self.be
                .memcpy_htod_async(sdp, &smp.params.as_slice()[..5 * bsz * 4], &self.stream)?;
        }
        let penalized = self.stage_penalty(specs, |r| slots[r])?;
        if penalized {
            self.launch_penalty(false, rows)?;
        }
        let dp = |k: u64| sdp + k * (bsz * 4) as u64;
        let mut a_logits = self.devp[self.t_logits].base;
        let mut a_ids = self.devp[self.t_ids].base;
        let (mut a_temp, mut a_topk, mut a_topp) = (dp(0), dp(1), dp(2));
        let (mut a_minp, mut a_rng, mut a_es) = (dp(3), dp(4), ses);
        let (mut a_v, mut a_b) = (self.vocab as u32, rows as u32);
        let mut a = [
            &mut a_logits as *mut u64 as *mut std::ffi::c_void,
            &mut a_ids as *mut u64 as *mut std::ffi::c_void,
            &mut a_temp as *mut u64 as *mut std::ffi::c_void,
            &mut a_topk as *mut u64 as *mut std::ffi::c_void,
            &mut a_topp as *mut u64 as *mut std::ffi::c_void,
            &mut a_minp as *mut u64 as *mut std::ffi::c_void,
            &mut a_rng as *mut u64 as *mut std::ffi::c_void,
            &mut a_es as *mut u64 as *mut std::ffi::c_void,
            &mut a_v as *mut u32 as *mut std::ffi::c_void,
            &mut a_b as *mut u32 as *mut std::ffi::c_void,
        ];
        self.be
            .launch_kernel(sf, rows as u32, sthreads, 0, &mut a, Some(&self.stream))?;
        if penalized {
            self.launch_penalty(true, rows)?;
        }
        Ok(())
    }

    /// Draw rows `0..specs.len()` of `act.logits` on the device (row r's penalty history is slot
    /// `slots[r]`'s) and wait for the tokens.
    pub fn sample_rows_on_device(
        &mut self,
        specs: &[DevSample],
        slots: &[u32],
        out: &mut [u32],
    ) -> Result<()> {
        self.launch_sampler_rows(specs, slots)?;
        self.be.stream_synchronize(&self.stream)?;
        let mut raw = vec![0u8; specs.len() * 4];
        self.be.download(&self.devp[self.t_ids], 0, &mut raw)?;
        for (o, c) in out.iter_mut().zip(raw.chunks_exact(4)) {
            *o = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
        }
        Ok(())
    }
}
