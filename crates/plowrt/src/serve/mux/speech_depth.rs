use super::*;

/// Whether this tick's depth-packet prompts take the packed pass: two or more prompts to prefill
/// (one launch, and their first frames in one depth launch), or a prompt already admitted to it.
/// A lone prompt with nothing decoding prefills serially: its first frame then needs no extra
/// decode step (c1 TTFA, Qwen3-TTS H100: 19.6 vs 21.4 ms). Beside decoding rows it packs, so those
/// rows share its launch instead of waiting out a serial prefill. A live CFG pair keeps the tick serial, and a prompt part way
/// through serial prefill keeps it serial until done (packed admission restarts a slot).
#[cfg(feature = "cuda")]
pub(super) fn gpu_depth_packs(
    e: &crate::exec::gpu::GpuEngine,
    slots: &[Option<Slot>],
    cap: usize,
) -> bool {
    if e.row_decode_rungs().next().is_some() {
        return crate::config::RuntimeConfig::get().tts_depth_pack
            && e.depth_packs()
            && slots
                .iter()
                .take(cap)
                .flatten()
                .all(|slot| depth_prompt_can_pack(slot));
    }
    depth_route_packs(
        crate::config::RuntimeConfig::get().tts_depth_pack,
        e.depth_packs(),
        slots,
        cap,
        |i| e.packed_slot_ready(i),
    )
}

/// `enabled` (`PLOW_TTS_DEPTH_PACK`) off keeps every depth prompt on serial prefill, warm or cold:
/// no slot is ever admitted to the packed pass, so none is part way through it.
#[cfg(any(feature = "cuda", test))]
pub(super) fn depth_route_packs(
    enabled: bool,
    engine_packs: bool,
    slots: &[Option<Slot>],
    cap: usize,
    ready: impl Fn(usize) -> bool,
) -> bool {
    enabled && engine_packs && depth_prompts_pack(slots, cap, ready)
}

#[cfg(any(feature = "cuda", test))]
pub(super) fn depth_prompts_pack(
    slots: &[Option<Slot>],
    cap: usize,
    ready: impl Fn(usize) -> bool,
) -> bool {
    if slots.iter().take(cap).flatten().any(|s| s.cfg.is_some()) {
        return false;
    }
    let (mut prompts, mut admitted, mut decoding) = (0, false, false);
    for (i, s) in slots.iter().enumerate().take(cap) {
        let Some(s) = s.as_ref() else {
            continue;
        };
        if s.step > 0 {
            decoding = true;
            continue;
        }
        if !depth_prompt_can_pack(s) {
            return false;
        }
        if ready(i) {
            admitted = true;
        } else if s.pf_pos > 0 {
            return false;
        } else {
            prompts += 1;
            admitted |= s.resume > 0 && s.resume + 1 == s.prompt_ids.len();
        }
    }
    admitted || prompts >= 2 || (prompts == 1 && decoding)
}

#[cfg(any(feature = "cuda", test))]
pub(super) fn depth_prompt_can_pack(s: &Slot) -> bool {
    s.cfg.is_none()
        && s.mm.is_none()
        && s.import.is_none()
        && s.speech.as_ref().is_some_and(|sp| {
            sp.depth.is_some()
                && sp.cfg.is_none()
                && sp.encode.is_none()
                && sp
                    .depth
                    .is_none_or(|d| d.maya2.is_none() || sp.slot_prefix_reuse)
                && sp
                    .overlay_pos
                    .iter()
                    .all(|&p| p as usize + 1 < s.prompt_ids.len())
        })
}

#[cfg(any(feature = "cuda", test))]
pub(super) fn depth_cached_tails(
    slots: &[Option<Slot>],
    cap: usize,
    ready: impl Fn(usize) -> bool,
    matches_decode: impl Fn(u32) -> bool,
) -> bool {
    let mut pending = false;
    for (i, s) in slots.iter().enumerate().take(cap) {
        let Some(s) = s.as_ref().filter(|s| s.step == 0) else {
            continue;
        };
        if !depth_prompt_can_pack(s) || s.respond.is_closed() {
            return false;
        }
        let frontier = if ready(i) {
            s.pf_pos
        } else if s.pf_pos == 0 {
            s.resume
        } else {
            return false;
        };
        if frontier == 0
            || s.prompt_ids.len().checked_sub(1) != Some(frontier)
            || !s.prompt_ids.last().is_some_and(|&t| matches_decode(t))
        {
            return false;
        }
        pending = true;
    }
    pending
}

#[cfg(any(feature = "cuda", test))]
pub(super) fn depth_seed_rows(
    slots: &[Option<Slot>],
    cap: usize,
    ready: impl Fn(usize) -> bool,
) -> smallvec::SmallVec<[(usize, &[u32]); 32]> {
    slots
        .iter()
        .enumerate()
        .take(cap)
        .filter_map(|(i, s)| {
            let s = s.as_ref()?;
            let sp = s.speech.as_ref().filter(|sp| sp.depth.is_some())?;
            let n = s.prompt_ids.len();
            if s.step != 0
                || s.respond.is_closed()
                || n == 0
                || !ready(i)
                || s.pf_pos + 1 != n
                || !packed_prompt_done(slots, i, 1)
            {
                return None;
            }
            let k = sp.frame_codes_per_row.max(1);
            let codes = sp.frame_codes.get((n - 1) * k..n * k).unwrap_or(&[]);
            Some((i, codes))
        })
        .collect()
}

#[cfg(any(feature = "cuda", test))]
pub(super) fn speech_prefix_keys(s: &Slot) -> Option<Vec<u64>> {
    let sp = s.speech.as_ref()?;
    if !sp.slot_prefix_reuse
        || sp.depth.is_none()
        || sp.encode.is_some()
        || sp.cfg.is_some()
        || s.cfg.is_some()
        || s.session.is_some()
        || s.import.is_some()
        || s.export.is_some()
        || s.mm.is_some()
        || s.prompt_ids.len() < 2
        || (sp.overlay_pos.is_empty() != sp.overlay.is_empty())
        || (!sp.overlay_pos.is_empty()
            && (sp.overlay.len() % sp.overlay_pos.len() != 0
                || sp
                    .overlay_pos
                    .iter()
                    .any(|&p| p as usize >= s.prompt_ids.len())
                || sp.overlay_pos.windows(2).any(|p| p[0] >= p[1])))
    {
        return None;
    }
    let mut keys = crate::serve::session::row_keys(&s.prompt_ids, &sp.overlay_pos, &[&sp.overlay]);
    if !sp.frame_codes.is_empty()
        && !crate::serve::session::frame_row_keys(
            &mut keys,
            &sp.frame_codes,
            sp.frame_codes_per_row,
        )
    {
        return None;
    }
    Some(keys)
}

#[cfg(feature = "cuda")]
pub(super) fn configure_speech_prefix(e: &mut crate::exec::gpu::GpuEngine, i: usize, s: &Slot) {
    if s.speech.is_some() {
        let ready = speech_prefix_keys(s).is_some_and(|keys| e.stage_speech_prefix(i, &keys));
        e.set_prefix_attach(i, ready);
    }
}

#[cfg(any(feature = "cuda", test))]
pub(super) fn reconcile_slot_prefix(s: &mut Slot, epoch: u64) {
    if s.slot_prefix_keys
        .as_ref()
        .is_some_and(|(at, _)| *at != epoch)
    {
        s.slot_prefix_keys = None;
        s.resume = 0;
    }
}

/// A speech job's `max_tokens` is its packet's cap (an ASR transcript, a TTS utterance), not a
/// client's ask: under a live context bound (`--live-ctx-models`) the stream ends at the context
/// instead of the request failing.
#[cfg(feature = "cuda")]
pub(super) fn fit_speech_budget(slot: &mut Slot, max_ctx: usize) {
    if slot.speech.is_some() {
        let room = max_ctx.saturating_sub(slot.prompt_ids.len()).max(1);
        slot.gen.max_tokens = slot.gen.max_tokens.min(room);
    }
}

/// Seat every waiting P/D decode job from its KV image: the slot then stands where its own
/// prefill would leave it, and the prefill rank's first token is produced here.
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub(super) fn gpu_seat_imports(
    e: &mut crate::exec::gpu::GpuEngine,
    slots: &mut [Option<Slot>],
    cap: usize,
    arena: &Option<SharedKvState>,
    bundle: &ModelBundle,
    stop: &[u32],
    disconnected: &mut [bool],
    tick_fault: &mut Option<crate::DeviceErrorInfo>,
) -> bool {
    let mut worked = false;
    // Import states were snapshotted before draining: a later arrival waits for the next turn.
    for i in 0..slots.len().min(cap) {
        let Some(s) = slots[i]
            .as_mut()
            .filter(|s| s.step == 0 && s.import.is_some())
        else {
            continue;
        };
        if s.respond.is_closed() {
            disconnected[i] = true;
            if let Some(taken) = slots[i].take() {
                release_kv(arena, taken.kv);
            }
            continue;
        }
        let import = s.import.as_mut().expect("filtered on import");
        if import.waiting() {
            continue;
        }
        if import.abandoned() {
            disconnected[i] = true;
            if let Some(taken) = slots[i].take() {
                release_kv(arena, taken.kv);
            }
            continue;
        }
        if let Some(telemetry) = import.start_metrics(s.prompt_ids.len(), s.gen.max_tokens) {
            s.telemetry = Some(telemetry);
        }
        let prepared = import.prepared;
        worked = true;
        let total = s.prompt_ids.len() + s.gen.max_tokens.max(1);
        if let Err(err) = if prepared {
            Ok(())
        } else {
            e.begin_slot(i, total)
        } {
            // Out of device memory for live KV: wait, as a prefill would.
            let short = matches!(err, crate::RuntimeError::Oom(_)) || err.device_code() == Some(2);
            if short && !err.is_fatal() {
                e.retire_slot(i, false);
                e.note_kv_pressure();
            } else {
                note_fault(tick_fault, &err);
                fail_slot(&mut slots[i], arena, err);
            }
            continue;
        }
        let import = s.import.take().expect("filtered on import").take_ready();
        let seated = match e.kv_image_key() {
            Some(key)
                if key == import.image.key && s.prompt_ids.len() == import.image.rows as usize =>
            {
                e.import_kv_image(i, &s.prompt_ids, &import.image.bytes)
            }
            _ => Err(crate::RuntimeError::Rejected(
                "P/D: the prefill rank's KV image does not fit this packet".into(),
            )),
        };
        if let Err(err) = seated {
            e.retire_slot(i, false);
            note_fault(tick_fault, &err);
            fail_slot(&mut slots[i], arena, err);
            continue;
        }
        s.pf_pos = s.prompt_ids.len();
        s.cached_tokens = import.cached_tokens;
        s.lp = import.logprobs;
        let pd_handoff_ms = import.image.handoff_ms();
        tracing::debug!(slot = i, pd_handoff_ms, "cuda: P/D image seated");
        disconnected[i] |= handle_produced_token(
            &mut slots[i],
            arena,
            bundle,
            import.token,
            1,
            // The prefill rank produced (and counted) this token.
            &mut 0,
            Some(stop),
        );
    }
    if slots
        .iter()
        .flatten()
        .any(|s| s.step > 0 || s.import.as_ref().is_none_or(|i| !i.waiting()))
    {
        return worked;
    }
    for i in 0..slots.len().min(cap) {
        let Some(s) = slots[i]
            .as_mut()
            .filter(|s| s.step == 0 && !s.respond.is_closed())
        else {
            continue;
        };
        let Some(import) = s.import.as_mut().filter(|i| i.waiting() && !i.prepared) else {
            continue;
        };
        let rows = s.prompt_ids.len();
        let total = rows + s.gen.max_tokens.max(1);
        worked = true;
        if let Err(err) = import.prepare_with(|| e.prepare_kv_import(i, rows, total)) {
            let short = matches!(err, crate::RuntimeError::Oom(_)) || err.device_code() == Some(2);
            if short && !err.is_fatal() {
                e.retire_slot(i, false);
                e.note_kv_pressure();
            } else {
                note_fault(tick_fault, &err);
                fail_slot(&mut slots[i], arena, err);
            }
        }
        break;
    }
    worked
}

/// The KV image of engine slot `slot`, whose P/D prefill job has produced its first token.
#[cfg(feature = "cuda")]
pub(super) fn gpu_export_slot(
    e: &mut crate::exec::gpu::GpuEngine,
    slot: usize,
    sink: &crate::serve::pd::KvExport,
) -> Result<()> {
    let handoff_started = Instant::now();
    let key = e.kv_image_key();
    let rows = e.slot_pos(slot) as u32;
    sink.produce(key, rows, handoff_started, |bytes, publish| {
        e.export_kv_image_stream(slot, rows, bytes, publish)
    })
}

#[cfg(any(feature = "hsa", feature = "cpu", feature = "cuda"))]
pub(super) fn seq_release_slot(
    e: &mut dyn crate::serve::engine::SeqEngine,
    slot: usize,
    exports: &mut [Option<(Arc<crate::serve::pd::KvExport>, u32)>],
    tick_fault: &mut Option<crate::DeviceErrorInfo>,
) {
    if let Some((sink, rows)) = exports.get_mut(slot).and_then(Option::take) {
        if sink.wanted() {
            let handoff_started = Instant::now();
            let key = e.kv_image_key();
            let result = sink.produce(key, rows, handoff_started, |bytes, publish| {
                e.export_kv_image_stream(slot, rows, bytes, publish)
            });
            if let Err(error) = &result {
                note_fault(tick_fault, error);
            }
            e.release(slot);
            return;
        }
    }
    e.release(slot);
}

/// [`SeqEngine::go_on_prefill`](crate::serve::engine::SeqEngine::go_on_prefill). After a failure there is no
/// other prefill in this tick.
#[cfg(any(feature = "hsa", feature = "cpu", feature = "cuda"))]
pub(super) fn seq_go_on_prefill(
    e: &mut dyn crate::serve::engine::SeqEngine,
    yields: bool,
    tick_fault: &mut Option<crate::DeviceErrorInfo>,
) -> bool {
    e.go_on_prefill(yields).unwrap_or_else(|err| {
        note_fault(tick_fault, &err);
        true
    })
}

/// Hand out the first tokens of the prompts whose last prefill was only queued.
#[cfg(any(feature = "hsa", feature = "cpu", feature = "cuda"))]
#[allow(clippy::too_many_arguments)]
pub(super) fn seq_first_tokens(
    e: &mut dyn crate::serve::engine::SeqEngine,
    slots: &mut [Option<Slot>],
    arena: &Option<SharedKvState>,
    bundle: &ModelBundle,
    metrics: &crate::obs::Metrics,
    stop: &[u32],
    tokens_this_tick: &mut usize,
    exports: &mut [Option<(Arc<crate::serve::pd::KvExport>, u32)>],
    tick_fault: &mut Option<crate::DeviceErrorInfo>,
) {
    let due = |s: &Option<Slot>| s.as_ref().is_some_and(|s| s.first_due);
    if !slots.iter().any(due) {
        return;
    }
    match e.first_tokens() {
        Ok(tokens) => {
            for (i, token) in tokens {
                if let Some(s) = slots[i].as_mut() {
                    s.first_due = false;
                }
                match token {
                    Ok(token) => {
                        let (made, stop) = (&mut *tokens_this_tick, Some(stop));
                        handle_produced_token(&mut slots[i], arena, bundle, token, 1, made, stop);
                    }
                    Err(err) => {
                        if matches!(err, crate::RuntimeError::NotFinite) {
                            crate::obs::Metrics::inc(&metrics.nan_requests);
                        }
                        fail_slot(&mut slots[i], arena, err);
                    }
                }
                if slots[i].is_none() {
                    seq_release_slot(e, i, exports, tick_fault);
                }
            }
            for (i, slot) in slots.iter_mut().enumerate() {
                let missing = |s: &&mut Slot| s.first_due && !e.ends_later(i);
                let Some(s) = slot.as_mut().filter(missing) else {
                    continue;
                };
                s.prefilled_to(e.prefill_frontier(i).unwrap_or(0), true);
                crate::obs::Metrics::inc(&metrics.prefill_restarts);
                let tokens = s.prompt_ids.len();
                tracing::warn!(
                    slot = i,
                    tokens,
                    "a prefill run dropped rows or computed NaN: the prompt starts over"
                );
            }
        }
        Err(err) => {
            note_fault(tick_fault, &err);
            let msg = err.to_string();
            for i in (0..slots.len())
                .filter(|&i| due(&slots[i]))
                .collect::<Vec<_>>()
            {
                fail_slot(&mut slots[i], arena, fanout_err(&err, &msg));
                seq_release_slot(e, i, exports, tick_fault);
            }
        }
    }
}

#[cfg(any(feature = "hsa", feature = "cpu", feature = "cuda"))]
pub(super) fn seq_seat_imports(
    e: &mut dyn crate::serve::engine::SeqEngine,
    slots: &mut [Option<Slot>],
    arena: &Option<SharedKvState>,
    bundle: &ModelBundle,
    stop: &[u32],
    tick_fault: &mut Option<crate::DeviceErrorInfo>,
) -> bool {
    let mut worked = false;
    for i in 0..slots.len().min(e.batch()) {
        let Some(s) = slots[i]
            .as_mut()
            .filter(|s| s.step == 0 && s.import.is_some())
        else {
            continue;
        };
        if s.respond.is_closed() {
            // The tick's disconnect pass releases this slot.
            continue;
        }
        let import = s.import.as_mut().expect("filtered on import");
        import.poll();
        if import.waiting() {
            continue;
        }
        if import.abandoned() {
            e.release(i);
            if let Some(taken) = slots[i].take() {
                release_kv(arena, taken.kv);
            }
            continue;
        }
        if let Some(telemetry) = import.start_metrics(s.prompt_ids.len(), s.gen.max_tokens) {
            s.telemetry = Some(telemetry);
        }
        worked = true;
        let import = s.import.take().expect("filtered on import").take_ready();
        let seated = match e.kv_image_key() {
            Some(key)
                if key == import.image.key && s.prompt_ids.len() == import.image.rows as usize =>
            {
                e.import_kv_image(i, &s.prompt_ids, &import.image.bytes, import.token)
            }
            _ => Err(crate::RuntimeError::Rejected(
                "P/D: the prefill rank's KV image does not fit this packet".into(),
            )),
        };
        if let Err(err) = seated {
            e.release(i);
            note_fault(tick_fault, &err);
            fail_slot(&mut slots[i], arena, err);
            continue;
        }
        s.pf_pos = s.prompt_ids.len();
        s.cached_tokens = import.cached_tokens;
        s.lp = import.logprobs;
        let pd_handoff_ms = import.image.handoff_ms();
        tracing::debug!(slot = i, pd_handoff_ms, "seq: P/D image seated");
        handle_produced_token(
            &mut slots[i],
            arena,
            bundle,
            import.token,
            1,
            &mut 0,
            Some(stop),
        );
        if slots[i].is_none() {
            e.release(i);
        }
    }
    worked
}

/// Advance a prefilling slot: one prompt chunk through the prefill bucket
/// chain into engine slot `slot_idx`'s KV ring (bucket capped at `cap_rows`),
/// or whole-prompt decode-only consumption (one launch per prompt token) when
/// no `_pf` object is loaded. Returns `Ok(None)` while the prompt is still
/// being consumed; `Ok(Some(token))` once `in.ids[0]` holds the first
/// generated token and the slot's `pos == n_prompt`. Greedy consumes the
/// device `ARGMAX_FIN` token; `temperature > 0` downloads the logits row and
/// reuses the host sampler (prefill logits land in row 0 regardless of slot).
#[cfg(feature = "cuda")]
pub(super) fn gpu_prefill_advance(
    e: &mut crate::exec::gpu::GpuEngine,
    slot_idx: usize,
    slot: &mut Slot,
    cap_rows: usize,
) -> Result<Option<u32>> {
    use crate::exec::gpu::PrefillStep;

    if slot.prompt_ids.is_empty() {
        return Err(crate::RuntimeError::Rejected("empty prompt".into()));
    }
    fit_speech_budget(slot, e.max_ctx());
    if let Some(sp) = slot.speech.as_deref_mut() {
        if let Some(encode) = sp.encode.take() {
            encode(sp, &mut slot.prompt_ids).map_err(crate::RuntimeError::Rejected)?;
        }
    }
    let total = slot.prompt_ids.len() + slot.gen.max_tokens.max(1);
    if slot.pf_pos == 0 {
        configure_speech_prefix(e, slot_idx, slot);
        reconcile_slot_prefix(slot, e.slot_prefix_epoch());
        let kept = if slot.resume > 0 && slot.cfg.is_none() {
            e.resume_slot(slot_idx, slot.resume)
        } else {
            0
        };
        // A CFG pair's partner begins with its owner, so memory for both is there or neither.
        let partner = (slot.cfg.is_some()
            && slot.speech.as_ref().is_some_and(|sp| sp.cfg.is_some()))
        .then_some(slot_idx + 1);
        let begun = e
            .begin_slot(slot_idx, total)
            .and_then(|()| partner.map_or(Ok(()), |p| e.begin_slot(p, total)));
        if let Err(err) = begun {
            // Out of device memory for live KV: wait (the prompt stays at row 0), and ask the
            // planner for room instead of failing the request.
            let short = matches!(err, crate::RuntimeError::Oom(_)) || err.device_code() == Some(2);
            if !short || err.is_fatal() {
                return Err(err);
            }
            e.retire_slot(slot_idx, false);
            if let Some(p) = partner {
                e.retire_slot(p, false);
            }
            e.note_kv_pressure();
            return Ok(None);
        }
        slot.resume = kept;
        if kept > 0 {
            slot.pf_pos = kept;
            slot.cached_tokens = kept;
        }
        if let Some(ttl) = slot.session.as_ref().and_then(|s| s.pin_ttl()) {
            e.hold_session_prefix(slot_idx, ttl);
        }
        e.set_session_end(slot_idx, slot.session_end);
    }
    if let Some(sp) = slot.speech.as_deref() {
        // The pair prefills as one unit: the unconditional member to completion on the partner
        // first, its last-row logits stashed before the owner's prefill overwrites row 0.
        if let (0, Some(cfg), Some(run)) = (slot.pf_pos, sp.cfg.as_ref(), slot.cfg.as_mut()) {
            let partner = slot_idx + 1;
            e.set_prefix_attach(partner, false);
            let (ids, pos) = if cfg.uncond_ids.is_empty() {
                (&slot.prompt_ids, &sp.overlay_pos)
            } else {
                (&cfg.uncond_ids, &cfg.uncond_overlay_pos)
            };
            let mut c0 = 0;
            loop {
                gpu_speech_prefill_inputs(e, partner, c0, &cfg.uncond_overlay, pos, sp)?;
                match e.prefill_chunk(partner, ids, usize::MAX)? {
                    PrefillStep::Progress(end) => c0 = end,
                    PrefillStep::Done(_) => break,
                }
            }
            e.logits_row(0, &mut run.uncond)?;
            if sp.depth.is_some_and(|d| d.cfg_scale.is_some()) {
                let hidden = 2 * sp.overlay.len() / sp.overlay_pos.len().max(1);
                run.uncond_hidden.resize(hidden, 0);
                e.read_tensor_range(
                    "act.hn",
                    u64::from(e.prefill_terminal_row()) * hidden as u64,
                    &mut run.uncond_hidden,
                )?;
            }
            if let Some(base) = sp.pos_base {
                e.write_tensor_ordered("in.pos_base", (partner * 4) as u64, &base.to_le_bytes())?;
            }
        }
        gpu_speech_prefill_inputs(e, slot_idx, slot.pf_pos, &sp.overlay, &sp.overlay_pos, sp)?;
    }
    let tok = if e.has_prefill() {
        let staged = slot.pf_pos == 0 && slot.prefix.is_some();
        if staged {
            e.stage_prefix_key(slot_idx, slot.prefix.take());
        }
        let step = e.prefill_chunk(slot_idx, &slot.prompt_ids, cap_rows);
        if staged {
            e.stage_prefix_key(slot_idx, None);
        }
        match step? {
            PrefillStep::Progress(frontier) => {
                slot.pf_pos = frontier;
                // First chunk consulted the prefix cache — record the hit.
                slot.cached_tokens =
                    (e.attached_rows(slot_idx) as usize).max(slot.resume.min(frontier));
                return Ok(None);
            }
            PrefillStep::Done(tok) => {
                slot.pf_pos = slot.prompt_ids.len();
                slot.cached_tokens =
                    (e.attached_rows(slot_idx) as usize).max(slot.resume.min(slot.pf_pos));
                tok
            }
        }
    } else {
        let mut tok = 0u32;
        let mut toks = Vec::with_capacity(1);
        // Decode-only prompt consumption still gets prefix sharing: attach
        // maps the cached rows, so only the tail is fed token by token.
        // `consume_prompt` overlaps host submit with the in-flight
        // interpreter (one D2H+sync after the last token).
        let start = if slot.pf_pos == 0 {
            let attached = e.attach_prompt_keyed(slot_idx, &slot.prompt_ids, slot.prefix.take())?;
            slot.cached_tokens = attached;
            attached
        } else {
            slot.pf_pos
        };
        let end = start
            .saturating_add(cap_rows.max(1))
            .min(slot.prompt_ids.len());
        let Some(tail) = slot.prompt_ids.get(start..end) else {
            return Err(crate::RuntimeError::Msg(format!(
                "prompt cursor {start} is past the prompt ({} tokens)",
                slot.prompt_ids.len()
            )));
        };
        if !tail.is_empty() {
            tok = e.consume_prompt(slot_idx, tail, &mut toks)?;
        }
        slot.pf_pos = end;
        if end < slot.prompt_ids.len() {
            return Ok(None);
        }
        tok
    };
    if let Some((epoch, keys)) = slot.slot_prefix_keys.take() {
        e.keep_slot_prefix(slot_idx, epoch, keys);
    }
    // Parity artifact: these ids + the per-step tokens are what the
    // standalone gemma4_sm120_chat harness is diffed against.
    tracing::debug!(
        prompt_ids = ?slot.prompt_ids,
        first_token = tok,
        slot = slot_idx,
        "gpu: prompt consumed"
    );
    if let Some(base) = slot.speech.as_ref().and_then(|s| s.pos_base) {
        e.write_tensor_ordered("in.pos_base", (slot_idx * 4) as u64, &base.to_le_bytes())?;
    }
    if let Some(job) = slot.speech.as_ref().and_then(|s| s.depth) {
        e.fish_reset_slot(slot_idx)?;
        if let Some(plan) = job.maya2 {
            let memory = slot.speech.as_ref().and_then(|s| s.maya2_memory.clone());
            e.maya2_bind(slot_idx, plan, memory.as_ref())?;
        }
        e.fish_logits_to_slot(slot_idx)?;
        let cond_row = e.prefill_terminal_row();
        // The pair's unconditional hidden goes back into `act.hn` beside the owner's.
        let uncond_row = match slot.cfg.as_ref().filter(|_| job.cfg_scale.is_some()) {
            Some(run) if !run.uncond_hidden.is_empty() => {
                let row = u32::from(cond_row == 0);
                e.write_tensor_ordered(
                    "act.hn",
                    u64::from(row) * run.uncond_hidden.len() as u64,
                    &run.uncond_hidden,
                )?;
                Some(row)
            }
            Some(_) => {
                return Err(crate::RuntimeError::Rejected(
                    "depth CFG pair lost its unconditional hidden".into(),
                ))
            }
            None => None,
        };
        let mut codes = Vec::new();
        let rows = [job.row(slot_idx, cond_row, 0, uncond_row)];
        let retained = if slot.speech.as_ref().is_some_and(|sp| sp.device_frames) {
            e.fish_depth_step_retained(&rows, None, &mut codes)?
        } else {
            e.fish_depth_step(&rows, &mut codes)?;
            None
        };
        let (tok, mut frame) = job.token(&codes);
        attach_device_frame(&mut frame, retained.as_ref(), slot_idx)?;
        slot.frame = frame;
        return Ok(Some(tok));
    }
    if let Some(run) = slot.cfg.as_mut() {
        e.logits_row(0, &mut run.cond)?;
        return Ok(Some(cfg_draw(slot)));
    }
    if let Some(spec) = dev_row_spec(slot, e.dev_penalty()).filter(|_| e.dev_sample_enabled()) {
        gpu_pen_sync_slot(e, slot_idx, slot)?;
        let mut tok = [0u32];
        e.sample_rows_on_device(&[spec], &[slot_idx as u32], &mut tok)?;
        if spec.penalty != 1.0 {
            slot.dev_pen_counted += 1;
        }
        return Ok(Some(tok[0]));
    }
    gpu_finish_token(e, 0, slot, tok).map(Some)
}

/// Refuse a packet with per-row host inputs (`in.encoder_overlay`, `in.pos_base`) whose prefill
/// may run through a route that does not stage them per launch row: the mixed step, and the
/// unified token batch for a position base. Serial prefill, packed prefill and the staged token
/// batch stage every member's overlay rows ([`gpu_speech_pack_inputs`]).
#[cfg(feature = "cuda")]
pub fn check_speech_packet(e: &crate::exec::gpu::GpuEngine) -> Result<()> {
    let overlay = e.tensor_bytes("in.encoder_overlay").is_some();
    if !overlay && e.tensor_bytes("in.pos_base").is_none() {
        return Ok(());
    }
    if e.mixed_step_rows(1, 1).is_some()
        || (e.token_batch_enabled() && e.tensor_bytes("in.pos_base").is_some())
    {
        return Err(crate::RuntimeError::Rejected(
            "packet has per-row host inputs (overlay / position base) and a mixed-step or \
             token-batch program, which do not stage them per row"
                .into(),
        ));
    }
    if overlay && !e.has_prefill() {
        return Err(crate::RuntimeError::Rejected(
            "overlay packet has no prefill programs".into(),
        ));
    }
    Ok(())
}

/// Stage a speech job's per-slot inputs for its next prefill chunk starting at prompt row `c0`:
/// the overlay rows that chunk covers (compacted to overlay row 0), a chunk-relative
/// `in.encoder_overlay_index` and the chunk's frame codes. Rewritten before EVERY chunk: these
/// tensors are shared by all slots and another job may have prefilled in between.
#[cfg(feature = "cuda")]
pub(super) fn gpu_speech_prefill_inputs(
    e: &mut crate::exec::gpu::GpuEngine,
    slot_idx: usize,
    c0: usize,
    overlay: &[f32],
    overlay_pos: &[u32],
    sp: &SpeechJob,
) -> Result<()> {
    // A decode launch covering this row before the prompt is in must not find a stale base above
    // its reset position (`EmbedPosBf16` traps on pos < base); the real base lands at Done.
    if c0 == 0 && sp.pos_base.is_some() {
        e.write_tensor_ordered("in.pos_base", (slot_idx * 4) as u64, &0u32.to_le_bytes())?;
    }
    if !sp.frame_codes.is_empty() {
        let k = sp.frame_codes_per_row.max(1);
        let rows = e
            .tensor_bytes("in.frame_codes")
            .ok_or_else(|| crate::RuntimeError::Rejected("packet has no in.frame_codes".into()))?
            as usize
            / 4
            / k;
        let window = rows.min(e.pf_max_rows().max(1));
        let mut codes = vec![0u32; window * k];
        let have = sp.frame_codes.len().saturating_sub(c0 * k).min(window * k);
        if have > 0 {
            codes[..have].copy_from_slice(&sp.frame_codes[c0 * k..c0 * k + have]);
        }
        e.write_tensor("in.frame_codes", 0, bytemuck::cast_slice(&codes))?;
    }
    // A frame-code prompt's other rows keep what `EmbedFrameBf16` wrote (reference frames).
    let rest = if sp.frame_codes.is_empty() {
        u32::MAX
    } else {
        OVERLAY_KEEP
    };
    if overlay_pos.is_empty() {
        // Overlays are optional on some packets (Maya 2's cloned anchors): the index is shared,
        // so a job without one clears what the last overlay job left.
        if let Some(bytes) = e.tensor_bytes("in.encoder_overlay_index") {
            let window = (bytes as usize / 4).min(e.pf_max_rows().max(1));
            let index = vec![rest; window];
            e.write_tensor("in.encoder_overlay_index", 0, bytemuck::cast_slice(&index))?;
        }
        return Ok(());
    }
    if !e.has_prefill() {
        return Err(crate::RuntimeError::Rejected(
            "overlay prompts need the packet's prefill programs".into(),
        ));
    }
    let hidden = overlay.len() / overlay_pos.len();
    let index_rows = e.tensor_bytes("in.encoder_overlay_index").ok_or_else(|| {
        crate::RuntimeError::Rejected("packet has no in.encoder_overlay_index".into())
    })? as usize
        / 4;
    // Every row a prefill launch may read, padded bucket rows included.
    let window = index_rows.min(e.pf_max_rows().max(1));
    let mut index = Vec::new();
    let (lo, hi) = speech_overlay_index(overlay_pos, c0, window, rest, &mut index);
    if hi > lo {
        e.write_tensor(
            "in.encoder_overlay",
            0,
            bytemuck::cast_slice(&overlay[lo * hidden..hi * hidden]),
        )?;
    }
    e.write_tensor("in.encoder_overlay_index", 0, bytemuck::cast_slice(&index))
}

/// `EmbedOverlayBf16` index that leaves the row an earlier embed op wrote.
#[cfg(any(feature = "cuda", test))]
pub(super) const OVERLAY_KEEP: u32 = 0xFFFF_FFFE;

/// The chunk-relative overlay index for launch rows `[c0, c0 + window)`: the overlay rows
/// `lo..hi` whose prompt positions fall there, renumbered from 0; every other row `rest`
/// (`u32::MAX` = token-table row, [`OVERLAY_KEEP`] = the earlier embed op's row).
#[cfg(any(feature = "cuda", test))]
pub(super) fn speech_overlay_index(
    pos: &[u32],
    c0: usize,
    window: usize,
    rest: u32,
    index: &mut Vec<u32>,
) -> (usize, usize) {
    let lo = pos.partition_point(|&p| (p as usize) < c0);
    let hi = pos.partition_point(|&p| (p as usize) < c0.saturating_add(window));
    index.clear();
    index.resize(window, rest);
    for (k, &p) in pos[lo..hi].iter().enumerate() {
        index[p as usize - c0] = k as u32;
    }
    (lo, hi)
}

/// The request behind engine row `i` and that row's prefill frontier: the slot's own, or its CFG
/// owner's partner frontier when `i` is a live pair's partner.
#[cfg(any(feature = "cuda", test))]
pub(super) fn pack_row(slots: &[Option<Slot>], i: usize) -> Option<(&Slot, usize)> {
    match slots.get(i)?.as_ref() {
        Some(s) => Some((s, s.pf_pos)),
        None => {
            let owner = slots.get(i.checked_sub(1)?)?.as_ref()?;
            Some((owner, owner.cfg.as_ref()?.partner_pf))
        }
    }
}

/// The request owning engine row `i`: its own slot, or the CFG owner of a pair's partner row.
#[cfg(any(feature = "cuda", test))]
pub(super) fn pack_owner(slots: &[Option<Slot>], i: usize) -> Option<usize> {
    if slots.get(i)?.is_some() {
        return Some(i);
    }
    let owner = i.checked_sub(1)?;
    slots[owner]
        .as_ref()
        .is_some_and(|s| s.cfg.is_some())
        .then_some(owner)
}

#[cfg(any(feature = "cuda", test))]
pub(super) fn set_pack_frontier(slots: &mut [Option<Slot>], i: usize, frontier: usize) {
    if let Some(s) = slots[i].as_mut() {
        s.pf_pos = frontier;
    } else if let Some(run) = i
        .checked_sub(1)
        .and_then(|o| slots[o].as_mut()?.cfg.as_mut())
    {
        run.partner_pf = frontier;
    }
}

/// Whether owner `i`'s packed prefill (both members of a CFG pair) left only the `withheld` rows.
#[cfg(any(feature = "cuda", test))]
pub(super) fn packed_prompt_done(slots: &[Option<Slot>], i: usize, withheld: usize) -> bool {
    slots[i].as_ref().is_some_and(|s| {
        let n = s.prompt_ids.len();
        s.pf_pos + withheld >= n
            && s.cfg
                .as_ref()
                .is_none_or(|run| run.partner_pf + withheld >= n)
    })
}

/// The overlay and its launch-row index for one packed launch: each member's overlay rows inside
/// its chunk, at the chunk's launch offset, compacted in pack order. Written for every launch of
/// an overlay packet, so a row no member overlays never reads a stale index.
#[cfg(any(feature = "cuda", test))]
pub(super) fn speech_pack_overlay(
    slots: &[Option<Slot>],
    pack: &[(usize, usize, usize)],
    window: usize,
    rows: &mut Vec<f32>,
    index: &mut Vec<u32>,
) {
    rows.clear();
    index.clear();
    index.resize(window, u32::MAX);
    let mut launch_row = 0usize;
    let mut k = 0u32;
    for &(i, c0, len) in pack {
        let partner = slots[i].is_none();
        if let Some(sp) = pack_row(slots, i).and_then(|(s, _)| s.speech.as_deref()) {
            if sp.depth.is_some() || !sp.frame_codes.is_empty() {
                let end = (launch_row + len).min(index.len());
                index[launch_row..end].fill(OVERLAY_KEEP);
            }
            let src = match (partner, sp.cfg.as_ref()) {
                (true, Some(cfg)) => &cfg.uncond_overlay,
                _ => &sp.overlay,
            };
            let hidden = src.len() / sp.overlay_pos.len().max(1);
            let lo = sp.overlay_pos.partition_point(|&p| (p as usize) < c0);
            let hi = sp.overlay_pos.partition_point(|&p| (p as usize) < c0 + len);
            for &p in &sp.overlay_pos[lo..hi] {
                if let Some(row) = index.get_mut(launch_row + p as usize - c0) {
                    *row = k;
                }
                k += 1;
            }
            rows.extend_from_slice(&src[lo * hidden..hi * hidden]);
        }
        launch_row += len;
    }
}

#[cfg(feature = "cuda")]
pub(super) fn gpu_speech_pack_inputs(
    e: &mut crate::exec::gpu::GpuEngine,
    slots: &[Option<Slot>],
    pack: &[(usize, usize, usize)],
) -> Result<()> {
    thread_local! {
        static STAGE: std::cell::RefCell<(Vec<f32>, Vec<u32>)> =
            const { std::cell::RefCell::new((Vec::new(), Vec::new())) };
    }
    let index_rows = e.tensor_bytes("in.encoder_overlay_index").ok_or_else(|| {
        crate::RuntimeError::Rejected("packet has no in.encoder_overlay_index".into())
    })? as usize
        / 4;
    let window = index_rows.min(e.pf_max_rows().max(1));
    STAGE.with_borrow_mut(|(rows, index)| {
        speech_pack_overlay(slots, pack, window, rows, index);
        if !rows.is_empty() {
            e.write_tensor_ordered("in.encoder_overlay", 0, bytemuck::cast_slice(rows))?;
        }
        e.write_tensor_ordered("in.encoder_overlay_index", 0, bytemuck::cast_slice(index))
    })
}

/// Each member's prompt frame codes (`in.frame_codes`, `[launch row][codes]`) at its chunk's launch
/// offset, zeros elsewhere. Written for every launch of a depth packet: the tensor is shared.
#[cfg(feature = "cuda")]
pub(super) fn gpu_speech_pack_codes(
    e: &mut crate::exec::gpu::GpuEngine,
    slots: &[Option<Slot>],
    pack: &[(usize, usize, usize)],
) -> Result<()> {
    if !e.has_depth_stage() {
        return Ok(());
    }
    let Some(bytes) = e.tensor_bytes("in.frame_codes") else {
        return Ok(());
    };
    let Some(k) = pack
        .iter()
        .filter_map(|&(i, _, _)| pack_row(slots, i)?.0.speech.as_deref())
        .map(|sp| sp.frame_codes_per_row)
        .find(|&k| k > 0)
    else {
        return Ok(());
    };
    thread_local! {
        static CODES: std::cell::RefCell<Vec<u32>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    let window = (bytes as usize / 4 / k).min(e.pf_max_rows().max(1));
    CODES.with_borrow_mut(|codes| {
        codes.clear();
        codes.resize(window * k, 0);
        let mut launch_row = 0usize;
        for &(i, c0, len) in pack {
            if let Some(sp) = pack_row(slots, i).and_then(|(s, _)| s.speech.as_deref()) {
                if sp.frame_codes_per_row != k && !sp.frame_codes.is_empty() {
                    return Err(crate::RuntimeError::Rejected(
                        "packed prompts disagree on codes per frame row".into(),
                    ));
                }
                let src = sp.frame_codes.get(c0 * k..).unwrap_or(&[]);
                let n = src.len().min(len * k);
                let dst = launch_row * k;
                if dst + n > codes.len() {
                    return Err(crate::RuntimeError::Rejected(
                        "packed launch exceeds in.frame_codes".into(),
                    ));
                }
                codes[dst..dst + n].copy_from_slice(&src[..n]);
            }
            launch_row += len;
        }
        e.write_tensor_ordered("in.frame_codes", 0, bytemuck::cast_slice(codes))
    })
}

/// A packed launch completed engine row `i`'s prompt (compact terminal, logits row `row`). Writes
/// a speech job's decode position base and, for a CFG member, stashes the row's logits in its
/// owner: `Some((owner, true))`, drawn once both members are in. `Some((i, false))` for an
/// ordinary row, `None` for a row whose request is gone.
#[cfg(feature = "cuda")]
pub(super) fn gpu_speech_prompt_done(
    e: &mut crate::exec::gpu::GpuEngine,
    slots: &mut [Option<Slot>],
    row: usize,
    i: usize,
) -> Result<Option<(usize, bool)>> {
    let partner = slots[i].is_none();
    let owner = if partner {
        i.checked_sub(1).filter(|&o| slots[o].is_some())
    } else {
        Some(i)
    };
    let Some(owner) = owner else { return Ok(None) };
    let Some(slot) = slots[owner].as_mut() else {
        return Ok(None);
    };
    if let Some(base) = slot.speech.as_ref().and_then(|sp| sp.pos_base) {
        e.write_tensor_ordered("in.pos_base", (i * 4) as u64, &base.to_le_bytes())?;
    }
    let Some(run) = slot.cfg.as_mut() else {
        return Ok(Some((owner, false)));
    };
    e.logits_row(
        row,
        if partner {
            &mut run.uncond
        } else {
            &mut run.cond
        },
    )?;
    Ok(Some((owner, true)))
}
