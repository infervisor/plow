use super::*;
#[cfg(any(feature = "hsa", feature = "cpu", feature = "cuda"))]
use crate::text::sample::Draw;

/// Run one decode step for every live slot; fire and free finished slots.
///
/// **Batched path.** When the bucket carries `TOKEN_SAMPLE_BATCH` the mux
/// packs every live slot's logits into a `B×vocab` tile, sets per-row
/// params/rng, and fires the bucket **once** via `AppState::step_batch`. A GPU
/// packet may instead cover those decode rows and waiting prefill rows in one
/// mixed launch. The
/// produced tokens land in `obs.host.slot_tokens[row]`. This is the phase-3
/// "one bucket walk per tick" path.
///
/// **Fallback path.** When the bucket has no `SAMPLE_BATCH` (batch=1 rungs,
/// legacy buckets, tests using tiny_program), fall back to per-slot serial
/// ticks via `AppState::step_token` — the phase-1 behavior.
pub(super) fn run_one_tick(
    state: &AppState,
    // The API slug, which is the key engines are INSTALLED under. Distinct
    // from `bundle.network()`, the manifest's network name: `--assets DIR
    // --slug other` registers under `other` while the manifest still says
    // whatever it says. Looking the engine up by network therefore missed it
    // for any slug override and fell through to the CPU reference
    // interpreter — fluent, wrong, and fast, with nothing in the log. It only
    // ever bites when a slug differs from a network name, which is to say when
    // more than one model is in play.
    slug: &str,
    bundle: &ModelBundle,
    key: Option<BucketKey>,
    vocab: usize,
    mut slots: Vec<Option<Slot>>,
    mut bufs: Option<BucketBufs>,
    mut obs: RunObserver,
    arena: Option<SharedKvState>,
    kv_pages_range: std::ops::Range<usize>,
    steps: u32,
    // `--multi-step` itself, kept apart from `steps` because `steps == 1` is ambiguous: it is
    // both "multi-step is off" and "`MultiStep::for_batch` collapsed at this batch size".
    #[cfg_attr(
        not(any(feature = "hsa", feature = "cpu", feature = "cuda")),
        allow(unused_variables)
    )]
    multi_step: bool,
    #[cfg_attr(
        not(any(feature = "cuda", feature = "hsa", feature = "cpu")),
        allow(unused_variables)
    )]
    co_scheduled: bool,
    #[cfg_attr(not(feature = "cuda"), allow(unused_variables))] quantum_cut: QuantumCut,
    // A prefill candidate that has waited this long is served oldest-first ([`queue_aging_ms`]).
    #[cfg_attr(not(feature = "cuda"), allow(unused_variables))] aging: std::time::Duration,
    #[cfg_attr(not(any(feature = "cuda", feature = "hsa")), allow(unused_variables))]
    policy: crate::serve::policy::PolicyState,
) -> (
    Vec<Option<Slot>>,
    Option<BucketBufs>,
    RunObserver,
    usize,
    bool,
    // First device fault seen this tick — the dispatcher's EngineHealth
    // signal. Always `None` on the CPU reference path.
    Option<crate::DeviceErrorInfo>,
    // Only successful decode contributes a rung sample. Steps count device
    // execution, including tokens discarded after a stop within the quantum.
    Option<DecodeProgress>,
) {
    obs.pd_import_work = false;
    let model_metrics = state.model_metrics(slug);
    let bucket = key.and_then(|k| bundle.bucket(k));
    let mut left = smallvec::SmallVec::<[usize; 8]>::new();
    for (i, slot) in slots.iter_mut().enumerate() {
        if slot.as_ref().is_some_and(|s| s.parked_at.is_some()) && flush_parked(slot, &arena) {
            left.push(i);
        }
    }
    let mut tokens_this_tick = 0usize;
    #[cfg_attr(not(any(feature = "cuda", feature = "hsa")), allow(unused_mut))]
    let mut tick_fault: Option<crate::DeviceErrorInfo> = None;

    // GPU path: when this model has an sm_120 engine, every token comes from
    // the persistent interpreter on the device — the CPU reference walk and
    // its stand-in logits are bypassed entirely. The engine drives B
    // independent sequence slots (the compiled PLOW_DECODE_BATCH; the slot
    // table is sized to it at spawn, so mux slot i IS engine slot i). Per
    // tick: a packet-declared mixed variant combines live decode and waiting
    // prefill rows when available; otherwise prefill runs before one batched
    // decode launch.
    #[cfg(any(feature = "cuda", feature = "hsa", feature = "cpu"))]
    if let Some(eng) = state.gpu_engine(slug) {
        let mut guard = eng.lock();
        // Per-backend tick bodies, because the two engines differ in kind: the
        // sm_120 engine is slotted (B sequences, chunked prefill, prefix
        // sharing, device sampling) and the gfx950 one is single-sequence.
        //
        // The CUDA arm's body is deliberately left at its original indentation
        // and otherwise untouched — the only edits are `&mut e` -> `&mut *e`,
        // now that `e` is a `&mut GpuEngine` rather than the lock guard. Keeping
        // it un-reindented is what makes the diff prove the shipped path did not
        // change; reflow it only in a commit that changes nothing else.
        #[cfg(feature = "cuda")]
        #[allow(irrefutable_let_patterns)]
        if let crate::serve::engine::ServeEngine::Cuda(e) = &mut *guard {
            let mut disconnected = smallvec::SmallVec::<[bool; 128]>::new();
            disconnected.resize(e.batch(), false);
            obs.pd_exports.resize(e.batch(), None);
            for (i, s) in slots.iter().enumerate().take(e.batch()) {
                if let Some(x) = s.as_ref().and_then(|s| s.export.as_ref()) {
                    obs.pd_exports[i] = Some(Arc::clone(x));
                }
            }
            let result = (|| {
                let stop = Arc::clone(e.stop_ids());
                let cap = e.batch();

                // Slots past the engine batch cannot be served — only reachable on a
                // capacity/engine mismatch, and better a loud 429 than a hang.
                for slot_opt in slots.iter_mut().skip(cap) {
                    if let Some(taken) = slot_opt.take() {
                        tracing::warn!(cap, "gpu: slot past engine batch rejected");
                        release_kv(&arena, taken.kv);
                        let _ = taken.respond.try_send(StreamChunk::Err(
                            crate::RuntimeError::Rejected(format!(
                                "GPU engine serves {cap} sequence slot(s)"
                            )),
                        ));
                    }
                }
                // Before any draw is planned: a failed history allocation turns the device
                // penalty off, so penalized rows take the host path instead of failing the batch.
                if e.dev_penalty() && slots.iter().flatten().any(dev_pen_row) {
                    e.pen_reserve();
                }

                // Multimodal soft-token rows reach this engine's slab before any launch this tick reads
                // them; a prompt row the table does not hold fails the request instead of reading pad.
                for i in 0..cap.min(slots.len()) {
                    let Some(s) = slots[i].as_mut() else { continue };
                    let Some(mm) = s.mm.as_mut().filter(|mm| !mm.staged()) else {
                        continue;
                    };
                    let staged = match state.mm_model(slug) {
                        Some(own) => own.slab().stage(mm, &s.prompt_ids, |t, off, b| {
                            e.write_tensor_ordered(t, off, b)
                        }),
                        None => Err(crate::RuntimeError::Rejected(
                            "multimodal request on an engine without multimodal state".into(),
                        )),
                    };
                    if let Err(err) = staged {
                        tracing::warn!(%err, "multimodal rows not staged");
                        if let Some(taken) = slots[i].take() {
                            release_kv(&arena, taken.kv);
                            let _ = taken.respond.try_send(StreamChunk::Err(err));
                        }
                    }
                }

                // Whether this tick does any prefill work — reported to the dispatcher
                // so prefill tick durations never enter the decode-service EWMA.
                let did_prefill = (0..cap.min(slots.len()))
                    .any(|i| slots[i].as_ref().is_some_and(|s| s.needs_prefill()));

                // Decode feeds, gathered BEFORE the prefill pass so a slot prefilled
                // this tick (which just produced its first token) doesn't also step.
                let mut feeds = gpu_decode_feeds(&slots, cap);

                // PX-17: throughput mode — while any slot is mid-prefill, drop the decode
                // feeds so the prefill chain runs uninterrupted and no decode launch pays
                // its fixed cost at a partial batch. Every deferred row is picked up by a
                // full-batch decode tick once prefill drains.
                let defer_decode = pf_defer_decode();
                if defer_decode && did_prefill {
                    feeds.clear();
                }

                for s in slots.iter_mut().take(cap).flatten() {
                    if let Some(import) = s.import.as_mut() {
                        import.poll();
                    }
                }
                let import_changes = slots.iter().take(cap).flatten().any(Slot::changes_import);
                // A pipelined decode step may still be in flight from the previous tick. Non-pipelined
                // conditions (import changes, a prefill, or rows the device cannot sample)
                // drain it first, stream tokens, and re-gather. Dynamic slot transitions (join/leave)
                // are handled within pipe_step via device-state lookahead without draining.
                if e.pipe_busy()
                    && (import_changes || did_prefill || !gpu_pipe_rows(&feeds, &slots))
                {
                    let mut done = std::mem::take(&mut obs.host.pipe_tokens);
                    match e.pipe_drain(&mut done) {
                        Ok(()) => {
                            for &(i, token) in &done {
                                if slots[i].is_some() {
                                    disconnected[i] |= gpu_emit_slot_token(
                                        &mut slots[i],
                                        &arena,
                                        bundle,
                                        token,
                                        &mut tokens_this_tick,
                                        stop.as_slice(),
                                    );
                                }
                            }
                        }
                        Err(err) => {
                            note_fault(&mut tick_fault, &err);
                            fail_feeds(&mut slots, &feeds, &arena, &err);
                        }
                    }
                    obs.host.pipe_tokens = done;
                    feeds = gpu_decode_feeds(&slots, cap);
                    if defer_decode && did_prefill {
                        feeds.clear();
                    }
                }

                // An empty pipeline makes the next upload include every imported position.
                if !e.pipe_busy() {
                    obs.pd_import_work |= gpu_seat_imports(
                        &mut *e,
                        &mut slots,
                        cap,
                        &arena,
                        bundle,
                        stop.as_slice(),
                        &mut disconnected,
                        &mut tick_fault,
                    );
                }
                // Speculation census (`plowrt_spec_*`): every decode tick of a speculating engine
                // counts its draftable rows and, unless it may speculate, its first blocker.
                let spec_metrics = e
                    .spec_serving()
                    .filter(|_| !feeds.is_empty())
                    .map(|limits| (limits, state.model_metrics(slug)));
                let mut spec_open = false;
                if let Some((limits, m)) = &spec_metrics {
                    let sm = &m.serving.spec;
                    if sm.kmax.load(Ordering::Relaxed) == 0 {
                        sm.kmax.store(u64::from(limits.kmax), Ordering::Relaxed);
                    }
                    let mut caps = smallvec::SmallVec::new();
                    let gate = gpu_spec_gate(&*e, &feeds, &slots, limits, &mut caps);
                    sm.eligible_rows.fetch_add(
                        caps.iter().filter(|&&c| c > 0).count() as u64,
                        Ordering::Relaxed,
                    );
                    let skip = if did_prefill {
                        Some(crate::obs::serving::SpecSkip::PrefillTick)
                    } else if obs.host.spec_backlog {
                        Some(crate::obs::serving::SpecSkip::Backlog)
                    } else {
                        gpu_spec_policy(&*e, &mut obs.host, limits);
                        gate.err()
                    };
                    match skip {
                        Some(why) => sm.skip(why),
                        None => spec_open = true,
                    }
                }

                // A mixed packet variant executes existing decode rows and a
                // prefix of waiting prefill rows in one compiler-emitted program.
                // Keep each prompt's last token for the ordinary decode path so
                // it can produce that request's first output token. Admit only a
                // cold prefill span until repeated mixed-span parity is qualified.
                if !feeds.is_empty() && did_prefill {
                    let available_prefill: usize = slots
                        .iter()
                        .take(cap)
                        .filter_map(|slot| slot.as_ref())
                        .filter(|slot| {
                            slot.step == 0
                                && slot.pf_pos == 0
                                && !slot.respond.is_closed()
                                && !slot.serial_prefill()
                        })
                        .map(|slot| {
                            slot.prompt_ids
                                .len()
                                .saturating_sub(1)
                                .saturating_sub(slot.pf_pos)
                        })
                        .sum();
                    if let Some(rows) = e.mixed_step_rows(feeds.len(), available_prefill) {
                        let prefill_capacity = rows as usize - feeds.len();
                        let mut pack = Vec::<(usize, usize, usize)>::new();
                        let mut remaining = prefill_capacity;
                        let mut oldest_first: smallvec::SmallVec<[usize; 64]> =
                            (0..slots.len().min(cap))
                                .filter(|&i| slots[i].is_some())
                                .collect();
                        oldest_first
                            .sort_unstable_by_key(|&i| slots[i].as_ref().map(|s| s.arrived));
                        for i in oldest_first {
                            if remaining == 0 {
                                break;
                            }
                            let Some(slot) = slots[i].as_ref() else {
                                continue;
                            };
                            if slot.step != 0
                                || slot.pf_pos != 0
                                || slot.respond.is_closed()
                                || slot.serial_prefill()
                            {
                                continue;
                            }
                            if slot.pf_pos == 0 {
                                let reserve = slot.prompt_ids.len() + slot.gen.max_tokens.max(1);
                                if let Err(err) = e.begin_slot(i, reserve) {
                                    tracing::warn!(
                                        slot = i,
                                        error = %err,
                                        error_code = ?err.device_code(),
                                        fatal = err.is_fatal(),
                                        "gpu: mixed-step begin failed"
                                    );
                                    note_fault(&mut tick_fault, &err);
                                    if let Some(taken) = slots[i].take() {
                                        release_kv(&arena, taken.kv);
                                        let _ = taken.respond.try_send(StreamChunk::Err(err));
                                    }
                                    continue;
                                }
                                let attached = {
                                    let request = slots[i].as_mut().expect("checked Some");
                                    e.attach_prompt_keyed(
                                        i,
                                        &request.prompt_ids,
                                        request.prefix.take(),
                                    )
                                };
                                match attached {
                                    Ok(frontier) => {
                                        let request = slots[i].as_mut().expect("checked Some");
                                        request.pf_pos = frontier;
                                        request.cached_tokens = e.attached_rows(i) as usize;
                                        if request.cached_tokens > 0 {
                                            model_metrics
                                                .serving
                                                .prefill_adopted
                                                .fetch_add(1, Ordering::Relaxed);
                                        }
                                    }
                                    Err(err) => {
                                        note_fault(&mut tick_fault, &err);
                                        if let Some(taken) = slots[i].take() {
                                            release_kv(&arena, taken.kv);
                                            let _ = taken.respond.try_send(StreamChunk::Err(err));
                                        }
                                        continue;
                                    }
                                }
                            }
                            let request = slots[i].as_ref().expect("checked Some");
                            if request.pf_pos != 0 {
                                continue;
                            }
                            let start = request.pf_pos;
                            let available = request
                                .prompt_ids
                                .len()
                                .saturating_sub(1)
                                .saturating_sub(start);
                            if available == 0 {
                                continue;
                            }
                            let mut take = available
                                .min(remaining)
                                .min(pf_chunk_rows())
                                .min(e.pf_request_max_rows())
                                .min(e.state_capture_cut(i, &request.prompt_ids, start));
                            if request.mm.as_deref().is_some_and(|j| j.spans()) {
                                take = plow_asset::multimodal::span_safe_rows(
                                    &request.prompt_ids,
                                    start,
                                    take,
                                    e.pf_stage_rows(),
                                );
                                if take == 0 {
                                    continue;
                                }
                            }
                            pack.push((i, start, take));
                            remaining -= take;
                        }
                        if pack.last().is_some_and(|&(_, start, len)| {
                            start
                                .checked_add(len)
                                .and_then(|end| end.checked_add(remaining))
                                .is_none_or(|end| end > e.max_ctx())
                        }) {
                            pack.clear();
                        }
                        if !pack.is_empty() {
                            let decode: Vec<_> = feeds
                                .iter()
                                .map(|&(slot, token)| plow_asset::mixed_step::DecodeRequest {
                                    slot: slot as u32,
                                    state_slot: slot as u32,
                                    token,
                                })
                                .collect();
                            let prefill: Vec<_> = pack
                                .iter()
                                .map(|&(slot, start, len)| {
                                    let request =
                                        slots[slot].as_ref().expect("packed slot is Some");
                                    plow_asset::mixed_step::PrefillRequest {
                                        slot: slot as u32,
                                        state_slot: slot as u32,
                                        start: start as u32,
                                        tokens: &request.prompt_ids[start..start + len],
                                        prompt_len: request.prompt_ids.len() as u32,
                                    }
                                })
                                .collect();
                            let mut toks = std::mem::take(&mut obs.host.slot_tokens);
                            toks.resize(feeds.len(), 0);
                            let mixed = e.mixed_step(rows, &decode, &prefill, &mut toks);
                            drop(prefill);
                            match mixed {
                                Ok(()) => {
                                    tracing::debug!(
                                        decode = feeds.len(),
                                        prefill = pack.len(),
                                        prefill_rows =
                                            pack.iter().map(|&(_, _, len)| len).sum::<usize>(),
                                        rows,
                                        "gpu: mixed prefill/decode launch"
                                    );
                                    for &(slot, start, len) in &pack {
                                        slots[slot].as_mut().expect("packed slot is Some").pf_pos =
                                            start + len;
                                    }
                                    if let Err(err) = gpu_batch_logprobs(
                                        &mut *e,
                                        feeds
                                            .iter()
                                            .enumerate()
                                            .map(|(row, &(slot, _))| (row, slot, toks[row])),
                                        &mut slots,
                                    ) {
                                        tracing::warn!(error = %err, "gpu: batched logprob stats failed; per-row path");
                                    }
                                    for (row, &(slot, _)) in feeds.iter().enumerate() {
                                        let slot_opt = &mut slots[slot];
                                        let Some(request) = slot_opt.as_mut() else {
                                            continue;
                                        };
                                        match gpu_finish_token(&mut *e, row, request, toks[row]) {
                                            Ok(token) => {
                                                disconnected[slot] |= handle_produced_token(
                                                    slot_opt,
                                                    &arena,
                                                    bundle,
                                                    token,
                                                    1,
                                                    &mut tokens_this_tick,
                                                    Some(stop.as_slice()),
                                                )
                                            }
                                            Err(err) => {
                                                note_fault(&mut tick_fault, &err);
                                                fail_slot(slot_opt, &arena, err);
                                            }
                                        }
                                    }
                                }
                                Err(err) => {
                                    tracing::warn!(
                                        error = %err,
                                        error_code = ?err.device_code(),
                                        fatal = err.is_fatal(),
                                        decode = feeds.len(),
                                        prefill = pack.len(),
                                        rows,
                                        "gpu: mixed-step launch failed"
                                    );
                                    note_fault(&mut tick_fault, &err);
                                    let msg = err.to_string();
                                    fail_feeds(&mut slots, &feeds, &arena, &err);
                                    for &(slot, _, _) in &pack {
                                        fail_slot(&mut slots[slot], &arena, fanout_err(&err, &msg));
                                    }
                                }
                            }
                            obs.host.slot_tokens = toks;
                            return (slots, bufs, obs, tokens_this_tick, true, tick_fault, None);
                        }
                    }
                }

                if did_prefill && e.has_depth_stage() && e.slot_prefix_reuse_supported() {
                    for (i, slot) in slots.iter_mut().enumerate().take(cap) {
                        let Some(s) = slot.as_mut().filter(|s| {
                            s.step == 0 && s.pf_pos == 0 && s.slot_prefix_keys.is_none()
                        }) else {
                            continue;
                        };
                        if e.packed_slot_ready(i) {
                            continue;
                        }
                        if let Some(keys) = speech_prefix_keys(s) {
                            match e.reuse_shared_slot_prefix(i, &keys) {
                                Ok(rows) => {
                                    s.resume = rows;
                                    s.slot_prefix_keys = Some((e.slot_prefix_epoch(), keys));
                                }
                                Err(error) => {
                                    note_fault(&mut tick_fault, &error);
                                    fail_slot(slot, &arena, error);
                                    e.retire_slot(i, false);
                                }
                            }
                        } else {
                            e.forget_slot_prefix(i);
                        }
                    }
                }
                let pack_t = packlog::on().then(Instant::now);
                let (pack_live, pack_prefilling) = if pack_t.is_some() {
                    let live = slots.iter().take(cap).flatten();
                    (live.clone().count(), live.filter(|s| s.step == 0).count())
                } else {
                    (0, 0)
                };
                // The unified token batch decodes `feeds` inside the prefill pass and clears
                // them; the rung controller still owes that step its progress.
                let feeds_before = decode_feed_extent(&feeds);
                let mut unified_progress = None;
                // A depth stage that cannot pack samples each prompt's first frame in serial
                // prefill's tail (`gpu_prefill_advance`).
                if e.pf_batch_enabled()
                    && (!e.has_depth_stage() || gpu_depth_packs(&*e, &slots, cap))
                {
                    let compact = e.pf_compact()
                        && (e.row_decode_rungs().next().is_some()
                            || !(e.packed_depth_enabled()
                                && depth_cached_tails(
                                    &slots,
                                    cap,
                                    |i| e.packed_slot_ready(i),
                                    |token| e.depth_prompt_tail_can_decode(token),
                                )));
                    let mut completed = std::mem::take(&mut obs.host.prefill_tokens);
                    completed.clear();
                    let mut dev_sampled = false;
                    if obs.host.ride.needs_ladder() {
                        obs.host.ride.set_ladder(&e.pf_bucket_ladder());
                    }
                    if obs.host.ride.needs_widths() {
                        let widths: Vec<usize> = e
                            .effective_decode_rungs()
                            .iter()
                            .map(|&w| w as usize)
                            .collect();
                        obs.host.ride.set_widths(&widths);
                    }
                    if let Some(f) = gpu_prefill_batched_pass(
                        &mut *e,
                        &mut slots,
                        cap,
                        &arena,
                        feeds.is_empty(),
                        compact,
                        co_scheduled,
                        &mut completed,
                        &mut feeds,
                        &mut obs.host.token_batch_tokens,
                        &mut dev_sampled,
                        &mut obs.host.ride,
                        aging,
                        obs.host.queued_prefill_rows,
                        &mut obs.host.ride_spans,
                        &model_metrics,
                        &policy,
                    ) {
                        if tick_fault.is_none() {
                            tick_fault = Some(f);
                        }
                    } else if feeds.is_empty() {
                        unified_progress = feeds_before.and_then(|extent| {
                            Some(DecodeProgress {
                                extent,
                                steps: std::num::NonZeroUsize::new(1)?,
                                plain: false,
                            })
                        });
                    }
                    let mut guided: smallvec::SmallVec<[usize; 8]> = Default::default();
                    if let Err(err) = gpu_batch_logprobs(
                        &mut *e,
                        completed
                            .iter()
                            .enumerate()
                            .map(|(row, &(i, token))| (row, i, token)),
                        &mut slots,
                    ) {
                        tracing::warn!(error = %err, "gpu: batched logprob stats failed; per-row path");
                    }
                    for (row, &(i, token)) in completed.iter().enumerate() {
                        // A speech prompt's last row: stage its position base; a CFG member's logits
                        // wait in its owner until both members have their row.
                        match gpu_speech_prompt_done(&mut *e, &mut slots, row, i) {
                            Ok(None) => continue,
                            Ok(Some((owner, true))) => {
                                guided.push(owner);
                                continue;
                            }
                            Ok(Some((_, false))) => {}
                            Err(err) => {
                                note_fault(&mut tick_fault, &err);
                                if let Some(owner) = pack_owner(&slots, i) {
                                    fail_slot(&mut slots[owner], &arena, err);
                                }
                                continue;
                            }
                        }
                        let was_dev = dev_sampled
                            && slots[i]
                                .as_ref()
                                .and_then(|s| dev_row_spec(s, e.dev_penalty()))
                                .is_some();
                        gpu_finish_and_emit_token(
                            &mut *e,
                            row,
                            i,
                            &mut slots[i],
                            &arena,
                            bundle,
                            token,
                            was_dev,
                            &mut tokens_this_tick,
                            stop.as_slice(),
                            &mut tick_fault,
                            &mut disconnected,
                        );
                    }
                    guided.dedup();
                    for owner in guided {
                        let Some(slot) = slots[owner].as_mut() else {
                            continue;
                        };
                        if slot.step != 0 || !packed_prompt_done(&slots, owner, 0) {
                            continue;
                        }
                        let token = cfg_draw(slots[owner].as_mut().expect("checked Some"));
                        disconnected[owner] |= gpu_emit_slot_token(
                            &mut slots[owner],
                            &arena,
                            bundle,
                            token,
                            &mut tokens_this_tick,
                            stop.as_slice(),
                        );
                    }
                    obs.host.prefill_tokens = completed;
                    if let Some((_, m)) = &spec_metrics {
                        gpu_emit_ride_verdicts(
                            &mut *e,
                            &mut slots,
                            &mut obs.host,
                            m,
                            &arena,
                            bundle,
                            stop.as_slice(),
                            &mut tokens_this_tick,
                            &mut disconnected,
                        );
                    }
                    if !compact {
                        if e.has_depth_stage() {
                            let failed = {
                                let seeds =
                                    depth_seed_rows(&slots, cap, |i| e.packed_slot_ready(i));
                                e.fish_seed_slots(&seeds).err().map(|err| {
                                    let owners: smallvec::SmallVec<[usize; 32]> =
                                        seeds.iter().map(|s| s.0).collect();
                                    (err, owners)
                                })
                            };
                            if let Some((err, owners)) = failed {
                                note_fault(&mut tick_fault, &err);
                                let msg = err.to_string();
                                for i in owners {
                                    fail_slot(&mut slots[i], &arena, fanout_err(&err, &msg));
                                    e.retire_slot(i, false);
                                }
                            }
                        }
                        for i in 0..slots.len().min(cap) {
                            let Some(s) = slots[i].as_ref() else { continue };
                            if s.step != 0 {
                                continue;
                            }
                            let n = s.prompt_ids.len();
                            if n == 0 {
                                fail_slot(
                                    &mut slots[i],
                                    &arena,
                                    crate::RuntimeError::Rejected("empty prompt".into()),
                                );
                                continue;
                            }
                            if !e.packed_slot_ready(i)
                                || s.pf_pos + 1 != n
                                || !packed_prompt_done(&slots, i, 1)
                            {
                                continue; // still mid-prefill
                            }
                            if s.respond.is_closed() {
                                disconnected[i] = true;
                                if s.pf_pos > 0 {
                                    model_metrics
                                        .serving
                                        .prefix_published_on_abort
                                        .fetch_add(1, Ordering::Relaxed);
                                }
                                let discarded = s.prompt_ids.len().saturating_sub(s.pf_pos);
                                if discarded > 0 {
                                    model_metrics
                                        .serving
                                        .prefill_tokens_discarded_on_abort
                                        .fetch_add(discarded as u64, Ordering::Relaxed);
                                }
                                e.retire_slot(i, true);
                                if let Some(taken) = slots[i].take() {
                                    release_kv(&arena, taken.kv);
                                }
                                continue;
                            }
                            let last = *s.prompt_ids.last().expect("n >= 1");
                            let pair = s.cfg.is_some();
                            // The decode launch embeds the last prompt row at its position base.
                            if let Some(base) = s.speech.as_ref().and_then(|sp| sp.pos_base) {
                                let written =
                                    [i, i + 1][..1 + pair as usize].iter().try_for_each(|&row| {
                                        e.write_tensor_ordered(
                                            "in.pos_base",
                                            (row * 4) as u64,
                                            &base.to_le_bytes(),
                                        )
                                    });
                                if let Err(err) = written {
                                    note_fault(&mut tick_fault, &err);
                                    fail_slot(&mut slots[i], &arena, err);
                                    continue;
                                }
                            }
                            // A depth row's decode embeds the withheld row from `in.fish.dcodes`.
                            if s.speech.as_ref().is_some_and(|sp| sp.depth.is_some()) {
                                let sp = s.speech.as_deref().expect("checked Some");
                                let initialized =
                                    sp.depth.and_then(|d| d.maya2).map_or(Ok(()), |plan| {
                                        e.maya2_bind(i, plan, sp.maya2_memory.as_ref())
                                    });
                                if let Err(err) = initialized {
                                    note_fault(&mut tick_fault, &err);
                                    fail_slot(&mut slots[i], &arena, err);
                                    continue;
                                }
                            }
                            if let Some((epoch, keys)) =
                                slots[i].as_mut().and_then(|s| s.slot_prefix_keys.take())
                            {
                                e.keep_slot_prefix(i, epoch, keys);
                            }
                            feeds.push((i, last));
                            if pair {
                                feeds.push((i + 1, last));
                            }
                        }
                    }
                } else {
                    // Prefill pass — chunk-interleaved continuous batching. With live
                    // decoders, at most ONE capped prefill chunk runs per tick, so a
                    // mid-decode arrival stalls the running streams by one chunk (not one
                    // whole prompt); the decode launch below runs between chunks. With no
                    // decoders live, stop once a request becomes ready for decode,
                    // unless the caller explicitly defers decode.
                    let prefilling_slots = slots
                        .iter()
                        .take(cap)
                        .flatten()
                        .filter(|s| s.needs_prefill())
                        .count();
                    let cap_rows = if co_scheduled {
                        co_sched_prefill_rows(e.pf_max_rows(), pf_interleave_rows())
                    } else if feeds.is_empty()
                        && prefilling_slots <= 1
                        && obs.host.queued_prefill_rows == 0
                    {
                        usize::MAX
                    } else {
                        pf_interleave_rows()
                    };
                    // Short serial-only prompts (speech) share one tick up to the interleave budget:
                    // nothing packs them, and one per tick leaves the decode batch starved.
                    let mut serial_rows = 0usize;
                    loop {
                        let Some(i) = (0..slots.len().min(cap))
                            .filter(|&i| slots[i].as_ref().is_some_and(|s| s.needs_prefill()))
                            .min_by_key(|&i| slots[i].as_ref().map(|s| (s.class, s.arrived)))
                        else {
                            break;
                        };
                        // Client gone mid-prefill (chunks span ticks now) — don't spend
                        // launches building KV for a dead stream.
                        if slots[i]
                            .as_ref()
                            .map(|s| s.respond.is_closed())
                            .unwrap_or(false)
                        {
                            disconnected[i] = true;
                            if let Some(s) = slots[i].as_ref() {
                                if s.pf_pos > 0 {
                                    model_metrics
                                        .serving
                                        .prefix_published_on_abort
                                        .fetch_add(1, Ordering::Relaxed);
                                }
                                let discarded = s.prompt_ids.len().saturating_sub(s.pf_pos);
                                if discarded > 0 {
                                    model_metrics
                                        .serving
                                        .prefill_tokens_discarded_on_abort
                                        .fetch_add(discarded as u64, Ordering::Relaxed);
                                }
                            }
                            e.retire_slot(i, true);
                            if let Some(taken) = slots[i].take() {
                                release_kv(&arena, taken.kv);
                            }
                            continue;
                        }
                        let slot_opt = &mut slots[i];
                        // §TTFT (CUDA arm): queue = submit -> this tick; prefill = the chunk call.
                        if crate::obs::ttft::on() {
                            if let Some(sr) = slot_opt.as_ref() {
                                if sr.pf_pos == 0 {
                                    crate::obs::ttft::QUEUE
                                        .add(sr.arrived.elapsed().as_nanos() as u64);
                                }
                            }
                        }
                        let t_pf = std::time::Instant::now();
                        let (serial, pf_before) = slot_opt
                            .as_ref()
                            .map_or((false, 0), |s| (s.serial_prefill(), s.pf_pos));
                        let res = gpu_prefill_advance(
                            &mut *e,
                            i,
                            slot_opt.as_mut().expect("checked Some"),
                            cap_rows,
                        );
                        crate::obs::ttft::PREFILL.add(t_pf.elapsed().as_nanos() as u64);
                        match res {
                            Ok(Some(token)) => {
                                tracing::debug!(token, slot = i, step = 0usize, "gpu: token");
                                // Detok + channel send, timed like the AMD arm: the
                                // old `add(0)` counted a sample with zero time, so
                                // the CUDA TTFT dump reported a confident 0.000 ms
                                // for this phase and rolled the real cost into
                                // UNACCOUNTED. Gated like the QUEUE site above.
                                let t_tok = crate::obs::ttft::on().then(std::time::Instant::now);
                                disconnected[i] |= handle_produced_token(
                                    slot_opt,
                                    &arena,
                                    bundle,
                                    token,
                                    1,
                                    &mut tokens_this_tick,
                                    Some(stop.as_slice()),
                                );
                                if let Some(t) = t_tok {
                                    crate::obs::ttft::FIRST_TOK.add(t.elapsed().as_nanos() as u64);
                                }
                            }
                            Ok(None) => {
                                // Mid-prefill: the frontier advanced one chunk.
                            }
                            Err(err) => {
                                tracing::warn!(
                                    slot = i,
                                    error = %err,
                                    error_code = ?err.device_code(),
                                    fatal = err.is_fatal(),
                                    model = bundle.network(),
                                    "gpu: prefill failed"
                                );
                                note_fault(&mut tick_fault, &err);
                                fail_slot(slot_opt, &arena, err);
                            }
                        }
                        if serial {
                            serial_rows += slot_opt
                                .as_ref()
                                .map_or(usize::MAX, |s| s.pf_pos.saturating_sub(pf_before));
                        }
                        if co_scheduled
                            || (gpu_prefill_should_yield(
                                !feeds.is_empty(),
                                defer_decode,
                                slot_opt.as_ref(),
                            ) && !(serial && serial_rows < pf_interleave_rows()))
                        {
                            // New decoders join next tick; their first token was already emitted.
                            break;
                        }
                    }
                }

                let pack_prefill_ns = pack_t.map(|t| t.elapsed().as_nanos() as u64).unwrap_or(0);
                let pack_had_feeds = !feeds.is_empty();
                let mut decode_progress = unified_progress;
                let dec_t = packlog::on().then(Instant::now);

                // One batched decode launch for every slot already past prefill. The
                // token buffer round-trips through `obs.host.slot_tokens` so the
                // per-tick hot path allocates nothing.
                if !feeds.is_empty() {
                    let mut toks = std::mem::take(&mut obs.host.slot_tokens);
                    // Bounded device multi-step (plan stage 5): when enabled and EVERY
                    // fed row uses unmodified greedy logits (the device advance uses the argmax
                    // token), run a K-token quantum with one host sync and stream up to
                    // K tokens per row, stopping a row as soon as handle_produced_token
                    // frees it (mid-quantum EOS — extra device tokens past the stop
                    // are discarded). Remaining output budgets cap K. Any sampling adjustment
                    // falls through to the per-token path below.
                    // Speculation runs only in pure decode ticks with nobody queued (their
                    // prefill comes first), on a drained pipeline.
                    let spec_plan = match &spec_metrics {
                        Some((limits, m)) if spec_open => {
                            let plan = gpu_spec_plan(&*e, &feeds, &slots, &mut obs.host, limits);
                            if plan.is_none() {
                                m.serving
                                    .spec
                                    .skip(crate::obs::serving::SpecSkip::PolicyNoGain);
                            }
                            plan
                        }
                        _ => None,
                    };
                    let mut spec_ran = false;
                    if let Some(plan) = spec_plan {
                        if e.pipe_busy() {
                            let mut done = std::mem::take(&mut obs.host.pipe_tokens);
                            match e.pipe_drain(&mut done) {
                                Ok(()) => {
                                    for &(i, token) in &done {
                                        if slots[i].is_some() {
                                            disconnected[i] |= gpu_emit_slot_token(
                                                &mut slots[i],
                                                &arena,
                                                bundle,
                                                token,
                                                &mut tokens_this_tick,
                                                stop.as_slice(),
                                            );
                                        }
                                    }
                                }
                                Err(err) => {
                                    note_fault(&mut tick_fault, &err);
                                    fail_feeds(&mut slots, &feeds, &arena, &err);
                                }
                            }
                            obs.host.pipe_tokens = done;
                            feeds = gpu_decode_feeds(&slots, cap);
                        }
                        if let (false, Some((_, metrics))) = (feeds.is_empty(), &spec_metrics) {
                            spec_ran = gpu_spec_tick(
                                &mut *e,
                                plan,
                                &feeds,
                                &mut slots,
                                &mut obs.host,
                                metrics,
                                &arena,
                                bundle,
                                stop.as_slice(),
                                &mut tokens_this_tick,
                                &mut tick_fault,
                                &mut disconnected,
                            );
                            if spec_ran {
                                decode_progress = completed_decode(&feeds, 1)
                                    .map(|p| DecodeProgress { plain: false, ..p });
                            }
                        } else {
                            spec_ran = true;
                        }
                    }
                    let use_pipe = !spec_ran && e.pipe_enabled() && gpu_pipe_rows(&feeds, &slots);
                    // Device-sampleable rows ride the quantum too when the sampler is loaded:
                    // `plow_sample` runs between each decode and advance.
                    let sampled_multi = e.multistep_sampling();
                    let pen = e.dev_penalty();
                    let use_multi = !use_pipe
                        && steps > 1
                        && e.multistep_quantum().is_some()
                        && feeds.iter().all(|&(i, _)| {
                            slots[i]
                                .as_ref()
                                .map(|s| {
                                    // A CFG pair rides one step per tick: K=8 vs 1 lost Chatterbox c16
                                    // 17.25 vs 18.75 aps (the quantum overshoots the stop and delays
                                    // prefill and first-chunk renders).
                                    if s.cfg.is_some() {
                                        return false;
                                    }
                                    !s.plain_decode()
                                        && (gpu_argmax_eligible(&s.gen.params)
                                            || (sampled_multi && dev_sample_spec(s, pen).is_some()))
                                })
                                .unwrap_or(true)
                        });
                    if spec_ran {
                    } else if use_pipe {
                        // Look ahead only while every row owes a token past the one this tick
                        // completes; a stop the host cannot foresee costs one discarded step.
                        let lookahead = feeds.iter().all(|&(i, _)| {
                            slots[i].as_ref().is_some_and(|s| {
                                s.gen.max_tokens.max(1).saturating_sub(s.step) >= 2
                                    && s.chain_left() >= 2
                            })
                        });
                        let mut done = std::mem::take(&mut obs.host.pipe_tokens);
                        let t_call = crate::obs::host::on().then(Instant::now);
                        let t_step = Instant::now();
                        match e.pipe_step(&feeds, lookahead, &mut done) {
                            Ok(()) => {
                                if let Some(p) = obs.host.spec.as_mut() {
                                    p.observe_step(
                                        feeds.len(),
                                        t_step.elapsed().as_secs_f64() * 1e3,
                                    );
                                }
                                let t_emit =
                                    host_engine_call(t_call, feeds.len(), tokens_this_tick);
                                decode_progress = completed_decode(&feeds, 1);
                                for &(i, token) in &done {
                                    if slots[i].is_none() {
                                        continue;
                                    }
                                    tracing::debug!(token, slot = i, "gpu: token (pipelined)");
                                    disconnected[i] |= gpu_emit_slot_token(
                                        &mut slots[i],
                                        &arena,
                                        bundle,
                                        token,
                                        &mut tokens_this_tick,
                                        stop.as_slice(),
                                    );
                                }
                                host_emit_done(t_emit, tokens_this_tick);
                            }
                            Err(err) => {
                                tracing::warn!(
                                    error = %err,
                                    error_code = ?err.device_code(),
                                    fatal = err.is_fatal(),
                                    fed = feeds.len(),
                                    model = bundle.network(),
                                    "gpu: pipelined decode failed"
                                );
                                note_fault(&mut tick_fault, &err);
                                fail_feeds(&mut slots, &feeds, &arena, &err);
                            }
                        }
                        obs.host.pipe_tokens = done;
                    } else if use_multi {
                        let remaining = feeds
                            .iter()
                            .filter_map(|&(i, _)| slots[i].as_ref())
                            .map(|slot| {
                                slot.gen
                                    .max_tokens
                                    .max(1)
                                    .saturating_sub(slot.step)
                                    .min(slot.chain_left())
                            })
                            .min()
                            .unwrap_or(1);
                        let requested = multistep_requested(
                            remaining,
                            steps as usize,
                            e.multistep_quantum().unwrap_or(1),
                        );
                        let quantum = requested.min(e.multistep_quantum().unwrap_or(1));
                        let mut specs: Vec<crate::exec::gpu::DevSample> = Vec::new();
                        let mut draws: Vec<f32> = Vec::new();
                        for &(i, _) in &feeds {
                            if let Some(spec) =
                                slots[i].as_ref().and_then(|s| dev_sample_spec(s, pen))
                            {
                                if specs.is_empty() {
                                    specs = vec![crate::exec::gpu::DevSample::greedy(); e.batch()];
                                    draws = vec![0.0; e.batch() * quantum];
                                }
                                specs[i] = spec;
                                let slot = slots[i].as_ref().expect("fed slot");
                                for k in 0..quantum {
                                    draws[i * quantum + k] = slot_rng01_at(slot, k);
                                }
                            }
                        }
                        let rng =
                            |b: usize, k: usize| draws.get(b * quantum + k).copied().unwrap_or(0.0);
                        let sample = (!specs.is_empty())
                            .then_some((specs.as_slice(), &rng as &dyn Fn(usize, usize) -> f32));
                        let staged = gpu_pen_sync(&mut *e, &mut slots, feeds.iter().map(|f| f.0));
                        let t_call = crate::obs::host::on().then(Instant::now);
                        let t_step = Instant::now();
                        let cut = || quantum_cut.fire();
                        let cut = quantum_cut
                            .turn
                            .is_some()
                            .then_some(&cut as &dyn Fn() -> bool);
                        let res = staged.and_then(|()| {
                            e.multi_step_sampled_at_most(&feeds, requested, sample, cut, &mut toks)
                        });
                        match res {
                            Ok(k) => {
                                obs.host.ride.observe_step(
                                    feeds.len(),
                                    t_step.elapsed().as_secs_f64() * 1e3 / k.max(1) as f64,
                                );
                                gpu_pen_counted(&*e, &mut slots, feeds.iter().map(|f| f.0), k);
                                let t_emit =
                                    host_engine_call(t_call, feeds.len(), tokens_this_tick);
                                decode_progress = completed_decode(&feeds, k);
                                for (ri, &(i, _)) in feeds.iter().enumerate() {
                                    for s in 0..k {
                                        if slots[i].is_none() {
                                            break; // row stopped earlier this quantum
                                        }
                                        let token = toks[ri * k + s];
                                        tracing::debug!(token, slot = i, "gpu: token (multi-step)");
                                        disconnected[i] |= gpu_emit_slot_token(
                                            &mut slots[i],
                                            &arena,
                                            bundle,
                                            token,
                                            &mut tokens_this_tick,
                                            stop.as_slice(),
                                        );
                                    }
                                }
                                host_emit_done(t_emit, tokens_this_tick);
                            }
                            Err(err) => {
                                tracing::warn!(
                                    error = %err,
                                    error_code = ?err.device_code(),
                                    fatal = err.is_fatal(),
                                    fed = feeds.len(),
                                    model = bundle.network(),
                                    "gpu: multi-step failed"
                                );
                                note_fault(&mut tick_fault, &err);
                                fail_feeds(&mut slots, &feeds, &arena, &err);
                            }
                        }
                    } else {
                        // Device sampling (plan stage 4): when the engine has a sampler,
                        // build a batch-wide spec array so eligible temperature>0 rows are
                        // sampled on-device (token lands in in.ids, no vocab-row D2H); a
                        // row is device-sampled iff temp>0 with no penalties/logit-bias
                        // (those still need the host path). `dev_sampled` marks which rows
                        // must NOT be host-resampled afterwards.
                        let dev_specs: Option<Vec<crate::exec::gpu::DevSample>> =
                            if e.dev_sample_enabled() {
                                let cap = e.batch();
                                let mut v = vec![crate::exec::gpu::DevSample::greedy(); cap];
                                for &(i, _) in &feeds {
                                    if let Some(slot) = slots[i].as_ref() {
                                        if let Some(spec) = dev_sample_spec(slot, pen) {
                                            v[i] = spec;
                                        }
                                    }
                                }
                                Some(v)
                            } else {
                                None
                            };
                        let t_call = crate::obs::host::on().then(Instant::now);
                        let t_step = Instant::now();
                        let staged = gpu_pen_sync(&mut *e, &mut slots, feeds.iter().map(|f| f.0));
                        // Every fed row's token is its depth stage's draw: the step's own tokens
                        // stay on the device and the depth launch's synchronize is the tick's one.
                        let unread = e.depth_packs()
                            && feeds.iter().all(|&(i, _)| {
                                slots[i].as_ref().is_some_and(|s| {
                                    s.cfg.is_none()
                                        && s.speech.as_ref().is_some_and(|sp| sp.depth.is_some())
                                })
                            });
                        let step_res = staged.and_then(|()| {
                            if unread {
                                e.step_slots_unread(&feeds, &mut toks)
                            } else {
                                e.step_slots_sampled(&feeds, dev_specs.as_deref(), &mut toks)
                            }
                        });
                        match step_res {
                            Ok(()) => {
                                // An unread step is timed with its depth launch, below.
                                let observe =
                                    |obs: &mut crate::exec::host::HostExecutor, ms: f64| {
                                        obs.ride.observe_step(feeds.len(), ms);
                                        if let Some(p) = obs.spec.as_mut() {
                                            p.observe_step(feeds.len(), ms);
                                        }
                                    };
                                if !unread {
                                    observe(&mut obs.host, t_step.elapsed().as_secs_f64() * 1e3);
                                }
                                if dev_specs.is_some() && !unread {
                                    gpu_pen_counted(&*e, &mut slots, feeds.iter().map(|f| f.0), 1);
                                }
                                let t_emit =
                                    host_engine_call(t_call, feeds.len(), tokens_this_tick);
                                decode_progress = completed_decode(&feeds, 1);
                                let depth = e.has_depth_stage();
                                if let Err(mut err) = depth
                                    .then(|| {
                                        gpu_depth_frames(&mut *e, &feeds, &mut slots, &mut toks)
                                    })
                                    .unwrap_or(Ok(()))
                                {
                                    if unread {
                                        // The unread step's staging is free only once it retires.
                                        if let Err(drain) = e.sync_stream() {
                                            err = e.quarantine_unretired(if err.is_fatal() {
                                                &err
                                            } else {
                                                &drain
                                            });
                                            quarantine_tick_resources(
                                                &mut slots,
                                                (eng.clone(), arena.clone()),
                                                &err,
                                            );
                                        }
                                    }
                                    note_fault(&mut tick_fault, &err);
                                    fail_feeds(&mut slots, &feeds, &arena, &err);
                                } else if unread {
                                    observe(&mut obs.host, t_step.elapsed().as_secs_f64() * 1e3);
                                }
                                let cfg_drawn =
                                    match gpu_cfg_draws(&mut *e, &feeds, &mut slots, &mut toks) {
                                        Ok(drawn) => drawn,
                                        Err(err) => {
                                            note_fault(&mut tick_fault, &err);
                                            fail_feeds(&mut slots, &feeds, &arena, &err);
                                            false
                                        }
                                    };
                                if let Err(err) = gpu_batch_logprobs(
                                    &mut *e,
                                    feeds.iter().zip(toks.iter()).map(|(&(i, _), &t)| (i, i, t)),
                                    &mut slots,
                                ) {
                                    tracing::warn!(error = %err, "gpu: batched logprob stats failed; per-row path");
                                }
                                for (&(i, _), &argmax_tok) in feeds.iter().zip(toks.iter()) {
                                    let slot_opt = &mut slots[i];
                                    // A depth slot's token is the depth stage's cb0 draw (its frame).
                                    let was_dev = depth
                                        && slot_opt.as_ref().is_some_and(|s| {
                                            s.speech.as_ref().is_some_and(|sp| sp.depth.is_some())
                                        })
                                        || cfg_drawn
                                            && slot_opt.as_ref().is_some_and(|s| s.cfg.is_some())
                                        || dev_specs
                                            .as_ref()
                                            .map(|_| {
                                                slot_opt.as_ref().map_or(false, |s| {
                                                    dev_sample_spec(s, pen).is_some()
                                                })
                                            })
                                            .unwrap_or(false);
                                    gpu_finish_and_emit_token(
                                        &mut *e,
                                        i,
                                        i,
                                        slot_opt,
                                        &arena,
                                        bundle,
                                        argmax_tok,
                                        was_dev,
                                        &mut tokens_this_tick,
                                        stop.as_slice(),
                                        &mut tick_fault,
                                        &mut disconnected,
                                    );
                                }
                                host_emit_done(t_emit, tokens_this_tick);
                            }
                            Err(err) => {
                                // The batched launch failed — every fed slot loses.
                                tracing::warn!(
                                    error = %err,
                                    error_code = ?err.device_code(),
                                    fatal = err.is_fatal(),
                                    fed = feeds.len(),
                                    model = bundle.network(),
                                    "gpu: decode launch failed"
                                );
                                note_fault(&mut tick_fault, &err);
                                fail_feeds(&mut slots, &feeds, &arena, &err);
                            }
                        }
                    }
                    obs.host.slot_tokens = toks;
                }
                if let Some(dt) = dec_t {
                    let decode_ns = dt.elapsed().as_nanos() as u64;
                    packlog::tick(
                        pack_prefill_ns,
                        decode_ns,
                        did_prefill,
                        feeds.len(),
                        decode_progress.map_or(0, |p| p.steps.get()),
                        tokens_this_tick,
                        pack_live,
                        pack_prefilling,
                    );
                    packlog::record(
                        pack_prefill_ns,
                        decode_ns,
                        did_prefill,
                        pack_had_feeds,
                        feeds.len(),
                    );
                }
                return (
                    slots,
                    bufs,
                    obs,
                    tokens_this_tick,
                    did_prefill,
                    tick_fault,
                    decode_progress,
                );
            })();
            let mut result = result;
            for (slot, request) in result.0.iter().enumerate().take(e.batch()) {
                if request.is_none() && slot_free(&result.0, slot) {
                    if disconnected[slot] {
                        e.note_disconnect(slot);
                    }
                    // A P/D prefill job just finished: its KV leaves before the slot retires.
                    if let Some(sink) = result.2.pd_exports.get_mut(slot).and_then(Option::take) {
                        if result.5.is_none() && sink.wanted() {
                            if let Err(error) = gpu_export_slot(&mut *e, slot, &sink) {
                                note_fault(&mut result.5, &error);
                            }
                        }
                    }
                    e.retire_slot(slot, result.5.is_none() && !disconnected[slot]);
                }
            }
            // Drop the observer clones so a fault that drops a slot also ends its handoff.
            result.2.pd_exports.clear();
            return result;
        }

        // gfx950: B independent sequence slots, one decode dispatch for all of
        // them. Mux slot `i` IS engine slot `i`, so no owner map is needed —
        // the engine's slot table and this one are the same indices.
        //
        // A packet-bound mixed program can advance prefill and decode together.
        // Otherwise, a tick runs one isolated/packed prefill submission followed
        // by bounded decode. Those separate programs share scratch and run sequentially.
        //
        // Irrefutable in an hsa-only build (the enum then has one variant) and
        // refutable alongside `cuda` — the same arm has to compile as both.
        // Single-sequence engines (gfx950, CPU) share one tick body through
        // `SeqEngine`; the packed/multistep branches are AMD-only and the CPU
        // engine declines them (`None`), falling to whole-prompt prefill + step.
        #[cfg(any(feature = "hsa", feature = "cpu", feature = "cuda"))]
        if let Some(e) = guard.seq_engine_mut() {
            e.bind_engine_thread();
            let stop = Arc::clone(e.stop_ids());
            let b = e.batch();
            // CUDA retires every free slot after its tick; here only who frees one says so.
            left.iter().filter(|&&i| i < b).for_each(|&i| e.release(i));
            let mut pd_exports = if slots.iter().flatten().any(|s| s.export.is_some()) {
                slots
                    .iter()
                    .take(b)
                    .map(|s| {
                        let s = s.as_ref()?;
                        Some((Arc::clone(s.export.as_ref()?), s.prompt_ids.len() as u32))
                    })
                    .collect::<Vec<_>>()
            } else {
                Vec::new()
            };
            obs.pd_import_work |=
                seq_seat_imports(e, &mut slots, &arena, bundle, &stop, &mut tick_fault);

            // `capacity` is `batch()`, so this is only reachable on a mismatch;
            // a loud rejection beats a hang.
            for slot_opt in slots.iter_mut().skip(b) {
                if let Some(taken) = slot_opt.take() {
                    tracing::warn!("amd: slot past engine batch rejected");
                    release_kv(&arena, taken.kv);
                    let _ =
                        taken
                            .respond
                            .try_send(StreamChunk::Err(crate::RuntimeError::Rejected(format!(
                                "AMD engine serves {b} sequence slots"
                            ))));
                }
            }

            // Client gone — don't spend a launch on a dead stream, and free its
            // engine slot so the next arrival can have it.
            for i in 0..b.min(slots.len()) {
                if slots[i]
                    .as_ref()
                    .map(|s| s.respond.is_closed())
                    .unwrap_or(false)
                {
                    if let Some(taken) = slots[i].take() {
                        release_kv(&arena, taken.kv);
                    }
                    seq_release_slot(e, i, &mut pd_exports, &mut tick_fault);
                }
            }

            // The gfx950 engine samples on device and the host never sees the
            // logit row, so there is no host resample to apply — every token is
            // the device argmax. Say so ONCE rather than let a `temperature`
            // the caller set be silently discarded: greedy output that claims to
            // be sampled is the failure mode worth being loud about.
            if e.samples() {
                let waiting = slots.iter_mut().enumerate().take(b);
                for (i, slot) in waiting.filter_map(|(i, s)| Some((i, s.as_mut()?))) {
                    if slot.needs_prefill() && slot.pf_pos == 0 {
                        e.expect_history(i, slot.gen.history);
                        e.first_draws(i, slot_draws_ahead(slot));
                    }
                }
            } else if !e.host_sampling()
                && slots
                    .iter()
                    .flatten()
                    .any(|s| s.gen.params.temperature > 0.0)
            {
                static WARNED: std::sync::Once = std::sync::Once::new();
                WARNED.call_once(|| {
                    tracing::warn!(
                        "amd: temperature > 0 requested, but this packet keeps no host logits \
                         row and the engine samples greedily on device — serving the argmax. \
                         Penalties, top_p, top_k and logit_bias are ignored."
                    );
                });
            }

            // ONE prefill chunk per tick, oldest pending request first. Slot
            // indices are reused, so index order can starve an older high slot
            // when short requests repeatedly refill lower slots.
            //
            // PREFILL AND DECODE NOW SHARE THE TICK. This arm used to `return`,
            // which made a tick EITHER a prefill OR a decode and meant every
            // live decode stream stalled for the whole of someone else's
            // prefill — measured 49.3 tok/s through `serve` at concurrency 16
            // against 91.3 from the same packet under `amd-bench`, and TTFT
            // 3.3 s because N arrivals serialise into N prefill-only ticks.
            //
            // Falling through instead costs nothing and needs no kernel change,
            // and the ordering is what makes it sound:
            //
            //   * The prefill runs FIRST, so by the time `feeds` is built the
            //     new slot's first token is already in `out_ids` and it decodes
            //     in the same tick rather than waiting for the next one.
            //   * `prefill_slot` rebases the KV table onto the slot and restores
            //     base 0 before returning, and `decode_step_batched` refuses a
            //     non-zero base — so the decode below cannot run rebased.
            //   * The two programs share `in.ids`/`in.pos`/`in.kvlen` and the
            //     `act.*` scratch, which is safe ONLY because they alternate
            //     rather than overlap: each phase fully re-stages its own inputs
            //     (`seed_ids` + `decode_prepare_batched` on one side,
            //     `prefill_prepare` on the other) before it reads them.
            //
            // The separate prefill/decode fallback runs sequentially because it
            // shares input/activation buffers. The parked-row mask prevents a
            // mid-prefill KDA state from advancing during the decode dispatch.
            let mut did_prefill = false;
            let _tick = crate::obs::tick::begin();
            let rt = crate::config::RuntimeConfig::get();
            let slo_targets = rt.slo_targets();
            let slo_on = slo_targets.active();
            let slo_t0 = slo_on.then(Instant::now);
            let mut slo_pf_ms = 0.0f64;
            let decode_rows = slots[..b.min(slots.len())]
                .iter()
                .filter(|slot| slot.as_ref().is_some_and(|slot| slot.step > 0))
                .count();
            let has_decode = decode_rows > 0;
            let _trace = if crate::obs::tick::trace_on() {
                let (waiting, rows) = slots[..b.min(slots.len())]
                    .iter()
                    .flatten()
                    .filter(|s| s.needs_prefill())
                    .fold((0u32, 0u32), |(n, r), s| {
                        (
                            n + 1,
                            r + s.prompt_ids.len().saturating_sub(s.pf_pos) as u32,
                        )
                    });
                crate::obs::tick::trace_begin(decode_rows as u32, waiting, rows)
            } else {
                None
            };
            let tick_max = amd_prefill_tick_cap(
                has_decode || co_scheduled,
                rt.pf_defer_decode && !co_scheduled,
                rt.pf_interleave_amd(),
            );
            if slots[..b.min(slots.len())]
                .iter()
                .flatten()
                .filter(|slot| slot.needs_prefill())
                .take(2)
                .count()
                + usize::from(e.prefill_under_way())
                >= 2
            {
                for (i, slot_opt) in slots.iter_mut().enumerate().take(b) {
                    if e.resume_before_pack() {
                        if let Some(s) = slot_opt
                            .as_mut()
                            .filter(|s| s.needs_prefill() && s.pf_pos == 0 && s.resume > 0)
                        {
                            s.resume = if s.cfg.is_none() {
                                e.resume_slot(i, s.resume)
                            } else {
                                0
                            };
                            s.pf_pos = s.resume;
                            s.cached_tokens = s.resume;
                        }
                    }
                    let Some(slot) = slot_opt.as_ref().filter(|slot| slot.needs_prefill()) else {
                        continue;
                    };
                    if let Err(err) = e.prepare_packed_prefill_slot(i, &slot.prompt_ids, tick_max) {
                        note_fault(&mut tick_fault, &err);
                        if let Some(taken) = slot_opt.take() {
                            release_kv(&arena, taken.kv);
                            let _ = taken.respond.try_send(StreamChunk::Err(err));
                        }
                        seq_release_slot(e, i, &mut pd_exports, &mut tick_fault);
                    }
                }
            }
            let terminal: Vec<_> = slots
                .iter()
                .enumerate()
                .take(b)
                .filter_map(|(i, slot)| {
                    let slot = slot.as_ref()?;
                    (slot.needs_prefill() && e.terminal_prefill_ready(i, &slot.prompt_ids))
                        .then_some(i)
                })
                .collect();
            if !terminal.is_empty() {
                let feeds: Vec<_> = slots
                    .iter()
                    .enumerate()
                    .take(b)
                    .filter_map(|(i, slot)| {
                        if rt.pf_defer_decode {
                            return None;
                        }
                        let slot = slot.as_ref().filter(|s| s.parked_at.is_none())?;
                        slot.feed().map(|token| (i, token))
                    })
                    .collect();
                let result = {
                    let members: Vec<_> = terminal
                        .iter()
                        .map(|&i| {
                            (
                                i,
                                slots[i]
                                    .as_ref()
                                    .expect("terminal slot")
                                    .prompt_ids
                                    .as_slice(),
                            )
                        })
                        .collect();
                    e.finish_prefill_batch(&feeds, &members)
                };
                match result {
                    Ok(output) => {
                        e.advance_prefill_turn(*terminal.last().expect("terminal slots"));
                        tracing::debug!(
                            prefill = terminal.len(),
                            decode = feeds.len(),
                            "AMD batched prefill completion"
                        );
                        for (i, token) in output {
                            if let Some(slot) = slots[i].as_mut() {
                                if slot.needs_prefill() {
                                    slot.pf_pos = slot.prompt_ids.len();
                                }
                            }
                            let token = seq_host_token(&*e, i, &mut slots[i], token);
                            handle_produced_token(
                                &mut slots[i],
                                &arena,
                                bundle,
                                token,
                                1,
                                &mut tokens_this_tick,
                                Some(stop.as_slice()),
                            );
                            if slots[i].is_none() {
                                seq_release_slot(e, i, &mut pd_exports, &mut tick_fault);
                            }
                        }
                    }
                    Err(err) => {
                        note_fault(&mut tick_fault, &err);
                        let msg = err.to_string();
                        for i in terminal.into_iter().chain(feeds.iter().map(|&(i, _)| i)) {
                            if let Some(taken) = slots[i].take() {
                                release_kv(&arena, taken.kv);
                                let _ = taken
                                    .respond
                                    .try_send(StreamChunk::Err(fanout_err(&err, &msg)));
                            }
                            seq_release_slot(e, i, &mut pd_exports, &mut tick_fault);
                        }
                    }
                }
                return (slots, bufs, obs, tokens_this_tick, true, tick_fault, None);
            }
            // ---------------------------------------------------------------------------
            // UNIFIED TOKEN BATCH (plans/unified-token-batch.md §7).
            //
            // Placed ahead of the mixed arm and never active beside it — the engine loads one
            // route or the other. Two things differ from the mixed arm, and both are the point
            // of the route:
            //
            //  * It does NOT require a decode row. A step of one completing prompt is legal,
            //    which is what lets a prompt's first generated token come out of the launch
            //    that consumed the prompt instead of a second, decode-shaped pass.
            //  * A member may consume its prompt to the end. `token_batch_prefill_rows` does
            //    not hold the last token back, and the sampled ids for prompts that finish
            //    here follow the decode feeds in `output`.
            // A live request that needs its logits row on the host (logprobs, host sampling)
            // keeps the ordinary path on an engine whose token batch keeps no logits row for the
            // tokens it samples.
            if !rt.pf_defer_decode
                && !slo_on
                && e.token_batch_rows(1, 0, 1).is_some()
                && (e.token_batch_logprobs()
                    || !slots
                        .iter()
                        .take(b)
                        .flatten()
                        .any(|s| seq_needs_host_row(&*e, &s.gen.params)))
            {
                let feeds: Vec<(usize, u32)> = slots
                    .iter()
                    .enumerate()
                    .take(b)
                    .filter_map(|(i, slot)| {
                        let slot = slot.as_ref().filter(|s| s.parked_at.is_none())?;
                        (slot.step > 0).then(|| (i, slot.feed().expect("decode output")))
                    })
                    .collect();
                // A body can only pack a slot that already has a cursor, and a fresh request
                // acquires one otherwise only through the isolated path below — which a
                // prefix-cache hit would then run alone at the smallest rung that holds its
                // suffix. Seed every waiting slot first so the suffix is a candidate here.
                for (i, slot_opt) in slots.iter_mut().enumerate().take(b) {
                    if e.resume_before_pack() {
                        if let Some(s) = slot_opt
                            .as_mut()
                            .filter(|s| s.needs_prefill() && s.pf_pos == 0 && s.resume > 0)
                        {
                            s.resume = if s.cfg.is_none() {
                                e.resume_slot(i, s.resume)
                            } else {
                                0
                            };
                            s.pf_pos = s.resume;
                            s.cached_tokens = s.resume;
                        }
                    }
                    let Some(slot) = slot_opt
                        .as_ref()
                        .filter(|slot| slot.needs_prefill() && !slot.respond.is_closed())
                    else {
                        continue;
                    };
                    if e.next_prefill_rows(i).is_some() {
                        continue;
                    }
                    if let Err(err) = e.prepare_packed_prefill_slot(i, &slot.prompt_ids, tick_max) {
                        note_fault(&mut tick_fault, &err);
                        if let Some(taken) = slot_opt.take() {
                            release_kv(&arena, taken.kv);
                            let _ = taken.respond.try_send(StreamChunk::Err(err));
                        }
                        seq_release_slot(e, i, &mut pd_exports, &mut tick_fault);
                    }
                }
                // WHOLE CHUNKS ONLY, oldest first. A member's next chunk is taken as planned or
                // not at all: cutting a chunk to fit the body would run a slice of a sparse
                // 8192 step through a dense body, which at long context costs several times the
                // sparse launch it displaces. Chunks no body can hold stay with the planner arm
                // below (one isolated launch each), and never block the ones that fit.
                let capacity_for = |members: usize, rows: u32| {
                    let samples = feeds.len() + members;
                    e.token_batch_rows(samples, feeds.len(), rows as usize)
                        .map(|t| e.token_batch_prefill_capacity(t, feeds.len()).min(tick_max))
                };
                let mut candidates: Vec<(usize, Instant, u32)> = slots
                    .iter()
                    .enumerate()
                    .take(b)
                    .filter_map(|(i, slot)| {
                        let slot = slot.as_ref()?;
                        if !slot.needs_prefill() || slot.respond.is_closed() {
                            return None;
                        }
                        let rows = e.token_batch_prefill_rows(i, &slot.prompt_ids, u32::MAX);
                        let fits = rows > 0
                            && rows <= tick_max
                            && capacity_for(1, rows).is_some_and(|capacity| {
                                rows <= capacity && e.token_batch_prefill_fits(i, capacity)
                            });
                        fits.then_some((i, slot.arrived, rows))
                    })
                    .collect();
                let (rotate, turn) = (rt.pf_rotate(), e.prefill_turn());
                candidates.sort_by_key(|&(slot, arrived, _)| {
                    let cap = b.max(1);
                    let distance = if rotate {
                        (slot + cap - turn % cap) % cap
                    } else {
                        0
                    };
                    (distance, arrived, slot)
                });
                // `leading` bounds the selection stage and is not known until the pack is
                // formed, so try the widest pack first and shrink. Assuming every member
                // completes over-counts `leading`, which under-counts the prefill capacity —
                // the safe direction: a plan that fits the assumed bucket also fits the real
                // one. The pool is the `take` oldest candidates, so shrinking drops the
                // youngest and every accepted pack is a prefix of the arrival order.
                let mut chosen: Option<(u32, Vec<(usize, u32)>)> = None;
                for take in (1..=candidates.len()).rev() {
                    let samples = feeds.len() + take;
                    let want: u32 = candidates[..take]
                        .iter()
                        .fold(0u32, |sum, c| sum.saturating_add(c.2));
                    let Some(rows) = e.token_batch_rows(samples, feeds.len(), want as usize) else {
                        continue;
                    };
                    let capacity = e
                        .token_batch_prefill_capacity(rows, feeds.len())
                        .min(tick_max);
                    let pack = amd_token_batch_pack(&candidates[..take], capacity);
                    if pack.len() != take {
                        continue;
                    }
                    // Every member must fit THIS pack's body (its attention kind and span
                    // admissibility), not only the narrower body it was vetted against alone.
                    if !pack
                        .iter()
                        .all(|&(slot, _)| e.token_batch_member_fits_body(slot, rows))
                    {
                        continue;
                    }
                    // Which prompts FINISH here decides whether the step has an output segment
                    // at all: `S = 0` means none, and this route has no way to run a body
                    // without one, so such a pack is skipped rather than staged for the engine
                    // to refuse.
                    let completing = pack
                        .iter()
                        .filter(|&&(slot, take)| {
                            let frontier = e.prefill_frontier(slot).unwrap_or(0) as u32;
                            slots[slot].as_ref().is_some_and(|s| {
                                frontier.saturating_add(take) == s.prompt_ids.len() as u32
                            })
                        })
                        .count();
                    // ADMIT ONLY A STEP THAT ACTUALLY PACKS PREFILLS.
                    //
                    // `feeds + completing > 0` is the CORRECTNESS floor: without a sampled row
                    // there is no output segment to run. Two prefill members is the policy on
                    // top of it. Decode rows do not make a lone prefill a packed-prefill step:
                    // at 70K/C20, fusing decode with one full 8192-row member was 4.5% slower
                    // than the ordinary independent paths.
                    // A lone member measured -3.5% tok/s and -35% TTFT at 512 input (Gemma-4
                    // 31B, C1): it runs a far wider rung with nothing to pack it with.
                    if feeds.len() + completing > 0 && pack.len() >= 2 {
                        chosen = Some((rows, pack));
                        break;
                    }
                }
                let mut fell_through = false;
                if let Some((rows, pack)) = chosen {
                    // `(slot, id)` pairs — the delivery shape both backends' token-batch
                    // routes share; the buffer round-trips through `obs.host` so the hot
                    // path allocates nothing.
                    let mut tokens = std::mem::take(&mut obs.host.token_batch_tokens);
                    let started = Instant::now();
                    let mut finished: Vec<usize> = Vec::new();
                    let mut result = {
                        let members: Vec<_> = pack
                            .iter()
                            .map(|&(slot, take)| {
                                (
                                    slot,
                                    slots[slot]
                                        .as_ref()
                                        .expect("token-batch member")
                                        .prompt_ids
                                        .as_slice(),
                                    take,
                                )
                            })
                            .collect();
                        e.token_batch_step(rows, &feeds, &members, &mut tokens)
                    };
                    crate::obs::ttft::PREFILL.add(started.elapsed().as_nanos() as u64);
                    if result.is_ok() {
                        // Sampled ids that are not decode feeds belong to prompts that
                        // completed in this step.
                        finished.extend(
                            tokens
                                .iter()
                                .map(|&(slot, _)| slot as usize)
                                .filter(|slot| !feeds.iter().any(|&(f, _)| f == *slot)),
                        );
                        // Members that did NOT finish keep a cursor; the ones that did have
                        // consumed their whole prompt.
                        let pending: Vec<usize> = pack
                            .iter()
                            .map(|&(slot, _)| slot)
                            .filter(|slot| !finished.contains(slot))
                            .collect();
                        match amd_packed_frontier_updates(pending, |slot| e.prefill_frontier(slot))
                        {
                            Ok(updates) => {
                                for (slot, frontier) in updates {
                                    slots[slot].as_mut().expect("token-batch member").pf_pos =
                                        frontier;
                                }
                            }
                            Err(slot) => {
                                result = Err(crate::RuntimeError::Device(format!(
                                    "token-batch prefill slot {slot} lost its cursor after dispatch"
                                )))
                            }
                        }
                    }
                    if let Some(&(slot, _)) = pack.last() {
                        e.advance_prefill_turn(slot);
                    }
                    match result {
                        Ok(()) => {
                            tracing::debug!(
                                rows,
                                decode = feeds.len(),
                                prefill = pack.len(),
                                completed = finished.len(),
                                fires = true,
                                "AMD token batch"
                            );
                            // Delivery is by LOGICAL REQUEST: each pair names the slot it
                            // belongs to, in sample order — the decode feeds first, then the
                            // prompts that completed here.
                            for &(id, token) in tokens.iter() {
                                let slot = id as usize;
                                if finished.contains(&slot) {
                                    if let Some(s) = slots[slot].as_mut() {
                                        if s.needs_prefill() {
                                            s.pf_pos = s.prompt_ids.len();
                                            s.cached_tokens = e.cached_rows(slot);
                                        }
                                    }
                                }
                                let token = seq_host_token(&*e, slot, &mut slots[slot], token);
                                handle_produced_token(
                                    &mut slots[slot],
                                    &arena,
                                    bundle,
                                    token,
                                    1,
                                    &mut tokens_this_tick,
                                    Some(stop.as_slice()),
                                );
                                if slots[slot].is_none() {
                                    seq_release_slot(e, slot, &mut pd_exports, &mut tick_fault);
                                }
                            }
                        }
                        // A REFUSAL IS NOT A FAULT. `RuntimeError::Rejected` from this route
                        // is decided before anything reaches the device and leaves host state
                        // as it was, so the tick falls through to the ordinary path — the same
                        // "selection, not truncation" rule the D-class span limit follows. A
                        // device error is a different thing and still retires the slots.
                        Err(crate::RuntimeError::Rejected(reason)) => {
                            tracing::debug!(%reason, "AMD token batch declined this tick");
                            fell_through = true;
                        }
                        Err(err) => {
                            note_fault(&mut tick_fault, &err);
                            let msg = err.to_string();
                            for i in feeds
                                .iter()
                                .map(|&(slot, _)| slot)
                                .chain(pack.iter().map(|&(slot, _)| slot))
                            {
                                if let Some(taken) = slots[i].take() {
                                    release_kv(&arena, taken.kv);
                                    let _ = taken
                                        .respond
                                        .try_send(StreamChunk::Err(fanout_err(&err, &msg)));
                                }
                                seq_release_slot(e, i, &mut pd_exports, &mut tick_fault);
                            }
                        }
                    }
                    obs.host.token_batch_tokens = tokens;
                    if !fell_through {
                        return (slots, bufs, obs, tokens_this_tick, true, tick_fault, None);
                    }
                }
            }
            // The mixed step leaves no per-slot logits row behind its decode rows.
            if has_decode
                && !rt.pf_defer_decode
                && !slo_on
                && e.mixed_step_rows(decode_rows, 1).is_some()
                && !slots
                    .iter()
                    .take(b)
                    .flatten()
                    .any(|s| seq_needs_host_row(&*e, &s.gen.params))
            {
                let mut candidates: Vec<_> = slots
                    .iter()
                    .enumerate()
                    .take(b)
                    .filter_map(|(i, slot)| {
                        let slot = slot.as_ref()?;
                        if !slot.needs_prefill() || slot.respond.is_closed() {
                            return None;
                        }
                        let rows = e.mixed_prefill_rows(i, &slot.prompt_ids, tick_max);
                        (rows > 0).then_some((i, slot.arrived, rows))
                    })
                    .collect();
                let available = candidates
                    .iter()
                    .fold(0u32, |sum, candidate| sum.saturating_add(candidate.2))
                    .min(tick_max);
                if let Some(rows) = e.mixed_step_rows(decode_rows, available as usize) {
                    let prefill_capacity = rows.saturating_sub(decode_rows as u32);
                    candidates.retain(|&(slot, _, _)| e.mixed_prefill_fits(slot, prefill_capacity));
                    let capacity = prefill_capacity.min(tick_max);
                    let pack = amd_mixed_prefill_pack(
                        candidates,
                        capacity,
                        rt.pf_rotate(),
                        e.prefill_turn(),
                        b,
                    );
                    if !pack.is_empty() {
                        let feeds: Vec<_> = slots
                            .iter()
                            .enumerate()
                            .take(b)
                            .filter_map(|(i, slot)| {
                                let slot = slot.as_ref().filter(|s| s.parked_at.is_none())?;
                                (slot.step > 0).then(|| (i, slot.feed().expect("decode output")))
                            })
                            .collect();
                        let mut tokens = std::mem::take(&mut obs.host.slot_tokens);
                        tokens.resize(feeds.len(), 0);
                        let started = Instant::now();
                        let mut result = {
                            let members: Vec<_> = pack
                                .iter()
                                .map(|&(slot, take)| {
                                    (
                                        slot,
                                        slots[slot]
                                            .as_ref()
                                            .expect("mixed member")
                                            .prompt_ids
                                            .as_slice(),
                                        take,
                                    )
                                })
                                .collect();
                            e.mixed_step(rows, &feeds, &members, &mut tokens)
                        };
                        crate::obs::ttft::PREFILL.add(started.elapsed().as_nanos() as u64);
                        if result.is_ok() {
                            match amd_packed_frontier_updates(
                                pack.iter().map(|&(slot, _)| slot),
                                |slot| e.prefill_frontier(slot),
                            ) {
                                Ok(updates) => {
                                    for (slot, frontier) in updates {
                                        slots[slot].as_mut().expect("mixed member").pf_pos =
                                            frontier;
                                    }
                                }
                                Err(slot) => {
                                    result = Err(crate::RuntimeError::Device(format!(
                                        "mixed prefill slot {slot} lost its cursor after dispatch"
                                    )))
                                }
                            }
                        }
                        e.advance_prefill_turn(pack.last().expect("mixed pack").0);
                        match result {
                            Ok(()) => {
                                tracing::debug!(
                                    decode = feeds.len(),
                                    prefill = pack.len(),
                                    rows,
                                    "AMD mixed prefill/decode launch"
                                );
                                for (row, &(slot, _)) in feeds.iter().enumerate() {
                                    handle_produced_token(
                                        &mut slots[slot],
                                        &arena,
                                        bundle,
                                        tokens[row],
                                        1,
                                        &mut tokens_this_tick,
                                        Some(stop.as_slice()),
                                    );
                                    if slots[slot].is_none() {
                                        seq_release_slot(e, slot, &mut pd_exports, &mut tick_fault);
                                    }
                                }
                            }
                            Err(err) => {
                                tracing::warn!(error = %err, error_code = ?err.device_code(), fatal = err.is_fatal(), "AMD mixed prefill/decode failed");
                                note_fault(&mut tick_fault, &err);
                                let msg = err.to_string();
                                for slot in feeds
                                    .iter()
                                    .map(|&(slot, _)| slot)
                                    .chain(pack.iter().map(|&(slot, _)| slot))
                                {
                                    if let Some(taken) = slots[slot].take() {
                                        release_kv(&arena, taken.kv);
                                        let _ = taken
                                            .respond
                                            .try_send(StreamChunk::Err(fanout_err(&err, &msg)));
                                    }
                                    seq_release_slot(e, slot, &mut pd_exports, &mut tick_fault);
                                }
                            }
                        }
                        obs.host.slot_tokens = tokens;
                        // Mixed latency includes prefill and must not train decode-rung service estimates.
                        return (slots, bufs, obs, tokens_this_tick, true, tick_fault, None);
                    }
                }
            }
            // ONE PLANNER FOR EVERY BACKEND (`crate::sched::step`, the shape of vLLM's
            // `schedule()`): decodes first, then the mid-prefill requests' spans under one step
            // budget — a pack of several requests where the backend can run one, else one
            // request's planned chunk oldest-first — then fresh admissions into an untouched
            // budget. This arm only LOWERS the plan: a pack is one `advance_packed_prefill`, a
            // single span one `prefill_chunked_at_most`, and the decodes are the batched
            // dispatch below. What the engine cannot run it refuses by name; the plan is never
            // narrowed here.
            let pf_batch = true;
            let cap = b.min(slots.len());
            let backend = e.step_backend();
            // PLOW_AMD_MIXED_RIDE_MAX: a rider row in a packed prefill launch costs about a
            // millisecond (isl1024 c128: 4-prompt pack 235 ms alone, 332 ms with ~100 riders,
            // against a 49 ms B=128 decode step), so many riders step separately instead.
            let mixed_pack = has_decode
                && !slo_on
                && e.mixed_pack_ready()
                && rt
                    .amd
                    .mixed_ride_max
                    .is_none_or(|max| decode_rows <= max as usize);
            // PLOW_PF_HOLD: while enough rows decode, fresh prompts wait for a wide pack.
            let hold = amd_pf_hold(
                rt.pf_hold().filter(|_| !slo_on),
                decode_rows,
                slots[..cap]
                    .iter()
                    .flatten()
                    .filter(|s| s.needs_prefill() && !s.respond.is_closed())
                    .map(|s| {
                        (
                            s.prompt_ids.len().saturating_sub(s.pf_pos),
                            s.pf_pos > 0,
                            s.arrived.elapsed().as_secs_f64() * 1e3,
                        )
                    }),
            );
            if hold == PfHold::Held {
                crate::obs::tick::trace_held();
            }
            let tick_budget = match hold {
                PfHold::Release(rows) => tick_max.max(rows),
                _ => tick_max,
            };
            let full_budget = tick_budget.min(backend.step_budget);
            // PLOW_PF_BACK_TO_BACK: re-plan after each pass until the tick's row budget is spent,
            // so a prompt's chunks and further waiting prompts run before the decode step. Later
            // passes admit only cursors whose next chunk is known and fits what is left.
            let b2b = rt.pf_back_to_back && !slo_on;
            let mut decoded_in_pack = false;
            let mut b2b_used = 0u32;
            let mut b2b_pass = 0u32;
            let mut b2b_failed = false;
            let mut ride_filled = false;
            let went_on = seq_go_on_prefill(e, true, &mut tick_fault);
            did_prefill |= went_on;
            while hold != PfHold::Held && !went_on {
                let now = Instant::now();
                let prep_rounds = usize::from(b2b_pass > 0);
                let mut prep_failed = false;
                for _ in 0..prep_rounds {
                    let fresh = (0..cap)
                        .filter(|&i| {
                            slots[i].as_ref().is_some_and(|s| {
                                s.needs_prefill()
                                    && s.pf_pos == 0
                                    && s.resume == 0
                                    && !s.respond.is_closed()
                            }) && e.next_prefill_rows(i).is_none()
                        })
                        .min_by_key(|&i| {
                            arrival_key(slots[i].as_ref().expect("filtered above").arrived, now)
                        });
                    let Some(i) = fresh else { break };
                    let prompt = &slots[i].as_ref().expect("filtered above").prompt_ids;
                    if let Err(err) = e.prepare_prefill_slot(i, prompt, tick_max) {
                        note_fault(&mut tick_fault, &err);
                        if let Some(taken) = slots[i].take() {
                            release_kv(&arena, taken.kv);
                            let _ = taken.respond.try_send(StreamChunk::Err(err));
                        }
                        seq_release_slot(e, i, &mut pd_exports, &mut tick_fault);
                        prep_failed = true;
                        break;
                    }
                }
                if prep_failed {
                    break;
                }
                let mut candidates: Vec<crate::sched::step::Candidate> = (0..cap)
                    .filter_map(|i| {
                        let slot = slots[i]
                            .as_ref()
                            .filter(|s| s.needs_prefill() && !s.respond.is_closed())?;
                        let arrival = arrival_key(slot.arrived, now);
                        if let Some(span) = pf_batch
                            .then(|| e.packable_prefill_span(i, full_budget))
                            .flatten()
                        {
                            return Some(crate::sched::step::Candidate {
                                span,
                                arrival,
                                packable: true,
                                planned: true,
                            });
                        }
                        let planned = e.next_prefill_rows(i);
                        let rows = planned.unwrap_or(u32::MAX);
                        Some(crate::sched::step::Candidate {
                            span: packet::dev::PrefillSpan {
                                row0: 0,
                                n_rows: rows,
                                slot: i as u32,
                                flags: 0,
                                kv_row0: 0,
                                kv_len: rows,
                                state_slot: i as u32,
                                program: 0,
                            },
                            arrival,
                            packable: false,
                            planned: planned.is_some(),
                        })
                    })
                    .collect();
                if b2b_pass > 0 {
                    candidates.retain(|c| c.planned);
                }
                let step_tick = crate::sched::step::Tick {
                    cap_rows: if b2b_pass > 0 {
                        full_budget.saturating_sub(b2b_used)
                    } else {
                        tick_budget
                    },
                    packing: pf_batch,
                    rotate: rt.pf_rotate(),
                    turn: e.prefill_turn(),
                    slots: cap,
                };
                let step = if slo_on {
                    amd_slo_plan(
                        &*e,
                        &slots,
                        backend,
                        step_tick,
                        slo_targets,
                        &mut obs.slo,
                        now,
                    )
                } else {
                    crate::sched::step::plan(
                        backend,
                        step_tick,
                        (0..cap)
                            .filter(|&i| slots[i].as_ref().is_some_and(|s| s.step > 0))
                            .map(|i| i as u32),
                        &candidates,
                        |program| e.prefill_prog_t(program as usize),
                        |program| e.packed_prefill_span_limit(program as usize),
                    )
                };
                // PLOW_AMD_RIDE_FILL: the tick's first launch (the one decode rows ride) fills the
                // budget less its riders: the oldest planned chunk that does not fit is cut to the
                // gap (its rest is its next chunk) and the tick re-plans, instead of the launch
                // running short (a trimmed tail alone, or a pack a whole chunk short).
                if rt.amd.ride_fill
                    && mixed_pack
                    && b2b_pass == 0
                    && !decoded_in_pack
                    && !ride_filled
                {
                    ride_filled = true;
                    let riders = slots[..cap]
                        .iter()
                        .flatten()
                        .filter(|s| s.parked_at.is_none() && !s.out_ids.is_empty())
                        .count() as u32;
                    if let Some(pack) = step.launches.first() {
                        let gap = full_budget.saturating_sub(riders + pack.rows());
                        let fill = candidates
                            .iter()
                            .filter(|c| {
                                c.planned
                                    && c.span.n_rows > gap
                                    && pack.spans.iter().all(|s| s.slot != c.span.slot)
                            })
                            .min_by_key(|c| (c.arrival, c.span.slot));
                        if let Some(c) = fill.filter(|_| gap >= 256) {
                            if e.shrink_prefill_chunk(c.span.slot as usize, gap).is_ok() {
                                continue;
                            }
                        }
                    }
                }
                // A pack wider than its members' isolated rungs together runs as lone launches;
                // PLOW_AMD_PACK_FILL first splits a mostly empty pack into narrower full ones.
                let launches: Vec<crate::sched::step::Launch> =
                    step.launches
                        .iter()
                        .flat_map(|launch| {
                            if !launch.is_pack() {
                                return vec![launch.clone()];
                            }
                            let rows: Vec<u32> = launch.spans.iter().map(|s| s.n_rows).collect();
                            let mut out = Vec::new();
                            let mut at = 0usize;
                            for n in e.pack_groups(&rows) {
                                let spans = &launch.spans[at..at + n];
                                let group_rows = &rows[at..at + n];
                                at += n;
                                if spans.len() == 1 || e.pack_pays(group_rows) {
                                    out.push(crate::sched::step::Launch {
                                        spans: spans.to_vec(),
                                    });
                                } else {
                                    out.extend(spans.iter().map(|&span| {
                                        crate::sched::step::Launch { spans: vec![span] }
                                    }));
                                }
                            }
                            out
                        })
                        .collect();
                for launch in &launches {
                    // PLOW_AMD_MIXED_PACK: the live decode rows ride the tick's first packed
                    // launch as one-row spans. A lone chunk stays on its isolated program, whose
                    // lean KDA objects the packed siblings lack: as a pack of one carrying the
                    // decode rows it measured 5-7% slower at isl4096 c32/c128.
                    let ride = mixed_pack
                        && !decoded_in_pack
                        && launch.is_pack()
                        && slots[..cap].iter().any(|s| {
                            s.as_ref()
                                .is_some_and(|s| s.parked_at.is_none() && !s.out_ids.is_empty())
                        });
                    if launch.is_pack() {
                        let packed = launch.spans.clone();
                        let feeds: Vec<(usize, u32)> = if ride {
                            slots[..cap]
                                .iter()
                                .enumerate()
                                .filter_map(|(i, slot)| {
                                    let slot = slot.as_ref().filter(|s| s.parked_at.is_none())?;
                                    Some((i, slot.feed()?))
                                })
                                .collect()
                        } else {
                            Vec::new()
                        };
                        let mut ride_tokens = vec![0u32; feeds.len()];
                        let mut rode_now = false;
                        let pk_t = packlog::on().then(Instant::now);
                        for span in &packed {
                            let slot = slots[span.slot as usize]
                                .as_ref()
                                .expect("packed candidate still occupies its slot");
                            crate::obs::ttft::QUEUE.add(slot.arrived.elapsed().as_nanos() as u64);
                        }
                        crate::obs::tick::trace_launch(if ride { "mixed" } else { "packed" });
                        let t_pf = Instant::now();
                        let mut result = {
                            let members: Vec<_> = packed
                                .iter()
                                .map(|span| {
                                    let i = span.slot as usize;
                                    (
                                        i,
                                        slots[i]
                                            .as_ref()
                                            .expect("packed candidate still occupies its slot")
                                            .prompt_ids
                                            .as_slice(),
                                    )
                                })
                                .collect();
                            if ride {
                                e.advance_packed_mixed(&members, &feeds, &mut ride_tokens)
                                    .map(|rode| rode_now = rode)
                            } else {
                                e.advance_packed_prefill(&members)
                            }
                        };
                        crate::obs::ttft::PREFILL.add(t_pf.elapsed().as_nanos() as u64);
                        let pack_rows: u32 = packed.iter().map(|span| span.n_rows).sum();
                        crate::obs::tick::trace_launch_done(
                            Some(if rode_now { "mixed" } else { "packed" }),
                            pack_rows,
                            packed.len() as u32,
                            if rode_now { feeds.len() as u32 } else { 0 },
                        );
                        b2b_used = b2b_used.saturating_add(pack_rows);
                        crate::obs::tick::prefill(t_pf.elapsed().as_nanos() as u64, pack_rows);
                        // Prompts the pack completed have no cursor left; their sampled
                        // tokens are handled below.
                        let finished = e.take_packed_tokens();
                        if result.is_ok() {
                            match amd_packed_frontier_updates(
                                packed
                                    .iter()
                                    .map(|span| span.slot as usize)
                                    .filter(|&i| finished.iter().all(|&(f, _)| f != i)),
                                |i| e.prefill_frontier(i),
                            ) {
                                Ok(updates) => {
                                    for (i, frontier) in updates {
                                        slots[i]
                                            .as_mut()
                                            .expect("packed member still occupies its slot")
                                            .prefilled_to(
                                                frontier,
                                                e.lookahead() > 0,
                                                &model_metrics,
                                            );
                                    }
                                }
                                Err(i) => {
                                    result = Err(crate::RuntimeError::Device(format!(
                                        "packed prefill slot {i} lost its cursor after dispatch"
                                    )));
                                }
                            }
                        }
                        e.advance_prefill_turn(
                            packed.last().expect("pack has members").slot as usize,
                        );
                        match result {
                            Ok(()) => {
                                // ONE info line the first time it actually fires. "Armed" (the
                                // load-time line in exec/amd.rs) and "firing" are different
                                // claims, and only the second one is evidence that a measured
                                // delta belongs to this feature. Everything after that stays at
                                // debug so the steady state is quiet.
                                static FIRED: std::sync::Once = std::sync::Once::new();
                                FIRED.call_once(|| {
                                    tracing::info!(
                                        spans = packed.len(),
                                        program = packed[0].program,
                                        "AMD packed prefill fired"
                                    )
                                });
                                tracing::debug!(
                                    spans = packed.len(),
                                    decode = if rode_now { feeds.len() } else { 0 },
                                    "AMD packed prefill advanced"
                                );
                                if rode_now {
                                    decoded_in_pack = true;
                                    for (row, &(i, _)) in feeds.iter().enumerate() {
                                        let token =
                                            seq_host_token(&*e, i, &mut slots[i], ride_tokens[row]);
                                        handle_produced_token(
                                            &mut slots[i],
                                            &arena,
                                            bundle,
                                            token,
                                            1,
                                            &mut tokens_this_tick,
                                            Some(stop.as_slice()),
                                        );
                                        if slots[i].is_none() {
                                            seq_release_slot(
                                                e,
                                                i,
                                                &mut pd_exports,
                                                &mut tick_fault,
                                            );
                                        }
                                    }
                                }
                                for span in &packed {
                                    let i = span.slot as usize;
                                    if let Some(s) = slots[i].as_mut() {
                                        set_cached(s, e.cached_rows(i));
                                    }
                                }
                                for (i, token) in finished {
                                    if let Some(s) = slots[i].as_mut() {
                                        s.pf_pos = s.prompt_ids.len();
                                    }
                                    let t_tok = std::time::Instant::now();
                                    let token = seq_host_token(&*e, i, &mut slots[i], token);
                                    handle_produced_token(
                                        &mut slots[i],
                                        &arena,
                                        bundle,
                                        token,
                                        1,
                                        &mut tokens_this_tick,
                                        Some(stop.as_slice()),
                                    );
                                    crate::obs::ttft::FIRST_TOK
                                        .add(t_tok.elapsed().as_nanos() as u64);
                                    if slots[i].is_none() {
                                        seq_release_slot(e, i, &mut pd_exports, &mut tick_fault);
                                    }
                                }
                            }
                            Err(crate::RuntimeError::Rejected(reason)) => {
                                tracing::warn!(
                                    %reason,
                                    members = packed.len(),
                                    model = bundle.network(),
                                    "AMD packed prefill rejected"
                                );
                                b2b_failed = true;
                                let failed_slots: Vec<usize> =
                                    if let Some(i) = rejected_pack_slot(&reason) {
                                        vec![i]
                                    } else {
                                        amd_failed_pack_slots(
                                            packed.iter().map(|span| span.slot as usize),
                                            &feeds,
                                        )
                                    };
                                let err = crate::RuntimeError::Rejected(reason);
                                let msg = err.to_string();
                                for i in failed_slots {
                                    if let Some(taken) = slots[i].take() {
                                        release_kv(&arena, taken.kv);
                                        let _ = taken
                                            .respond
                                            .try_send(StreamChunk::Err(fanout_err(&err, &msg)));
                                    }
                                    seq_release_slot(e, i, &mut pd_exports, &mut tick_fault);
                                }
                            }
                            Err(err) => {
                                tracing::warn!(
                                    error = %err,
                                    error_code = ?err.device_code(),
                                    fatal = err.is_fatal(),
                                    members = packed.len(),
                                    model = bundle.network(),
                                    "AMD packed prefill failed"
                                );
                                b2b_failed = true;
                                note_fault(&mut tick_fault, &err);
                                let msg = err.to_string();
                                for i in amd_failed_pack_slots(
                                    packed.iter().map(|span| span.slot as usize),
                                    &feeds,
                                ) {
                                    if let Some(taken) = slots[i].take() {
                                        release_kv(&arena, taken.kv);
                                        let _ = taken
                                            .respond
                                            .try_send(StreamChunk::Err(fanout_err(&err, &msg)));
                                    }
                                    seq_release_slot(e, i, &mut pd_exports, &mut tick_fault);
                                }
                            }
                        }
                        if let Some(t) = pk_t {
                            packlog::record(t.elapsed().as_nanos() as u64, 0, true, false, 0);
                        }
                        did_prefill = true;
                    } else {
                        let i = launch.spans[0].slot as usize;
                        if pf_batch {
                            e.advance_prefill_turn(i);
                        }
                        // AMD prefill and decode share scratch and run sequentially.
                        // This interval measures isolated prefill, not mixed-kernel overlap.
                        let pk_t = packlog::on().then(Instant::now);
                        // A retained session's rows: the engine keeps them and prefills only the
                        // suffix, or refuses and the prompt starts cold.
                        if let Some(s) = slots[i].as_mut().filter(|s| s.pf_pos == 0 && s.resume > 0)
                        {
                            s.resume = if s.cfg.is_none() {
                                e.resume_slot(i, s.resume)
                            } else {
                                0
                            };
                            s.pf_pos = s.resume;
                            s.cached_tokens = s.resume;
                        }
                        let slot_ref = slots[i].as_ref().expect("found above");
                        // §TTFT: everything between `mux.submit` and this line — the
                        // dispatcher wake, the formation hold, admission, and the
                        // engine-thread handoff.
                        crate::obs::ttft::QUEUE.add(slot_ref.arrived.elapsed().as_nanos() as u64);
                        crate::obs::tick::trace_launch("lone");
                        let t_pf = std::time::Instant::now();
                        // ONE CHUNK, not the whole prompt. `Ok(None)` means this slot has more chunks to
                        // go; it stays `step == 0` for a later tick. Planned against the FULL tick cap,
                        // never the planner's remainder: a fresh cursor built against a partial budget
                        // would plan the whole prompt in narrower rungs, and the planner only admits a
                        // planned chunk that fits.
                        let fresh = slo_on && e.next_prefill_rows(i).is_none();
                        let (pf, ran) = if slo_on {
                            let rows = launch.spans[0].n_rows;
                            match e.prefill_chunk_rows(i, &slot_ref.prompt_ids, tick_max, rows) {
                                Ok((token, ran)) => (Ok(token), ran),
                                Err(err) => (Err(err), None),
                            }
                        } else {
                            (
                                e.prefill_chunked_at_most(i, &slot_ref.prompt_ids, tick_max),
                                None,
                            )
                        };
                        if let Some(ran) = ran {
                            let ms = t_pf.elapsed().as_secs_f64() * 1e3;
                            slo_pf_ms += ms;
                            obs.slo
                                .cost
                                .observe_launch(ran.bucket, ran.clen, ran.c0, fresh, ms);
                        }
                        let frontier = e.prefill_frontier(i).unwrap_or(slot_ref.prompt_ids.len());
                        // Prefix-cache rows were resumed, not run (an end resume runs none).
                        let ran_rows =
                            frontier.saturating_sub(slot_ref.pf_pos.max(e.cached_rows(i))) as u32;
                        b2b_used = b2b_used.saturating_add(ran_rows);
                        crate::obs::tick::prefill(t_pf.elapsed().as_nanos() as u64, ran_rows);
                        crate::obs::tick::trace_launch_done(None, ran_rows, 1, 0);
                        if let Some(s) = slots[i].as_mut() {
                            set_cached(s, e.cached_rows(i));
                        }
                        crate::obs::ttft::PREFILL.add(t_pf.elapsed().as_nanos() as u64);
                        match pf {
                            Ok(None) => {
                                if let Some(slot) = slots[i].as_mut() {
                                    slot.prefilled_to(frontier, e.lookahead() > 0, &model_metrics);
                                }
                            }
                            Ok(Some(token)) => {
                                if let Some(s) = slots[i].as_mut() {
                                    s.pf_pos = s.prompt_ids.len();
                                }
                                tracing::debug!(token, slot = i, "amd: prefill token");
                                let t_tok = std::time::Instant::now();
                                let token = seq_host_token(&*e, i, &mut slots[i], token);
                                handle_produced_token(
                                    &mut slots[i],
                                    &arena,
                                    bundle,
                                    token,
                                    1,
                                    &mut tokens_this_tick,
                                    Some(stop.as_slice()),
                                );
                                crate::obs::ttft::FIRST_TOK.add(t_tok.elapsed().as_nanos() as u64);
                                if slots[i].is_none() {
                                    seq_release_slot(e, i, &mut pd_exports, &mut tick_fault);
                                }
                            }
                            Err(err) => {
                                tracing::warn!(
                                    slot = i,
                                    error = %err,
                                    error_code = ?err.device_code(),
                                    fatal = err.is_fatal(),
                                    model = bundle.network(),
                                    "amd: prefill failed"
                                );
                                b2b_failed = true;
                                note_fault(&mut tick_fault, &err);
                                if let Some(taken) = slots[i].take() {
                                    release_kv(&arena, taken.kv);
                                    let _ = taken.respond.try_send(StreamChunk::Err(err));
                                }
                                seq_release_slot(e, i, &mut pd_exports, &mut tick_fault);
                            }
                        }
                        if let Some(t) = pk_t {
                            packlog::record(t.elapsed().as_nanos() as u64, 0, true, false, 0);
                        }
                        did_prefill = true;
                    }
                }
                b2b_pass += 1;
                if !b2b || b2b_failed || step.launches.is_empty() || b2b_used >= full_budget {
                    break;
                }
            }
            if !did_prefill {
                did_prefill = seq_go_on_prefill(e, false, &mut tick_fault);
            }
            if decoded_in_pack {
                // The decode rows advanced inside a packed launch this tick. Like the mixed arm,
                // its latency includes prefill and must not train decode-rung estimates.
                return (slots, bufs, obs, tokens_this_tick, true, tick_fault, None);
            }
            if did_prefill {
                let prefill_remains = slots[..b.min(slots.len())]
                    .iter()
                    .any(|s| s.as_ref().is_some_and(|s| s.needs_prefill()));
                if amd_defer_decode(rt.pf_defer_decode, prefill_remains) {
                    tracing::debug!("amd: decode deferred while prefill remains");
                    seq_first_tokens(
                        e,
                        &mut slots,
                        &arena,
                        bundle,
                        &model_metrics,
                        &stop,
                        &mut tokens_this_tick,
                        &mut pd_exports,
                        &mut tick_fault,
                    );
                    return (slots, bufs, obs, tokens_this_tick, true, tick_fault, None);
                }
            }

            if did_prefill
                && slots.iter().enumerate().take(b).any(|(i, slot)| {
                    slot.as_ref().is_some_and(|slot| {
                        slot.needs_prefill() && e.terminal_prefill_ready(i, &slot.prompt_ids)
                    })
                })
            {
                return (slots, bufs, obs, tokens_this_tick, true, tick_fault, None);
            }

            // Decode: every live slot feeds the token it last produced.
            let feeds: Vec<(usize, u32)> = (0..b.min(slots.len()))
                .filter_map(|i| {
                    let s = slots[i].as_ref().filter(|s| s.parked_at.is_none())?;
                    Some((i, s.feed()?))
                })
                .collect();
            let mut decode_progress = None;
            if feeds.is_empty() {
                seq_first_tokens(
                    e,
                    &mut slots,
                    &arena,
                    bundle,
                    &model_metrics,
                    &stop,
                    &mut tokens_this_tick,
                    &mut pd_exports,
                    &mut tick_fault,
                );
                return (
                    slots,
                    bufs,
                    obs,
                    tokens_this_tick,
                    did_prefill,
                    tick_fault,
                    None,
                );
            }
            let pk_t = packlog::on().then(Instant::now);
            let pk_rows = feeds.len();
            // §DSTEP owns the whole tick from here, so `TOKEN` is a real total
            // and not a sum of parts. One tick is one token on the TP path,
            // which is the only shape `PLOW_DECODE_BATCH=1` admits.
            let t_tick = crate::obs::dstep::begin_token();
            let owed = |i: usize| {
                let slot = slots[i].as_ref()?;
                let tokens = slot.gen.max_tokens.saturating_sub(slot.out_ids.len());
                Some(tokens.min(slot.chain_left()))
            };
            let remaining = feeds
                .iter()
                .filter_map(|&(i, _)| owed(i))
                .min()
                .unwrap_or(1);
            // A device quantum feeds its own argmax and keeps no per-token logits row, so a row
            // that needs the host (sampling, penalties, logprobs) steps one token at a time.
            let host_rows = feeds.iter().any(|&(i, _)| {
                slots[i]
                    .as_ref()
                    .is_some_and(|s| seq_needs_host_row(&*e, &s.gen.params))
            });
            let requested = amd_multistep_requested(
                remaining,
                multi_step && !host_rows,
                policy.decode_k(true, 1) as usize,
            );
            // A slot's next step can be queued before this one's token is known: one that stops
            // without notice costs its row of one step.
            let goes_on: Vec<bool> = (feeds.iter())
                .map(|&(i, _)| !host_rows && owed(i) > Some(1))
                .collect();
            let ahead: Option<Vec<_>> = (e.lookahead() > 0).then(|| {
                let fed = feeds.iter().zip(goes_on);
                fed.map(|(&(slot, token), goes_on)| crate::serve::engine::Ahead {
                    slot,
                    token,
                    goes_on,
                    draws: slots[slot]
                        .as_mut()
                        .map_or([Draw::GREEDY; 2], slot_draws_ahead),
                })
                .collect()
            });
            let multi = e.multistep_quantum(&feeds, requested);
            let mut deferred = std::mem::take(&mut obs.host.slot_tokens);
            let t_dec = (crate::obs::tick::on() || slo_on).then(Instant::now);
            let t_call = crate::obs::host::on().then(Instant::now);
            crate::obs::tick::trace_launch("decode");
            let step_result = if let Some(quantum) = multi {
                let call_res = e.multi_step(&feeds, quantum, &mut deferred);
                crate::obs::tick::trace_launch_done(None, 0, 0, feeds.len() as u32);
                let t_emit = host_engine_call(t_call, feeds.len(), tokens_this_tick);
                let res = call_res.and_then(|quantum| {
                    for &(i, _) in &feeds {
                        for step in 0..quantum {
                            if slots[i].is_none() {
                                break;
                            }
                            let token = deferred_token(&deferred, i, step, quantum)?;
                            tracing::debug!(token, slot = i, "amd: token (deferred read)");
                            handle_produced_token(
                                &mut slots[i],
                                &arena,
                                bundle,
                                token,
                                1,
                                &mut tokens_this_tick,
                                Some(stop.as_slice()),
                            );
                        }
                        if slots[i].is_none() {
                            seq_release_slot(e, i, &mut pd_exports, &mut tick_fault);
                        }
                    }
                    Ok(quantum)
                });
                host_emit_done(t_emit, tokens_this_tick);
                res
            } else {
                let call_res = match &ahead {
                    Some(ahead) => e.step_batch_ahead(ahead),
                    None => e.step_batch(&feeds),
                };
                crate::obs::tick::trace_launch_done(None, 0, 0, feeds.len() as u32);
                let t_emit = host_engine_call(t_call, feeds.len(), tokens_this_tick);
                let res = call_res.map(|out| {
                    for (i, token) in out {
                        tracing::debug!(token, slot = i, "amd: token");
                        let t_stream = crate::obs::dstep::on().then(Instant::now);
                        let token = seq_host_token(&*e, i, &mut slots[i], token);
                        handle_produced_token(
                            &mut slots[i],
                            &arena,
                            bundle,
                            token,
                            1,
                            &mut tokens_this_tick,
                            Some(stop.as_slice()),
                        );
                        if let Some(t) = t_stream {
                            crate::obs::dstep::STREAM.add(t.elapsed().as_nanos() as u64);
                        }
                        if slots[i].is_none() {
                            seq_release_slot(e, i, &mut pd_exports, &mut tick_fault);
                        }
                    }
                    1
                });
                host_emit_done(t_emit, tokens_this_tick);
                res
            };
            obs.host.slot_tokens = deferred;
            if let Some(t) = t_dec {
                crate::obs::tick::decode(t.elapsed().as_nanos() as u64, feeds.len() as u32);
                if let (Some(t0), None, true) = (slo_t0, multi, step_result.is_ok()) {
                    let dec_ms = t.elapsed().as_secs_f64() * 1e3;
                    obs.slo
                        .cost
                        .observe_decode(feeds.len() as u32, did_prefill, dec_ms);
                    obs.slo
                        .cost
                        .observe_host(t0.elapsed().as_secs_f64() * 1e3 - slo_pf_ms - dec_ms);
                    if let Some(o) = obs.slo.last.take().filter(|o| o.predicted_ms > 0.0) {
                        let ratio = t0.elapsed().as_secs_f64() * 1e3 / o.predicted_ms;
                        obs.slo.cost.observe_margin(o.class, ratio);
                    }
                }
            }
            match step_result {
                Ok(quantum) => {
                    decode_progress = completed_decode(&feeds, quantum);
                    if let (Some(p), Some(rows)) = (&mut decode_progress, e.stepped_rows()) {
                        p.extent = rows;
                    }
                    for i in e.take_lost() {
                        crate::obs::Metrics::inc(&model_metrics.nan_requests);
                        fail_slot(&mut slots[i], &arena, crate::RuntimeError::NotFinite);
                        seq_release_slot(e, i, &mut pd_exports, &mut tick_fault);
                    }
                }
                Err(err) => {
                    // The batched launch failed — every fed slot loses.
                    tracing::warn!(
                        error = %err,
                        error_code = ?err.device_code(),
                        fatal = err.is_fatal(),
                        fed = feeds.len(),
                        model = bundle.network(),
                        "amd: decode failed"
                    );
                    note_fault(&mut tick_fault, &err);
                    let msg = err.to_string();
                    for &(i, _) in &feeds {
                        if let Some(taken) = slots[i].take() {
                            release_kv(&arena, taken.kv);
                            let _ = taken
                                .respond
                                .try_send(StreamChunk::Err(fanout_err(&err, &msg)));
                        }
                        seq_release_slot(e, i, &mut pd_exports, &mut tick_fault);
                    }
                }
            }
            crate::obs::dstep::finish_token(t_tick);
            if let Some(t) = pk_t {
                packlog::record(0, t.elapsed().as_nanos() as u64, false, true, pk_rows);
            }
            let reruns = e.take_reruns();
            (model_metrics.decode_reruns).fetch_add(reruns, Ordering::Relaxed);
            (model_metrics.prefill_refused_runs).fetch_add(e.take_refused(), Ordering::Relaxed);
            #[cfg(feature = "cpu")]
            e.take_store_counts().add_to(&model_metrics);
            // Only now: the step's tokens do not wait for a prompt's first one.
            seq_first_tokens(
                e,
                &mut slots,
                &arena,
                bundle,
                &model_metrics,
                &stop,
                &mut tokens_this_tick,
                &mut pd_exports,
                &mut tick_fault,
            );
            return (
                slots,
                bufs,
                obs,
                tokens_this_tick,
                did_prefill,
                tick_fault,
                decode_progress,
            );
        }

        #[allow(unreachable_code)]
        {
            unreachable!("ServeEngine variant with no tick body")
        }
    }

    // Owner map for the batched path: row `b` in the SAMPLE_BATCH tile is the
    // request in `slots[owner_of_row[b]]`. Rebuilt each tick to skip idle
    // slots (compact packing so the bucket's B×vocab tile has no gaps).
    let batched = bucket.map(bucket_has_sample_batch).unwrap_or(false);

    if batched {
        if let (Some(bucket), Some(bufs_mut)) = (bucket, bufs.as_mut()) {
            let v = bufs_mut.vocab;
            // Compact the live slots into row order.
            let mut owner_of_row: Vec<usize> = Vec::new();
            for (i, s) in slots.iter().enumerate() {
                if s.is_some() {
                    owner_of_row.push(i);
                }
            }
            let b = owner_of_row.len();
            if b > 0 && v > 0 {
                // Per-tick reset for the FLASH-consumer trace before we
                // re-populate the indirection table.
                obs.clear_tick_traces();
                refresh_indirection(
                    &mut obs,
                    live_kv_rows(&slots),
                    &arena,
                    kv_pages_range.clone(),
                );

                obs.host.logits.clear();
                obs.host.logits.resize(b * v, 0.0);
                obs.host.slot_params.clear();
                obs.host.slot_rng01.clear();
                obs.host.slot_tokens.clear();
                obs.host.slot_tokens.resize(b, 0);
                obs.host.tokens.clear();

                for (row, &slot_idx) in owner_of_row.iter().enumerate() {
                    let slot = slots[slot_idx].as_ref().expect("owner is Some");
                    obs.host.slot_params.push(slot.gen.params.clone());
                    obs.host.slot_rng01.push(slot_rng01(slot));
                    let row_slice = &mut obs.host.logits[row * v..(row + 1) * v];
                    reference_logits_row(&slot.prompt_ids, &slot.out_ids, row_slice);
                }

                match state.step_batch(bucket, &bufs_mut.pool, &mut bufs_mut.streams, &mut obs) {
                    Ok(executed) => {
                        // The per-tick executed count is shared across all
                        // rows — attribute it evenly for the per-slot total.
                        let per_slot_exec = if b > 0 { executed / b } else { 0 };
                        // Swap slot_tokens out (zero-alloc) before the mutable
                        // per-slot loop; swap back after so capacity is reused.
                        let mut produced: Vec<u32> = std::mem::take(&mut obs.host.slot_tokens);
                        for (row, &slot_idx) in owner_of_row.iter().enumerate() {
                            let token = produced[row];
                            handle_produced_token(
                                &mut slots[slot_idx],
                                &arena,
                                bundle,
                                token,
                                per_slot_exec,
                                &mut tokens_this_tick,
                                None,
                            );
                        }
                        // Return capacity to obs for the next tick.
                        produced.clear();
                        obs.host.slot_tokens = produced;
                    }
                    Err(e) => {
                        // Batched exec failed — every live row loses. The
                        // error message is duplicated per slot (RuntimeError
                        // doesn't Clone) since each waiter needs its own copy.
                        tracing::warn!(error = %e, "mux: batched exec failed");
                        let msg = e.to_string();
                        for &slot_idx in &owner_of_row {
                            if let Some(slot) = slots[slot_idx].take() {
                                release_kv(&arena, slot.kv);
                                let _ = slot.respond.try_send(StreamChunk::Err(
                                    crate::RuntimeError::Msg(msg.clone()),
                                ));
                            }
                        }
                    }
                }
            }
            return (slots, bufs, obs, tokens_this_tick, false, tick_fault, None);
        }
    }

    // Fallback: per-slot serial ticks against a scalar SAMPLE (phase 1).
    // Multi-step: produce up to `steps` tokens per slot before returning
    // control to the dispatcher (SGLang overlap scheduling). Early-exit if
    // every slot finishes within the window.
    for _step in 0..steps {
        if slots.iter().all(|s| s.is_none()) {
            break;
        }
        // Refresh indirection once per step for the live shape; slots that
        // finish mid-loop drop out but entries stay valid until next refresh.
        obs.clear_tick_traces();
        refresh_indirection(
            &mut obs,
            live_kv_rows(&slots),
            &arena,
            kv_pages_range.clone(),
        );
        for slot_opt in slots.iter_mut() {
            let Some(slot) = slot_opt.as_mut().filter(|s| s.parked_at.is_none()) else {
                continue;
            };

            obs.host.params = slot.gen.params.clone();

            let token_res: Result<(u32, usize)> =
                if let (Some(bucket), Some(bufs)) = (bucket, bufs.as_mut()) {
                    state.step_token(
                        bucket,
                        &bufs.pool,
                        &mut bufs.streams,
                        &mut obs,
                        &slot.prompt_ids,
                        &slot.out_ids,
                        slot.step,
                        bufs.vocab,
                        slot.gen.seed,
                    )
                } else {
                    // No bucket in the bundle — direct-sample against reference
                    // logits. Matches the fallback in generate_with_bucket.
                    obs.host.tokens.clear();
                    obs.host.rng01 = crate::serve::seeded_unit_with(
                        &slot.prompt_ids,
                        &slot.out_ids,
                        slot.step,
                        slot.gen.seed,
                    );
                    crate::serve::reference_logits(
                        &slot.prompt_ids,
                        &slot.out_ids,
                        vocab,
                        &mut obs.host.logits,
                    );
                    let tok = crate::text::sample::sample(
                        &obs.host.logits,
                        &obs.host.params,
                        None,
                        obs.host.rng01,
                    );
                    Ok((tok, 0))
                };

            match token_res {
                Ok((token, exec)) => {
                    handle_produced_token(
                        slot_opt,
                        &arena,
                        bundle,
                        token,
                        exec,
                        &mut tokens_this_tick,
                        None,
                    );
                }
                Err(e) => {
                    tracing::warn!(error = %e, "mux: step_token failed");
                    if let Some(slot) = slot_opt.take() {
                        release_kv(&arena, slot.kv);
                        let _ = slot.respond.try_send(StreamChunk::Err(e));
                    }
                }
            }
        }
    }

    (slots, bufs, obs, tokens_this_tick, false, tick_fault, None)
}
