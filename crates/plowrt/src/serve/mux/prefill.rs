use super::*;

#[cfg_attr(not(feature = "hsa"), allow(dead_code))]
/// Decode feeds: every live slot past prefill, with its last token.
#[cfg(feature = "cuda")]
pub(super) fn gpu_decode_feeds(slots: &[Option<Slot>], cap: usize) -> Vec<(usize, u32)> {
    let mut feeds = Vec::with_capacity(cap);
    for (i, s) in slots.iter().enumerate().take(cap) {
        let Some(s) = s.as_ref() else { continue };
        if s.step == 0 || s.parked_at.is_some() {
            continue;
        }
        let last = s.feed().expect("step > 0 implies output");
        feeds.push((i, last));
        // The CFG partner steps on the same token.
        if s.cfg.is_some() && i + 1 < cap {
            feeds.push((i + 1, last));
        }
    }
    feeds
}

/// Whether every fed row can run in the decode pipeline: the device advance feeds the
/// argmax token, so a row that needs host sampling cannot.
#[cfg(feature = "cuda")]
pub(super) fn gpu_pipe_rows(feeds: &[(usize, u32)], slots: &[Option<Slot>]) -> bool {
    !feeds.is_empty()
        && feeds.iter().all(|&(i, _)| {
            slots[i]
                .as_ref()
                .map(|s| gpu_argmax_eligible(&s.gen.params) && !s.plain_decode())
                .unwrap_or(true)
        })
}

pub(super) fn deferred_token(
    tokens: &[u32],
    slot: usize,
    step: usize,
    quantum: usize,
) -> Result<u32> {
    tokens
        .get(slot.saturating_mul(quantum).saturating_add(step))
        .copied()
        .ok_or_else(|| {
            crate::RuntimeError::Device(format!(
                "deferred token ring missing slot {slot} step {step} at quantum {quantum}"
            ))
        })
}

/// Whether a tick's wall time is a valid **decode** service sample. Prefill
/// ticks are excluded: a chunk-interleaved prefill tick is bounded by design
/// (`PLOW_PF_INTERLEAVE` rows) and a long prompt runs MANY of them, so feeding
/// them to the service EWMA reports a decode tick that costs an order of
/// magnitude more than it does. The rung controller floors its SLO at eight of
/// these (`RungController::decide`), so a poisoned sample moves the admission
/// window on evidence from the wrong phase. Free-standing for tests.
pub(super) fn service_sample(ms: f64, did_prefill: bool) -> Option<f64> {
    (ms > 0.0 && !did_prefill).then_some(ms)
}

/// A prefill launch's fixed cost, in rows.
#[cfg(feature = "cuda")]
pub(super) fn pf_chunk_cost_rows() -> usize {
    crate::exec::gpu::PF_CHUNK_COST_ROWS
}

/// Reads `RuntimeConfig::get().pf_interleave_rows()`.
#[cfg(feature = "cuda")]
pub(super) fn pf_interleave_rows() -> usize {
    crate::config::RuntimeConfig::get().pf_interleave_rows()
}

/// Packed prefill rows per launch while requests decode, and the launch rows riders included:
/// `PLOW_PF_INTERLEAVE` when set (`0` pins the widest launch), else the objective's width
/// (`policy::prefill_launch_rows`). The objective's width bounds the whole launch like a ladder
/// top: bounding only the prompt rows ran 2048 of them + 3 riders as a 4096-row launch (E4B c64,
/// 31 of 98 launches; tok/s -14%).
#[cfg(feature = "cuda")]
pub(super) fn pf_launch_rows(
    request: usize,
    top: usize,
    policy: &crate::serve::policy::PolicyState,
) -> (usize, usize) {
    match crate::config::RuntimeConfig::get().pf_interleave {
        Some(_) => (pf_interleave_rows().min(top), top),
        None => {
            let rows = policy.prefill_launch_rows(request, top);
            (rows, rows)
        }
    }
}

/// Share of the KV-capacity budget the live sequences reserve (0 without a budget).
/// KV bytes the seated sequences reserve, each charged as admission charges it.
pub(super) fn reserved_kv_bytes(
    budget: crate::sched::admission::KvBudget,
    slots: &[Option<Slot>],
) -> u64 {
    slots
        .iter()
        .flatten()
        .map(|s| {
            budget.bytes_for_rows(
                reserved_kv_rows_with_cap(
                    s.prompt_ids.len(),
                    s.gen.max_tokens,
                    s.out_ids.len(),
                    s.output_cap as usize,
                ) * (1 + s.cfg.is_some() as u64),
            )
        })
        .sum()
}

pub(super) fn kv_used(
    kv_budget: Option<crate::sched::admission::KvBudget>,
    slots: &[Option<Slot>],
) -> f64 {
    kv_budget.filter(|b| b.max_rows() > 0).map_or(0.0, |b| {
        let rows: u64 = slots
            .iter()
            .flatten()
            .map(|s| {
                reserved_kv_rows_with_cap(
                    s.prompt_ids.len(),
                    s.gen.max_tokens,
                    s.out_ids.len(),
                    s.output_cap as usize,
                )
            })
            .sum();
        rows as f64 / b.max_rows() as f64
    })
}

/// Prefill rows for one launch, from the queue (the latency objective's packing).
///
/// `rows` are the waiting prompts' offered rows, in serve order (shortest remaining prompt first,
/// `sched::step::shortest_first_key`). A launch costs a fixed
/// `chunk_cost` rows of time plus its rows, and every prompt packed into it finishes when the
/// launch does. So packing prompt `j + 1` (r rows) delays the `j` prompts already in by r rows and
/// saves the `n - j` prompts not yet in one fixed cost each: it joins while
/// `j * r < (n - j) * chunk_cost`. Short prompts share a launch, long ones run alone and oldest
/// first, and a deeper queue packs more. Measured on h100-sxm5, Gemma-4-12B launch ms at
/// 128/512/1024/2048/4096 rows 16.8/26.6/45.2/86.6/172.3: four 1024-row prompts packed all finish
/// at 172 ms, alone they finish at 45/90/135/180.
///
/// A prompt no launch can hold whole (`r >= bound`), wherever it waits, still FILLS this one, as
/// the static bound does: stopping short there ran a long prompt's tail as two padded launches
/// instead of one full one (12B 15000 in, C4: TPOT 25.1 -> 26.6 ms, 105.8 -> 102.0 tok/s). The
/// shorter prompts ahead of it take their rows first. A shorter prompt that does not fit waits for
/// the next launch: splitting it costs it a launch.
#[cfg(feature = "cuda")]
pub(super) fn queue_pack_rows(rows: &[usize], chunk_cost: usize, bound: usize) -> usize {
    let Some((&first, rest)) = rows.split_first() else {
        return bound;
    };
    if rows.iter().any(|&r| r >= bound) {
        return bound;
    }
    let mut total = first.min(bound);
    for (j, &r) in rest.iter().enumerate() {
        let (packed, waiting) = (j + 1, rows.len() - (j + 1));
        if total + r > bound {
            return if r >= bound { bound } else { total };
        }
        if packed * r >= waiting * chunk_cost {
            break;
        }
        total += r;
    }
    total
}

/// Whether a launch of `bucket` prefill rows trims its prefill so `decode_rows` riders fit, rather
/// than running in the `spilled` bucket that holds both. A wide spill is a padded rung, not padded
/// rows: 12B on H100 ran 1024 + riders in 1088 at 42.9 ms against 32.4 ms for 1024, and 4096 + 63
/// in 4160 at 127.0 against 117.1 ms; the trimmed rows join the next launch. A narrow spill whose
/// trimmed `rows` tail no other waiting row (`beyond`) would join costs less than the lone tail
/// launch a trim leaves: 26B at C4 trimmed 1024 + 3 riders to 1021 rows (31.1 ms) and paid a lone
/// 3-row tail launch (16 ms), where 1088 holds all of it in 32.6 ms.
///
/// Below `pf_chunk_cost_rows()` the row rule never trims, but a ladder without a near rung spills
/// far: Qwen3.8-27B FP8 ran 128 prompt rows + 3 riders in the 1024 rung (80 ms against 31 ms),
/// which also priced riding the 128 bucket at 16 ms a row. So a bucket that narrow whose spill
/// is `pf_chunk_cost_rows()` rows or more is judged on `rung_ms(rows)`, the measured launch time of
/// the rung covering `rows` (`RideCost`): it trims when the spill costs more than the lone tail
/// launch, or than nothing when the tail joins waiting rows; unmeasured, it trims. Every other
/// launch keeps the row rule (measured verdicts on Gemma-4-12B FP8's dense ladder cost 2-3% TPOT
/// P50 on the prod mix).
#[cfg(feature = "cuda")]
pub(super) fn trim_for_riders(
    bucket: usize,
    spilled: usize,
    decode_rows: usize,
    rows: usize,
    beyond: usize,
    rung_ms: impl Fn(usize) -> Option<f64>,
) -> bool {
    if decode_rows == 0 || spilled <= bucket {
        return false;
    }
    let cost = pf_chunk_cost_rows();
    let tail = (rows + decode_rows).saturating_sub(bucket);
    let joins = tail + beyond >= cost;
    let wide = spilled - bucket >= cost;
    if bucket >= cost || !wide {
        return bucket >= cost && (joins || wide);
    }
    let measured = rung_ms(spilled).zip(rung_ms(bucket)).and_then(|(s, b)| {
        let tail_ms = if joins { Some(0.0) } else { rung_ms(tail) };
        tail_ms.map(|t| s - b > t)
    });
    measured.unwrap_or(true)
}

/// Prompt rows to cut from a planned pack of `rows` so its `decode_rows` riders fit the rung
/// that covers `rows` (0 to keep it): `trim_for_riders` on the pack the planner actually made.
/// The tick's trim judges the rows before planning, and a request's remainder planned to fill a
/// narrower rung exactly still spilled: a 128/1024 ladder ran 128 prompt rows + 1 rider in the
/// 1024 rung (79 ms against 31 ms) 50 times in a 300 s prod-mix cell. Only a pack below
/// `PF_CHUNK_COST_ROWS` is cut, where measured rung costs decide; wider packs launch as planned.
#[cfg(feature = "cuda")]
pub(super) fn rider_cut(
    rows: usize,
    decode_rows: usize,
    beyond: usize,
    cover: impl Fn(usize) -> usize,
    rung_ms: impl Fn(usize) -> Option<f64>,
) -> usize {
    let fit = cover(rows);
    if fit >= pf_chunk_cost_rows() {
        return 0;
    }
    let cut = (rows + decode_rows).saturating_sub(fit);
    let trim = cut > 0
        && cut < rows
        && trim_for_riders(
            fit,
            cover(rows + decode_rows),
            decode_rows,
            rows,
            beyond,
            rung_ms,
        );
    if trim {
        cut
    } else {
        0
    }
}

/// Cuts `rows` prompt rows off the back of a planned pack of `(slot, kv_row0, rows)` spans: a
/// span cut to nothing leaves the launch. `rows` is below the pack's rows (`rider_cut`).
#[cfg(feature = "cuda")]
pub(super) fn cut_pack_tail(pack: &mut Vec<(usize, usize, usize)>, mut rows: usize) {
    while rows > 0 {
        let Some(last) = pack.last_mut() else { return };
        if last.2 > rows {
            last.2 -= rows;
            return;
        }
        rows -= last.2;
        pack.pop();
    }
}

/// Prompt rows one model may consume while holding its device turn, when there
/// is no prefill object and the prompt is fed token by token. A bound on
/// launches per turn rather than on a bucket's rows: ~256 decode-shaped
/// launches is a turn hold in the low milliseconds, which is the same order as
/// the quantum's worth of decode ticks it is competing with.
#[cfg(feature = "cuda")]
pub(super) const CO_SCHED_DECODE_ONLY_ROWS: usize = 256;

/// Prompt rows to consume in one co-scheduled tick.
///
/// `bucket` is `GpuEngine::pf_max_rows()`, which is 0 EXACTLY when the engine
/// has no prefill object — and that is also the only case where the caller
/// feeds the prompt token by token. Flooring the whole expression at 1 (the
/// obvious reading) therefore made every such prompt advance ONE token per
/// tick under `--co-sched rr`, each with a full turn acquire/release: a 4k
/// prompt became 4096 ticks. `pf_interleave_rows()` is no help on its own
/// either — it is `usize::MAX` when interleaving is unbounded, which would put
/// the entire prompt back inside one turn.
#[cfg(feature = "cuda")]
pub(super) fn co_sched_prefill_rows(bucket: usize, interleave: usize) -> usize {
    if bucket == 0 {
        interleave.min(CO_SCHED_DECODE_ONLY_ROWS)
    } else {
        bucket.min(interleave)
    }
    .max(1)
}

/// PX-17 throughput mode: with `--pf-defer-decode` /
/// `PLOW_PF_DEFER_DECODE=1`, a tick that still has
/// ANY slot mid-prefill runs its prefill chain to completion and skips the
/// decode launch entirely, so every decode tick later runs at the full batch.
///
/// This is the scheduler-only bound on what prefill⊕decode FUSION can win. A
/// decode launch costs `a + b*B` — `a` (the 12 GiB weight re-read plus launch
/// turnaround) is paid whatever `B` is. Interleaving spends `a` on ~992 ticks at
/// an average `B` well under the engine batch; deferring spends it on the
/// minimum number of full-batch ticks instead. Fusion attacks the same `a` from
/// the other side (fold it into the prefill launch that is running anyway), so
/// the two bound each other.
///
/// Costs streaming latency: no token leaves the server until every prompt is
/// resident. Off by default — this is a measurement/throughput knob, not a
/// serving default.
#[cfg(feature = "cuda")]
pub(super) fn pf_defer_decode() -> bool {
    crate::config::RuntimeConfig::get().pf_defer_decode
}

#[cfg(feature = "cuda")]
pub(super) fn gpu_prefill_should_yield(
    has_feeds: bool,
    defer_decode: bool,
    slot: Option<&Slot>,
) -> bool {
    has_feeds || (!defer_decode && slot.is_some_and(|s| s.step > 0 && !s.respond.is_closed()))
}

#[cfg(any(feature = "hsa", feature = "cpu", feature = "cuda"))]
pub(super) fn amd_prefill_tick_cap(has_decode: bool, defer_decode: bool, interleave: u32) -> u32 {
    if !has_decode || defer_decode || interleave == 0 {
        u32::MAX
    } else {
        interleave
    }
}

#[cfg(any(feature = "hsa", feature = "cpu", feature = "cuda"))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum PfHold {
    Off,
    /// Fresh prompts wait this tick; only decode runs.
    Held,
    /// The pending prompts run now under a tick budget of this many rows.
    Release(u32),
}

/// `PLOW_PF_HOLD` for one tick. `pending` is `(rows not yet prefilled, started, ms since arrival)`
/// per waiting prompt. With at least `min_decode` decode rows, fresh prompts wait until three
/// quarters of `rows` are pending (a pack that fills most of a `rows`-wide rung, with room left
/// for the decode riders) or the oldest has waited `ms`; the release tick may then pack `rows`.
/// A prompt already started (chunks run or prefix rows resumed) is never held.
#[cfg(any(feature = "hsa", feature = "cpu", feature = "cuda"))]
pub(super) fn amd_pf_hold(
    spec: Option<(u32, f64, usize)>,
    decode_rows: usize,
    pending: impl Iterator<Item = (usize, bool, f64)>,
) -> PfHold {
    let Some((rows, ms, min_decode)) = spec else {
        return PfHold::Off;
    };
    if decode_rows == 0 || decode_rows < min_decode {
        return PfHold::Off;
    }
    let (sum, started, oldest) = pending.fold((0usize, false, 0.0f64), |(n, s, o), (r, st, w)| {
        (n + r, s || st, o.max(w))
    });
    if sum > 0 && !started && sum < rows as usize * 3 / 4 && oldest < ms {
        PfHold::Held
    } else {
        PfHold::Release(rows)
    }
}

#[cfg(any(feature = "hsa", feature = "cpu", feature = "cuda"))]
pub(super) fn amd_defer_decode(enabled: bool, prefill_remains: bool) -> bool {
    enabled && prefill_remains
}

/// A quantum of whole token groups when it holds at least one (Veena's 7-code frames: 8 -> 7).
/// Measured H100 Veena served: c1 TTFA 100.0 -> 89.4 ms, stream c8 19.1 -> 20.2 aps.
pub(super) fn group_aligned(steps: u32, group: usize) -> u32 {
    let g = group as u32;
    if g > 1 && steps >= g {
        steps / g * g
    } else {
        steps
    }
}

pub(super) fn multistep_requested(
    remaining: usize,
    scheduler_steps: usize,
    configured: usize,
) -> usize {
    remaining.min(scheduler_steps).min(configured.max(1))
}

/// The AMD deferred-read decode quantum to ask for.
///
/// Deliberately NOT `multistep_requested`: that one is bounded by `MultiStep::for_batch`, which
/// collapses to a single step above B=8 on the premise that a wide batch already amortises the
/// launch. The premise belongs to the NVIDIA device-multistep object. This path issues one
/// host-visible dispatch per token, so under continuous batching — where B is essentially always
/// above 8 — the quantum was ALWAYS 1 and decode paid a full host turnaround on every token.
///
/// Arming a quantum while a DIFFERENT slot is mid-prefill is safe, and by construction rather
/// than by luck: `feeds` carries only slots that have already produced a token, the engine
/// clears a slot's prefill cursor at the instant that token is produced, and `multi_step`
/// advances nothing but the slots it is fed. A prefill cursor moves only when the host calls
/// `prefill_chunk_rows` on a later tick. The quantum therefore changes WHEN the next prefill
/// chunk is issued — a TTFT tradeoff for the prefilling slot, governed by `--pf-defer-decode`
/// and the interleave bound — never WHETHER it is correct.
///
/// What remains are the bounds that mean something: the client's own remaining output, the
/// configured knob, and (applied downstream by `decode_quantum`) `DEFERRED_TOKEN_MAX_STEPS`.
#[cfg(any(feature = "hsa", feature = "cpu", feature = "cuda"))]
pub(super) fn amd_multistep_requested(remaining: usize, enabled: bool, configured: usize) -> usize {
    if !enabled {
        return 1;
    }
    remaining.min(configured.max(1))
}

#[cfg(any(feature = "hsa", feature = "cpu", feature = "cuda"))]
pub(super) fn amd_prefill_pick(
    candidates: impl IntoIterator<Item = (usize, Instant)>,
    fair: bool,
    start: usize,
    cap: usize,
) -> Option<usize> {
    let cap = cap.max(1);
    let start = start % cap;
    candidates
        .into_iter()
        .min_by(|&(slot_a, arrived_a), &(slot_b, arrived_b)| {
            if fair {
                ((slot_a + cap - start) % cap).cmp(&((slot_b + cap - start) % cap))
            } else {
                (arrived_a, slot_a).cmp(&(arrived_b, slot_b))
            }
        })
        .map(|(slot, _)| slot)
}

/// The step plan under `PLOW_TBT_SLO_MS` / `PLOW_TTFT_SLO_MS` (`crate::sched::slo`): isolated
/// launches only, each chunk sized in milliseconds against the online tick cost model.
#[cfg(any(feature = "hsa", feature = "cpu", feature = "cuda"))]
pub(super) fn amd_slo_plan(
    e: &dyn crate::serve::engine::SeqEngine,
    slots: &[Option<Slot>],
    backend: crate::sched::step::Backend,
    tick: crate::sched::step::Tick,
    targets: crate::sched::slo::Targets,
    state: &mut crate::sched::slo::SloState,
    now: Instant,
) -> crate::sched::step::Plan {
    use crate::sched::slo::{Ladder, SloCandidate};
    let ladder = state.ladder.take().unwrap_or_else(|| Ladder {
        rungs: e.prefill_ladder(),
        tail_sparse_ctx: crate::config::RuntimeConfig::get().amd_tail_sparse_ctx(),
        tail_sparse_min_pairs: crate::config::RuntimeConfig::get()
            .amd
            .tail_sparse_min_pairs,
    });
    let candidates: Vec<SloCandidate> = (0..tick.slots)
        .filter_map(|i| {
            let slot = slots[i]
                .as_ref()
                .filter(|s| s.needs_prefill() && !s.respond.is_closed())?;
            let planned = e.next_prefill_rows(i);
            let rows = planned.unwrap_or(u32::MAX);
            let prior = u32::try_from(e.prefill_frontier(i).unwrap_or(0)).unwrap_or(u32::MAX);
            Some(SloCandidate {
                base: crate::sched::step::Candidate {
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
                    arrival: arrival_key(slot.arrived, now),
                    packable: false,
                    planned: planned.is_some(),
                },
                prior,
                remaining: u32::try_from(slot.prompt_ids.len())
                    .unwrap_or(u32::MAX)
                    .saturating_sub(prior),
                age_ms: now.saturating_duration_since(slot.arrived).as_secs_f64() * 1e3,
            })
        })
        .collect();
    let (plan, outcome) = crate::sched::slo::plan_tick(
        targets,
        backend,
        tick,
        (0..tick.slots)
            .filter(|&i| slots[i].as_ref().is_some_and(|s| s.step > 0))
            .map(|i| i as u32),
        &candidates,
        &ladder,
        &state.cost,
        &mut state.skipped,
        |program| e.prefill_prog_t(program as usize),
        |program| e.packed_prefill_span_limit(program as usize),
    );
    if crate::obs::tick::on() {
        let launches: Vec<String> = plan
            .launches
            .iter()
            .flat_map(|l| &l.spans)
            .map(|s| {
                let prior = candidates
                    .iter()
                    .find(|c| c.base.span.slot == s.slot)
                    .map_or(0, |c| c.prior);
                format!("{}:{}@{}", s.slot, s.n_rows, prior)
            })
            .collect();
        eprintln!(
            "SLOPLAN budget={:.1} pred={:.1} margin={:.3} class={:?} progress={} k={} decode_rows={} waiting={} launches=[{}]",
            outcome.budget_ms,
            outcome.predicted_ms,
            outcome.margin,
            outcome.class,
            outcome.progress,
            outcome.k,
            plan.decodes.len(),
            candidates.len(),
            launches.join(",")
        );
    }
    state.ladder = Some(ladder);
    state.last = Some(outcome);
    plan
}

/// Members of one token-batch body from an ordered candidate pool: every candidate whose whole
/// next chunk fits what is left of `capacity`, in pool order, none of them cut. A chunk that
/// does not fit is skipped, not sliced — the planner's whole-span rule.
#[cfg(any(feature = "hsa", feature = "cpu", feature = "cuda"))]
pub(super) fn amd_token_batch_pack(
    candidates: &[(usize, Instant, u32)],
    capacity: u32,
) -> Vec<(usize, u32)> {
    let mut budget = capacity;
    let mut selected = Vec::new();
    for &(slot, _, rows) in candidates {
        if rows > 0 && rows <= budget {
            selected.push((slot, rows));
            budget -= rows;
        }
    }
    selected
}

#[cfg(any(feature = "hsa", feature = "cpu", feature = "cuda"))]
pub(super) fn amd_mixed_prefill_pack(
    mut candidates: Vec<(usize, Instant, u32)>,
    mut budget: u32,
    fair: bool,
    start: usize,
    cap: usize,
) -> Vec<(usize, u32)> {
    let mut selected = Vec::new();
    while budget > 0 {
        let Some(slot) = amd_prefill_pick(
            candidates
                .iter()
                .filter(|candidate| candidate.2 > 0)
                .map(|&(slot, arrived, _)| (slot, arrived)),
            fair,
            start,
            cap,
        ) else {
            break;
        };
        let index = candidates
            .iter()
            .position(|candidate| candidate.0 == slot)
            .expect("selected candidate");
        let (_, _, rows) = candidates.remove(index);
        let take = rows.min(budget);
        selected.push((slot, take));
        budget -= take;
    }
    selected
}

/// Form one ragged AMD prefill pack from already-planned request spans.
///
/// All members use the first selected span's compiled program. Rows are packed
/// densely under `row_budget`; KV and recurrent coordinates remain request-local.
/// Invalid descriptors are excluded so the caller can retain the isolated path.
#[cfg(any(feature = "hsa", feature = "cpu", feature = "cuda"))]
pub(super) fn amd_prefill_pack(
    candidates: impl IntoIterator<Item = packet::dev::PrefillSpan>,
    row_budget: u32,
    start: usize,
    cap: usize,
    program_rows: impl Fn(u32) -> Option<u32>,
    program_span_limit: impl Fn(u32) -> u32,
) -> Vec<packet::dev::PrefillSpan> {
    let mut pack = crate::sched::prefill::admit(
        candidates,
        row_budget,
        start,
        cap,
        crate::sched::prefill::SpanPolicy::Whole,
        program_rows,
    );
    // The D-class limit (plans/unified-token-batch.md §5.4) consulted BEFORE cursors move, so
    // the tick offers a legal plan rather than one `stage_packed_prefill` will refuse. The
    // refusal there stays as the backstop; this is what keeps it from being a liveness bug.
    if let Some(program) = pack.spans().first().map(|span| span.program) {
        pack.limit_spans(program_span_limit(program) as usize);
    }
    pack.spans().to_vec()
}

#[cfg(any(feature = "hsa", feature = "cpu", feature = "cuda"))]
pub(super) fn amd_packed_frontier_updates(
    members: impl IntoIterator<Item = usize>,
    mut frontier: impl FnMut(usize) -> Option<usize>,
) -> std::result::Result<Vec<(usize, usize)>, usize> {
    members
        .into_iter()
        .map(|slot| frontier(slot).map(|value| (slot, value)).ok_or(slot))
        .collect()
}

/// Slots a failed packed launch terminates: its prefill members and every decode feed offered
/// to ride it, since the launch may have advanced a rider's KV and recurrent state before its
/// position or sampled token reached the host.
#[cfg(any(feature = "hsa", feature = "cpu", feature = "cuda"))]
pub(super) fn amd_failed_pack_slots(
    members: impl IntoIterator<Item = usize>,
    feeds: &[(usize, u32)],
) -> Vec<usize> {
    members
        .into_iter()
        .chain(feeds.iter().map(|&(slot, _)| slot))
        .collect()
}

#[cfg(any(feature = "hsa", feature = "cpu", feature = "cuda"))]
pub(super) fn rejected_pack_slot(reason: &str) -> Option<usize> {
    let (_, after) = reason.split_once("slot ")?;
    let digits: String = after.chars().take_while(|c| c.is_ascii_digit()).collect();
    digits.parse().ok()
}

/// Arrival order key for the step planner: smaller is older.
#[cfg(any(feature = "cuda", feature = "hsa", feature = "cpu"))]
pub(super) fn arrival_key(arrived: Instant, now: Instant) -> u64 {
    u64::MAX - u64::try_from(now.saturating_duration_since(arrived).as_nanos()).unwrap_or(u64::MAX)
}

/// Prefill rows still owed: every seated prompt's unsent rows plus the queued prompts'. The ITL
/// budget yields when this exceeds one full launch; the launch candidates alone are capped
/// slices (`pf_plan_slice` under the chunk cap) and miss both the remainders and the queue.
#[cfg(feature = "cuda")]
pub(super) fn itl_backlog_rows(
    seated_unsent: impl IntoIterator<Item = usize>,
    queued_rows: usize,
) -> usize {
    seated_unsent
        .into_iter()
        .fold(queued_rows, usize::saturating_add)
}

/// [`itl_backlog_rows`] over the seated prompts of `slots[..cap]`.
#[cfg(feature = "cuda")]
pub(super) fn itl_owed_rows(
    slots: &[Option<Slot>],
    cap: usize,
    withheld: usize,
    queued_rows: usize,
) -> usize {
    itl_backlog_rows(
        (0..cap.min(slots.len())).filter_map(|i| {
            let (s, pf_pos) = pack_row(slots, i)?;
            (s.needs_prefill()).then(|| s.prompt_ids.len().saturating_sub(withheld + pf_pos))
        }),
        queued_rows,
    )
}

/// Rows a launch under the ITL budget takes (riders included), given the budget's measured rung:
/// the launch holds the riders, and the prompt keeps at least half the rung.
#[cfg(feature = "cuda")]
pub(super) fn itl_rung_rows(
    e: &crate::exec::gpu::GpuEngine,
    rung: usize,
    decode_rows: usize,
) -> usize {
    rung.max(e.pf_cover_rows(decode_rows * 2))
}

#[cfg(feature = "cuda")]
pub(super) fn pf_itl_budget_ms() -> u32 {
    crate::config::RuntimeConfig::get().pf_itl_budget_ms
}

#[cfg(feature = "cuda")]
pub(super) fn pf_itl_force() -> bool {
    crate::config::RuntimeConfig::get().pf_itl_force()
}

/// Backlog-gated ITL budget (ms) with graduated relaxation: holds `base_ms` while owed rows fit
/// one launch (`<= 1x budget_max`) or `force` is set, relaxes smoothly across `2x` (`1.5x base`)
/// and `4x` (`2.0x base`) backlog tiers to avoid a binary latency cliff on micro-bursts, and
/// yields to full-launch throughput (`None`) once sustained backlog exceeds `4x budget_max`.
#[cfg(feature = "cuda")]
pub(super) fn effective_itl_budget_ms(
    base_ms: f64,
    owed: usize,
    budget_max: usize,
    force: bool,
) -> Option<f64> {
    if base_ms <= 0.0 || budget_max == 0 {
        return None;
    }
    if force || owed <= budget_max {
        Some(base_ms)
    } else if owed <= budget_max.saturating_mul(2) {
        Some(base_ms * 1.5)
    } else if owed <= budget_max.saturating_mul(4) {
        Some(base_ms * 2.0)
    } else {
        None
    }
}

#[cfg(feature = "cuda")]
pub(super) fn pf_admit_overlap() -> bool {
    crate::config::RuntimeConfig::get().pf_admit_overlap
}

/// Waiting prompt rows once every slot below `ceiling` (the widest admission limit) is occupied;
/// 0 while one is free.
#[cfg(feature = "cuda")]
pub(super) fn overflow_rows(
    occupied: impl Iterator<Item = bool>,
    ceiling: usize,
    waiting_rows: impl Iterator<Item = usize>,
) -> usize {
    let mut n = 0;
    for o in occupied.take(ceiling) {
        if !o {
            return 0;
        }
        n += 1;
    }
    if n < ceiling {
        return 0;
    }
    waiting_rows.sum()
}

/// `PLOW_PF_ADMIT_OVERLAP`: a request whose admission waits for the next launch's host window.
#[cfg(feature = "cuda")]
pub(super) struct WindowAdmit {
    slot: usize,
    prompt: Vec<u32>,
    total: usize,
    prefix: Option<crate::memory::vmm::PrefixKey>,
    pin: Option<std::time::Duration>,
    session_end: bool,
    /// `None` until attempted.
    outcome: Option<Result<Option<usize>>>,
}

/// Prefill rows the launch being formed can still take before a fresh request's admission
/// is worth GPU time: with admitted rows already filling it, admission moves into the launch's
/// host window instead.
#[cfg(feature = "cuda")]
pub(super) struct AdmitRoom {
    ready: usize,
    left: usize,
}

/// Rows the launch being formed takes: `launch_cap`, or the ITL budget's rung when it applies.
#[cfg(feature = "cuda")]
pub(super) fn admit_launch_rows(launch_cap: usize, itl_rung: Option<usize>) -> usize {
    itl_rung.map_or(launch_cap, |rung| launch_cap.min(rung))
}

#[cfg(feature = "cuda")]
impl AdmitRoom {
    pub(super) fn new(ready: usize, launch_rows: usize, decode_rows: usize) -> Self {
        Self {
            ready,
            left: launch_rows.saturating_sub(decode_rows + ready),
        }
    }

    /// Nothing admitted to launch yet: admitting now is the only way the GPU gets work.
    pub(super) fn fits(&self, rows: usize) -> bool {
        self.ready == 0 || rows <= self.left
    }

    /// A fresh prompt of `rows` uncached rows: this launch takes at most one `chunk_cap` slice of
    /// it, as `ready` and [`Self::add`] count.
    pub(super) fn fits_prompt(&self, rows: usize, chunk_cap: usize) -> bool {
        self.fits(rows.min(chunk_cap))
    }

    pub(super) fn add(&mut self, rows: usize) {
        self.ready += rows;
        self.left = self.left.saturating_sub(rows);
    }
}

/// Admit `jobs` in order. Inside a launch window (`bounded`) the first always runs and the rest
/// only while the launch still runs: admission past the device's end delays this tick's tokens.
#[cfg(feature = "cuda")]
pub(super) fn admit_window(
    e: &mut crate::exec::gpu::GpuEngine,
    jobs: &mut [WindowAdmit],
    bounded: bool,
) -> WindowTime {
    let t = Instant::now();
    for (n, job) in jobs.iter_mut().enumerate() {
        if bounded && n > 0 && !e.launch_in_flight() {
            break;
        }
        // The job keeps its key until an attach consumes it: a wait (`Ok(None)`) hands it back
        // to the request, so the retry does not re-hash the prompt.
        if !e.has_staged_prefix(job.slot) {
            e.stage_prefix_key(job.slot, job.prefix.clone());
        }
        let admitted = e.admit_packed_slot(job.slot, &job.prompt, job.total);
        if let (Ok(Some(_)), Some(ttl)) = (&admitted, job.pin) {
            e.hold_session_prefix(job.slot, ttl);
        }
        if matches!(admitted, Ok(Some(_))) {
            e.set_session_end(job.slot, job.session_end);
        }
        job.outcome = Some(admitted);
    }
    WindowTime {
        admit_ms: t.elapsed().as_secs_f64() * 1e3,
        mode: if !bounded {
            WindowMode::Serial
        } else if e.launch_in_flight() {
            WindowMode::Hidden
        } else {
            WindowMode::Overran
        },
    }
}

/// How [`admit_window`]'s host time sat relative to the launch it rode.
#[cfg(feature = "cuda")]
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum WindowMode {
    /// After the launch completed: the tick's wall time is the launch plus the admissions.
    Serial,
    /// Inside the launch window, ended while the device still ran: the launch hid it.
    Hidden,
    /// Inside the launch window, ran past the device's end: where the launch ended is unknown.
    Overran,
}

#[cfg(feature = "cuda")]
#[derive(Clone, Copy, Debug)]
pub(super) struct WindowTime {
    pub(super) admit_ms: f64,
    pub(super) mode: WindowMode,
}

/// The launch time `RideCost` observes for a launch measured as `ms` (enqueue to completion,
/// tick wall time) that carried window admissions. Serial admissions add their host time to the
/// wall time, so it comes off exactly. Admissions hidden in the window cost nothing on the
/// device path; the restores they queued behind the launch stay in (one D2D snapshot copy each,
/// ~0.1 ms against a 25+ ms launch). An admission that ran past the device's end hides where the
/// launch ended, so that launch is not observed.
#[cfg(feature = "cuda")]
pub(super) fn ride_launch_ms(ms: f64, window: Option<WindowTime>) -> Option<f64> {
    match window {
        None => Some(ms),
        Some(w) => match w.mode {
            WindowMode::Serial => Some((ms - w.admit_ms).max(0.0)),
            WindowMode::Hidden => Some(ms),
            WindowMode::Overran => None,
        },
    }
}

/// A request whose admission waited (or never ran) takes its prefix key back.
#[cfg(feature = "cuda")]
pub(super) fn restore_prefix(
    request: &mut Option<crate::memory::vmm::PrefixKey>,
    job: Option<crate::memory::vmm::PrefixKey>,
) {
    if request.is_none() {
        *request = job;
    }
}

/// Apply [`admit_window`]'s outcomes to the slot table, as the pre-launch admission would have.
#[cfg(feature = "cuda")]
pub(super) fn apply_window(
    e: &crate::exec::gpu::GpuEngine,
    slots: &mut [Option<Slot>],
    jobs: &mut Vec<WindowAdmit>,
    arena: &Option<SharedKvState>,
    tick_fault: &mut Option<crate::DeviceErrorInfo>,
) {
    let (mut admitted, mut waiting, mut skipped) = (0usize, 0usize, 0usize);
    for job in jobs.drain(..) {
        let i = job.slot;
        let Some(request) = slots[i].as_mut() else {
            continue;
        };
        match job.outcome {
            None => {
                skipped += 1;
                restore_prefix(&mut request.prefix, job.prefix);
            }
            Some(Ok(Some(frontier))) => {
                admitted += 1;
                request.pf_pos = frontier;
                request.cached_tokens =
                    (e.attached_rows(i) as usize).max(request.resume.min(frontier));
            }
            Some(Ok(None)) => {
                waiting += 1;
                restore_prefix(&mut request.prefix, job.prefix);
            }
            Some(Err(err)) => {
                tracing::warn!(
                    slot = i,
                    error = %err,
                    error_code = ?err.device_code(),
                    fatal = err.is_fatal(),
                    "gpu: packed KV admission failed"
                );
                note_fault(tick_fault, &err);
                fail_slot(&mut slots[i], arena, err);
            }
        }
    }
    if packlog::on() {
        eprintln!("PACKLOG WINDOW admitted={admitted} waiting={waiting} skipped={skipped}");
    }
}

/// RTX-12 chunked packing: per-REQUEST cap on the prefill rows one request may
/// contribute to a single batched launch. `PLOW_PF_CHUNK=C` clamps each waiting
/// request's slice to `C` rows so the `per_launch` budget (`PLOW_PF_INTERLEAVE`)
/// is shared by up to `R ≈ budget/C` requests instead of monopolized by the
/// first big prompt. `0` = uncapped = today's byte-identical behaviour (the A/B
/// canary; packing is numerics-neutral, so C only changes which requests share
/// a launch, never any request's tokens). Default `0` (off), an expert override.
/// Unset and `0` both mean uncapped, so the default IS the zero sentinel.
/// Reads `RuntimeConfig::get().pf_chunk_rows()`.
#[cfg(feature = "cuda")]
pub(super) fn pf_chunk_rows() -> usize {
    crate::config::RuntimeConfig::get().pf_chunk_rows()
}

/// Pack prompt rows and optional decode feeds under the prefill quantum. Compact outputs
/// stop the pass before another launch can overwrite their logits. The legacy
/// route leaves the last prompt row for decode.
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub(super) fn gpu_prefill_batched_pass(
    e: &mut crate::exec::gpu::GpuEngine,
    slots: &mut [Option<Slot>],
    cap: usize,
    arena: &Option<SharedKvState>,
    cold: bool,
    compact: bool,
    bounded_tick: bool,
    completed: &mut Vec<(usize, u32)>,
    feeds: &mut Vec<(usize, u32)>,
    unified_output: &mut Vec<(u32, u32)>,
    dev_sampled: &mut bool,
    ride: &mut crate::sched::ride::RideCost,
    aging: std::time::Duration,
    queued_rows: usize,
    spans: &mut Vec<smallvec::SmallVec<[u32; 8]>>,
    metrics: &crate::obs::Metrics,
    policy: &crate::serve::policy::PolicyState,
) -> Option<crate::DeviceErrorInfo> {
    use crate::exec::gpu::PfBatchReq;

    completed.clear();
    *dev_sampled = false;
    // A CFG pair's partner row has no slot entry of its own, and its uncond logits are read at
    // the owner's row + 1: the unified batch carries neither, so pairs take the ordinary path.
    // Hopper PDL talker CUDA-graph decode stays on separate prefill + TalkerPdl decode rather
    // than hijacking decode rows into the slower packed-prefill interpreter path.
    let mut unified = e.token_batch_enabled()
        && !e.uses_talker_pdl()
        && !slots.iter().take(cap).flatten().any(|s| s.cfg.is_some());
    let row_body_max = unified.then(|| e.row_decode_rungs().next_back()).flatten();
    if row_body_max.is_some() {
        ride.enable_frame_costs();
    }
    // Whether this tick's decode rows may still leave the launch for their own step
    // (`sched::ride`): decided once, when the launch's bucket is known.
    let mut ride_open = unified && !feeds.is_empty() && row_body_max.is_none();
    let withheld = usize::from(!compact);
    spans.clear();
    let mut decode_rows = if unified { feeds.len() } else { 0 };
    let mut tick_fault: Option<crate::DeviceErrorInfo> = None;
    let budget_max = row_body_max.unwrap_or_else(|| e.pf_max_rows());
    if budget_max == 0 {
        return tick_fault;
    }
    // Overlay rows one launch can stage, when the packet splices host rows.
    let overlay_rows = e.tensor_bytes("in.encoder_overlay").map(|bytes| {
        let hidden = slots
            .iter()
            .flatten()
            .filter_map(|s| s.speech.as_deref())
            .find(|sp| !sp.overlay.is_empty())
            .map_or(1, |sp| sp.overlay.len() / sp.overlay_pos.len());
        bytes as usize / 4 / hidden.max(1)
    });
    let (launch_cap, launch_max) = if row_body_max.is_some() || (cold && !bounded_tick) {
        (budget_max, budget_max)
    } else {
        let (cap, max) = pf_launch_rows(e.pf_request_max_rows(), budget_max, policy);
        if decode_rows > 0 && crate::config::RuntimeConfig::get().pf_interleave.is_none() {
            (cap.min(4096), max.min(4096))
        } else {
            (cap, max)
        }
    };
    // Bound each candidate before fair sharing. Short requests return unused
    // rows to later candidates in the same launch.
    let chunk_cap = pf_chunk_rows().min(e.pf_request_max_rows());
    let stage = e.pf_stage_rows();
    let adaptive = policy.adaptive_packing();
    let overlap = unified && compact && pf_admit_overlap();
    let probe = if overlap { e.vmm_prefix_probe() } else { None };
    let mut window: Vec<WindowAdmit> = Vec::new();
    loop {
        let host_t = packlog::on().then(Instant::now);
        let mut room = overlap.then(|| {
            let ready: usize = (0..cap.min(slots.len()))
                .filter_map(|i| {
                    let (s, pf_pos) = pack_row(slots, i)?;
                    let n = s.prompt_ids.len();
                    (e.packed_slot_ready(i) && s.needs_prefill() && pf_pos + withheld < n)
                        .then(|| (n - withheld - pf_pos).min(chunk_cap))
                })
                .sum();
            // Under the ITL budget the launch takes only the budget's rung: rows ready past it do
            // not fill this launch, so a fresh request's admission belongs in the host window, not
            // in front of the launch its riders wait for. Pre-admission rows over-count the
            // backlog, so a budget this sees on is on at the launch too.
            let eff_budget = (decode_rows > 0)
                .then(|| {
                    effective_itl_budget_ms(
                        f64::from(pf_itl_budget_ms()),
                        itl_owed_rows(slots, cap, withheld, queued_rows),
                        budget_max,
                        pf_itl_force(),
                    )
                })
                .flatten();
            let rung = eff_budget
                .and_then(|ms| ride.rows_fit(ms))
                .map(|rung| itl_rung_rows(e, rung, decode_rows));
            AdmitRoom::new(ready, admit_launch_rows(launch_cap, rung), decode_rows)
        });
        for (i, slot) in slots.iter_mut().enumerate().take(cap) {
            // A P/D decode job is seated from its image (`gpu_seat_imports`), never prefilled.
            let Some(request) = slot.as_mut().filter(|s| s.needs_prefill()) else {
                continue;
            };
            if request.respond.is_closed() {
                if request.pf_pos > 0 {
                    metrics
                        .serving
                        .prefix_published_on_abort
                        .fetch_add(1, Ordering::Relaxed);
                }
                let discarded = request.prompt_ids.len().saturating_sub(request.pf_pos);
                if discarded > 0 {
                    metrics
                        .serving
                        .prefill_tokens_discarded_on_abort
                        .fetch_add(discarded as u64, Ordering::Relaxed);
                }
                e.retire_slot(i, true);
                if let Some(taken) = slot.take() {
                    release_kv(arena, taken.kv);
                }
                continue;
            }
            if request.prompt_ids.is_empty() {
                continue;
            }
            fit_speech_budget(request, e.max_ctx());
            let total = request.prompt_ids.len() + request.gen.max_tokens.max(1);
            let pair = request.cfg.is_some();
            let fresh_rows = room
                .as_ref()
                .filter(|_| {
                    !pair
                        && request.speech.is_none()
                        && request.resume == 0
                        && !e.packed_slot_ready(i)
                })
                .map(|_| {
                    let cached = probe.as_ref().map_or(0, |p| {
                        p.cached_rows_keyed(&request.prompt_ids, request.prefix.as_ref())
                    });
                    request.prompt_ids.len().saturating_sub(cached as usize)
                });
            if let (Some(room), Some(rows)) = (room.as_ref(), fresh_rows) {
                if !room.fits_prompt(rows, chunk_cap) {
                    window.push(WindowAdmit {
                        slot: i,
                        prompt: request.prompt_ids.clone(),
                        total,
                        prefix: request.prefix.take(),
                        pin: request.session.as_ref().and_then(|s| s.pin_ttl()),
                        session_end: request.session_end,
                        outcome: None,
                    });
                    continue;
                }
            }
            if request.pf_pos == 0 && !e.packed_slot_ready(i) && e.has_depth_stage() {
                let encoded = match request.speech.as_deref_mut() {
                    Some(sp) => {
                        let keyed = sp.encode.take().map_or(Ok(()), |encode| {
                            encode(sp, &mut request.prompt_ids)
                                .map_err(crate::RuntimeError::Rejected)
                        });
                        // Frame rows' embeddings come from their staged codes, not their ids.
                        keyed
                    }
                    None => Ok(()),
                };
                if let Err(err) = encoded {
                    note_fault(&mut tick_fault, &err);
                    fail_slot(slot, arena, err);
                    continue;
                }
                configure_speech_prefix(e, i, request);
            }
            let admitted = (|| -> Result<()> {
                reconcile_slot_prefix(request, e.slot_prefix_epoch());
                for row in [i, i + 1].into_iter().take(1 + pair as usize) {
                    let fresh = !e.packed_slot_ready(row);
                    if fresh && request.resume > 0 {
                        request.resume = e.resume_slot(row, request.resume);
                    }
                    if fresh && row == i && request.prefix.is_some() && !e.has_staged_prefix(row) {
                        e.stage_prefix_key(row, request.prefix.clone());
                    }
                    let Some(frontier) = e.admit_packed_slot(row, &request.prompt_ids, total)?
                    else {
                        continue;
                    };
                    if let Some(ttl) = request
                        .session
                        .as_ref()
                        .and_then(|s| s.pin_ttl())
                        .filter(|_| fresh)
                    {
                        e.hold_session_prefix(row, ttl);
                    }
                    if fresh {
                        e.set_session_end(row, request.session_end);
                    }
                    if fresh
                        && request
                            .speech
                            .as_ref()
                            .is_some_and(|sp| sp.pos_base.is_some())
                    {
                        // A decode launch covering this row before its prompt is in must not find
                        // a stale base above the reset position (`EmbedPosBf16` traps on pos < base).
                        e.write_tensor_ordered(
                            "in.pos_base",
                            (row * 4) as u64,
                            &0u32.to_le_bytes(),
                        )?;
                    }
                    match request.cfg.as_mut().filter(|_| row != i) {
                        Some(run) => run.partner_pf = frontier,
                        None => {
                            request.pf_pos = frontier;
                            let prev_cached = request.cached_tokens;
                            request.cached_tokens =
                                (e.attached_rows(i) as usize).max(request.resume.min(frontier));
                            if request.cached_tokens > 0 && prev_cached == 0 {
                                metrics
                                    .serving
                                    .prefill_adopted
                                    .fetch_add(1, Ordering::Relaxed);
                            }
                        }
                    }
                }
                Ok(())
            })();
            match admitted {
                Ok(_) => {
                    if e.packed_slot_ready(i) {
                        // Attached (or missed): the key is spent; a wait keeps it for the retry.
                        request.prefix = None;
                    }
                    if let (Some(room), Some(rows)) = (room.as_mut(), fresh_rows) {
                        if e.packed_slot_ready(i) {
                            room.add(rows.min(chunk_cap));
                        }
                    }
                }
                Err(err) => {
                    tracing::warn!(
                        slot = i,
                        error = %err,
                        error_code = ?err.device_code(),
                        fatal = err.is_fatal(),
                        "gpu: packed KV admission failed"
                    );
                    note_fault(&mut tick_fault, &err);
                    fail_slot(slot, arena, err);
                }
            }
        }
        // Gather candidate spans directly; counting admitted rows and filtering slots in one pass.
        let now = Instant::now();
        let candidates: Vec<crate::sched::step::Candidate> = (0..cap.min(slots.len()))
            .filter_map(|i| {
                let (s, pf_pos) = pack_row(slots, i)?;
                let n = s.prompt_ids.len();
                if !e.packed_slot_ready(i) || !s.needs_prefill() || n == 0 || pf_pos + withheld >= n
                {
                    return None;
                }
                let publish = e
                    .pf_publish_cap_for(i, &s.prompt_ids, pf_pos, chunk_cap)
                    .min(e.state_capture_cut(i, &s.prompt_ids, pf_pos));
                let mut remaining = e
                    .pf_plan_slice(n - withheld - pf_pos, chunk_cap)
                    .min(publish);
                if s.mm.as_deref().is_some_and(|j| j.spans()) {
                    remaining = plow_asset::multimodal::span_chunk_rows(
                        &s.prompt_ids[..n - withheld],
                        pf_pos,
                        remaining,
                        chunk_cap.min(publish),
                        stage,
                    );
                }
                let n_rows = u32::try_from(remaining).ok().filter(|&r| r > 0)?;
                let slot_u32 = u32::try_from(i).ok()?;
                let kv_row0 = u32::try_from(pf_pos).ok()?;
                let span = packet::dev::PrefillSpan {
                    row0: 0,
                    n_rows,
                    slot: slot_u32,
                    flags: 0,
                    kv_row0,
                    kv_len: kv_row0 + n_rows,
                    state_slot: slot_u32,
                    program: 0,
                };
                Some(crate::sched::step::Candidate {
                    arrival: crate::sched::step::shortest_first_key(
                        n - withheld - pf_pos,
                        now.saturating_duration_since(s.arrived),
                        aging,
                    ),
                    span,
                    packable: true,
                    planned: true,
                })
            })
            .collect();
        if candidates.is_empty() {
            if !window.is_empty() {
                admit_window(e, &mut window, false);
                apply_window(e, slots, &mut window, arena, &mut tick_fault);
            }
            return tick_fault;
        }
        let avail: usize = candidates.iter().map(|c| c.span.n_rows as usize).sum();
        // `RideCost` keys both the decision and the launch it observes by the prefill bucket:
        // keyed by the launch's own bucket, a riding launch that spills (4096 + 63 into 4160)
        // records under a bucket the decision never asks about, and the rider cost is never learned.
        // ITL budget (`PLOW_PF_ITL_BUDGET_MS`): with decode rows riding, the launch takes the
        // widest rung whose measured launch time fits the budget, so a rider's wait is bounded
        // and a long prompt runs as several launches. Riders always ride under a budget: a
        // separate decode step after the launch would add a step to their wait. A launch with
        // an indivisible media span runs unbudgeted (a span cannot be cut to a rung).
        // A backlog wider than one full launch means prefill is the bottleneck: every extra launch
        // costs its fixed overhead in capacity (H100 26B: ~24 ms; at 2.2 sess/s the cap cost 18% of
        // prefill rows/s), so the budget yields to throughput until the backlog drains.
        let eff_itl_ms = (row_body_max.is_none() && decode_rows > 0)
            .then(|| {
                effective_itl_budget_ms(
                    f64::from(pf_itl_budget_ms()),
                    itl_owed_rows(slots, cap, withheld, queued_rows),
                    budget_max,
                    pf_itl_force(),
                )
            })
            .flatten();
        let budget_on = eff_itl_ms.is_some();
        let media_spans = candidates.iter().any(|c| {
            slots[c.span.slot as usize]
                .as_ref()
                .is_some_and(|s| s.mm.as_deref().is_some_and(|j| j.spans()))
        });
        let itl_cap = match eff_itl_ms {
            Some(ms) if !media_spans => ride.rows_within(ms),
            _ => None,
        };
        // The rung holds the riders too: their rows are reserved inside it. The prompt keeps at
        // least half the rung, so many riders widen the rung instead of starving the prompt.
        let itl_cap = itl_cap.map(|cap| itl_rung_rows(e, cap, decode_rows));
        let (launch_cap, launch_max) = match itl_cap {
            Some(cap) => (
                launch_cap.min(cap.saturating_sub(decode_rows).max(1)),
                launch_max.min(cap),
            ),
            None => (launch_cap, launch_max),
        };
        let ride_key = e.pf_pack_budget(avail.min(launch_cap));
        if std::mem::take(&mut ride_open)
            && !budget_on
            && avail.min(launch_cap) > 2048
            && !ride.ride(ride_key, feeds.len())
        {
            unified = false;
            decode_rows = 0;
        }
        let per_launch = launch_cap.min(launch_max.saturating_sub(decode_rows));
        if row_body_max.is_some() && per_launch == 0 {
            return tick_fault;
        }
        // Every overlay row of a launch is staged at once: bound its rows by the overlay's.
        let per_launch = per_launch.min(overlay_rows.unwrap_or(usize::MAX)).max(1);
        let per_launch = if adaptive {
            let mut queue: Vec<(u64, usize)> = candidates
                .iter()
                .map(|c| (c.arrival, c.span.n_rows as usize))
                .collect();
            queue.sort_unstable_by_key(|&(arrival, _)| arrival);
            let rows: Vec<usize> = queue.into_iter().map(|(_, rows)| rows).collect();
            queue_pack_rows(&rows, pf_chunk_cost_rows(), per_launch)
        } else {
            per_launch
        };
        let rows = avail.min(per_launch);
        let bucket = e.pf_pack_budget(rows);
        // Under the unified token batch the decode rows ride in this launch, and the batch takes the
        // smallest bucket holding every row.
        // An indivisible media span cut by a trim would leave the launch empty: it spills instead.
        let trim = row_body_max.is_none()
            && !media_spans
            && trim_for_riders(
                bucket,
                e.pf_cover_rows(rows.min(bucket) + decode_rows),
                decode_rows,
                rows,
                avail - rows,
                |r| ride.rung_ms(e.pf_cover_rows(r)),
            );
        let per_launch = if trim {
            bucket.saturating_sub(decode_rows).max(1)
        } else {
            bucket
        }
        .min(per_launch);
        let step = crate::sched::step::plan(
            e.step_backend(),
            crate::sched::step::Tick {
                cap_rows: u32::try_from(per_launch).unwrap_or(u32::MAX),
                packing: true,
                rotate: crate::config::RuntimeConfig::get().pf_rotate(),
                turn: e.prefill_turn(),
                slots: cap.min(slots.len()),
            },
            if unified {
                feeds.iter().map(|&(i, _)| i as u32).collect::<Vec<_>>()
            } else {
                Vec::new()
            },
            &candidates,
            |_| u32::try_from(per_launch).ok(),
            |_| u32::MAX,
        );
        let mut pack: Vec<_> = step
            .launches
            .first()
            .map(|launch| launch.spans.as_slice())
            .unwrap_or(&[])
            .iter()
            .map(|span| {
                (
                    span.slot as usize,
                    span.kv_row0 as usize,
                    span.n_rows as usize,
                )
            })
            .filter_map(|(i, c0, len)| {
                // A share cut by the planner must still not split a media span.
                let (s, _) = pack_row(slots, i)?;
                if !s.mm.as_deref().is_some_and(|j| j.spans()) {
                    return Some((i, c0, len));
                }
                let len = plow_asset::multimodal::span_safe_rows(&s.prompt_ids, c0, len, stage);
                (len > 0).then_some((i, c0, len))
            })
            .collect();
        if row_body_max.is_none() && unified && decode_rows > 0 && !media_spans {
            let rows: usize = pack.iter().map(|p| p.2).sum();
            let cut = rider_cut(
                rows,
                decode_rows,
                avail.saturating_sub(rows),
                |r| e.pf_cover_rows(r),
                |r| ride.rung_ms(e.pf_cover_rows(r)),
            );
            cut_pack_tail(&mut pack, cut);
        }
        if row_body_max.is_some() && !feeds.is_empty() {
            let budget = feeds
                .iter()
                .filter_map(|(i, _)| {
                    slots[*i]
                        .as_ref()?
                        .speech
                        .as_ref()?
                        .first_audio
                        .as_ref()?
                        .frame_budget()?
                        .frame_budget_ms()
                })
                .min_by(f64::total_cmp);
            if let Some(budget) = budget {
                let rows: usize = pack.iter().map(|p| p.2).sum();
                let spans: smallvec::SmallVec<[_; 16]> = pack
                    .iter()
                    .map(|&(i, c0, n)| {
                        (
                            n,
                            slots[i]
                                .as_ref()
                                .is_some_and(|s| c0 + n == s.prompt_ids.len()),
                        )
                    })
                    .collect();
                let fit = ride.frame_rows_within(e.row_decode_rungs(), decode_rows, &spans, budget);
                cut_pack_tail(&mut pack, rows - fit);
            }
        }
        if pack.is_empty() {
            if !window.is_empty() {
                admit_window(e, &mut window, false);
                apply_window(e, slots, &mut window, arena, &mut tick_fault);
            }
            return tick_fault;
        }
        if let Some(t) = host_t {
            eprintln!(
                "PACKLOG PACK reqs={} rows={} decode_feeds={} unified={} itl_cap={} admit_plan_us={:.0}",
                pack.len(),
                pack.iter().map(|p| p.2).sum::<usize>(),
                feeds.len(),
                unified,
                itl_cap.unwrap_or(0),
                t.elapsed().as_secs_f64() * 1e6
            );
        }
        // Riders' drafts fill the rows the launch's bucket pads anyway, within the terminal's
        // sample rows (one per rider and per packed prompt). Drafted before the launch's clock:
        // the ride costs price launches, not drafts.
        if row_body_max.is_none() && unified && compact && !feeds.is_empty() {
            let rows = pack.iter().map(|p| p.2).sum::<usize>() + feeds.len();
            let slack = e
                .pf_cover_rows(rows)
                .saturating_sub(rows)
                .min(e.batch().saturating_sub(feeds.len() + pack.len()));
            gpu_spec_riders(e, feeds, slots, slack, spans);
        }
        let riders = if unified { feeds.len() } else { 0 };
        let mut window_time: Option<WindowTime> = None;
        let t_launch = Instant::now();
        let pen = e.dev_penalty();
        let pen_synced = gpu_pen_sync(
            e,
            slots,
            pack.iter()
                .map(|p| p.0)
                .chain(feeds.iter().map(|f| f.0).filter(|_| unified)),
        );
        // A token batch refused before its first launch left every slot as it was: its prompts
        // run without riders and the riders take their own decode step, instead of failing.
        let mut refused = false;
        let res = if unified {
            use plow_asset::token_batch::{Phase, Request, Selection};
            // A feed or pack entry whose slot vanished mid-tick is skipped, not a panic:
            // the tick thread must outlive one inconsistent row, and the slot re-feeds
            // next tick from live state.
            let decode = feeds.iter().enumerate().filter_map(|(f, &(i, ref token))| {
                let slot = slots[i].as_ref()?;
                let span = spans.get(f).filter(|t| t.len() > 1);
                Some(Request {
                    id: i as u32,
                    slot: i as u32,
                    state_slot: i as u32,
                    generation: e.slot_generation(i)?,
                    phase: if span.is_some() {
                        Phase::Verify
                    } else {
                        Phase::Decode
                    },
                    tokens: span.map_or(std::slice::from_ref(token), |t| t.as_slice()),
                    prompt_len: slot.prompt_ids.len() as u32,
                    selection: Selection::default(),
                })
            });
            let prefill = pack.iter().filter_map(|&(i, c0, len)| {
                let slot = slots[i].as_ref()?;
                Some(Request {
                    id: i as u32,
                    slot: i as u32,
                    state_slot: i as u32,
                    generation: e.slot_generation(i)?,
                    phase: Phase::Prefill,
                    tokens: slot.prompt_ids.get(c0..c0.checked_add(len)?)?,
                    prompt_len: slot.prompt_ids.len() as u32,
                    selection: Selection::default(),
                })
            });
            let requests: smallvec::SmallVec<[_; 16]> = decode.chain(prefill).collect();
            let stepped = pen_synced.is_ok();
            let result = if let Err(err) = pen_synced {
                Err(err)
            } else if e.packed_depth_enabled() || overlay_rows.is_some() {
                let sampled = e.dev_sample_enabled();
                *dev_sampled = sampled;
                let spec = |slot: u32, j: u32| ride_row_spec(slots, feeds, spans, pen, slot, j);
                e.token_batch_step_staged(
                    &requests,
                    unified_output,
                    sampled.then_some(
                        &spec as &dyn Fn(u32, u32) -> Option<crate::exec::gpu::DevSample>,
                    ),
                    &mut |e| {
                        if !window.is_empty() {
                            window_time = Some(admit_window(e, &mut window, true));
                        }
                    },
                    &mut |e, plan| {
                        let pack: smallvec::SmallVec<[_; 16]> = plan
                            .spans
                            .iter()
                            .map(|s| (s.slot as usize, s.kv_row0 as usize, s.n_rows as usize))
                            .collect();
                        if overlay_rows.is_some() {
                            gpu_speech_pack_inputs(e, slots, &pack)?;
                        }
                        gpu_speech_pack_codes(e, slots, &pack)?;
                        if e.has_depth_stage() {
                            e.stage_depth_decode_codes(plan)?;
                        }
                        Ok(())
                    },
                )
            } else if !window.is_empty() {
                let sampled = e.dev_sample_enabled();
                *dev_sampled = sampled;
                let spec = |slot: u32, j: u32| ride_row_spec(slots, feeds, spans, pen, slot, j);
                let spec: Option<&dyn Fn(u32, u32) -> Option<crate::exec::gpu::DevSample>> =
                    sampled.then_some(&spec);
                let jobs = &mut window;
                let timed = &mut window_time;
                e.token_batch_step_window(&requests, unified_output, spec, &mut |e| {
                    *timed = Some(admit_window(e, jobs, true));
                })
            } else if e.dev_sample_enabled() {
                // Stochastic rows draw on the device: a host draw downloads the row's 512 KiB of
                // logits and walks the vocabulary once per row, serially, inside the tick.
                *dev_sampled = true;
                e.token_batch_step_sampled(&requests, unified_output, &|slot, j| {
                    ride_row_spec(slots, feeds, spans, pen, slot, j)
                })
            } else {
                e.token_batch_step(&requests, unified_output)
            };
            if result.is_ok() {
                completed.extend(
                    unified_output
                        .iter()
                        .map(|&(slot, token)| (slot as usize, token)),
                );
            } else if stepped
                && e.token_batch_refused_before_launch()
                && matches!(result, Err(crate::RuntimeError::Rejected(_)))
            {
                refused = true;
            }
            result
        } else {
            let staged = pen_synced
                .and_then(|()| match overlay_rows {
                    Some(_) => gpu_speech_pack_inputs(e, slots, &pack),
                    None => Ok(()),
                })
                .and_then(|()| gpu_speech_pack_codes(e, slots, &pack));
            let reqs: Vec<PfBatchReq> = pack
                .iter()
                .map(|&(i, c0, len)| PfBatchReq {
                    slot: i,
                    prompt: &pack_row(slots, i).expect("packed row is live").0.prompt_ids,
                    c0,
                    len,
                })
                .collect();
            staged
                .and_then(|()| {
                    if compact {
                        e.prefill_batched_complete(&reqs, completed)
                    } else {
                        e.prefill_batched(&reqs)
                    }
                })
                .and_then(|()| {
                    // Completed prompts' logits sit in compact rows 0.. in `completed` order.
                    if !e.dev_sample_enabled() || completed.is_empty() {
                        return Ok(());
                    }
                    let specs: smallvec::SmallVec<[crate::exec::gpu::DevSample; 16]> = completed
                        .iter()
                        .map(|&(i, _)| {
                            slots[i]
                                .as_ref()
                                .and_then(|s| dev_row_spec(s, pen))
                                .unwrap_or_else(crate::exec::gpu::DevSample::greedy)
                        })
                        .collect();
                    if specs.iter().all(|s| s.temp <= 0.0) {
                        return Ok(());
                    }
                    let mut ids: smallvec::SmallVec<[u32; 16]> =
                        smallvec::smallvec![0; specs.len()];
                    let rows: smallvec::SmallVec<[u32; 16]> =
                        completed.iter().map(|&(i, _)| i as u32).collect();
                    e.sample_rows_on_device(&specs, &rows, &mut ids)?;
                    for (entry, id) in completed.iter_mut().zip(ids) {
                        entry.1 = id;
                    }
                    *dev_sampled = true;
                    Ok(())
                })
        }
        .and_then(|()| {
            if e.packed_depth_enabled() && !completed.is_empty() {
                gpu_compact_depth_frames(e, slots, completed)?;
            }
            Ok(())
        });
        if !window.is_empty() {
            // A launch without a host window (the decode rows left it) admits them now.
            if window.iter().all(|job| job.outcome.is_none()) && !unified {
                window_time = Some(admit_window(e, &mut window, false));
            }
            apply_window(e, slots, &mut window, arena, &mut tick_fault);
        }
        // Admissions cost the same at any rung: left in, they would price the rung, and every rung
        // below it in turn, out of the ITL budget; skipped, steady arrivals froze the estimates.
        // `ride_launch_ms` takes out what the host measured.
        let observed = ride_launch_ms(t_launch.elapsed().as_secs_f64() * 1e3, window_time);
        if let (true, Some(ms)) = (res.is_ok(), observed) {
            ride.observe_launch(ride_key, riders, ms);
            // The rung actually launched: the smallest bucket holding the packed rows and riders.
            // `rows_within` (the ITL budget) and `trim_for_riders` read it.
            let rung = e.pf_cover_rows(pack.iter().map(|p| p.2).sum::<usize>() + riders);
            ride.observe_rung(rung, ms);
            if row_body_max.is_some() {
                let rows = pack.iter().map(|p| p.2).sum::<usize>() + riders;
                if let Some(rung) = e.row_decode_rungs().find(|&r| r >= rows) {
                    ride.observe_frame(rung, completed.len(), ms);
                }
            }
            if packlog::on() {
                eprintln!(
                    "PACKLOG RIDE rung={rung} riders={riders} ms={ms:.2} window={}",
                    window_time.map_or("none", |w| match w.mode {
                        WindowMode::Serial => "serial",
                        WindowMode::Hidden => "hidden",
                        WindowMode::Overran => "overran",
                    })
                );
            }
        } else if packlog::on() && res.is_ok() {
            eprintln!("PACKLOG RIDE skipped window=overran");
        }
        match res {
            Ok(()) => {
                if *dev_sampled {
                    gpu_pen_counted(e, slots, completed.iter().map(|c| c.0), 1);
                }
                if unified {
                    feeds.clear();
                }
                for &(i, c0, len) in &pack {
                    set_pack_frontier(slots, i, c0 + len);
                }
                let last_slot = pack.last().expect("pack is non-empty").0;
                let last_finished = slots[last_slot]
                    .as_ref()
                    .map(|s| s.pf_pos + withheld >= s.prompt_ids.len())
                    .unwrap_or(true);
                if last_finished {
                    e.advance_prefill_turn(last_slot);
                }
            }
            Err(err) if refused && row_body_max.is_none() => {
                tracing::warn!(
                    error = %err,
                    riders = feeds.len(),
                    packed = pack.len(),
                    "gpu: token batch refused before launch; prefill runs without riders"
                );
                unified = false;
                decode_rows = 0;
                spans.clear();
                *dev_sampled = false;
                continue;
            }
            Err(err) => {
                // The shared launch failed — every packed request loses.
                tracing::warn!(
                    error = %err,
                    error_code = ?err.device_code(),
                    fatal = err.is_fatal(),
                    packed = pack.len(),
                    "gpu: batched prefill failed"
                );
                note_fault(&mut tick_fault, &err);
                let msg = err.to_string();
                if unified {
                    for (i, _) in feeds.drain(..) {
                        fail_slot(&mut slots[i], arena, fanout_err(&err, &msg));
                        e.retire_slot(i, false);
                    }
                }
                for &(i, _, _) in &pack {
                    if let Some(owner) = pack_owner(slots, i) {
                        fail_slot(&mut slots[owner], arena, fanout_err(&err, &msg));
                    }
                    if unified {
                        e.retire_slot(i, false);
                    }
                }
                return tick_fault;
            }
        }
        if row_body_max.is_some() || !completed.is_empty() || !cold || bounded_tick {
            return tick_fault; // bounded stall: decode now, next pack next tick
        }
        // Cold path: stop as soon as any request is ready so its first token
        // fires this tick; the rest continue next tick (with decoders live).
        let any_ready = pack.iter().any(|&(i, _, _)| {
            slots[i].as_ref().is_some_and(|s| {
                e.packed_slot_ready(i)
                    && s.needs_prefill()
                    && !s.prompt_ids.is_empty()
                    && packed_prompt_done(slots, i, withheld)
            })
        });
        if any_ready {
            return tick_fault;
        }
    }
}
