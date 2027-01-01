use super::*;

/// A message leaves the channel without its job being queued or seated (the dispatcher exits).
pub(super) fn note_dequeued(msg: &MuxMsg, metrics: &Metrics) {
    if matches!(msg, MuxMsg::Job(_, _)) {
        note_left(metrics);
    }
}

/// A job leaves the queue: seated, answered or dropped.
pub(super) fn note_left(metrics: &Metrics) {
    metrics.queued_requests.fetch_sub(1, Ordering::Relaxed);
}

pub(super) fn note_drain(
    done: tokio::sync::oneshot::Sender<()>,
    draining: &mut bool,
    drain_done: &mut Option<tokio::sync::oneshot::Sender<()>>,
    late_drains: &mut Vec<tokio::sync::oneshot::Sender<()>>,
) {
    *draining = true;
    match drain_done {
        None => *drain_done = Some(done),
        Some(_) => late_drains.push(done),
    }
}

/// Bound eager host-tier prefetches to the front of the wait queue so deep burst queues do not
/// flood PCIe and self-evict device prefix blocks before the head waiters are admitted.
pub(super) const PREFETCH_LOOKAHEAD: usize = 8;

fn prefetch_head(
    waiting: &mut std::collections::VecDeque<(Job, Instant)>,
    prefix: Option<&crate::memory::vmm::PrefixProbe>,
) {
    let Some(p) = prefix.filter(|p| p.host_tier()) else {
        return;
    };
    for (job, _) in waiting.iter_mut().take(PREFETCH_LOOKAHEAD) {
        if job.opts.prefetched {
            continue;
        }
        if job.opts.prefix.is_none() {
            job.opts.prefix = Some(p.key(&job.prompt_ids));
        }
        p.prefetch(&job.prompt_ids, job.opts.prefix.as_ref());
        job.opts.prefetched = true;
    }
}

/// Moves every message on the channel into the dispatcher: jobs onto the back of `waiting`
/// (`drain_waiting_session` seats them in seat order), drains into the drain state. Returns the
/// jobs moved.
#[allow(clippy::too_many_arguments)]
pub(super) fn drain_channel(
    rx: &mut mpsc::Receiver<MuxMsg>,
    waiting: &mut std::collections::VecDeque<(Job, Instant)>,
    load: &mut LoadEstimator,
    metrics: &Metrics,
    draining: &mut bool,
    drain_done: &mut Option<tokio::sync::oneshot::Sender<()>>,
    late_drains: &mut Vec<tokio::sync::oneshot::Sender<()>>,
    prefix: Option<&crate::memory::vmm::PrefixProbe>,
) -> usize {
    let mut jobs = 0;
    while let Ok(msg) = rx.try_recv() {
        match msg {
            MuxMsg::Job(job, arrived) => {
                note_arrival(job.arrived, load, metrics);
                waiting.push_back((job, arrived));
                jobs += 1;
            }
            MuxMsg::Drain(done) => note_drain(done, draining, drain_done, late_drains),
        }
    }
    if jobs > 0 {
        prefetch_head(waiting, prefix);
    }
    jobs
}

pub(super) fn note_arrival(now: Instant, load: &mut LoadEstimator, metrics: &Metrics) {
    if packlog::on() {
        if let Some(gap) = load.lambda.since_last(now) {
            eprintln!("PACKLOG ARRIVE gap_us={}", gap.as_micros());
        }
    }
    let lambda = load.lambda.observe(now);
    metrics
        .lambda_milli
        .store((lambda * 1000.0) as u64, Ordering::Relaxed);
}

/// How long a request may sit in `waiting` before it stops yielding to younger arrivals, as a
/// multiple of the SLO. The queue is backfill-first on purpose — a small request should take a
/// slot a large one cannot use — but unbounded backfill is precisely what starves the large one,
/// because every small admission it yields to shrinks the budget it is waiting for.
pub(super) const AGING_SLO_MULTIPLE: f64 = 4.0;
/// Floor under the aging bound, so a tiny `--slo-ms` cannot turn the queue strictly FIFO.
pub(super) const AGING_FLOOR_MS: f64 = 1_000.0;
/// How long a request may sit in `waiting` at all, as a multiple of the SLO.
pub(super) const QUEUE_TTL_SLO_MULTIPLE: f64 = 40.0;
/// Floor under the TTL. Deliberately far above the aging bound: a 70k prompt queueing behind
/// live sequences for several seconds is the system working, not a failure, so the TTL only
/// catches a request nothing is going to serve.
pub(super) const QUEUE_TTL_FLOOR_MS: f64 = 30_000.0;

/// Wait after which a queued request blocks the backfill behind it.
#[inline]
pub(super) fn queue_aging_ms(slo_ms: f64) -> f64 {
    (slo_ms.max(0.0) * AGING_SLO_MULTIPLE).max(AGING_FLOOR_MS)
}

/// Wait after which a queued request is shed: never under the throughput class, else derived.
#[inline]
pub(super) fn queue_ttl_ms_for(slo_ms: f64, policy: &crate::serve::policy::PolicyState) -> f64 {
    queue_ttl_with(slo_ms, policy.queue_ttl_ms())
}

#[cfg(test)]
#[inline]
pub(super) fn queue_ttl_ms(slo_ms: f64) -> f64 {
    let policy = crate::serve::policy::PolicyState::new(crate::serve::policy::objective());
    queue_ttl_ms_for(slo_ms, &policy)
}

/// `Some(ms <= 0)` never sheds.
#[inline]
pub(super) fn queue_ttl_with(slo_ms: f64, set: Option<f64>) -> f64 {
    match set {
        Some(ms) if ms > 0.0 => ms,
        Some(_) => f64::INFINITY,
        None => (slo_ms.max(0.0) * QUEUE_TTL_SLO_MULTIPLE).max(QUEUE_TTL_FLOOR_MS),
    }
}

/// What to do with an entry in `waiting` before it is retried.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Queued {
    /// Try to seat it.
    Retry,
    /// The client is gone. Drop it silently — there is nobody to answer.
    Disconnected,
    /// It has waited past the TTL. Answer 429 and drop it.
    Expired,
}

/// The queue-entry policy, kept pure so the two ways a waiting request leaves without running
/// are decided in one place.
#[inline]
pub(super) fn queue_verdict_for(
    closed: bool,
    waited_ms: f64,
    slo_ms: f64,
    class: JobClass,
    policy: &crate::serve::policy::PolicyState,
) -> Queued {
    if closed {
        Queued::Disconnected
    } else if waited_ms > queue_ttl_ms_for(slo_ms, policy) * class.ttl_scale() {
        Queued::Expired
    } else {
        Queued::Retry
    }
}

#[cfg(test)]
#[inline]
pub(super) fn queue_verdict(closed: bool, waited_ms: f64, slo_ms: f64, class: JobClass) -> Queued {
    let policy = crate::serve::policy::PolicyState::new(crate::serve::policy::objective());
    queue_verdict_for(closed, waited_ms, slo_ms, class, &policy)
}

/// Whether the decode quantum drops to one step. Prefill is pending, so the next chunk must not
/// wait behind a K-step quantum. With nothing queued, a slot freed last tick counts too: its
/// successor is usually a round trip away, and a K-step quantum lets the next completion land in
/// the same wave (two prefills back to back; 15000/C4 TTFT 1099 -> 627 ms). With a queue, only a
/// waiter that can be seated now is worth the single step: at saturation there is always a queue,
/// and dropping to one step for it alone meant the K = 8 quantum never ran. A slot the quantum
/// would finish needs nothing here: the engine already ends the quantum at the first row's
/// `max_tokens`, so its seat frees at the end of the quantum.
pub(super) fn quantum_yields(
    prefilling: bool,
    freed_last_tick: bool,
    queued: bool,
    seatable: impl FnOnce() -> bool,
) -> bool {
    prefilling || if queued { seatable() } else { freed_last_tick }
}

/// The queue head could take an idle slot inside the admission window now: the KV budget (live
/// sequences; retained rows give way) and the downstream stage both have room for it.
pub(super) fn waiter_seatable(
    waiting: &std::collections::VecDeque<(Job, Instant)>,
    slots: &[Option<Slot>],
    admission_limit: usize,
    kv_budget: Option<crate::sched::admission::KvBudget>,
    downstream_full: bool,
) -> bool {
    let Some((head, _)) = waiting.front() else {
        return false;
    };
    if downstream_full
        || !slots[..admission_limit.min(slots.len())]
            .iter()
            .any(Option::is_none)
    {
        return false;
    }
    let pair = head.opts.speech.as_ref().is_some_and(|s| s.cfg.is_some());
    let want = reserved_kv_rows_with_cap(
        head.prompt_ids.len(),
        head.gen.max_tokens,
        0,
        crate::sched::admission::KV_SOFT_RESERVE_OUTPUT_TOKENS,
    ) * (1 + pair as u64);
    kv_budget.is_none_or(|b| {
        let live = slots.iter().flatten().map(|s| {
            reserved_kv_rows_with_cap(
                s.prompt_ids.len(),
                s.gen.max_tokens,
                s.out_ids.len(),
                s.output_cap as usize,
            ) * (1 + s.cfg.is_some() as u64)
        });
        b.fits_requests(live.chain(std::iter::once(want)))
    })
}

/// Seat order of a queued request: class first; within a class, every request that has waited
/// `bound` oldest first, then continuing session turns, then requests opening a session, each by
/// [`Fair`] round, then arrival. A continuing turn overtakes a new session by at most `bound`.
#[inline]
pub(super) fn seat_order(
    class: JobClass,
    continuing: bool,
    round: u64,
    arrived: Instant,
    now: Instant,
    bound: std::time::Duration,
) -> (JobClass, u8, u64, Instant) {
    let tier = if now.saturating_duration_since(arrived) >= bound {
        0
    } else if continuing {
        1
    } else {
        2
    };
    (class, tier, if tier == 0 { 0 } else { round }, arrived)
}

/// Round-robin across tenants (start-time fair queuing, one unit per request): a job's round is
/// the later of the current round and its tenant's previous job's round + 1, so a tenant with
/// many queued jobs takes one seat per round while each other tenant takes theirs, and one
/// tenant's jobs keep their arrival order. Jobs without a tenant start at the current round,
/// which keeps their arrival order too. The round advances to each seated job's.
#[derive(Default)]
pub(super) struct Fair {
    round: u64,
    next: FxHashMap<u64, u64>,
}

/// Tenants [`Fair`] remembers before it forgets those with no job past the current round.
pub(super) const FAIR_TENANTS: usize = 4096;

impl Fair {
    pub(super) fn start(&mut self, tenant: Option<u64>) -> u64 {
        let round = self.round.max(1);
        let Some(t) = tenant else { return round };
        if self.next.len() >= FAIR_TENANTS {
            let now = self.round;
            self.next.retain(|_, next| *next > now);
        }
        let next = self.next.entry(t).or_insert(round);
        let start = round.max(*next);
        *next = start + 1;
        start
    }

    pub(super) fn seated(&mut self, round: u64) {
        self.round = self.round.max(round);
    }
}

/// The head of the queue keeps its seat against [`cache_first`] once it has waited this long.
pub(super) const CACHE_FIRST_WAIT_MS: f64 = QUEUE_TTL_FLOOR_MS;

/// Cache-aware admission, the throughput class's retention rule: of the waiters in the head's
/// class (`heads` = class and wait per waiter, in seat order; `rows` = rows each attaches from
/// the prefix cache), seat first the one attaching the most rows when that beats the head by a
/// block. FIFO under cyclic session reuse seats exactly the session whose prefix LRU evicted
/// last; this seats sessions still cached, so their turns keep it. The head keeps its seat once
/// it has waited [`CACHE_FIRST_WAIT_MS`]. Returns the waiter to seat ahead of the head.
pub(super) fn cache_first(heads: &[(JobClass, f64)], rows: &[u32], block: u32) -> Option<usize> {
    let (&(class, waited), &head_rows) = heads.first().zip(rows.first())?;
    if waited >= CACHE_FIRST_WAIT_MS {
        return None;
    }
    let peers = heads
        .iter()
        .take_while(|h| h.0 == class)
        .count()
        .min(rows.len());
    let (best, &best_rows) = rows[..peers]
        .iter()
        .enumerate()
        .rev()
        .max_by_key(|&(_, r)| *r)?;
    (best > 0 && best_rows >= head_rows.saturating_add(block)).then_some(best)
}

/// Each waiter's attachable prefix rows ([`JobOpts::cached`]), recomputed only when the cache
/// moved since: under one lock, from block hashes each job carries (handler-hashed, or hashed
/// here once with no lock held).
pub(crate) fn refresh_cached_rows(
    waiting: &mut std::collections::VecDeque<(Job, Instant)>,
    probe: &crate::memory::vmm::PrefixProbe,
) {
    let gen = probe.generation();
    let stale = |job: &Job| job.opts.cached.is_none_or(|(g, _)| g != gen);
    if !waiting.iter().any(|(job, _)| stale(job)) {
        return;
    }
    for (job, _) in waiting
        .iter_mut()
        .filter(|(job, _)| job.opts.prefix.is_none())
    {
        job.opts.prefix = Some(probe.key(&job.prompt_ids));
    }
    let held = probe.rows_locked();
    for (job, _) in waiting.iter_mut().filter(|(job, _)| stale(job)) {
        job.opts.cached = Some((gen, held.rows(&job.prompt_ids, job.opts.prefix.as_ref())));
    }
}

#[inline]
pub(super) fn waited_ms(now: Instant, arrived: Instant) -> f64 {
    now.saturating_duration_since(arrived).as_secs_f64() * 1e3
}

/// How long a request waits at admission for its boundary's host restore (a 170 MB boundary
/// lands in under 10 ms; a backlog of them is the bound).
pub(super) const RESTORE_HOLD_MS: f64 = 50.0;

/// One pass over the wait queue: sweep what will never run, then seat what fits.
///
/// Two fairness rules on top of the backfill:
///
/// * **Sweep.** A disconnected client and a request past its TTL both hold a queue entry they
///   will never use. The per-request disconnect check in [`admit_into`] only fires when a slot
///   is free, so with a full slot table those entries used to sit in `waiting` indefinitely,
///   counting against the queue bound and inflating the backlog the rung controller widens
///   against. Sweeping is unconditional and costs one atomic load per queued entry.
/// * **Aging.** The first request that does not fit and has waited past
///   [`queue_aging_ms`] stops the pass. Younger requests keep backfilling until then, so the
///   throughput win is preserved; after it, the aged request is only waiting on retirement,
///   which is bounded. Without this a large request is starved forever by a stream of small
///   ones: each small admission it yields to consumes the very budget it needs.
///
/// A request that can never fit is not this function's problem — [`seat`] answers
/// [`Denied::ExceedsWholeBudget`] terminally, so the aging rule can never block on one.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(super) fn drain_waiting(
    waiting: &mut std::collections::VecDeque<(Job, Instant)>,
    slots: &mut [Option<Slot>],
    admission_limit: usize,
    now: Instant,
    slo_ms: f64,
    arena: Option<&SharedKvState>,
    metrics: &Arc<Metrics>,
    health: &EngineHealth,
    kv_budget: Option<crate::sched::admission::KvBudget>,
    downstream_full: bool,
) {
    let policy = crate::serve::policy::PolicyState::new(crate::serve::policy::objective());
    drain_waiting_session(
        waiting,
        slots,
        admission_limit,
        now,
        slo_ms,
        arena,
        metrics,
        health,
        kv_budget,
        downstream_full,
        &mut Retention::off(),
        None,
        &mut Fair::default(),
        &policy,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn drain_waiting_session(
    waiting: &mut std::collections::VecDeque<(Job, Instant)>,
    slots: &mut [Option<Slot>],
    admission_limit: usize,
    now: Instant,
    slo_ms: f64,
    arena: Option<&SharedKvState>,
    metrics: &Arc<Metrics>,
    health: &EngineHealth,
    kv_budget: Option<crate::sched::admission::KvBudget>,
    downstream_full: bool,
    retention: &mut Retention,
    prefix: Option<&crate::memory::vmm::PrefixProbe>,
    fair: &mut Fair,
    policy: &crate::serve::policy::PolicyState,
) {
    waiting.retain(|(job, arrived)| {
        let class = job.opts.class;
        match queue_verdict_for(
            job.respond.is_closed(),
            waited_ms(now, *arrived),
            slo_ms,
            class,
            policy,
        ) {
            Queued::Retry => true,
            Queued::Disconnected => {
                metrics.queued_requests.fetch_sub(1, Ordering::Relaxed);
                false
            }
            Queued::Expired => {
                metrics.queued_requests.fetch_sub(1, Ordering::Relaxed);
                if !crate::serve::pd::refuse(job, &metrics.admit_shed) {
                    return false;
                }
                let _ = job
                    .respond
                    .try_send(StreamChunk::Err(crate::RuntimeError::Rejected(format!(
                        "queued {:.0} ms past the {:.0} ms queue TTL",
                        waited_ms(now, *arrived),
                        queue_ttl_ms_for(slo_ms, policy) * class.ttl_scale()
                    ))));
                false
            }
        }
    });

    let lim = admission_limit.min(slots.len());
    if waiting.is_empty() {
        return;
    }

    for (job, _) in waiting.iter_mut().filter(|(job, _)| job.opts.round == 0) {
        job.opts.round = fair.start(job.opts.tenant);
    }
    let bound = crate::serve::cosched::max_wait();
    let order = |(job, arrived): &(Job, Instant)| {
        seat_order(
            job.opts.class,
            job.opts.continuing,
            job.opts.round,
            *arrived,
            now,
            bound,
        )
    };
    let queue = waiting.make_contiguous();
    if !queue.is_sorted_by_key(order) {
        queue.sort_by_key(order);
    }
    if !slots[..lim].iter().any(Option::is_none) {
        prefetch_head(waiting, prefix);
        return;
    }
    let aging = queue_aging_ms(slo_ms);
    // Attachable rows per waiter, once per pass: admissions within it barely move the cache.
    let probe = prefix.filter(|_| {
        policy.cache_aware_admission()
            && slots[..admission_limit.min(slots.len())]
                .iter()
                .any(Option::is_none)
    });
    let mut rows: std::collections::VecDeque<u32> = probe
        .map(|p| {
            refresh_cached_rows(waiting, p);
            waiting
                .iter()
                .map(|(job, _)| job.opts.cached.map_or(0, |(_, rows)| rows))
                .collect()
        })
        .unwrap_or_default();
    let mut heads: std::collections::VecDeque<(JobClass, f64)> = if probe.is_some() {
        waiting
            .iter()
            .map(|(job, arrived)| (job.opts.class, waited_ms(now, *arrived)))
            .collect()
    } else {
        Default::default()
    };
    let mut still: std::collections::VecDeque<(Job, Instant)> = std::collections::VecDeque::new();
    while slots[..admission_limit.min(slots.len())]
        .iter()
        .any(Option::is_none)
    {
        let (job, arrived) = if let Some(p) = probe {
            if let Some(i) = cache_first(
                heads.make_contiguous(),
                rows.make_contiguous(),
                p.block_rows(),
            ) {
                rows.remove(i);
                heads.remove(i);
                Metrics::inc(&metrics.cache_first_admissions);
                match waiting.remove(i) {
                    Some(entry) => entry,
                    None => break,
                }
            } else {
                rows.pop_front();
                heads.pop_front();
                match waiting.pop_front() {
                    Some(entry) => entry,
                    None => break,
                }
            }
        } else {
            rows.pop_front();
            heads.pop_front();
            match waiting.pop_front() {
                Some(entry) => entry,
                None => break,
            }
        };
        // A boundary restore in flight (`PrefixProbe::prefetch`): the request waits for the
        // copy here, not in the engine stream where every slot would wait with it. Bounded:
        // past it the gather orders itself behind the fence.
        if let Some(p) = prefix.filter(|p| p.host_tier()) {
            if waited_ms(now, arrived) < p.restore_hold_ms().max(RESTORE_HOLD_MS)
                && p.restore_pending(&job.prompt_ids, job.opts.prefix.as_ref())
            {
                if packlog::on() {
                    eprintln!(
                        "PACKLOG HELD kind=restore waited_ms={:.1} prompt={}",
                        waited_ms(now, arrived),
                        job.prompt_ids.len()
                    );
                }
                still.push_back((job, arrived));
                continue;
            }
        }
        let round = job.opts.round;
        let live_before = slots[..lim].iter().filter(|s| s.is_some()).count();
        match admit_session(
            slots,
            admission_limit,
            job,
            arrived,
            arena,
            metrics,
            health,
            kv_budget,
            downstream_full,
            retention,
        ) {
            Some(held) => {
                if packlog::on() {
                    eprintln!(
                        "PACKLOG HELD kind=admit waited_ms={:.1} prompt={}",
                        waited_ms(now, held.1),
                        held.0.prompt_ids.len()
                    );
                }
                let blocks = waited_ms(now, held.1) >= aging;
                still.push_back(held);
                if blocks {
                    break;
                }
            }
            None => {
                metrics.queued_requests.fetch_sub(1, Ordering::Relaxed);
                let live_after = slots[..lim].iter().filter(|s| s.is_some()).count();
                if live_after > live_before {
                    // Seated: count it active now, not at the next loop top a long prefill tick away,
                    // so a load reader (the DP router) never sees it in neither gauge.
                    fair.seated(round);
                    metrics.slots_active.fetch_add(1, Ordering::Relaxed);
                }
            }
        }
    }
    if !still.is_empty() {
        still.append(waiting);
        *waiting = still;
    }
    prefetch_head(waiting, prefix);
}

/// Place a job into the first idle slot, asking the arena for the KV
/// footprint upfront. Under temporary KV pressure the request remains queued without occupying
/// a slot. The prompt arrives pre-tokenized (see [`Job::prompt_ids`]).
/// Returns the job UNADMITTED when the KV budget cannot back it yet; the caller holds it and
/// retries before taking anything newer. That is the whole backpressure mechanism: a request
/// the device cannot back stays in the queue instead of being dispatched into a fault.
///
/// `limit` bounds which slots a NEW request may take (the decode-rung admission window); the
/// budget is charged over every live slot, including those above the limit, because their KV is
/// just as resident.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(super) fn admit_into(
    slots: &mut [Option<Slot>],
    limit: usize,
    job: Job,
    arrived: Instant,
    arena: Option<&SharedKvState>,
    metrics: &Arc<Metrics>,
    health: &EngineHealth,
    kv_budget: Option<crate::sched::admission::KvBudget>,
    downstream_full: bool,
) -> Option<(Job, Instant)> {
    admit_session(
        slots,
        limit,
        job,
        arrived,
        arena,
        metrics,
        health,
        kv_budget,
        downstream_full,
        &mut Retention::off(),
    )
}

/// [`admit_into`] with session retention: a session request resumes its retained slot when its
/// rows still match; a retained slot never holds back a live request (the least recently used
/// one is evicted for it, and for the KV budget).
#[allow(clippy::too_many_arguments)]
pub(super) fn admit_session(
    slots: &mut [Option<Slot>],
    limit: usize,
    mut job: Job,
    arrived: Instant,
    arena: Option<&SharedKvState>,
    metrics: &Arc<Metrics>,
    health: &EngineHealth,
    kv_budget: Option<crate::sched::admission::KvBudget>,
    downstream_full: bool,
    retention: &mut Retention,
) -> Option<(Job, Instant)> {
    if job.respond.is_closed() {
        return None;
    }

    if let Some(import) = job.opts.import.as_mut() {
        import.poll();
        if import.abandoned() {
            return None;
        }
    }

    let pair = job.opts.speech.as_ref().is_some_and(|s| s.cfg.is_some());
    let normal_reserve = crate::sched::admission::KV_RESERVE_OUTPUT_TOKENS;
    let soft_reserve = crate::sched::admission::KV_SOFT_RESERVE_OUTPUT_TOKENS;
    let seq_upper =
        reserved_kv_rows_with_cap(job.prompt_ids.len(), job.gen.max_tokens, 0, normal_reserve)
            as i64;
    // A CFG pair holds two engine slots' KV.
    let want = seq_upper as u64 * (1 + pair as u64);
    let soft_upper =
        reserved_kv_rows_with_cap(job.prompt_ids.len(), job.gen.max_tokens, 0, soft_reserve) as i64;
    let soft_want = Some(soft_upper as u64 * (1 + pair as u64));
    let lim = limit.min(slots.len());
    let session = job.opts.session.as_deref().map(|t| t.session.clone());
    let resume = job
        .opts
        .session
        .as_deref()
        .and_then(|t| {
            retention
                .table
                .lookup(&t.session, &t.keys, pair, lim, Instant::now())
        })
        .filter(|r| slots[r.slot].is_none() && (!pair || slots[r.slot + 1].is_none()))
        // Frame rows are not keyed by their ids: a retained sequence cannot vouch for them.
        .filter(|_| {
            job.opts
                .speech
                .as_ref()
                .is_none_or(|s| s.frame_codes.is_empty())
        });
    let find_free = |slots: &[Option<Slot>], table: &crate::serve::session::RetainTable| {
        if pair {
            (0..lim.saturating_sub(1)).step_by(2).find(|&i| {
                slots[i].is_none()
                    && slots[i + 1].is_none()
                    && !table.holds(i)
                    && !table.holds(i + 1)
            })
        } else {
            (0..lim).find(|&i| slot_free(slots, i) && !table.holds(i))
        }
    };
    // Decode launches cover every slot up to the highest live one, so a retained slot must not push
    // a live request past the rung the live set already runs (or the slack): evict the least
    // recently used retained slot below it instead, and resume only where a fresh seat would not
    // sit lower.
    let floor = retention.floor(slots.iter().rposition(Option::is_some).map_or(0, |i| i + 1));
    let resume = resume.filter(|r| r.slot < floor || slots[..r.slot].iter().all(Option::is_some));
    let mut free_slot = match resume {
        Some(r) => Some(r.slot),
        None => find_free(slots, &retention.table),
    };
    while free_slot.is_none() && retention.table.evict_lru(lim, None) {
        free_slot = find_free(slots, &retention.table);
    }
    while let Some(f) = free_slot.filter(|&f| resume.is_none() && f >= floor) {
        if !retention.table.evict_lru(f, None) {
            break;
        }
        free_slot = find_free(slots, &retention.table);
    }
    // Idle slots that cannot take this job (a lone slot for a pair, a live pair's partner) free
    // up as requests retire: queue, do not refuse.
    if free_slot.is_none() && !(pair && slots.len() < 2) && slots[..lim].iter().any(Option::is_none)
    {
        return Some((job, arrived));
    }
    // Held through the seat: the manager reads `reserved` and installs a co-tenant cap between
    // admissions, never inside one.
    let mut share = metrics.kv_share.lock();
    let kv_budget = kv_budget.map(|mut b| {
        if let Some(cap) = share.cap {
            b.budget_bytes = b.budget_bytes.min(cap);
        }
        b
    });
    let seated = loop {
        let committed = slots
            .iter()
            .flatten()
            .map(|s| {
                reserved_kv_rows_with_cap(
                    s.prompt_ids.len(),
                    s.gen.max_tokens,
                    s.out_ids.len(),
                    s.output_cap as usize,
                ) * (1 + s.cfg.is_some() as u64)
            })
            .chain(retention.table.rows_except(session.as_deref()));
        match seat(
            matches!(health, EngineHealth::Dead(_)),
            free_slot,
            want,
            soft_want,
            committed,
            kv_budget,
            downstream_full,
        ) {
            Err(Denied::KvBudgetFull { .. })
                if retention.table.evict_lru(usize::MAX, session.as_deref()) => {}
            seated => break seated,
        }
    };
    let (idx, output_cap) = match seated {
        Ok(seated) => {
            if let Some(budget) = kv_budget {
                share.reserved =
                    reserved_kv_bytes(budget, slots) + budget.bytes_for_rows(seated.admitted_rows);
            }
            drop(share);
            let cap = if seated.is_soft {
                soft_reserve as u32
            } else {
                normal_reserve as u32
            };
            (seated.slot, cap)
        }
        Err(denied) => {
            drop(share);
            // Retryable: stays queued, says nothing, costs no slot. This is the whole
            // backpressure mechanism.
            if denied.is_retryable() {
                if let Denied::KvBudgetFull { want } = denied {
                    Metrics::inc(&metrics.kv_budget_denials);
                    tracing::debug!(
                        want,
                        max_rows = kv_budget.map(|b| b.max_rows()).unwrap_or(0),
                        "mux: KV budget full — request stays queued"
                    );
                }
                return Some((job, arrived));
            }
            // Terminal: answer the stream with the reason this request can never be seated.
            let err = match denied {
                Denied::EngineDead => {
                    // The poisoning itself was logged once; this stays at debug so a request
                    // flood does not become a log flood.
                    tracing::debug!("mux: engine dead — request rejected");
                    let EngineHealth::Dead(info) = health else {
                        unreachable!("seat only returns EngineDead for a dead engine")
                    };
                    crate::RuntimeError::DeviceFault { info: info.clone() }
                }
                Denied::NoFreeSlot => {
                    tracing::warn!(
                        capacity = slots.len(),
                        "mux: no free slot — request rejected"
                    );
                    crate::RuntimeError::Rejected("engine at capacity — no free slot".into())
                }
                Denied::ExceedsWholeBudget { want, max_rows } => {
                    tracing::warn!(
                        want,
                        max_rows,
                        "mux: request exceeds the whole KV budget — rejected"
                    );
                    crate::RuntimeError::ContextLength(format!(
                        "request reserves {want} tokens; this device can back {max_rows} across \
                         all concurrent sequences"
                    ))
                }
                Denied::KvBudgetFull { .. } | Denied::DownstreamFull => {
                    unreachable!("handled as retryable above")
                }
            };
            // Counted for every terminal denial. Kept separate from the admission-shed path:
            // both end as a 429, but shedding is the controller dropping live work because
            // predicted wait passed the SLO, while these are arrival meeting a hard limit.
            if crate::serve::pd::refuse(&job, &metrics.rejected) {
                let _ = job.respond.try_send(StreamChunk::Err(err));
            }
            return None;
        }
    };

    let kv = if let Some(arena) = arena {
        match arena.lock().arena.allocate_slot(seq_upper) {
            Ok(h) => Some(h),
            Err(e) => {
                if !crate::serve::pd::refuse(&job, &metrics.rejected) {
                    return None;
                }
                tracing::warn!(error = %e, seq_upper, "mux: kv arena OOM — request shed");
                let _ = job
                    .respond
                    .try_send(StreamChunk::Err(crate::RuntimeError::Oom(format!(
                        "kv: {e}"
                    ))));
                return None;
            }
        }
    } else {
        None
    };

    let telemetry = match (&job.opts.export, job.opts.import.as_mut()) {
        (Some(_), _) => Some(RequestMetrics::leg(
            Arc::clone(metrics),
            Leg::Prefill,
            arrived,
            job.arrived,
            job.prompt_ids.len(),
            job.gen.max_tokens,
        )),
        (_, Some(import)) => {
            if let Some(payload) = import.payload() {
                let first = payload.first;
                import.outcome.settle();
                Some(RequestMetrics::leg(
                    Arc::clone(metrics),
                    Leg::Decode { first },
                    import.arrived,
                    job.arrived,
                    job.prompt_ids.len(),
                    job.gen.max_tokens,
                ))
            } else {
                import.metrics = Some(Arc::clone(metrics));
                None
            }
        }
        _ => Some(RequestMetrics::leg(
            Arc::clone(metrics),
            Leg::Whole,
            arrived,
            job.arrived,
            job.prompt_ids.len(),
            job.gen.max_tokens,
        )),
    };
    if let Some(session) = &session {
        retention.table.forget(session);
    }
    let resume = resume.filter(|r| r.slot == idx).map_or(0, |r| r.rows);
    let speech = job.opts.speech.is_some();
    slots[idx] = Some(Slot {
        output_cap,
        session_end: job.opts.session_end,
        session: retention.seat(job.opts.session, idx, pair, speech, resume, metrics),
        resume,
        telemetry,
        prompt_ids: job.prompt_ids,
        out_ids: Vec::new(),
        dev_pen_counted: usize::MAX,
        gen: job.gen,
        arrived: job.arrived,
        stop_tail: String::new(),
        stop_pending: String::new(),
        respond: TickSender::new(
            job.respond,
            job.opts.speech.as_ref().is_some_and(|s| s.batch_delivery),
        ),
        prefix_offset: 0,
        read_offset: 0,
        executed: 0,
        step: 0,
        pf_pos: 0,
        cached_tokens: 0,
        slot_prefix_keys: None,
        kv,
        class: job.opts.class,
        raw_tokens: job.opts.raw_tokens,
        turn: job
            .opts
            .turn
            .as_ref()
            .and_then(|k| crate::serve::turns::table().times(k)),
        turn_key: job.opts.turn,
        cfg: pair.then(|| {
            Box::new(CfgRun {
                rng: job
                    .opts
                    .speech
                    .as_ref()
                    .and_then(|s| s.cfg.as_ref()?.seed)
                    .map(crate::text::sample::SplitMix::new),
                partner_pf: 0,
                cond: Vec::new(),
                uncond: Vec::new(),
                scratch: Vec::new(),
                dev_seeded: false,
                uncond_hidden: Vec::new(),
            })
        }),
        first_out: job.opts.speech.as_ref().is_some_and(|s| s.first_tokens > 0),
        first_handoff: 0,
        speech: job.opts.speech,
        held: Vec::new(),
        held_finish: None,
        parked_at: None,
        lp: None,
        frame: None,
        prefix: job.opts.prefix,
        mm: job.opts.mm,
        export: job.opts.export,
        import: job.opts.import,
    });
    None
}

/// Whether slot `i` is idle and not the reserved partner of a live CFG owner.
pub(super) fn slot_free(slots: &[Option<Slot>], i: usize) -> bool {
    slots[i].is_none() && !(i % 2 == 1 && slots[i - 1].as_ref().is_some_and(|s| s.cfg.is_some()))
}

/// Return a slot's KV blocks to the arena (no-op when the slot never got one).
pub(super) fn release_kv(arena: &Option<SharedKvState>, handle: Option<SlotHandle>) {
    if let (Some(a), Some(h)) = (arena.as_ref(), handle) {
        a.lock().arena.release_slot(h);
    }
}

/// Terminate a failing slot: release its KV allocation and notify the client.
#[allow(dead_code)]
pub(super) fn fail_slot(
    slot_opt: &mut Option<Slot>,
    arena: &Option<SharedKvState>,
    err: crate::RuntimeError,
) {
    if let Some(taken) = slot_opt.take() {
        release_kv(arena, taken.kv);
        if taken.telemetry.is_none()
            && taken
                .import
                .as_ref()
                .is_some_and(|i| !i.outcome.report_abort())
        {
            return;
        }
        let _ = taken.respond.try_send(StreamChunk::Err(err));
    }
}

#[cfg(any(feature = "cuda", test))]
pub(super) fn quarantine_tick_resources<R>(
    slots: &mut [Option<Slot>],
    resources: R,
    err: &crate::RuntimeError,
) {
    std::mem::forget(resources);
    let (closed, receiver) = mpsc::channel(1);
    drop(receiver);
    let msg = err.to_string();
    for slot in slots {
        if let Some(mut retained) = slot.take() {
            let respond = std::mem::replace(&mut retained.respond, closed.clone().into());
            let _ = respond.try_send(StreamChunk::Err(fanout_err(err, &msg)));
            // A failed drain cannot authorize freeing KV, overlays or pending copy sources.
            std::mem::forget(retained);
        }
    }
}

/// Terminate all active feed slots with the given error.
#[allow(dead_code)]
#[cfg(any(feature = "cuda", feature = "hsa", feature = "cpu", test))]
pub(super) fn fail_feeds(
    slots: &mut [Option<Slot>],
    feeds: &[(usize, u32)],
    arena: &Option<SharedKvState>,
    err: &crate::RuntimeError,
) {
    let msg = err.to_string();
    for &(slot, _) in feeds {
        fail_slot(&mut slots[slot], arena, fanout_err(err, &msg));
    }
}

/// Close every live slot with `FinishReason::Preempted` — the stream carries
/// everything generated so far plus honest usage, and the slot frees exactly
/// as it does when a client disconnects mid-generation (the sanctioned
/// teardown path: take the slot, release its KV; the engine's sequence slot
/// is reclaimed on the next admit).
pub(super) async fn preempt_slots(slots: &mut [Option<Slot>], arena: &Option<SharedKvState>) {
    for slot_opt in slots.iter_mut() {
        let Some(mut slot) = slot_opt.take() else {
            continue;
        };
        if let Some(telemetry) = slot.telemetry.as_mut() {
            telemetry.finish(FinishReason::Preempted, slot.executed);
        } else if let Some(import) = slot.import.as_mut() {
            if !import.preempt() {
                release_kv(arena, slot.kv);
                continue;
            }
        }
        let done = StreamChunk::Done {
            executed: slot.executed,
            reason: FinishReason::Preempted,
            usage: crate::serve::stream::TokenUsage {
                prompt_tokens: slot.prompt_ids.len(),
                cached_tokens: slot.cached_tokens,
                completion_tokens: slot.out_ids.len(),
                think: slot
                    .gen
                    .think
                    .as_deref()
                    .map(crate::serve::think::ThinkCtl::report),
            },
        };
        // A dropped terminal is not a lost token — it is a 500 ("stream ended
        // without a finish reason") on the buffered path and a stream that
        // just stops on SSE. `try_send` alone lost it whenever the client's
        // 32-slot channel happened to be full, which is precisely the client
        // that is behind and most needs telling why its answer stopped.
        //
        // `Closed` needs no delivery (the handler is gone). `Full` waits, but
        // bounded: the dispatcher is on its way out and must not be pinned by
        // a client that has stopped reading without disconnecting.
        match slot.respond.try_send(done) {
            Ok(()) => {}
            Err(mpsc::error::TrySendError::Closed(_)) => {}
            Err(mpsc::error::TrySendError::Full(done)) => {
                if tokio::time::timeout(TERMINAL_DELIVERY, slot.respond.send(done))
                    .await
                    .is_err()
                {
                    tracing::warn!(
                        "preempt: client did not drain in {}ms — terminal chunk dropped",
                        TERMINAL_DELIVERY.as_millis()
                    );
                }
            }
        }
        release_kv(arena, slot.kv);
    }
}

/// How long a preempt waits for a backpressured client to make room for its
/// terminal chunk before giving up on it.
pub(super) const TERMINAL_DELIVERY: std::time::Duration = std::time::Duration::from_millis(250);

/// Refresh `obs.indirection[KV_PAGES]` from the arena: for each live row (in
/// compact order — idle slots and slots without a KV handle are skipped) write
/// the per-`(row, layer)` **seq-slot base** — the address of that sequence's
/// `(kv=0, head=0)` head-slot in the layer's pool. The attention kernel adds the
/// separable per-head tail `(kv·kv_heads + head)·max_seqs·head_slot_bytes` using
/// the pool geometry, so one entry per `(row, layer)` suffices (no per-head slot
/// blow-up in the model-sized `KV_PAGES` region).
///
/// Layout is **row-major**: `KV_PAGES.start + row*n_layers + layer`, matching how
/// a batched attention kernel indexes a `B×L` tile. The range is allocated for the
/// mux capacity up front, so every live row fits by construction.
///
/// Called from both the batched and fallback tick paths just before the bucket
/// walk so a real attention kernel would see fresh addresses on dispatch. In the
/// CPU reference the interpreter's `StepObserver::on_fire` for `Body::Flash`
/// snapshots this range into `obs.kv_writes` — the phase-4b1 consumer — proving
/// the compiler-emitted addresses reach the fire site.
///
/// `live` is an iterator over each active slot's `SlotHandle`, in the row order
/// the caller intends. Free-standing so unit tests can drive it without
/// constructing a mux.
pub(super) fn refresh_indirection<I>(
    obs: &mut RunObserver,
    live: I,
    arena: &Option<SharedKvState>,
    kv_pages_range: std::ops::Range<usize>,
) where
    I: IntoIterator<Item = SlotHandle>,
{
    // Wipe the region so stale entries from a prior (possibly wider) tick
    // never leak into the current dispatch.
    for i in kv_pages_range.clone() {
        obs.indirection.set(i, 0);
    }
    let Some(arena) = arena.as_ref() else { return };
    let arena = arena.lock();
    let n_layers = arena.arena.n_layers();
    if n_layers == 0 {
        return;
    }

    for (row, handle) in live.into_iter().enumerate() {
        for layer in 0..n_layers {
            let idx = kv_pages_range.start + row * n_layers + layer;
            debug_assert!(idx < kv_pages_range.end);
            let addr = arena.arena.seq_slot_base(handle, layer).unwrap_or(0);
            obs.indirection.set(idx, addr);
        }
    }
}

/// Iterator adapter: the `SlotHandle` of every live slot with a KV allocation.
/// Idle slots and no-KV slots are skipped so the row order stays compact.
pub(super) fn live_kv_rows(slots: &[Option<Slot>]) -> impl Iterator<Item = SlotHandle> + '_ {
    slots.iter().filter_map(|s| s.as_ref()?.kv)
}

/// Once demand exceeds the entire engine, meter ingress in units of completed
/// requests. Seating one waiter returns one credit, even under continuous load.
pub(super) struct BurstPacer {
    since: Instant,
    last_pressure: Instant,
    shed: u64,
    completed: u64,
    width: usize,
    previous_rate: Option<f64>,
    prefill: crate::obs::serving::LatencyWindow,
    ttft: crate::obs::serving::LatencyWindow,
    queue: usize,
    step: BurstStep,
}

impl BurstPacer {
    fn completions(metrics: &Metrics) -> u64 {
        let [stop, length] = &metrics.serving.success;
        stop.load(Ordering::Relaxed)
            .saturating_add(length.load(Ordering::Relaxed))
    }

    pub(super) fn new(now: Instant, metrics: &Metrics, width: usize) -> Self {
        Self {
            since: now,
            last_pressure: now,
            completed: Self::completions(metrics),
            shed: metrics.shed_queue.load(Ordering::Relaxed),
            width,
            previous_rate: None,
            prefill: metrics.serving.prefill.latency_window(),
            ttft: metrics.serving.ttft.latency_window(),
            queue: 1,
            step: BurstStep::Hold,
        }
    }

    pub(super) fn limit(&self, free: usize) -> usize {
        free.saturating_add(self.queue)
    }

    pub(super) fn observe(
        &mut self,
        now: Instant,
        metrics: &Metrics,
        width: usize,
        queued: usize,
    ) -> Option<BurstStep> {
        let shed = metrics.shed_queue.load(Ordering::Relaxed);
        if shed != self.shed || queued > self.queue {
            self.last_pressure = now;
            self.shed = shed;
        } else if now.saturating_duration_since(self.last_pressure).as_secs() >= 2 {
            return None;
        }

        // Never attribute completions from a previous width to a new probe.
        if self.width != width {
            if self.width > width {
                self.previous_rate = None;
            }
            self.width = width;
            self.since = now;
            self.completed = Self::completions(metrics);
            self.prefill = metrics.serving.prefill.latency_window();
            self.ttft = metrics.serving.ttft.latency_window();
            self.step = BurstStep::Hold;
        }
        let elapsed = now.saturating_duration_since(self.since).as_secs_f64();
        if elapsed >= 2.0 {
            let total = Self::completions(metrics);
            let rate = total.saturating_sub(self.completed) as f64 / elapsed;
            self.since = now;
            self.completed = total;
            // Leave at least 600 ms of a 1 s TTFT budget for prefill.
            let prefill = metrics
                .serving
                .prefill
                .window_quantile_ms(&mut self.prefill, 90)
                .unwrap_or(600.0);
            let wait_ms = (1000.0 - prefill).clamp(0.0, 400.0);
            let predicted = ((rate * wait_ms / 1000.0) as usize).clamp(1, 5);
            // A mean completion rate can hide stalls behind long prefills.
            let ttft = metrics.serving.ttft.window_quantile_ms(&mut self.ttft, 90);
            let cap = match ttft {
                Some(ms) if ms > 1000.0 => self.queue.saturating_sub(1).max(1),
                Some(_) => self.queue + 1,
                None => self.queue,
            };
            self.queue = predicted.min(cap);
            self.step = match self.previous_rate {
                Some(prev) if rate < prev * 0.9 => BurstStep::Retreat,
                Some(prev) if rate <= prev * 1.03 => BurstStep::Hold,
                _ if rate > 0.0 => BurstStep::Probe,
                _ => BurstStep::Hold,
            };
            self.previous_rate = Some(rate);
        }
        Some(self.step)
    }
}

/// CoDel-style sustained queue-sojourn backpressure: trips only when the standing queue head has
/// waited >= `target_ms` continuously for `sojourn` with at least one full batch queued, and
/// clears with 25% hysteresis once wait drops below `0.75 * target_ms` or queue drains.
pub(super) struct CodelQueueGuard {
    target_ms: f64,
    sojourn: std::time::Duration,
    above_since: Option<Instant>,
    pub(super) shedding: bool,
}

impl CodelQueueGuard {
    pub(super) fn new(target_ms: f64) -> Self {
        Self {
            target_ms: target_ms.max(1_000.0),
            sojourn: std::time::Duration::from_secs(2),
            above_since: None,
            shedding: false,
        }
    }

    pub(super) fn reset(&mut self) {
        self.above_since = None;
        self.shedding = false;
    }

    pub(super) fn update(
        &mut self,
        now: Instant,
        oldest_wait_ms: f64,
        queued: usize,
        admission: usize,
        live: usize,
        capacity: usize,
    ) -> bool {
        if live == 0 && queued == 0 {
            self.reset();
            return false;
        }
        let floor = admission.max(1);
        let total_inflight = live.saturating_add(queued);
        // Require total in-flight demand strictly above compiled engine capacity so closed-loop
        // `c <= capacity` workloads on any model (including slow long-context prefills) never
        // trip false 429s, while open-loop overload past capacity arms cleanly. Apply 25% capacity
        // hysteresis on clear so shedding does not flap around `live + queued == capacity`.
        let overloaded =
            queued >= floor && total_inflight > capacity && oldest_wait_ms >= self.target_ms;
        let capacity_clear = (capacity.saturating_mul(3)) / 4;
        if overloaded {
            let since = *self.above_since.get_or_insert(now);
            if now.saturating_duration_since(since) >= self.sojourn {
                self.shedding = true;
            }
        } else if oldest_wait_ms < self.target_ms * 0.75
            || queued < floor
            || total_inflight <= capacity_clear
        {
            self.above_since = None;
            self.shedding = false;
        } else if !self.shedding {
            self.above_since = None;
        }
        self.shedding
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::vmm::{VmmGeometry, VmmKv, VmmOps};
    use crate::Result;
    use std::sync::atomic::AtomicU64;

    #[derive(Default)]
    struct StubVmmOps {
        next: AtomicU64,
    }

    impl VmmOps for StubVmmOps {
        fn granularity(&self) -> Result<u64> {
            Ok(64)
        }
        fn reserve(&self, bytes: u64) -> Result<u64> {
            Ok(self.next.fetch_add(bytes.max(64), Ordering::Relaxed) + 0x1000)
        }
        fn address_free(&self, _va: u64, _bytes: u64) {}
        fn create(&self, _bytes: u64) -> Result<u64> {
            Ok(self.next.fetch_add(1, Ordering::Relaxed) + 1)
        }
        fn release(&self, _handle: u64) {}
        fn map(&self, _va: u64, _bytes: u64, _handle: u64) -> Result<()> {
            Ok(())
        }
        fn unmap(&self, _va: u64, _bytes: u64) {}
        fn set_access(&self, _va: u64, _bytes: u64) -> Result<()> {
            Ok(())
        }
        fn alloc(&self, bytes: u64) -> Result<u64> {
            Ok(self.next.fetch_add(bytes.max(64), Ordering::Relaxed) + 0x1000)
        }
        fn free(&self, _va: u64) {}
        fn copy_dtod(&self, _dst: u64, _src: u64, _bytes: u64) -> Result<()> {
            Ok(())
        }
        fn host_tier_alloc(&self, bytes: u64) -> Result<u64> {
            Ok(self.next.fetch_add(bytes.max(64), Ordering::Relaxed) + 0x10000)
        }
        fn host_tier_free(&self, _ptr: u64, _bytes: u64) {}
    }

    #[test]
    fn prefetch_lookahead_bounds_eager_host_restores() {
        let ops: Arc<dyn VmmOps> = Arc::new(StubVmmOps::default());
        let geo = VmmGeometry {
            full_layers: vec![0],
            kvh_full: 1,
            hd_full: 8,
            slide_layers: vec![],
            kvh_slide: 0,
            hd_slide: 0,
            window: 0,
            elem: 2,
            elem_slide: 2,
            max_ctx: 64,
            batch: 2,
        };
        let mut kv = VmmKv::new(ops, geo, 64, 1 << 20).unwrap();
        kv.enable_host_tier(4096, 256).unwrap();
        let probe = kv.prefix_probe().expect("prefix reuse enabled");
        assert!(probe.host_tier());

        let metrics = Arc::new(Metrics::default());
        let (tx, mut rx) = mpsc::channel(32 + CONTROL_SLACK);
        let (mut waiting, mut load) = (std::collections::VecDeque::new(), LoadEstimator::default());
        let (mut draining, mut drain_done, mut late) = (false, None, Vec::new());
        let now = Instant::now();
        let total_jobs = PREFETCH_LOOKAHEAD + 12;
        let mut _receivers = Vec::with_capacity(total_jobs);
        for i in 0..total_jobs {
            let (reply_tx, reply_rx) = mpsc::channel(4);
            _receivers.push(reply_rx);
            let job = Job {
                prompt_ids: vec![1, 2, 3, i as u32],
                gen: GenParams::default(),
                arrived: now,
                respond: ChunkSender::from(reply_tx),
                opts: JobOpts::default(),
            };
            tx.try_send(MuxMsg::Job(job, now)).ok().unwrap();
            Metrics::inc(&metrics.queued_requests);
        }

        let moved = drain_channel(
            &mut rx,
            &mut waiting,
            &mut load,
            &metrics,
            &mut draining,
            &mut drain_done,
            &mut late,
            Some(&probe),
        );
        assert_eq!(moved, total_jobs);

        // Only the front PREFETCH_LOOKAHEAD jobs are prefetched on burst arrival;
        // deeper waiters stay unprefetched so they cannot flood PCIe and self-evict.
        assert_eq!(
            waiting.iter().filter(|(j, _)| j.opts.prefetched).count(),
            PREFETCH_LOOKAHEAD
        );
        for (idx, (job, _)) in waiting.iter().enumerate() {
            assert_eq!(job.opts.prefetched, idx < PREFETCH_LOOKAHEAD);
        }

        // As 4 front jobs drain, prefetch_head advances the lookahead window by 4.
        for _ in 0..4 {
            waiting.pop_front();
        }
        prefetch_head(&mut waiting, Some(&probe));
        assert_eq!(
            waiting.iter().filter(|(j, _)| j.opts.prefetched).count(),
            PREFETCH_LOOKAHEAD
        );
        for (idx, (job, _)) in waiting.iter().enumerate() {
            assert_eq!(job.opts.prefetched, idx < PREFETCH_LOOKAHEAD);
        }
    }
}
