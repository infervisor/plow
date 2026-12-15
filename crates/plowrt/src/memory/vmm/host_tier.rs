use super::*;

/// `MemAvailable` of `/proc/meminfo` in bytes; `None` where it cannot be read.
/// `(MemAvailable, MemTotal)` in bytes.
pub(crate) fn host_mem_available() -> Option<(u64, u64)> {
    // Unit tests size mock tiers in bytes; the reserve (>= 16 GiB) would zero them on a small host.
    if cfg!(test) {
        return None;
    }
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    let field = |key: &str| -> Option<u64> {
        let line = text.lines().find(|l| l.starts_with(key))?;
        let kib: u64 = line.split_whitespace().nth(1)?.parse().ok()?;
        Some(kib << 10)
    };
    Some((field("MemAvailable:")?, field("MemTotal:")?))
}

/// Host RAM the pinned tier leaves to the rest of the machine: an eighth of it, at least
/// 16 GiB (pinned pages cannot be reclaimed; a co-tenant build must not OOM-kill the server).
/// `host_tier_auto` returns `(default tier capacity, host reserve)`; see [`host_tier_default`].
/// Host-tier bytes granted to live engines' block stores, and the process budget they share.
pub(super) static HOST_TIER_GRANTED: AtomicU64 = AtomicU64::new(0);
pub(super) static HOST_TIER_BUDGET: AtomicU64 = AtomicU64::new(0);

/// One engine's share of the process host-tier budget, returned when its store goes.
#[derive(Debug)]
pub(crate) struct HostTierGrant(u64);

impl HostTierGrant {
    pub(crate) fn bytes(&self) -> u64 {
        self.0
    }

    /// Return what the engine will never pin to the shared budget.
    pub(crate) fn shrink_to(&mut self, bytes: u64) {
        let give_back = self.0.saturating_sub(bytes);
        HOST_TIER_GRANTED.fetch_sub(give_back, Ordering::AcqRel);
        self.0 -= give_back;
    }
}

impl Drop for HostTierGrant {
    fn drop(&mut self) {
        HOST_TIER_GRANTED.fetch_sub(self.0, Ordering::AcqRel);
    }
}

/// Grant an engine asking `requested` host-tier bytes its share. The tier pins host memory and
/// never gives it back, so co-served engines draw from ONE budget — the largest any engine has
/// asked (its packet's `PLOW_HOST_KVCACHE_SIZE`, or the auto size) — never one each: the second
/// of two 64 GiB engines gets what the first left. A lone engine gets exactly what it asked.
pub(crate) fn host_tier_grant(requested: u64) -> HostTierGrant {
    HOST_TIER_BUDGET.fetch_max(requested, Ordering::AcqRel);
    let mut granted = HOST_TIER_GRANTED.load(Ordering::Acquire);
    loop {
        // Re-read every attempt: a larger request may have raised the budget meanwhile.
        let budget = HOST_TIER_BUDGET.load(Ordering::Acquire);
        let give = requested.min(budget.saturating_sub(granted));
        match HOST_TIER_GRANTED.compare_exchange_weak(
            granted,
            granted + give,
            Ordering::AcqRel,
            Ordering::Acquire,
        ) {
            Ok(_) => return HostTierGrant(give),
            Err(now) => granted = now,
        }
    }
}

#[cfg(test)]
#[test]
pub(super) fn co_served_engines_share_one_host_tier_budget() {
    const G: u64 = 1 << 30;
    let first = host_tier_grant(64 * G);
    assert_eq!(first.bytes(), 64 * G, "a lone engine gets what it asked");
    let second = host_tier_grant(64 * G);
    assert_eq!(second.bytes(), 0, "never two 64 GiB tiers in one process");
    drop(first);
    let third = host_tier_grant(16 * G);
    assert_eq!(third.bytes(), 16 * G);
    let mut fourth = host_tier_grant(64 * G);
    assert_eq!(
        fourth.bytes(),
        48 * G,
        "what the others left of the largest request"
    );
    drop((second, third));
    fourth.shrink_to(8 * G);
    let fifth = host_tier_grant(64 * G);
    assert_eq!(
        fifth.bytes(),
        56 * G,
        "a shrunk grant returns what it will not pin"
    );
    drop((fourth, fifth));
    assert_eq!(HOST_TIER_GRANTED.load(Ordering::Acquire), 0);
}

pub(crate) fn host_tier_auto() -> Option<(u64, u64)> {
    let (avail, total) = host_mem_available()?;
    Some((host_tier_default(avail, total), host_reserve(total)))
}

/// The unconfigured tier: `MemAvailable` less the reserve, and at most a quarter of the host.
/// The tier never gives pages back, so filling the host to the reserve left a co-tenant
/// compile (22-38 GB per process) nothing and the OOM killer took the server; the 12B prefix
/// hit rate moved at most 0.2 pt between 64 GiB and 205 GiB on a 248 GiB host.
pub(crate) fn host_tier_default(avail: u64, total: u64) -> u64 {
    avail.saturating_sub(host_reserve(total)).min(total / 4)
}

pub(crate) fn host_reserve(total: u64) -> u64 {
    (total / 8).max(16 << 30)
}

/// A device buffer holding the snapshot at `host_ptr` (no lock held: `alloc_snapshot` takes it
/// to evict on OOM). The copy is complete on return ([`VmmOps::copy_htod`]).
pub(super) fn restore_snapshot(s: &Shared, host_ptr: u64, bytes: u64) -> Result<u64> {
    let va = alloc_snapshot(s, bytes)?;
    if let Err(error) = s.ops.copy_htod(va, host_ptr, bytes) {
        s.ops.free(va);
        return Err(error);
    }
    Ok(va)
}

/// The `vmm-host-tier` thread: restores prefetched snapshots (host → device, `users` held
/// by the probe) and grows the tier one pinned chunk ahead of demand (a 1 GiB
/// `cuMemHostAlloc` is 100 ms-class), never on the engine thread.
pub(super) fn host_tier_thread(s: &Shared) {
    let mut inner = s.inner.lock();
    loop {
        if s.host_stop.load(Ordering::Acquire) {
            return;
        }
        // Spawned before the tier is installed (`enable_host_tier`).
        let Some(tier) = inner.host.as_mut() else {
            s.host_cv.wait(&mut inner);
            continue;
        };
        if let Some(id) = tier.prefetch.pop_front() {
            let Some((slot, bytes)) = snap_ref(&inner, id).and_then(|snap| match snap.store {
                SnapStore::Restoring(slot) => Some((slot, snap.bytes)),
                _ => None,
            }) else {
                continue;
            };
            let host_ptr = inner.host.as_ref().unwrap().slots[slot as usize];
            drop(inner);
            let restored = restore_snapshot(s, host_ptr, bytes);
            inner = s.inner.lock();
            let tick = inner.snapshot_tick;
            let snap = snap_mut(&mut inner, id).expect("a restoring snapshot is held");
            match restored {
                Ok(va) => {
                    snap.store = SnapStore::Device(va);
                    snap.last_used = tick;
                    snap.users -= 1;
                    inner.host.as_mut().unwrap().release_slot(slot);
                    inner.stats.host_snapshots -= 1;
                    inner.stats.host_snapshot_bytes -= bytes;
                    inner.stats.snapshot_bytes += bytes;
                    inner.stats.cache_bytes += bytes;
                    inner.stats.snapshots_restored += 1;
                }
                Err(error) => {
                    tracing::warn!(error = %error, "vmm host tier: prefetch restore failed");
                    snap.store = SnapStore::Host(slot);
                    snap.users -= 1;
                }
            }
            s.host_cv.notify_all();
            continue;
        }
        let Some(bytes) = tier.wants_chunk() else {
            s.host_cv.wait(&mut inner);
            continue;
        };
        drop(inner);
        let chunk = s.ops.host_tier_alloc(bytes);
        inner = s.inner.lock();
        let Some(tier) = inner.host.as_mut() else {
            return;
        };
        match chunk {
            Ok(ptr) => {
                tier.add_chunk(ptr, bytes);
                let capacity = tier.slots.len() as u64 * tier.slot_bytes;
                inner.stats.host_capacity_bytes = capacity;
            }
            Err(error) => {
                tier.cap_slots = tier.slots.len() as u32;
                tracing::warn!(
                    error = %error,
                    capacity_mib = inner.stats.host_capacity_bytes >> 20,
                    "vmm host tier: pinned allocation failed, growth stopped"
                );
            }
        }
    }
}

/// Free the device buffers of spills whose copy retired, oldest first (one copy stream, in
/// order: the first unfinished fence ends the scan). A fence that cannot be queried is a
/// terminal failure: the entry is quarantined (neither buffer freed or reused), not left in
/// flight where it would block every later reap.
pub(super) fn reap_spills(s: &Shared, inner: &mut Inner) {
    while let Some(&(id, _)) = inner.host.as_ref().and_then(|t| t.in_flight.front()) {
        let done = match snap_ref(inner, id).map(|snap| snap.store) {
            Some(SnapStore::Spilling { fence, .. }) => match s.ops.fence_done(fence) {
                Ok(done) => done,
                Err(error) => {
                    quarantine(s, inner, id, &error);
                    continue;
                }
            },
            // Removed, restored or un-spilled meanwhile: nothing to reap.
            _ => true,
        };
        if !done {
            return;
        }
        inner.host.as_mut().unwrap().in_flight.pop_front();
        complete_spill(s, inner, id);
    }
}

/// The spill's copy retired: free the device buffer, the snapshot is host-resident.
pub(super) fn complete_spill(s: &Shared, inner: &mut Inner, id: u64) {
    let Some(snap) = snap_mut(inner, id) else {
        return;
    };
    let SnapStore::Spilling { va, slot, .. } = snap.store else {
        return;
    };
    snap.store = SnapStore::Host(slot);
    let bytes = snap.bytes;
    s.ops.free(va);
    inner.stats.snapshot_bytes -= bytes;
    inner.stats.cache_bytes -= bytes;
    inner.stats.host_snapshots += 1;
    inner.stats.host_snapshot_bytes += bytes;
}

/// Block on the oldest spill and free its device buffer: the caller needs bytes now. A failed
/// fence quarantines the entry instead (nothing freed) and the next one is tried.
/// [`VmmKv::spill_ahead_one`] on the shared state (the spill-ahead thread holds no `VmmKv`).
/// Drops `s.inner` while `hook.spill(handle)` runs its multi-block D2H DMA loop so the GPU tick
/// thread, dispatcher, and ingress never block behind spill-ahead copies.
pub(super) fn spill_ahead_step(s: &Shared) -> bool {
    const MAX_HOST_EVICTIONS_PER_SPILL: usize = 8;
    let (hook, candidates) = {
        let inner = s.inner.lock();
        let Some(hook) = inner.block_store.clone() else {
            return false;
        };
        (hook, policy::spill_lru_candidates(&inner))
    };

    for id in candidates {
        // Reserve candidate under lock (`users += 1`, `BlockState::Spilling`) so neither eviction
        // nor concurrent attach races with the unlocked D2H DMA submission.
        let handle = {
            let mut inner = s.inner.lock();
            let Some(snap) = snap_mut(&mut inner, id) else {
                continue;
            };
            if snap.users != 0 {
                continue;
            }
            let SnapStore::Blocks {
                handle,
                state: BlockState::Device,
            } = snap.store
            else {
                continue;
            };
            snap.store = SnapStore::Blocks {
                handle,
                state: BlockState::Spilling,
            };
            snap.users += 1;
            handle
        };

        let mut outcome = hook.spill(handle);
        if outcome == SpillOutcome::HostFull {
            let now = std::time::Instant::now();
            for _ in 0..MAX_HOST_EVICTIONS_PER_SPILL {
                let evicted = {
                    let mut inner = s.inner.lock();
                    let id_protected = snap_ref(&inner, id).is_some_and(|x| x.shielded(now));
                    let id_cold = snap_ref(&inner, id).is_some_and(Snap::cold);
                    with_cause(
                        &mut inner,
                        None,
                        Some(Trigger::Ahead),
                        |inner| match host_lru(inner) {
                            Some(victim)
                                if snap_ref(inner, victim).is_some_and(|x| x.shielded(now))
                                    && !id_protected =>
                            {
                                false
                            }
                            Some(victim)
                                if id_cold && !snap_ref(inner, victim).is_some_and(Snap::cold) =>
                            {
                                false
                            }
                            Some(victim) => {
                                policy::evict_unit(s, inner, victim);
                                true
                            }
                            None => false,
                        },
                    )
                };
                if !evicted {
                    break;
                }
                outcome = hook.spill(handle);
                if outcome != SpillOutcome::HostFull {
                    break;
                }
            }
        }

        let spilled = outcome == SpillOutcome::Spilled;
        {
            let mut inner = s.inner.lock();
            let snap = snap_mut(&mut inner, id).expect("spilling snapshot is held");
            snap.users -= 1;
            if spilled {
                let bytes = snap.bytes;
                snap.store = SnapStore::Blocks {
                    handle,
                    state: BlockState::Host,
                };
                inner.stats.snapshot_bytes -= bytes;
                inner.stats.cache_bytes -= bytes;
                inner.stats.host_snapshots += 1;
                inner.stats.host_snapshot_bytes += bytes;
                inner.stats.snapshots_spilled += 1;
                if pfx_trace::on() {
                    let t = std::time::Instant::now();
                    pfx_trace::emit(pfx_trace::Event::Spill { t, id });
                }
            } else {
                snap.store = SnapStore::Blocks {
                    handle,
                    state: BlockState::Device,
                };
                if outcome == SpillOutcome::HostFull {
                    inner.stats.spill_fallbacks += 1;
                }
            }
        }
        s.host_cv.notify_all();
        if spilled {
            return true;
        }
        if outcome == SpillOutcome::HostFull {
            return false;
        }
    }
    false
}

pub(super) fn finish_oldest_spill(s: &Shared, inner: &mut Inner) -> bool {
    while let Some((id, _)) = inner.host.as_mut().and_then(|t| t.in_flight.pop_front()) {
        let Some(SnapStore::Spilling { fence, .. }) = snap_ref(inner, id).map(|snap| snap.store)
        else {
            continue;
        };
        match s.ops.fence_wait(fence) {
            Ok(()) => {
                complete_spill(s, inner, id);
                return true;
            }
            Err(error) => quarantine(s, inner, id, &error),
        }
    }
    false
}

/// Queue the D2H copy of the device snapshot `id` into a free host slot. `false` = not spilled
/// (no tier, no free slot, too large, or the copy was refused): the caller frees it instead.
pub(super) fn spill_snapshot(s: &Shared, inner: &mut Inner, id: u64) -> bool {
    let Some(&node) = inner.by_id.get(&id) else {
        return false;
    };
    let Inner {
        host, published, ..
    } = inner;
    let Some(tier) = host.as_mut() else {
        return false;
    };
    let Some(snap) = published
        .get_mut(&node)
        .and_then(|list| list.iter_mut().find(|snap| snap.id == id))
    else {
        return false;
    };
    let SnapStore::Device(va) = snap.store else {
        return false;
    };
    if snap.bytes > tier.slot_bytes || snap.quarantined {
        return false;
    }
    let Some(slot) = tier.free.pop() else {
        return false;
    };
    match s
        .ops
        .copy_dtoh_async(tier.slots[slot as usize], va, snap.bytes)
    {
        Ok(fence) => {
            snap.store = SnapStore::Spilling { va, slot, fence };
            tier.in_flight.push_back((snap.id, snap.bytes));
            if tier.wants_chunk().is_some() {
                s.host_cv.notify_all();
            }
            inner.stats.snapshots_spilled += 1;
            if pfx_trace::on() {
                let t = std::time::Instant::now();
                pfx_trace::emit(pfx_trace::Event::Spill { t, id });
            }
            true
        }
        Err(error) => {
            tier.release_slot(slot);
            tracing::warn!(error = %error, "vmm host tier: spill refused, freeing the snapshot");
            false
        }
    }
}

/// The host-resident snapshot to evict when the tier is full: the least recently used one
/// nobody holds or awaits.
pub(super) fn host_lru(inner: &Inner) -> Option<u64> {
    let now = std::time::Instant::now();
    inner
        .published
        .values()
        .flatten()
        .filter(|snap| {
            snap.users == 0 && snap.store.on_host() && !snap_awaited(&inner.awaited, snap)
        })
        // A shielded boundary goes last here too.
        .min_by_key(|snap| (snap.shielded(now), snap.last_used))
        .map(|snap| snap.id)
}

/// Spill the device victim `id` instead of freeing it. At the in-flight cap the oldest spill
/// is finished instead (its device bytes come free now); a full tier first drops its LRU host
/// snapshot. `false` = not handled: evict as before.
pub(super) fn spill_unit(s: &Shared, inner: &mut Inner, id: u64) -> bool {
    if let Some(SnapStore::Blocks { handle, state }) = snap_ref(inner, id).map(|x| x.store) {
        return state == BlockState::Device && spill_blocks(s, inner, id, handle);
    }
    let Some(tier) = inner.host.as_ref() else {
        return false;
    };
    let Some(snap) = snap_ref(inner, id) else {
        return false;
    };
    if !matches!(snap.store, SnapStore::Device(_)) || snap.quarantined {
        return false;
    }
    if snap.bytes > tier.slot_bytes {
        inner.stats.spill_fallbacks += 1;
        return false;
    }
    if tier.in_flight.len() >= SPILL_INFLIGHT {
        return finish_oldest_spill(s, inner);
    }
    if tier.free.is_empty() {
        let now = std::time::Instant::now();
        let protected = |id: u64| snap_ref(inner, id).is_some_and(|x| x.shielded(now));
        match host_lru(inner) {
            // An unprotected victim never displaces a session boundary inside its TTL: it is
            // freed instead (the caller's fallback).
            Some(victim) if protected(victim) && !protected(id) => {
                inner.stats.spill_fallbacks += 1;
                return false;
            }
            // Nor does a cold one (a first-sighting prompt end nobody attached yet) displace a
            // boundary that was used.
            Some(victim)
                if snap_ref(inner, id).is_some_and(Snap::cold)
                    && !snap_ref(inner, victim).is_some_and(Snap::cold) =>
            {
                inner.stats.spill_fallbacks += 1;
                return false;
            }
            Some(victim) => policy::evict_unit(s, inner, victim),
            None => {}
        }
    }
    if spill_snapshot(s, inner, id) {
        return true;
    }
    inner.stats.spill_fallbacks += 1;
    false
}

/// [`spill_unit`] for a block-store boundary: the store moves the blocks; a full store host
/// tier first gives up the pool's LRU host boundary (same protection rules as the pool's tier).
pub(super) fn spill_blocks(s: &Shared, inner: &mut Inner, id: u64, handle: u64) -> bool {
    const MAX_HOST_EVICTIONS_PER_SPILL: usize = 8;
    let Some(hook) = inner.block_store.clone() else {
        return false;
    };
    let mut outcome = hook.spill(handle);
    if outcome == SpillOutcome::HostFull {
        let now = std::time::Instant::now();
        let id_protected = snap_ref(inner, id).is_some_and(|x| x.shielded(now));
        let id_cold = snap_ref(inner, id).is_some_and(Snap::cold);
        for _ in 0..MAX_HOST_EVICTIONS_PER_SPILL {
            match host_lru(inner) {
                Some(victim)
                    if snap_ref(inner, victim).is_some_and(|x| x.shielded(now))
                        && !id_protected =>
                {
                    break;
                }
                Some(victim) if id_cold && !snap_ref(inner, victim).is_some_and(Snap::cold) => {
                    break;
                }
                Some(victim) => {
                    policy::evict_unit(s, inner, victim);
                    outcome = hook.spill(handle);
                    if outcome != SpillOutcome::HostFull {
                        break;
                    }
                }
                None => break,
            }
        }
    }
    if outcome != SpillOutcome::Spilled {
        if outcome == SpillOutcome::HostFull {
            inner.stats.spill_fallbacks += 1;
        }
        return false;
    }
    let Some(snap) = snap_mut(inner, id) else {
        return false;
    };
    snap.store = SnapStore::Blocks {
        handle,
        state: BlockState::Host,
    };
    let bytes = snap.bytes;
    inner.stats.snapshot_bytes -= bytes;
    inner.stats.cache_bytes -= bytes;
    inner.stats.host_snapshots += 1;
    inner.stats.host_snapshot_bytes += bytes;
    inner.stats.snapshots_spilled += 1;
    if pfx_trace::on() {
        let t = std::time::Instant::now();
        pfx_trace::emit(pfx_trace::Event::Spill { t, id });
    }
    true
}
