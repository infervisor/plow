use super::*;

/// Lead length for [`VmmKv::enable_shared_publish`]: the snapshot-boundary quantum, so every
/// publishable sequence has one.
pub(super) const LEAD_ROWS: usize = 32;
/// `snapshot_tick` starts here; a cold publish's `last_used` counts up from 0 below it, so it is
/// older than every boundary published or used normally and LRU among the cold ones.
pub(super) const COLD_BAND: u64 = 1 << 40;
pub(super) const LEAD_SEEN_CAP: usize = 1 << 20;

/// Record `seq`'s lead once per sequence; `true` when another sequence recorded the same lead.
pub(super) fn note_lead(inner: &mut Inner, seq: usize, tokens: &[u32]) -> bool {
    use std::hash::{Hash, Hasher};
    let Some(lead) = tokens.get(..LEAD_ROWS) else {
        return false;
    };
    let mut hasher = rustc_hash::FxHasher::default();
    lead.hash(&mut hasher);
    let key = hasher.finish();
    if inner.lead[seq] != Some(key) {
        if inner.lead_seen.len() >= LEAD_SEEN_CAP {
            inner.lead_seen.clear();
        }
        *inner.lead_seen.entry(key).or_insert(0) += 1;
        inner.lead[seq] = Some(key);
    }
    inner.lead_seen.get(&key).is_some_and(|&n| n > 1)
}

/// Recent prompts compared for a shared prefix (a system prompt).
pub(super) const RECENT_PROMPTS: usize = 32;
/// Rows of each recent prompt kept for the comparison.
pub(super) const RECENT_ROWS: usize = 131072;
/// Rows a shared prefix must reach past the attached boundary to be worth a snapshot.
pub(super) const SHARE_MIN_ROWS: usize = 256;

/// Record where `prompt` stops matching the longest common prefix with a recent prompt
/// (32-row aligned): a system prompt seen by two sequences ends there. The engine
/// publishes that boundary while prefill passes it, so later sequences attach to it.
pub(super) fn note_share(inner: &mut Inner, seq: usize, prompt: &[u32], attached: u32) {
    let min_rows = attached as usize + SHARE_MIN_ROWS;
    let mut best = 0usize;
    if prompt.len() > min_rows {
        for r in &inner.recent {
            let need = min_rows.max(best + 1);
            // O(1) prefix-mismatch filter before scanning: can only beat `best` (and qualify for
            // `min_rows`) if both prompts are long enough and match at `attached` and `need - 1`.
            if r.len() <= need
                || prompt.len() <= need
                || r[attached as usize] != prompt[attached as usize]
                || r[need - 1] != prompt[need - 1]
            {
                continue;
            }
            let c = r.iter().zip(prompt).take_while(|(a, b)| a == b).count();
            // Boundary tree: a recent prompt matched to its end (the same history, or a truncated
            // copy of it) or one this prompt is a prefix of showed no divergence: its prompt end
            // serves this prompt, a shared end there would be a window copy no later turn matches.
            if c < r.len() && c < prompt.len() && c > best {
                best = c;
            }
        }
    }
    let rows = best / 32 * 32;
    inner.share[seq] = if rows >= min_rows && rows < prompt.len() {
        rows as u32
    } else {
        0
    };
    if inner.recent.len() == RECENT_PROMPTS {
        inner.recent.pop_front();
    }
    inner
        .recent
        .push_back(prompt[..prompt.len().min(RECENT_ROWS)].into());
}

/// [`alloc_snapshot`] for a cold publish: out of memory it frees only other cold boundaries, and
/// fails (the publish is skipped) before it would take a boundary that was used.
pub(super) fn alloc_cold_snapshot(s: &Shared, bytes: u64) -> Result<u64> {
    loop {
        match s.ops.alloc(bytes) {
            Ok(va) => return Ok(va),
            Err(error) if matches!(&error, RuntimeError::Oom(_)) => {
                let mut inner = s.inner.lock();
                let Some(id) = cold_victim(&inner) else {
                    return Err(error);
                };
                with_cause(
                    &mut inner,
                    Some(Mechanism::Cold),
                    Some(Trigger::Oom),
                    |inner| policy::evict_unit(s, inner, id),
                );
            }
            Err(error) => return Err(error),
        }
    }
}

pub(super) fn alloc_snapshot(s: &Shared, bytes: u64) -> Result<u64> {
    loop {
        match s.ops.alloc(bytes) {
            Ok(va) => return Ok(va),
            Err(error) if matches!(&error, RuntimeError::Oom(_)) => {
                let mut inner = s.inner.lock();
                if !with_cause(&mut inner, None, Some(Trigger::Oom), |inner| {
                    evict_one(s, inner, false)
                }) {
                    return Err(error);
                }
            }
            Err(error) => return Err(error),
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn publish_locked(
    s: &Shared,
    inner: &mut Inner,
    seq: usize,
    tokens: &[u32],
    rows: u32,
    kind: Kind,
    snap_bytes: u64,
    snapshot: Option<SnapStore>,
    cold: bool,
) -> Result<PublishLocked> {
    if rows as usize > tokens.len()
        || rows > s.geo.max_ctx
        || rows.div_ceil(s.block_rows) > inner.seq_blocks[seq]
        || snap_bytes == 0
    {
        return Err(RuntimeError::Rejected(
            "vmm: unpublished rows or empty snapshot".into(),
        ));
    }
    cache_changed(s);
    let prior = &inner.seqs[seq].tokens;
    let overlap = prior.len().min(tokens.len());
    if tokens[..overlap] != prior[..overlap] {
        return Err(RuntimeError::Rejected(
            "vmm: published tokens changed the attached stream".into(),
        ));
    }
    let hashes = hash_blocks(&tokens[..rows as usize], s.block_rows);
    let n_pub = hashes.len();
    let share = rows == inner.share[seq];
    let tail = &tokens[n_pub * s.block_rows as usize..rows as usize];

    let m = inner.cache.lookup(&hashes, tokens);
    // Boundary tree: the canonical parent is the longest retained boundary strictly below
    // `rows` on this chain (the same walk `try_attach` does), not whatever this sequence
    // happened to attach, so an identical boundary published from two attach points has one
    // parent.
    let parent = policy::canonical_parent(inner, &m, tokens, rows, s.block_rows);
    // Scale/KV consistency hazard: if the lookup finds MORE pre-existing whole blocks than
    // this sequence itself is currently attached to (`held`, unmodified since the `try_attach`
    // that started this request), those extra blocks came from some OTHER publish — a
    // different request sharing this prefix, or this same request's own earlier attempt
    // whose boundary snapshot was since evicted while its blocks lived on (`evict_one`'s
    // snapshot-only fallback can do exactly that). This sequence's own live window for that
    // extra range was therefore independently (re)computed, not aliased to those blocks via
    // an attach, so its bytes cannot be trusted to match what is already cached there —
    // scales in particular are copied wholesale from `[0, rows)` on every publish
    // (`SharedPrefix::copy_snapshot`), so a mismatched new snapshot here would pair the OLD
    // blocks' FP8 values with THIS prefill's scales. Decline to publish rather than risk
    // that: a missed cache opportunity, never a wrong one. (When `held == m.blocks`, this
    // sequence's own live window for the whole matched range came from an attach to exactly
    // these blocks, or created them itself in an earlier chunk of this same publish — always
    // consistent; same-conversation growth across turns is exactly that case.)
    if inner.strict_publish && !inner.block_prefix && m.blocks > inner.seqs[seq].held {
        inner.cache.release(&hashes, m.blocks);
        if pfx_trace::on() {
            pfx_trace::emit(pfx_trace::Event::Refuse {
                t: std::time::Instant::now(),
                slot: seq as u32,
                rows,
                cause: pfx_trace::Refusal::StrictFp8,
            });
        }
        // The same boundary published from the blocks this one would have aliased (the other
        // request of a same-history pair) is this request's continuation all the same.
        let chain = chain_hash(&tokens[..rows as usize]);
        let twin = inner
            .published
            .values()
            .flatten()
            .find(|snap| snap.rows == rows && snap.chain == chain)
            .map(|snap| (snap.id, snap.parent));
        if let Some((id, parent)) = twin {
            let lineage = inner.seqs[seq].lineage;
            continue_lineage(inner, seq, id, parent);
            let superseded = note_end(inner, seq, id, kind);
            protect(inner, seq, id, kind);
            if let Some(l) = lineage.filter(|_| inner.seqs[seq].lineage.is_none()) {
                policy::try_retire(s, inner, l);
            }
            if let Some(a) = superseded {
                policy::try_retire(s, inner, a);
            }
        }
        return Ok(PublishLocked::Done {
            unused_snapshot: snapshot,
        });
    }
    let matched_key = if n_pub == 0 {
        Some(None)
    } else if n_pub <= m.blocks {
        Some(Some(m.placed[n_pub - 1]))
    } else {
        None
    };
    let snapshot_exists = matched_key.is_some_and(|key| {
        inner.published.get(&key).is_some_and(|list| {
            list.iter()
                .any(|snap| snap.rows == rows && snap.tail == tail)
        })
    });
    if snapshot.is_none() && !snapshot_exists {
        inner.cache.release(&hashes, m.blocks);
        return Ok(PublishLocked::NeedSnapshot);
    }

    let pid = inner.next_pub;
    inner.next_pub += 1;
    let n_ok = inner.cache.insert(&hashes, tokens, pid, m.blocks);
    if n_ok != n_pub {
        inner.cache.release(&hashes, m.blocks);
        return Err(RuntimeError::Rejected(
            "vmm: prefix publication collided".into(),
        ));
    }

    let kvh = s.geo.kvh_full as usize;
    // With the store holding every row, the radix nodes index boundaries only.
    let share_blocks = if inner.block_prefix { 0 } else { n_pub };
    for idx in m.blocks..share_blocks {
        let mut ids = Vec::with_capacity(inner.tracks.len() * kvh);
        for t in 0..inner.tracks.len() {
            for h in 0..kvh {
                let slot = slot_index(s, seq, h as u32, idx as u32);
                let Slot::Live(id) = inner.tracks[t].slots[slot] else {
                    panic!("published block below the mapped frontier is not live");
                };
                ids.push(id);
            }
        }
        for &id in &ids {
            inner.blocks[id as usize].refs += 1;
        }
        inner.stats.cache_blocks += ids.len() as u64;
        inner.stats.cache_bytes += ids.len() as u64 * s.block_bytes;
        inner.node_blocks.insert((pid, idx as u32), ids);
    }
    // The publisher's own attach hold ends here, but the boundary it attached is retired (if
    // this publish leaves it one continuation) only once the new boundary is linked below.
    let unheld = drop_snapshot_hold(inner, seq);
    let SlotSeq {
        lineage,
        ended,
        attached,
        session_ttl,
        prompt_rows,
        ..
    } = inner.seqs[seq];
    release_prefix_hold(s, inner, seq);
    inner.seqs[seq] = SlotSeq {
        tokens: tokens.to_vec(),
        prompt_rows,
        hashes,
        held: n_pub,
        snapshot: None,
        lineage,
        ended,
        attached,
        session_ttl,
        ..Default::default()
    };

    let bkey = if n_pub == 0 {
        None
    } else if n_pub <= m.blocks {
        Some(m.placed[n_pub - 1])
    } else {
        Some((pid, n_pub as u32 - 1))
    };
    inner.snapshot_tick += 1;
    let tick = inner.snapshot_tick;
    let (id, unused_snapshot) = if let Some(snap) =
        inner.published.get_mut(&bkey).and_then(|list| {
            list.iter_mut()
                .find(|snap| snap.rows == rows && snap.tail == tail)
        }) {
        // Recency refreshes on consumer demand only (an attach, the turn-end touch): a
        // republish of an identical boundary proves nothing about its next use.
        snap.kind |= kind;
        snap.share |= share;
        inner.stats.snapshots_touched += 1;
        (snap.id, snapshot)
    } else {
        let store = snapshot.expect("preflight cannot commit a missing snapshot");
        let id = inner.next_snap_id;
        inner.next_snap_id += 1;
        inner.by_id.insert(id, bkey);
        let last_used = if cold {
            inner.cold_tick += 1;
            inner.cold_tick
        } else {
            tick
        };
        match kind {
            k if k.has(Kind::SHARED_END) => inner.stats.publishes_shared_end += 1,
            k if k.has(Kind::PROMPT_END) => inner.stats.publishes_prompt_end += 1,
            k if k.has(Kind::CHECKPOINT) => inner.stats.publishes_checkpoint += 1,
            _ => inner.stats.publishes_turn_end += 1,
        }
        inner.published.entry(bkey).or_default().push(Snap {
            id,
            store,
            bytes: snap_bytes,
            rows,
            tail: tail.to_vec(),
            chain: chain_hash(&tokens[..rows as usize]),
            users: 0,
            last_used,
            kind,
            pending: 0,
            ends: 0,
            protect_until: None,
            quarantined: false,
            parent: None,
            children: Vec::new(),
            referenced: false,
            attaches: 0,
            share,
        });
        inner.stats.snapshot_bytes += snap_bytes;
        inner.stats.cache_bytes += snap_bytes;
        if pfx_trace::on() {
            pfx_trace::emit(pfx_trace::Event::Publish {
                t: std::time::Instant::now(),
                slot: seq as u32,
                id,
                rows,
                kind: kind.bits(),
                bytes: snap_bytes,
                cold,
            });
        }
        (id, None)
    };
    policy::link(inner, id, parent);
    let lineage = inner.seqs[seq].lineage;
    continue_lineage(inner, seq, id, parent);
    let continued = lineage.filter(|&l| l != id && inner.seqs[seq].lineage.is_none());
    let superseded = note_end(inner, seq, id, kind);
    protect(inner, seq, id, kind);
    if kind.has(Kind::TURN_END) {
        inner.seqs[seq].ended = Some(id);
    }
    if cold {
        trim_cache_cold(s, inner);
    } else {
        trim_cache(s, inner);
    }
    // Retire the superseded parent only behind a boundary that survived its own trim: the
    // superseded one is otherwise the chain's only attach point.
    if inner.by_id.contains_key(&id) {
        policy::retire_parent_of(s, inner, id);
        for a in [superseded, continued].into_iter().flatten() {
            policy::try_retire(s, inner, a);
        }
    }
    if let Some(held) = unheld {
        if inner.by_id.contains_key(&held) {
            policy::try_retire(s, inner, held);
        }
    }
    Ok(PublishLocked::Done { unused_snapshot })
}

/// [`VmmKv::try_attach`]'s fallback for `prompt.len() < fine_ceiling` — see
/// `Inner::fine_rows`. Matches the longest EXACT multiple of `fine_rows`; a shorter,
/// unaligned remainder is left for prefill to recompute, the same boundary quantisation
/// [`hash_blocks`]'s own doc already accepts for whole `block_rows` blocks. No refcounting:
/// fine snapshots are never evicted in this version (a documented limitation, not a
/// correctness gap — nothing frees them out from under a concurrent reader), so there is
/// nothing to pin.
pub(super) fn try_attach_fine(
    inner: &mut Inner,
    seq: usize,
    prompt: &[u32],
) -> Result<Option<Attach>> {
    let fine_rows = inner.fine_rows;
    let miss = |inner: &mut Inner| {
        inner.stats.attach_misses += 1;
        inner.seqs[seq] = SlotSeq {
            hashes: Vec::new(),
            tokens: prompt.to_vec(),
            prompt_rows: prompt.len(),
            held: 0,
            snapshot: None,
            lineage: None,
            ended: None,
            attached: None,
            session_ttl: None,
            fine_hashes: Vec::new(),
            fine_held: 0,
        };
    };
    let Some(cache) = inner.fine_cache.as_mut() else {
        miss(inner);
        return Ok(None);
    };
    let hashes = hash_blocks(prompt, fine_rows);
    let aligned = &prompt[..hashes.len() * fine_rows as usize];
    let m = cache.lookup(&hashes, aligned); // bumps refs for m.blocks nodes: pins them against evict_one_fine

    let mut segments = Vec::with_capacity(m.blocks);
    for i in 0..m.blocks {
        match inner
            .fine_published
            .get(&Some(m.placed[i]))
            .and_then(|v| v.first())
        {
            Some(snap) => segments.push((
                snap.device_va().expect("fine snapshots stay on device"),
                snap.bytes,
            )),
            None => break, // an evicted node: everything past it is untrusted, stop here
        }
    }
    let pick = segments.len();
    let rows = pick as u32 * fine_rows;

    // Release refs on whatever we are NOT keeping (mirrors the native path's own
    // `if pick < m.blocks` dance) — a real device copy happens later, outside this lock
    // (`SharedPrefix::commit_attach` → `restore_fine_segments`), so anything kept must stay
    // pinned until `release_prefix_hold` runs, or a concurrent `evict_one_fine` could free
    // the very snapshot mid-copy.
    if pick < m.blocks {
        cache.release(&hashes, m.blocks);
        if pick > 0 {
            let again = cache.lookup(&hashes[..pick], aligned);
            debug_assert_eq!(again.blocks, pick);
        }
    }
    if rows == 0 || (rows as usize) >= prompt.len() {
        if pick > 0 {
            cache.release(&hashes[..pick], pick);
        }
        miss(inner);
        return Ok(None);
    }
    inner.stats.attach_hits += 1;
    inner.stats.tokens_attached += rows as u64;
    let snap_bytes = segments.iter().map(|&(_, b)| b).sum();
    inner.seqs[seq] = SlotSeq {
        hashes: Vec::new(),
        tokens: prompt.to_vec(),
        prompt_rows: prompt.len(),
        held: 0,
        snapshot: None,
        lineage: None,
        ended: None,
        attached: None,
        session_ttl: None,
        fine_hashes: hashes[..pick].to_vec(),
        fine_held: pick,
    };
    Ok(Some(Attach {
        rows,
        snap_va: 0,
        snap_bytes,
        segments,
        blocks: None,
    }))
}

pub(super) const SHARED_RECENT_TICKS: u64 = 2048;

pub(super) fn stats_of(s: &Shared) -> VmmStats {
    let inner = s.inner.lock();
    let mut out = inner.stats;
    out.hash_collisions = inner.cache.collisions();
    let now = std::time::Instant::now();
    let tick = inner.snapshot_tick;
    for snap in inner.published.values().flatten() {
        out.snapshots_live += 1;
        if snap.attaches >= 2 && tick.saturating_sub(snap.last_used) <= SHARED_RECENT_TICKS {
            out.snapshots_shared += 1;
        }
        if snap.share || snap.kind.has(Kind::SHARED_END) {
            out.snapshots_share += 1;
        }
        if snap.children.len() >= 2 {
            out.snapshots_branch += 1;
        }
        if snap.protect_until.is_some_and(|t| t > now) {
            out.sessions_protected += 1;
        }
    }
    out
}

/// Window-slot index for `(seq, head, block k)` within a track.
#[inline]
pub(super) fn slot_index(s: &Shared, seq: usize, head: u32, k: u32) -> usize {
    ((seq as u32 * s.geo.kvh_full + head) * s.bph + k) as usize
}

/// Device VA of that slot.
#[inline]
pub(super) fn slot_va(s: &Shared, track: &Track, seq: usize, head: u32, k: u32) -> u64 {
    track.va
        + (seq as u64 * s.geo.kvh_full as u64 + head as u64) * s.head_span
        + k as u64 * s.block_bytes
}

pub(super) fn ensure_rows(
    s: &Shared,
    seq: usize,
    rows: u32,
    generation: Option<u64>,
) -> Result<()> {
    let rows = rows.min(s.geo.max_ctx);
    if s.frontier[seq].load(Ordering::Acquire) >= rows {
        return Ok(());
    }
    let _section = EngineSection::enter();
    let mut inner = s.inner.lock();
    // A queued hint must not recreate a retired or reused sequence's mappings.
    if generation.is_some_and(|g| g != s.generation[seq].load(Ordering::Acquire)) {
        return Ok(());
    }
    let target = rows.div_ceil(s.block_rows);
    let kvh = s.geo.kvh_full;
    let first = inner.seq_blocks[seq];
    // Blocks mapped this call and not yet granted access: `(k, id)` of one (track, head) window,
    // whose columns are VA-adjacent, so each contiguous run takes ONE set_access (the ~69 µs call)
    // instead of one per block.
    let mut run: smallvec::SmallVec<[(u32, u32); 8]> = smallvec::SmallVec::new();
    for t in 0..inner.tracks.len() {
        for h in 0..kvh {
            run.clear();
            for k in first..target {
                let slot = slot_index(s, seq, h, k);
                let va = slot_va(s, &inner.tracks[t], seq, h, k);
                match inner.tracks[t].slots[slot] {
                    Slot::Live(_) => continue,
                    // The reclaimer has not reached this column. A private
                    // block is reused in place (no driver call — the new
                    // occupant overwrites every row it reads); a shared one
                    // is cleared here so the fresh map below has the VA.
                    Slot::Stale(id) if inner.blocks[id as usize].refs == 1 => {
                        inner.tracks[t].slots[slot] = Slot::Live(id);
                        inner.stats.blocks_stale -= 1;
                        inner.stats.blocks_kept += 1;
                        continue;
                    }
                    Slot::Stale(id) => {
                        s.ops.unmap(va, s.block_bytes);
                        inner.tracks[t].slots[slot] = Slot::Empty;
                        inner.stats.blocks_stale -= 1;
                        deref_block(s, &mut inner, id);
                    }
                    Slot::Empty => {}
                }
                let mapped = create_block(s, &mut inner).and_then(|id| {
                    let handle = inner.blocks[id as usize].handle;
                    s.ops
                        .map(va, s.block_bytes, handle)
                        .map(|()| id)
                        .map_err(|error| {
                            deref_block(s, &mut inner, id);
                            error
                        })
                });
                match mapped {
                    Ok(id) => run.push((k, id)),
                    Err(error) => {
                        unwind_run(s, &mut inner, t, seq, h, &run);
                        return Err(error);
                    }
                }
            }
            let mut i = 0;
            while i < run.len() {
                let mut j = i + 1;
                while j < run.len() && run[j].0 == run[j - 1].0 + 1 {
                    j += 1;
                }
                let va = slot_va(s, &inner.tracks[t], seq, h, run[i].0);
                if let Err(error) = s.ops.set_access(va, (j - i) as u64 * s.block_bytes) {
                    unwind_run(s, &mut inner, t, seq, h, &run[i..]);
                    return Err(error);
                }
                for &(k, id) in &run[i..j] {
                    inner.tracks[t].slots[slot_index(s, seq, h, k)] = Slot::Live(id);
                }
                i = j;
            }
        }
    }
    if target > first {
        inner.seq_blocks[seq] = target;
        s.frontier[seq].store(target * s.block_rows, Ordering::Release);
    }
    Ok(())
}

/// Unmap and drop blocks [`ensure_rows`] mapped but never granted access; their slots stay empty.
pub(super) fn unwind_run(
    s: &Shared,
    inner: &mut Inner,
    t: usize,
    seq: usize,
    h: u32,
    run: &[(u32, u32)],
) {
    for &(k, id) in run {
        s.ops
            .unmap(slot_va(s, &inner.tracks[t], seq, h, k), s.block_bytes);
        deref_block(s, inner, id);
    }
}

/// Create one physical block — reuse-pool first ([`VmmKv::enable_block_pool`]),
/// then the driver, evicting cache LRU on allocation failure (the OOM half of
/// finding #9's auto-eviction).
///
/// The pool check lives INSIDE the retry loop: an eviction's zero-ref blocks
/// park in the pool rather than freeing VRAM, so after `evict_one` the next
/// usable block is a pooled handle, not a driver create — checking the pool
/// only on entry would spin `create`-fail/evict until the cache ran dry and
/// then report a spurious OOM with reusable handles in hand.
pub(super) fn create_block(s: &Shared, inner: &mut Inner) -> Result<u32> {
    loop {
        if let Some(handle) = inner.pooled.pop() {
            inner.stats.blocks_pooled -= 1;
            inner.stats.blocks_reused += 1;
            inner.stats.blocks_live += 1;
            return Ok(install_block(
                inner,
                Block {
                    handle,
                    refs: 1,
                    copy: None,
                },
            ));
        }
        match s.ops.create(s.block_bytes) {
            Ok(handle) => {
                inner.stats.blocks_created += 1;
                inner.stats.blocks_live += 1;
                return Ok(install_block(
                    inner,
                    Block {
                        handle,
                        refs: 1,
                        copy: None,
                    },
                ));
            }
            Err(e) => {
                // A fatal fault (poisoned context) is not memory pressure —
                // evicting the cache cannot help and would spin it dry.
                if e.is_fatal() {
                    return Err(e);
                }
                if steal_stale(s, inner) {
                    continue;
                }
                // The block store gives memory back first: chunks its released blocks empty
                // (compacting if needed). Evicting a boundary only feeds its reclaim list, so
                // that comes last.
                let shrunk = inner
                    .block_store
                    .as_ref()
                    .map_or(0, |hook| hook.shrink(s.block_bytes));
                if shrunk == 0 && !evict_one(s, inner, false) {
                    return Err(RuntimeError::Oom(format!("vmm kv block: {e}")));
                }
            }
        }
    }
}

/// Under [`VmmKv::enable_stale_reserve`], unmap one retired window's private block and park its
/// handle in the pool (over the cap if need be: [`create_block`] takes it next). `false` when
/// the reserve is off or empty, so memory the reserve holds never turns into an admission OOM.
pub(super) fn steal_stale(s: &Shared, inner: &mut Inner) -> bool {
    if !inner.stale_reserve {
        return false;
    }
    let found = inner.tracks.iter().enumerate().find_map(|(t, track)| {
        track
            .slots
            .iter()
            .enumerate()
            .find_map(|(slot, state)| match *state {
                Slot::Stale(id) if inner.blocks[id as usize].refs == 1 => Some((t, slot, id)),
                _ => None,
            })
    });
    let Some((t, slot, id)) = found else {
        return false;
    };
    let va = inner.tracks[t].va
        + (slot as u64 / s.bph as u64) * s.head_span
        + (slot as u64 % s.bph as u64) * s.block_bytes;
    s.ops.unmap(va, s.block_bytes);
    inner.tracks[t].slots[slot] = Slot::Empty;
    inner.stats.blocks_stale -= 1;
    inner.stats.blocks_reclaimed += 1;
    if let Some(handle) = unref_block(s, inner, id) {
        inner.pooled.push(handle);
        inner.stats.blocks_pooled += 1;
    }
    true
}

/// Slot a block into the table, recycling a freed id when one exists.
pub(super) fn install_block(inner: &mut Inner, block: Block) -> u32 {
    match inner.free_ids.pop() {
        Some(id) => {
            inner.blocks[id as usize] = block;
            id
        }
        None => {
            inner.blocks.push(block);
            (inner.blocks.len() - 1) as u32
        }
    }
}

pub(super) fn trim_cache(s: &Shared, inner: &mut Inner) {
    trim_cache_by(s, inner, evict_one);
}

/// The trim after a cold publish takes only dead leaves and cold boundaries: the blocks the
/// publisher still maps stay charged until it releases them (then they are dead leaves), and a
/// cold admission must not reach a boundary that was used.
pub(super) fn trim_cache_cold(s: &Shared, inner: &mut Inner) {
    trim_cache_by(s, inner, |s, inner, _| {
        if evict_dead_leaf(s, inner) {
            return true;
        }
        let Some(id) = cold_victim(inner) else {
            return false;
        };
        // `spill_unit` keeps a cold spill from displacing a used host boundary.
        if !spill_unit(s, inner, id) {
            with_cause(inner, Some(Mechanism::Cold), None, |inner| {
                policy::evict_unit(s, inner, id)
            });
        }
        true
    });
}

/// The least recently used cold device boundary nobody holds or awaits.
pub(super) fn cold_victim(inner: &Inner) -> Option<u64> {
    inner
        .published
        .values()
        .flatten()
        .filter(|snap| {
            snap.cold()
                && snap.users == 0
                && snap.on_device()
                && !snap_awaited(&inner.awaited, snap)
        })
        .min_by_key(|snap| snap.last_used)
        .map(|snap| snap.id)
}

pub(super) fn trim_cache_by(
    s: &Shared,
    inner: &mut Inner,
    evict_one: impl Fn(&Shared, &mut Inner, bool) -> bool,
) {
    trim_cache_above(s, inner, evict_one, 0);
}

/// [`trim_cache_by`] holding `extra` bytes above the pressure floor (pressure mode only).
pub(super) fn trim_cache_above(
    s: &Shared,
    inner: &mut Inner,
    evict_one: impl Fn(&Shared, &mut Inner, bool) -> bool,
    extra: u64,
) {
    reap_spills(s, inner);
    if let Some(hook) = &inner.block_store {
        hook.reap();
    }
    demote_expired(s, inner);
    let min_free = match s.cache_min_free.load(Ordering::Relaxed) {
        0 => 0,
        floor => floor.saturating_add(extra),
    };
    if min_free > 0 {
        if let Some(mut free) = s.ops.free_bytes() {
            if pfx_trace::on() {
                inner.free_sample = Some((free, std::time::Instant::now()));
            }
            // Real pressure only: a backend that can answer this is authoritative, so
            // `cache_cap` is not consulted at all while this branch runs — that is the
            // point (evict on demand, not on a fixed count of cached bytes). Blocks an
            // eviction hands to the reclaimer thread are released but not free yet: credit
            // them, or one floor flushes every prefix the thread has not caught up with.
            // (Pooled blocks are not free and not credited; the pool cap bounds them.)
            let queued = inner.release_queued;
            loop {
                // The store's spills in flight are credited too, and retired first so their
                // device slots can go back: without either the loop evicted and spilled
                // every boundary it had before one copy completed.
                let store_pending = match &inner.block_store {
                    Some(hook) => {
                        hook.reap();
                        hook.pending_spill_bytes()
                    }
                    None => 0,
                };
                if free
                    + (inner.release_queued - queued)
                    + pending_spill_bytes(inner)
                    + store_pending
                    >= min_free
                {
                    break;
                }
                // The block store gives memory back first: blocks of boundaries already evicted
                // (its reclaim list) and the slabs they empty; evicting more boundaries only
                // feeds that list.
                let shrunk = inner
                    .block_store
                    .as_ref()
                    .map_or(0, |hook| hook.shrink(min_free - free));
                if shrunk == 0
                    && !with_cause(inner, None, Some(Trigger::MinFree), |inner| {
                        evict_one(s, inner, true)
                    })
                {
                    break;
                }
                free = s.ops.free_bytes().unwrap_or(u64::MAX);
            }
            return;
        }
    }
    while s.cache_cap > 0
        && inner
            .stats
            .cache_bytes
            .saturating_sub(pending_spill_bytes(inner))
            > s.cache_cap
    {
        if !with_cause(inner, None, Some(Trigger::SoftCap), |inner| {
            evict_one(s, inner, true)
        }) {
            break;
        }
    }
}

/// `seq` published (or touched) the boundary `id` under `parent`: if that is the boundary it
/// attached, or a continuation of it, the attach's expected continuation exists and its
/// `pending` hold on the attached boundary ends. Other publishes (a checkpoint a waiter asked
/// for below the attach point) leave the lineage open.
pub(super) fn continue_lineage(inner: &mut Inner, seq: usize, id: u64, parent: Option<u64>) {
    let Some(l) = inner.seqs[seq].lineage else {
        return;
    };
    // `id` continues `l` if `l` is `id` or any ancestor of it (a shared end can sit between).
    let mut up = parent;
    let mut continues = l == id;
    while let (false, Some(a)) = (continues, up) {
        continues = a == l;
        up = snap_ref(inner, a).and_then(|snap| snap.parent);
    }
    if !continues {
        return;
    }
    inner.seqs[seq].lineage = None;
    if let Some(snap) = snap_mut(inner, l) {
        snap.pending = snap.pending.saturating_sub(1);
    }
}

/// A session request's prompt end (or the boundary it attached): protected for its TTL.
pub(super) fn protect(inner: &mut Inner, seq: usize, id: u64, kind: Kind) {
    let Some(ttl) = inner.seqs[seq].session_ttl else {
        return;
    };
    if !kind.has(Kind::PROMPT_END) && !kind.has(Kind::TURN_END) {
        return;
    }
    if let Some(snap) = snap_mut(inner, id) {
        snap.protect_until = Some(std::time::Instant::now() + ttl);
    }
}

/// How often [`demote_expired`] scans (lazily, from `trim_cache`).
pub(super) const SESSION_SWEEP: std::time::Duration = if cfg!(test) {
    std::time::Duration::ZERO
} else {
    std::time::Duration::from_secs(1)
};

/// Demote every session boundary whose TTL ran out: free its snapshot, then the radix blocks
/// only it kept attachable, newest block first. Shared ancestors (a system prompt, another
/// chain's blocks) stay under LRU. A boundary in use, awaited or mid-transfer waits for the
/// next sweep.
pub(super) fn demote_expired(s: &Shared, inner: &mut Inner) {
    let now = std::time::Instant::now();
    if inner
        .session_sweep
        .is_some_and(|t| now.duration_since(t) < SESSION_SWEEP)
    {
        return;
    }
    inner.session_sweep = Some(now);
    let awaited = &inner.awaited;
    let expired: Vec<(u64, Option<(u32, u32)>)> = inner
        .published
        .iter()
        .flat_map(|(node, list)| list.iter().map(move |snap| (*node, snap)))
        .filter(|(_, snap)| {
            snap.protect_until.is_some_and(|t| t <= now)
                && snapshots_free(std::slice::from_ref(snap), awaited)
        })
        .map(|(node, snap)| (snap.id, node))
        .collect();
    let host_tier_active = s.host_armed.load(Ordering::Relaxed);
    for (id, node) in expired {
        // A live sequence still maps its blocks: demote once it lets go (a later sweep), so
        // the private suffix goes with the snapshot.
        if node.is_some_and(|key| inner.cache.node_refs(key).is_some_and(|r| r > 0)) {
            continue;
        }
        // When a host tier is armed, demote expired session boundaries to the cold LRU band
        // (same as `demote_session`) instead of hard-deleting them: they spill to host ahead of
        // active sessions and remain attachable in host RAM until space is actually needed.
        if host_tier_active {
            inner.cold_tick += 1;
            let cold = inner.cold_tick;
            if let Some(snap) = snap_mut(inner, id) {
                let bytes = snap.bytes;
                snap.protect_until = None;
                snap.last_used = cold;
                inner.stats.session_demotions += 1;
                inner.stats.session_demoted_bytes += bytes;
            }
            continue;
        }
        let before = inner.stats.cache_bytes + inner.stats.host_snapshot_bytes;
        if !with_cause(inner, Some(Mechanism::SessionDemote), None, |inner| {
            remove_snapshot_id(s, inner, id)
        }) {
            continue;
        }
        if let Some(key) = node.filter(|k| !inner.published.contains_key(&Some(*k))) {
            let published = &inner.published;
            let keys = inner
                .cache
                .evict_chain_from(key, |k| published.contains_key(&Some(k)));
            if !keys.is_empty() {
                cache_changed(s);
            }
            for key in keys {
                if let Some(ids) = inner.node_blocks.remove(&key) {
                    inner.stats.cache_blocks -= ids.len() as u64;
                    inner.stats.cache_bytes -= ids.len() as u64 * s.block_bytes;
                    for b in ids {
                        deref_block(s, inner, b);
                    }
                }
                inner.stats.nodes_evicted += 1;
            }
        }
        inner.stats.session_demotions += 1;
        inner.stats.session_demoted_bytes +=
            before - (inner.stats.cache_bytes + inner.stats.host_snapshot_bytes);
    }
}

/// `seq`'s prompt ended at boundary `id` (published or found published), counted once per
/// request: one more expected continuation of `id`, and one fewer of the nearest ancestor an
/// earlier prompt ended at (this request continues that history, whichever boundary it
/// attached). Returns that ancestor when no prompt end is left on it, for the
/// single-continuation rule (the caller applies it when `id` is safe).
pub(super) fn note_end(inner: &mut Inner, seq: usize, id: u64, kind: Kind) -> Option<u64> {
    if !kind.has(Kind::PROMPT_END) || inner.seqs[seq].ended == Some(id) {
        return None;
    }
    let snap = snap_mut(inner, id)?;
    snap.ends += 1;
    let mut up = snap.parent;
    inner.seqs[seq].ended = Some(id);
    while let Some(a) = up {
        let anc = snap_mut(inner, a)?;
        if anc.ends > 0 {
            anc.ends -= 1;
            return (anc.ends == 0).then_some(a);
        }
        up = anc.parent;
    }
    None
}

/// Drop `seq`'s attach hold on its snapshot; the id whose `users` reached 0, for the
/// single-continuation rule the hold deferred ([`release_snapshot_hold`] applies it at once;
/// `publish_locked` only after the publisher's own boundary is linked).
pub(super) fn drop_snapshot_hold(inner: &mut Inner, seq: usize) -> Option<u64> {
    let id = inner.seqs[seq].snapshot.take()?;
    let snap = snap_mut(inner, id).expect("a held snapshot is published");
    snap.users -= 1;
    (snap.users == 0).then_some(id)
}

pub(super) fn release_snapshot_hold(s: &Shared, inner: &mut Inner, seq: usize) {
    if let Some(id) = drop_snapshot_hold(inner, seq) {
        policy::try_retire(s, inner, id);
    }
    // The fine-chain counterpart: like the snapshot hold above (not like the native radix
    // `held`/`hashes` below, which `release_prefix_hold` keeps for the whole request because
    // whole blocks stay multi-mapped into the live window) — fine segments are copied ONCE,
    // synchronously, and the live window is independent of them afterward, so the hold only
    // needs to survive until that copy finishes, i.e. exactly as long as a snapshot's `users`
    // ref does. `mem::take` makes this idempotent: `finish_attach` runs it right after the
    // copy, and `release_prefix_hold`'s later call (below) is then a no-op.
    let fine_held = std::mem::take(&mut inner.seqs[seq].fine_held);
    if fine_held > 0 {
        let fine_hashes = std::mem::take(&mut inner.seqs[seq].fine_hashes);
        if let Some(cache) = inner.fine_cache.as_mut() {
            cache.release(&fine_hashes, fine_held);
        }
    }
}

pub(super) fn release_prefix_hold(s: &Shared, inner: &mut Inner, seq: usize) {
    release_snapshot_hold(s, inner, seq);
    let held = std::mem::take(&mut inner.seqs[seq]);
    if held.held > 0 {
        inner.cache.release(&held.hashes, held.held);
    }
}

/// Free a snapshot already removed from `published`: tree links first, then the buffer(s).
pub(super) fn free_snapshot(s: &Shared, inner: &mut Inner, snap: Snap) {
    assert_eq!(snap.users, 0, "evicting an in-flight snapshot");
    // Before the unlink: a retire it cascades into reports after this drop.
    if pfx_trace::on() {
        pfx_trace::emit(pfx_trace::Event::Drop {
            t: std::time::Instant::now(),
            id: snap.id,
            rows: snap.rows,
            mechanism: inner.drop_mech,
            trigger: inner.drop_trigger,
            host: snap.store.on_host(),
            attaches: snap.attaches,
        });
    }
    inner.by_id.remove(&snap.id);
    policy::unlink_snapshot(s, inner, &snap);
    if inner.drop_mech != Mechanism::Retire {
        inner.stats.snapshots_evicted += 1;
    }
    match snap.store {
        SnapStore::Device(va) => {
            inner.stats.snapshot_bytes -= snap.bytes;
            inner.stats.cache_bytes -= snap.bytes;
            if !snap.quarantined {
                s.ops.free(va);
            }
        }
        // The copy still reads `va`: retire it before freeing either side; an unproven
        // completion keeps both (never freed, never reused).
        SnapStore::Spilling { va, slot, fence } => {
            inner.stats.snapshot_bytes -= snap.bytes;
            inner.stats.cache_bytes -= snap.bytes;
            if let Some(tier) = inner.host.as_mut() {
                tier.forget_spill(snap.id);
            }
            match s.ops.fence_wait(fence) {
                Ok(()) => {
                    s.ops.free(va);
                    if let Some(tier) = inner.host.as_mut() {
                        tier.release_slot(slot);
                    }
                }
                Err(error) => {
                    inner.stats.spill_fence_failures += 1;
                    if let Some(tier) = inner.host.as_mut() {
                        tier.quarantined += 1;
                    }
                    tracing::error!(error = %error, "vmm host tier: fence failed, buffers quarantined");
                }
            }
        }
        SnapStore::Host(slot) => {
            inner.stats.host_snapshots -= 1;
            inner.stats.host_snapshot_bytes -= snap.bytes;
            inner.stats.host_evictions += 1;
            if let Some(tier) = inner.host.as_mut() {
                tier.release_slot(slot);
            }
        }
        SnapStore::Restoring(_) => unreachable!("a restoring snapshot is held"),
        SnapStore::Blocks { handle, state } => {
            match state {
                BlockState::Host => {
                    inner.stats.host_snapshots -= 1;
                    inner.stats.host_snapshot_bytes -= snap.bytes;
                    inner.stats.host_evictions += 1;
                }
                BlockState::Device => {
                    inner.stats.snapshot_bytes -= snap.bytes;
                    inner.stats.cache_bytes -= snap.bytes;
                }
                BlockState::Restoring | BlockState::Spilling => {
                    unreachable!("a restoring or spilling snapshot is held")
                }
            }
            if let Some(hook) = &inner.block_store {
                hook.release(handle);
            }
        }
    }
}

/// A spill whose fence failed: the device copy stays valid (a D2H copy only reads it) but is
/// never freed, and the host slot is never reused.
pub(super) fn quarantine(s: &Shared, inner: &mut Inner, id: u64, error: &RuntimeError) {
    let _ = s;
    inner.stats.spill_fence_failures += 1;
    tracing::error!(error = %error, id, "vmm host tier: fence failed, buffers quarantined");
    if let Some(tier) = inner.host.as_mut() {
        tier.forget_spill(id);
        tier.quarantined += 1;
    }
    if let Some(snap) = snap_mut(inner, id) {
        if let SnapStore::Spilling { va, .. } = snap.store {
            snap.store = SnapStore::Device(va);
            snap.quarantined = true;
        }
    }
}

/// Unwind a failed attach to an empty window. Unmap exactly what is mapped — the backend's
/// unmap contract is exact mapped ranges (`device/cuda.rs`), never a blanket sweep: every
/// slot of the window is mapped except the maps that never landed (`unlanded`), the kept
/// blocks and the stale columns past the prefix included. Unmapped UNDER the lock, as
/// `reclaim_stale` does, so the reclaimer and `ensure_rows` only ever see a slot mapped or
/// empty; the returned handles are the caller's to release once the lock drops.
pub(super) fn unwind_attach(
    s: &Shared,
    inner: &mut Inner,
    seq: usize,
    pick: usize,
    kvh: usize,
    unlanded: &rustc_hash::FxHashSet<u64>,
) -> Vec<u64> {
    inner.stats.blocks_shared_mapped -= (pick * inner.tracks.len() * kvh) as u64;
    let mut orphans: Vec<u64> = Vec::new();
    for t in 0..inner.tracks.len() {
        for h in 0..s.geo.kvh_full {
            for k in 0..s.bph {
                let slot = slot_index(s, seq, h, k);
                if let Some(id) = take_slot(inner, t, slot) {
                    let va = slot_va(s, &inner.tracks[t], seq, h, k);
                    if !unlanded.contains(&va) {
                        s.ops.unmap(va, s.block_bytes);
                    }
                    if let Some(hnd) = unref_block(s, inner, id) {
                        orphans.push(hnd);
                    }
                }
            }
        }
    }
    inner.seq_blocks[seq] = 0;
    s.frontier[seq].store(0, Ordering::Release);
    release_prefix_hold(s, inner, seq);
    orphans
}

/// The published snapshot with this id.
pub(super) fn snap_mut(inner: &mut Inner, id: u64) -> Option<&mut Snap> {
    let key = *inner.by_id.get(&id)?;
    inner
        .published
        .get_mut(&key)?
        .iter_mut()
        .find(|snap| snap.id == id)
}

pub(super) fn snap_ref(inner: &Inner, id: u64) -> Option<&Snap> {
    let key = *inner.by_id.get(&id)?;
    inner.published.get(&key)?.iter().find(|snap| snap.id == id)
}

/// A waiter's reservation names this snapshot ([`VmmKv::inflight_prefix`]).
pub(super) fn snap_awaited(awaited: &[Option<Await>], snap: &Snap) -> bool {
    awaited
        .iter()
        .flatten()
        .any(|a| a.rows == snap.rows && a.chain == snap.chain)
}

/// None of `list` is held (an attach, a prefetch), awaited, or mid-transfer.
pub(super) fn snapshots_free(list: &[Snap], awaited: &[Option<Await>]) -> bool {
    list.iter().all(|snap| {
        snap.users == 0
            && !snap_awaited(awaited, snap)
            && matches!(
                snap.store,
                SnapStore::Device(_)
                    | SnapStore::Host(_)
                    | SnapStore::Blocks {
                        state: BlockState::Device | BlockState::Host,
                        ..
                    }
            )
    })
}

/// Every snapshot on radix node `key` may be freed with it ([`snapshots_free`]).
pub(super) fn node_snapshots_free(inner: &Inner, key: (u32, u32)) -> bool {
    inner
        .published
        .get(&Some(key))
        .is_none_or(|list| snapshots_free(list, &inner.awaited))
}

/// Free every snapshot on radix node `key`, one at a time through [`remove_snapshot_id`], so
/// each unlinks from the boundary tree while the others are still indexed.
pub(super) fn drop_node_snapshots(s: &Shared, inner: &mut Inner, key: (u32, u32)) {
    let ids: Vec<u64> = inner
        .published
        .get(&Some(key))
        .map(|list| list.iter().map(|snap| snap.id).collect())
        .unwrap_or_default();
    for id in ids {
        remove_snapshot_id(s, inner, id);
    }
}

/// Remove the snapshot with this id from `published` and free it.
pub(super) fn remove_snapshot_id(s: &Shared, inner: &mut Inner, id: u64) -> bool {
    let Some(&node) = inner.by_id.get(&id) else {
        return false;
    };
    let Some(index) = inner
        .published
        .get(&node)
        .and_then(|list| list.iter().position(|snap| snap.id == id))
    else {
        return false;
    };
    remove_snapshot(s, inner, node, index);
    true
}

/// Fine-cache eviction ([`VmmKv::enable_fine_matching`]): the cheapest tier, no physical
/// block behind it, so `evict_one` tries this first. Driven entirely by `fine_cache`'s own
/// LRU (`PrefixCache::evict_lru` only picks a zero-ref LEAF, so a node a live attach is still
/// reading, or an ancestor of one, cannot be picked — the same guarantee the native path
/// leans on for `inner.cache`); this function only reacts to that choice by freeing the
/// backing [`Snap`] it names. `Snap::users` is unused here (always 0): the radix ref IS the
/// protection, held via `SlotSeq::fine_hashes`/`fine_held` until `release_snapshot_hold`.
pub(super) fn evict_one_fine(s: &Shared, inner: &mut Inner) -> bool {
    let Some(cache) = inner.fine_cache.as_mut() else {
        return false;
    };
    let Some(key) = cache.evict_lru() else {
        return false;
    };
    if let Some(snapshots) = inner.fine_published.remove(&Some(key)) {
        for snap in snapshots {
            free_snapshot(s, inner, snap);
        }
        inner.stats.nodes_evicted += 1;
        return true;
    }
    // A radix node with no backing snapshot: already reclaimed some other way, or never
    // filled (should not happen by construction, but evicting the dangling node itself —
    // already done by `evict_lru` above — is enough to make progress either way).
    true
}

/// A zero-ref leaf block with no snapshot on it: attach needs a snapshot at or below the
/// matched depth, so no request can use it again. Frees its blocks.
pub(super) fn evict_dead_leaf(s: &Shared, inner: &mut Inner) -> bool {
    let published = &inner.published;
    let Some(key) = inner
        .cache
        .evict_lru_where(|key| !published.contains_key(&Some(key)))
    else {
        return false;
    };
    cache_changed(s);
    if let Some(ids) = inner.node_blocks.remove(&key) {
        inner.stats.cache_blocks -= ids.len() as u64;
        inner.stats.cache_bytes -= ids.len() as u64 * s.block_bytes;
        for id in ids {
            deref_block(s, inner, id);
        }
    }
    inner.stats.nodes_evicted += 1;
    true
}

/// Fine chunks, then dead blocks, then the boundary tree's one LRU
/// ([`policy::evict_one_tree`]). `false` when pinned.
pub(super) fn evict_one(s: &Shared, inner: &mut Inner, preserve_hot: bool) -> bool {
    cache_changed(s);
    if evict_one_fine(s, inner) {
        return true;
    }
    if evict_dead_leaf(s, inner) {
        return true;
    }
    policy::evict_one_tree(s, inner, preserve_hot)
}

pub(super) fn remove_snapshot(
    s: &Shared,
    inner: &mut Inner,
    node: Option<(u32, u32)>,
    index: usize,
) {
    cache_changed(s);
    let snap = inner.published.get_mut(&node).unwrap().swap_remove(index);
    if inner.published[&node].is_empty() {
        inner.published.remove(&node);
    }
    free_snapshot(s, inner, snap);
}

/// Drop one reference; a handle that hits zero refs and misses the pool is
/// released on the background thread when deferred reclaim is on (a zero-ref
/// block is mapped nowhere, so the release can run at any later time), else
/// inline.
pub(super) fn deref_block(s: &Shared, inner: &mut Inner, id: u32) {
    if let Some(h) = unref_block(s, inner, id) {
        match &inner.jobs {
            Some(tx) if tx.send(Job::Release(h)).is_ok() => inner.release_queued += s.block_bytes,
            _ => s.ops.release(h),
        }
    }
}

/// Drop one reference; at zero, park the handle in the reuse pool (under the
/// cap) or hand it back. A returned handle is the CALLER's to release — the
/// attach path batches its releases outside the `inner` lock.
pub(super) fn unref_block(s: &Shared, inner: &mut Inner, id: u32) -> Option<u64> {
    let b = &mut inner.blocks[id as usize];
    b.refs -= 1;
    if b.refs != 0 {
        return None;
    }
    let handle = b.handle;
    let copy = b.copy.take();
    inner.stats.blocks_live -= 1;
    inner.free_ids.push(id);
    if let Some((track, slot)) = copy {
        *copy_slot(inner, track as usize, slot) = CopySlot::Spare(handle);
        inner.spares += 1;
        if inner.spares as usize > spare_cap(s, inner) {
            if let Some(tx) = &inner.jobs {
                let _ = tx.send(Job::DropSpare { track, slot });
            }
        }
        return None;
    }
    if inner.pooled.len() < s.pool_cap.load(Ordering::Relaxed) as usize {
        inner.pooled.push(handle);
        inner.stats.blocks_pooled += 1;
        None
    } else {
        Some(handle)
    }
}

/// Empty a window slot, returning the block id it held (live or stale).
pub(super) fn take_slot(inner: &mut Inner, t: usize, slot: usize) -> Option<u32> {
    match std::mem::replace(&mut inner.tracks[t].slots[slot], Slot::Empty) {
        Slot::Empty => None,
        Slot::Live(id) => Some(id),
        Slot::Stale(id) => {
            inner.stats.blocks_stale -= 1;
            Some(id)
        }
    }
}

/// Unmap and dereference every block mapped in `seq`'s windows; returns the
/// number of unmaps issued.
pub(super) fn release_window(s: &Shared, inner: &mut Inner, seq: usize) -> u32 {
    let mut unmapped = 0;
    for t in 0..inner.tracks.len() {
        for h in 0..s.geo.kvh_full {
            for k in 0..s.bph {
                let slot = slot_index(s, seq, h, k);
                if let Some(id) = take_slot(inner, t, slot) {
                    let va = slot_va(s, &inner.tracks[t], seq, h, k);
                    s.ops.unmap(va, s.block_bytes);
                    deref_block(s, inner, id);
                    unmapped += 1;
                }
            }
        }
    }
    inner.seq_blocks[seq] = 0;
    s.frontier[seq].store(0, Ordering::Release);
    unmapped
}

/// The deferred form of [`release_window`] ([`VmmKv::enable_deferred_reclaim`]).
///
/// On ROCr every `hsa_amd_vmem_unmap` is a KFD ioctl with a TLB flush —
/// hundreds of µs, serialized process-wide — so unmapping a 66k-token GLM
/// occupant's ~580 blocks per rank here cost ~1.9 s of engine-thread time at
/// TP8. Nothing about that work has to happen before the next occupant starts
/// EXCEPT block column 0: prefill writes row 0 at once, and an idle decode
/// row parks at `pos = 0`, so column 0 must be private and mapped now.
///
/// * column 0, private block (`refs == 1`): kept in place, no driver call —
///   the KV cache is append-only, the new sequence overwrites every row it
///   reads, so the stale bytes are unreachable (same argument as skipping the
///   KV memset);
/// * column 0, shared block (published into the prefix cache, or attached
///   from it): unmapped here — overwriting it would corrupt every sharer —
///   and `ensure_rows(seq, 1)` maps a fresh private block;
/// * columns ≥ 1: left mapped and marked `Slot::Stale`; the reclaimer thread
///   unmaps them column-major (lowest first, ahead of the new occupant's
///   frontier), `ensure_rows` reuses a private one in place or clears a
///   shared one inline if it gets there first, and `try_attach` drops them
///   with the rest of the window.
///
/// Budget: unchanged. A stale block is one the synchronous path would already
/// have unmapped; it holds no extra HBM (the cache keeps shared blocks either
/// way, private ones reach the pool/driver as soon as the reclaimer runs), and
/// the pool cap and cache cap apply as before. Returns the unmaps issued here.
pub(super) fn retire_window(s: &Shared, inner: &mut Inner, seq: usize) -> u32 {
    let kvh = s.geo.kvh_full;
    let mut unmapped = 0;
    let mut column0_live = true;
    for t in 0..inner.tracks.len() {
        for h in 0..kvh {
            let slot = slot_index(s, seq, h, 0);
            match inner.tracks[t].slots[slot] {
                Slot::Live(id) | Slot::Stale(id) if inner.blocks[id as usize].refs == 1 => {
                    if inner.tracks[t].slots[slot] != Slot::Live(id) {
                        inner.stats.blocks_stale -= 1;
                        inner.tracks[t].slots[slot] = Slot::Live(id);
                    }
                    inner.stats.blocks_kept += 1;
                }
                Slot::Live(_) | Slot::Stale(_) => {
                    let id = take_slot(inner, t, slot).unwrap();
                    s.ops
                        .unmap(slot_va(s, &inner.tracks[t], seq, h, 0), s.block_bytes);
                    deref_block(s, inner, id);
                    unmapped += 1;
                    column0_live = false;
                }
                Slot::Empty => column0_live = false,
            }
        }
    }
    let mut stale = 0u64;
    for t in 0..inner.tracks.len() {
        for h in 0..kvh {
            for k in 1..s.bph {
                let slot = slot_index(s, seq, h, k);
                if let Slot::Live(id) = inner.tracks[t].slots[slot] {
                    inner.tracks[t].slots[slot] = Slot::Stale(id);
                    stale += 1;
                }
            }
        }
    }
    inner.stats.blocks_stale += stale;
    let blocks = u32::from(column0_live && !inner.tracks.is_empty());
    inner.seq_blocks[seq] = blocks;
    s.frontier[seq].store(blocks * s.block_rows, Ordering::Release);
    if stale > 0 {
        if let Some(tx) = &inner.jobs {
            let _ = tx.send(Job::Retire(seq as u32));
        }
    }
    unmapped
}

pub(super) fn copy_slot(inner: &mut Inner, track: usize, slot: u32) -> &mut CopySlot {
    &mut inner.tracks[track].copy[(slot / COPY_REGION) as usize].1[(slot % COPY_REGION) as usize]
}

/// Claim a copy slot on `track`: a mapped spare first (if `take_spare`), else an empty slot,
/// reserving a new region when every slot is taken. Returns `(slot, va, spare handle)`.
pub(super) fn claim_copy_slot(
    s: &Shared,
    inner: &mut Inner,
    track: usize,
    take_spare: bool,
) -> Option<(u32, u64, Option<u64>)> {
    let Inner { tracks, spares, .. } = inner;
    let copy = &mut tracks[track].copy;
    let mut empty = None;
    for (r, (va, slots)) in copy.iter_mut().enumerate() {
        for (i, slot) in slots.iter_mut().enumerate() {
            match *slot {
                CopySlot::Spare(handle) if take_spare => {
                    *slot = CopySlot::Busy;
                    *spares -= 1;
                    let index = r as u32 * COPY_REGION + i as u32;
                    return Some((index, *va + i as u64 * s.block_bytes, Some(handle)));
                }
                CopySlot::Empty if empty.is_none() => empty = Some((r, i)),
                _ => {}
            }
        }
    }
    let (r, i) = match empty {
        Some(at) => at,
        None => {
            let va = s.ops.reserve(u64::from(COPY_REGION) * s.block_bytes).ok()?;
            copy.push((va, vec![CopySlot::Empty; COPY_REGION as usize]));
            (copy.len() - 1, 0)
        }
    };
    copy[r].1[i] = CopySlot::Busy;
    Some((
        r as u32 * COPY_REGION + i as u32,
        copy[r].0 + i as u64 * s.block_bytes,
        None,
    ))
}

/// [`Job::DropSpare`]: unmap and release one spare while the pool holds more than its spare cap.
/// The slot is `Busy` during the unmap, which runs with the pool lock released.
pub(super) fn drop_spare(s: &Shared, track: usize, slot: u32) {
    let _turn = reclaim_turn();
    let (va, handle) = {
        let mut inner = s.inner.lock();
        let CopySlot::Spare(handle) = *copy_slot(&mut inner, track, slot) else {
            return;
        };
        if inner.spares as usize <= spare_cap(s, &inner) {
            return;
        }
        *copy_slot(&mut inner, track, slot) = CopySlot::Busy;
        inner.spares -= 1;
        inner.stats.spares_dropped += 1;
        let base = inner.tracks[track].copy[(slot / COPY_REGION) as usize].0;
        (base + u64::from(slot % COPY_REGION) * s.block_bytes, handle)
    };
    s.ops.unmap(va, s.block_bytes);
    s.ops.release(handle);
    *copy_slot(&mut s.inner.lock(), track, slot) = CopySlot::Empty;
}

pub(super) fn spares_on(track: &Track) -> u32 {
    let slots = track.copy.iter().flat_map(|(_, slots)| slots);
    slots
        .filter(|slot| matches!(slot, CopySlot::Spare(_)))
        .count() as u32
}

/// [`Job::Refill`]: map spares until every track holds [`spare_target`], so a copy-out lands in a
/// mapped block and a request's finish issues no map. Pooled handles first, else a create. With a
/// full cache the evicted copies already refill the target and this maps nothing. Every driver
/// call yields to engine sections.
pub(super) fn refill_spares(s: &Shared) {
    let bb = s.block_bytes;
    loop {
        let (track, slot, dst, pooled) = {
            let mut guard = s.inner.lock();
            let inner = &mut *guard;
            let target = spare_target(s, inner);
            let Some(track) = inner.tracks.iter().position(|t| spares_on(t) < target) else {
                return;
            };
            let pooled = inner.pooled.pop();
            if pooled.is_some() {
                inner.stats.blocks_pooled -= 1;
            }
            let Some((slot, dst, _)) = claim_copy_slot(s, inner, track, false) else {
                if let Some(handle) = pooled {
                    inner.pooled.push(handle);
                    inner.stats.blocks_pooled += 1;
                }
                return;
            };
            (track, slot, dst, pooled)
        };
        let _turn = reclaim_turn();
        let (handle, created) = match pooled {
            Some(handle) => (handle, false),
            None => match s.ops.create(bb) {
                Ok(handle) => (handle, true),
                Err(_) => {
                    *copy_slot(&mut s.inner.lock(), track, slot) = CopySlot::Empty;
                    return;
                }
            },
        };
        let mapped = s.ops.map(dst, bb, handle).is_ok();
        let ok = mapped && s.ops.set_access(dst, bb).is_ok();
        if mapped && !ok {
            s.ops.unmap(dst, bb);
        }
        let mut inner = s.inner.lock();
        if created {
            inner.stats.blocks_created += 1;
        }
        if !ok {
            *copy_slot(&mut inner, track, slot) = CopySlot::Empty;
            drop(inner);
            s.ops.release(handle);
            return;
        }
        *copy_slot(&mut inner, track, slot) = CopySlot::Spare(handle);
        inner.spares += 1;
    }
}

/// [`Job::CopyOut`]. A row-0 block held by exactly `seq`'s window and one radix node gets a copy
/// that takes over the node's reference, so the next occupant's [`retire_window`] keeps the block
/// in place instead of unmapping it inline. No unmap on any path: a copy stays mapped at its copy
/// slot for its whole life, and when the cache drops it the slot keeps it mapped as a spare that
/// the next copy-out copies into without a driver call (a serialized KFD unmap is ~120 µs, and
/// 78 of them per rank per request starved the copies they were cleaning up after). The window
/// mapping is never touched, so a parked decode row reading it is unaffected. Each copy chunk
/// re-checks `generation` and sets `copy_reading` under the pool lock, then copies with the lock
/// released: a `begin_seq` bumps the generation under that lock (stopping the next chunk) and waits
/// out the chunk in flight before its inline swap can unmap the source or row 0 is written, while
/// publish, `ensure_rows` and map-ahead on this pool never wait on a copy (holding the lock through
/// the copies cost C16 prefill ticks ~49 ms of deferred publish, slotclear-t4-arms3). The copies are not behind the process-wide reclaim gate: they parallelize across
/// devices (8 devices x 78 blocks: 11.15 ms serial, 2.13 ms one thread per device) where the
/// driver's vmem calls do not, and holding the gate made the ranks' copies and maps queue on
/// each other past the next admission. A block commits only if the
/// generation, the slot, its refcount and the node entry are all unchanged; an uncommitted copy
/// target stays mapped as a spare.
pub(super) fn copy_out(s: &Shared, seq: usize, generation: u64) {
    struct Entry {
        track: usize,
        head: u32,
        node: (u32, u32),
        index: usize,
        old: u32,
        slot: u32,
        handle: Option<u64>,
        mapped: bool,
        pooled: bool,
        created: bool,
        src: u64,
        dst: u64,
    }
    let kvh = s.geo.kvh_full;
    let bb = s.block_bytes;
    let t0 = std::time::Instant::now();
    let mut entries = Vec::new();
    {
        let mut guard = s.inner.lock();
        let inner = &mut *guard;
        if s.generation[seq].load(Ordering::Acquire) == generation {
            let mut want: FxHashMap<u32, (usize, u32)> = FxHashMap::default();
            for (t, track) in inner.tracks.iter().enumerate() {
                for h in 0..kvh {
                    if let Slot::Live(id) = track.slots[slot_index(s, seq, h, 0)] {
                        if inner.blocks[id as usize].refs == 2 {
                            want.insert(id, (t, h));
                        }
                    }
                }
            }
            let mut found = Vec::new();
            if !want.is_empty() {
                for (&node, ids) in &inner.node_blocks {
                    for (index, id) in ids.iter().enumerate() {
                        if let Some(&(track, head)) = want.get(id) {
                            found.push((track, head, node, index, *id));
                        }
                    }
                }
            }
            for (track, head, node, index, old) in found {
                let Some((slot, dst, spare)) = claim_copy_slot(s, inner, track, true) else {
                    continue;
                };
                let src = slot_va(s, &inner.tracks[track], seq, head, 0);
                let (handle, pooled) = match spare {
                    Some(handle) => (Some(handle), false),
                    None => match inner.pooled.pop() {
                        Some(handle) => {
                            inner.stats.blocks_pooled -= 1;
                            (Some(handle), true)
                        }
                        None => (None, false),
                    },
                };
                entries.push(Entry {
                    track,
                    head,
                    node,
                    index,
                    old,
                    slot,
                    handle,
                    mapped: spare.is_some(),
                    pooled,
                    created: false,
                    src,
                    dst,
                });
            }
        }
        if entries.is_empty() {
            inner.copying[seq] = false;
            s.copy_cv.notify_all();
            return;
        }
    }

    let mut ok = true;
    let mut maps = 0u32;
    for e in entries.iter_mut().filter(|e| !e.mapped) {
        let _turn = reclaim_turn();
        let handle = match e.handle {
            Some(handle) => handle,
            None => match s.ops.create(bb) {
                Ok(handle) => {
                    e.handle = Some(handle);
                    e.created = true;
                    handle
                }
                Err(_) => {
                    ok = false;
                    break;
                }
            },
        };
        if s.ops.map(e.dst, bb, handle).is_err() {
            ok = false;
            break;
        }
        if s.ops.set_access(e.dst, bb).is_err() {
            s.ops.unmap(e.dst, bb);
            ok = false;
            break;
        }
        e.mapped = true;
        maps += 1;
    }
    let t1 = std::time::Instant::now();
    if ok {
        for chunk in entries.chunks(8) {
            let pairs: Vec<_> = chunk.iter().map(|e| (e.dst, e.src, bb)).collect();
            {
                let mut inner = s.inner.lock();
                if s.generation[seq].load(Ordering::Acquire) != generation {
                    ok = false;
                    break;
                }
                inner.copy_reading[seq] = true;
            }
            ok = s.ops.copy_dtod_batch(&pairs).is_ok();
            s.inner.lock().copy_reading[seq] = false;
            s.copy_cv.notify_all();
            if !ok {
                break;
            }
        }
    }

    let t2 = std::time::Instant::now();
    let mut committed = 0u64;
    let mut release = Vec::new();
    let mut spare_state = (0u32, 0u64);
    {
        let mut guard = s.inner.lock();
        let inner = &mut *guard;
        let current = ok && s.generation[seq].load(Ordering::Acquire) == generation;
        let cap = s.pool_cap.load(Ordering::Relaxed) as usize;
        for e in &entries {
            if e.created {
                inner.stats.blocks_created += 1;
            }
            let Some(handle) = e.handle else {
                *copy_slot(inner, e.track, e.slot) = CopySlot::Empty;
                continue;
            };
            if current
                && e.mapped
                && inner.tracks[e.track].slots[slot_index(s, seq, e.head, 0)] == Slot::Live(e.old)
                && inner.blocks[e.old as usize].refs == 2
                && inner
                    .node_blocks
                    .get(&e.node)
                    .and_then(|ids| ids.get(e.index))
                    == Some(&e.old)
            {
                let copy = Some((e.track as u32, e.slot));
                let id = install_block(
                    inner,
                    Block {
                        handle,
                        refs: 1,
                        copy,
                    },
                );
                *copy_slot(inner, e.track, e.slot) = CopySlot::Held(id);
                inner.node_blocks.get_mut(&e.node).unwrap()[e.index] = id;
                inner.blocks[e.old as usize].refs -= 1;
                inner.stats.blocks_live += 1;
                inner.stats.blocks_copied_out += 1;
                if e.pooled {
                    inner.stats.blocks_reused += 1;
                }
                committed += 1;
            } else if e.mapped {
                *copy_slot(inner, e.track, e.slot) = CopySlot::Spare(handle);
                inner.spares += 1;
            } else {
                *copy_slot(inner, e.track, e.slot) = CopySlot::Empty;
                if inner.pooled.len() < cap {
                    inner.pooled.push(handle);
                    inner.stats.blocks_pooled += 1;
                } else {
                    release.push(handle);
                }
            }
        }
        let mut excess = (inner.spares as usize).saturating_sub(spare_cap(s, inner));
        if let Some(tx) = inner.jobs.as_ref().filter(|_| excess > 0) {
            'excess: for (t, track) in inner.tracks.iter().enumerate() {
                for (r, (_, slots)) in track.copy.iter().enumerate() {
                    for (i, slot) in slots.iter().enumerate() {
                        if excess == 0 {
                            break 'excess;
                        }
                        if matches!(slot, CopySlot::Spare(_)) {
                            let slot = r as u32 * COPY_REGION + i as u32;
                            let _ = tx.send(Job::DropSpare {
                                track: t as u32,
                                slot,
                            });
                            excess -= 1;
                        }
                    }
                }
            }
        }
        inner.copying[seq] = false;
        s.copy_cv.notify_all();
        if let Some(tx) = &inner.jobs {
            let _ = tx.send(Job::Refill);
        }
        spare_state = (inner.spares, inner.stats.spares_dropped);
    }
    for handle in release {
        let _turn = reclaim_turn();
        s.ops.release(handle);
    }
    tracing::debug!(
        seq,
        planned = entries.len(),
        committed,
        maps,
        spares = spare_state.0,
        spares_dropped = spare_state.1,
        map_us = (t1 - t0).as_micros() as u64,
        copy_us = (t2 - t1).as_micros() as u64,
        "vmm copy_out"
    );
}

/// Reclaimer half of [`retire_window`]: unmap and dereference `seq`'s stale
/// slots one block per lock hold, lowest column first. The unmap runs UNDER
/// the pool lock so a slot is atomically either mapped-and-stale or empty —
/// no in-flight state for `ensure_rows`/`try_attach` to wait on. The engine
/// thread's lock-free `frontier` fast path is unaffected; a caller that does
/// take the lock waits for at most one unmap. Idempotent: a repeated retire
/// of the same sequence finds nothing left.
pub(super) fn reclaim_stale(s: &Shared, seq: usize) {
    let kvh = s.geo.kvh_full;
    loop {
        let _turn = reclaim_turn();
        let mut inner = s.inner.lock();
        let mut next = None;
        // Private blocks may stay for the next occupant while the reserve fits the pool cap.
        let keep_private = inner.stale_reserve
            && inner.stats.blocks_stale as usize + inner.pooled.len() + inner.spares as usize
                <= s.pool_cap.load(Ordering::Relaxed) as usize;
        'scan: for k in 1..s.bph {
            for t in 0..inner.tracks.len() {
                for h in 0..kvh {
                    let slot = slot_index(s, seq, h, k);
                    if let Slot::Stale(id) = inner.tracks[t].slots[slot] {
                        if keep_private && inner.blocks[id as usize].refs == 1 {
                            continue;
                        }
                        next = Some((t, h, k, slot, id));
                        break 'scan;
                    }
                }
            }
        }
        let Some((t, h, k, slot, id)) = next else {
            return;
        };
        s.ops
            .unmap(slot_va(s, &inner.tracks[t], seq, h, k), s.block_bytes);
        inner.tracks[t].slots[slot] = Slot::Empty;
        inner.stats.blocks_stale -= 1;
        inner.stats.blocks_reclaimed += 1;
        let handle = unref_block(s, &mut inner, id);
        drop(inner);
        if let Some(h) = handle {
            s.ops.release(h);
        }
    }
}
