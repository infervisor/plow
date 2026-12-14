//! The CPU engine behind a served slug: `batch` sequence slots, prefill into a
//! slot (whole prompt), one batched greedy decode step per tick —
//! the same shape as the single-GPU AMD engine, so it rides the mux's
//! [`SeqEngine`] tick unchanged. Slot `i` of the mux IS engine slot `i`.

use std::path::Path;
use std::sync::Arc;

use packet::dev::PrefillSpan;

use super::engine::SeqEngine;
use crate::exec::cpu::engine::{next_chunk, Chunk, CpuEngine, CpuEngineOpts, CpuModel, PackMember};
use crate::{Result, RuntimeError};

/// The slot-engine surface this serve engine drives. Implemented by the CPU worker-pool engine
/// and the Metal engine: both load through [`CpuModel`] and share the program/slot semantics
/// (single-sequence prefill rebased onto a slot, one batched decode step on the narrowest rung),
/// so one serve engine and one mux tick body cover both units.
pub trait SlotEngine: Send {
    fn prefill_buckets(&self) -> Vec<(usize, u32)>;
    fn prefill_slot(&mut self, slot: usize, prompt: &[u32]) -> Result<u32>;
    fn prefill_slot_chunk(&mut self, slot: usize, prompt: &[u32], ch: Chunk) -> Result<()>;
    fn last_token(&self) -> Result<u32>;
    fn decode_step_batched_at(
        &mut self,
        pos: &[u32],
        kvlen: &[u32],
        ids: &[u32],
        dp: usize,
    ) -> Result<Vec<u32>>;
    /// Sequence slots.
    fn batch(&self) -> usize;
    /// Decode rung widths, ascending.
    fn decode_rungs(&self) -> Vec<u32>;
    /// `(program, rung width)` of the narrowest decode program covering `rows` slots.
    fn decode_prog_for(&self, rows: usize) -> (usize, u32);
    /// Smallest sliding ring's `stride - window` (see [`CpuServe::ring_slack`]).
    fn ring_slack(&self) -> u32;
    /// The engine steps the live slots in a rung sized by their count, wherever they sit.
    fn compacts_rows(&self) -> bool {
        false
    }
    /// The host-memory model, for engines whose slot state the host can copy.
    fn host_model(&self) -> Option<&CpuModel> {
        None
    }
    fn max_ctx(&self) -> usize;
    /// One line for the ready log (unit, threads, tier).
    fn describe(&self) -> String;
    /// Whether [`Self::logits_row`] exposes every sampled row for host sampling.
    fn host_sampling(&self) -> bool {
        false
    }
    /// Row `row` of the last program's softcapped logits as f32; `false` = not available.
    fn logits_row(&self, _row: usize, _out: &mut Vec<f32>) -> bool {
        false
    }
    /// The engine can copy one slot's whole KV state into another on its device.
    fn copies_slots(&self) -> bool {
        false
    }
    fn copy_slot(&mut self, _donor: usize, _slot: usize) -> Result<()> {
        Err(RuntimeError::Rejected(
            "slot copy is not supported by this engine".into(),
        ))
    }
    /// The engine can move one slot's whole KV state to the host and back.
    fn parks_slots(&self) -> bool {
        false
    }
    /// One slot's state as host bytes, in the form [`Self::unpark_slot`] takes.
    fn park_slot(&mut self, _slot: usize) -> Result<Vec<Vec<u8>>> {
        Err(RuntimeError::Rejected(
            "slot parking is not supported by this engine".into(),
        ))
    }
    fn unpark_slot(&mut self, _slot: usize, _state: &[Vec<u8>]) -> Result<()> {
        Err(RuntimeError::Rejected(
            "slot parking is not supported by this engine".into(),
        ))
    }
    /// [`CpuEngine::pack_rows`]: the widest packed launch, `None` = no packed prefill.
    fn pack_rows(&self) -> Option<u32> {
        None
    }
    /// A packed launch is a decode step plus lanes: `(big, n, small)` = one member of up to
    /// `big` rows and `n` more of up to `small` rows each, beside one-row members for any slots.
    /// Prompts are then never packed without decode rows. `None` = members share one row budget.
    fn pack_lanes(&self) -> Option<(u32, u32, u32)> {
        None
    }
    /// As [`Self::pack_lanes`], restricted to mix programs covering at least `ctx_need` rows.
    fn pack_lanes_for(&self, _ctx_need: usize) -> Option<(u32, u32, u32)> {
        self.pack_lanes()
    }
    /// [`CpuEngine::prefill_packed`].
    fn prefill_packed(&mut self, _members: &[PackMember<'_>]) -> Result<Vec<u32>> {
        Err(RuntimeError::Rejected(
            "packed prefill is not supported by this engine".into(),
        ))
    }
}

impl SlotEngine for CpuEngine {
    fn prefill_buckets(&self) -> Vec<(usize, u32)> {
        CpuEngine::prefill_buckets(self)
    }
    fn prefill_slot(&mut self, slot: usize, prompt: &[u32]) -> Result<u32> {
        CpuEngine::prefill_slot(self, slot, prompt)
    }
    fn prefill_slot_chunk(&mut self, slot: usize, prompt: &[u32], ch: Chunk) -> Result<()> {
        CpuEngine::prefill_slot_chunk(self, slot, prompt, ch)
    }
    fn last_token(&self) -> Result<u32> {
        CpuEngine::last_token(self)
    }
    fn decode_step_batched_at(
        &mut self,
        pos: &[u32],
        kvlen: &[u32],
        ids: &[u32],
        dp: usize,
    ) -> Result<Vec<u32>> {
        CpuEngine::decode_step_batched_at(self, pos, kvlen, ids, dp)
    }
    fn batch(&self) -> usize {
        CpuEngine::model(self).batch
    }
    fn decode_rungs(&self) -> Vec<u32> {
        CpuEngine::model(self).decode_rungs()
    }
    fn decode_prog_for(&self, rows: usize) -> (usize, u32) {
        let dp = CpuEngine::model(self).decode_prog_for(rows);
        (dp, CpuEngine::model(self).blob.progs[dp].t)
    }
    fn ring_slack(&self) -> u32 {
        model_ring_slack(CpuEngine::model(self))
    }
    fn host_model(&self) -> Option<&CpuModel> {
        Some(CpuEngine::model(self))
    }
    fn max_ctx(&self) -> usize {
        CpuEngine::max_ctx(self)
    }
    fn describe(&self) -> String {
        format!("cpu threads={} isa={:?}", self.threads, self.isa)
    }
    fn logits_row(&self, row: usize, out: &mut Vec<f32>) -> bool {
        CpuEngine::logits_row(self, row, out)
    }
    fn pack_rows(&self) -> Option<u32> {
        CpuEngine::pack_rows(self)
    }
    fn prefill_packed(&mut self, members: &[PackMember<'_>]) -> Result<Vec<u32>> {
        CpuEngine::prefill_packed(self, members)
    }
}

pub struct CpuServe {
    eng: Box<dyn SlotEngine>,
    stop_ids: Arc<Vec<u32>>,
    decode_rungs: Box<[u32]>,
    batch: usize,
    /// KV rows written per slot; the next token embeds at this position.
    pos: Vec<u32>,
    live: Vec<bool>,
    /// The token each slot embeds on its next step (the mux's last output).
    next_id: Vec<u32>,
    /// Staging for the batched step, reused across ticks.
    pos_stage: Vec<u32>,
    kvlen_stage: Vec<u32>,
    last_rung: u32,
    max_ctx: usize,
    /// Prompt rows already prefilled per slot (0 = no chunked prefill in flight).
    pf_pos: Vec<u32>,
    /// Compiled prefill buckets `(program, rows)`.
    buckets: Vec<(usize, u32)>,
    /// The logits row holding each slot's latest token (prefill: 0, decode: the slot).
    lp_row: Vec<usize>,
    /// Rows a released slot still holds (its last sequence's `pos`): a session resume keeps
    /// any prefix of them. Idle slots park on this row, the next one a resume rewrites.
    kept: Vec<u32>,
    /// Rows the current sequence resumed from (`cached_rows`).
    resumed: Vec<u32>,
    /// Leading rows of each slot that a prefill wrote (the rest a decode step did). Only these
    /// are reused: a prefill row is the same bits whatever chunk, pack or reused prefix wrote it,
    /// a decoded one is not, so a shared prefix stays bit-identical to a fresh prefill.
    pfilled: Vec<u32>,
    /// Highest row count written into each slot's sliding rings (across cold prefill, decode,
    /// slot copy, unpark, or resume). Tracks whether a ring still preserves `[prefix - window, prefix)`.
    ring_hi: Vec<u32>,
    /// Smallest sliding ring's `stride - window`: a resume may drop at most this many tail
    /// rows, or the suffix prefill would read ring entries the dropped rows overwrote.
    ring_slack: u32,
    /// Cross-slot prefix share (`PLOW_CPU_PREFIX_SHARE`): every per-slot KV tensor as
    /// `(handle, heads, ring rows, bytes per row)`, head-major `[slot][head][row]`. Empty = off.
    share_kv: Vec<(usize, u32, u32, usize)>,
    /// A donor whose rows reach this has wrapped a ring and no longer holds `[0, rows)`.
    share_rows: u32,
    /// Cross-slot prefix share through the engine's slot copy (no host model). The copy moves
    /// the rings as they are, so a donor qualifies while it has written fewer than `ring_slack`
    /// rows past the shared prefix.
    share_dev: bool,
    /// The tokens behind each slot's KV rows.
    hist: Vec<Vec<u32>>,
    /// Off-slot store (`PLOW_CPU_PARK_MIB` or `PLOW_HOST_KVCACHE_SIZE`, bytes; 0 = off): the
    /// state of slots whose retained session was evicted, LRU order. A fresh prompt finds its
    /// prefix here as it does in another slot, and the state is loaded back instead of prefilled.
    parked: Vec<Parked>,
    park_budget: usize,
    _host_tier: Option<crate::memory::vmm::HostTierGrant>,
    /// Slots whose rows belong to a session evicted while retained ([`SeqEngine::keep_displaced`]).
    displaced: Vec<bool>,
    /// Packed prefill (`PLOW_CPU_PACK_PREFILL`): the widest bucket `(program, rows)` a pack runs
    /// on, which a pack is offered against; `None` = off.
    pack: Option<(usize, u32)>,
    /// Prompt length a slot was prepared for packing with (0 = none). Until it holds rows of
    /// that prompt it is not a prefix-share donor: what it holds is its last sequence's.
    pend: Vec<u32>,
    /// `(slot, token)` per prompt the last packed prefill completed.
    packed_tokens: Vec<(usize, u32)>,
    /// Unified token batch (`PLOW_TOKEN_BATCH`, on a packed packet): decode feeds ride a packed
    /// prefill launch as one-row members, so the weights stream once per tick.
    token_batch: bool,
    /// [`SlotEngine::pack_lanes`].
    lanes: Option<(u32, u32, u32)>,
    /// Order each slot was prepared for packing in: the oldest waiting prompt keeps a share.
    pend_seq: Vec<u64>,
    next_seq: u64,
    prefill_turn: usize,
}

impl CpuServe {
    pub fn load(blob: &Path, checkpoint: &Path, opts: &CpuEngineOpts) -> Result<Self> {
        let eng = CpuEngine::load(blob, checkpoint, opts)?;
        Self::from_engine(Box::new(eng), checkpoint)
    }

    /// Wrap an already-loaded slot engine (CPU or Metal).
    pub fn from_engine(eng: Box<dyn SlotEngine>, checkpoint: &Path) -> Result<Self> {
        let mut ids = crate::asset::checkpoint::read_eos_ids(checkpoint);
        ids.extend(crate::asset::checkpoint::chat_stop_ids(checkpoint, &ids));
        let max_ctx = eng.max_ctx();
        let batch = eng.batch();
        let decode_rungs = eng.decode_rungs().into_boxed_slice();
        let buckets = eng.prefill_buckets();
        if buckets.is_empty() {
            return Err(RuntimeError::Device(
                "CPU serve blob has no prefill program".into(),
            ));
        }
        // No manifest: only an exact continuation resumes.
        let ring_slack = eng.ring_slack();
        let pack = eng
            .pack_rows()
            .filter(|_| crate::config::RuntimeConfig::get().cpu.pack_prefill && batch > 1)
            .and_then(|rows| {
                let bucket = buckets.iter().copied().find(|&(_, t)| t == rows);
                // A lane engine's launch is not a prefill bucket: only its row budget matters.
                bucket.or(eng.pack_lanes().map(|_| (buckets[0].0, rows)))
            });
        let (share_kv, share_rows) = match eng.host_model() {
            Some(model) if crate::config::RuntimeConfig::get().cpu.prefix_share && batch > 1 => {
                prefix_share_layout(model, batch)
            }
            _ => (Vec::new(), 0),
        };
        let lanes = eng.pack_lanes();
        let share_dev = eng.copies_slots()
            && crate::config::RuntimeConfig::get().cpu.prefix_share
            && batch > 1
            && ring_slack > 0;
        let rt = crate::config::RuntimeConfig::get();
        let (park_budget, host_tier) = if eng.parks_slots() {
            if rt.cpu.park_mib > 0 {
                let bytes = rt.cpu.park_mib.saturating_mul(1 << 20);
                let grant = crate::memory::vmm::host_tier_grant(bytes as u64);
                (grant.bytes() as usize, Some(grant))
            } else {
                let want = match rt.host_kvcache_bytes() {
                    Some(b) => b,
                    None => crate::memory::vmm::host_tier_auto().map_or(0, |(cap, _)| cap),
                };
                if want > 0 {
                    let grant = crate::memory::vmm::host_tier_grant(want);
                    (grant.bytes() as usize, Some(grant))
                } else {
                    (0, None)
                }
            }
        } else {
            (0, None)
        };
        tracing::info!(
            max_ctx,
            batch,
            prefix_share_tensors = share_kv.len(),
            prefix_share_slot_copy = share_dev,
            park_budget_mib = park_budget >> 20,
            packed_prefill = pack.is_some(),
            token_batch = pack.is_some(),
            rungs = ?decode_rungs,
            prefill_buckets = ?buckets,
            engine = %eng.describe(),
            stop_ids = ?ids,
            "slot serve engine ready"
        );
        Ok(CpuServe {
            eng,
            stop_ids: Arc::new(ids),
            decode_rungs,
            batch,
            pos: vec![0; batch],
            live: vec![false; batch],
            next_id: vec![0; batch],
            pos_stage: vec![0; batch],
            kvlen_stage: vec![1; batch],
            last_rung: 0,
            max_ctx,
            pf_pos: vec![0; batch],
            buckets,
            lp_row: (0..batch).collect(),
            kept: vec![0; batch],
            resumed: vec![0; batch],
            pfilled: vec![0; batch],
            ring_hi: vec![0; batch],
            ring_slack,
            share_kv,
            share_rows,
            share_dev,
            parked: Vec::new(),
            displaced: vec![false; batch],
            park_budget,
            _host_tier: host_tier,
            hist: vec![Vec::new(); batch],
            token_batch: pack.is_some(),
            lanes,
            pack,
            pend: vec![0; batch],
            packed_tokens: Vec::new(),
            pend_seq: vec![0; batch],
            next_seq: 0,
            prefill_turn: 0,
        })
    }

    pub fn max_ctx(&self) -> usize {
        self.max_ctx
    }

    pub fn decode_rungs(&self) -> &[u32] {
        &self.decode_rungs
    }

    /// The widths admission steers by: slot position costs nothing on an engine that compacts
    /// its rows, so only the capacity is left.
    pub fn admission_rungs(&self) -> &[u32] {
        let all = self.decode_rungs();
        if self.eng.compacts_rows() {
            &all[all.len().saturating_sub(1)..]
        } else {
            all
        }
    }

    /// Sequence slots the mux may admit concurrently (the blob's decode batch).
    pub fn batch(&self) -> usize {
        self.batch
    }

    pub fn engine(&self) -> &dyn SlotEngine {
        &*self.eng
    }

    fn check_slot(&self, slot: usize) -> Result<()> {
        if slot >= self.batch {
            return Err(RuntimeError::Rejected(format!(
                "slot {slot} past engine batch {}",
                self.batch
            )));
        }
        Ok(())
    }

    fn check_prompt(&self, slot: usize, prompt: &[u32]) -> Result<()> {
        self.check_slot(slot)?;
        if prompt.is_empty() {
            return Err(RuntimeError::Rejected("empty prompt".into()));
        }
        if prompt.len() >= self.max_ctx {
            return Err(RuntimeError::ContextLength(format!(
                "prompt is {} tokens, max_ctx is {}",
                prompt.len(),
                self.max_ctx
            )));
        }
        Ok(())
    }

    fn admit_prefilled(&mut self, slot: usize, prompt: &[u32], tok: u32) {
        self.pfilled[slot] = prompt.len() as u32;
        self.lp_row[slot] = 0;
        self.pf_pos[slot] = 0;
        self.pend[slot] = 0;
        self.displaced[slot] = false;
        self.pos[slot] = prompt.len() as u32;
        self.live[slot] = true;
        self.next_id[slot] = tok;
    }

    /// Whole-prompt prefill into `slot`; returns the first generated token.
    pub fn prefill(&mut self, slot: usize, prompt: &[u32]) -> Result<u32> {
        self.check_prompt(slot, prompt)?;
        let tok = self.eng.prefill_slot(slot, prompt)?;
        self.ring_hi[slot] = prompt.len() as u32;
        if self.tracks_hist() {
            self.hist[slot].clear();
            self.hist[slot].extend_from_slice(prompt);
        }
        self.admit_prefilled(slot, prompt, tok);
        Ok(tok)
    }

    /// One prefill chunk of at most `cap` rows into `slot`; `Ok(Some(tok))` once the prompt is
    /// covered. Between chunks the slot is NOT live: the batched step parks it on its frontier
    /// row (see `dispatch`), so a decode tick in between cannot touch a finished KV row.
    pub fn prefill_chunk(&mut self, slot: usize, prompt: &[u32], cap: u32) -> Result<Option<u32>> {
        self.prefill_chunk_with_ran(slot, prompt, cap)
            .map(|(tok, _)| tok)
    }

    fn prefill_chunk_with_ran(
        &mut self,
        slot: usize,
        prompt: &[u32],
        cap: u32,
    ) -> Result<(Option<u32>, Option<crate::sched::slo::Ran>)> {
        self.check_prompt(slot, prompt)?;
        let n = prompt.len() as u32;
        if self.pf_pos[slot] >= n && self.pf_pos[slot] != 0 {
            return Err(RuntimeError::Rejected(format!(
                "prefill frontier {} is past the {n}-token prompt",
                self.pf_pos[slot]
            )));
        }
        if self.tracks_hist() {
            // Between chunks too: prompts that arrived together on one prefix each started with
            // what the others held then, and catch up to whichever has since gone furthest.
            self.share_prefix(slot, prompt);
        }
        let c0 = self.pf_pos[slot];
        let ch = next_chunk(&self.buckets, n, c0, cap.max(1));
        let bucket_rows = self
            .buckets
            .iter()
            .find(|&&(p, _)| p == ch.prog)
            .map_or(ch.clen, |&(_, rows)| rows);
        if let Err(e) = self.eng.prefill_slot_chunk(slot, prompt, ch) {
            self.pf_pos[slot] = 0;
            self.kept[slot] = 0;
            self.pfilled[slot] = 0;
            self.ring_hi[slot] = 0;
            self.hist[slot].clear();
            return Err(e);
        }
        if self.tracks_hist() {
            self.hist[slot].clear();
            self.hist[slot].extend_from_slice(prompt);
        }
        self.pf_pos[slot] = c0 + ch.clen;
        self.ring_hi[slot] = if c0 == 0 {
            ch.clen
        } else {
            self.ring_hi[slot].max(c0 + ch.clen)
        };
        self.displaced[slot] = false;
        let ran = Some(crate::sched::slo::Ran {
            bucket: bucket_rows,
            c0,
            clen: ch.clen,
        });
        if self.pf_pos[slot] < n {
            return Ok((None, ran));
        }
        let tok = self.eng.last_token()?;
        self.admit_prefilled(slot, prompt, tok);
        Ok((Some(tok), ran))
    }

    /// Embed `id` at the slot's position and return the greedy next token
    /// (single-slot convenience; the mux uses [`SeqEngine::step_batch`]).
    pub fn step(&mut self, slot: usize, id: u32) -> Result<u32> {
        let out = SeqEngine::step_batch(self, &[(slot, id)])?;
        Ok(out[0].1)
    }

    /// One batched step advancing `feeds`' slots. Every live slot is stepped
    /// (its KV row at `pos` is rewritten identically if it is not fed), idle
    /// slots carry `(pos 0, kvlen 1)`, and the rung is the narrowest covering
    /// the highest live slot — exactly the AMD `dispatch_all` protocol.
    fn dispatch(&mut self, feeds: &[(usize, u32)]) -> Result<Vec<(usize, u32)>> {
        for &(s, id) in feeds {
            self.check_slot(s)?;
            if !self.live[s] {
                return Err(RuntimeError::Rejected(format!(
                    "step on slot {s} with no prefill"
                )));
            }
            if self.pos[s] as usize >= self.max_ctx {
                return Err(RuntimeError::Rejected(format!(
                    "slot {s} position {} past max_ctx {}",
                    self.pos[s], self.max_ctx
                )));
            }
            self.next_id[s] = id;
        }
        for s in 0..self.batch {
            // A slot mid-prefill is parked on its frontier row: the batched step's KV write
            // for a non-fed slot lands on `pos`, and the frontier row is exactly the one the
            // next chunk rewrites — rows `[0, pf_pos)` stay intact. Idle slots park the same way
            // on `kept`, so rows `[0, kept)` survive for a session resume. A parked slot's output
            // is discarded, so it attends over one row: a retained 16K session below the live
            // extent would otherwise stream its whole KV every step.
            let (p, k) = if self.live[s] {
                (self.pos[s], self.pos[s] + 1)
            } else if self.pf_pos[s] > 0 {
                (self.pf_pos[s], 1)
            } else {
                (self.kept[s], 1)
            };
            self.pos_stage[s] = p;
            self.kvlen_stage[s] = k;
        }
        let rows = crate::sched::rungs::occupied_extent(self.live.iter().copied()).max(1);
        let (dp, rung) = self.eng.decode_prog_for(rows);
        if rung != self.last_rung {
            tracing::info!(rung, occupied = rows, "cpu: decode ladder rung");
            self.last_rung = rung;
        }
        let out = self.eng.decode_step_batched_at(
            &self.pos_stage,
            &self.kvlen_stage,
            &self.next_id,
            dp,
        )?;
        for &(s, _) in feeds {
            if self.tracks_hist() {
                let h = &mut self.hist[s];
                h.truncate(self.pos[s] as usize);
                h.push(self.next_id[s]);
            }
            self.pos[s] += 1;
            self.ring_hi[s] = self.ring_hi[s].max(self.pos[s]);
            self.next_id[s] = out[s];
            self.lp_row[s] = s;
        }
        Ok(feeds.iter().map(|&(s, _)| (s, out[s])).collect())
    }

    /// Free a slot: the KV block is fixed and preallocated, so this only stops the slot being
    /// fed. Its rows stay for a session resume; any other next request rewrites what it reads.
    pub fn release(&mut self, slot: usize) {
        if slot < self.batch {
            if self.live[slot] {
                self.kept[slot] = self.pos[slot].min(self.max_ctx as u32 - 1);
                self.displaced[slot] = false;
            } else if self.pf_pos[slot] > 0 {
                // Only overwrite kept/pfilled when this sequence actually wrote rows into the slot;
                // a client cancelled before prefill ran leaves the prior slot state intact.
                self.pfilled[slot] = self.pf_pos[slot];
                self.kept[slot] = self.pf_pos[slot];
                self.displaced[slot] = false;
            } else {
                self.displaced[slot] = false;
            }
            self.live[slot] = false;
            self.pos[slot] = 0;
            self.pf_pos[slot] = 0;
            self.pend[slot] = 0;
            self.resumed[slot] = 0;
        }
    }

    fn shares(&self) -> bool {
        self.share_dev || !self.share_kv.is_empty()
    }

    fn tracks_hist(&self) -> bool {
        self.shares() || self.park_budget > 0
    }

    /// Before a fresh `prompt` overwrites rows `slot` still holds for another sequence, move
    /// the slot's state to the off-slot store. Rows the store already holds stay where they are.
    fn park_displaced(&mut self, slot: usize, prompt: &[u32]) {
        if self.park_budget == 0
            || self.live[slot]
            || self.pend[slot] != 0
            || !std::mem::take(&mut self.displaced[slot])
        {
            return;
        }
        let rows = self.intact_rows(slot);
        let kept = self.hist[slot][..rows]
            .iter()
            .zip(prompt)
            .take_while(|(a, b)| a == b)
            .count();
        let written = self.written_rows(slot);
        if !parks(rows, kept)
            || !copy_keeps_prefix(written, rows, self.ring_slack)
            || self
                .parked
                .iter()
                .any(|p| p.covers(&self.hist[slot][..rows]))
        {
            return;
        }
        let state = match self.eng.park_slot(slot) {
            Ok(state) => state,
            Err(e) => {
                tracing::warn!(slot, error = %e, "session park failed");
                return;
            }
        };
        let hist = self.hist[slot][..rows].to_vec();
        // what these rows extend is superseded
        self.parked.retain(|p| !hist.starts_with(&p.hist));
        self.parked.push(Parked {
            hist,
            written,
            state,
        });
        let mut held: usize = self.parked.iter().map(Parked::bytes).sum();
        let mut evicted = 0usize;
        while held > self.park_budget && !self.parked.is_empty() {
            held -= self.parked.remove(0).bytes();
            evicted += 1;
        }
        tracing::debug!(
            slot,
            rows,
            parked = self.parked.len(),
            held_mib = held >> 20,
            budget_mib = self.park_budget >> 20,
            evicted,
            "cpu: session parked"
        );
    }

    /// The parked state holding the longest prefix of `prompt` (at most `cap` rows), and that
    /// length.
    fn best_parked(&self, prompt: &[u32], cap: usize) -> Option<(usize, usize)> {
        self.parked
            .iter()
            .enumerate()
            .map(|(i, p)| {
                let n = p.hist.len().min(cap);
                let l = p.hist[..n]
                    .iter()
                    .zip(prompt)
                    .take_while(|(a, b)| a == b)
                    .count();
                (i, l)
            })
            .filter(|&(i, l)| copy_keeps_prefix(self.parked[i].written, l, self.ring_slack))
            .max_by_key(|&(_, l)| l)
    }

    /// Rows the slot's KV has been written to, by prefill, decode, copy, or unpark.
    fn written_rows(&self, slot: usize) -> u32 {
        self.ring_hi[slot]
    }

    /// Rows `[0, n)` of `slot` that hold its `hist`, that a prefill wrote, and that no ring has
    /// overwritten.
    fn intact_rows(&self, slot: usize) -> usize {
        let rows = if self.live[slot] {
            self.pos[slot].min(self.pfilled[slot])
        } else if self.pf_pos[slot] > 0 {
            self.pf_pos[slot]
        } else {
            self.kept[slot].min(self.pfilled[slot])
        };
        // The parked step also writes row `rows`, so it must stay inside every ring too.
        if !self.share_dev && self.park_budget == 0 && rows >= self.share_rows {
            return 0;
        }
        (rows as usize).min(self.hist[slot].len())
    }

    /// Move `slot`'s prefill to the longest prefix of `prompt` some slot's KV already holds: copy
    /// those rows (one memcpy per tensor and head) and prefill only the rest. A prefill under
    /// way moves only to another slot's longer prefix. The last prompt row is always prefilled,
    /// so the chunk still yields logits.
    fn share_prefix(&mut self, slot: usize, prompt: &[u32]) {
        let own = self.pf_pos[slot] as usize;
        let cap = prompt.len() - 1;
        let mut best = (0usize, slot);
        if self.shares() {
            for d in
                (0..self.batch).filter(|&d| d == slot || may_donate(self.pend[d], self.pf_pos[d]))
            {
                let n = self.intact_rows(d).min(cap);
                // a prefill under way gains only from a slot ahead of it
                if own > 0 && (d == slot || n < own + SHARE_MIN_ROWS) {
                    continue;
                }
                let l = self.hist[d][..n]
                    .iter()
                    .zip(prompt)
                    .take_while(|(a, b)| a == b)
                    .count();
                let l = if self.share_dev
                    && !copy_keeps_prefix(self.written_rows(d), l, self.ring_slack)
                {
                    0
                } else {
                    l
                };
                if l > best.0 || (l == best.0 && d == slot) {
                    best = (l, d);
                }
            }
        }
        let (rows, donor) = best;
        // A fresh prompt whose rows were parked: claim its parked entry BEFORE parking the
        // displaced slot so pushing the displaced slot cannot evict the returning entry when
        // the host tier is at budget, while still saving the displaced slot before overwriting it.
        if own == 0 {
            if let Some((i, l)) = self
                .best_parked(prompt, cap)
                .filter(|&(_, l)| l >= rows + PARK_MIN_ROWS)
            {
                let target = self.parked.remove(i);
                self.park_displaced(slot, prompt);
                match self.eng.unpark_slot(slot, &target.state) {
                    Ok(()) => {
                        let parked_written = target.written;
                        // Keep the parked entry (at LRU back) only when enough unconsumed tail
                        // rows remain (`>= PARK_MIN_ROWS`) to justify holding a host-tier slot;
                        // a small chat-template tail diff (e.g. 4 tokens) is superseded by the
                        // live on-device copy and must not evict another parked session.
                        if parks(target.hist.len(), l) {
                            self.parked.push(target);
                            let mut held: usize = self.parked.iter().map(Parked::bytes).sum();
                            while held > self.park_budget && !self.parked.is_empty() {
                                held -= self.parked.remove(0).bytes();
                            }
                        }
                        let held: usize = self.parked.iter().map(Parked::bytes).sum();
                        tracing::debug!(
                            slot,
                            rows = l,
                            parked = self.parked.len(),
                            held_mib = held >> 20,
                            "cpu: session unparked"
                        );
                        self.hist[slot].clear();
                        self.hist[slot].extend_from_slice(&prompt[..l]);
                        self.pf_pos[slot] = l as u32;
                        self.resumed[slot] = l as u32;
                        self.ring_hi[slot] = parked_written.max(l as u32);
                        return;
                    }
                    Err(e) => {
                        tracing::warn!(slot, error = %e, "session unpark failed");
                        self.parked.push(target);
                        let mut held: usize = self.parked.iter().map(Parked::bytes).sum();
                        while held > self.park_budget && !self.parked.is_empty() {
                            held -= self.parked.remove(0).bytes();
                        }
                    }
                }
            } else {
                self.park_displaced(slot, prompt);
            }
        }
        if !self.shares() || !takes_share(own, rows, donor == slot) {
            return;
        }
        if donor != slot && self.share_dev {
            if let Err(e) = self.eng.copy_slot(donor, slot) {
                tracing::warn!(slot, donor, error = %e, "prefix share: slot copy failed");
                return;
            }
            self.ring_hi[slot] = self.written_rows(donor).max(rows as u32);
        } else if donor != slot {
            // `share_kv` is non-empty only for a host model.
            let Some(model) = self.eng.host_model() else {
                return;
            };
            for &(h, heads, stride, row) in &self.share_kv {
                let base = model.tensor(h).as_ptr();
                let block = heads as usize * stride as usize * row;
                for head in 0..heads as usize {
                    let off = head * stride as usize * row;
                    // SAFETY: `prefix_share_layout` checked each tensor is `batch` blocks of
                    // `block` bytes; donor != slot keeps the ranges disjoint; no program runs.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            base.add(donor * block + off),
                            base.add(slot * block + off),
                            rows * row,
                        );
                    }
                }
            }
            self.ring_hi[slot] = rows as u32;
        }
        tracing::debug!(slot, donor, rows, own, "cpu: prefix share");
        if donor != slot {
            // the copied rows are this prompt's: the slot can donate them before its own chunk
            self.hist[slot].clear();
            self.hist[slot].extend_from_slice(&prompt[..rows]);
        }
        self.pf_pos[slot] = rows as u32;
        // rows this prompt did not prefill itself
        self.resumed[slot] = match own {
            0 => rows as u32,
            _ => self.resumed[slot] + (rows - own) as u32,
        };
    }

    /// Start `slot`'s next prefill over the rows its last sequence left: the first `rows`, at
    /// most those a prefill wrote. Returns the rows kept (0 = cold).
    pub fn resume_slot(&mut self, slot: usize, rows: usize) -> usize {
        let rows = rows.min(self.pfilled.get(slot).map_or(0, |&p| p as usize));
        let written = self
            .ring_hi
            .get(slot)
            .copied()
            .unwrap_or(0)
            .max(self.kept.get(slot).copied().unwrap_or(0));
        let ok = slot < self.batch
            && !self.live[slot]
            && self.pf_pos[slot] == 0
            && rows > 0
            && rows <= self.kept[slot] as usize
            && rows < self.max_ctx
            && copy_keeps_prefix(written, rows, self.ring_slack);
        if !ok {
            return 0;
        }
        self.pf_pos[slot] = rows as u32;
        self.resumed[slot] = rows as u32;
        self.ring_hi[slot] = written;
        rows
    }
}

/// The live-KV manifest's per-slot BF16 caches as `(handle, heads, rows, row bytes)` plus the
/// smallest ring, or nothing when a cache is not a plain head-major block a row copy can move.
/// Smallest sliding ring's `stride - window`; 0 without a manifest (only an exact continuation
/// resumes).
pub(crate) fn model_ring_slack(model: &CpuModel) -> u32 {
    model
        .blob
        .with_packet_view(plow_asset::live_kv::emit)
        .map_or(0, |m| {
            m.caches
                .iter()
                .filter(|c| c.window > 0)
                .map(|c| c.stride.saturating_sub(c.window))
                .min()
                .unwrap_or(u32::MAX)
        })
}

fn prefix_share_layout(model: &CpuModel, batch: usize) -> (Vec<(usize, u32, u32, usize)>, u32) {
    let Ok(m) = model.blob.with_packet_view(plow_asset::live_kv::emit) else {
        return (Vec::new(), 0);
    };
    let mut kv: Vec<(usize, u32, u32, usize)> = Vec::new();
    for c in &m.caches {
        let identity = c.mask == u32::MAX || (c.stride.is_power_of_two() && c.mask == c.stride - 1);
        if c.scales.is_some() || !identity {
            return (Vec::new(), 0);
        }
        let row = c.hd as usize * 2;
        for h in c.pair.map(usize::from) {
            if model.tensor(h).bytes != batch * c.heads as usize * c.stride as usize * row {
                return (Vec::new(), 0);
            }
            if !kv.iter().any(|e| e.0 == h) {
                kv.push((h, c.heads, c.stride, row));
            }
        }
    }
    let rows = m.caches.iter().map(|c| c.stride).min().unwrap_or(0);
    (kv, rows)
}

/// Rows of `slot`'s next token-batch chunk when `waiting` `(slot, rows left, prepared seq)`
/// share `cap` rows. Shortest remaining prompt first, each whole, so a burst still finishes its
/// prompts one launch at a time; the oldest prompt keeps at least `cap / 4` wherever it falls
/// in that order, so a long prompt is never starved. Chunk cuts are free: packed prefill is
/// chunking-invariant.
fn token_batch_share(waiting: &mut [(usize, u32, u64)], slot: usize, cap: u32) -> u32 {
    const GRAIN: u32 = 32;
    let Some(&(oldest, r_old, _)) = waiting.iter().min_by_key(|w| w.2) else {
        return 0;
    };
    let floor = r_old.min((cap / 4 / GRAIN * GRAIN).max(GRAIN)).min(cap);
    let mut left = cap - floor;
    waiting.sort_unstable_by_key(|w| (w.1, w.2));
    for &(s, r, _) in waiting.iter() {
        let take = if s == oldest {
            left += floor;
            r.min(left)
        } else if r <= left {
            r
        } else {
            left / GRAIN * GRAIN
        };
        left -= take;
        if s == slot {
            return take;
        }
    }
    0
}

impl SeqEngine for CpuServe {
    fn stop_ids(&self) -> &Arc<Vec<u32>> {
        &self.stop_ids
    }

    fn batch(&self) -> usize {
        self.batch
    }

    fn release(&mut self, slot: usize) {
        CpuServe::release(self, slot)
    }

    fn keep_displaced(&mut self, slot: usize) {
        if let Some(d) = self.displaced.get_mut(slot) {
            *d = true;
        }
    }

    fn prefill_turn(&self) -> usize {
        self.prefill_turn % self.batch.max(1)
    }

    fn advance_prefill_turn(&mut self, slot: usize) {
        self.prefill_turn = (slot + 1) % self.batch.max(1);
    }

    fn prefill_prog_t(&self, prog: usize) -> Option<u32> {
        self.buckets
            .iter()
            .find(|&&(p, _)| p == prog)
            .map(|&(_, t)| t)
    }

    fn step_backend(&self) -> crate::sched::step::Backend {
        crate::sched::step::Backend {
            packing: self.pack.is_some() && self.lanes.is_none(),
            ..Default::default()
        }
    }

    fn resume_before_pack(&self) -> bool {
        self.pack.is_some()
    }

    /// Seeds the slot's packing cursor (its prompt length) and its prefix share, so a fresh
    /// prompt is a pack candidate in the tick it arrives.
    fn prepare_packed_prefill_slot(
        &mut self,
        slot: usize,
        prompt: &[u32],
        _max_rows: u32,
    ) -> Result<()> {
        if self.pack.is_none() || self.live.get(slot) != Some(&false) {
            return Ok(());
        }
        if self.pend[slot] != 0 {
            // prepared in an earlier tick: catch up to a slot that has since gone further
            if self.tracks_hist() && self.pend[slot] as usize == prompt.len() {
                self.share_prefix(slot, prompt);
            }
            return Ok(());
        }
        self.check_prompt(slot, prompt)?;
        if self.tracks_hist() && self.pf_pos[slot] == 0 {
            self.share_prefix(slot, prompt);
        }
        self.pend[slot] = prompt.len() as u32;
        self.pend_seq[slot] = self.next_seq;
        self.next_seq += 1;
        Ok(())
    }

    /// The slot's whole remaining prompt, offered against the widest packed bucket when it fits
    /// one: then prefilling it alone would be a single chunk too, which the pack reproduces bit
    /// for bit. [`Self::advance_packed_prefill`] runs the narrowest bucket holding the pack.
    fn packable_prefill_span(&self, slot: usize, max_rows: u32) -> Option<PrefillSpan> {
        let (prog, widest) = self.pack.filter(|_| self.lanes.is_none())?;
        let (n, c0) = (*self.pend.get(slot)?, self.pf_pos[slot]);
        let rows = n.checked_sub(c0).filter(|&r| r > 0 && r <= widest)?;
        (!self.live[slot] && rows <= max_rows).then_some(PrefillSpan {
            row0: 0,
            n_rows: rows,
            slot: slot as u32,
            flags: 0,
            kv_row0: c0,
            kv_len: c0 + rows,
            state_slot: slot as u32,
            program: prog as u32,
        })
    }

    fn advance_packed_prefill(&mut self, members: &[(usize, &[u32])]) -> Result<()> {
        if self.pack.is_none() || self.lanes.is_some() {
            return Err(RuntimeError::Rejected("packed prefill is off".into()));
        }
        self.packed_tokens.clear();
        let mut pm = Vec::with_capacity(members.len());
        for &(slot, prompt) in members {
            self.check_prompt(slot, prompt)?;
            if self.live[slot] || self.pend[slot] as usize != prompt.len() {
                return Err(RuntimeError::Rejected(format!(
                    "packed prefill slot {slot} was not prepared for this prompt"
                )));
            }
            let c0 = self.pf_pos[slot] as usize;
            pm.push(PackMember {
                slot,
                c0: c0 as u32,
                rows: &prompt[c0..],
                sample: true,
            });
        }
        let toks = match self.eng.prefill_packed(&pm) {
            Ok(t) => t,
            Err(e) => {
                for &(slot, _) in members {
                    self.pf_pos[slot] = 0;
                    self.kept[slot] = 0;
                    self.pfilled[slot] = 0;
                    self.ring_hi[slot] = 0;
                    self.hist[slot].clear();
                }
                return Err(e);
            }
        };
        let mut toks = toks.into_iter().enumerate();
        for (mb, &(_, prompt)) in pm.iter().zip(members) {
            if self.tracks_hist() {
                self.hist[mb.slot].clear();
                self.hist[mb.slot].extend_from_slice(prompt);
            }
            let end = mb.c0 + mb.rows.len() as u32;
            self.pf_pos[mb.slot] = end;
            self.ring_hi[mb.slot] = if mb.c0 == 0 {
                end
            } else {
                self.ring_hi[mb.slot].max(end)
            };
            if mb.sample {
                let (row, tok) = toks.next().expect("one token per sampled member");
                self.admit_prefilled(mb.slot, prompt, tok);
                self.lp_row[mb.slot] = row;
                self.packed_tokens.push((mb.slot, tok));
            }
        }
        Ok(())
    }

    /// The widest packed bucket: `prefill_packed` runs the narrowest one holding the rows.
    fn token_batch_rows(
        &self,
        sample_rows: usize,
        decode_rows: usize,
        prefill_rows: usize,
    ) -> Option<u32> {
        let (_, widest) = self.pack.filter(|_| self.token_batch)?;
        if self.lanes.is_some() {
            // Lane-based mix programs carry decode feeds in dedicated `[slots]` rows; lane
            // capacity bounds `prefill_rows` only, narrowed to mix programs covering the live
            // decode context.
            let live_need = (0..self.batch)
                .filter(|&s| self.live[s])
                .map(|s| self.pos[s] as usize + 1)
                .chain(
                    (0..self.batch)
                        .filter(|&s| !self.live[s] && self.pend[s] > self.pf_pos[s])
                        .map(|s| self.pf_pos[s] as usize + 1),
                )
                .max()
                .unwrap_or(1);
            let (big, n, small) = self.eng.pack_lanes_for(live_need)?;
            let lane_cap = big.saturating_add(n.saturating_mul(small));
            if sample_rows > decode_rows + 1 + n as usize {
                return None;
            }
            return (sample_rows > 0
                && sample_rows <= self.batch
                && (decode_rows > 0 || prefill_rows > 0)
                && prefill_rows <= lane_cap as usize)
                .then_some(lane_cap);
        }
        let real = decode_rows.checked_add(prefill_rows)?;
        (sample_rows > 0 && sample_rows <= self.batch && real > 0 && real <= widest as usize)
            .then_some(widest)
    }

    fn token_batch_prefill_capacity(&self, rows: u32, decode_rows: usize) -> u32 {
        if self.lanes.is_some() {
            rows
        } else {
            rows.saturating_sub(decode_rows as u32)
        }
    }

    fn token_batch_min_members(&self) -> usize {
        if self.lanes.is_some() {
            1
        } else {
            2
        }
    }

    fn token_batch_prefill_rows(&self, slot: usize, prompt: &[u32], max_rows: u32) -> u32 {
        let Some((_, widest)) = self.pack.filter(|_| self.token_batch) else {
            return 0;
        };
        if slot >= self.batch || self.live[slot] || self.pend[slot] as usize != prompt.len() {
            return 0;
        }
        let mut waiting: Vec<(usize, u32, u64)> = (0..self.batch)
            .filter(|&s| !self.live[s] && self.pend[s] > self.pf_pos[s])
            .map(|s| (s, self.pend[s] - self.pf_pos[s], self.pend_seq[s]))
            .collect();
        let live = self.live.iter().filter(|&&l| l).count() as u32;
        if self.lanes.is_some() {
            // The launch carries the decode rows, so it pays only with some to carry. Pick lanes
            // from mix programs that cover the live decode positions and this slot's chunk end.
            if live == 0 {
                return 0;
            }
            let live_need = (0..self.batch)
                .filter(|&s| self.live[s])
                .map(|s| self.pos[s] as usize + 1)
                .chain(
                    (0..self.batch)
                        .filter(|&s| !self.live[s] && self.pend[s] > self.pf_pos[s])
                        .map(|s| self.pf_pos[s] as usize + 1),
                )
                .max()
                .unwrap_or(1);
            let left = self.pend[slot] - self.pf_pos[slot];
            let mine = (left, std::cmp::Reverse(self.pend_seq[slot]));
            let biggest = waiting
                .iter()
                .all(|w| (w.1, std::cmp::Reverse(w.2)) <= mine);
            let mut need = live_need.max(self.pf_pos[slot] as usize + 1);
            let mut take = 0u32;
            for _ in 0..2 {
                let Some((big, _, small)) = self.eng.pack_lanes_for(need) else {
                    return 0;
                };
                let lane = if biggest { big } else { small };
                take = left.min(lane).min(max_rows);
                let end_need = live_need.max(self.pf_pos[slot] as usize + take as usize);
                if end_need <= need {
                    break;
                }
                need = end_need;
            }
            return take;
        }
        token_batch_share(&mut waiting, slot, widest.saturating_sub(live)).min(max_rows)
    }

    fn token_batch_prefill_fits(&self, slot: usize, prefill_capacity: u32) -> bool {
        slot < self.batch
            && !self.live[slot]
            && self.pend[slot] > self.pf_pos[slot]
            && prefill_capacity > 0
    }

    /// One packed launch: each decode feed is a one-row member at its position, each prefill
    /// member a chunk at its frontier. Sampled `(slot, id)` pairs: feeds first, then the prompts
    /// that completed. Host state changes only after the launch succeeded, so a refusal leaves
    /// the tick to the ordinary path.
    fn token_batch_step(
        &mut self,
        _rows: u32,
        feeds: &[(usize, u32)],
        members: &[(usize, &[u32], u32)],
        output: &mut Vec<(u32, u32)>,
    ) -> Result<()> {
        if !self.token_batch {
            return Err(RuntimeError::Rejected("token batch is off".into()));
        }
        for &(s, _) in feeds {
            self.check_slot(s)?;
            if !self.live[s] || self.pos[s] as usize >= self.max_ctx {
                return Err(RuntimeError::Rejected(format!(
                    "token-batch feed slot {s} cannot step"
                )));
            }
        }
        for &(s, prompt, take) in members {
            self.check_prompt(s, prompt)?;
            if self.live[s]
                || self.pend[s] as usize != prompt.len()
                || take == 0
                || self.pf_pos[s] + take > prompt.len() as u32
            {
                return Err(RuntimeError::Rejected(format!(
                    "token-batch member slot {s} was not prepared for {take} rows"
                )));
            }
        }
        if self.lanes.is_some() {
            let ctx_need = feeds
                .iter()
                .map(|&(s, _)| self.pos[s] as usize + 1)
                .chain(
                    members
                        .iter()
                        .map(|&(s, _, take)| (self.pf_pos[s] + take) as usize),
                )
                .max()
                .unwrap_or(1);
            let Some((_, n, _)) = self.eng.pack_lanes_for(ctx_need) else {
                return Err(RuntimeError::Rejected(format!(
                    "no mix program covers context {ctx_need}"
                )));
            };
            if members.len() > 1 + n as usize {
                return Err(RuntimeError::Rejected(
                    "more prompts than the engine's launch has lanes".into(),
                ));
            }
        }
        let ids: Vec<u32> = feeds.iter().map(|f| f.1).collect();
        let mut pm = Vec::with_capacity(feeds.len() + members.len());
        for (&(slot, _), id) in feeds.iter().zip(&ids) {
            pm.push(PackMember {
                slot,
                c0: self.pos[slot],
                rows: std::slice::from_ref(id),
                sample: true,
            });
        }
        for &(slot, prompt, take) in members {
            let c0 = self.pf_pos[slot];
            pm.push(PackMember {
                slot,
                c0,
                rows: &prompt[c0 as usize..(c0 + take) as usize],
                sample: c0 + take == prompt.len() as u32,
            });
        }
        let toks = self.eng.prefill_packed(&pm)?;
        output.clear();
        let mut toks = toks.into_iter().enumerate();
        for &(s, id) in feeds {
            let (row, tok) = toks.next().expect("one token per feed");
            if self.tracks_hist() {
                let h = &mut self.hist[s];
                h.truncate(self.pos[s] as usize);
                h.push(id);
            }
            self.pos[s] += 1;
            self.ring_hi[s] = self.ring_hi[s].max(self.pos[s]);
            self.next_id[s] = tok;
            self.lp_row[s] = row;
            output.push((s as u32, tok));
        }
        for &(s, prompt, take) in members {
            let c0 = self.pf_pos[s];
            if self.tracks_hist() {
                self.hist[s].clear();
                self.hist[s].extend_from_slice(prompt);
            }
            let end = c0 + take;
            self.pf_pos[s] = end;
            self.ring_hi[s] = if c0 == 0 {
                end
            } else {
                self.ring_hi[s].max(end)
            };
            self.displaced[s] = false;
            if self.pf_pos[s] as usize == prompt.len() {
                let (row, tok) = toks.next().expect("one token per completed prompt");
                self.admit_prefilled(s, prompt, tok);
                self.lp_row[s] = row;
                output.push((s as u32, tok));
            }
        }
        Ok(())
    }

    /// `token_batch_step` points `lp_row` at each sampled row.
    fn token_batch_logprobs(&self) -> bool {
        true
    }

    fn take_packed_tokens(&mut self) -> Vec<(usize, u32)> {
        std::mem::take(&mut self.packed_tokens)
    }

    fn prefill_frontier(&self, slot: usize) -> Option<usize> {
        (slot < self.batch).then(|| self.pf_pos[slot] as usize)
    }

    fn resume_slot(&mut self, slot: usize, rows: usize) -> usize {
        CpuServe::resume_slot(self, slot, rows)
    }

    fn cached_rows(&self, slot: usize) -> usize {
        self.resumed.get(slot).map_or(0, |&r| r as usize)
    }

    /// `tick_max_bucket` is the mux's interleave budget (u32::MAX when no slot decodes, so a
    /// lone prompt still prefills in one tick). It is also u32::MAX with decoding slots unless
    /// `--pf-interleave` caps it, so by default a chunk is as wide as the widest bucket.
    fn prefill_chunked_at_most(
        &mut self,
        slot: usize,
        prompt: &[u32],
        tick_max_bucket: u32,
    ) -> Result<Option<u32>> {
        self.prefill_chunk(slot, prompt, tick_max_bucket)
    }

    fn prefill_chunk_rows(
        &mut self,
        slot: usize,
        prompt: &[u32],
        tick_max_bucket: u32,
        rows: u32,
    ) -> Result<(Option<u32>, Option<crate::sched::slo::Ran>)> {
        self.prefill_chunk_with_ran(slot, prompt, tick_max_bucket.min(rows.max(1)))
    }

    fn prefill_ladder(&self) -> Vec<(u32, bool)> {
        self.buckets
            .iter()
            .map(|&(_, rows)| (rows, false))
            .collect()
    }

    fn multistep_quantum(&self, _feeds: &[(usize, u32)], _requested: usize) -> Option<usize> {
        None
    }

    fn multi_step(
        &mut self,
        _feeds: &[(usize, u32)],
        _quantum: usize,
        _out: &mut Vec<u32>,
    ) -> Result<usize> {
        Err(RuntimeError::Rejected(
            "multi-step is not supported by the CPU engine".into(),
        ))
    }

    fn host_sampling(&self) -> bool {
        self.eng.host_sampling()
    }

    fn logits_row(&self, slot: usize, out: &mut Vec<f32>) -> bool {
        slot < self.batch && self.eng.logits_row(self.lp_row[slot], out)
    }

    fn step_batch(&mut self, feeds: &[(usize, u32)]) -> Result<Vec<(usize, u32)>> {
        if feeds.is_empty() {
            return Ok(Vec::new());
        }
        self.dispatch(feeds)
    }
}

/// Fewer rows than this are prefilled again sooner than moved to the host and back.
const PARK_MIN_ROWS: usize = 1024;

/// Whether a slot holding `rows` intact rows, `kept` of them by its next prompt, is parked first.
fn parks(rows: usize, kept: usize) -> bool {
    rows - kept >= PARK_MIN_ROWS
}

/// One slot's state on the host and the tokens behind its rows.
struct Parked {
    hist: Vec<u32>,
    /// Rows the slot had written when it was parked (its rings moved as they were).
    written: u32,
    state: Vec<Vec<u8>>,
}

impl Parked {
    fn bytes(&self) -> usize {
        self.state.iter().map(Vec::len).sum()
    }
    /// These rows are a prefix of the parked ones.
    fn covers(&self, hist: &[u32]) -> bool {
        self.hist.starts_with(hist)
    }
}

/// Whether another slot may donate a prefix: one not prepared for a new prompt (`pend` 0), or
/// one that already holds rows of the prompt it was prepared for.
fn may_donate(pend: u32, prefilled: u32) -> bool {
    pend == 0 || prefilled > 0
}

/// Whether a prefill holding `own` rows takes a shared prefix of `rows`: a fresh one any prefix
/// worth a copy, its own slot's included; one under way only another slot's, and only past the
/// rows it has.
fn takes_share(own: usize, rows: usize, from_itself: bool) -> bool {
    match own {
        0 => rows >= SHARE_MIN_ROWS,
        _ => !from_itself && rows >= own + SHARE_MIN_ROWS,
    }
}

/// Fewer shared rows than this are not worth a copy.
const SHARE_MIN_ROWS: usize = 32;

/// A slot copy moves the rings as they are: the rows the donor wrote past the prefix must not
/// have overwritten ring entries the suffix prefill reads.
fn copy_keeps_prefix(written: u32, prefix: usize, ring_slack: u32) -> bool {
    (written as usize).saturating_sub(prefix) < ring_slack as usize
}

#[cfg(test)]
mod tests {
    use super::{copy_keeps_prefix, may_donate, parks, takes_share, token_batch_share, Parked};

    #[test]
    fn a_slot_is_parked_when_its_next_prompt_drops_a_thousand_rows_or_more() {
        // a session's next turn keeps its rows; a short tail re-tokenized differently is prefilled
        assert!(!parks(9000, 9000) && !parks(9000, 8900));
        // another session on the same system prompt drops the conversation
        assert!(parks(9000, 5000) && parks(1024, 0));
        assert!(!parks(1023, 0));
    }

    #[test]
    fn parked_rows_cover_their_prefixes_and_count_their_bytes() {
        let p = Parked {
            hist: vec![1, 2, 3, 4],
            written: 6,
            state: vec![vec![0; 10], vec![0; 6]],
        };
        assert!(p.covers(&[1, 2, 3]) && p.covers(&[1, 2, 3, 4]));
        assert!(!p.covers(&[1, 2, 3, 4, 5]) && !p.covers(&[1, 9]));
        assert_eq!(p.bytes(), 16);
    }

    #[test]
    fn a_prepared_slot_donates_once_it_holds_rows_of_its_prompt() {
        assert!(may_donate(0, 0) && may_donate(0, 4096));
        assert!(!may_donate(6025, 0));
        assert!(may_donate(6025, 1024));
    }

    #[test]
    fn a_prefill_under_way_takes_only_another_slots_longer_prefix() {
        // fresh: any prefix worth a copy, the slot's own rows included
        assert!(takes_share(0, 5000, false) && takes_share(0, 5000, true));
        assert!(!takes_share(0, 31, false));
        // under way at 1024 rows: its own rows are no gain, nor is a donor barely ahead
        assert!(!takes_share(1024, 1024, true) && !takes_share(1024, 5000, true));
        assert!(!takes_share(1024, 1040, false));
        assert!(takes_share(1024, 2048, false));
    }

    #[test]
    fn slot_copy_donor_must_not_have_wrapped_past_the_prefix() {
        assert!(copy_keeps_prefix(10_500, 10_400, 1024));
        assert!(copy_keeps_prefix(4000, 4000, 1024));
        assert!(!copy_keeps_prefix(6000, 4000, 1024));
        assert!(!copy_keeps_prefix(5024, 4000, 1024));
    }

    fn shares(waiting: &[(usize, u32, u64)], cap: u32) -> Vec<u32> {
        waiting
            .iter()
            .map(|w| token_batch_share(&mut waiting.to_vec(), w.0, cap))
            .collect()
    }

    #[test]
    fn short_prompts_pass_a_long_one_that_keeps_its_floor() {
        // A 15K prompt (oldest) and two short ones on a 1024-row bucket with 32 live decodes.
        let s = shares(&[(0, 15_000, 0), (1, 300, 1), (2, 400, 2)], 992);
        assert_eq!(
            s,
            vec![292, 300, 400],
            "the long prompt takes what the short ones leave"
        );
    }

    #[test]
    fn a_burst_finishes_whole_prompts_oldest_first() {
        let w: Vec<_> = (0..8).map(|i| (i, 200, i as u64)).collect();
        assert_eq!(shares(&w, 1024), vec![200, 200, 200, 200, 200, 0, 0, 0]);
    }

    #[test]
    fn the_oldest_is_never_starved_by_short_traffic() {
        let mut w = vec![(0, 15_000, 0)];
        w.extend((1..20).map(|i| (i, 100, i as u64)));
        let s = shares(&w, 1024);
        assert!(s[0] >= 256);
        assert_eq!(s.iter().sum::<u32>(), 1024);
    }

    #[test]
    fn an_oldest_prompt_that_is_also_shortest_goes_first() {
        // E4B 16K: an 11,985-token prompt and a 15,803-token one a second later.
        assert_eq!(
            shares(&[(0, 11_985, 0), (1, 15_803, 1)], 2016),
            vec![2016, 0]
        );
    }

    #[test]
    fn a_lone_prompt_takes_the_bucket() {
        assert_eq!(shares(&[(3, 5000, 7)], 1000), vec![1000]);
        assert_eq!(shares(&[(3, 50, 7)], 1000), vec![50]);
    }

    struct FakeLaneEngine {
        slots: usize,
        max_ctx: usize,
        ring_slack: u32,
        lanes: Option<(u32, u32, u32)>,
        parked_calls: usize,
        unpark_calls: usize,
        copy_calls: usize,
    }

    impl super::SlotEngine for FakeLaneEngine {
        fn prefill_buckets(&self) -> Vec<(usize, u32)> {
            vec![(0, 128), (1, 512)]
        }
        fn prefill_slot(&mut self, _slot: usize, _prompt: &[u32]) -> super::Result<u32> {
            Ok(42)
        }
        fn prefill_slot_chunk(
            &mut self,
            _slot: usize,
            _prompt: &[u32],
            _ch: crate::exec::cpu::engine::Chunk,
        ) -> super::Result<()> {
            Ok(())
        }
        fn last_token(&self) -> super::Result<u32> {
            Ok(42)
        }
        fn decode_step_batched_at(
            &mut self,
            _pos: &[u32],
            _kvlen: &[u32],
            _ids: &[u32],
            _dp: usize,
        ) -> super::Result<Vec<u32>> {
            Ok(vec![7; self.slots])
        }
        fn batch(&self) -> usize {
            self.slots
        }
        fn decode_rungs(&self) -> Vec<u32> {
            vec![1, 2, self.slots as u32]
        }
        fn decode_prog_for(&self, rows: usize) -> (usize, u32) {
            (0, rows.max(1) as u32)
        }
        fn ring_slack(&self) -> u32 {
            self.ring_slack
        }
        fn max_ctx(&self) -> usize {
            self.max_ctx
        }
        fn describe(&self) -> String {
            "fake".into()
        }
        fn compacts_rows(&self) -> bool {
            true
        }
        fn copies_slots(&self) -> bool {
            true
        }
        fn copy_slot(&mut self, _donor: usize, _slot: usize) -> super::Result<()> {
            self.copy_calls += 1;
            Ok(())
        }
        fn parks_slots(&self) -> bool {
            true
        }
        fn park_slot(&mut self, _slot: usize) -> super::Result<Vec<Vec<u8>>> {
            self.parked_calls += 1;
            Ok(vec![vec![1u8; 64]])
        }
        fn unpark_slot(&mut self, _slot: usize, _state: &[Vec<u8>]) -> super::Result<()> {
            self.unpark_calls += 1;
            Ok(())
        }
        fn pack_rows(&self) -> Option<u32> {
            self.lanes.map(|(big, n, small)| big + n * small)
        }
        fn pack_lanes(&self) -> Option<(u32, u32, u32)> {
            self.lanes
        }
    }

    fn fake_serve(
        lanes: Option<(u32, u32, u32)>,
        ring_slack: u32,
        park_budget: usize,
    ) -> super::CpuServe {
        let eng = FakeLaneEngine {
            slots: 4,
            max_ctx: 8192,
            ring_slack,
            lanes,
            parked_calls: 0,
            unpark_calls: 0,
            copy_calls: 0,
        };
        let mut s =
            super::CpuServe::from_engine(Box::new(eng), std::path::Path::new("/nonexistent"))
                .unwrap();
        s.park_budget = park_budget;
        s
    }

    #[test]
    fn lane_token_batch_allows_full_widest_chunk_alongside_decode_feeds() {
        let s = fake_serve(Some((512, 0, 0)), 1024, 0);
        // Single-lane mix-512 with 1 decoding slot must still admit a full 512-row prefill chunk.
        assert_eq!(super::SeqEngine::token_batch_rows(&s, 2, 1, 512), Some(512));
        assert_eq!(
            super::SeqEngine::token_batch_prefill_capacity(&s, 512, 1),
            512
        );
        // Exceeding lane count (2 prefill members on a 1-lane mix) is still rejected.
        assert_eq!(super::SeqEngine::token_batch_rows(&s, 3, 1, 512), None);
    }

    #[test]
    fn chained_copy_tracks_donor_ring_high_water_mark() {
        let mut s = fake_serve(None, 1024, 0);
        let p0: Vec<u32> = (0..3000).collect();
        s.prefill(0, &p0).unwrap();
        // Decode 100 tokens on slot 0 so ring_hi[0] == 3100.
        for _ in 0..100 {
            s.step(0, 9).unwrap();
        }
        assert_eq!(s.written_rows(0), 3100);
        // Slot 1 shares 2500 rows from slot 0 (3100 - 2500 = 600 < 1024: legal copy).
        let mut p1 = p0[..2500].to_vec();
        p1.extend(std::iter::repeat_n(99999, 200));
        s.share_prefix(1, &p1);
        assert_eq!(s.pf_pos[1], 2500);
        // Slot 1 copied slot 0's rings verbatim, so its ring high-water mark stays 3100, NOT 2500.
        assert_eq!(s.written_rows(1), 3100);
        // Slot 2 sharing only 2000 rows from slot 1 must be refused (3100 - 2000 = 1100 >= 1024).
        s.release(0);
        s.kept[0] = 0;
        s.pfilled[0] = 0;
        s.hist[0].clear();
        let mut p2 = p0[..2000].to_vec();
        p2.extend(std::iter::repeat_n(88888, 200));
        s.share_prefix(2, &p2);
        assert_eq!(s.pf_pos[2], 0);
    }

    #[test]
    fn cancel_before_prefill_preserves_retained_slot_and_clears_displaced() {
        let mut s = fake_serve(None, 1024, 1 << 20);
        let p0: Vec<u32> = (0..2000).collect();
        s.prefill(0, &p0).unwrap();
        s.release(0);
        assert_eq!((s.kept[0], s.pfilled[0]), (2000, 2000));
        // Displaced for a new request that cancels before prefill runs.
        super::SeqEngine::keep_displaced(&mut s, 0);
        assert!(s.displaced[0]);
        s.release(0);
        assert_eq!((s.kept[0], s.pfilled[0]), (2000, 2000));
        assert!(!s.displaced[0]);
    }

    #[test]
    fn unpark_keeps_long_entry_when_short_prompt_matches_prefix() {
        let mut s = fake_serve(None, 2048, 1 << 20);
        let long: Vec<u32> = (0..4000).collect();
        s.parked.push(Parked {
            hist: long.clone(),
            written: 4000,
            state: vec![vec![1u8; 64]],
        });
        // A shorter prompt matching only the first 2500 tokens (1500 >= PARK_MIN_ROWS tail rows
        // remain) unparks without deleting the full 4000-token parked entry.
        let mut short = long[..2500].to_vec();
        short.push(77777);
        s.share_prefix(0, &short);
        assert_eq!(s.pf_pos[0], 2500);
        assert_eq!(s.parked.len(), 1);
        assert_eq!(s.written_rows(0), 4000);
        // A continuation matching 3996 of 4000 tokens (4-token chat-template tail < PARK_MIN_ROWS)
        // supersedes the parked entry so it does not occupy a duplicate host-tier slot.
        let mut cont = long[..3996].to_vec();
        cont.extend_from_slice(&[88888, 88889]);
        s.share_prefix(1, &cont);
        assert_eq!(s.pf_pos[1], 3996);
        assert_eq!(s.parked.len(), 0);
    }

    #[test]
    fn returning_parked_session_is_not_self_evicted_when_host_tier_is_full() {
        // Budget holds exactly 2 parked slots (64 bytes each = 128 bytes).
        let mut s = fake_serve(None, 1024, 128);
        let sess_a: Vec<u32> = (10_000..11_500).collect();
        let sess_b: Vec<u32> = (20_000..21_500).collect();
        let sess_c: Vec<u32> = (30_000..31_500).collect();
        s.parked.push(Parked {
            hist: sess_a.clone(),
            written: sess_a.len() as u32,
            state: vec![vec![1u8; 64]],
        });
        s.parked.push(Parked {
            hist: sess_b.clone(),
            written: sess_b.len() as u32,
            state: vec![vec![2u8; 64]],
        });
        // Slot 0 holds sess_c and is displaced when sess_a returns with a continuation.
        s.prefill(0, &sess_c).unwrap();
        s.release(0);
        super::SeqEngine::keep_displaced(&mut s, 0);
        let mut sess_a_turn2 = sess_a.clone();
        sess_a_turn2.extend_from_slice(&[99, 100]);
        s.share_prefix(0, &sess_a_turn2);
        // sess_a must unpark (not be evicted by parking sess_c), and sess_c takes sess_a's place.
        assert_eq!(s.pf_pos[0], sess_a.len() as u32);
        assert_eq!(s.resumed[0], sess_a.len() as u32);
        assert_eq!(s.parked.len(), 2);
        assert!(s.parked.iter().any(|p| p.hist == sess_b));
        assert!(s.parked.iter().any(|p| p.hist == sess_c));
    }

    #[test]
    fn context_sensitive_mix_lanes_narrow_at_long_context() {
        struct MixTierEngine;
        impl super::SlotEngine for MixTierEngine {
            fn prefill_buckets(&self) -> Vec<(usize, u32)> {
                vec![(0, 128), (1, 512)]
            }
            fn prefill_slot(&mut self, _: usize, _: &[u32]) -> super::Result<u32> {
                Ok(1)
            }
            fn prefill_slot_chunk(
                &mut self,
                _: usize,
                _: &[u32],
                _: crate::exec::cpu::engine::Chunk,
            ) -> super::Result<()> {
                Ok(())
            }
            fn last_token(&self) -> super::Result<u32> {
                Ok(1)
            }
            fn decode_step_batched_at(
                &mut self,
                _: &[u32],
                _: &[u32],
                _: &[u32],
                _: usize,
            ) -> super::Result<Vec<u32>> {
                Ok(vec![1; 4])
            }
            fn batch(&self) -> usize {
                4
            }
            fn decode_rungs(&self) -> Vec<u32> {
                vec![1, 4]
            }
            fn decode_prog_for(&self, rows: usize) -> (usize, u32) {
                (0, rows.max(1) as u32)
            }
            fn ring_slack(&self) -> u32 {
                1024
            }
            fn max_ctx(&self) -> usize {
                8192
            }
            fn describe(&self) -> String {
                "mix-tier".into()
            }
            fn host_sampling(&self) -> bool {
                true
            }
            fn pack_rows(&self) -> Option<u32> {
                Some(640)
            }
            fn pack_lanes(&self) -> Option<(u32, u32, u32)> {
                Some((128, 0, 0))
            }
            fn pack_lanes_for(&self, ctx_need: usize) -> Option<(u32, u32, u32)> {
                if ctx_need <= 2048 {
                    Some((512, 1, 128))
                } else if ctx_need <= 4096 {
                    Some((128, 0, 0))
                } else {
                    None
                }
            }
        }
        let mut s = super::CpuServe::from_engine(
            Box::new(MixTierEngine),
            std::path::Path::new("/nonexistent"),
        )
        .unwrap();
        assert!(super::SeqEngine::host_sampling(&s));
        // Live slot 0 at short context (<= 2048): 512.128 lanes active.
        s.live[0] = true;
        s.pos[0] = 500;
        let prompt = vec![7u32; 600];
        super::SeqEngine::prepare_packed_prefill_slot(&mut s, 1, &prompt, 640).unwrap();
        assert_eq!(
            super::SeqEngine::token_batch_prefill_rows(&s, 1, &prompt, 640),
            512
        );
        assert_eq!(super::SeqEngine::token_batch_rows(&s, 3, 1, 640), Some(640));
        // Live slot 0 crosses 2048: narrows to single 128-row lane.
        s.pos[0] = 3000;
        assert_eq!(
            super::SeqEngine::token_batch_prefill_rows(&s, 1, &prompt, 640),
            128
        );
        assert_eq!(super::SeqEngine::token_batch_rows(&s, 3, 1, 256), None);
        // Live slot 0 crosses 4096: no mix covers it -> returns 0 / None cleanly.
        s.pos[0] = 5000;
        assert_eq!(
            super::SeqEngine::token_batch_prefill_rows(&s, 1, &prompt, 640),
            0
        );
        assert_eq!(super::SeqEngine::token_batch_rows(&s, 2, 1, 128), None);
        // Prefill ladder and chunk-rows SLO hook expose the bucket ladder and Ran metadata.
        assert_eq!(
            super::SeqEngine::prefill_ladder(&s),
            vec![(128, false), (512, false)]
        );
        let (tok, ran) =
            super::SeqEngine::prefill_chunk_rows(&mut s, 2, &prompt, 512, 128).unwrap();
        assert_eq!(tok, None);
        assert_eq!(
            ran,
            Some(crate::sched::slo::Ran {
                bucket: 128,
                c0: 0,
                clen: 128
            })
        );
    }
}
