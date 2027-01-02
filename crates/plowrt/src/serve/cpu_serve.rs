//! The CPU engine behind a served slug: `batch` sequence slots, prefill into a
//! slot (whole prompt), one batched greedy decode step per tick —
//! the same shape as the single-GPU AMD engine, so it rides the mux's
//! [`SeqEngine`] tick unchanged. Slot `i` of the mux IS engine slot `i`.

use std::collections::VecDeque;
use std::path::Path;
use std::sync::Arc;

use packet::dev::PrefillSpan;

use super::engine::{Ahead, SeqEngine};
use super::prefix_store::{PrefixStore, StoreCounts, StoreProbe};
use crate::exec::cpu::engine::{next_chunk, Chunk, CpuEngine, CpuEngineOpts, CpuModel, PackMember};
use crate::text::sample::{Draw, SamplingLimit};
use crate::{Result, RuntimeError};

/// What a slot does in a queued decode step.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SlotStep {
    /// Feed `id` at `pos` and sample with `draw`. No `id`: the token of the slot's step before, which
    /// may still be running.
    Feed {
        pos: u32,
        id: Option<u32>,
        draw: Draw,
    },
    /// Not stepped. The run may still write row `pos` of the slot's KV, the next one a sequence
    /// that continues there rewrites.
    Park { pos: u32 },
}

/// The slot-engine surface this serve engine drives: single-sequence prefill rebased onto a slot,
/// one batched decode step on the narrowest rung. The CPU worker-pool and Metal engines load through
/// [`CpuModel`]; the Trainium engine keeps its state on the device. One serve engine and one mux
/// tick body cover them.
/// What came of a queued prompt.
#[derive(Debug, PartialEq)]
pub enum First {
    Token(u32),
    /// Blocks of it were computed wrongly, for want of room in the runs they shared. The prompt has to start over.
    Dropped(Dropped),
    /// Its values became NaN. In a prefill that spreads to every prompt of a run, so another one of them may
    /// have caused it.
    NotFinite,
}

/// How a prompt starts over on an engine without [`SlotEngine::has_room`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Dropped {
    /// The blocks that take a run of their own.
    pub lone: Vec<u32>,
    /// What it had in widest launches that dropped some of it: blocks for launches of at most
    /// [`SlotEngine::narrower_blocks`].
    pub narrow: Vec<u32>,
}

/// In place of a token: the model's values for the row became NaN. That does not reach the other rows of a
/// step.
pub const NOT_FINITE: u32 = u32::MAX;

/// So many requests that end in NaN, with none between that does not, are the engine's fault.
const ENGINE_FAULT: u32 = 8;

pub trait SlotEngine: Send {
    fn prefill_buckets(&self) -> Vec<(usize, u32)>;
    /// The rows of a prompt that a prefill takes together: a chunk starts at a multiple of it, ends at one
    /// or with the prompt, and a part of a block costs a whole one. `None`: rows are independent.
    fn prefill_block(&self) -> Option<u32> {
        None
    }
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
    /// Steps that may be queued while the host waits for an earlier one. 0: no
    /// [`Self::submit_step`], every step is a [`Self::decode_step_batched_at`].
    fn lookahead(&self) -> usize {
        0
    }
    /// Queue a decode step of every slot, at most `lookahead() + 1` before the oldest is complete.
    fn submit_step(&mut self, _slots: &[SlotStep]) -> Result<()> {
        Err(RuntimeError::Rejected(
            "queued steps are not supported by this engine".into(),
        ))
    }
    /// Wait for the oldest queued step. `out`: a token per slot or [`NOT_FINITE`], arbitrary for a parked one.
    fn complete_step(&mut self, _out: &mut [u32]) -> Result<()> {
        Err(RuntimeError::Rejected(
            "queued steps are not supported by this engine".into(),
        ))
    }
    /// Sequence slots.
    fn batch(&self) -> usize;
    /// Decode rung widths, ascending.
    fn decode_rungs(&self) -> Vec<u32>;
    /// Each step runs on the narrowest rung for its live rows, in whatever slots they are. Then the rung
    /// says nothing about how many slots to fill.
    fn picks_rung(&self) -> bool {
        false
    }
    /// `(program, rung width)` of the narrowest decode program covering `rows` slots.
    fn decode_prog_for(&self, rows: usize) -> (usize, u32);
    /// Smallest sliding ring's `stride - window` (see [`CpuServe::ring_slack`]).
    fn ring_slack(&self) -> u32;
    /// The host-memory model, for engines whose slot state the host can copy.
    fn host_model(&self) -> Option<&CpuModel> {
        None
    }
    fn max_ctx(&self) -> usize;
    /// One line for the ready log (unit, threads, tier).
    fn describe(&self) -> String;
    /// What its sampler cannot do, if requests beyond that are refused. Otherwise they get the argmax.
    fn sampling_limit(&self) -> Option<SamplingLimit> {
        None
    }
    /// The draw for the first token of the prompt that `slot` prefills next.
    fn first_draw(&mut self, _slot: usize, _draw: Draw) {}
    /// With a [`Self::lookahead`] a prefill is only queued too, and its tokens are left out of
    /// what it returns. This waits for them: the first token of each prompt that ended since the last
    /// call. A step queued before it may feed them already, as the token of the step before.
    fn first_tokens(&mut self) -> Result<Vec<(usize, First)>> {
        Ok(Vec::new())
    }
    /// A prefill has stages that are not queued yet. They go between the steps, one part with each
    /// [`Self::go_on`].
    fn under_way(&self) -> bool {
        false
    }
    /// It works on `slot`, which may not be stepped before its end, and has no first token until then.
    fn holds(&self, _slot: usize) -> bool {
        false
    }
    fn go_on(&mut self) -> Result<()> {
        Ok(())
    }
    /// The blocks of the widest run that may pass such a prefill. 0: the engine does not split any.
    fn passing_blocks(&self) -> u32 {
        0
    }
    /// See [`SeqEngine::stepped_rows`].
    fn stepped_rows(&self) -> Option<usize> {
        None
    }
    /// Count its prefill runs in `buckets`, if it picks their width itself.
    fn observe_buckets(&mut self, _buckets: &Arc<crate::obs::bucket::BucketDemand>) {}
    /// Steps since the last call that needed more than their program has, and ran again.
    fn take_reruns(&mut self) -> u64 {
        0
    }
    /// Its widest launches since the last call that dropped rows.
    fn take_refused(&mut self) -> u64 {
        0
    }
    /// How many copies of a slot's caches it can keep beside them.
    fn places(&self) -> usize {
        0
    }
    /// Queue a copy of `slot` into `place`. It has the whole blocks of the prefills queued so far.
    fn save(&mut self, _slot: usize, _place: usize) -> Result<()> {
        Err(RuntimeError::Rejected("no place for a copy".into()))
    }
    /// Queue the way back. `slot` then holds `rows` of a new prompt, as if a prefill had just put them
    /// there.
    fn restore(&mut self, _place: usize, _slot: usize, _rows: u32) -> Result<()> {
        Err(RuntimeError::Rejected("no copy to restore".into()))
    }
    /// Queue that `slot` holds nothing, behind every step that still writes it. NaN in it would reach a next
    /// prompt's steps. An engine that reports [`NOT_FINITE`] can do this.
    fn clean(&mut self, _slot: usize) -> Result<()> {
        Ok(())
    }
    /// Row `row` of the last program's softcapped logits as f32; `false` = not available.
    fn logits_row(&self, _row: usize, _out: &mut Vec<f32>) -> bool {
        false
    }
    /// [`CpuEngine::pack_rows`]: the widest packed launch, `None` = no packed prefill.
    fn pack_rows(&self) -> Option<u32> {
        None
    }
    /// The blocks that the next packed launch holds if `waiting` of them could go: it picks its width.
    fn run_blocks(&self, _waiting: u32) -> u32 {
        u32::MAX
    }
    /// Its widest launch never gives [`First::Dropped`], and a prompt that starts over goes there.
    fn has_room(&self) -> bool {
        false
    }
    /// The blocks of its next narrower launch.
    fn narrower_blocks(&self) -> u32 {
        u32::MAX
    }
    /// Which of `members` dropped rows in earlier launches, as far as the next one waits for those anyway. They
    /// start over at once or go on, and [`First::Dropped`] has it again.
    fn dropped_before(&mut self, _members: &[PackMember<'_>]) -> Result<Vec<(usize, Dropped)>> {
        Ok(Vec::new())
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
    /// Smallest sliding ring's `stride - window`: a resume may drop at most this many tail
    /// rows, or the suffix prefill would read ring entries the dropped rows overwrote.
    ring_slack: u32,
    /// Cross-slot prefix share (`PLOW_CPU_PREFIX_SHARE`): every per-slot KV tensor as
    /// `(handle, heads, ring rows, bytes per row)`, head-major `[slot][head][row]`. Empty = off.
    share_kv: Vec<(usize, u32, u32, usize)>,
    /// A donor whose rows reach this has wrapped a ring and no longer holds `[0, rows)`.
    share_rows: u32,
    /// The tokens behind each slot's KV rows.
    hist: Vec<Vec<u32>>,
    /// Packed prefill (`PLOW_CPU_PACK_PREFILL`): the widest bucket `(program, rows)` a pack runs
    /// on, which a pack is offered against; `None` = off.
    pack: Option<(usize, u32)>,
    /// [`SlotEngine::prefill_block`]: a packed launch may then also carry a part of a prompt.
    block: Option<u32>,
    /// Prompt length a slot was prepared for packing with (0 = none). Its rows are not yet the
    /// prompt's, so it is never a prefix-share donor.
    pend: Vec<u32>,
    /// `(slot, token)` per prompt the last packed prefill completed.
    packed_tokens: Vec<(usize, u32)>,
    /// Unified token batch (`PLOW_TOKEN_BATCH`, on a packed packet): decode feeds ride a packed
    /// prefill launch as one-row members, so the weights stream once per tick.
    token_batch: bool,
    /// Order each slot was prepared for packing in: the oldest waiting prompt keeps a share.
    pend_seq: Vec<u64>,
    next_seq: u64,
    prefill_turn: usize,
    /// Steps the engine has queued ([`SlotEngine::submit_step`]), oldest first: what each fed.
    queued: VecDeque<Box<[Option<Fed>]>>,
    /// The slots whose prompts are in, but not yet read: [`SlotEngine::first_tokens`].
    unread: Vec<usize>,
    /// Prompts, with their tokens, whose last run is under way.
    ending: Vec<(usize, u32)>,
    /// The last run or part of one was for short prompts only: [`Self::short`].
    short_last: bool,
    /// For the token after a prompt's first, by slot.
    second_draw: Vec<Draw>,
    /// By slot, [`Dropped::narrow`] and [`Dropped::lone`] of its prompt. Lone blocks may not share a run, unless the
    /// engine has room for any.
    narrow: Vec<Vec<u32>>,
    lone: Vec<Vec<u32>>,
    has_room: bool,
    store: Option<PrefixStore>,
    /// Counts each slot's sequences, so a queued step's token cannot reach the slot's next one.
    sequence: Vec<u64>,
    /// Slots with NaN in their caches, or whose last prompt left before anybody knew.
    dirty: Vec<bool>,
    /// The sequence that each slot's caches were last replaced for. What earlier ones left is gone.
    replaced: Vec<u64>,
    /// Slots where a step of the sequence before left NaN, found when the next prompt had begun.
    spoiled: Vec<bool>,
    /// Slots whose prompt shares no run with another: [`First::NotFinite`].
    alone: Vec<bool>,
    /// Slots whose request a step ended: [`SeqEngine::take_lost`].
    lost: Vec<usize>,
    lost_in_a_row: u32,
}

/// A slot's sequence and the position a queued step feeds it at.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Fed {
    sequence: u64,
    pos: u32,
}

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
        // A Trainium packet may be decode-only, which refuses each prompt instead.
        if buckets.is_empty() && eng.host_model().is_some() {
            return Err(RuntimeError::Device(
                "CPU serve blob has no prefill program".into(),
            ));
        }
        // No manifest: only an exact continuation resumes.
        let ring_slack = eng.ring_slack();
        let block = eng.prefill_block();
        let pack = eng
            .pack_rows()
            .filter(|_| {
                let on = || crate::config::RuntimeConfig::get().cpu.pack_prefill;
                batch > 1 && (block.is_some() || on())
            })
            .and_then(|rows| buckets.iter().copied().find(|&(_, t)| t == rows));
        let (share_kv, share_rows) = match eng.host_model() {
            Some(model) if crate::config::RuntimeConfig::get().cpu.prefix_share && batch > 1 => {
                prefix_share_layout(model, batch)
            }
            _ => (Vec::new(), 0),
        };
        let (places, has_room) = (eng.places(), eng.has_room());
        let store = (block.filter(|_| places > 0)).map(|b| PrefixStore::new(places, batch, b));
        tracing::info!(
            max_ctx,
            batch,
            places,
            prefix_share_tensors = share_kv.len(),
            packed_prefill = pack.is_some(),
            token_batch = pack.is_some() && block.is_none(),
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
            ring_slack,
            share_kv,
            share_rows,
            hist: vec![Vec::new(); batch],
            token_batch: pack.is_some() && block.is_none(),
            pack,
            block,
            pend: vec![0; batch],
            packed_tokens: Vec::new(),
            pend_seq: vec![0; batch],
            next_seq: 0,
            prefill_turn: 0,
            queued: VecDeque::new(),
            unread: Vec::new(),
            ending: Vec::with_capacity(batch),
            short_last: false,
            second_draw: vec![Draw::GREEDY; batch],
            narrow: vec![Vec::new(); batch],
            lone: vec![Vec::new(); batch],
            has_room,
            store,
            sequence: vec![0; batch],
            dirty: vec![false; batch],
            replaced: vec![0; batch],
            spoiled: vec![false; batch],
            alone: vec![false; batch],
            lost: Vec::new(),
            lost_in_a_row: 0,
        })
    }

    pub fn max_ctx(&self) -> usize {
        self.max_ctx
    }

    pub fn decode_rungs(&self) -> &[u32] {
        &self.decode_rungs
    }

    pub fn picks_rung(&self) -> bool {
        self.eng.picks_rung()
    }

    /// Sequence slots the mux may admit concurrently (the blob's decode batch).
    pub fn batch(&self) -> usize {
        self.batch
    }

    pub fn engine(&self) -> &dyn SlotEngine {
        &*self.eng
    }

    pub fn observe_buckets(&mut self, buckets: &Arc<crate::obs::bucket::BucketDemand>) {
        self.eng.observe_buckets(buckets);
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

    fn admit_prefilled(&mut self, slot: usize, rows: u32, tok: u32) {
        self.pfilled[slot] = rows;
        self.lp_row[slot] = 0;
        self.pf_pos[slot] = 0;
        self.pend[slot] = 0;
        self.pos[slot] = rows;
        self.live[slot] = true;
        self.next_id[slot] = tok;
    }

    /// Whole-prompt prefill into `slot`; returns the first generated token.
    pub fn prefill(&mut self, slot: usize, prompt: &[u32]) -> Result<u32> {
        self.check_prompt(slot, prompt)?;
        let tok = self.eng.prefill_slot(slot, prompt)?;
        self.admit_prefilled(slot, prompt.len() as u32, tok);
        Ok(tok)
    }

    /// One prefill chunk of at most `cap` rows into `slot`; `Ok(Some(tok))` once the prompt is
    /// covered. Between chunks the slot is NOT live: the batched step parks it on its frontier
    /// row (see `dispatch`), so a decode tick in between cannot touch a finished KV row.
    pub fn prefill_chunk(&mut self, slot: usize, prompt: &[u32], cap: u32) -> Result<Option<u32>> {
        self.check_prompt(slot, prompt)?;
        let n = prompt.len() as u32;
        if self.pf_pos[slot] >= n && self.pf_pos[slot] != 0 {
            return Err(RuntimeError::Rejected(format!(
                "prefill frontier {} is past the {n}-token prompt",
                self.pf_pos[slot]
            )));
        }
        if !self.share_kv.is_empty() {
            if self.pf_pos[slot] == 0 {
                self.share_prefix(slot, prompt);
            }
            self.hist[slot].clear();
            self.hist[slot].extend_from_slice(prompt);
        }
        if self.buckets.is_empty() {
            return Err(RuntimeError::Unavailable(
                "this packet has no prefill program: it cannot take a prompt".into(),
            ));
        }
        self.start_kept(slot, prompt)?;
        let mut ch = next_chunk(&self.buckets, n, self.pf_pos[slot], cap.max(1));
        if let Some(block) = self.block {
            let rows = self.stop(slot, n) - self.pf_pos[slot];
            let blocks = self.before_lone(slot, block).max(1);
            let blocks = blocks.min(self.run_blocks(&[slot], rows.div_ceil(block)));
            ch.clen = ch.clen.min(blocks.saturating_mul(block)).min(rows);
        }
        let member = PackMember {
            slot,
            c0: ch.c0,
            rows: &prompt[ch.c0 as usize..][..ch.clen as usize],
            sample: ch.c0 + ch.clen == n,
        };
        if self.start_over_early(&[member])? {
            return Ok(None);
        }
        self.short_last = self.only_short();
        if let Err(e) = self.eng.prefill_slot_chunk(slot, prompt, ch) {
            self.pf_pos[slot] = 0;
            return Err(e);
        }
        self.pf_pos[slot] += ch.clen;
        self.keep(slot, prompt)?;
        if self.pf_pos[slot] < n {
            return Ok(None);
        }
        if self.eng.lookahead() > 0 {
            self.end_prompt(slot, n);
            return Ok(None);
        }
        let tok = self.eng.last_token()?;
        self.admit_prefilled(slot, n, tok);
        Ok(Some(tok))
    }

    /// The prompt's last run has begun.
    fn end_prompt(&mut self, slot: usize, rows: u32) {
        match self.eng.holds(slot) {
            true => self.ending.push((slot, rows)),
            false => self.admit_unread(slot, rows),
        }
    }

    /// The prompt's last run is queued; [`SeqEngine::first_tokens`] gives its token.
    fn admit_unread(&mut self, slot: usize, rows: u32) {
        self.admit_prefilled(slot, rows, 0);
        self.unread.push(slot);
    }

    /// For a router: what of a prompt this engine would not prefill again.
    pub fn store_probe(&self) -> Option<StoreProbe> {
        self.store.as_ref().map(PrefixStore::probe)
    }

    /// Start a new prompt of `slot` from the longest beginning of it that the engine keeps.
    fn start_kept(&mut self, slot: usize, prompt: &[u32]) -> Result<()> {
        if self.pf_pos[slot] > 0 {
            return Ok(());
        }
        let from = (self.store.as_mut()).and_then(|store| store.start(slot, prompt));
        self.seat(slot, from)
    }

    /// Queue what the present prompt of `slot` starts from: a copy and its rows, or nothing.
    fn seat(&mut self, slot: usize, from: Option<(usize, u32)>) -> Result<()> {
        let dirty = std::mem::take(&mut self.dirty[slot]);
        if dirty || from.is_some() {
            self.replaced[slot] = self.sequence[slot];
        }
        match from {
            Some((place, rows)) => {
                self.eng.restore(place, slot, rows)?;
                (self.pf_pos[slot], self.resumed[slot]) = (rows, rows);
                Ok(())
            }
            None if dirty => self.eng.clean(slot),
            None => Ok(()),
        }
    }

    /// Queue the copy that is due after what was just queued of `slot`'s prompt. It must come before the
    /// slot's first step, which takes the oldest rows out of the rings.
    fn keep(&mut self, slot: usize, prompt: &[u32]) -> Result<()> {
        let done = self.pf_pos[slot];
        let store = self.store.as_mut();
        match store.and_then(|s| s.keep(slot, prompt, done)) {
            Some(place) => self.eng.save(slot, place),
            None => Ok(()),
        }
    }

    /// Where the next run of a prompt of `rows` has to end at the latest.
    fn stop(&self, slot: usize, rows: u32) -> u32 {
        let store = self.store.as_ref();
        let at = store.and_then(|s| s.stop(slot, self.pf_pos[slot], rows));
        let (at, narrow) = (at.unwrap_or(rows), &self.narrow[slot]);
        let Some(block) = self.block.filter(|_| !narrow.is_empty()) else {
            return at;
        };
        // So the blocks beside them stay in the runs that had room.
        let first = self.pf_pos[slot] / block;
        let other = |b: &u32| narrow.contains(b) != narrow.contains(&first);
        let edge = (first..at.div_ceil(block)).find(other);
        edge.map_or(at, |b| b * block)
    }

    fn is_narrow(&self, slot: usize) -> bool {
        let next = self.block.map(|block| self.pf_pos[slot] / block);
        next.is_some_and(|b| self.narrow[slot].contains(&b))
    }

    /// Prefill `slot` again from where it started, now with room for what was `dropped`. What a queued step samples
    /// for it is dropped.
    fn start_over(&mut self, slot: usize, dropped: Dropped) -> Result<()> {
        if let Some(block) = self.had_room(slot, &dropped) {
            return Err(RuntimeError::Device(format!(
                "block {block} of the prompt dropped rows in a run with room for it"
            )));
        }
        self.narrow[slot].extend(dropped.narrow);
        self.lone[slot].extend(dropped.lone);
        let from = self.store.as_mut().and_then(|s| s.reject(slot));
        self.restart(slot, from)
    }

    /// One of the `dropped` blocks for which there is no more room than it had.
    fn had_room(&self, slot: usize, dropped: &Dropped) -> Option<u32> {
        let (narrow, lone) = (&self.narrow[slot], &self.lone[slot]);
        let all = self.has_room && !lone.is_empty();
        let mut had = dropped.lone.iter().filter(|b| all || lone.contains(b));
        let mut again = dropped.narrow.iter().filter(|b| narrow.contains(b));
        had.next().or_else(|| again.next()).copied()
    }

    /// The launch of `members` is off if some of them start over, as what they would add is lost.
    fn start_over_early(&mut self, members: &[PackMember<'_>]) -> Result<bool> {
        let mut dropped = self.eng.dropped_before(members)?;
        // One that fails does so at its end, without the others.
        dropped.retain(|(slot, dropped)| self.had_room(*slot, dropped).is_none());
        let some = !dropped.is_empty();
        for (slot, dropped) in dropped {
            self.start_over(slot, dropped)?;
        }
        Ok(some)
    }

    /// Prefill `slot` again from its first row, without another prompt in its runs. The NaN may have come from
    /// the copy it started from, so that one is never used again.
    fn start_alone(&mut self, slot: usize) -> Result<()> {
        self.alone[slot] = true;
        self.dirty[slot] = true;
        if let Some(store) = &mut self.store {
            store.condemn(slot);
        }
        self.restart(slot, None)
    }

    fn restart(&mut self, slot: usize, from: Option<(usize, u32)>) -> Result<()> {
        self.sequence[slot] += 1;
        if std::mem::take(&mut self.live[slot]) {
            self.pend[slot] = self.pos[slot];
        }
        (self.pos[slot], self.pf_pos[slot]) = (0, 0);
        // The rings have moved on, so the last sequence's rows are no beginning either.
        (self.kept[slot], self.resumed[slot]) = (0, 0);
        self.seat(slot, from)
    }

    /// The request of `slot` ends here, for NaN. Only that one, unless they all do.
    fn lose(&mut self, slot: usize) -> Result<()> {
        self.live[slot] = false;
        self.dirty[slot] = true;
        self.lost_in_a_row += 1;
        if self.lost_in_a_row < ENGINE_FAULT {
            return Ok(());
        }
        Err(RuntimeError::DeviceFault {
            info: crate::DeviceErrorInfo {
                operation: "slot engine".into(),
                code: -1,
                name: format!("{ENGINE_FAULT} requests in a row computed NaN"),
                fatal: true,
            },
        })
    }

    /// Wait for the oldest queued step, and see what its rows of NaN mean.
    fn complete(&mut self, out: &mut [u32]) -> Result<()> {
        let step = self.queued.pop_front().expect("one is queued");
        self.eng.complete_step(out)?;
        for (slot, fed) in step.iter().enumerate() {
            let Some(fed) = fed.filter(|_| out[slot] == NOT_FINITE) else {
                continue;
            };
            if fed.sequence < self.replaced[slot] {
                continue;
            }
            self.dirty[slot] = true;
            if fed.sequence != self.sequence[slot] {
                let begun = self.live[slot] || self.pf_pos[slot].max(self.pend[slot]) > 0;
                self.spoiled[slot] = begun;
            } else if self.live[slot] && !self.unread.contains(&slot) {
                self.lost.push(slot);
                self.lose(slot)?;
            }
        }
        Ok(())
    }

    /// Complete the steps that no sequence waits for. One may have left NaN to a prompt that came after it.
    fn complete_stale(&mut self) -> Result<()> {
        let mut out = vec![0; self.batch];
        let waits = |e: &Self, step: &[Option<Fed>]| {
            let mut fed = step.iter().zip(&e.sequence);
            fed.any(|(f, now)| f.is_some_and(|f| f.sequence == *now))
        };
        while self.queued.front().is_some_and(|step| !waits(self, step)) {
            self.complete(&mut out)?;
        }
        Ok(())
    }

    /// How many blocks of `slot` come before the next one that may not share a run.
    fn before_lone(&self, slot: usize, block: u32) -> u32 {
        if self.has_room {
            return u32::MAX;
        }
        let next = self.pf_pos[slot] / block;
        let ahead = self.lone[slot].iter().filter_map(|b| b.checked_sub(next));
        ahead.min().unwrap_or(u32::MAX)
    }

    /// The blocks that the next run may take, with `waiting` of them in `slots`, the first in line first. A prompt
    /// that starts over gets the widest one if that has room.
    fn run_blocks(&self, slots: &[usize], waiting: u32) -> u32 {
        if self.has_room && slots.iter().any(|&s| !self.lone[s].is_empty()) {
            return u32::MAX;
        }
        let most = match slots.first().is_some_and(|&s| self.is_narrow(s)) {
            true => self.eng.narrower_blocks(),
            false => u32::MAX,
        };
        most.min(self.eng.run_blocks(waiting))
    }

    /// The rows of `slot` that the next run may take.
    fn left(&self, slot: usize) -> u32 {
        // One that is not prepared runs alone.
        match self.live[slot] || self.pend[slot] == 0 {
            true => 0,
            false => self
                .stop(slot, self.pend[slot])
                .saturating_sub(self.pf_pos[slot]),
        }
    }

    /// What is left of `slot`'s prompt fits in a run that may pass one that is split.
    fn short(&self, slot: usize) -> bool {
        let Some(block) = self.block.filter(|_| self.left(slot) > 0) else {
            return false;
        };
        let rest = (self.pend[slot] - self.pf_pos[slot]).div_ceil(block);
        // One that starts over takes the widest run.
        let again = self.alone[slot] || !self.lone[slot].is_empty();
        rest <= self.eng.passing_blocks() && !again && !self.eng.holds(slot)
    }

    /// Whether the next run is for short prompts only: while another one is under way, and before one begins
    /// that is split and would take them along. But two such runs never follow each other.
    fn only_short(&self) -> bool {
        let passing = self.eng.passing_blocks();
        if self.eng.under_way() || passing == 0 || self.short_last {
            return self.eng.under_way();
        }
        let (mut short, mut others, mut blocks) = (false, false, 0);
        for slot in (0..self.batch).filter(|&s| self.left(s) > 0) {
            match self.short(slot) {
                true => short = true,
                false => others = true,
            }
            blocks += self.left(slot).div_ceil(self.block.unwrap_or(1));
        }
        let again = || self.lone.iter().any(|blocks| !blocks.is_empty());
        short && others && (self.eng.run_blocks(blocks) > passing || again())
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
        self.take_feeds(feeds.iter().copied())?;
        for s in 0..self.batch {
            // A parked slot's output is discarded, so it attends over one row: a retained 16K
            // session below the live extent would otherwise stream its whole KV every step.
            self.pos_stage[s] = self.frontier(s);
            self.kvlen_stage[s] = if self.live[s] { self.pos[s] + 1 } else { 1 };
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
            if !self.share_kv.is_empty() {
                let h = &mut self.hist[s];
                h.truncate(self.pos[s] as usize);
                h.push(self.next_id[s]);
            }
            self.pos[s] += 1;
            self.next_id[s] = out[s];
            self.lp_row[s] = s;
        }
        Ok(feeds.iter().map(|&(s, _)| (s, out[s])).collect())
    }

    fn take_feeds(&mut self, feeds: impl Iterator<Item = (usize, u32)>) -> Result<()> {
        for (s, id) in feeds {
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
        Ok(())
    }

    /// The first row of `slot` that nothing later reads: a batched step writes every slot's KV, and
    /// for a slot it does not feed the write lands there. Mid-prefill that is the row the next chunk
    /// rewrites, so rows `[0, pf_pos)` stay intact. Idle slots park the same way on `kept`, so rows
    /// `[0, kept)` survive for a session resume.
    fn frontier(&self, slot: usize) -> u32 {
        if self.live[slot] {
            self.pos[slot]
        } else if self.pf_pos[slot] > 0 {
            self.pf_pos[slot]
        } else {
            self.kept[slot]
        }
    }

    /// [`Self::dispatch`] on an engine that queues steps. The oldest queued step answers the feeds it
    /// was submitted with; a slot that came later gets its token from the next call. Before waiting,
    /// queue the step after it: the slots that go on feed themselves their own token. What a step
    /// samples for a slot that stopped meanwhile is dropped.
    fn dispatch_ahead(&mut self, feeds: &[Ahead]) -> Result<Vec<(usize, u32)>> {
        self.take_feeds(feeds.iter().map(|f| (f.slot, f.token)))?;
        let mut out = vec![0; self.batch];
        let fed = |e: &Self, step: &[Option<Fed>], s: usize| {
            let (sequence, pos) = (e.sequence[s], e.pos[s]);
            step[s] == Some(Fed { sequence, pos })
        };
        while let Some(step) = self.queued.front() {
            if feeds.iter().any(|f| fed(self, step, f.slot)) {
                break;
            }
            self.complete(&mut out)?;
        }
        let overtaken = self.queued.is_empty();
        if overtaken {
            let first = |f: &Ahead| SlotStep::Feed {
                pos: self.pos[f.slot],
                id: Some(f.token),
                draw: f.draws[0],
            };
            self.submit(feeds.iter().map(|f| (f.slot, first(f))).collect())?;
        }
        let answers: Vec<bool> = {
            let step = self.queued.front().expect("just filled");
            feeds.iter().map(|f| fed(self, step, f.slot)).collect()
        };
        if self.queued.len() <= self.eng.lookahead() {
            let mut next = Vec::with_capacity(feeds.len());
            for (f, &answered) in feeds.iter().zip(&answers) {
                let pos = self.pos[f.slot] + u32::from(answered);
                let draw = f.draws[usize::from(answered)];
                let id = (!answered).then_some(f.token);
                let goes_on = !answered || (f.goes_on && (pos as usize) < self.max_ctx);
                let step = match goes_on {
                    true => SlotStep::Feed { pos, id, draw },
                    false => SlotStep::Park { pos },
                };
                next.push((f.slot, step));
            }
            // The device has the first token of an ended prompt only until a step parks its slot, as the
            // one above did.
            for &slot in self.unread.iter().filter(|_| !overtaken) {
                let (pos, draw) = (self.pos[slot], self.second_draw[slot]);
                if (pos as usize) < self.max_ctx {
                    next.push((
                        slot,
                        SlotStep::Feed {
                            pos,
                            id: None,
                            draw,
                        },
                    ));
                }
            }
            if next.iter().any(|(_, n)| matches!(n, SlotStep::Feed { .. })) {
                self.submit(next)?;
            }
        }
        self.complete(&mut out)?;
        let answered = feeds.iter().zip(&answers);
        let answered = answered.filter(|(f, a)| **a && out[f.slot] != NOT_FINITE);
        let answered: Vec<_> = answered.map(|(f, _)| (f.slot, out[f.slot])).collect();
        for &(s, token) in &answered {
            self.pos[s] += 1;
            self.next_id[s] = token;
            self.lp_row[s] = s;
        }
        Ok(answered)
    }

    /// Queue a step of `steps`' slots; the others park.
    fn submit(&mut self, steps: Vec<(usize, SlotStep)>) -> Result<()> {
        let mut all: Vec<_> = (0..self.batch)
            .map(|s| SlotStep::Park {
                pos: self.frontier(s),
            })
            .collect();
        let mut fed = vec![None; self.batch];
        for (s, step) in steps {
            all[s] = step;
            if let SlotStep::Feed { pos, .. } = step {
                let sequence = self.sequence[s];
                fed[s] = Some(Fed { sequence, pos });
            }
        }
        self.eng.submit_step(&all)?;
        self.queued.push_back(fed.into());
        Ok(())
    }

    /// Free a slot: the KV block is fixed and preallocated, so this only stops the slot being
    /// fed. Its rows stay for a session resume; any other next request rewrites what it reads.
    pub fn release(&mut self, slot: usize) {
        if slot < self.batch {
            let unread = self.unread.contains(&slot);
            if self.live[slot] && !unread {
                self.lost_in_a_row = 0;
            }
            self.dirty[slot] |= unread || self.pf_pos[slot] > 0;
            (self.spoiled[slot], self.alone[slot]) = (false, false);
            self.kept[slot] = if self.live[slot] {
                self.pos[slot].min(self.max_ctx as u32 - 1)
            } else {
                self.pfilled[slot] = self.pf_pos[slot];
                self.pf_pos[slot]
            };
            self.live[slot] = false;
            self.unread.retain(|&s| s != slot);
            self.ending.retain(|e| e.0 != slot);
            self.narrow[slot].clear();
            self.lone[slot].clear();
            if let Some(store) = &mut self.store {
                store.release(slot);
            }
            self.sequence[slot] += 1;
            self.pos[slot] = 0;
            self.pf_pos[slot] = 0;
            self.pend[slot] = 0;
            self.resumed[slot] = 0;
        }
    }

    /// The rows of `slot` that the next launch of `widest` rows takes: whole blocks, the prompt that was
    /// prepared first before the others. If that one needs more than this launch, a later one whose rest fits
    /// passes it, but leaves it a block: first in line, `n` blocks are in after at most `n` launches.
    /// `None`: no room, or nothing to take.
    fn block_share(&self, slot: usize, block: u32, widest: u32) -> Option<u32> {
        let left = |s: usize| self.left(s);
        let only_short = self.only_short();
        let waits = |s: usize| left(s) > 0 && (!only_short || self.short(s));
        if !waits(slot) {
            return None;
        }
        let mut waiting: Vec<_> = (0..self.batch).filter(|&s| waits(s)).collect();
        waiting.sort_unstable_by_key(|&s| self.pend_seq[s]);
        let blocks = waiting.iter().map(|&s| left(s).div_ceil(block)).sum();
        let most = match only_short {
            true => self.eng.passing_blocks(),
            false => widest / block,
        };
        let run = most.min(self.run_blocks(&waiting, blocks));
        let too_wide = |s: usize| run > self.eng.narrower_blocks() && self.is_narrow(s);
        // Blocks it takes, and the room it leaves.
        let take = |room: u32, s: usize| {
            let together = self.before_lone(s, block);
            let alone = together == 0 || self.alone[s];
            if alone && room < run || too_wide(s) {
                return (0, room);
            }
            match left(s).div_ceil(block).min(together.max(1)).min(room) {
                blocks if alone && blocks > 0 => (blocks, 0),
                blocks => (blocks, room - blocks),
            }
        };
        let rest = |s: usize| (self.pend[s] - self.pf_pos[s]).div_ceil(block);
        let shares = |s: usize| !self.alone[s] && self.before_lone(s, block) > 0 && !too_wide(s);
        let (mut room, mut passed) = (run, Vec::new());
        let first = waiting.first().filter(|&&s| rest(s) > run && shares(s));
        for &s in first.iter().flat_map(|_| &waiting[1..]) {
            let whole = left(s).div_ceil(block) == rest(s) && self.before_lone(s, block) >= rest(s);
            if shares(s) && whole && rest(s) < room {
                if s == slot {
                    return Some(left(s));
                }
                room -= rest(s);
                passed.push(s);
            }
        }
        let before = waiting.into_iter().take_while(|&s| s != slot);
        let before = before.filter(|s| !passed.contains(s));
        let room = before.fold(room, |room, s| take(room, s).1);
        Some(left(slot).min(take(room, slot).0 * block)).filter(|&rows| rows > 0)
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
        if rows >= self.share_rows {
            return 0;
        }
        (rows as usize).min(self.hist[slot].len())
    }

    /// Start a fresh prefill of `slot` at the longest prefix of `prompt` some slot's KV already
    /// holds: copy those rows (one memcpy per tensor and head) and prefill only the rest. The
    /// last prompt row is always prefilled, so the chunk still yields logits.
    fn share_prefix(&mut self, slot: usize, prompt: &[u32]) {
        const MIN_ROWS: usize = 32;
        let cap = prompt.len() - 1;
        let mut best = (0usize, slot);
        for d in (0..self.batch).filter(|&d| d == slot || self.pend[d] == 0) {
            let n = self.intact_rows(d).min(cap);
            let l = self.hist[d][..n]
                .iter()
                .zip(prompt)
                .take_while(|(a, b)| a == b)
                .count();
            if l > best.0 || (l == best.0 && d == slot) {
                best = (l, d);
            }
        }
        let (rows, donor) = best;
        if rows < MIN_ROWS {
            return;
        }
        if let Some(model) = self.eng.host_model().filter(|_| donor != slot) {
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
        }
        tracing::debug!(slot, donor, rows, "cpu: prefix share");
        self.pf_pos[slot] = rows as u32;
        self.resumed[slot] = rows as u32;
    }

    /// Start `slot`'s next prefill over the rows its last sequence left: the first `rows`, at
    /// most those a prefill wrote. Returns the rows kept (0 = cold). A store finds them itself, and has to
    /// see the prompt's beginning to keep the rest.
    pub fn resume_slot(&mut self, slot: usize, rows: usize) -> usize {
        let rows = rows.min(self.pfilled.get(slot).map_or(0, |&p| p as usize));
        let whole = |block| (rows as u32).is_multiple_of(block);
        let ok = slot < self.batch
            && self.store.is_none()
            && self.block.is_none_or(whole)
            && !self.live[slot]
            && self.pf_pos[slot] == 0
            && rows > 0
            && rows <= self.kept[slot] as usize
            && rows < self.max_ctx
            && {
                let dropped = self.kept[slot] as usize - rows;
                dropped == 0 || dropped < self.ring_slack as usize
            };
        if !ok {
            return 0;
        }
        self.pf_pos[slot] = rows as u32;
        self.resumed[slot] = rows as u32;
        rows
    }
}

/// The live-KV manifest's per-slot BF16 caches as `(handle, heads, rows, row bytes)` plus the
/// smallest ring, or nothing when a cache is not a plain head-major block a row copy can move.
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

    fn samples(&self) -> bool {
        matches!(self.eng.sampling_limit(), Some(SamplingLimit::TopK(_)))
    }

    fn expect_history(&mut self, slot: usize, tokens: Option<usize>) {
        if let Some(store) = &mut self.store {
            store.expect(slot, tokens);
        }
    }

    fn first_draws(&mut self, slot: usize, draws: [Draw; 2]) {
        self.eng.first_draw(slot, draws[0]);
        self.second_draw[slot] = draws[1];
    }

    fn take_reruns(&mut self) -> u64 {
        self.eng.take_reruns()
    }

    fn take_refused(&mut self) -> u64 {
        self.eng.take_refused()
    }

    fn take_lost(&mut self) -> Vec<usize> {
        std::mem::take(&mut self.lost)
    }

    fn take_store_counts(&mut self) -> StoreCounts {
        (self.store.as_mut()).map_or_else(StoreCounts::default, PrefixStore::take_counts)
    }

    fn prefill_under_way(&self) -> bool {
        self.eng.under_way()
    }

    fn go_on_prefill(&mut self, yields: bool) -> Result<bool> {
        let under_way = self.eng.under_way();
        let short = || (0..self.batch).any(|s| self.short(s));
        if yields && under_way && !self.short_last && short() {
            return Ok(false);
        }
        let begun = under_way || !self.ending.is_empty();
        if under_way {
            self.eng.go_on()?;
            self.short_last = false;
        }
        if !self.eng.under_way() {
            while let Some((slot, rows)) = self.ending.pop() {
                self.admit_unread(slot, rows);
            }
        }
        Ok(begun)
    }

    fn ends_later(&self, slot: usize) -> bool {
        self.ending.iter().any(|e| e.0 == slot)
    }

    fn first_tokens(&mut self) -> Result<Vec<(usize, Result<u32>)>> {
        if self.unread.is_empty() {
            return Ok(Vec::new());
        }
        self.complete_stale()?;
        let unread = std::mem::take(&mut self.unread);
        let mut tokens = Vec::with_capacity(unread.len());
        for (slot, first) in self.eng.first_tokens()? {
            if !unread.contains(&slot) {
                continue;
            }
            let spoiled = std::mem::take(&mut self.spoiled[slot]);
            match if spoiled { First::NotFinite } else { first } {
                First::NotFinite if self.alone[slot] && !spoiled => {
                    self.lose(slot)?;
                    tokens.push((slot, Err(RuntimeError::NotFinite)));
                }
                First::NotFinite => {
                    let again = self.start_alone(slot);
                    tokens.extend(again.err().map(|e| (slot, Err(e))));
                }
                First::Token(token) => {
                    self.alone[slot] = false;
                    if let Some(store) = &mut self.store {
                        store.accept(slot);
                    }
                    self.next_id[slot] = token;
                    tokens.push((slot, Ok(token)));
                }
                First::Dropped(dropped) => {
                    let again = self.start_over(slot, dropped);
                    tokens.extend(again.err().map(|e| (slot, Err(e))));
                }
            }
        }
        Ok(tokens)
    }

    fn batch(&self) -> usize {
        self.batch
    }

    fn release(&mut self, slot: usize) {
        CpuServe::release(self, slot)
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
            packing: self.pack.is_some(),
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
        if self.pack.is_none() || self.live.get(slot) != Some(&false) || self.pend[slot] != 0 {
            return Ok(());
        }
        self.check_prompt(slot, prompt)?;
        if !self.share_kv.is_empty() && self.pf_pos[slot] == 0 {
            self.share_prefix(slot, prompt);
        }
        self.start_kept(slot, prompt)?;
        self.pend[slot] = prompt.len() as u32;
        self.pend_seq[slot] = self.next_seq;
        self.next_seq += 1;
        Ok(())
    }

    /// With [`Self::block`] the slot's share of the next launch. Otherwise
    /// the slot's whole remaining prompt, offered against the widest packed bucket when it fits
    /// one: then prefilling it alone would be a single chunk too, which the pack reproduces bit
    /// for bit. [`Self::advance_packed_prefill`] runs the narrowest bucket holding the pack.
    fn packable_prefill_span(&self, slot: usize, max_rows: u32) -> Option<PrefillSpan> {
        let (prog, widest) = self.pack?;
        let (n, c0) = (*self.pend.get(slot)?, self.pf_pos[slot]);
        let rows = match self.block {
            Some(block) => self.block_share(slot, block, widest),
            None => n.checked_sub(c0),
        };
        let rows = rows.filter(|&r| r > 0 && r <= widest)?;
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
        if self.pack.is_none() {
            return Err(RuntimeError::Rejected("packed prefill is off".into()));
        }
        self.packed_tokens.clear();
        let only_short = self.only_short();
        let mut pm = Vec::with_capacity(members.len());
        let widest = self.pack.map_or(0, |(_, rows)| rows);
        for &(slot, prompt) in members {
            self.check_prompt(slot, prompt)?;
            if self.live[slot] || self.pend[slot] as usize != prompt.len() {
                return Err(RuntimeError::Rejected(format!(
                    "packed prefill slot {slot} was not prepared for this prompt"
                )));
            }
            let c0 = self.pf_pos[slot] as usize;
            let rest = &prompt[c0..];
            let rows = match self.block {
                Some(block) => self.block_share(slot, block, widest).unwrap_or(0) as usize,
                None => rest.len(),
            };
            pm.push(PackMember {
                slot,
                c0: c0 as u32,
                rows: &rest[..rows],
                sample: rows == rest.len(),
            });
        }
        if self.start_over_early(&pm)? {
            return Ok(());
        }
        if !self.share_kv.is_empty() {
            for &(slot, prompt) in members {
                self.hist[slot].clear();
                self.hist[slot].extend_from_slice(prompt);
            }
        }
        let toks = match self.eng.prefill_packed(&pm) {
            Ok(t) => t,
            Err(e) => {
                for &(slot, _) in members {
                    self.pf_pos[slot] = 0;
                }
                return Err(e);
            }
        };
        self.short_last = only_short;
        let mut toks = toks.into_iter().enumerate();
        let later = self.eng.lookahead() > 0;
        for (mb, &(_, prompt)) in pm.iter().zip(members) {
            self.pf_pos[mb.slot] += mb.rows.len() as u32;
            self.keep(mb.slot, prompt)?;
            if mb.sample && later {
                self.end_prompt(mb.slot, prompt.len() as u32);
            } else if mb.sample {
                let (row, tok) = toks.next().expect("one token per sampled member");
                self.admit_prefilled(mb.slot, prompt.len() as u32, tok);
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
        let real = decode_rows.checked_add(prefill_rows)?;
        (sample_rows > 0 && sample_rows <= self.batch && real > 0 && real <= widest as usize)
            .then_some(widest)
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
            if !self.live[s] || self.pos[s] as usize + 1 >= self.max_ctx {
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
            if !self.share_kv.is_empty() {
                let h = &mut self.hist[s];
                h.truncate(self.pos[s] as usize);
                h.push(id);
            }
            self.pos[s] += 1;
            self.next_id[s] = tok;
            self.lp_row[s] = row;
            output.push((s as u32, tok));
        }
        for &(s, prompt, take) in members {
            if !self.share_kv.is_empty() {
                self.hist[s].clear();
                self.hist[s].extend_from_slice(prompt);
            }
            self.pf_pos[s] += take;
            if self.pf_pos[s] as usize == prompt.len() {
                let (row, tok) = toks.next().expect("one token per completed prompt");
                self.admit_prefilled(s, prompt.len() as u32, tok);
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
        let at = match self.unread.contains(&slot) {
            true => &self.pos,
            false => &self.pf_pos,
        };
        at.get(slot).map(|&rows| rows as usize)
    }

    fn resume_slot(&mut self, slot: usize, rows: usize) -> usize {
        CpuServe::resume_slot(self, slot, rows)
    }

    fn cached_rows(&self, slot: usize) -> usize {
        self.resumed.get(slot).map_or(0, |&r| r as usize)
    }

    /// 0: it has to wait, as the next run is for short prompts.
    fn next_prefill_rows(&self, slot: usize) -> Option<u32> {
        (self.only_short() && !self.short(slot)).then_some(0)
    }

    /// `tick_max_bucket` is the mux's interleave budget (u32::MAX when no slot decodes, so a
    /// lone prompt still prefills in one tick); outside round-robin co-scheduling the whole
    /// prompt prefills in one tick.
    fn prefill_chunked_at_most(
        &mut self,
        slot: usize,
        prompt: &[u32],
        tick_max_bucket: u32,
    ) -> Result<Option<u32>> {
        let cap = if crate::serve::policy::installed_co_sched() == super::cosched::CoSched::Rr {
            tick_max_bucket
        } else {
            u32::MAX
        };
        self.prefill_chunk(slot, prompt, cap)
    }

    fn stepped_rows(&self) -> Option<usize> {
        self.eng.stepped_rows()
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

    fn logits_row(&self, slot: usize, out: &mut Vec<f32>) -> bool {
        slot < self.batch && self.eng.logits_row(self.lp_row[slot], out)
    }

    fn step_batch(&mut self, feeds: &[(usize, u32)]) -> Result<Vec<(usize, u32)>> {
        if feeds.is_empty() {
            return Ok(Vec::new());
        }
        if self.eng.lookahead() > 0 {
            let alone = |&(slot, token): &(usize, u32)| Ahead {
                slot,
                token,
                goes_on: false,
                draws: [Draw::GREEDY; 2],
            };
            return self.dispatch_ahead(&feeds.iter().map(alone).collect::<Vec<_>>());
        }
        self.dispatch(feeds)
    }

    fn lookahead(&self) -> usize {
        self.eng.lookahead()
    }

    fn step_batch_ahead(&mut self, feeds: &[Ahead]) -> Result<Vec<(usize, u32)>> {
        self.dispatch_ahead(feeds)
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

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

    /// Queues one step ahead. A slot's token is its position, the token it was fed and its draw, so a
    /// wrong feed or draw, a lost step or another sequence's token shows.
    #[derive(Default)]
    struct Queue {
        next: [u32; 4],
        steps: VecDeque<[u32; 4]>,
        /// `+` per submitted step, `-` per completed one, `p` per prefill, `~` per later part of one and `f`
        /// per wait for first tokens.
        log: Arc<std::sync::Mutex<String>>,
        /// Prefills take whole blocks of this many rows.
        block: Option<u32>,
        /// Prompts that ended and were not asked for.
        ended: Vec<usize>,
        limit: Option<SamplingLimit>,
        stepped: usize,
        /// Slots and blocks that drop rows in a run that holds other blocks too, or in any.
        crowded: Vec<(usize, u32)>,
        broken: Vec<(usize, u32)>,
        dropped: Vec<(usize, u32)>,
        /// Those that drop rows in a run of more than [`NARROW`], and what their prompts had in such runs.
        refused: Vec<(usize, u32)>,
        narrow: Vec<(usize, u32)>,
        /// It knows before a launch what the last ones dropped.
        early: bool,
        places: usize,
        copies: Vec<Vec<u32>>,
        /// The tokens behind each slot's caches, and whether a step has moved its rings since.
        held: [Vec<u32>; 4],
        moved: [bool; 4],
        /// Slots whose prompt computed NaN, and those where an earlier one did: its blocks stay, and steps
        /// read them.
        nan: [bool; 4],
        stale: [bool; 4],
        /// The slot and position of steps that compute NaN, and the places whose copies hold some.
        breaks: Vec<(usize, u32)>,
        bad_copies: Vec<usize>,
        /// It has a rung for one row too, and these are the milliseconds of a step there and on the wide one.
        rung_ms: Option<[u64; 2]>,
        /// The parts of a run if it is split, how many the last one has left, and until then its slots, each
        /// with whether its prompt ends there.
        parts: usize,
        left: usize,
        running: Vec<(usize, bool)>,
    }

    /// A prompt with this token computes NaN, and so does every other one in its runs.
    pub(crate) const POISON: u32 = 66_666;

    const NARROW: u32 = 2;

    impl Queue {
        /// A run of so many blocks. A narrow one is not split, and may pass one that is.
        fn begin(&mut self, blocks: u32, slots: impl Iterator<Item = (usize, bool)>) {
            if self.parts > 1 && blocks <= NARROW {
                for (slot, ends) in slots {
                    assert!(!self.holds(slot), "its last run is under way");
                    self.end(slot, ends);
                }
                return;
            }
            assert_eq!(self.left, 0, "the last run is under way");
            self.running.extend(slots);
            self.left = self.parts.max(1);
            self.part();
        }
        fn part(&mut self) {
            self.left -= 1;
            if self.left == 0 {
                for (slot, ends) in std::mem::take(&mut self.running) {
                    self.end(slot, ends);
                }
            }
        }
        fn end(&mut self, slot: usize, prompt: bool) {
            if prompt {
                self.next[slot] = FIRST;
                self.ended.push(slot);
            }
        }
        fn end_run_of(&mut self, slot: usize) {
            while self.holds(slot) {
                self.part();
            }
            self.ended.retain(|s| *s != slot);
        }
        fn lost(&self, slot: usize) -> Dropped {
            let [lone, narrow] = [&self.dropped, &self.narrow].map(|all| {
                let of = all.iter().filter(|t| t.0 == slot);
                of.map(|t| t.1).collect()
            });
            Dropped { lone, narrow }
        }
        fn forget(&mut self, slot: usize) {
            self.dropped.retain(|t| t.0 != slot);
            self.narrow.retain(|t| t.0 != slot);
        }
        fn run_blocks(&mut self, members: &[PackMember<'_>], block: u32) {
            let tiles = members.iter().flat_map(|m| {
                let first = m.c0 / block;
                (first..first + (m.rows.len() as u32).div_ceil(block)).map(|b| (m.slot, b))
            });
            let tiles: Vec<_> = tiles.collect();
            let shared = tiles.len() > 1;
            let wide = tiles.len() > NARROW as usize;
            let refused = tiles.iter().filter(|t| wide && self.refused.contains(t));
            let refused: Vec<_> = refused.map(|t| t.0).collect();
            let narrow = tiles.iter().filter(|t| refused.contains(&t.0));
            self.narrow.extend(narrow);
            let drops = |t: &&(usize, u32)| {
                !self.narrow.contains(t)
                    && (self.broken.contains(t) || shared && self.crowded.contains(t))
            };
            self.dropped.extend(tiles.iter().filter(drops));
        }
    }

    /// The token every prompt ends with.
    const FIRST: u32 = 5;

    /// The entry of a slot that a step has parked.
    const LOST: u32 = 9999;

    fn token(pos: u32, id: u32) -> u32 {
        (pos * 31 + id * 7) % 1009
    }

    /// The draw for the step at `pos`.
    fn draw(pos: u32) -> Draw {
        let uniform = pos as f32;
        Draw {
            uniform,
            ..Draw::GREEDY
        }
    }

    fn ahead(serve: &CpuServe, slot: usize, token: u32, goes_on: bool) -> Ahead {
        let pos = serve.pos[slot];
        let draws = [draw(pos), draw(pos + 1)];
        Ahead {
            slot,
            token,
            goes_on,
            draws,
        }
    }

    impl SlotEngine for Queue {
        fn prefill_buckets(&self) -> Vec<(usize, u32)> {
            vec![(0, 64)]
        }
        fn prefill_block(&self) -> Option<u32> {
            self.block
        }
        fn pack_rows(&self) -> Option<u32> {
            self.block.map(|_| 64)
        }
        fn prefill_packed(&mut self, members: &[PackMember<'_>]) -> Result<Vec<u32>> {
            let begin = members.iter().filter(|m| m.c0 == 0);
            begin.for_each(|m| self.forget(m.slot));
            let mut log = self.log.lock().unwrap();
            for m in members {
                let end = if m.sample { "." } else { "" };
                *log += &format!("{}:{}+{}{end} ", m.slot, m.c0, m.rows.len());
                if m.c0 == 0 {
                    self.held[m.slot].clear();
                    self.stale[m.slot] |= std::mem::take(&mut self.nan[m.slot]);
                    self.ended.retain(|slot| *slot != m.slot);
                }
                assert_eq!(self.held[m.slot].len(), m.c0 as usize);
                self.held[m.slot].extend(m.rows);
                self.moved[m.slot] = false;
            }
            drop(log);
            let blocks = |m: &PackMember<'_>| m.rows.len().div_ceil(16) as u32;
            let blocks = members.iter().map(blocks).sum();
            self.begin(blocks, members.iter().map(|m| (m.slot, m.sample)));
            let bad = |m: &PackMember<'_>| self.nan[m.slot] || m.rows.contains(&POISON);
            if members.iter().any(bad) {
                members.iter().for_each(|m| self.nan[m.slot] = true);
            }
            self.run_blocks(members, self.block.unwrap());
            Ok(Vec::new())
        }
        fn prefill_slot(&mut self, _: usize, _: &[u32]) -> Result<u32> {
            unreachable!("prefill runs in chunks")
        }
        fn prefill_slot_chunk(&mut self, slot: usize, prompt: &[u32], ch: Chunk) -> Result<()> {
            self.log.lock().unwrap().push('p');
            if ch.c0 == 0 {
                self.stale[slot] |= std::mem::take(&mut self.nan[slot]);
                self.forget(slot);
            }
            let rows = &prompt[ch.c0 as usize..][..ch.clen as usize];
            self.held[slot].truncate(ch.c0 as usize);
            self.held[slot].extend(rows);
            self.moved[slot] = false;
            self.nan[slot] |= rows.contains(&POISON);
            let ends = (ch.c0 + ch.clen) as usize == prompt.len();
            self.begin(ch.clen.div_ceil(16), std::iter::once((slot, ends)));
            let (c0, sample) = (ch.c0, ends);
            let member = PackMember {
                slot,
                c0,
                rows,
                sample,
            };
            self.run_blocks(&[member], 16);
            Ok(())
        }
        fn narrower_blocks(&self) -> u32 {
            NARROW
        }
        fn dropped_before(&mut self, members: &[PackMember<'_>]) -> Result<Vec<(usize, Dropped)>> {
            let begun = members.iter().filter(|m| self.early && m.c0 > 0);
            let lost = begun.map(|m| (m.slot, self.lost(m.slot)));
            Ok(lost.filter(|l| l.1 != Dropped::default()).collect())
        }
        fn under_way(&self) -> bool {
            self.left > 0
        }
        fn holds(&self, slot: usize) -> bool {
            self.running.iter().any(|r| r.0 == slot)
        }
        fn passing_blocks(&self) -> u32 {
            match self.parts > 1 {
                true => NARROW,
                false => 0,
            }
        }
        fn go_on(&mut self) -> Result<()> {
            self.log.lock().unwrap().push('~');
            self.part();
            Ok(())
        }
        fn last_token(&self) -> Result<u32> {
            unreachable!("its prefills are queued")
        }
        fn first_tokens(&mut self) -> Result<Vec<(usize, First)>> {
            self.log.lock().unwrap().push('f');
            let mut firsts = Vec::new();
            for slot in std::mem::take(&mut self.ended) {
                let lost = self.lost(slot);
                self.forget(slot);
                firsts.push((
                    slot,
                    match lost == Dropped::default() {
                        _ if self.nan[slot] => First::NotFinite,
                        true => First::Token(FIRST),
                        false => First::Dropped(lost),
                    },
                ));
            }
            Ok(firsts)
        }
        fn decode_step_batched_at(
            &mut self,
            _: &[u32],
            _: &[u32],
            _: &[u32],
            _: usize,
        ) -> Result<Vec<u32>> {
            unreachable!("its steps are queued")
        }
        fn lookahead(&self) -> usize {
            1
        }
        fn submit_step(&mut self, slots: &[SlotStep]) -> Result<()> {
            assert!(self.steps.len() < 2);
            for (moved, slot) in self.moved.iter_mut().zip(slots) {
                *moved |= matches!(slot, SlotStep::Feed { .. });
            }
            for (at, (next, slot)) in self.next.iter_mut().zip(slots).enumerate() {
                *next = match *slot {
                    SlotStep::Feed { pos, id, draw: d } => {
                        assert!(d == draw(pos) || d == Draw::GREEDY);
                        assert!(id.is_some() || *next != LOST);
                        assert!(!self.running.iter().any(|r| r.0 == at), "it is under way");
                        self.nan[at] |= self.breaks.contains(&(at, pos));
                        match self.nan[at] || self.stale[at] {
                            true => NOT_FINITE,
                            false => token(pos, id.unwrap_or(*next)),
                        }
                    }
                    SlotStep::Park { .. } => LOST,
                };
            }
            self.steps.push_back(self.next);
            self.log.lock().unwrap().push('+');
            Ok(())
        }
        fn stepped_rows(&self) -> Option<usize> {
            Some(self.stepped)
        }
        fn complete_step(&mut self, out: &mut [u32]) -> Result<()> {
            out.copy_from_slice(&self.steps.pop_front().expect("a queued step"));
            self.stepped = out.iter().filter(|id| **id != LOST).count();
            if let Some(ms) = self.rung_ms {
                let ms = ms[usize::from(self.stepped > 1)];
                std::thread::sleep(std::time::Duration::from_millis(ms));
            }
            self.log.lock().unwrap().push('-');
            Ok(())
        }
        fn batch(&self) -> usize {
            4
        }
        fn decode_rungs(&self) -> Vec<u32> {
            match self.rung_ms {
                Some(_) => vec![1, 4],
                None => vec![4],
            }
        }
        fn picks_rung(&self) -> bool {
            true
        }
        fn decode_prog_for(&self, _: usize) -> (usize, u32) {
            (0, 4)
        }
        fn ring_slack(&self) -> u32 {
            0
        }
        fn max_ctx(&self) -> usize {
            match self.places {
                0 => 64,
                _ => 4096,
            }
        }
        fn sampling_limit(&self) -> Option<SamplingLimit> {
            self.limit
        }
        fn places(&self) -> usize {
            self.places
        }
        fn save(&mut self, slot: usize, place: usize) -> Result<()> {
            assert!(!self.moved[slot], "its rings have lost their oldest rows");
            let whole = self.held[slot].len() / 16 * 16;
            self.copies.resize(self.places, Vec::new());
            self.copies[place] = self.held[slot][..whole].to_vec();
            *self.log.lock().unwrap() += &format!("{slot}>{place} ");
            Ok(())
        }
        fn restore(&mut self, place: usize, slot: usize, rows: u32) -> Result<()> {
            self.end_run_of(slot);
            assert_eq!(self.copies[place].len(), rows as usize);
            self.held[slot] = self.copies[place].clone();
            self.moved[slot] = false;
            (self.nan[slot], self.stale[slot]) = (self.bad_copies.contains(&place), false);
            *self.log.lock().unwrap() += &format!("{slot}<{place} ");
            Ok(())
        }
        fn clean(&mut self, slot: usize) -> Result<()> {
            self.end_run_of(slot);
            self.held[slot].clear();
            (self.nan[slot], self.stale[slot]) = (false, false);
            *self.log.lock().unwrap() += &format!("{slot}! ");
            Ok(())
        }
        fn describe(&self) -> String {
            "queue".into()
        }
    }

    pub(crate) fn limited(limit: Option<SamplingLimit>) -> CpuServe {
        let engine = Queue {
            limit,
            ..Queue::default()
        };
        CpuServe::from_engine(Box::new(engine), Path::new("none")).unwrap()
    }

    pub(crate) fn queue() -> (CpuServe, Arc<std::sync::Mutex<String>>) {
        let engine = Queue::default();
        let log = engine.log.clone();
        let serve = CpuServe::from_engine(Box::new(engine), Path::new("none")).unwrap();
        (serve, log)
    }

    /// A step of one row takes `ms[0]` milliseconds, one of more rows `ms[1]`.
    pub(crate) fn stepping(ms: [u64; 2]) -> CpuServe {
        let engine = Queue {
            rung_ms: Some(ms),
            ..keeping(4)
        };
        CpuServe::from_engine(Box::new(engine), Path::new("none")).unwrap()
    }

    /// It packs and keeps prompts, and queues a run in so many parts.
    pub(crate) fn splitting(parts: usize) -> (CpuServe, Arc<std::sync::Mutex<String>>) {
        let engine = Queue {
            parts,
            ..keeping(4)
        };
        let log = engine.log.clone();
        let serve = CpuServe::from_engine(Box::new(engine), Path::new("none")).unwrap();
        (serve, log)
    }

    /// It packs and keeps prompts. A step of `slot` at `position` computes NaN.
    pub(crate) fn sampling_and_keeping() -> CpuServe {
        let engine = Queue {
            limit: Some(SamplingLimit::TopK(64)),
            ..keeping(4)
        };
        CpuServe::from_engine(Box::new(engine), Path::new("none")).unwrap()
    }

    /// Its widest run has no room for a run with `block` of `slot`, and it knows before the next one.
    pub(crate) fn refusing(slot: usize, block: u32) -> CpuServe {
        let engine = Queue {
            block: Some(16),
            refused: vec![(slot, block)],
            early: true,
            ..Queue::default()
        };
        let mut serve = CpuServe::from_engine(Box::new(engine), Path::new("none")).unwrap();
        serve.max_ctx = 256;
        serve
    }

    pub(crate) fn breaking(slot: usize, position: u32) -> CpuServe {
        let engine = Queue {
            breaks: vec![(slot, position)],
            ..keeping(4)
        };
        CpuServe::from_engine(Box::new(engine), Path::new("none")).unwrap()
    }

    #[test]
    fn prompts_fill_a_run_in_whole_blocks_oldest_first() {
        let engine = Queue {
            block: Some(16),
            ..Queue::default()
        };
        let log = engine.log.clone();
        let mut serve = CpuServe::from_engine(Box::new(engine), Path::new("none")).unwrap();
        let prompts = [(2, 40), (0, 20), (1, 16)].map(|(slot, n)| (slot, vec![1; n]));
        for (slot, prompt) in &prompts {
            serve
                .prepare_packed_prefill_slot(*slot, prompt, 64)
                .unwrap();
        }
        let mut done = Vec::new();
        for _ in 0..2 {
            let fits = |p: &&(usize, Vec<u32>)| serve.packable_prefill_span(p.0, 64).is_some();
            let run: Vec<_> = prompts.iter().filter(fits).collect();
            let run: Vec<_> = run.iter().map(|p| (p.0, &p.1[..])).collect();
            serve.advance_packed_prefill(&run).unwrap();
            assert!(serve.take_packed_tokens().is_empty());
            done.push(tokens(&mut serve));
        }
        assert_eq!(*log.lock().unwrap(), "2:0+40. 0:0+16 f0:16+4. 1:0+16. f");
        assert_eq!(done, [vec![(2, FIRST)], vec![(0, FIRST), (1, FIRST)]]);
        assert!((0..4).all(|slot| serve.packable_prefill_span(slot, 64).is_none()));
    }

    fn tokens(serve: &mut CpuServe) -> Vec<(usize, u32)> {
        let firsts = serve.first_tokens().unwrap();
        firsts.into_iter().map(|(s, t)| (s, t.unwrap())).collect()
    }

    /// The first token of a prompt of `len` tokens.
    fn first(serve: &mut CpuServe, slot: usize, len: usize) -> u32 {
        assert_eq!(serve.prefill_chunk(slot, &vec![1; len], 64).unwrap(), None);
        let firsts = tokens(serve);
        assert_eq!(firsts.len(), 1);
        assert_eq!(firsts[0].0, slot);
        firsts[0].1
    }

    /// Queue one run with what fits of `prompts`.
    fn run(serve: &mut CpuServe, prompts: &[(usize, Vec<u32>)]) {
        let fits = |p: &&(usize, Vec<u32>)| serve.packable_prefill_span(p.0, 64).is_some();
        let members: Vec<_> = prompts.iter().filter(fits).collect();
        let members: Vec<_> = members.iter().map(|p| (p.0, &p.1[..])).collect();
        serve.advance_packed_prefill(&members).unwrap();
    }

    fn crowd(
        engine: Queue,
        prompts: &[(usize, Vec<u32>)],
    ) -> (CpuServe, Arc<std::sync::Mutex<String>>) {
        let log = engine.log.clone();
        let mut serve = CpuServe::from_engine(Box::new(engine), Path::new("none")).unwrap();
        prepare(&mut serve, prompts);
        (serve, log)
    }

    /// Slot 0 has a prompt of 10 blocks, in runs of 4.
    fn beside_a_long_one(later: &[(usize, usize)]) -> (CpuServe, Vec<(usize, Vec<u32>)>) {
        let engine = Queue {
            block: Some(16),
            ..Queue::default()
        };
        let mut serve = CpuServe::from_engine(Box::new(engine), Path::new("none")).unwrap();
        serve.max_ctx = 4096;
        let prompts = [&[(0, 160)], later].concat();
        let prompts: Vec<_> = prompts.iter().map(|&(s, n)| (s, vec![1; n])).collect();
        for (slot, prompt) in &prompts {
            (serve.prepare_packed_prefill_slot(*slot, prompt, 64)).unwrap();
        }
        (serve, prompts)
    }

    #[test]
    fn a_prompt_that_fits_passes_one_of_many_runs() {
        let (mut serve, prompts) = beside_a_long_one(&[(1, 20), (2, 40), (3, 16)]);
        let rows = |serve: &CpuServe| {
            let span = |slot| serve.packable_prefill_span(slot, 64).map(|s| s.n_rows);
            [0, 1, 2, 3].map(|slot| span(slot).unwrap_or(0))
        };
        // Two blocks and one pass it. The three of slot 2 do not fit beside them.
        assert_eq!(rows(&serve), [16, 20, 0, 16]);
        run(&mut serve, &prompts);
        assert_eq!(rows(&serve), [16, 0, 40, 0]);
        run(&mut serve, &prompts);
        for left in [64, 64, 0] {
            assert_eq!(rows(&serve), [left, 0, 0, 0]);
            run(&mut serve, &prompts[..usize::from(left > 0)]);
        }
    }

    fn prepare(serve: &mut CpuServe, prompts: &[(usize, Vec<u32>)]) {
        for (slot, prompt) in prompts {
            (serve.prepare_packed_prefill_slot(*slot, prompt, 64)).unwrap();
        }
    }

    #[test]
    fn short_prompts_go_between_the_parts_of_a_long_ones_run() {
        let engine = Queue {
            parts: 3,
            block: Some(16),
            ..Queue::default()
        };
        let (mut serve, log) = crowd(engine, &[]);
        serve.max_ctx = 4096;
        let prompts = [(0, vec![1; 160]), (1, vec![1; 20]), (2, vec![1; 40])];
        let waits = |serve: &CpuServe| [0, 1, 2, 3].map(|s| serve.next_prefill_rows(s) == Some(0));
        let ran = || std::mem::take(&mut *log.lock().unwrap());

        // Before the long one begins, the one of two blocks goes alone.
        prepare(&mut serve, &prompts);
        assert_eq!(waits(&serve), [true, false, true, true]);
        run(&mut serve, &prompts);
        assert_eq!(ran(), "1:0+20. ");
        // Then it is the others' turn.
        assert!(!serve.go_on_prefill(true).unwrap());
        run(&mut serve, &prompts);
        assert_eq!(ran(), "0:0+16 2:0+40. ");
        assert_eq!(tokens(&mut serve), [(1, FIRST)]);
        assert!(serve.ends_later(2) && !serve.ends_later(0));
        SeqEngine::release(&mut serve, 1);
        ran();

        // One short run after each part. Nobody else begins.
        for part in [1, 2] {
            prepare(&mut serve, &prompts[1..2]);
            assert_eq!(waits(&serve), [true, false, true, true]);
            assert!(!serve.go_on_prefill(true).unwrap());
            run(&mut serve, &prompts);
            assert_eq!(tokens(&mut serve), [(1, FIRST)]);
            SeqEngine::release(&mut serve, 1);
            prepare(&mut serve, &prompts[1..2]);
            assert!(serve.go_on_prefill(true).unwrap());
            assert_eq!(serve.prefill_under_way(), part == 1);
            assert_eq!(ran(), "1:0+20. f~");
            SeqEngine::release(&mut serve, 1);
        }
        assert_eq!(tokens(&mut serve), [(2, FIRST)]);
    }

    #[test]
    fn a_short_prompt_that_starts_over_passes_nobody() {
        let engine = Queue {
            parts: 3,
            block: Some(16),
            crowded: vec![(1, 0)],
            ..Queue::default()
        };
        let (mut serve, log) = crowd(engine, &[]);
        serve.max_ctx = 4096;
        let prompts = [(0, vec![1; 160]), (1, vec![1; 20])];
        prepare(&mut serve, &prompts);
        run(&mut serve, &prompts);
        assert!(tokens(&mut serve).is_empty());
        log.lock().unwrap().clear();
        run(&mut serve, &prompts);
        assert_eq!(*log.lock().unwrap(), "0:0+64 ");
        assert!(serve.prefill_under_way() && !serve.short(1));
        assert_eq!(serve.packable_prefill_span(1, 64), None);
        assert!(serve.go_on_prefill(true).unwrap());
    }

    #[test]
    fn two_long_prompts_run_one_after_the_other() {
        let (mut serve, prompts) = beside_a_long_one(&[(1, 160), (2, 64)]);
        let mut runs = Vec::new();
        for _ in 0..6 {
            let span = |slot| serve.packable_prefill_span(slot, 64).map(|s| s.n_rows);
            runs.push([0, 1, 2].map(|slot| span(slot).unwrap_or(0)));
            run(&mut serve, &prompts);
        }
        let first = [[64, 0, 0], [64, 0, 0], [32, 32, 0]];
        let then = [[0, 64, 0], [0, 64, 0], [0, 0, 64]];
        assert_eq!(runs, [first, then].concat());
    }

    #[test]
    fn a_long_prompt_ends_under_a_stream_of_short_ones() {
        // This one would fit alone only.
        let (serve, _) = beside_a_long_one(&[(1, 64)]);
        assert_eq!(serve.packable_prefill_span(0, 64).unwrap().n_rows, 64);
        let (mut serve, mut prompts) = beside_a_long_one(&[]);
        for slot in [1, 2, 3, 1, 2, 3] {
            prompts.truncate(1);
            prompts.push((slot, vec![1; 48]));
            (serve.prepare_packed_prefill_slot(slot, &prompts[1].1, 64)).unwrap();
            let before = serve.pf_pos[0];
            run(&mut serve, &prompts);
            assert_eq!(serve.pf_pos[0], before + 16);
            assert_eq!(tokens(&mut serve), [(slot, FIRST)]);
            SeqEngine::release(&mut serve, slot);
        }
        // Its last four blocks fill a run, so nothing passes it: 7 runs for 10 blocks.
        prompts[1] = (1, vec![1; 48]);
        (serve.prepare_packed_prefill_slot(1, &prompts[1].1, 64)).unwrap();
        run(&mut serve, &prompts);
        assert_eq!(tokens(&mut serve), [(0, FIRST)]);
    }

    #[test]
    fn a_prompt_that_dropped_rows_starts_over_and_those_blocks_run_alone() {
        let engine = Queue {
            block: Some(16),
            crowded: vec![(0, 1)],
            ..Queue::default()
        };
        let prompts = [(3, 8), (0, 40), (1, 20)].map(|(slot, n)| (slot, vec![1; n]));
        let (mut serve, log) = crowd(engine, &prompts[..1]);
        run(&mut serve, &prompts[..1]);
        let mut ids = [vec![], vec![], vec![], vec![]];
        ids[3].push(tokens(&mut serve)[0].1);
        for turn in 0..8 {
            if turn == 1 {
                for (slot, prompt) in &prompts[1..] {
                    serve
                        .prepare_packed_prefill_slot(*slot, prompt, 64)
                        .unwrap();
                }
            }
            if serve.packable_prefill_span(0, 64).is_some() {
                run(&mut serve, &prompts[1..]);
            }
            let live = (0..4).filter(|&s| !ids[s].is_empty());
            let feeds: Vec<_> = live
                .map(|s| ahead(&serve, s, *ids[s].last().unwrap(), true))
                .collect();
            for (slot, id) in serve.step_batch_ahead(&feeds).unwrap() {
                ids[slot].push(id);
            }
            for (slot, id) in tokens(&mut serve) {
                ids[slot].push(id);
            }
        }
        // The step queued after the first `0:0+40.` has fed slot 0 a token that came of wrong rows.
        assert_eq!(
            *log.lock().unwrap(),
            "3:0+8. f++-0:0+40. 1:0+16 +-f0:0+16 1:16+4. +-f0:16+16 +-0:32+8. +-f+-+-+-"
        );
        for (slot, len) in [(0, 40), (1, 20), (3, 8)] {
            let ids = &ids[slot];
            assert_eq!((ids[0], &ids[1..]), (FIRST, &alone(len, ids.len() - 1)[..]));
        }
        assert_eq!(ids.map(|ids| ids.len()), [4, 6, 0, 9]);
    }

    /// A session's next prompt in the same slot, where the engine takes whole blocks.
    #[test]
    fn a_resume_keeps_whole_blocks_or_nothing() {
        let plain = || Queue {
            block: Some(16),
            ..Queue::default()
        };
        let text: Vec<u32> = (100..200).collect();
        for (rows, kept) in [(16, 16), (17, 0), (32, 32)] {
            let (mut serve, log) = crowd(plain(), &[]);
            request(&mut serve, &log, 0, &text[..rows], false);
            assert_eq!(serve.resume_slot(0, rows), kept, "{rows} rows");
        }
        // The store finds the same rows, and has to know the prompt to keep the next ones.
        let (mut serve, log) = crowd(keeping(4), &[]);
        request(&mut serve, &log, 0, &text[..32], false);
        assert_eq!(serve.resume_slot(0, 32), 0);
    }

    #[test]
    fn a_prompt_that_starts_over_has_no_rows_to_resume() {
        let engine = Queue {
            block: Some(16),
            crowded: vec![(0, 2)],
            ..Queue::default()
        };
        let (mut serve, log) = crowd(engine, &[]);
        let text: Vec<u32> = (100..200).collect();
        request(&mut serve, &log, 0, &text[..16], false);
        assert_eq!(serve.resume_slot(0, 16), 16);
        serve
            .prepare_packed_prefill_slot(0, &text[..48], 64)
            .unwrap();
        run(&mut serve, &[(0, text[..48].to_vec())]);
        assert_eq!(tokens(&mut serve), [], "block 2 dropped rows");
        // The mux sees a prompt at row 0 that had rows to resume, and asks again.
        assert_eq!(serve.resume_slot(0, 16), 0);
    }

    #[test]
    fn a_prompt_that_drops_rows_on_its_own_fails_alone() {
        let engine = Queue {
            block: Some(16),
            broken: vec![(0, 0)],
            ..Queue::default()
        };
        let prompts = [(0, 16), (1, 16)].map(|(slot, n)| (slot, vec![1; n]));
        let (mut serve, _) = crowd(engine, &prompts);
        run(&mut serve, &prompts);
        assert_eq!(tokens(&mut serve), [(1, FIRST)]);
        assert_eq!(serve.prefill_frontier(0), Some(0));
        run(&mut serve, &prompts[..1]);
        let failed = serve.first_tokens().unwrap();
        assert!(matches!(failed[..], [(0, Err(_))]));
        serve.release(0);
        assert!(serve.lone[0].is_empty());
    }

    /// Two prompts of six and five blocks, in runs of four. Both drop rows in the run that they share.
    fn refused_in_one_run(more: Queue) -> (String, Vec<(usize, Result<u32>)>) {
        let engine = Queue {
            block: Some(16),
            refused: vec![(0, 5), (1, 1)],
            ..more
        };
        let prompts = [(0, 96), (1, 80)].map(|(slot, n)| (slot, vec![1; n]));
        let (mut serve, log) = crowd(engine, &[]);
        serve.max_ctx = 128;
        prepare(&mut serve, &prompts);
        let mut firsts = Vec::new();
        while firsts.len() < 2 {
            run(&mut serve, &prompts);
            firsts.extend(serve.first_tokens().unwrap());
        }
        let log = log.lock().unwrap().replace('f', "");
        (log, firsts)
    }

    #[test]
    fn the_blocks_of_a_refused_run_take_narrow_ones_and_the_others_stay() {
        let (log, firsts) = refused_in_one_run(Queue::default());
        // The rest of the second prompt passes the first one, which starts over.
        let before = "0:0+64 0:64+32. 1:0+32 0:0+16 1:32+48. ";
        assert_eq!(log, [before, "0:16+48 0:64+32. 1:0+32 1:32+48. "].concat());
        assert!(matches!(firsts[..], [(0, Ok(FIRST)), (1, Ok(FIRST))]));
    }

    #[test]
    fn a_prompt_known_to_have_lost_rows_starts_over_before_its_end() {
        let engine = Queue {
            block: Some(16),
            refused: vec![(0, 1)],
            early: true,
            ..Queue::default()
        };
        let prompts = [(0, vec![1; 224]), (1, vec![1; 32])];
        let (mut serve, log) = crowd(engine, &[]);
        serve.max_ctx = 256;
        prepare(&mut serve, &prompts[..1]);
        run(&mut serve, &prompts[..1]);
        assert_eq!(serve.prefill_frontier(0), Some(64));
        // The other one waits for the next launch.
        prepare(&mut serve, &prompts[1..]);
        run(&mut serve, &prompts);
        assert_eq!(serve.prefill_frontier(0), Some(0));
        for _ in 0..6 {
            run(&mut serve, &prompts);
        }
        let want = "0:0+64 0:0+32 0:32+32 0:64+32 1:0+32. 0:96+64 0:160+64. ";
        assert_eq!(*log.lock().unwrap(), want);
        assert_eq!(tokens(&mut serve), [(1, FIRST), (0, FIRST)]);
    }

    #[test]
    fn a_block_refused_in_a_narrow_run_too_runs_alone() {
        let crowded = vec![(0, 5)];
        let (log, firsts) = refused_in_one_run(Queue {
            crowded,
            ..Queue::default()
        });
        let before = "0:0+64 0:64+32. 1:0+32 0:0+16 1:32+48. 0:16+48 0:64+32. ";
        let then = "0:0+64 0:64+16 1:0+16 0:80+16. 1:16+16 1:32+48. ";
        assert_eq!(log, [before, then].concat());
        assert!(firsts.iter().all(|f| f.1.is_ok()));

        let broken = vec![(0, 5)];
        let (_, firsts) = refused_in_one_run(Queue {
            broken,
            ..Queue::default()
        });
        let Some((0, Err(e))) = firsts.iter().find(|f| f.1.is_err()) else {
            panic!("{firsts:?}");
        };
        assert!(e.to_string().contains("block 5 of the prompt"), "{e}");
    }

    /// Serve `prompt` in `slot` up to its first token, a step of it included if `steps`. Returns what the
    /// engine did and the rows that were kept.
    fn request(
        serve: &mut CpuServe,
        log: &std::sync::Mutex<String>,
        slot: usize,
        prompt: &[u32],
        steps: bool,
    ) -> (String, usize) {
        log.lock().unwrap().clear();
        let prompts = [(slot, prompt.to_vec())];
        serve.prepare_packed_prefill_slot(slot, prompt, 64).unwrap();
        let mut tries = 0;
        let token = loop {
            tries += 1;
            assert!(tries < 99);
            if serve.packable_prefill_span(slot, 64).is_some() {
                run(serve, &prompts);
            }
            if let [(s, token)] = tokens(serve)[..] {
                break (s, token);
            }
        };
        assert_eq!(token, (slot, FIRST));
        let rows = serve.cached_rows(slot);
        if steps {
            let feeds = [ahead(serve, slot, FIRST, false)];
            serve.step_batch_ahead(&feeds).unwrap();
        }
        serve.release(slot);
        (std::mem::take(&mut *log.lock().unwrap()), rows)
    }

    /// Serve `prompts` until each has `n` tokens. By slot: its tokens, or `None` if it ended in NaN.
    fn drive(
        serve: &mut CpuServe,
        prompts: &[(usize, Vec<u32>)],
        n: usize,
    ) -> Vec<(usize, Option<Vec<u32>>)> {
        for (slot, prompt) in prompts {
            (serve.prepare_packed_prefill_slot(*slot, prompt, 64)).unwrap();
        }
        let mut ids = [const { Vec::new() }; 4];
        let mut done = Vec::new();
        for _ in 0..99 {
            if prompts
                .iter()
                .any(|p| serve.packable_prefill_span(p.0, 64).is_some())
            {
                run(serve, prompts);
            }
            let live = prompts.iter().map(|p| p.0).filter(|&s| !ids[s].is_empty());
            let goes_on = |s: usize| ids[s].len() + 1 < n;
            let feeds: Vec<_> = live
                .map(|s| ahead(serve, s, *ids[s].last().unwrap(), goes_on(s)))
                .collect();
            if !feeds.is_empty() {
                for (slot, id) in serve.step_batch_ahead(&feeds).unwrap() {
                    ids[slot].push(id);
                }
            }
            let mut ended: Vec<_> = serve.take_lost().into_iter().map(|s| (s, None)).collect();
            for (slot, first) in serve.first_tokens().unwrap() {
                match first {
                    Ok(id) => ids[slot].push(id),
                    Err(e) => {
                        assert!(matches!(e, RuntimeError::NotFinite), "{e}");
                        ended.push((slot, None));
                    }
                }
            }
            let full = (0..4).filter(|&s| ids[s].len() == n);
            ended.extend(full.map(|s| (s, Some(ids[s].clone()))));
            for (slot, _) in &ended {
                ids[*slot].clear();
                serve.release(*slot);
            }
            done.extend(ended);
            if done.len() == prompts.len() {
                done.sort_by_key(|d| d.0);
                return done;
            }
        }
        panic!("only {done:?} ended");
    }

    /// The `n` tokens of a prompt of `len` that nothing disturbs.
    fn right(len: u32, n: usize) -> Option<Vec<u32>> {
        Some([&[FIRST], &alone(len, n - 1)[..]].concat())
    }

    #[test]
    fn nan_in_a_step_ends_its_own_request_only() {
        let engine = Queue {
            breaks: vec![(1, 22)],
            ..keeping(4)
        };
        let prompts = [(0, 40), (1, 20), (3, 30)].map(|(slot, n)| (slot, vec![slot as u32; n]));
        let (mut serve, log) = crowd(engine, &[]);
        let want = [(0, right(40, 6)), (1, None), (3, right(30, 6))];
        assert_eq!(drive(&mut serve, &prompts, 6), want);
        assert!(!log.lock().unwrap().contains('!'));
        // The next prompt there waits for nothing, and finds the slot clean.
        log.lock().unwrap().clear();
        let next = [(1, vec![7; 24])];
        assert_eq!(drive(&mut serve, &next, 3), [(1, right(24, 3))]);
        assert!(log.lock().unwrap().starts_with("1! 1:0+24. "));
    }

    #[test]
    fn prompts_that_shared_a_run_with_nan_start_over_alone() {
        let (mut serve, log) = crowd(keeping(8), &[]);
        let mut bad = vec![2; 20];
        bad[3] = POISON;
        let prompts = [(0, vec![1; 40]), (1, bad), (2, vec![3; 16])];
        let want = [(0, right(40, 4)), (1, None), (2, right(16, 4))];
        assert_eq!(drive(&mut serve, &prompts, 4), want);
        let did = log.lock().unwrap().clone();
        // 1 has a run with 0 and one with 2, and then each of them runs without the others.
        let shared = "0:0+40. 1:0+16 0>0 f";
        assert!(did.starts_with(shared), "{did}");
        for run in ["0! ", "1! ", "2! ", "0:0+40. 0>", "1:0+20. ", "2:0+16. "] {
            assert!(did[shared.len()..].contains(run), "{run} in {did}");
        }
        // Only what the second tries left is kept.
        let probe = serve.store_probe().unwrap();
        let kept = |prompt: &[u32]| {
            let key = crate::memory::vmm::PrefixKey::new(prompt, 16);
            probe.try_matched_rows(&key, prompt).unwrap()
        };
        assert_eq!(prompts.each_ref().map(|p| kept(&p.1)), [32, 0, 0]);
    }

    #[test]
    fn a_copy_with_nan_is_used_once() {
        let engine = Queue {
            bad_copies: vec![0],
            ..keeping(4)
        };
        let (mut serve, log) = crowd(engine, &[]);
        let text: Vec<u32> = (100..200).collect();
        request(&mut serve, &log, 0, &text[..40], false);
        let (did, rows) = request(&mut serve, &log, 1, &text[..60], false);
        let twice = "1<0 1:32+28. 1>1 f1! 1:0+60. 1>1 f";
        assert_eq!((&*did, rows), (twice, 0));
        // Nor by a prompt that has no other one.
        let (did, rows) = request(&mut serve, &log, 2, &text[..44], false);
        assert_eq!(rows, 0);
        assert!(did.starts_with("2:0+44. "), "{did}");
    }

    /// A request stops, and the step behind already has a row for it, which computes NaN.
    #[test]
    fn nan_from_the_last_request_of_a_slot_does_not_end_the_next() {
        for beside in [true, false] {
            let engine = Queue {
                breaks: vec![(1, 21)],
                ..keeping(4)
            };
            let first = [(0, vec![1; 8]), (1, vec![2; 20])];
            let (mut serve, log) = crowd(engine, &first);
            run(&mut serve, &first);
            tokens(&mut serve);
            let slots = if beside { 0..2 } else { 1..2 };
            let feeds: Vec<_> = slots.map(|s| ahead(&serve, s, FIRST, true)).collect();
            let ids = serve.step_batch_ahead(&feeds).unwrap();
            serve.release(1);
            log.lock().unwrap().clear();
            let next = [(1, vec![3; 24])];
            (serve.prepare_packed_prefill_slot(1, &next[0].1, 64)).unwrap();
            run(&mut serve, &next);
            if beside {
                let feeds = [ahead(&serve, 0, ids[0].1, true)];
                serve.step_batch_ahead(&feeds).unwrap();
            }
            assert_eq!(tokens(&mut serve), [], "on a slot with NaN");
            assert!(serve.take_lost().is_empty());
            assert_eq!(drive(&mut serve, &next, 4), [(1, right(24, 4))]);
            assert_eq!(log.lock().unwrap().matches("1! ").count(), 1);
        }
    }

    #[test]
    fn a_prompt_that_left_before_its_first_token_leaves_a_slot_to_clean() {
        let prompts = [(0, vec![POISON; 24])];
        let (mut serve, log) = crowd(keeping(4), &prompts);
        run(&mut serve, &prompts);
        serve.release(0);
        let next = [(0, vec![3; 24])];
        assert_eq!(drive(&mut serve, &next, 4), [(0, right(24, 4))]);
        assert_eq!(log.lock().unwrap().matches("0! ").count(), 1);
    }

    #[test]
    fn nan_in_one_request_after_another_is_the_engine() {
        let (mut serve, _) = crowd(keeping(4), &[]);
        let bad = [(0, vec![POISON; 8])];
        for _ in 0..2 {
            for _ in 1..ENGINE_FAULT {
                assert_eq!(drive(&mut serve, &bad, 2), [(0, None)]);
            }
            assert_eq!(drive(&mut serve, &[(1, vec![1; 8])], 2), [(1, right(8, 2))]);
        }
        for _ in 1..ENGINE_FAULT {
            drive(&mut serve, &bad, 2);
        }
        (serve.prepare_packed_prefill_slot(0, &bad[0].1, 64)).unwrap();
        run(&mut serve, &bad);
        assert_eq!(tokens(&mut serve), []);
        run(&mut serve, &bad);
        assert!(serve.first_tokens().unwrap_err().is_fatal());
    }

    fn keeping(places: usize) -> Queue {
        Queue {
            block: Some(16),
            places,
            ..Queue::default()
        }
    }

    #[test]
    fn a_prompt_goes_on_from_a_kept_beginning() {
        let (mut serve, log) = crowd(keeping(4), &[]);
        let text: Vec<u32> = (100..200).collect();
        let (did, rows) = request(&mut serve, &log, 0, &text[..40], true);
        // The copy is queued right behind the prefill, and before the slot's first step.
        assert_eq!((&*did, rows), ("0:0+40. 0>0 f+-", 0));
        // In another slot, with new tokens of its own.
        let (did, rows) = request(&mut serve, &log, 2, &text[..76], false);
        assert_eq!((&*did, rows), ("2<0 2:32+44. 2>1 f", 32));
        let (did, rows) = request(&mut serve, &log, 2, &text[..72], false);
        assert_eq!((&*did, rows), ("2<1 2:64+8. f", 64));
        let want = StoreCounts {
            hits: 2,
            rows: 96,
            saved: 2,
            replaced: 0,
        };
        assert_eq!(serve.take_store_counts(), want);
    }

    #[test]
    fn a_conversation_goes_on_where_its_last_message_was_rewritten() {
        let text: Vec<u32> = (100..200).collect();
        let ask = |serve: &mut CpuServe, log: &std::sync::Mutex<String>, history, last: &[u32]| {
            let prompt = [&text[..history], last].concat();
            serve.expect_history(0, Some(history));
            request(serve, log, 0, &prompt, false)
        };
        // Over the end of a block, and longer than two.
        for (last, runs) in [(20, "0:32+28. "), (50, "0:32+58. ")] {
            let (mut serve, log) = crowd(keeping(4), &[]);
            let (did, _) = ask(&mut serve, &log, 40, &vec![1; last]);
            assert_eq!(did, format!("0:0+32 0>0 {runs}f"));
            let (_, rows) = ask(&mut serve, &log, 60, &[2; 9]);
            assert_eq!(rows, 32, "a last message of {last}");
        }
        // Nothing was rewritten, and the next turn has no messages.
        let (mut serve, log) = crowd(keeping(4), &[]);
        ask(&mut serve, &log, 40, &text[40..60]);
        assert_eq!(request(&mut serve, &log, 1, &text[..80], false).1, 32);
        assert_eq!(request(&mut serve, &log, 0, &text[..80], false).1, 64);
    }

    #[test]
    fn no_whole_block_follows_the_rows_of_a_copy() {
        let (mut serve, log) = crowd(keeping(4), &[]);
        let text: Vec<u32> = (100..200).collect();
        let (did, _) = request(&mut serve, &log, 0, &text[..48], false);
        assert_eq!(did, "0:0+32 0>0 0:32+16. f");
        let (did, rows) = request(&mut serve, &log, 1, &text[..60], false);
        assert_eq!((&*did, rows), ("1<0 1:32+28. 1>1 f", 32));
    }

    #[test]
    fn a_copy_is_queued_before_a_step_that_does_not_wait_for_the_first_token() {
        let (mut serve, log) = crowd(keeping(2), &[]);
        let prompts = [(0, vec![1; 24]), (1, vec![2; 40])];
        let prepare = |serve: &mut CpuServe, p: &(usize, Vec<u32>)| {
            (serve.prepare_packed_prefill_slot(p.0, &p.1, 64)).unwrap()
        };
        prepare(&mut serve, &prompts[0]);
        run(&mut serve, &prompts[..1]);
        tokens(&mut serve);
        prepare(&mut serve, &prompts[1]);
        run(&mut serve, &prompts[1..]);
        let feeds = [ahead(&serve, 0, FIRST, true)];
        serve.step_batch_ahead(&feeds).unwrap();
        // The second step feeds slot 1 too, and nothing was waited for since its prefill.
        assert_eq!(*log.lock().unwrap(), "0:0+24. 0>0 f1:0+40. 1>1 ++-");
    }

    #[test]
    fn a_prompt_that_dropped_rows_goes_back_to_what_it_started_from() {
        let engine = Queue {
            crowded: vec![(1, 3)],
            ..keeping(4)
        };
        let (mut serve, log) = crowd(engine, &[]);
        let text: Vec<u32> = (100..200).collect();
        request(&mut serve, &log, 0, &text[..40], false);
        let (did, rows) = request(&mut serve, &log, 1, &text[..90], false);
        // Block 3 runs alone the second time. The copy of the first try is never used.
        let twice = "1<0 1:32+58. 1>1 f1<0 1:32+16 1:48+16 1:64+26. 1>1 f";
        assert_eq!((&*did, rows), (twice, 32));
        assert_eq!(serve.take_store_counts().saved, 2);
        let (did, _) = request(&mut serve, &log, 2, &text[..90], false);
        assert_eq!(did, "2<1 2:80+10. f");
    }

    #[test]
    fn a_run_ends_where_a_long_shared_beginning_does() {
        let (mut serve, log) = crowd(keeping(4), &[]);
        let with = |user: u32| -> Vec<u32> { (0..1110).chain(user..user + 66).collect() };
        request(&mut serve, &log, 0, &with(10_000), false);
        let (did, rows) = request(&mut serve, &log, 1, &with(20_000), false);
        assert_eq!(rows, 0);
        let end = " 1:1024+64 1:1088+16 1>1 1:1104+64 1>2 1:1168+8. f";
        assert!(did.ends_with(end), "{did}");
        let (did, rows) = request(&mut serve, &log, 0, &with(30_000), false);
        assert_eq!(rows, 1104);
        assert_eq!(did, "0<1 0:1104+64 0>3 0:1168+8. f");
    }

    /// `n` tokens of a prompt of `len` tokens decoded alone.
    fn alone(len: u32, n: usize) -> Vec<u32> {
        let steps = (len..).scan(FIRST, |id, pos| {
            *id = token(pos, *id);
            Some(*id)
        });
        steps.take(n).collect()
    }

    #[test]
    fn slots_join_leave_and_are_reused_while_steps_are_queued() {
        // (slot, prompt length, first step, tokens); slot 1 is reused at the same position.
        let turns = [
            (0, 8, 0, 20),
            (1, 9, 0, 3),
            (1, 9, 4, 6),
            (2, 3, 2, 9),
            (3, 30, 11, 1),
        ];
        for stop_is_known in [false, true] {
            let (mut serve, _) = queue();
            let mut ids: Vec<Vec<u32>> = vec![Vec::new(); turns.len()];
            let mut feed = [None; 5];
            for step in 0..40 {
                for (i, &(slot, len, from, _)) in turns.iter().enumerate() {
                    if from == step {
                        feed[i] = Some(first(&mut serve, slot, len));
                    }
                }
                let live: Vec<_> = (0..turns.len()).filter(|&i| feed[i].is_some()).collect();
                let owes = |i: usize| !stop_is_known || turns[i].3 - ids[i].len() > 1;
                let feeds: Vec<_> = (live.iter())
                    .map(|&i| ahead(&serve, turns[i].0, feed[i].unwrap(), owes(i)))
                    .collect();
                if feeds.is_empty() {
                    continue;
                }
                let got = serve.step_batch_ahead(&feeds).unwrap();
                assert!(!got.is_empty());
                for (slot, id) in got {
                    let i = live.iter().copied().find(|&i| turns[i].0 == slot).unwrap();
                    ids[i].push(id);
                    feed[i] = Some(id);
                    if ids[i].len() == turns[i].3 {
                        feed[i] = None;
                        serve.release(slot);
                    }
                }
            }
            for (&(_, len, _, n), ids) in turns.iter().zip(&ids) {
                assert_eq!(*ids, alone(len as u32, n), "prompt of {len}");
            }
        }
    }

    #[test]
    fn the_next_step_is_queued_before_the_host_waits() {
        let (mut serve, log) = queue();
        let mut id = first(&mut serve, 0, 8);
        for left in (0..4).rev() {
            let feed = ahead(&serve, 0, id, left > 0);
            id = serve.step_batch_ahead(&[feed]).unwrap()[0].1;
        }
        assert_eq!(*log.lock().unwrap(), "pf++-+-+--");
        // Without leave to look ahead, each step is waited for.
        serve.step_batch(&[(0, id)]).unwrap();
        assert!(log.lock().unwrap().ends_with("--+-"));
    }

    #[test]
    fn a_finished_step_is_handed_out_before_the_wait_for_a_first_token() {
        let (mut serve, log) = queue();
        let mut ids = vec![first(&mut serve, 0, 8)];
        let feed = ahead(&serve, 0, ids[0], true);
        ids.push(serve.step_batch_ahead(&[feed]).unwrap()[0].1);
        assert_eq!(*log.lock().unwrap(), "pf++-");

        // Slot 1's prompt ends behind the step in flight, which is the one that answers.
        assert_eq!(serve.prefill_chunk(1, &[1; 9], 64).unwrap(), None);
        let feed = ahead(&serve, 0, ids[1], true);
        let got = serve.step_batch_ahead(&[feed]).unwrap();
        assert_eq!(got.len(), 1);
        ids.push(got[0].1);
        assert_eq!(tokens(&mut serve), [(1, FIRST)]);
        assert_eq!(*log.lock().unwrap(), "pf++-p+-f");

        // The step queued in between has fed slot 1 already.
        let feeds = [
            ahead(&serve, 0, ids[2], true),
            ahead(&serve, 1, FIRST, true),
        ];
        let got = serve.step_batch_ahead(&feeds).unwrap();
        ids.push(got[0].1);
        assert_eq!(ids[1..], alone(8, 3));
        assert_eq!(got[1..], [(1, alone(9, 1)[0])]);

        // Nobody waits for a slot that was given up meanwhile.
        serve.prefill_chunk(2, &[1; 9], 64).unwrap();
        serve.release(2);
        assert!(serve.first_tokens().unwrap().is_empty());
    }

    #[test]
    fn a_prompt_that_ends_while_no_step_is_queued_starts_after_the_host_read_its_token() {
        let (mut serve, log) = queue();
        let mut ids = vec![first(&mut serve, 0, 8)];
        assert_eq!(serve.prefill_chunk(1, &[1; 9], 64).unwrap(), None);
        let feed = ahead(&serve, 0, ids[0], true);
        ids.push(serve.step_batch_ahead(&[feed]).unwrap()[0].1);
        assert_eq!(tokens(&mut serve), [(1, FIRST)]);
        assert_eq!(*log.lock().unwrap(), "pfp++-f");
        let mut late = vec![FIRST];
        while late.len() < 4 {
            let feeds = [
                ahead(&serve, 0, *ids.last().unwrap(), true),
                ahead(&serve, 1, *late.last().unwrap(), true),
            ];
            for (slot, id) in serve.step_batch_ahead(&feeds).unwrap() {
                [&mut ids, &mut late][slot].push(id);
            }
        }
        assert_eq!(ids[1..], alone(8, ids.len() - 1));
        assert_eq!(late[1..], alone(9, 3));
    }

    #[test]
    fn no_step_is_queued_past_the_context() {
        let (mut serve, log) = queue();
        let mut id = first(&mut serve, 0, 62);
        for _ in 62..64 {
            let feed = ahead(&serve, 0, id, true);
            id = serve.step_batch_ahead(&[feed]).unwrap()[0].1;
        }
        assert_eq!(*log.lock().unwrap(), "pf++--");
        let feed = ahead(&serve, 0, id, true);
        assert!(serve.step_batch_ahead(&[feed]).is_err());
    }
}
