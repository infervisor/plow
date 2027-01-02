//! §I Per-model request muxer — slot-oriented continuous-batching engine.
//!
//! Each loaded model has one dispatcher task with a bounded MPSC ingress.
//! The dispatcher holds a fixed-size **slot table** sized to the largest
//! compiled `bucket.batch` in the bundle. Between decode ticks it admits new
//! arrivals from ingress into idle slots — so a fresh request doesn't wait for
//! prior in-flight requests to reach `max_tokens` before its first token.
//!
//! **Loop (async, per tick).**
//!
//! 1. If no live slots: block on `rx.recv().await`; admit the arrival.
//! 2. Non-blocking drain: `try_recv` while there's an idle slot. Update EWMA λ.
//! 3. Pick the covering bucket for `(Decode, live_slots, max seq)` — this is
//!    the bucket ladder responding to **live shape**, re-picked whenever the
//!    slot composition would round up a different rung.
//! 4. `admit()` gates the tick: `Shed` fails every occupied slot (429 to
//!    each waiter); `Now | Defer` proceeds.
//! 5. Run one tick that advances each live slot by one token against the
//!    picked bucket — on the model's dedicated engine thread (GPU) or the
//!    blocking pool (CPU reference). Finished slots (newline / `max_tokens`)
//!    get their `oneshot` fired and are freed.
//! 6. Update metrics; loop.
//!
//! **Streaming.** Each request carries a `ChunkSender` (an mpsc). The mux emits
//! one `Token { id, text }` per produced token, with `text` the *incremental*
//! detokenized delta (the running decode minus what was already sent), and a
//! final `Done { reason }` on stop. Cancellation is implicit: if the HTTP
//! handler drops the receiver, `send()` fails and the slot is freed next tick.
//!
//! **Not here (yet):** true batched exec that fires all live slots in *one*
//! bucket walk (needs per-slot KV routing / a `SAMPLE_BATCH` opcode) — see
//! the design notes.

use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::Instant;

use parking_lot::Mutex;
use rustc_hash::FxHashMap;
use tokio::sync::mpsc;

use crate::asset::{BucketKey, ModelBundle, Phase};
use crate::device::cpu::StreamSet;
use crate::exec::counters::CounterPool;
use crate::exec::indirection::slots as ind_slots;
use crate::exec::oob::{OobChannel, OobMsg};
use crate::memory::streamer::{KvArena, SlotHandle};
use crate::memory::AddressSpace;
use crate::obs::bucket::Family as BucketFamily;
use crate::obs::serving::{Leg, RequestMetrics};
use crate::obs::Metrics;
use crate::sched::admission::LoadEstimator;
use crate::sched::batching::{cold_start_hold_ms, select_bucket};
use crate::sched::multistep::MultiStep;
use crate::sched::rungs::{DecodeRungs, RungController, RungLoad};
use crate::serve::session::{Retention, Seat, SessionTicket};
use crate::serve::stream::{ChunkSender, FinishReason, SpeechFrame, StreamChunk};

use crate::serve::{
    bucket_has_sample_batch, reference_logits_row, sample_vocab, AppState, GenParams, RunObserver,
};
use crate::Result;

mod admission;
mod delivery;

/// Rolling prompt-token prefix hit-rate detector. When a workload exhibits < 5% prefix reuse over
/// a recent window (>= 4,096 prompt tokens), `prefix_pressure` is bypassed so zero-reuse traffic
/// is not throttled to protect an unused cache while `kv_used` still enforces hard VRAM safety.
struct PrefixReuseGate {
    base_computed: u64,
    base_cached: u64,
    active: bool,
}

impl PrefixReuseGate {
    #[cfg(test)]
    fn new() -> Self {
        Self::from_counters(0, 0)
    }

    fn from_counters(base_computed: u64, base_cached: u64) -> Self {
        Self {
            base_computed,
            base_cached,
            active: true,
        }
    }

    fn is_active(&mut self, computed: u64, cached: u64) -> bool {
        const MIN_WINDOW_TOKENS: u64 = 4_096;
        const RESET_WINDOW_TOKENS: u64 = 32_768;
        let dc = computed.saturating_sub(self.base_computed);
        let dh = cached.saturating_sub(self.base_cached);
        let total = dc.saturating_add(dh);
        if total >= MIN_WINDOW_TOKENS {
            self.active = dh.saturating_mul(20) >= total;
            if total >= RESET_WINDOW_TOKENS {
                self.base_computed = computed;
                self.base_cached = cached;
            }
        }
        self.active
    }
}
mod prefill;
mod sampling;
mod speech_depth;
mod tick;

use crate::sched::admission::{reserved_kv_rows, reserved_kv_rows_with_cap, seat, Denied};
pub(crate) use admission::refresh_cached_rows;
use admission::*;
use delivery::*;
use prefill::*;
use sampling::*;
#[cfg(feature = "cuda")]
pub use speech_depth::check_speech_packet;
use speech_depth::*;
use tick::*;

/// Dispatcher config. Cold-path — set once at startup from CLI flags.
#[derive(Clone, Copy, Debug)]
pub struct MuxConfig {
    /// Upper bound on the arrival-rate-driven batch-formation hold (ms) used
    /// only in the cold-start path (empty slot table) — with slots always
    /// draining, the hot path never sleeps.
    pub max_hold_ms: f64,
    /// Latency target (ms) the decode-rung controller admits against, and the
    /// floor under a queued request's TTL. It moves the admission WINDOW and
    /// drops requests that have not started; it never touches a live slot.
    pub slo_ms: f64,
    /// Enable multi-step decode: produce `n` tokens per tick (SGLang overlap
    /// scheduling). Steps scale inversely with batch size — small batches are
    /// host-turnaround-bound so more steps hide the latency.
    pub multi_step: bool,
    /// GPU packet queue depth. `0` = synchronous (no queue), matching current
    /// behavior. Non-zero enables double-buffered work submission via
    /// [`PacketQueue`](crate::exec::queue::PacketQueue) to overlap host
    /// bookkeeping with device launch latency.
    pub queue_depth: usize,
    /// Maximum requests waiting outside the engine slot table. `0` derives a
    /// bound of four full engine batches.
    pub max_queued_requests: usize,
    /// Skip or end the cold-start hold once nothing else is queued or tokenizing.
    pub idle_dispatch: bool,
}

impl Default for MuxConfig {
    fn default() -> Self {
        MuxConfig {
            max_hold_ms: 8.0,
            slo_ms: 250.0,
            multi_step: true,
            queue_depth: 0,
            max_queued_requests: 0,
            idle_dispatch: true,
        }
    }
}

/// `PLOW_PFX_TRACE`: the request's arrival, matched to its prefix attach by prompt.
fn trace_arrival(job: &Job, arrived: Instant) {
    use crate::obs::pfx_trace;
    if !pfx_trace::on() {
        return;
    }
    let session = job.opts.session.as_ref().map(|t| {
        use std::hash::{Hash, Hasher};
        let mut h = rustc_hash::FxHasher::default();
        t.session.hash(&mut h);
        h.finish()
    });
    pfx_trace::emit(pfx_trace::Event::Arrive {
        t: arrived,
        fp: pfx_trace::fingerprint(&job.prompt_ids),
        prompt_len: job.prompt_ids.len() as u32,
        session,
        tenant: job.opts.tenant,
    });
}

/// One request through the mux. Tokens stream out on `respond` as they are
/// produced; `Done`/`Err` terminates the stream. The receiver drives the
/// HTTP handler (SSE frames or a buffered non-streaming response).
pub struct Job {
    /// Tokenized prompt. Encoding happens on the submitting task (the HTTP
    /// handler) — a large prompt must not stall the dispatcher loop, which is
    /// the serialized decode critical path for every live stream.
    pub prompt_ids: Vec<u32>,
    pub gen: GenParams,
    pub arrived: Instant,
    pub respond: ChunkSender,
    pub opts: JobOpts,
}

/// Per-request options beyond the text sampling contract. `Default` is a plain text request.
#[derive(Default)]
pub struct JobOpts {
    pub class: JobClass,
    pub prompt_logprobs: bool,
    /// Stream token ids only: no detokenization, and a consumer that falls behind is parked
    /// (not fed) instead of cut, up to [`PARK_TIMEOUT`].
    pub raw_tokens: bool,
    /// Host-built prefill rows for a speech/audio packet; `None` for text.
    pub speech: Option<Box<SpeechJob>>,
    /// `X-Session-Id`: resume the session's retained rows, and retain this request's.
    pub session: Option<Box<SessionTicket>>,
    /// The voice turn this request serves ([`crate::serve::turns`]).
    pub turn: Option<crate::serve::turns::TurnKey>,
    /// A later turn of a session that already had one: seated ahead of requests opening a
    /// session, until either has waited [`crate::serve::cosched::max_wait`].
    pub continuing: bool,
    /// Whose request this is ([`crate::serve::session::RequestIds::tenant`]): within a class, queued
    /// tenants are seated round-robin ([`Fair`]); `None` is a tenant of its own.
    pub tenant: Option<u64>,
    /// The client's `X-Session-End`: the session's last turn ([`crate::serve::session::RequestIds::session_end`]).
    pub session_end: bool,
    /// [`Fair`]'s start round, set when the job is first ordered in the queue (0: not yet).
    pub(crate) round: u64,
    /// Prefix rows the cache would attach, and the cache generation they were read at.
    pub(crate) cached: Option<(u64, u32)>,
    /// The prompt's prefix-cache block hashes, when the DP router already computed them.
    pub prefix: Option<crate::memory::vmm::PrefixKey>,
    /// Host-tier prefetch already issued for this queued job (`PREFETCH_LOOKAHEAD`).
    pub(crate) prefetched: bool,
    /// Multimodal soft-token rows the prompt's bit-31 ids name (`serve::mm`).
    pub mm: Option<Box<crate::serve::mm::MmJob>>,
    /// P/D prefill job: export the slot's KV image here when it finishes (`serve::pd`).
    pub export: Option<Arc<crate::serve::pd::KvExport>>,
    /// P/D decode job: seat the slot from this image instead of prefilling (`serve::pd`).
    pub import: Option<Box<crate::serve::pd::KvImport>>,
}

/// Queue priority. Orders the waiting queue and serial prefill, and scales the queue TTL.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub enum JobClass {
    /// A user is waiting on this one's whole, short output: an ASR final (end of speech to
    /// transcript is the turn's first deadline).
    Final = 0,
    /// A user is waiting on this one's first output (a stream's first audio).
    Critical = 1,
    #[default]
    Normal = 2,
    /// Yields to everything else, and is superseded if it waits: revisable partial results.
    Bulk = 3,
}

impl JobClass {
    /// Multiple of the queue TTL this class may wait. A bulk result that has queued a tenth of it
    /// has been superseded by the time it would run.
    fn ttl_scale(self) -> f64 {
        match self {
            JobClass::Final | JobClass::Critical | JobClass::Normal => 1.0,
            JobClass::Bulk => 0.1,
        }
    }
}

/// Ends a running multistep quantum early (`GpuEngine::multi_step_sampled_at_most`'s `cut`) when
/// a co-tenant with more urgent work starts waiting for the device (`--co-sched deadline`): an
/// 8-step LLM quantum is 50-100 ms of an ASR final's budget. (Cutting on a new arrival as well
/// measured nothing at c1-c32: adaptive multistep already runs single steps while one is likely.)
#[cfg(feature = "cuda")]
struct QuantumCut {
    turn: Option<(
        Arc<crate::serve::cosched::DeviceTurn>,
        crate::serve::cosched::Due,
    )>,
}
#[cfg(not(feature = "cuda"))]
struct QuantumCut;

#[cfg(feature = "cuda")]
impl QuantumCut {
    fn fire(&self) -> bool {
        self.turn
            .as_ref()
            .is_some_and(|(dt, mine)| dt.outranked_due(*mine))
    }
}

/// How long a critical job keeps deadline urgency: a speech stream past it is sustained by
/// throughput, not by jumping co-tenants for every token.
const CRITICAL_SPAN: std::time::Duration = std::time::Duration::from_millis(1000);

/// Tokens a critical job keeps deadline urgency for however long it has waited: a speech stream's
/// first chunks. Past both this and [`CRITICAL_SPAN`] it is throughput.
const CRITICAL_TOKENS: usize = 48;

/// How long a tick waits for a downstream stage to take a stream's just-produced first-output
/// tokens (stream task, then stage worker: ~0.1-0.3 ms measured) before it goes anyway.
const FIRST_HANDOFF: std::time::Duration = std::time::Duration::from_millis(1);

/// The class of one job's work, for [`crate::serve::cosched::CoSched::Deadline`] outside a voice
/// turn: an ASR final first; then a prompt still owed its first token, or a speech stream's start,
/// is a deadline; decode is throughput; bulk work (partial transcripts) waits.
fn job_urgency(
    class: JobClass,
    step: usize,
    arrived: Instant,
    now: Instant,
) -> crate::serve::cosched::Urgency {
    use crate::serve::cosched::Urgency;
    match class {
        JobClass::Bulk => Urgency::Bulk,
        JobClass::Final => Urgency::Final,
        _ if step == 0 => Urgency::Deadline,
        JobClass::Critical
            if step < CRITICAL_TOKENS || now.saturating_duration_since(arrived) < CRITICAL_SPAN =>
        {
            Urgency::Deadline
        }
        _ => Urgency::Normal,
    }
}

/// When this model's next tick is due on the device ([`crate::serve::cosched::CoSched::Deadline`]):
/// the best-ranked job ([`crate::serve::cosched::Due::rank`]). Jobs outside a voice turn keep the class deadline (the most urgent class,
/// anchored at the oldest first output or ASR final of that class; ongoing work from now). Turn
/// jobs take their stage deadline ([`crate::serve::deadlines`]) from the slot's turn times
/// ([`refresh_turns`]); a queued turn job looks its turn up, the first [`QUEUED_TURN_LOOKUPS`] only (the
/// queue head is all the next tick can admit). Costs come from [`crate::sched::cost`] for
/// `model`, this model's cost-model id.
fn tick_due(
    slots: &[Option<Slot>],
    waiting: &std::collections::VecDeque<(Job, Instant)>,
    model: usize,
    now: Instant,
) -> crate::serve::cosched::Due {
    use crate::sched::cost::{estimate_id, Op};
    use crate::serve::cosched::{Due, Urgency};
    let width = slots.iter().flatten().count();
    let tick = estimate_id(model, Op::DecodeTick { width });
    let legacy = || {
        let live = slots
            .iter()
            .flatten()
            .filter(|s| s.turn.is_none())
            .map(|s| (s.class, s.step, s.arrived));
        live.chain(
            waiting
                .iter()
                .filter(|(j, _)| j.opts.turn.is_none())
                .map(|(j, _)| (j.opts.class, 0, j.arrived)),
        )
    };
    let mut best = legacy()
        .map(|(class, step, arrived)| job_urgency(class, step, arrived, now))
        .min()
        .map(|u| {
            let since = legacy()
                .filter(|&(class, step, arrived)| {
                    (step == 0 || class == JobClass::Final)
                        && job_urgency(class, step, arrived, now) == u
                })
                .map(|(_, _, arrived)| arrived)
                .fold(now, Instant::min);
            Due {
                cost: tick,
                ..Due::from_urgency(u, since)
            }
        });
    let mut ests = None;
    let raw_first = |raw_tokens: bool, speech: Option<&SpeechJob>| {
        raw_tokens
            .then(|| speech.map_or(0, |sp| sp.first_tokens))
            .map(|n| if n == 0 { CRITICAL_TOKENS } else { n })
    };
    let mut tighter = |class: JobClass,
                       raw_first: Option<usize>,
                       step: usize,
                       rows: usize,
                       arrived: Instant,
                       t: &crate::serve::turns::TurnTimes| {
        let e = ests.get_or_insert_with(crate::serve::deadlines::ests);
        let prefill = if rows > 0 {
            estimate_id(model, Op::Prefill { rows })
        } else {
            std::time::Duration::ZERO
        };
        let d = turn_job_due(
            model, class, raw_first, step, prefill, tick, arrived, t, e, now,
        );
        if best.is_none_or(|b| d.rank(now) < b.rank(now)) {
            best = Some(d);
        }
    };
    for s in slots.iter().flatten() {
        if let Some(t) = &s.turn {
            let rows = if s.step == 0 {
                s.prompt_ids.len().saturating_sub(s.pf_pos)
            } else {
                0
            };
            tighter(
                s.class,
                raw_first(s.raw_tokens, s.speech.as_deref()),
                s.step,
                rows,
                s.arrived,
                t,
            );
        }
    }
    for (j, _) in waiting
        .iter()
        .filter(|(j, _)| j.opts.turn.is_some())
        .take(QUEUED_TURN_LOOKUPS)
    {
        if let Some(t) = j
            .opts
            .turn
            .as_ref()
            .and_then(|k| crate::serve::turns::table().times(k))
        {
            tighter(
                j.opts.class,
                raw_first(j.opts.raw_tokens, j.opts.speech.as_deref()),
                0,
                j.prompt_ids.len(),
                j.arrived,
                &t,
            );
        }
    }
    best.unwrap_or_else(|| Due {
        cost: tick,
        ..Due::from_urgency(Urgency::Bulk, now)
    })
}

/// Re-read the turn times of slots whose turn has no first audio yet: later stages (LLM first
/// token, TTS first audio) land in the turn table after admission.
fn refresh_turns(slots: &mut [Option<Slot>]) {
    for s in slots.iter_mut().flatten() {
        if s.turn.is_some_and(|t| t.tts_first_audio.is_none()) {
            if let Some(t) = s
                .turn_key
                .as_ref()
                .and_then(|k| crate::serve::turns::table().times(k))
            {
                s.turn = Some(t);
            }
        }
    }
}

/// Queued turn jobs [`tick_due`] looks up per tick.
const QUEUED_TURN_LOOKUPS: usize = 2;

/// One turn job's stage and `Due`, without model names: an ASR final or partial by class, a
/// speech LM (raw-token stream, `raw_first`: tokens to its first audio) by its first chunk, else
/// an LLM prompt or its decode.
#[allow(clippy::too_many_arguments)]
fn turn_job_due(
    model: usize,
    class: JobClass,
    raw_first: Option<usize>,
    step: usize,
    prefill: std::time::Duration,
    tick: std::time::Duration,
    arrived: Instant,
    t: &crate::serve::turns::TurnTimes,
    e: &crate::serve::deadlines::Ests,
    now: Instant,
) -> crate::serve::cosched::Due {
    use crate::serve::deadlines::{claim_stage, partial, stage_cost, stage_due};
    use crate::serve::turns::Stage;
    let (stage, since) = match class {
        JobClass::Bulk => return partial(arrived, stage_cost(Stage::AsrFinal, prefill, tick, e)),
        JobClass::Final => (Stage::AsrFinal, arrived),
        _ if raw_first.is_some_and(|n| step < n) => (Stage::TtsFirst, arrived),
        _ if raw_first.is_some() => (Stage::TtsStream, now),
        _ if step == 0 => (Stage::LlmFirst, arrived),
        _ => (Stage::LlmDecode, now),
    };
    claim_stage(stage, model);
    stage_due(stage, t, e, stage_cost(stage, prefill, tick, e), since)
}

/// How often a dispatcher re-reads its engine's KV admission budget from device memory.
#[cfg(feature = "cuda")]
const KV_BUDGET_REFRESH: std::time::Duration = std::time::Duration::from_millis(50);

/// How long a consumer that stopped reading may hold its slot parked before the request is cut.
const PARK_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(5);

type HeldToken = (
    u32,
    String,
    Option<Box<crate::text::logprobs::TokenLogprobs>>,
    Option<SpeechFrame>,
);

/// A request whose prefill splices host rows over prompt positions (`EmbedOverlayBf16`: the
/// packet's `in.encoder_overlay` / `in.encoder_overlay_index`) and whose decode embedding may
/// offset a learned position by a per-slot base (`EmbedPosBf16`: `in.pos_base`).
///
/// Both packet ops index their inputs by LAUNCH row, and the overlay is one global tensor: every
/// prefill launch rewrites it for the rows it carries (serial: one chunk; packed: every member's
/// rows at their launch offsets), and decode runs the plain launch (launch row == slot).
///
/// Packed prefill runs `prompt_ids[..n - 1]` and embeds the last prompt row through the decode
/// program (`EmbedPosBf16` at `pos_base`), so when an overlay covers that row, `prompt_ids[n - 1]`
/// must be the token whose decode embedding the overlay row is.
#[derive(Default)]
pub struct SpeechJob {
    pub batch_delivery: bool,
    /// Retain completed depth outputs for a downstream streaming packet stage.
    pub device_frames: bool,
    /// Packet-declared v1: prompt inputs are token IDs, finalized overlays and frame codes.
    pub slot_prefix_reuse: bool,
    /// `[rows][hidden]` f32, one row per entry of `overlay_pos`.
    pub overlay: Vec<f32>,
    /// Absolute prompt position each overlay row replaces, strictly increasing.
    pub overlay_pos: Vec<u32>,
    /// Written to `in.pos_base[slot]` once the prompt is prefilled (decode position base).
    pub pos_base: Option<u32>,
    /// Classifier-free guidance: the request also runs unconditionally on the partner slot
    /// (owner + 1), and each token is drawn from the combined logits on the host.
    pub cfg: Option<CfgJob>,
    /// A voice turn's stream: tokens its first audio renders from. Its ticks are the turn's first
    /// audio until then and stream decode after, so the first render outranks them (0: unknown).
    pub first_tokens: usize,
    /// A stateful-codec stream's first audible audio (`None`: `first_tokens` only). Until it is
    /// heard, the tick that brings the job to the frame count its next downstream step waits for
    /// hands the device to that step, as crossing `first_tokens` does once: the first steps can
    /// render onset silence only.
    pub first_audio: Option<Arc<FirstAudio>>,
    /// A depth-stage packet (`tts.depth_lm.v1`): each step's token comes from the packet's depth
    /// stage, which also samples the frame's codes ([`StreamChunk::Token::frame`]).
    pub depth: Option<DepthJob>,
    /// Fills `overlay` (and the CFG member's `uncond_overlay`), and the prompt's frame rows (their
    /// tokens in the given prompt ids and the partner's, their `frame_codes`), on the engine
    /// thread before the first prefill chunk: an encoder launched beside running decode steps
    /// waits behind their persistent kernels at every one of its launches.
    pub encode: Option<SpeechEncode>,
    /// `[rows][frame_codes_per_row]` codes of the prompt's frame rows (`in.frame_codes`, the
    /// `EmbedFrameBf16` prompt input), zeros elsewhere, staged per prefill chunk for both CFG
    /// members; empty = no frame rows. Past its end every row's codes are zero.
    pub frame_codes: Vec<u32>,
    pub frame_codes_per_row: usize,
    /// Dual-stream rows: decode step `s` feeds text token `.0[s]` (then `.1`) instead of its last
    /// output; the frame's codes come from the depth stage.
    pub feed: Option<(Vec<u32>, u32)>,
    /// Maya 2: a cloned speaker's depth memory, `[layers][hidden]` (`None`: the null speaker's).
    pub maya2_memory: Option<std::sync::Arc<[f32]>>,
}

/// Written by a speech stream's task, read by the decode loop: see [`SpeechJob::first_audio`].
#[derive(Debug)]
pub struct FirstAudio {
    heard: std::sync::atomic::AtomicBool,
    next: std::sync::atomic::AtomicU32,
    frame_budget: Option<Box<FrameBudget>>,
}

impl FirstAudio {
    /// Its first downstream step waits for `next` frames.
    pub fn new(next: usize) -> Self {
        Self {
            heard: false.into(),
            next: u32::try_from(next).unwrap_or(u32::MAX).into(),
            frame_budget: None,
        }
    }

    pub fn track_playback(mut self, active: bool, frame_samples: usize, sample_rate: u32) -> Self {
        self.frame_budget = FrameBudget::for_stream(active, frame_samples, sample_rate);
        self
    }

    pub fn frame_budget(&self) -> Option<&FrameBudget> {
        self.frame_budget.as_deref()
    }

    pub fn heard(&self) -> bool {
        self.heard.load(Ordering::Acquire)
    }

    /// Audible audio is out (or the stream stopped stepping): no more handoffs.
    pub fn hear(&self) {
        self.heard.store(true, Ordering::Release);
    }

    pub fn next(&self) -> usize {
        self.next.load(Ordering::Acquire) as usize
    }

    pub fn set_next(&self, frames: usize) {
        // A nonempty prompt leaves fewer than u32::MAX generated packet rows.
        self.next
            .store(u32::try_from(frames).unwrap_or(u32::MAX), Ordering::Release);
    }
}

#[derive(Debug)]
pub struct FrameBudget {
    clock: Instant,
    period_ns: u64,
    deadline_ns: std::sync::atomic::AtomicU64,
}

impl FrameBudget {
    pub fn for_stream(active: bool, frame_samples: usize, sample_rate: u32) -> Option<Box<Self>> {
        active.then(|| {
            let period =
                std::time::Duration::from_secs_f64(frame_samples as f64 / sample_rate as f64);
            Box::new(Self {
                clock: Instant::now(),
                period_ns: period.as_nanos().min(u64::MAX as u128) as u64,
                deadline_ns: 0.into(),
            })
        })
    }

    pub fn set_playback_deadline(&self, end: Instant, reserve: std::time::Duration) {
        let at = end.checked_sub(reserve).unwrap_or(self.clock);
        let ns = at
            .saturating_duration_since(self.clock)
            .as_nanos()
            .min(u64::MAX as u128) as u64;
        self.deadline_ns.store(ns.max(1), Ordering::Release);
    }

    fn frame_budget_ms(&self) -> Option<f64> {
        let period = self.period_ns;
        if period == 0 {
            return None;
        }
        let deadline = self.deadline_ns.load(Ordering::Acquire);
        let ns = if deadline == 0 {
            period
        } else {
            deadline.saturating_sub(self.clock.elapsed().as_nanos().min(u64::MAX as u128) as u64)
        };
        Some(ns as f64 / 1e6)
    }
}

/// After a tick that left a first-output slot with `n` tokens: whether its downstream first
/// output is due now (the decode loop then hands it the device), updating `first_out` and the
/// tokens at its last handoff.
fn first_handoff(
    speech: Option<&SpeechJob>,
    n: usize,
    first_out: &mut bool,
    last: &mut usize,
) -> bool {
    match speech {
        Some(SpeechJob {
            first_audio: Some(fa),
            ..
        }) => {
            *first_out = !fa.heard();
            // Once per codec-step boundary: a delayed stream task does not re-hand at every tick.
            let next = fa.next();
            let due = *first_out && n >= next && next > *last;
            if due {
                *last = next;
            }
            due
        }
        sp => {
            *first_out = sp.is_some_and(|sp| n < sp.first_tokens);
            !*first_out
        }
    }
}

pub type SpeechEncode =
    Box<dyn FnOnce(&mut SpeechJob, &mut [u32]) -> std::result::Result<(), String> + Send>;

/// One request's depth-stage sampling, and its class -> token map.
#[derive(Clone, Copy, Debug)]
pub struct DepthJob {
    pub seed: u64,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: u32,
    pub ras_temperature: f32,
    pub ras_top_p: f32,
    /// HF repetition penalty on the backbone class (the Breeze sampler; 1.0 = none).
    pub repetition_penalty: f32,
    /// CFG scale s of a [`CfgJob`] pair sampled in the depth stage: `u + s (c - u)` for the
    /// backbone class and every codebook (the host draws nothing).
    pub cfg_scale: Option<f32>,
    /// Token of class `c < stop_class`: `semantic_base + c`; the stop class emits `stop_token`.
    pub semantic_base: u32,
    pub stop_class: u32,
    pub stop_token: u32,
    /// Maya 2: the host cb0 controller's plan for this piece (the backbone class is drawn on the
    /// host; the fields above sample nothing).
    pub maya2: Option<crate::tts::maya2::Plan>,
}

impl DepthJob {
    #[cfg(feature = "cuda")]
    fn row(
        &self,
        slot: usize,
        hidden_row: u32,
        step: usize,
        uncond_row: Option<u32>,
    ) -> crate::exec::gpu::FishRow {
        crate::exec::gpu::FishRow {
            cfg: self.cfg_scale.zip(uncond_row),
            slot,
            hidden_row,
            seed: self.seed,
            step: step as u32,
            temperature: self.temperature,
            top_p: self.top_p,
            top_k: self.top_k,
            ras_temperature: self.ras_temperature,
            repetition_penalty: self.repetition_penalty,
            ras_top_p: self.ras_top_p,
        }
    }

    /// The step's token and, unless it stops, the frame's codes.
    fn token(&self, codes: &[u32]) -> (u32, Option<SpeechFrame>) {
        if codes[0] >= self.stop_class {
            (self.stop_token, None)
        } else {
            (
                self.semantic_base + codes[0],
                Some(SpeechFrame::from(Box::<[u32]>::from(codes))),
            )
        }
    }
}

/// The unconditional member of a CFG pair and the guided sampling chain.
pub struct CfgJob {
    /// The unconditional member's prefill rows, at `SpeechJob::overlay_pos`.
    pub uncond_overlay: Vec<f32>,
    pub params: crate::text::sample::CfgParams,
    /// Penalty history ahead of the generated tokens (the reference counts its BOS).
    pub history: Vec<u32>,
    /// `None` = greedy guided decoding.
    pub seed: Option<u64>,
    /// The unconditional member's own prompt (ids and overlay positions) when it differs from the
    /// owner's (Breeze drops the instruction); empty = the owner's.
    pub uncond_ids: Vec<u32>,
    pub uncond_overlay_pos: Vec<u32>,
}

/// A CFG owner's host state: its draws and reused logits buffers.
struct CfgRun {
    rng: Option<crate::text::sample::SplitMix>,
    /// The partner's prefill frontier on the packed route (the owner's is `Slot::pf_pos`).
    partner_pf: usize,
    cond: Vec<f32>,
    uncond: Vec<f32>,
    scratch: Vec<f32>,
    /// The engine holds this pair's penalty history: its draws run on the device.
    dev_seeded: bool,
    /// A depth-stage pair: the unconditional member's terminal hidden row (bf16 bytes), saved
    /// before the owner's prefill overwrites `act.hn`.
    uncond_hidden: Vec<u8>,
}

/// Handle to a per-model dispatcher — cheap to clone (wraps a Sender).
#[derive(Clone)]
pub struct ModelMux {
    tx: mpsc::Sender<MuxMsg>,
    retiring: Arc<std::sync::atomic::AtomicBool>,
    completed: Arc<std::sync::atomic::AtomicBool>,
    metrics: Arc<Metrics>,
    /// Preempt request flag, checked by the dispatcher at every loop top —
    /// the ONLY signal that reaches it while a full slot table keeps it away
    /// from the message channel (see [`ModelMux::preempt`]).
    preempt: Arc<std::sync::atomic::AtomicBool>,
    preempt_notify: Arc<tokio::sync::Notify>,
    /// A non-bulk job was sent: a dispatcher waiting for its device turn (`--co-sched deadline`)
    /// re-queues with its new most urgent work instead of the `Due` it queued with.
    arrival_notify: Arc<tokio::sync::Notify>,
    /// Requests past model lookup whose job is not on `tx` yet (still tokenizing).
    ingress: Arc<Ingress>,
    /// Set by [`ModelMux::preempt`] and never cleared: held work submitting later fails retryably.
    preempted: Arc<std::sync::atomic::AtomicBool>,
    /// Requests that may wait outside the slot table (`--serve-max-queued-requests`), counted by
    /// `metrics.queued_requests` from submit until the job is seated or leaves.
    queue_cap: usize,
    /// The engine prefix cache's block rows (0: no prefix cache), for [`Self::prefix_key`].
    prefix_block_rows: u32,
    mapped_rows: bool,
    /// True only when the engine supports static slot-prefix resume (session `row_keys` needed).
    slot_resume_supported: bool,
    /// Armed by the dispatcher's CoDel sustained-sojourn guard under prolonged queue overload.
    overload_shed: Arc<std::sync::atomic::AtomicBool>,
}

/// Channel room past [`ModelMux::queue_cap`] jobs, for control messages.
const CONTROL_SLACK: usize = 8;

/// What a request submitting to a preempted mux is told (503-class).
pub const PREEMPTED: &str = "model preempted — retry";

/// Requests past model lookup; the last to leave wakes a gracefully draining dispatcher.
#[derive(Default)]
struct Ingress {
    count: std::sync::atomic::AtomicUsize,
    idle: tokio::sync::Notify,
}

impl Ingress {
    fn enter(&self) {
        self.count.fetch_add(1, Ordering::Relaxed);
    }

    fn leave(&self) {
        if self.count.fetch_sub(1, Ordering::AcqRel) == 1 {
            self.idle.notify_one();
        }
    }

    fn pending(&self) -> usize {
        self.count.load(Ordering::Acquire)
    }
}

/// Holds one count in [`ModelMux::ingress`] until dropped.
pub struct IngressGuard<'a>(&'a Ingress);

/// [`IngressGuard`] that outlives the borrow: a request that works before it submits (an ASR
/// encode) holds it, so a graceful drain waits for its job instead of closing on it. A preempt
/// does not wait for it; the job's later submission fails with [`PREEMPTED`].
pub struct OwnedIngress(Arc<Ingress>);

impl Drop for OwnedIngress {
    fn drop(&mut self) {
        self.0.leave();
    }
}

impl Drop for IngressGuard<'_> {
    fn drop(&mut self) {
        self.0.leave();
    }
}

/// Internal messages to the dispatcher: jobs or control signals.
enum MuxMsg {
    Job(Job, Instant),
    /// Graceful drain: stop admitting new requests, finish in-flight slots,
    /// then signal completion through the oneshot.
    Drain(tokio::sync::oneshot::Sender<()>),
}

pub enum SubmitError {
    Full(Job),
    Closed(Job),
}

/// Per-dispatcher engine health, driven by the device faults a tick surfaces.
///
/// Only [`crate::DeviceErrorInfo`] faults move this — the CPU reference path
/// never produces one, so it can never misfire there — and only `Dead` gates
/// anything: a fatal fault means the device context is poisoned for good, so
/// the dispatcher fails its live slots once and rejects every later arrival
/// up front (a fatal `DeviceFault`, mapping to 503) instead of dispatching
/// into the dead context and flooding the log. `Degraded` counts consecutive
/// non-fatal faulted ticks; a clean tick resets it.
enum EngineHealth {
    Healthy,
    Degraded { consecutive_failures: u32 },
    Dead(crate::DeviceErrorInfo),
}

/// Pure transition function (free-standing for tests): `Dead` is terminal,
/// a fatal fault is `Dead`, a non-fatal fault bumps `Degraded`, and a clean
/// tick resets to `Healthy`.
fn advance_health(health: EngineHealth, fault: Option<crate::DeviceErrorInfo>) -> EngineHealth {
    if let EngineHealth::Dead(_) = health {
        return health;
    }
    match fault {
        Some(f) if f.fatal => EngineHealth::Dead(f),
        Some(_) => EngineHealth::Degraded {
            consecutive_failures: match health {
                EngineHealth::Degraded {
                    consecutive_failures,
                } => consecutive_failures + 1,
                _ => 1,
            },
        },
        None => EngineHealth::Healthy,
    }
}

/// A fatal fault overrides an earlier recoverable fault in the same tick.
#[cfg(any(feature = "cuda", feature = "hsa", feature = "cpu"))]
fn note_fault(tick_fault: &mut Option<crate::DeviceErrorInfo>, err: &crate::RuntimeError) {
    if tick_fault.is_none() || (err.is_fatal() && tick_fault.as_ref().is_some_and(|f| !f.fatal)) {
        *tick_fault = err.device_fault().cloned();
    }
}

/// Per-slot copy of a batch error for fan-out to every affected waiter: a
/// typed device fault stays typed (its fatality drives the 503 mapping);
/// anything else degrades to the stringified `Msg` as before.
#[allow(dead_code)]
pub(super) fn fanout_err(err: &crate::RuntimeError, msg: &str) -> crate::RuntimeError {
    match err.device_fault() {
        Some(info) => crate::RuntimeError::DeviceFault { info: info.clone() },
        None => crate::RuntimeError::Msg(msg.to_string()),
    }
}

#[cfg(any(feature = "cuda", feature = "hsa", feature = "cpu", test))]
fn decode_feed_extent(feeds: &[(usize, u32)]) -> Option<usize> {
    feeds.iter().map(|&(slot, _)| slot + 1).max()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct DecodeProgress {
    extent: usize,
    steps: std::num::NonZeroUsize,
    /// A plain decode launch ran them (not a prefill launch they rode, nor a speculative verify).
    plain: bool,
}

#[cfg(any(feature = "cuda", feature = "hsa", feature = "cpu", test))]
fn completed_decode(feeds: &[(usize, u32)], steps: usize) -> Option<DecodeProgress> {
    Some(DecodeProgress {
        extent: decode_feed_extent(feeds)?,
        steps: std::num::NonZeroUsize::new(steps)?,
        plain: true,
    })
}

impl ModelMux {
    /// Whether this engine uses static slot-prefix retention (otherwise `SessionTicket::keys` is unused).
    #[inline]
    pub fn slot_resume_supported(&self) -> bool {
        self.slot_resume_supported
    }
    pub(crate) fn mapped_rows(&self) -> bool {
        self.mapped_rows
    }

    pub(crate) fn retire(&self) {
        self.retiring.store(true, Ordering::Release);
    }

    pub(crate) fn retiring(&self) -> bool {
        self.retiring.load(Ordering::Acquire)
    }

    /// Whether any request is queued, tokenizing or holding an engine slot.
    pub fn in_flight(&self) -> bool {
        self.ingress.pending() > 0
            || self.metrics.queued_requests.load(Ordering::Relaxed) > 0
            || self.metrics.slots_active.load(Ordering::Relaxed) > 0
    }

    pub fn ingress_owned(&self) -> OwnedIngress {
        self.ingress.enter();
        OwnedIngress(Arc::clone(&self.ingress))
    }

    /// Count a request as pending before it tokenizes; hand the guard to `submit_arrived`.
    pub fn ingress(&self) -> IngressGuard<'_> {
        self.ingress.enter();
        IngressGuard(&self.ingress)
    }

    /// [`Self::preempt`] has run: this dispatcher is gone or going, and serves nothing more.
    pub fn preempted(&self) -> bool {
        self.preempted.load(Ordering::Acquire)
    }

    /// The dispatcher has exited (a drain finished).
    pub fn is_closed(&self) -> bool {
        self.tx.is_closed()
    }

    /// `prompt`'s prefix-cache block hashes, for [`JobOpts::prefix`]: hashed on the caller's
    /// thread, they serve cache-aware admission and the attach without hashing on the dispatcher.
    pub fn prefix_key(&self, prompt: &[u32]) -> Option<crate::memory::vmm::PrefixKey> {
        (self.prefix_block_rows > 0)
            .then(|| crate::memory::vmm::PrefixKey::new(prompt, self.prefix_block_rows))
    }

    /// Requests submitted and not yet in an engine slot.
    pub fn pending(&self) -> usize {
        self.metrics.queued_requests.load(Ordering::Relaxed) as usize
    }

    /// Submit a job. Returns immediately; the caller awaits the stream.
    pub(crate) fn metrics(&self) -> &Arc<Metrics> {
        &self.metrics
    }

    pub fn submit(&self, job: Job) -> std::result::Result<(), SubmitError> {
        let arrived = job.arrived;
        self.submit_arrived(job, arrived, None)
    }

    /// Automatic CoDel sustained-sojourn backpressure: when the standing queue has stayed deeply
    /// overloaded, shed excess arrivals with HTTP 429 + `Retry-After: 1` so a load balancer can
    /// spill them and in-flight requests keep healthy TTFT and prefix-cache hits.
    fn overload_shedding(&self, is_import: bool) -> bool {
        !is_import && self.overload_shed.load(Ordering::Relaxed)
    }

    /// Counts one request against [`Self::queue_cap`]; `false` (nothing counted) when it is full.
    fn reserve_queue(&self) -> bool {
        let queued = &self.metrics.queued_requests;
        let mut n = queued.load(Ordering::Relaxed);
        while n < self.queue_cap as u64 {
            match queued.compare_exchange_weak(n, n + 1, Ordering::AcqRel, Ordering::Relaxed) {
                Ok(_) => return true,
                Err(now) => n = now,
            }
        }
        false
    }

    pub fn submit_arrived(
        &self,
        job: Job,
        arrived: Instant,
        ingress: Option<IngressGuard<'_>>,
    ) -> std::result::Result<(), SubmitError> {
        // A P/D decode leg continues a request its prefill rank already counted.
        if job.opts.import.is_none() {
            Metrics::inc(&self.metrics.requests);
        }
        if self.overload_shedding(job.opts.import.is_some()) {
            crate::serve::pd::refuse(&job, &self.metrics.rejected);
            Metrics::inc(&self.metrics.shed_queue);
            return Err(SubmitError::Full(job));
        }
        if !self.reserve_queue() {
            crate::serve::pd::refuse(&job, &self.metrics.rejected);
            return Err(if self.tx.is_closed() {
                SubmitError::Closed(job)
            } else {
                SubmitError::Full(job)
            });
        }
        let urgent = job.opts.class != JobClass::Bulk;
        trace_arrival(&job, arrived);
        match self.tx.try_send(MuxMsg::Job(job, arrived)) {
            Ok(()) => {
                // Released only once the job is on the channel: a graceful drain held by this
                // request must find the job when the count reaches zero, not an empty queue.
                drop(ingress);
                if urgent {
                    self.arrival_notify.notify_one();
                }
                Ok(())
            }
            Err(mpsc::error::TrySendError::Full(MuxMsg::Job(job, _))) => {
                self.metrics.queued_requests.fetch_sub(1, Ordering::Relaxed);
                crate::serve::pd::refuse(&job, &self.metrics.rejected);
                Err(SubmitError::Full(job))
            }
            Err(mpsc::error::TrySendError::Closed(MuxMsg::Job(job, _))) => {
                self.metrics.queued_requests.fetch_sub(1, Ordering::Relaxed);
                crate::serve::pd::refuse(&job, &self.metrics.rejected);
                Err(SubmitError::Closed(job))
            }
            Err(_) => unreachable!(),
        }
    }

    pub(crate) fn wake_import(&self) {
        self.arrival_notify.notify_one();
    }

    /// As [`Self::submit`], but a full ingress queue waits for room instead of failing: for a front
    /// that bounds its own requests in flight.
    pub async fn submit_wait(&self, job: Job) -> std::result::Result<(), SubmitError> {
        let arrived = job.arrived;
        self.submit_wait_arrived(job, arrived, None).await
    }

    pub(crate) async fn submit_wait_arrived(
        &self,
        job: Job,
        arrived: Instant,
        ingress: Option<IngressGuard<'_>>,
    ) -> std::result::Result<(), SubmitError> {
        if job.opts.import.is_none() {
            Metrics::inc(&self.metrics.requests);
        }
        if self.preempted() || self.tx.is_closed() {
            crate::serve::pd::refuse(&job, &self.metrics.rejected);
            return Err(SubmitError::Closed(job));
        }
        if (job.opts.export.is_some() || job.opts.import.is_some())
            && self.overload_shedding(job.opts.import.is_some())
        {
            crate::serve::pd::refuse(&job, &self.metrics.rejected);
            Metrics::inc(&self.metrics.shed_queue);
            return Err(SubmitError::Full(job));
        }
        let mut job = job;
        loop {
            if self.preempted() || self.tx.is_closed() {
                crate::serve::pd::refuse(&job, &self.metrics.rejected);
                return Err(SubmitError::Closed(job));
            }
            if self.reserve_queue() {
                let urgent = job.opts.class != JobClass::Bulk;
                trace_arrival(&job, arrived);
                match self.tx.try_send(MuxMsg::Job(job, arrived)) {
                    Ok(()) => {
                        drop(ingress);
                        if urgent {
                            self.arrival_notify.notify_one();
                        }
                        return Ok(());
                    }
                    Err(mpsc::error::TrySendError::Full(MuxMsg::Job(returned, _))) => {
                        self.metrics.queued_requests.fetch_sub(1, Ordering::Relaxed);
                        job = returned;
                    }
                    Err(mpsc::error::TrySendError::Closed(MuxMsg::Job(returned, _))) => {
                        self.metrics.queued_requests.fetch_sub(1, Ordering::Relaxed);
                        crate::serve::pd::refuse(&returned, &self.metrics.rejected);
                        return Err(SubmitError::Closed(returned));
                    }
                    Err(_) => unreachable!(),
                }
            }
            tokio::select! {
                _ = self.tx.closed() => {
                    crate::serve::pd::refuse(&job, &self.metrics.rejected);
                    return Err(SubmitError::Closed(job));
                }
                _ = tokio::time::sleep(std::time::Duration::from_millis(2)) => {}
            }
        }
    }

    /// Initiate graceful drain: no new requests accepted, all live slots run to
    /// completion. Returns when every in-flight slot has finished. Use before
    /// `Registry::unload` to avoid mid-generation errors.
    pub async fn drain(&self) {
        let _ = self.drain_fenced().await;
    }

    pub(crate) async fn drain_fenced(&self) -> bool {
        let (tx, rx) = tokio::sync::oneshot::channel();
        let _ = self.tx.send(MuxMsg::Drain(tx)).await;
        rx.await.is_ok() || self.completed.load(Ordering::Acquire)
    }

    /// Preemptive drain: close EVERY live stream now — `Done` with
    /// [`FinishReason::Preempted`] and the usage so far — and free the slots,
    /// instead of letting generations run out. Bounds an S1 switch's drain
    /// phase at ~one tick where a graceful [`Self::drain`] is O(max_tokens ×
    /// service_ms) — a 2048-token slot at 40 ms/token is an 82 s wait.
    /// Returns when the dispatcher has exited.
    pub async fn preempt(&self) {
        let _ = self.preempt_fenced().await;
    }

    pub(crate) async fn preempt_fenced(&self) -> bool {
        self.preempted.store(true, Ordering::Release);
        self.preempt.store(true, Ordering::Release);
        self.preempt_notify.notify_one();
        // The Drain message wakes a dispatcher blocked on recv (idle path)
        // and carries the completion signal; the flag is what the tick loop
        // sees when a full slot table keeps it off the channel.
        let (tx, rx) = tokio::sync::oneshot::channel();
        let _ = self.tx.send(MuxMsg::Drain(tx)).await;
        rx.await.is_ok() || self.completed.load(Ordering::Acquire)
    }
}

/// One live request occupying a slot in the engine.
struct Slot {
    /// KV output token reservation cap applied at admission (e.g. 256 normal, 64 soft).
    output_cap: u32,
    telemetry: Option<RequestMetrics>,
    prompt_ids: Vec<u32>,
    out_ids: Vec<u32>,
    gen: GenParams,
    respond: TickSender,
    /// Incremental-detokenize window (TGI scheme): `prefix_offset..read_offset`
    /// is the last emitted token span; each new token decodes only
    /// `out_ids[prefix_offset..]` (O(window), not O(total)) and streams the
    /// byte delta past the prefix decode.
    prefix_offset: usize,
    read_offset: usize,
    executed: usize,
    step: usize,
    #[cfg_attr(
        not(any(feature = "hsa", feature = "cpu", feature = "cuda")),
        allow(dead_code)
    )]
    draw_history: crate::serve::SeededHistory,
    /// Its prompt is in, and the engine still owes the first token: `SeqEngine::first_tokens`.
    first_due: bool,
    /// GPU-path prefill frontier: prompt tokens consumed so far by
    /// `prefill_chunk`. `step == 0 && pf_pos < prompt_ids.len()` = mid-prefill.
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pf_pos: usize,
    /// Prompt tokens the engine served from the prefix cache for this
    /// sequence (GPU path, `PLOW_VMM_PREFIX=1`); 0 = cold. Reported as
    /// OpenAI `usage.prompt_tokens_details.cached_tokens`.
    cached_tokens: usize,
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    slot_prefix_keys: Option<(u64, Vec<u64>)>,
    /// KV arena handle held for this slot's lifetime. `None` when the bundle
    /// has no `KvPaging` (test bundles / models without attention).
    kv: Option<SlotHandle>,
    /// When the request was handed to the dispatcher ([`Job::arrived`]). Read
    /// only by the §TTFT breakdown (`PLOW_TTFT_LOG=1`), to charge the interval
    /// between submit and the tick that actually prefills it — which today only
    /// the gfx950 arm does.
    #[cfg_attr(not(feature = "hsa"), allow(dead_code))]
    arrived: Instant,
    /// Tail of the text streamed so far, for OpenAI `stop` matching. Only the
    /// last `max(stop)` bytes are kept — a stop sequence can straddle token
    /// boundaries, so matching per-delta would miss it, and keeping the whole
    /// answer to scan it would be O(n^2) over a long generation.
    stop_tail: String,
    /// Bytes withheld from the client because they are a proper prefix of a stop string and
    /// the rest of it may still be generated. Released once a later token proves otherwise.
    stop_pending: String,
    class: JobClass,
    raw_tokens: bool,
    /// The voice turn's times ([`tick_due`]), refreshed by [`refresh_turns`] until its first audio.
    turn: Option<crate::serve::turns::TurnTimes>,
    turn_key: Option<crate::serve::turns::TurnKey>,
    speech: Option<Box<SpeechJob>>,
    /// Its downstream first output has not been handed off yet: set while `speech.first_tokens`
    /// tokens are still to come, or until `speech.first_audio` is heard.
    first_out: bool,
    /// Tokens out at its last first-audio handoff.
    first_handoff: usize,
    /// Set on the owner of a CFG pair; its partner slot (owner + 1) stays `None` in the table
    /// and is reserved while the owner lives (see [`slot_free`]).
    cfg: Option<Box<CfgRun>>,
    /// Chunks produced while the consumer's channel was full, oldest first. A parked slot is
    /// not fed; see [`flush_parked`].
    held: Vec<HeldToken>,
    held_finish: Option<FinishReason>,
    parked_at: Option<Instant>,
    /// A session request's retention seat; dropped with the slot, it retires the rows.
    session: Option<Seat>,
    /// The session's last turn (`X-Session-End`): its prefix boundary is demoted at retire.
    session_end: bool,
    /// Retained cache rows this sequence starts from (the engine keeps them at `begin_slot`).
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    resume: usize,
    /// The next token's OpenAI logprobs, set by the sampler when the request asked for them.
    lp: Option<Box<crate::text::logprobs::TokenLogprobs>>,
    /// The next token's frame codes (depth-stage packets).
    frame: Option<SpeechFrame>,
    /// Emitted tokens the engine's device repetition-penalty history for this slot counts
    /// (`usize::MAX`: unknown, reseeded before the next device draw).
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    dev_pen_counted: usize,
    /// [`JobOpts::prefix`], consumed by the prefix-cache attach.
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    prefix: Option<crate::memory::vmm::PrefixKey>,
    /// [`JobOpts::mm`]: staged into the LM's slab before any launch reads the prompt; its rows
    /// are released when the slot is dropped.
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    mm: Option<Box<crate::serve::mm::MmJob>>,
    /// [`JobOpts::export`].
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    export: Option<Arc<crate::serve::pd::KvExport>>,
    /// [`JobOpts::import`], until the slot is seated.
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    import: Option<Box<crate::serve::pd::KvImport>>,
}

impl Slot {
    /// The engine has the first `rows` of the prompt. `queues`: of the whole prompt without its first
    /// token.
    fn prefilled_to(&mut self, rows: usize, queues: bool, metrics: &crate::obs::Metrics) {
        if rows < self.pf_pos {
            crate::obs::Metrics::inc(&metrics.prefill_restarts);
            let (tokens, done) = (self.prompt_ids.len(), self.pf_pos);
            tracing::warn!(
                tokens,
                done,
                "a prefill run dropped rows or computed NaN: the prompt starts over"
            );
        }
        self.pf_pos = rows;
        self.first_due = queues && rows >= self.prompt_ids.len();
    }

    fn needs_prefill(&self) -> bool {
        self.step == 0 && self.import.is_none() && !self.first_due
    }

    fn waiting_import(&self, can_prepare: bool) -> bool {
        self.step == 0
            && !self.respond.is_closed()
            && self
                .import
                .as_ref()
                .is_some_and(|i| i.waiting() && (i.prepared || !can_prepare))
    }

    fn changes_import(&self) -> bool {
        self.import
            .as_ref()
            .is_some_and(|i| !i.waiting() || self.respond.is_closed())
    }

    /// Rows the mixed-step program cannot carry: it does not stage overlays (see [`SpeechJob`]).
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    fn serial_prefill(&self) -> bool {
        self.speech.is_some() || self.import.is_some()
    }

    /// Rows that take the plain one-step decode launch: `EmbedPosBf16` reads the position base by
    /// launch row, and speech outputs are short and stop unpredictably, so a device multi-step
    /// quantum mostly decodes past the stop (Qwen3-ASR served, 73 clips, C16: 246.7 vs 227.3 RTFx
    /// one-step vs K=8).
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    fn plain_decode(&self) -> bool {
        self.speech.is_some()
    }

    /// The token the next decode step feeds: the last output, or a dual-stream speech job's text
    /// for that step (its codes ride beside it).
    fn feed(&self) -> Option<u32> {
        let last = *self.out_ids.last()?;
        Some(
            match self.speech.as_deref().and_then(|sp| sp.feed.as_ref()) {
                Some((text, tail)) => text.get(self.out_ids.len() - 1).copied().unwrap_or(*tail),
                None => last,
            },
        )
    }

    /// Tokens a chained decode path may produce for this row before the host must see one
    /// ([`crate::serve::think::ThinkCtl::chain_left`]).
    /// [`crate::serve::think::ThinkCtl::forced_ahead`].
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    fn forced_drafts(&self) -> Option<&[u32]> {
        self.gen.think.as_ref().and_then(|t| t.forced_ahead())
    }

    #[cfg_attr(not(any(feature = "cuda", feature = "hsa")), allow(dead_code))]
    fn chain_left(&self) -> usize {
        self.gen
            .think
            .as_ref()
            .map_or(usize::MAX, |t| t.chain_left())
    }
}

/// Buffers reused across ticks for one bucket. Reallocated only when the live
/// shape changes buckets (cold path — new arrival straddles a ladder rung).
struct BucketBufs {
    key: BucketKey,
    pool: CounterPool,
    streams: StreamSet,
    vocab: usize,
}

/// KV allocator plus the physical allocation its pool bases point into.
/// Keeping both under the mux-owned `Arc` prevents the address space from
/// freeing device memory while live `KvArena` handles still reference it.
struct KvState {
    arena: KvArena,
    /// `None` only for the existing zero-base fallback after allocation failure.
    _addr_space: Option<AddressSpace>,
}

type SharedKvState = Arc<Mutex<KvState>>;

/// Spawn the dispatcher for `slug` and return the mux handle. The task lives
/// for the lifetime of the process (dropping every `ModelMux` clone closes
/// the channel and shuts the task down cleanly).
pub fn spawn(
    slug: String,
    bundle: Arc<ModelBundle>,
    state: Arc<AppState>,
    cfg: MuxConfig,
) -> ModelMux {
    // The model's own engine config for everything the dispatcher reads, here and in its task;
    // a model loaded without one (portable, bucketed) runs the process config by design.
    let engine_cfg = state
        .engine_config(&slug)
        .unwrap_or_else(crate::config::RuntimeConfig::process_get);
    crate::config::scoped(Some(engine_cfg), || spawn_scoped(slug, bundle, state, cfg))
}

fn spawn_scoped(
    slug: String,
    bundle: Arc<ModelBundle>,
    state: Arc<AppState>,
    cfg: MuxConfig,
) -> ModelMux {
    let preempt_flag = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let preempt_seen = Arc::clone(&preempt_flag);
    let preempt_notify = Arc::new(tokio::sync::Notify::new());
    let preempt_wake = Arc::clone(&preempt_notify);
    let arrival_notify = Arc::new(tokio::sync::Notify::new());
    let arrival_wake = Arc::clone(&arrival_notify);
    let ingress = Arc::new(Ingress::default());
    let ingress_seen = Arc::clone(&ingress);
    let metrics = state.model_metrics(&slug);
    let handle_metrics = Arc::clone(&metrics);

    // Slot capacity from the compiler-emitted ladder — the largest decode
    // bucket sets the ceiling for concurrent live requests.
    let capacity = bundle
        .bucket_keys()
        .filter(|k| k.phase == Phase::Decode)
        .map(|k| k.batch.max(1) as usize)
        .max()
        .unwrap_or(1);
    // GPU-engine bundles are bucketless: take both capacity and the optional
    // decode ladder from the loaded engine once, before the hot loop starts.
    #[cfg(any(feature = "cuda", feature = "hsa", feature = "cpu"))]
    let gpu_shape = state.gpu_engine(&slug).map(|e| {
        let e = e.lock();
        (e.batch(), e.decode_rungs(), e.picks_rung())
    });
    #[cfg(any(feature = "cuda", feature = "hsa", feature = "cpu"))]
    let picks_rung = gpu_shape.as_ref().is_some_and(|x| x.2);
    #[cfg(not(any(feature = "cuda", feature = "hsa", feature = "cpu")))]
    let picks_rung = false;
    #[cfg(any(feature = "cuda", feature = "hsa", feature = "cpu"))]
    let capacity = gpu_shape.as_ref().map(|x| x.0).unwrap_or(capacity);
    #[cfg(any(feature = "cuda", feature = "hsa", feature = "cpu"))]
    let rung_widths = gpu_shape.map(|x| x.1);
    #[cfg(not(any(feature = "cuda", feature = "hsa", feature = "cpu")))]
    let rung_widths: Option<Box<[u32]>> = None;
    let min_rung = crate::config::RuntimeConfig::get().amd.decode_min_rung;
    let (capacity, rung_widths) = {
        let max_rung = crate::config::RuntimeConfig::get().decode_max_rung;
        if let Some(max) = max_rung {
            if let Some(widths) = rung_widths {
                let filtered: Box<[u32]> = widths.iter().copied().filter(|&w| w <= max).collect();
                if let Some(&widest) = filtered.last() {
                    (capacity.min(widest as usize), Some(filtered))
                } else {
                    (capacity, Some(widths))
                }
            } else {
                (capacity.min(max as usize), None)
            }
        } else {
            (capacity, rung_widths)
        }
    };
    let rt_cfg = crate::config::RuntimeConfig::get();
    #[cfg(feature = "cuda")]
    let auto_nominal_rung = state
        .gpu_engine(&slug)
        .and_then(|e| e.lock().auto_nominal_slots());
    #[cfg(not(feature = "cuda"))]
    let auto_nominal_rung: Option<u32> = None;
    let nominal_rung = rt_cfg.decode_nominal_rung.or(auto_nominal_rung);
    let min_rung = match min_rung.or(nominal_rung) {
        None if picks_rung => {
            tracing::info!(
                slots = capacity,
                "the decode rung does not limit admission: the engine picks it by the live rows"
            );
            Some(capacity as u32)
        }
        _ => min_rung,
    };
    let elastic_rung = rt_cfg.decode_max_rung;
    let elastic_wait_ms = cfg.slo_ms.clamp(100.0, 500.0);
    let mut policy = crate::serve::policy::PolicyState::new(crate::serve::policy::objective());
    let explicit_tbt_slo = rt_cfg.tbt_slo_ms.filter(|&t| t > 0.0);
    // Honor an explicit `tbt_slo_ms` on every model; when a memory-derived or operator nominal
    // ceiling governs elastic burst and `pf_itl_budget_ms > 0`, keep closed-loop ITL governance
    // active under both `auto` and `throughput` objectives so elastic burst cannot latch and
    // evict the prefix cache. Unconstrained full-attention/MLA models (`nominal_rung = None`)
    // remain unthrottled unless `tbt_slo_ms` is set; setting `pf_itl_budget_ms = 0` explicitly
    // disables inferred ITL gating for pure offline batch runs.
    let itl_target_ms = explicit_tbt_slo.or_else(|| {
        (nominal_rung.is_some() && rt_cfg.pf_itl_budget_ms > 0)
            .then_some(f64::from(rt_cfg.pf_itl_budget_ms))
    });
    let mut rung_controller =
        rung_widths
            .as_deref()
            .and_then(|widths| match DecodeRungs::new(widths, capacity) {
                Ok(rungs) if rungs.len() > 1 => {
                    let min_seat = min_rung.map(|m| rungs.covering(m as usize)).unwrap_or(0);
                    Some(
                        RungController::new(rungs)
                            .with_min_seat(min_seat)
                            .with_nominal_max(nominal_rung.map(|w| w as usize))
                            .with_elastic_max(elastic_rung.map(|w| w as usize))
                            .with_elastic_wait_ms(elastic_wait_ms)
                            .with_fast_probe(policy.fast_probe()),
                    )
                }
                Ok(_) => None,
                Err(err) => {
                    tracing::warn!(?err, ?widths, capacity, "decode rung policy disabled");
                    None
                }
            });
    let ingress_capacity = if cfg.max_queued_requests == 0 {
        capacity.saturating_mul(4).max(1)
    } else {
        cfg.max_queued_requests
    };
    let auto_codel = cfg.max_queued_requests == 0;
    let overload_shed = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let overload_shed_handle = Arc::clone(&overload_shed);
    let (tx, mut rx) = mpsc::channel::<MuxMsg>(ingress_capacity + CONTROL_SLACK);
    tracing::info!(%slug, capacity, ingress_capacity, "mux capacity resolved");
    metrics
        .slots_capacity
        .store(capacity as u64, Ordering::Relaxed);

    // WHAT THE DEVICE CAN BACK, taken once like `gpu_shape` above. Admission used free SLOTS
    // alone, which is right at 8k prompts and fatal at 70k: 20 x 70,000 rows wants 72.1 GiB of
    // a 55.59 GiB budget, and the overcommit arrived as an async queue fault instead of as
    // backpressure. `None` keeps slot-count admission for every engine without a budget.
    #[cfg(any(feature = "cuda", feature = "hsa", feature = "cpu"))]
    let mut kv_budget = state
        .gpu_engine(&slug)
        .and_then(|e| e.lock().kv_admission_budget());
    #[cfg(not(any(feature = "cuda", feature = "hsa", feature = "cpu")))]
    let kv_budget: Option<crate::sched::admission::KvBudget> = None;
    #[cfg(feature = "cuda")]
    let pf_rungs = state
        .gpu_engine(&slug)
        .and_then(|e| e.lock().pf_launch_rungs());
    let decode_caps: Box<[usize]> = rung_widths
        .iter()
        .flat_map(|w| w.iter().map(|&w| w as usize))
        .collect();
    // An engine that counts its own decode launches leaves the dispatcher only their time.
    #[cfg(any(feature = "cuda", feature = "hsa", feature = "cpu"))]
    let engine_counts_decode = state
        .gpu_engine(&slug)
        .is_some_and(|e| e.lock().observe_buckets(&metrics.buckets));
    #[cfg(not(any(feature = "cuda", feature = "hsa", feature = "cpu")))]
    let engine_counts_decode = false;
    metrics
        .buckets
        .declare(BucketFamily::Decode, decode_caps.iter().copied());
    #[cfg(any(feature = "cuda", feature = "hsa"))]
    let prefix_probe = state
        .gpu_engine(&slug)
        .and_then(|e| e.lock().vmm_prefix_probe());
    #[cfg(not(any(feature = "cuda", feature = "hsa")))]
    let prefix_probe: Option<crate::memory::vmm::PrefixProbe> = None;
    let prefix_block_rows = prefix_probe.as_ref().map_or(0, |p| p.block_rows());
    #[cfg(feature = "cuda")]
    let mapped_rows = state
        .gpu_engine(&slug)
        .is_some_and(|e| matches!(&*e.lock(), crate::serve::engine::ServeEngine::Cuda(e) if e.row_decode_rungs().next().is_some()));
    #[cfg(not(feature = "cuda"))]
    let mapped_rows = false;
    #[cfg(any(feature = "cuda", feature = "hsa"))]
    let (resume_supported, prefix_cache, kv_row_bytes) =
        state.gpu_engine(&slug).map_or((false, false, 0), |e| {
            let e = e.lock();
            (
                e.slot_resume_supported(),
                e.prefix_cache_enabled(),
                e.kv_row_bytes(),
            )
        });
    #[cfg(all(not(any(feature = "cuda", feature = "hsa")), feature = "cpu"))]
    let (resume_supported, prefix_cache, kv_row_bytes) = (
        state
            .gpu_engine(&slug)
            .is_some_and(|e| e.lock().slot_resume_supported()),
        false,
        0,
    );
    #[cfg(not(any(feature = "cuda", feature = "hsa", feature = "cpu")))]
    let (resume_supported, prefix_cache, kv_row_bytes) = (false, false, 0);
    if let Some(b) = kv_budget {
        tracing::info!(
            %slug,
            bytes_per_token = b.bytes_per_token,
            budget_gib = b.budget_bytes as f64 / (1u64 << 30) as f64,
            max_rows = b.max_rows(),
            "mux: KV-capacity admission armed"
        );
    }
    // Every queued job: the dispatcher moves each one off the channel as it arrives, and seats
    // them in `seat_order`. Its length is bounded at submit (`ModelMux::queue_cap`).
    //
    // NOT a single blocking slot. A large request at the head must not idle slots that a
    // smaller one behind it would fill: with no preemption path, a held request frees nothing
    // by waiting, so refusing to look past it converts "this one does not fit" into "nothing
    // runs". vLLM tolerates the same head-of-line stall only because it preempts a running
    // request to make room; until plow does, backfilling is what keeps the batch full.
    // A request that can never fit is answered, not parked (see `admit_into`).
    let mut waiting: std::collections::VecDeque<(Job, Instant)> = std::collections::VecDeque::new();

    // Per-model KV arena from the first decode bucket that declares paging
    // (all rungs share the same paging shape). `None` when no bucket carries
    // KvPaging (test bundles / attention-less models) — admission then skips
    // KV allocation and mux behaves like phase 2.
    //
    // The per-layer physical bases come from an `AddressSpace` built off the
    // same bucket's memory map: `AddressSpace::kv_layer_bases` walks each
    // `KvLayerPaging::buffer_name`, looks up the compiled `MemEntry`, and
    // resolves its `phys_addr`. This is the compiler → runtime seam: plowc
    // emitted the offsets, the runtime honors them.
    let kv_config = bundle.bucket_keys().find_map(|k| {
        let b = bundle.bucket(k)?;
        let paging = b.map.kv_paging.clone()?;
        Some((b, paging))
    });
    let n_layers = kv_config
        .as_ref()
        .map(|(_, paging)| paging.per_layer.len())
        .unwrap_or(0);
    let kv_pages_range = ind_slots::kv_pages(n_layers, capacity);
    let indirection_size = ind_slots::table_size(n_layers, capacity);

    let arena: Option<SharedKvState> = kv_config.and_then(|(bucket, paging)| {
        match AddressSpace::allocate(Arc::clone(state.execset.backend()), bucket.map.clone()) {
            Ok(addr) => {
                let bases = addr.kv_layer_bases(&paging);
                Some(Arc::new(Mutex::new(KvState {
                    arena: KvArena::new(paging, &bases),
                    _addr_space: Some(addr),
                })))
            }
            Err(e) => {
                tracing::warn!(
                    error = %e,
                    "kv arena: could not allocate AddressSpace; falling back to zero bases"
                );
                let bases: Vec<u64> = paging.per_layer.iter().map(|_| 0u64).collect();
                Some(Arc::new(Mutex::new(KvState {
                    arena: KvArena::new(paging, &bases),
                    _addr_space: None,
                })))
            }
        }
    });

    // A GPU model's dispatcher gets its own OS thread and runs each tick inline, so a tick costs
    // no engine-thread wake and no tokio-worker wake on return (26B-A4B H100: handoff 50-87 ->
    // 0.3 us per tick). Nothing else changes: the loop below already waits for every tick before
    // touching the queue.
    #[cfg(any(feature = "cuda", feature = "hsa", feature = "cpu"))]
    let inline_tick = state
        .gpu_engine(&slug)
        .is_some_and(|engine| engine.lock().is_gpu());
    #[cfg(not(any(feature = "cuda", feature = "hsa", feature = "cpu")))]
    let inline_tick = false;
    let dispatcher_name = format!("plow-mux-{slug}");
    let dp_cpus = state
        .dp_rank(&slug)
        .filter(|_| crate::config::RuntimeConfig::get().dp_numa_pin)
        .map_or_else(Vec::new, |(set, r)| set.ranks[r].cpus.clone());
    let engine_cpus = dp_cpus.clone();
    let downstream = state.downstream(&slug);

    let completed = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let completed_seen = Arc::clone(&completed);
    let dispatcher_scope = crate::config::current_scope();
    let dispatcher = async move {
        let mut slots: Vec<Option<Slot>> = (0..capacity).map(|_| None).collect();
        let mut fair = Fair::default();
        let mut retention = Retention::new(
            resume_supported,
            prefix_cache,
            kv_budget.map_or(kv_row_bytes, |b| b.bytes_per_token),
            rung_widths.as_deref().unwrap_or(&[]),
        );
        let mut freed_last_tick = false;
        // Downstream engagements the next tick waits for: the count read before a tick plus the
        // streams whose first-output tokens it produced (the stage takes them first).
        let mut await_first: Option<u64> = None;
        let mut engaged_before = 0u64;
        let mut first_before = 0usize;
        let mut load = LoadEstimator::default();
        let mut last_decode_tick: Option<Instant> = None;
        let mut last_rung_decide: Option<Instant> = None;
        let mut itl_tracker = crate::sched::rungs::ItlTracker::default();
        let mut prefix_reuse_gate = PrefixReuseGate::from_counters(
            metrics.serving.prompt_computed.load(Ordering::Relaxed),
            metrics.serving.prompt_cached.load(Ordering::Relaxed),
        );
        let mut codel = CodelQueueGuard::new((cfg.slo_ms * 24.0).max(6_000.0));
        let mut host_window = crate::obs::host::Window::default();
        let mut host_last_return: Option<Instant> = None;
        // Cache one BucketBufs per BucketKey — rung swaps are a swap-in, not
        // a rebuild. The dispatcher owns the map; each tick takes the entry
        // out, hands it to the tick thread, and puts it back on return.
        let mut bufs_cache: FxHashMap<BucketKey, BucketBufs> = FxHashMap::default();
        // Lazily built and round-tripped through each tick; `None` only before
        // the first tick (and after a tick panic) so the hot path never
        // allocates a placeholder observer.
        let mut obs: Option<RunObserver> = None;
        // Engine health: Dead (fatal device fault) rejects every new arrival
        // at admission; anything else changes nothing on the tick path.
        let mut health = EngineHealth::Healthy;
        // Drain protocol state: once set, stop admitting new requests and
        // complete in-flight slots, then signal the oneshot.
        let mut draining = false;
        let mut drain_done: Option<tokio::sync::oneshot::Sender<()>> = None;
        // Per-model OOB channel: executor→host feedback (faults, checkpoints,
        // speculative verdicts). Drained after each tick.
        let oob = Arc::new(OobChannel::default());
        let mut oob_events: Vec<OobMsg> = Vec::new();
        // GPU-engine models never run the CPU bucket walk — skip the ladder
        // scan + bufs machinery on the dispatcher critical path entirely.
        #[cfg(any(feature = "cuda", feature = "hsa", feature = "cpu"))]
        let has_gpu = state.gpu_engine(&slug).is_some();
        #[cfg(any(feature = "cuda", feature = "hsa", feature = "cpu"))]
        let can_prepare_import = state.gpu_engine(&slug).is_some_and(|e| e.lock().is_cuda());
        #[cfg(not(any(feature = "cuda", feature = "hsa", feature = "cpu")))]
        let can_prepare_import = false;
        // Whose turn it is on this model's device. `None` when no turns were
        // installed, and a no-op under `--co-sched free` (the default), where
        // whoever is ready goes first and nothing here orders anything.
        //
        // Not vendor-gated. Taking turns is host-side sequencing of ticks, and
        // every backend that can hold two models on one device wants it — AMD
        // most of all, since HSA has no cooperative-launch refusal to turn CU
        // oversubscription into an error instead of a hang.
        let device_turn = state.device_turn(&slug);
        // Held across ticks so a quantum can span them; dropped whenever this
        // model parks, so an idle model never sits on a device its co-tenant is
        // waiting for.
        let mut turn = crate::serve::cosched::Turn::default();
        // Process-scoped: one co-scheduling policy for every tenant of the device.
        let early_release = crate::config::RuntimeConfig::process_get().cosched_early_release;
        let cost_id = crate::sched::cost::id(&slug);
        #[cfg(not(any(feature = "cuda", feature = "hsa", feature = "cpu")))]
        let has_gpu = false;
        // Dedicated engine/submission thread for GPU models: every tick runs
        // on ONE persistent OS thread (CUDA context bound once, no
        // blocking-pool dispatch). CPU-reference models keep spawn_blocking.
        // An inline dispatcher already is that thread.
        let engine_thread = (has_gpu && !inline_tick).then(|| {
            let name = format!("plow-eng-{slug}");
            crate::exec::engine_thread::EngineThread::spawn_on(name, engine_cpus)
        });
        let token_group = bundle.decode_token_group();
        #[cfg(feature = "cuda")]
        let (mut kv_refreshed, mut kv_pressure_seen) = (Instant::now(), (0u64, 0u64));
        let (mut preempted, mut late_drains) = (false, Vec::new());

        loop {
            // Preempt ([`ModelMux::preempt`]): kill every live slot NOW.
            // Checked at every loop top because a full slot table never
            // reaches the message channel between ticks — this flag is the
            // one bounded-latency path in.
            retention.collect(Instant::now());
            retention.publish(&metrics);
            if preempt_seen.swap(false, Ordering::AcqRel) {
                turn.release();
                preempt_slots(&mut slots, &arena).await;
                retention.table.clear();
                while let Some((job, _)) = waiting.pop_front() {
                    metrics.queued_requests.fetch_sub(1, Ordering::Relaxed);
                    if !crate::serve::pd::refuse(&job, &metrics.rejected) {
                        continue;
                    }
                    let _ = job
                        .respond
                        .try_send(StreamChunk::Err(crate::RuntimeError::Rejected(
                            "model preempted for an S1 switch — retry".into(),
                        )));
                }
                draining = true;
                preempted = true;
            }
            let live = slots.iter().filter(|s| s.is_some()).count();
            metrics.slots_active.store(live as u64, Ordering::Relaxed);
            let prefilling = slots.iter().flatten().filter(|s| s.step == 0).count();
            metrics
                .prefill_waiting
                .store(prefilling as u64, Ordering::Relaxed);
            // The budget follows device memory (other models load, grow and leave); memory
            // pressure asks the planner to evict an idle co-tenant so this model can grow.
            #[cfg(feature = "cuda")]
            if kv_budget.is_some() && kv_refreshed.elapsed() >= KV_BUDGET_REFRESH {
                kv_refreshed = Instant::now();
                let pressure = state.gpu_engine(&slug).map(|e| {
                    let e = e.lock();
                    kv_budget = e.kv_admission_budget().or(kv_budget);
                    e.kv_pressure_events()
                });
                if let Some(budget) = kv_budget {
                    metrics.kv_share.lock().reserved = reserved_kv_bytes(budget, &slots);
                }
                let seen = (
                    metrics.kv_budget_denials.load(Ordering::Relaxed),
                    pressure.unwrap_or(0),
                );
                if seen != kv_pressure_seen {
                    kv_pressure_seen = seen;
                    tracing::debug!(%slug, denials = seen.0, oom_waits = seen.1, "mux: KV memory short — asking to grow");
                    if let Some(mgr) = state.manager_for(&slug) {
                        mgr.request_growth(&slug);
                    }
                }
            }

            // Drain completion: if draining and no in-flight slots remain,
            // signal the drain future and exit the dispatcher loop. A graceful drain waits for a
            // request past model lookup (`ingress`): closing on it would fail it. A preempt does not
            // (an idle stream can hold one indefinitely); its later submission fails retryably.
            let drained = draining
                && live == 0
                && waiting.is_empty()
                && (preempted || ingress_seen.pending() == 0);
            // A graceful drain serves what was submitted before the mux left the routing table,
            // however late its job reached the channel.
            if drained && !preempted {
                while let Ok(msg) = rx.try_recv() {
                    match msg {
                        MuxMsg::Drain(done) => late_drains.push(done),
                        MuxMsg::Job(job, arrived) => waiting.push_back((job, arrived)),
                    }
                }
            }
            if drained && waiting.is_empty() {
                turn.release();
                completed_seen.store(true, Ordering::Release);
                for done in drain_done.take().into_iter().chain(late_drains.drain(..)) {
                    let _ = done.send(());
                }
                // A preempt's completion oneshot rides a Drain message that
                // may still be queued (the flag outran the channel) — answer
                // every pending one before exiting. Queued JOBS get an
                // explicit Err, not a silent drop: the preempt flag bypasses
                // channel order, so unlike a message-initiated drain these
                // jobs never had their chance to be dequeued and admitted,
                // and a stream that ends with no terminal chunk is
                // indistinguishable from a crash (the shed path at the
                // admission gate sets the precedent). Closed first, then drained to the end: a
                // job sent after a last `try_recv` (or on a permit taken before the close) was
                // lost with no terminal at all. `recv` ends once the buffer and permits are spent.
                rx.close();
                while let Some(msg) = rx.recv().await {
                    note_dequeued(&msg, &metrics);
                    match msg {
                        MuxMsg::Drain(done) => {
                            let _ = done.send(());
                        }
                        MuxMsg::Job(job, _) => {
                            if !crate::serve::pd::refuse(&job, &metrics.rejected) {
                                continue;
                            }
                            let _ = job.respond.try_send(StreamChunk::Err(
                                crate::RuntimeError::Rejected(
                                    "model preempted for an S1 switch — retry".into(),
                                ),
                            ));
                        }
                    }
                }
                break;
            }

            // Cold start: no live slots — block until an arrival (or exit
            // when every ModelMux clone has dropped and the channel closes).
            if live == 0 && waiting.is_empty() {
                metrics.decode_occupied_extent.store(0, Ordering::Relaxed);
                metrics.decode_rung_actual.store(0, Ordering::Relaxed);
                // Never park with CoDel shedding armed: if the last waiter disconnected or
                // completed right before parking, HTTP ingress would otherwise reject every
                // subsequent arrival with 429 indefinitely while the dispatcher sleeps.
                codel.reset();
                if overload_shed.swap(false, Ordering::Relaxed) {
                    tracing::info!(
                        shedding = false,
                        oldest_wait_ms = 0u64,
                        waiting = 0usize,
                        live = 0usize,
                        capacity,
                        "mux CoDel overload backpressure cleared on idle"
                    );
                }
                // Parking with the turn held would starve a co-tenant for as
                // long as this model has nothing to do, which is unbounded.
                turn.release();
                let msg = tokio::select! {
                    msg = rx.recv() => msg,
                    // A graceful drain held only by ingress: the last request leaving without
                    // submitting must wake it, as no message will.
                    _ = ingress_seen.idle.notified(), if draining => continue,
                };
                let Some(msg) = msg else { break };
                match msg {
                    MuxMsg::Job(job, arrived) => {
                        note_arrival(job.arrived, &mut load, &metrics);
                        let held = admit_session(
                            &mut slots,
                            usize::MAX,
                            job,
                            arrived,
                            arena.as_ref(),
                            &metrics,
                            &health,
                            kv_budget,
                            downstream.full(),
                            &mut retention,
                        );
                        match held {
                            Some(j) => waiting.push_back(j),
                            None => note_left(&metrics),
                        }
                    }
                    // No in-flight work: the drain check at the loop top finishes, after serving
                    // any request that was past model lookup when the drain began.
                    MuxMsg::Drain(done) => {
                        draining = true;
                        match drain_done {
                            None => drain_done = Some(done),
                            Some(_) => late_drains.push(done),
                        }
                    }
                }
            }

            // Every job on the channel joins `waiting`: its seat order, the class deadline
            // (`tick_due`) and the rung controller see the whole queue. A preempt serves nothing
            // more; its exit answers what is left on the channel.
            if !preempted {
                drain_channel(
                    &mut rx,
                    &mut waiting,
                    &mut load,
                    &metrics,
                    &mut draining,
                    &mut drain_done,
                    &mut late_drains,
                    prefix_probe.as_ref(),
                );
            }

            // A decode ladder controls ADMISSION separately from execution.
            // New jobs use only the low slot prefix under `admission_limit`;
            // existing high slots are never moved and continue to pin the
            // engine's occupied-extent rung until they drain.
            let occupied_extent = slots
                .iter()
                .rposition(Option::is_some)
                .map(|i| i + 1)
                .unwrap_or(1);
            // Read receiver and waiting queue for accurate admission demand snapshot.
            // Prefilling slots are already counted in occupied_extent and must not be double-counted in queued.
            let queued = rx.len().saturating_add(waiting.len());
            let kv_used = kv_used(kv_budget, &slots);
            metrics
                .decode_occupied_extent
                .store(occupied_extent as u64, Ordering::Relaxed);
            metrics
                .kv_used_milli
                .store((kv_used * 1000.0) as u64, Ordering::Relaxed);
            if policy.observe(crate::serve::policy::Load {
                width: occupied_extent,
                queued,
                kv_used,
            }) {
                Metrics::inc(&metrics.serve_mode_switches);
            }
            metrics.serve_mode.store(
                u64::from(policy.class() == crate::serve::policy::Class::HighConcurrency),
                Ordering::Relaxed,
            );
            if let Some(rc) = rung_controller.as_mut() {
                rc.set_fast_probe(policy.fast_probe());
            }

            let admission_limit = if let Some(controller) = rung_controller.as_mut() {
                let (sum, n) = slots
                    .iter()
                    .flatten()
                    .fold((0usize, 0usize), |(s, n), slot| {
                        (
                            s.saturating_add(
                                slot.gen
                                    .max_tokens
                                    .saturating_sub(slot.out_ids.len())
                                    .max(1),
                            ),
                            n + 1,
                        )
                    });
                let mean_output_tokens = if n == 0 { 1.0 } else { sum as f64 / n as f64 };
                let before = controller.admission_limit();
                let now = Instant::now();
                let oldest_wait_ms = waiting
                    .front()
                    .map(|(_, arrived)| now.saturating_duration_since(*arrived).as_secs_f64() * 1e3)
                    .unwrap_or(0.0);
                controller.set_throughput(!downstream.coupled());
                let reuse_active = prefix_reuse_gate.is_active(
                    metrics.serving.prompt_computed.load(Ordering::Relaxed),
                    metrics.serving.prompt_cached.load(Ordering::Relaxed),
                );
                let prefix_pressure =
                    if reuse_active && (queued > 0 || controller.in_elastic_burst()) {
                        prefix_probe.as_ref().map_or(0.0, |p| p.device_pressure())
                    } else {
                        0.0
                    };
                let cur_itl_ms = if last_decode_tick.is_some() {
                    itl_tracker.ms()
                } else {
                    0.0
                };
                // Pass true elapsed wall time (no 2s cap) so long idle periods fully expire
                // cooldown in `RungController::decide_at` (which clamps dwell accumulation
                // separately while draining cooldown by actual elapsed time).
                let dt_ms = last_rung_decide
                    .replace(now)
                    .map(|prev| now.saturating_duration_since(prev).as_secs_f64() * 1e3)
                    .unwrap_or(25.0)
                    .max(1.0);
                let decision = controller.decide_at(
                    RungLoad {
                        occupied_extent,
                        queued,
                        oldest_wait_ms,
                        arrival_rps: load.lambda.rate(now),
                        mean_output_tokens,
                        slo_ms: cfg.slo_ms,
                        kv_used,
                        prefix_pressure,
                        observed_itl_ms: cur_itl_ms,
                        itl_target_ms,
                    },
                    dt_ms,
                );
                let admission = controller.admission_limit();
                metrics
                    .decode_rung_admission
                    .store(admission as u64, Ordering::Relaxed);
                if admission != before {
                    Metrics::inc(&metrics.decode_rung_switches);
                    tracing::info!(
                        from = before,
                        to = admission,
                        occupied_extent,
                        queued,
                        waiting = waiting.len(),
                        prefilling,
                        itl_ms = (cur_itl_ms * 10.0).round() / 10.0,
                        pfx_pct = (prefix_pressure * 100.0).round() as u32,
                        reason = ?decision.reason,
                        "decode admission rung"
                    );
                }
                admission
            } else {
                metrics
                    .decode_rung_admission
                    .store(capacity as u64, Ordering::Relaxed);
                capacity
            };
            if auto_codel {
                let now = Instant::now();
                let oldest_wait_ms = waiting
                    .front()
                    .map(|(_, arrived)| now.saturating_duration_since(*arrived).as_secs_f64() * 1e3)
                    .unwrap_or(0.0);
                let live_now = slots.iter().filter(|s| s.is_some()).count();
                let prev_shed = codel.shedding;
                let now_shed = codel.update(
                    now,
                    oldest_wait_ms,
                    waiting.len(),
                    admission_limit,
                    live_now,
                    capacity,
                );
                if now_shed != prev_shed {
                    overload_shed.store(now_shed, Ordering::Relaxed);
                    tracing::info!(
                        shedding = now_shed,
                        oldest_wait_ms = oldest_wait_ms.round() as u64,
                        waiting = waiting.len(),
                        live = live_now,
                        capacity,
                        admission_limit,
                        "mux CoDel overload backpressure"
                    );
                }
            }
            #[cfg(feature = "cuda")]
            if let Some((request_rows, top_rows)) = pf_rungs {
                // Only demand past every slot admission can reach (the controller's top rung):
                // a rung admission hold below it (E4B c128's cold start queued 32K rows behind a
                // 96-slot rung) is not overload.
                let ceiling = rung_controller
                    .as_ref()
                    .map_or(slots.len(), |c| c.ceiling().min(slots.len()));
                let overflow_rows = overflow_rows(
                    slots.iter().map(Option::is_some),
                    ceiling,
                    waiting.iter().map(|(job, _)| job.prompt_ids.len()),
                );
                policy.observe_prefill(crate::serve::policy::PrefillLoad {
                    overflow_rows,
                    queued: waiting.len() + rx.len(),
                    top_rows,
                    kv_used,
                });
                metrics.prefill_launch_rows.store(
                    pf_launch_rows(request_rows, top_rows, &policy).0 as u64,
                    Ordering::Relaxed,
                );
            }

            let mut queued_behind = false;
            // Non-blocking drain: fill every idle slot the queue can serve.
            // A short hold when we still have empty slots and no live work
            // yet keeps us from waking up on a single arrival amid a burst.
            if !waiting.is_empty() {
                drain_waiting_session(
                    &mut waiting,
                    &mut slots,
                    admission_limit,
                    Instant::now(),
                    cfg.slo_ms,
                    arena.as_ref(),
                    &metrics,
                    &health,
                    kv_budget,
                    downstream.full(),
                    &mut retention,
                    prefix_probe.as_ref(),
                    &mut fair,
                    &policy,
                );
            }
            let idle = slots[..admission_limit]
                .iter()
                .filter(|s| s.is_none())
                .count();
            if !draining && idle > 0 {
                let lambda = load.lambda.rate(Instant::now());
                // Only hold when the slot table is empty (cold-start burst);
                // if any slot is already live, spinning up the tick delivers
                // TTFT faster than waiting for more arrivals.
                let hold_ms = if slots.iter().all(Option::is_none) {
                    cold_start_hold_ms(
                        lambda,
                        cfg.max_hold_ms,
                        cfg.idle_dispatch,
                        rx.len() + ingress_seen.pending(),
                    )
                } else {
                    0.0
                };
                if hold_ms > 0.0 {
                    turn.release();
                    Metrics::add(&metrics.hold_ms_sum, hold_ms as u64);
                    Metrics::inc(&metrics.hold_count);
                    let deadline =
                        Instant::now() + std::time::Duration::from_secs_f64(hold_ms / 1000.0);
                    while slots[..admission_limit].iter().any(|s| s.is_none()) {
                        let remaining = deadline.saturating_duration_since(Instant::now());
                        if remaining.is_zero() {
                            break;
                        }
                        match tokio::time::timeout(remaining, rx.recv()).await {
                            Ok(Some(msg)) => {
                                match msg {
                                    MuxMsg::Job(job, arrived) => {
                                        note_arrival(job.arrived, &mut load, &metrics);
                                        // Behind anything already waiting: `drain_waiting` orders it.
                                        let held = if waiting.is_empty() {
                                            admit_session(
                                                &mut slots,
                                                admission_limit,
                                                job,
                                                arrived,
                                                arena.as_ref(),
                                                &metrics,
                                                &health,
                                                kv_budget,
                                                downstream.full(),
                                                &mut retention,
                                            )
                                        } else {
                                            queued_behind = true;
                                            Some((job, arrived))
                                        };
                                        match held {
                                            Some(j) => waiting.push_back(j),
                                            None => note_left(&metrics),
                                        }
                                        if cfg.idle_dispatch
                                            && rx.is_empty()
                                            && ingress_seen.pending() == 0
                                        {
                                            break;
                                        }
                                    }
                                    MuxMsg::Drain(done) => {
                                        note_drain(
                                            done,
                                            &mut draining,
                                            &mut drain_done,
                                            &mut late_drains,
                                        );
                                        break;
                                    }
                                }
                            }
                            Ok(None) => break,
                            Err(_) => break,
                        }
                    }
                }
            }
            // Arrivals during the hold join the queue, which is drained again in its seat order:
            // an arrival never takes a slot ahead of an older or more urgent waiter.
            if !preempted
                && drain_channel(
                    &mut rx,
                    &mut waiting,
                    &mut load,
                    &metrics,
                    &mut draining,
                    &mut drain_done,
                    &mut late_drains,
                    prefix_probe.as_ref(),
                ) > 0
            {
                queued_behind = true;
            }
            if std::mem::take(&mut queued_behind) {
                drain_waiting_session(
                    &mut waiting,
                    &mut slots,
                    admission_limit,
                    Instant::now(),
                    cfg.slo_ms,
                    arena.as_ref(),
                    &metrics,
                    &health,
                    kv_budget,
                    downstream.full(),
                    &mut retention,
                    prefix_probe.as_ref(),
                    &mut fair,
                    &policy,
                );
            }

            let live = slots.iter().filter(|s| s.is_some()).count();
            if live == 0 {
                if !waiting.is_empty() {
                    turn.release();
                    if downstream.full() {
                        // Everything queued waits on the downstream stage: sleep until it finishes work.
                        tokio::select! {
                            _ = downstream.released() => {}
                            _ = tokio::time::sleep(std::time::Duration::from_millis(5)) => {}
                        }
                    } else {
                        // All waiters are temporarily held (e.g. host-tier restore in flight or
                        // co-tenant KV cap): yield briefly instead of busy-spinning at 100% CPU.
                        tokio::time::sleep(std::time::Duration::from_millis(1)).await;
                    }
                }
                continue;
            }
            for slot in slots.iter_mut().flatten() {
                if let Some(import) = slot.import.as_mut() {
                    import.poll();
                }
            }
            if slots
                .iter()
                .flatten()
                .all(|s| s.waiting_import(can_prepare_import))
            {
                turn.release();
                tokio::select! {
                    _ = arrival_wake.notified() => {},
                    _ = preempt_wake.notified() => {},
                    _ = tokio::time::sleep(std::time::Duration::from_millis(1)) => {},
                }
                continue;
            }
            // Every live slot is parked on a slow consumer: nothing to launch.
            if slots.iter().flatten().all(|s| s.parked_at.is_some()) {
                tokio::time::sleep(std::time::Duration::from_millis(1)).await;
            }

            // Pick the covering bucket for (Decode, live, max seq requirement)
            // and its cached bufs — CPU reference path only; the GPU engine
            // ignores both.
            let (key, mut taken_bufs) = if has_gpu {
                (None, None)
            } else {
                let max_seq = slots
                    .iter()
                    .filter_map(|s| s.as_ref())
                    .map(|s| (s.prompt_ids.len() + s.out_ids.len()).max(1) as i64)
                    .max()
                    .unwrap_or(1);
                let key = select_bucket(&bundle, Phase::Decode, live as i64, max_seq)
                    .or_else(|| bundle.bucket_keys().find(|k| k.phase == Phase::Decode))
                    .or_else(|| bundle.bucket_keys().next());

                // Look up (or build once) the cached bufs for this bucket key.
                // Take the entry out so we can move it into the blocking task.
                let bufs = if let Some(k) = key {
                    if !bufs_cache.contains_key(&k) {
                        if let Some(b) = bundle.bucket(k) {
                            let pool = CounterPool::from_counters(&b.program.counters);
                            let streams = StreamSet::new(&b.program, pool.len());
                            bufs_cache.insert(
                                k,
                                BucketBufs {
                                    key: k,
                                    pool,
                                    streams,
                                    vocab: sample_vocab(b),
                                },
                            );
                        }
                    }
                    bufs_cache.remove(&k)
                } else {
                    None
                };
                (key, bufs)
            };

            // ρ = λ/μ, exported as the `plowrt_utilization` gauge. Reported only: the decode-rung
            // controller computes its own per-rung utilization and that is what moves the
            // admission window. Nothing on this path may refuse a LIVE slot.
            metrics.util_milli.store(
                (load.utilization(Instant::now()) * 1000.0) as u64,
                Ordering::Relaxed,
            );

            Metrics::add(&metrics.batch_size_sum, live as u64);
            Metrics::inc(&metrics.batch_count);

            // One tick: advance every live slot by N tokens (multi-step).
            // Handed to the blocking pool so the dispatcher task stays hot
            // for arrivals.
            refresh_turns(&mut slots);
            let due = tick_due(&slots, &waiting, cost_id, Instant::now());
            // A co-tenant with more urgent work is waiting for the device: a K-step quantum
            // here would hold it for all K. Under overload, voice turns already ahead of their
            // deadlines give the device back sooner too.
            let outranked = device_turn.as_ref().is_some_and(|dt| dt.outranked_due(due))
                || (crate::serve::deadlines::ahead_under_overload(due, Instant::now())
                    && slots.iter().flatten().any(|s| s.turn.is_some()));
            let steps = if outranked {
                1
            } else if cfg.multi_step {
                #[cfg(any(feature = "cuda", feature = "hsa"))]
                let device_quantum = policy.decode_k(false, token_group);
                #[cfg(not(any(feature = "cuda", feature = "hsa")))]
                let device_quantum = 0;

                if device_quantum > 1
                    && quantum_yields(
                        slots.iter().flatten().any(|s| s.step == 0),
                        freed_last_tick,
                        !waiting.is_empty(),
                        || {
                            waiter_seatable(
                                &waiting,
                                &slots,
                                admission_limit,
                                kv_budget,
                                downstream.full(),
                            )
                        },
                    )
                {
                    1
                } else if device_quantum > 1 {
                    group_aligned(
                        device_quantum.max(MultiStep::for_batch(live as i64).steps),
                        token_group,
                    )
                } else {
                    MultiStep::for_batch(live as i64).steps
                }
            } else {
                1
            };
            #[cfg(feature = "cuda")]
            let quantum_cut = QuantumCut {
                turn: device_turn
                    .clone()
                    .filter(|dt| dt.mode() == crate::serve::cosched::CoSched::Deadline)
                    .map(|dt| (dt, due)),
            };
            #[cfg(not(feature = "cuda"))]
            let quantum_cut = QuantumCut;
            let bundle_ref = Arc::clone(&bundle);
            let state_ref = Arc::clone(&state);
            let slug_for_tick = slug.clone();
            let key_for_tick = key;
            let vocab_for_tick = taken_bufs.as_ref().map(|b| b.vocab).unwrap_or(256);

            // Snapshot the live KV handles before the slots move into the
            // blocking task: if the tick panics, the slots are dropped inside
            // the closure without releasing their arena seq-slots (Slot has no
            // Drop), permanently shrinking the arena. Releasing an
            // already-released handle is a no-op, so the snapshot is safe to
            // replay on the panic path.
            let kv_snapshot: Vec<SlotHandle> = if arena.is_some() {
                live_kv_rows(&slots).collect()
            } else {
                Vec::new()
            };

            // A stream's first-output tokens just came out: at low concurrency yield briefly so
            // its downstream launch starts ahead of the next tick; under load, stalling all live
            // LM streams behind every first-chunk render costs throughput and inflates TTFA.
            if let Some(want) = await_first.take() {
                if live <= 4 {
                    // A render takes this turn before it engages.
                    if turn.held() {
                        turn.release();
                    }
                    downstream.engaged_to(want, FIRST_HANDOFF).await;
                }
            }
            // A downstream stage rendering a first chunk has the device to itself at low load.
            while live <= 4 && downstream.urgent() && !preempt_seen.load(Ordering::Acquire) {
                tokio::select! {
                    _ = downstream.released() => {}
                    _ = tokio::time::sleep(std::time::Duration::from_millis(1)) => {}
                }
            }
            if let Some(dt) = &device_turn {
                tokio::select! {
                    biased;
                    _ = preempt_wake.notified() => continue,
                    _ = turn.take_due(dt, due) => {}
                    _ = arrival_wake.notified(), if dt.mode() == crate::serve::cosched::CoSched::Deadline => continue,
                }
            }
            if preempt_seen.load(Ordering::Acquire) {
                continue;
            }
            let co_scheduled = device_turn.as_ref().is_some_and(|dt| dt.ordered());
            let pf_rows: usize = slots
                .iter()
                .flatten()
                .filter(|s| s.step == 0)
                .map(|s| s.prompt_ids.len().saturating_sub(s.pf_pos))
                .sum();
            engaged_before = downstream.engaged();
            first_before = slots.iter().flatten().filter(|s| s.first_out).count();
            let taken_slots = std::mem::take(&mut slots);
            #[cfg_attr(not(feature = "cuda"), allow(unused_mut))]
            let mut taken_obs = obs.take().unwrap_or_else(|| {
                let mut obs = RunObserver::new(state.record_trace, indirection_size);
                obs.set_kv_pages_range(kv_pages_range.clone());
                obs
            });
            #[cfg(feature = "cuda")]
            {
                taken_obs.host.queued_prefill_rows = if pf_itl_budget_ms() > 0 {
                    // A CFG pair prefills two sequences, as its KV reservation counts it.
                    waiting
                        .iter()
                        .map(|(job, _)| {
                            let pair = job.opts.speech.as_ref().is_some_and(|s| s.cfg.is_some());
                            job.prompt_ids.len() * (1 + usize::from(pair))
                        })
                        .sum()
                } else {
                    0
                };
                taken_obs.host.spec_backlog = !waiting.is_empty();
            }
            let arena_ref = arena.clone();
            let kv_pages_for_tick = kv_pages_range.clone();

            let pending_import_turn = taken_slots
                .iter()
                .flatten()
                .all(|s| s.import.as_ref().is_some_and(|i| i.waiting()));
            metrics.serving.tick_batch.tokens(live);
            let t_service_start = Instant::now();
            let host_timed = crate::obs::host::on();
            let batch_delivery = crate::config::RuntimeConfig::process_get().tick_delivery;
            let policy_for_tick = policy;
            let tick = move || {
                let t_body = host_timed.then(|| (Instant::now(), crate::obs::host::waited_ns()));
                let out = TickDelivery::run(batch_delivery, || {
                    run_one_tick(
                        &state_ref,
                        &slug_for_tick,
                        &bundle_ref,
                        key_for_tick,
                        vocab_for_tick,
                        taken_slots,
                        taken_bufs,
                        taken_obs,
                        arena_ref,
                        kv_pages_for_tick,
                        steps,
                        cfg.multi_step,
                        co_scheduled,
                        quantum_cut,
                        std::time::Duration::from_secs_f64(queue_aging_ms(cfg.slo_ms) / 1e3),
                        policy_for_tick,
                    )
                });
                let elapsed = t_body.map_or(0, |(t, waits)| {
                    let ns = t.elapsed().as_nanos() as u64;
                    let waited = crate::obs::host::waited_ns().saturating_sub(waits);
                    let line = format!("HOSTT TICK live_rows={live} prefill_rows={pf_rows} tick_us={} driver_wait_us={} host_us={} fault={}",
                        ns / 1000, waited / 1000, ns.saturating_sub(waited) / 1000, out.5.is_some());
                    eprintln!("{line}");
                    ns
                });
                (out, elapsed)
            };
            // GPU models tick on the dedicated engine thread (or inline on
            // this dispatcher's own thread); the dispatcher task stays hot for
            // arrivals/cancellation either way.
            let joined = match &engine_thread {
                Some(t) => t.run(tick).await,
                None if inline_tick => crate::exec::engine_thread::run_inline(tick),
                None => {
                    let scope = crate::config::current_scope();
                    tokio::task::spawn_blocking(move || crate::config::scoped(scope, tick))
                        .await
                        .map_err(|e| e.to_string())
                }
            };

            let t_returned = Instant::now();
            let service = t_returned - t_service_start;
            let ms = service.as_secs_f64() * 1e3;
            let host_disp_ns = host_last_return
                .replace(t_returned)
                .map_or(0, |t| (t_service_start - t).as_nanos() as u64);

            match joined {
                Ok((
                    (
                        returned_slots,
                        returned_bufs,
                        returned_obs,
                        tokens_produced,
                        did_prefill,
                        tick_fault,
                        decode_progress,
                    ),
                    tick_body_ns,
                )) => {
                    if host_timed {
                        let times = crate::obs::host::TickTimes {
                            tick_ns: tick_body_ns,
                            handoff_ns: (service.as_nanos() as u64).saturating_sub(tick_body_ns),
                            disp_ns: host_disp_ns,
                        };
                        if let Some(line) =
                            host_window.tick(times, !did_prefill && decode_progress.is_some())
                        {
                            tracing::info!(%slug, "{line}");
                        }
                    }
                    // Decode-service EWMA: prefill ticks are excluded — see
                    // `service_sample`. Updating on them poisons the admission
                    // predictor and sheds live decode streams.
                    let phase = match (did_prefill, decode_progress.is_some()) {
                        (true, true) => 2,
                        (true, false) => 0,
                        _ => 1,
                    };
                    metrics.serving.ticks[phase].duration(t_service_start.elapsed());
                    metrics.serving.tick_tokens.tokens(tokens_produced);
                    if tick_fault.is_some() {
                        Metrics::inc(&metrics.serving.tick_errors);
                    }
                    // A decode sample is per step: a K-step quantum is compared against per-token deadlines.
                    let (op, took) = if did_prefill {
                        (
                            crate::sched::cost::Op::Prefill {
                                rows: pf_rows
                                    .min(crate::config::RuntimeConfig::get().pf_chunk_rows()),
                            },
                            service,
                        )
                    } else {
                        let k = decode_progress
                            .as_ref()
                            .map_or(steps, |p| p.steps.get() as u32)
                            .max(1);
                        (
                            crate::sched::cost::Op::DecodeTick { width: live },
                            service / k,
                        )
                    };
                    let import_wait = pending_import_turn
                        && !did_prefill
                        && decode_progress.is_none()
                        && tokens_produced == 0
                        && returned_slots
                            .iter()
                            .flatten()
                            .all(|s| s.import.as_ref().is_some_and(|i| i.waiting()));
                    let import_overhead = import_wait || returned_obs.pd_import_work;
                    if !import_overhead {
                        crate::sched::cost::record_id(cost_id, op, took);
                    }
                    let sample = (!import_overhead)
                        .then(|| service_sample(ms, did_prefill))
                        .flatten();
                    if let Some(sample) = sample {
                        load.service_ms.update(sample);
                    }
                    if let Some(p) = decode_progress.filter(|p| p.plain) {
                        let cap = decode_caps.iter().find(|&&c| c >= p.extent);
                        let cap = cap.copied().unwrap_or(0);
                        let steps = p.steps.get() as u64;
                        let us = (!did_prefill).then(|| service.as_micros() as u64);
                        let b = &metrics.buckets;
                        match (engine_counts_decode, us) {
                            (false, _) => {
                                b.record_n(BucketFamily::Decode, p.extent, cap, steps, us)
                            }
                            (true, Some(us)) => b.record_time(BucketFamily::Decode, cap, steps, us),
                            (true, None) => {}
                        }
                    }
                    if let (Some(controller), Some(progress), Some(sample)) =
                        (rung_controller.as_mut(), decode_progress, sample)
                    {
                        let rung = controller.covering(progress.extent);
                        metrics
                            .decode_rung_actual
                            .store(controller.width(rung) as u64, Ordering::Relaxed);
                        controller.observe_decode(rung, sample, progress.steps);
                    } else if rung_controller.is_some() {
                        metrics.decode_rung_actual.store(0, Ordering::Relaxed);
                    }
                    freed_last_tick = returned_slots.iter().flatten().count() < live;
                    slots = returned_slots;
                    if let Some(p) = decode_progress {
                        if let Some(prev) = last_decode_tick {
                            let gap_ms = t_returned.saturating_duration_since(prev).as_secs_f64()
                                * 1e3
                                / p.steps.get() as f64;
                            itl_tracker.observe(gap_ms);
                        }
                        last_decode_tick = Some(t_returned);
                    }
                    if !slots.iter().flatten().any(|s| !s.needs_prefill()) {
                        last_decode_tick = None;
                        if slots.iter().all(Option::is_none) {
                            itl_tracker.reset();
                        }
                    }
                    // Retired this tick (one may have ended on its first output), crossed its
                    // first tokens, or at the frame its next first-audio step waits for.
                    let present = slots.iter().flatten().filter(|s| s.first_out).count();
                    let mut crossed = first_before.saturating_sub(present) as u64;
                    for s in slots.iter_mut().flatten().filter(|s| s.first_out) {
                        crossed += u64::from(first_handoff(
                            s.speech.as_deref(),
                            s.out_ids.len(),
                            &mut s.first_out,
                            &mut s.first_handoff,
                        ));
                    }
                    if crossed > 0 {
                        await_first = Some(engaged_before.wrapping_add(crossed));
                    }
                    if let Some(b) = returned_bufs {
                        bufs_cache.insert(b.key, b);
                    }
                    obs = Some(returned_obs);
                    Metrics::add(&metrics.tokens, tokens_produced as u64);

                    // Health transition. On the transition INTO Dead (once):
                    // fail every remaining live slot with the fault — ticking
                    // them against a poisoned context could only re-error —
                    // and every later arrival is rejected at admission.
                    let was_dead = matches!(health, EngineHealth::Dead(_));
                    health = advance_health(health, tick_fault);
                    if !was_dead {
                        if let EngineHealth::Dead(f) = &health {
                            metrics
                                .engine_dead
                                .store(true, std::sync::atomic::Ordering::Relaxed);
                            tracing::error!(
                                %slug,
                                error_op = %f.operation,
                                error_code = f.code,
                                error_name = %f.name,
                                "engine dead: fatal device fault — rejecting new requests"
                            );
                            for slot in slots.iter_mut() {
                                fail_slot(
                                    slot,
                                    &arena,
                                    crate::RuntimeError::DeviceFault { info: f.clone() },
                                );
                            }
                        }
                    }
                }
                Err(e) => {
                    Metrics::inc(&metrics.serving.tick_errors);
                    tracing::error!(%slug, error = %e, "mux tick task panicked");
                    // Reinitialize; every in-flight slot is lost. Bufs cache
                    // and observer rebuild lazily — the panic is per-tick.
                    // The panicked closure dropped the slots without releasing
                    // their KV seq-slots — return them from the snapshot.
                    for h in kv_snapshot {
                        release_kv(&arena, Some(h));
                    }
                    slots = (0..capacity).map(|_| None).collect();
                    obs = None;
                }
            }
            // `due` again: a request that finished during the tick no longer sets the urgency.
            if let Some(dt) = &device_turn {
                turn.finish_if(dt, early_release, || {
                    tick_due(&slots, &waiting, cost_id, Instant::now())
                });
            }

            // Post-tick: drain OOB events from the executor. Handles faults,
            // checkpoints, and speculative verdicts. The channel is lock-free
            // on the hot (emit) side; drain is cold-path per tick.
            oob.drain_events(&mut oob_events);
            for ev in oob_events.drain(..) {
                use crate::exec::oob::OobKind;
                let kind_raw = ev.kind;
                match kind_raw {
                    x if x == OobKind::Fault as u16 => {
                        tracing::warn!(exec = ev.exec, arg0 = ev.arg0, "executor fault");
                    }
                    x if x == OobKind::Checkpoint as u16 => {
                        // §K tracing: record timestamp checkpoint.
                    }
                    x if x == OobKind::SpecVerdict as u16 => {
                        // Speculative decode acceptance length — handled by
                        // the multi-model orchestrator when wired.
                    }
                    _ => {}
                }
            }
        }
        metrics.decode_rung_actual.store(0, Ordering::Relaxed);
        metrics.decode_rung_admission.store(0, Ordering::Relaxed);
        metrics.decode_occupied_extent.store(0, Ordering::Relaxed);
        if crate::config::RuntimeConfig::process_get().bucket_log_s > 0 {
            metrics.buckets.log(&slug);
        }
    };
    let dispatcher = crate::config::Scoped::new(dispatcher_scope, dispatcher);
    if inline_tick {
        std::thread::Builder::new()
            .name(dispatcher_name)
            .spawn(move || {
                crate::exec::engine_thread::pin_serving();
                crate::exec::engine_thread::pin_rank(&dp_cpus);
                tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                    .expect("inline mux dispatcher runtime")
                    .block_on(dispatcher)
            })
            .expect("spawn inline mux dispatcher");
    } else {
        tokio::spawn(dispatcher);
    }

    ModelMux {
        retiring: Default::default(),
        completed,
        tx,
        metrics: handle_metrics,
        preempt: preempt_flag,
        preempt_notify,
        arrival_notify,
        ingress,
        preempted: Arc::new(std::sync::atomic::AtomicBool::new(false)),
        queue_cap: ingress_capacity,
        prefix_block_rows,
        mapped_rows,
        slot_resume_supported: resume_supported,
        overload_shed: overload_shed_handle,
    }
}

/// A dispatcher with no engine: each job is answered with `script(&job)`'s pieces, one token
/// each, then `Done` (`length` when the pieces reach `max_tokens`). For HTTP-level tests of
/// the handlers.
#[cfg(test)]
pub(crate) fn scripted_mux(
    script: impl Fn(&Job) -> Vec<String> + Send + Sync + 'static,
) -> ModelMux {
    let (tx, mut rx) = mpsc::channel::<MuxMsg>(64);
    tokio::spawn(async move {
        while let Some(msg) = rx.recv().await {
            let MuxMsg::Job(job, _) = msg else { continue };
            let pieces = script(&job);
            let n = pieces.len();
            for text in pieces {
                let logprobs = job.gen.params.logprobs.map(|_| {
                    Box::new(crate::text::logprobs::TokenLogprobs {
                        logprob: -0.25,
                        top: Vec::new(),
                    })
                });
                if job
                    .respond
                    .send(StreamChunk::Token {
                        id: 7,
                        text,
                        logprobs,
                        frame: None,
                    })
                    .await
                    .is_err()
                {
                    break;
                }
            }
            let reason = if n >= job.gen.max_tokens {
                FinishReason::Length
            } else {
                FinishReason::Stop
            };
            let usage = crate::serve::stream::TokenUsage {
                prompt_tokens: job.prompt_ids.len(),
                cached_tokens: 0,
                completion_tokens: n,
                think: None,
            };
            let _ = job
                .respond
                .send(StreamChunk::Done {
                    executed: n,
                    reason,
                    usage,
                })
                .await;
        }
    });
    ModelMux {
        retiring: Default::default(),
        completed: Default::default(),
        tx,
        metrics: Arc::new(Metrics::default()),
        preempt: Arc::new(std::sync::atomic::AtomicBool::new(false)),
        preempt_notify: Arc::new(tokio::sync::Notify::new()),
        arrival_notify: Arc::new(tokio::sync::Notify::new()),
        ingress: Arc::default(),
        preempted: Arc::default(),
        queue_cap: usize::MAX,
        prefix_block_rows: 0,
        mapped_rows: false,
        slot_resume_supported: false,
        overload_shed: Arc::default(),
    }
}

#[cfg(test)]
mod tests;

/// Host-path microbenchmarks, CPU only. Inputs by path: `HOSTBENCH_TOKENIZER` (a
/// `tokenizer.json`), `HOSTBENCH_PROMPTS` (a directory of `prompts-<L>.json`, JSON string arrays
/// of `vllm bench serve --dataset-name random` prompts) and `HOSTBENCH_TEXTS` (a JSON string array
/// of generated outputs to replay through the detokenizer). Encode splitting follows the serve
/// env (`PLOW_ENCODE_THREADS`, `PLOW_ENCODE_SPLIT_MIN`).
#[cfg(all(test, feature = "hf-tokenizer"))]
pub(crate) mod host_bench;

#[cfg(test)]
mod session_tests;
