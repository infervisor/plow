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

type DeliveryEntry = (mpsc::OwnedPermit<StreamChunk>, StreamChunk);

thread_local! {
    static TICK_DELIVERY: std::cell::RefCell<Option<Vec<DeliveryEntry>>> = const {
        std::cell::RefCell::new(None)
    };
}

fn delivery_worker() -> &'static std::sync::mpsc::Sender<Vec<DeliveryEntry>> {
    static WORKER: std::sync::OnceLock<std::sync::mpsc::Sender<Vec<DeliveryEntry>>> =
        std::sync::OnceLock::new();
    WORKER.get_or_init(|| {
        let (tx, rx) = std::sync::mpsc::channel::<Vec<DeliveryEntry>>();
        std::thread::Builder::new()
            .name("plow-delivery".into())
            .spawn(move || {
                while let Ok(batch) = rx.recv() {
                    let mut copies = std::collections::BTreeMap::new();
                    for (permit, mut chunk) in batch {
                        if let StreamChunk::Token {
                            frame: Some(frame), ..
                        } = &mut chunk
                        {
                            if let Some(pcm) = frame.pcm_mut() {
                                if let Err(error) = pcm.detach(&mut copies) {
                                    chunk = StreamChunk::Err(error);
                                }
                            }
                        }
                        permit.send(chunk);
                    }
                }
            })
            .expect("spawn speech delivery thread");
        tx
    })
}

struct TickDelivery;

impl TickDelivery {
    fn run<T>(enabled: bool, f: impl FnOnce() -> T) -> T {
        if !enabled {
            return f();
        }
        TICK_DELIVERY.with(|batch| {
            assert!(batch.borrow().is_none(), "nested delivery batch");
            *batch.borrow_mut() = Some(Vec::new());
        });
        let _flush = Self;
        f()
    }
}

impl Drop for TickDelivery {
    fn drop(&mut self) {
        if let Some(batch) = TICK_DELIVERY.with(|batch| batch.borrow_mut().take()) {
            if !batch.is_empty() {
                let _ = delivery_worker().send(batch);
            }
        }
    }
}

struct TickSender {
    inner: ChunkSender,
    batched: bool,
}

impl TickSender {
    fn new(inner: ChunkSender, batched: bool) -> Self {
        if batched {
            delivery_worker();
        }
        Self { inner, batched }
    }

    fn try_send(
        &self,
        chunk: StreamChunk,
    ) -> std::result::Result<(), mpsc::error::TrySendError<StreamChunk>> {
        if !self.batched {
            return self.inner.try_send(chunk);
        }
        let permit = match self.inner.clone().try_reserve_owned() {
            Ok(permit) => permit,
            Err(mpsc::error::TrySendError::Full(_)) => {
                return Err(mpsc::error::TrySendError::Full(chunk))
            }
            Err(mpsc::error::TrySendError::Closed(_)) => {
                return Err(mpsc::error::TrySendError::Closed(chunk))
            }
        };
        TICK_DELIVERY.with(|batch| {
            let mut batch = batch.borrow_mut();
            if let Some(batch) = batch.as_mut() {
                batch.push((permit, chunk));
                Ok(())
            } else {
                delivery_worker().send(vec![(permit, chunk)]).map_err(|e| {
                    let (_, chunk) = e.0.into_iter().next().expect("one delivery entry");
                    mpsc::error::TrySendError::Closed(chunk)
                })
            }
        })
    }

    async fn send(
        &self,
        chunk: StreamChunk,
    ) -> std::result::Result<(), mpsc::error::SendError<StreamChunk>> {
        if !self.batched {
            return self.inner.send(chunk).await;
        }
        let permit = self.inner.clone().reserve_owned().await.map_err(|_| ());
        let Ok(permit) = permit else {
            return Err(mpsc::error::SendError(chunk));
        };
        delivery_worker().send(vec![(permit, chunk)]).map_err(|e| {
            let (_, chunk) = e.0.into_iter().next().expect("one delivery entry");
            mpsc::error::SendError(chunk)
        })
    }
}

impl From<ChunkSender> for TickSender {
    fn from(inner: ChunkSender) -> Self {
        Self::new(inner, false)
    }
}

impl std::ops::Deref for TickSender {
    type Target = ChunkSender;
    fn deref(&self) -> &Self::Target {
        &self.inner
    }
}

#[cfg(test)]
mod delivery_tests {
    use super::*;

    fn token(id: u32) -> StreamChunk {
        StreamChunk::Token {
            id,
            text: String::new(),
            logprobs: None,
            frame: None,
        }
    }

    async fn next(rx: &mut mpsc::Receiver<StreamChunk>) -> StreamChunk {
        tokio::time::timeout(std::time::Duration::from_secs(5), rx.recv())
            .await
            .unwrap()
            .unwrap()
    }

    #[tokio::test]
    async fn tick_delivery_reserves_capacity_and_keeps_terminal_order() {
        let (tx, mut rx) = mpsc::channel(3);
        let tx = TickSender::new(tx, true);
        TickDelivery::run(true, || {
            tx.try_send(token(1)).unwrap();
            tx.try_send(token(2)).unwrap();
            tx.try_send(StreamChunk::Done {
                executed: 2,
                reason: FinishReason::Stop,
                usage: Default::default(),
            })
            .unwrap();
            assert_eq!(tx.capacity(), 0);
            assert!(matches!(
                tx.try_send(token(3)),
                Err(mpsc::error::TrySendError::Full(_))
            ));
            assert!(matches!(
                rx.try_recv(),
                Err(mpsc::error::TryRecvError::Empty)
            ));
        });
        for expected in [1, 2] {
            assert!(matches!(next(&mut rx).await, StreamChunk::Token {id, ..} if id == expected));
        }
        assert!(matches!(next(&mut rx).await, StreamChunk::Done { .. }));
        assert_eq!(tx.capacity(), 3);
    }

    #[tokio::test]
    async fn tick_delivery_unwind_and_out_of_tick_messages_preserve_order() {
        let (tx, mut rx) = mpsc::channel(3);
        let tx = TickSender::new(tx, true);
        assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            TickDelivery::run(true, || {
                tx.try_send(token(1)).unwrap();
                panic!("failed tick");
            });
        }))
        .is_err());
        tx.send(token(2)).await.unwrap();
        TickDelivery::run(true, || tx.try_send(token(3)).unwrap());
        for expected in [1, 2, 3] {
            assert!(matches!(next(&mut rx).await, StreamChunk::Token {id, ..} if id == expected));
        }
        drop(rx);
        assert!(matches!(
            tx.try_send(token(4)),
            Err(mpsc::error::TrySendError::Closed(_))
        ));
    }

    #[tokio::test]
    async fn legacy_delivery_remains_immediate_inside_a_batch() {
        let (tx, mut rx) = mpsc::channel(1);
        let tx = TickSender::new(tx, false);
        TickDelivery::run(true, || {
            tx.try_send(token(7)).unwrap();
            assert!(matches!(
                rx.try_recv().unwrap(),
                StreamChunk::Token { id: 7, .. }
            ));
        });
    }

    #[test]
    fn frame_budget_tracks_playback_and_reserves_downstream_work() {
        assert!(FrameBudget::for_stream(false, 0, 0).is_none());
        let inactive = FirstAudio::new(2).track_playback(false, 0, 0);
        assert!(inactive.frame_budget().is_none());
        let boundary = FirstAudio::new(u32::MAX as usize);
        assert_eq!(boundary.next(), u32::MAX as usize);
        #[cfg(target_pointer_width = "64")]
        {
            boundary.set_next(u32::MAX as usize + 1);
            assert_eq!(boundary.next(), u32::MAX as usize);
            let speech = SpeechJob {
                first_audio: Some(Arc::new(boundary)),
                ..Default::default()
            };
            assert!(!first_handoff(
                Some(&speech),
                u32::MAX as usize - 1,
                &mut true,
                &mut 0
            ));
        }
        assert_eq!(
            std::mem::size_of::<FirstAudio>(),
            2 * std::mem::size_of::<usize>()
        );
        let active = FirstAudio::new(2).track_playback(true, 1920, 24000);
        let audio = active.frame_budget().unwrap();
        assert_eq!(audio.frame_budget_ms(), Some(80.0));
        audio.set_playback_deadline(
            Instant::now() + std::time::Duration::from_secs(1),
            std::time::Duration::from_millis(20),
        );
        assert!(audio.frame_budget_ms().unwrap() > 900.0);
        audio.set_playback_deadline(audio.clock, std::time::Duration::from_millis(20));
        assert!(audio.frame_budget_ms().unwrap() < 0.001);
    }

    #[test]
    #[ignore = "CPU delivery performance replay; run through gpuq"]
    fn tick_delivery_replay_200() {
        let mut senders = Vec::new();
        let mut receivers = Vec::new();
        for _ in 0..200 {
            let (tx, rx) = mpsc::channel(33);
            senders.push(TickSender::new(tx, true));
            receivers.push(rx);
        }
        let mut times = Vec::new();
        let mut pool = crate::exec::packet_runtime::PacketHostBufferPool::host(200 * 1920 * 2, 1);
        let mut held = None;
        for tick in 0..1100u32 {
            assert!(
                pool.begin(200 * 1920 * 2),
                "delivery retained a pinned slab"
            );
            pool.writable().fill(tick as u8);
            let slab = unsafe { pool.complete() };
            let start = Instant::now();
            let chunks: Vec<_> = (0..200)
                .map(|slot| StreamChunk::Token {
                    id: slot,
                    text: String::new(),
                    logprobs: None,
                    frame: Some(SpeechFrame::Pcm(
                        crate::serve::stream::SpeechPcm::from_buffer(
                            slab.clone(),
                            slot as usize * 3840..(slot as usize + 1) * 3840,
                        )
                        .unwrap(),
                    )),
                })
                .collect();
            drop(slab);
            TickDelivery::run(true, || {
                for (tx, chunk) in senders.iter().zip(chunks) {
                    tx.try_send(chunk).unwrap();
                }
            });
            if tick >= 100 {
                times.push(start.elapsed().as_secs_f64() * 1e3);
            }
            if let Some((old_tick, old)) = held.take() {
                let old: crate::serve::stream::SpeechPcm = old;
                assert_eq!(old[0], i16::from_le_bytes([old_tick; 2]));
            }
            for (index, rx) in receivers.iter_mut().enumerate() {
                let Some(StreamChunk::Token {
                    frame: Some(frame), ..
                }) = rx.blocking_recv()
                else {
                    panic!("PCM delivery frame missing")
                };
                let SpeechFrame::Pcm(pcm) = frame else {
                    panic!("PCM payload missing")
                };
                assert_eq!(pcm.len(), 1920);
                assert_eq!(pcm[0], i16::from_le_bytes([tick as u8; 2]));
                if index == 0 {
                    held = Some((tick as u8, pcm));
                }
            }
        }
        times.sort_by(f64::total_cmp);
        let p99 = times[990];
        println!(
            "DELIVERY_REPLAY streams=200 samples={} p50_ms={:.6} p99_ms={p99:.6}",
            times.len(),
            times[500]
        );
        assert!(p99 < 1.5, "engine handoff p99 {p99}ms exceeds 1.5ms");
    }

    #[tokio::test]
    async fn pcm_slab_cancel_terminal_and_reuse_preserve_frame_ownership() {
        let mut pool = crate::exec::packet_runtime::PacketHostBufferPool::host(8, 1);
        assert!(pool.begin(8));
        pool.writable().copy_from_slice(&[1, 0, 2, 0, 3, 0, 4, 0]);
        let slab = unsafe { pool.complete() };
        let chunk = |bytes| StreamChunk::Token {
            id: 7,
            text: String::new(),
            logprobs: None,
            frame: Some(SpeechFrame::Pcm(
                crate::serve::stream::SpeechPcm::from_buffer(slab.clone(), bytes).unwrap(),
            )),
        };
        let first = chunk(0..4);
        let cancelled_frame = chunk(4..8);
        let next_generation = chunk(4..8);
        drop(slab);
        let (tx, mut rx) = mpsc::channel(3);
        let (cancel, cancelled) = mpsc::channel(1);
        let tx = TickSender::new(tx, true);
        let cancel = TickSender::new(cancel, true);
        TickDelivery::run(true, || {
            tx.try_send(first).unwrap();
            cancel.try_send(cancelled_frame).unwrap();
            drop(cancelled);
            tx.try_send(StreamChunk::Done {
                executed: 1,
                reason: FinishReason::Stop,
                usage: Default::default(),
            })
            .unwrap();
        });
        TickDelivery::run(true, || tx.try_send(next_generation).unwrap());
        let StreamChunk::Token {
            frame: Some(first), ..
        } = next(&mut rx).await
        else {
            panic!("first PCM")
        };
        assert!(matches!(next(&mut rx).await, StreamChunk::Done { .. }));
        let StreamChunk::Token {
            frame: Some(reused),
            ..
        } = next(&mut rx).await
        else {
            panic!("reused PCM")
        };
        assert!(pool.begin(8), "a socket retained the pinned root");
        pool.writable().fill(9);
        let _next = unsafe { pool.complete() };
        assert_eq!(&**first.pcm().unwrap(), [1, 2]);
        assert_eq!(&**reused.pcm().unwrap(), [3, 4]);
    }
}

// The `PLOW_PF_PACKLOG=1` tick accumulator. It is a DIFFERENT measurement from
// `exec/gpu.rs:3319`, which writes the per-launch `PACKLOG R=... rows=... bucket=...
// chunks=[...]` line the RTX-12 packing bench parses: that one prices a single prefill
// launch, this one prices the WHOLE mux tick and splits it prefill-vs-decode, which is
// what §DISAGG phase-0 needs to bound what disaggregation could recover.
//
// Both gated arms call it (`cuda` at the fused prefill+decode tick, `hsa` at the AMD tick,
// which is either/or), so a build without either feature has no caller — that is the shape
// that got it deleted once already. Keep the call sites and this module in the same commit.
#[allow(dead_code)]
mod packlog {
    use std::sync::atomic::{AtomicU64, Ordering};

    static PREFILL_NS: AtomicU64 = AtomicU64::new(0);
    static DECODE_NS: AtomicU64 = AtomicU64::new(0);
    static PREFILL_TICKS: AtomicU64 = AtomicU64::new(0);
    static DECODE_TICKS: AtomicU64 = AtomicU64::new(0);
    static DECODE_ROWS: AtomicU64 = AtomicU64::new(0);
    static TICKS: AtomicU64 = AtomicU64::new(0);

    /// One line per mux tick: when it ended, what its prefill pass and decode launch cost, and
    /// how many rows decoded. The cumulative summary below hides WHICH ticks carried prefill.
    /// `steps` is the decode quantum the launch ran, `tokens` the tokens the tick emitted, and
    /// `live`/`prefilling` the occupied slots and those still in prefill when the tick began.
    pub(crate) fn tick(
        prefill_ns: u64,
        decode_ns: u64,
        did_prefill: bool,
        rows: usize,
        steps: usize,
        tokens: usize,
        live: usize,
        prefilling: usize,
    ) {
        let t = crate::obs::serving::packlog_epoch().elapsed();
        eprintln!(
            "PACKLOG TICK t_ms={:.1} prefill_ms={:.2} decode_ms={:.2} did_prefill={} decode_rows={} \
             steps={} tokens={} live={} prefilling={}",
            t.as_secs_f64() * 1e3,
            prefill_ns as f64 / 1e6,
            decode_ns as f64 / 1e6,
            did_prefill as u8,
            rows,
            steps,
            tokens,
            live,
            prefilling
        );
    }

    /// Whether pack-log is active (`--pf-packlog` / `PLOW_PF_PACKLOG=1`).
    /// Reads from `RuntimeConfig::get()` — one atomic load, hot-path safe.
    pub(crate) fn on() -> bool {
        crate::config::RuntimeConfig::get().pf_packlog
    }

    /// Record one mux tick's prefill-pass and decode-launch wall times (ns).
    /// `rows` is the decode batch width that tick, so the reader can turn
    /// `decode_ns` into a per-row cost. Emits a cumulative summary every 1000
    /// ticks; the bench slices the log by line-count brackets for per-cell deltas.
    pub(crate) fn record(
        prefill_ns: u64,
        decode_ns: u64,
        did_prefill: bool,
        did_decode: bool,
        rows: usize,
    ) {
        if on() {
            let t = crate::obs::serving::packlog_epoch().elapsed();
            eprintln!(
                "PACKLOG PHASE t_ms={:.1} prefill_ms={:.2} decode_ms={:.2} did_prefill={} did_decode={} decode_rows={}",
                t.as_secs_f64() * 1e3,
                prefill_ns as f64 / 1e6,
                decode_ns as f64 / 1e6,
                did_prefill as u8,
                did_decode as u8,
                rows,
            );
        }
        PREFILL_NS.fetch_add(prefill_ns, Ordering::Relaxed);
        DECODE_NS.fetch_add(decode_ns, Ordering::Relaxed);
        if did_prefill {
            PREFILL_TICKS.fetch_add(1, Ordering::Relaxed);
        }
        if did_decode {
            DECODE_TICKS.fetch_add(1, Ordering::Relaxed);
            DECODE_ROWS.fetch_add(rows as u64, Ordering::Relaxed);
        }
        let n = TICKS.fetch_add(1, Ordering::Relaxed) + 1;
        if n % 1000 == 0 {
            eprintln!(
                "PACKLOG WALL prefill_ns={} decode_ns={} prefill_ticks={} decode_ticks={} \
                 decode_rows={} ticks={}",
                PREFILL_NS.load(Ordering::Relaxed),
                DECODE_NS.load(Ordering::Relaxed),
                PREFILL_TICKS.load(Ordering::Relaxed),
                DECODE_TICKS.load(Ordering::Relaxed),
                DECODE_ROWS.load(Ordering::Relaxed),
                n,
            );
        }
    }
}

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

    /// `PLOW_SHED_QUEUE_DEPTH` or automatic CoDel sustained-sojourn backpressure: when the
    /// standing queue has stayed deeply overloaded, shed excess arrivals with HTTP 429 so a load
    /// balancer can spill them and in-flight requests keep healthy TTFT and prefix-cache hits.
    fn shed_queue_depth(&self, is_import: bool) -> bool {
        let cap = crate::config::RuntimeConfig::process_get().shed_queue_depth;
        if cap > 0 {
            let waiting = self.metrics.queued_requests.load(Ordering::Relaxed)
                + self.metrics.prefill_waiting.load(Ordering::Relaxed);
            return waiting >= u64::from(cap);
        }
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
        if self.shed_queue_depth(job.opts.import.is_some()) {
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
            && self.shed_queue_depth(job.opts.import.is_some())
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
    /// The slot still holds a session that was evicted for this request; told to the engine
    /// once, before the prompt overwrites it.
    displaces: bool,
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
    fn needs_prefill(&self) -> bool {
        self.step == 0 && self.import.is_none()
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
        (e.batch(), e.decode_rungs())
    });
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
    let elastic_rung = rt_cfg.decode_elastic_rung.or(rt_cfg.decode_max_rung);
    let elastic_wait_ms = rt_cfg.decode_elastic_wait_ms as f64;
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
                            .with_fast_probe(crate::serve::policy::fast_probe()),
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
    #[cfg(feature = "cpu")]
    let compacts_rows = state
        .gpu_engine(&slug)
        .is_some_and(|e| e.lock().compacts_rows());
    #[cfg(not(feature = "cpu"))]
    let compacts_rows = false;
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
    let inline_tick = state.gpu_engine(&slug).is_some_and(|engine| {
        let g = engine.lock();
        g.is_gpu() || g.is_tpu()
    });
    #[cfg(not(any(feature = "cuda", feature = "hsa", feature = "cpu")))]
    let inline_tick = false;
    let dispatcher_name = format!("plow-mux-{slug}");
    let dp_cpus = state
        .dp_rank(&slug)
        .map(|(set, r)| set.ranks[r].cpus.clone())
        .filter(|cpus| !cpus.is_empty() && crate::config::RuntimeConfig::get().dp_numa_pin);
    let downstream = state.downstream(&slug);

    let completed = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let completed_seen = Arc::clone(&completed);
    let dispatcher_scope = crate::config::current_scope();
    let dispatcher = async move {
        let mut slots: Vec<Option<Slot>> = (0..capacity).map(|_| None).collect();
        let mut fair = Fair::default();
        let retention_widths = [capacity as u32];
        let mut retention = Retention::new(
            resume_supported,
            prefix_cache,
            kv_budget.map_or(kv_row_bytes, |b| b.bytes_per_token),
            if compacts_rows {
                &retention_widths
            } else {
                rung_widths.as_deref().unwrap_or(&[])
            },
        );
        let mut freed_last_tick = false;
        // Downstream engagements the next tick waits for: the count read before a tick plus the
        // streams whose first-output tokens it produced (the stage takes them first).
        let mut await_first: Option<u64> = None;
        let mut engaged_before = 0u64;
        let mut first_before = 0usize;
        let mut load = LoadEstimator::default();
        let mut last_decode_tick: Option<Instant> = None;
        let mut observed_itl_ms: f64 = 0.0;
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
        let engine_thread = (has_gpu && !inline_tick)
            .then(|| crate::exec::engine_thread::EngineThread::spawn(format!("plow-eng-{slug}")));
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
            let occupied_extent = if compacts_rows {
                slots.iter().filter(|s| s.is_some()).count().max(1)
            } else {
                slots
                    .iter()
                    .rposition(Option::is_some)
                    .map(|i| i + 1)
                    .unwrap_or(1)
            };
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
            if crate::serve::policy::observe(crate::serve::policy::Load {
                width: occupied_extent,
                queued,
                kv_used,
            }) {
                Metrics::inc(&metrics.serve_mode_switches);
            }
            metrics.serve_mode.store(
                u64::from(
                    crate::serve::policy::class() == crate::serve::policy::Class::HighConcurrency,
                ),
                Ordering::Relaxed,
            );
            if let Some(rc) = rung_controller.as_mut() {
                rc.set_fast_probe(crate::serve::policy::fast_probe());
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
                let prefix_pressure = if queued > 0 || controller.in_elastic_burst() {
                    prefix_probe.as_ref().map_or(0.0, |p| p.device_pressure())
                } else {
                    0.0
                };
                let cur_itl_ms = if last_decode_tick.is_some() {
                    observed_itl_ms
                } else {
                    0.0
                };
                let decision = controller.decide(RungLoad {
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
                });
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
                crate::serve::policy::observe_prefill(crate::serve::policy::PrefillLoad {
                    overflow_rows,
                    queued: waiting.len() + rx.len(),
                    top_rows,
                    kv_used,
                });
                metrics.prefill_launch_rows.store(
                    pf_launch_rows(request_rows, top_rows).0 as u64,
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
                let device_quantum = crate::serve::policy::decode_k(false, token_group);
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

            // A stream's first-output tokens just came out: its downstream launch, a few hundred
            // microseconds of host handoff away, goes ahead of this tick (both take the device).
            if let Some(want) = await_first.take() {
                // A render takes this turn before it engages.
                if turn.held() {
                    turn.release();
                }
                downstream.engaged_to(want, FIRST_HANDOFF).await;
            }
            // A downstream stage rendering a first chunk has the device to itself.
            while downstream.urgent() && !preempt_seen.load(Ordering::Acquire) {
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
                            // Asymmetric peak-envelope tracker: fast attack (0.18) on ITL spikes,
                            // slow decay (0.025) across brief decode pauses between prefills so
                            // closed-loop admission does not oscillate on 100ms gaps.
                            if observed_itl_ms <= 0.0 {
                                observed_itl_ms = gap_ms;
                            } else {
                                let alpha = if gap_ms > observed_itl_ms {
                                    0.18
                                } else {
                                    0.025
                                };
                                observed_itl_ms += alpha * (gap_ms - observed_itl_ms);
                            }
                        }
                        last_decode_tick = Some(t_returned);
                    }
                    if !slots.iter().flatten().any(|s| !s.needs_prefill()) {
                        last_decode_tick = None;
                        if slots.iter().all(Option::is_none) {
                            observed_itl_ms = 0.0;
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
                #[cfg(any(feature = "hsa", feature = "cuda"))]
                if let Some(cpus) = dp_cpus {
                    if let Err(e) = crate::exec::engine_affinity::pin_current_thread(&cpus) {
                        tracing::warn!(error = %e, "dp: pinning the rank's dispatcher failed; left unpinned");
                    }
                }
                #[cfg(not(any(feature = "hsa", feature = "cuda")))]
                let _ = dp_cpus;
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

/// A message leaves the channel without its job being queued or seated (the dispatcher exits).
fn note_dequeued(msg: &MuxMsg, metrics: &Metrics) {
    if matches!(msg, MuxMsg::Job(_, _)) {
        note_left(metrics);
    }
}

/// A job leaves the queue: seated, answered or dropped.
fn note_left(metrics: &Metrics) {
    metrics.queued_requests.fetch_sub(1, Ordering::Relaxed);
}

fn note_drain(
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

/// Moves every message on the channel into the dispatcher: jobs onto the back of `waiting`
/// (`drain_waiting_session` seats them in seat order), drains into the drain state. Returns the
/// jobs moved.
#[allow(clippy::too_many_arguments)]
fn drain_channel(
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
            MuxMsg::Job(mut job, arrived) => {
                note_arrival(job.arrived, load, metrics);
                // A host-tier boundary this prompt would attach starts its restore now, so
                // the copy overlaps the queueing (`VmmKv::enable_host_tier`). One pool lock
                // per arrival, nothing when the tier is off.
                if let Some(p) = prefix.filter(|p| p.host_tier()) {
                    if job.opts.prefix.is_none() {
                        job.opts.prefix = Some(p.key(&job.prompt_ids));
                    }
                    p.prefetch(&job.prompt_ids, job.opts.prefix.as_ref());
                }
                waiting.push_back((job, arrived));
                jobs += 1;
            }
            MuxMsg::Drain(done) => note_drain(done, draining, drain_done, late_drains),
        }
    }
    jobs
}

fn note_arrival(now: Instant, load: &mut LoadEstimator, metrics: &Metrics) {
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

use crate::sched::admission::{reserved_kv_rows, reserved_kv_rows_with_cap, seat, Denied};

/// How long a request may sit in `waiting` before it stops yielding to younger arrivals, as a
/// multiple of the SLO. The queue is backfill-first on purpose — a small request should take a
/// slot a large one cannot use — but unbounded backfill is precisely what starves the large one,
/// because every small admission it yields to shrinks the budget it is waiting for.
const AGING_SLO_MULTIPLE: f64 = 4.0;
/// Floor under the aging bound, so a tiny `--slo-ms` cannot turn the queue strictly FIFO.
const AGING_FLOOR_MS: f64 = 1_000.0;
/// How long a request may sit in `waiting` at all, as a multiple of the SLO.
const QUEUE_TTL_SLO_MULTIPLE: f64 = 40.0;
/// Floor under the TTL. Deliberately far above the aging bound: a 70k prompt queueing behind
/// live sequences for several seconds is the system working, not a failure, so the TTL only
/// catches a request nothing is going to serve.
const QUEUE_TTL_FLOOR_MS: f64 = 30_000.0;

/// Wait after which a queued request blocks the backfill behind it.
#[inline]
fn queue_aging_ms(slo_ms: f64) -> f64 {
    (slo_ms.max(0.0) * AGING_SLO_MULTIPLE).max(AGING_FLOOR_MS)
}

/// Wait after which a queued request is shed: never under the throughput class, else derived.
#[inline]
fn queue_ttl_ms(slo_ms: f64) -> f64 {
    queue_ttl_with(slo_ms, crate::serve::policy::queue_ttl_ms())
}

/// `Some(ms <= 0)` never sheds.
#[inline]
fn queue_ttl_with(slo_ms: f64, set: Option<f64>) -> f64 {
    match set {
        Some(ms) if ms > 0.0 => ms,
        Some(_) => f64::INFINITY,
        None => (slo_ms.max(0.0) * QUEUE_TTL_SLO_MULTIPLE).max(QUEUE_TTL_FLOOR_MS),
    }
}

/// What to do with an entry in `waiting` before it is retried.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Queued {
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
fn queue_verdict(closed: bool, waited_ms: f64, slo_ms: f64, class: JobClass) -> Queued {
    if closed {
        Queued::Disconnected
    } else if waited_ms > queue_ttl_ms(slo_ms) * class.ttl_scale() {
        Queued::Expired
    } else {
        Queued::Retry
    }
}

/// Whether the decode quantum drops to one step. Prefill is pending, so the next chunk must not
/// wait behind a K-step quantum. With nothing queued, a slot freed last tick counts too: its
/// successor is usually a round trip away, and a K-step quantum lets the next completion land in
/// the same wave (two prefills back to back; 15000/C4 TTFT 1099 -> 627 ms). With a queue, only a
/// waiter that can be seated now is worth the single step: at saturation there is always a queue,
/// and dropping to one step for it alone meant the K = 8 quantum never ran. A slot the quantum
/// would finish needs nothing here: the engine already ends the quantum at the first row's
/// `max_tokens`, so its seat frees at the end of the quantum.
fn quantum_yields(
    prefilling: bool,
    freed_last_tick: bool,
    queued: bool,
    seatable: impl FnOnce() -> bool,
) -> bool {
    prefilling || if queued { seatable() } else { freed_last_tick }
}

/// The queue head could take an idle slot inside the admission window now: the KV budget (live
/// sequences; retained rows give way) and the downstream stage both have room for it.
fn waiter_seatable(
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
    let normal_reserve = crate::config::RuntimeConfig::get().kv_reserve_output_tokens() as usize;
    let soft_reserve = crate::config::RuntimeConfig::get().kv_soft_reserve_output_tokens() as usize;
    let effective_cap =
        if soft_reserve > 0 && (normal_reserve == 0 || soft_reserve < normal_reserve) {
            soft_reserve
        } else {
            normal_reserve
        };
    let want =
        reserved_kv_rows_with_cap(head.prompt_ids.len(), head.gen.max_tokens, 0, effective_cap)
            * (1 + pair as u64);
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
fn seat_order(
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
struct Fair {
    round: u64,
    next: FxHashMap<u64, u64>,
}

/// Tenants [`Fair`] remembers before it forgets those with no job past the current round.
const FAIR_TENANTS: usize = 4096;

impl Fair {
    fn start(&mut self, tenant: Option<u64>) -> u64 {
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

    fn seated(&mut self, round: u64) {
        self.round = self.round.max(round);
    }
}

/// The head of the queue keeps its seat against [`cache_first`] once it has waited this long.
const CACHE_FIRST_WAIT_MS: f64 = QUEUE_TTL_FLOOR_MS;

/// Cache-aware admission, the throughput class's retention rule: of the waiters in the head's
/// class (`heads` = class and wait per waiter, in seat order; `rows` = rows each attaches from
/// the prefix cache), seat first the one attaching the most rows when that beats the head by a
/// block. FIFO under cyclic session reuse seats exactly the session whose prefix LRU evicted
/// last; this seats sessions still cached, so their turns keep it. The head keeps its seat once
/// it has waited [`CACHE_FIRST_WAIT_MS`]. Returns the waiter to seat ahead of the head.
fn cache_first(heads: &[(JobClass, f64)], rows: &[u32], block: u32) -> Option<usize> {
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
fn waited_ms(now: Instant, arrived: Instant) -> f64 {
    now.saturating_duration_since(arrived).as_secs_f64() * 1e3
}

/// How long a request waits at admission for its boundary's host restore (a 170 MB boundary
/// lands in under 10 ms; a backlog of them is the bound).
const RESTORE_HOLD_MS: f64 = 50.0;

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
fn drain_waiting(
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
    )
}

#[allow(clippy::too_many_arguments)]
fn drain_waiting_session(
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
) {
    waiting.retain(|(job, arrived)| {
        let class = job.opts.class;
        match queue_verdict(
            job.respond.is_closed(),
            waited_ms(now, *arrived),
            slo_ms,
            class,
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
                        queue_ttl_ms(slo_ms) * class.ttl_scale()
                    ))));
                false
            }
        }
    });

    let lim = admission_limit.min(slots.len());
    if waiting.is_empty() || !slots[..lim].iter().any(Option::is_none) {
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
    let aging = queue_aging_ms(slo_ms);
    // Attachable rows per waiter, once per pass: admissions within it barely move the cache.
    let probe = prefix.filter(|_| {
        crate::serve::policy::cache_aware_admission()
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
            if waited_ms(now, arrived) < RESTORE_HOLD_MS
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
fn admit_into(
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
fn admit_session(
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
    let normal_reserve = crate::config::RuntimeConfig::get().kv_reserve_output_tokens() as usize;
    let soft_reserve = crate::config::RuntimeConfig::get().kv_soft_reserve_output_tokens() as usize;
    let seq_upper =
        reserved_kv_rows_with_cap(job.prompt_ids.len(), job.gen.max_tokens, 0, normal_reserve)
            as i64;
    // A CFG pair holds two engine slots' KV.
    let want = seq_upper as u64 * (1 + pair as u64);
    let soft_want = if soft_reserve > 0 && (normal_reserve == 0 || soft_reserve < normal_reserve) {
        let soft_upper =
            reserved_kv_rows_with_cap(job.prompt_ids.len(), job.gen.max_tokens, 0, soft_reserve)
                as i64;
        Some(soft_upper as u64 * (1 + pair as u64))
    } else {
        None
    };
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
        displaces: retention.table.take_displaced(idx),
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
fn slot_free(slots: &[Option<Slot>], i: usize) -> bool {
    slots[i].is_none() && !(i % 2 == 1 && slots[i - 1].as_ref().is_some_and(|s| s.cfg.is_some()))
}

/// Return a slot's KV blocks to the arena (no-op when the slot never got one).
fn release_kv(arena: &Option<SharedKvState>, handle: Option<SlotHandle>) {
    if let (Some(a), Some(h)) = (arena.as_ref(), handle) {
        a.lock().arena.release_slot(h);
    }
}

/// Terminate a failing slot: release its KV allocation and notify the client.
#[allow(dead_code)]
fn fail_slot(slot_opt: &mut Option<Slot>, arena: &Option<SharedKvState>, err: crate::RuntimeError) {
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
fn quarantine_tick_resources<R>(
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
fn fail_feeds(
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
async fn preempt_slots(slots: &mut [Option<Slot>], arena: &Option<SharedKvState>) {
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
const TERMINAL_DELIVERY: std::time::Duration = std::time::Duration::from_millis(250);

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
fn refresh_indirection<I>(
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
fn live_kv_rows(slots: &[Option<Slot>]) -> impl Iterator<Item = SlotHandle> + '_ {
    slots.iter().filter_map(|s| s.as_ref()?.kv)
}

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
fn run_one_tick(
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
    for slot in slots.iter_mut() {
        if slot.as_ref().is_some_and(|s| s.parked_at.is_some()) {
            flush_parked(slot, &arena);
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
        let seq_compacts_rows = guard.compacts_rows();
        #[cfg(any(feature = "hsa", feature = "cpu", feature = "cuda"))]
        if let Some(e) = guard.seq_engine_mut() {
            e.bind_engine_thread();
            let stop = Arc::clone(e.stop_ids());
            let b = e.batch();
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
            for (i, s) in slots.iter_mut().enumerate().take(b) {
                if let Some(s) = s.as_mut().filter(|s| s.displaces) {
                    e.keep_displaced(i);
                    s.displaces = false;
                }
            }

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
            if !e.host_sampling()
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
                == 2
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
                    if feeds.len() + completing > 0 && pack.len() >= e.token_batch_min_members() {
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
                        let mixed_decode = if !feeds.is_empty() && tick_fault.is_none() {
                            let extent = if seq_compacts_rows {
                                feeds.len()
                            } else {
                                decode_feed_extent(&feeds).unwrap_or(feeds.len())
                            };
                            Some(DecodeProgress {
                                extent,
                                steps: std::num::NonZeroUsize::new(1).expect("1 != 0"),
                                plain: false,
                            })
                        } else {
                            None
                        };
                        return (
                            slots,
                            bufs,
                            obs,
                            tokens_this_tick,
                            true,
                            tick_fault,
                            mixed_decode,
                        );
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
            while hold != PfHold::Held {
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
                                            .pf_pos = frontier;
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
                                    slot.pf_pos = frontier;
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
            let remaining = feeds
                .iter()
                .filter_map(|&(i, _)| slots[i].as_ref())
                .map(|slot| {
                    slot.gen
                        .max_tokens
                        .saturating_sub(slot.out_ids.len())
                        .min(slot.chain_left())
                })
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
                crate::serve::policy::decode_k(true, 1) as usize,
            );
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
                let call_res = e.step_batch(&feeds);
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
                    decode_progress = if seq_compacts_rows {
                        (!feeds.is_empty())
                            .then(|| std::num::NonZeroUsize::new(quantum))
                            .flatten()
                            .map(|steps| DecodeProgress {
                                extent: feeds.len(),
                                steps,
                                plain: true,
                            })
                    } else {
                        completed_decode(&feeds, quantum)
                    };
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

#[cfg_attr(not(feature = "hsa"), allow(dead_code))]
/// Decode feeds: every live slot past prefill, with its last token.
#[cfg(feature = "cuda")]
fn gpu_decode_feeds(slots: &[Option<Slot>], cap: usize) -> Vec<(usize, u32)> {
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
fn gpu_pipe_rows(feeds: &[(usize, u32)], slots: &[Option<Slot>]) -> bool {
    !feeds.is_empty()
        && feeds.iter().all(|&(i, _)| {
            slots[i]
                .as_ref()
                .map(|s| gpu_argmax_eligible(&s.gen.params) && !s.plain_decode())
                .unwrap_or(true)
        })
}

fn deferred_token(tokens: &[u32], slot: usize, step: usize, quantum: usize) -> Result<u32> {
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
fn service_sample(ms: f64, did_prefill: bool) -> Option<f64> {
    (ms > 0.0 && !did_prefill).then_some(ms)
}

/// A prefill launch's fixed cost, in rows.
#[cfg(feature = "cuda")]
fn pf_chunk_cost_rows() -> usize {
    crate::exec::gpu::PF_CHUNK_COST_ROWS
}

/// Reads `RuntimeConfig::get().pf_interleave_rows()`.
#[cfg(feature = "cuda")]
fn pf_interleave_rows() -> usize {
    crate::config::RuntimeConfig::get().pf_interleave_rows()
}

/// Packed prefill rows per launch while requests decode, and the launch rows riders included:
/// `PLOW_PF_INTERLEAVE` when set (`0` pins the widest launch), else the objective's width
/// (`policy::prefill_launch_rows`). The objective's width bounds the whole launch like a ladder
/// top: bounding only the prompt rows ran 2048 of them + 3 riders as a 4096-row launch (E4B c64,
/// 31 of 98 launches; tok/s -14%).
#[cfg(feature = "cuda")]
fn pf_launch_rows(request: usize, top: usize) -> (usize, usize) {
    match crate::config::RuntimeConfig::get().pf_interleave {
        Some(_) => (pf_interleave_rows().min(top), top),
        None => {
            let rows = crate::serve::policy::prefill_launch_rows(request, top);
            (rows, rows)
        }
    }
}

/// Share of the KV-capacity budget the live sequences reserve (0 without a budget).
/// KV bytes the seated sequences reserve, each charged as admission charges it.
fn reserved_kv_bytes(budget: crate::sched::admission::KvBudget, slots: &[Option<Slot>]) -> u64 {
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

fn kv_used(kv_budget: Option<crate::sched::admission::KvBudget>, slots: &[Option<Slot>]) -> f64 {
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
fn queue_pack_rows(rows: &[usize], chunk_cost: usize, bound: usize) -> usize {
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
fn trim_for_riders(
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
fn rider_cut(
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
fn cut_pack_tail(pack: &mut Vec<(usize, usize, usize)>, mut rows: usize) {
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
const CO_SCHED_DECODE_ONLY_ROWS: usize = 256;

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
fn co_sched_prefill_rows(bucket: usize, interleave: usize) -> usize {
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
fn pf_defer_decode() -> bool {
    crate::config::RuntimeConfig::get().pf_defer_decode
}

#[cfg(feature = "cuda")]
fn gpu_prefill_should_yield(has_feeds: bool, defer_decode: bool, slot: Option<&Slot>) -> bool {
    has_feeds || (!defer_decode && slot.is_some_and(|s| s.step > 0 && !s.respond.is_closed()))
}

#[cfg(any(feature = "hsa", feature = "cpu", feature = "cuda"))]
fn amd_prefill_tick_cap(has_decode: bool, defer_decode: bool, interleave: u32) -> u32 {
    if !has_decode || defer_decode || interleave == 0 {
        u32::MAX
    } else {
        interleave
    }
}

#[cfg(any(feature = "hsa", feature = "cpu", feature = "cuda"))]
#[derive(Clone, Copy, Debug, PartialEq)]
enum PfHold {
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
fn amd_pf_hold(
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
fn amd_defer_decode(enabled: bool, prefill_remains: bool) -> bool {
    enabled && prefill_remains
}

/// A quantum of whole token groups when it holds at least one (Veena's 7-code frames: 8 -> 7).
/// Measured H100 Veena served: c1 TTFA 100.0 -> 89.4 ms, stream c8 19.1 -> 20.2 aps.
fn group_aligned(steps: u32, group: usize) -> u32 {
    let g = group as u32;
    if g > 1 && steps >= g {
        steps / g * g
    } else {
        steps
    }
}

fn multistep_requested(remaining: usize, scheduler_steps: usize, configured: usize) -> usize {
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
fn amd_multistep_requested(remaining: usize, enabled: bool, configured: usize) -> usize {
    if !enabled {
        return 1;
    }
    remaining.min(configured.max(1))
}

#[cfg(any(feature = "hsa", feature = "cpu", feature = "cuda"))]
fn amd_prefill_pick(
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
fn amd_slo_plan(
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
fn amd_token_batch_pack(candidates: &[(usize, Instant, u32)], capacity: u32) -> Vec<(usize, u32)> {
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
fn amd_mixed_prefill_pack(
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
fn amd_prefill_pack(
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
fn amd_packed_frontier_updates(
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
fn amd_failed_pack_slots(
    members: impl IntoIterator<Item = usize>,
    feeds: &[(usize, u32)],
) -> Vec<usize> {
    members
        .into_iter()
        .chain(feeds.iter().map(|&(slot, _)| slot))
        .collect()
}

#[cfg(any(feature = "hsa", feature = "cpu", feature = "cuda"))]
fn rejected_pack_slot(reason: &str) -> Option<usize> {
    let (_, after) = reason.split_once("slot ")?;
    let digits: String = after.chars().take_while(|c| c.is_ascii_digit()).collect();
    digits.parse().ok()
}

/// Arrival order key for the step planner: smaller is older.
#[cfg(any(feature = "cuda", feature = "hsa", feature = "cpu"))]
fn arrival_key(arrived: Instant, now: Instant) -> u64 {
    u64::MAX - u64::try_from(now.saturating_duration_since(arrived).as_nanos()).unwrap_or(u64::MAX)
}

/// Prefill rows still owed: every seated prompt's unsent rows plus the queued prompts'. The ITL
/// budget yields when this exceeds one full launch; the launch candidates alone are capped
/// slices (`pf_plan_slice` under the chunk cap) and miss both the remainders and the queue.
#[cfg(feature = "cuda")]
fn itl_backlog_rows(seated_unsent: impl IntoIterator<Item = usize>, queued_rows: usize) -> usize {
    seated_unsent
        .into_iter()
        .fold(queued_rows, usize::saturating_add)
}

/// [`itl_backlog_rows`] over the seated prompts of `slots[..cap]`.
#[cfg(feature = "cuda")]
fn itl_owed_rows(slots: &[Option<Slot>], cap: usize, withheld: usize, queued_rows: usize) -> usize {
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
fn itl_rung_rows(e: &crate::exec::gpu::GpuEngine, rung: usize, decode_rows: usize) -> usize {
    rung.max(e.pf_cover_rows(decode_rows * 2))
}

#[cfg(feature = "cuda")]
fn pf_itl_budget_ms() -> u32 {
    crate::config::RuntimeConfig::get().pf_itl_budget_ms
}

#[cfg(feature = "cuda")]
fn pf_itl_force() -> bool {
    crate::config::RuntimeConfig::get().pf_itl_force()
}

/// Backlog-gated ITL budget (ms): holds `base_ms` while owed rows fit one launch
/// (`<= budget_max`) or `force` is set, and yields to full-launch throughput (`None`) once
/// backlog exceeds one launch so prefill-bound bursts neither starve capacity nor chop long
/// prompts into extra FP8-KV prefill chunks.
#[cfg(feature = "cuda")]
fn effective_itl_budget_ms(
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
    } else {
        None
    }
}

#[cfg(feature = "cuda")]
fn pf_admit_overlap() -> bool {
    crate::config::RuntimeConfig::get().pf_admit_overlap
}

/// Waiting prompt rows once every slot below `ceiling` (the widest admission limit) is occupied;
/// 0 while one is free.
#[cfg(feature = "cuda")]
fn overflow_rows(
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
struct WindowAdmit {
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
struct AdmitRoom {
    ready: usize,
    left: usize,
}

/// Rows the launch being formed takes: `launch_cap`, or the ITL budget's rung when it applies.
#[cfg(feature = "cuda")]
fn admit_launch_rows(launch_cap: usize, itl_rung: Option<usize>) -> usize {
    itl_rung.map_or(launch_cap, |rung| launch_cap.min(rung))
}

#[cfg(feature = "cuda")]
impl AdmitRoom {
    fn new(ready: usize, launch_rows: usize, decode_rows: usize) -> Self {
        Self {
            ready,
            left: launch_rows.saturating_sub(decode_rows + ready),
        }
    }

    /// Nothing admitted to launch yet: admitting now is the only way the GPU gets work.
    fn fits(&self, rows: usize) -> bool {
        self.ready == 0 || rows <= self.left
    }

    /// A fresh prompt of `rows` uncached rows: this launch takes at most one `chunk_cap` slice of
    /// it, as `ready` and [`Self::add`] count.
    fn fits_prompt(&self, rows: usize, chunk_cap: usize) -> bool {
        self.fits(rows.min(chunk_cap))
    }

    fn add(&mut self, rows: usize) {
        self.ready += rows;
        self.left = self.left.saturating_sub(rows);
    }
}

/// Admit `jobs` in order. Inside a launch window (`bounded`) the first always runs and the rest
/// only while the launch still runs: admission past the device's end delays this tick's tokens.
#[cfg(feature = "cuda")]
fn admit_window(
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
enum WindowMode {
    /// After the launch completed: the tick's wall time is the launch plus the admissions.
    Serial,
    /// Inside the launch window, ended while the device still ran: the launch hid it.
    Hidden,
    /// Inside the launch window, ran past the device's end: where the launch ended is unknown.
    Overran,
}

#[cfg(feature = "cuda")]
#[derive(Clone, Copy, Debug)]
struct WindowTime {
    admit_ms: f64,
    mode: WindowMode,
}

/// The launch time `RideCost` observes for a launch measured as `ms` (enqueue to completion,
/// tick wall time) that carried window admissions. Serial admissions add their host time to the
/// wall time, so it comes off exactly. Admissions hidden in the window cost nothing on the
/// device path; the restores they queued behind the launch stay in (one D2D snapshot copy each,
/// ~0.1 ms against a 25+ ms launch). An admission that ran past the device's end hides where the
/// launch ended, so that launch is not observed.
#[cfg(feature = "cuda")]
fn ride_launch_ms(ms: f64, window: Option<WindowTime>) -> Option<f64> {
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
fn restore_prefix(
    request: &mut Option<crate::memory::vmm::PrefixKey>,
    job: Option<crate::memory::vmm::PrefixKey>,
) {
    if request.is_none() {
        *request = job;
    }
}

/// Apply [`admit_window`]'s outcomes to the slot table, as the pre-launch admission would have.
#[cfg(feature = "cuda")]
fn apply_window(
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
fn pf_chunk_rows() -> usize {
    crate::config::RuntimeConfig::get().pf_chunk_rows()
}

/// Pack prompt rows and optional decode feeds under the prefill quantum. Compact outputs
/// stop the pass before another launch can overwrite their logits. The legacy
/// route leaves the last prompt row for decode.
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn gpu_prefill_batched_pass(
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
) -> Option<crate::DeviceErrorInfo> {
    use crate::exec::gpu::PfBatchReq;

    completed.clear();
    *dev_sampled = false;
    // A CFG pair's partner row has no slot entry of its own, and its uncond logits are read at
    // the owner's row + 1: the unified batch carries neither, so pairs take the ordinary path.
    let mut unified =
        e.token_batch_enabled() && !slots.iter().take(cap).flatten().any(|s| s.cfg.is_some());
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
        let (cap, max) = pf_launch_rows(e.pf_request_max_rows(), budget_max);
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
    let adaptive = crate::serve::policy::adaptive_packing();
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
                let publish =
                    e.pf_publish_cap(i, pf_pos)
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

/// Whether this tick's depth-packet prompts take the packed pass: two or more prompts to prefill
/// (one launch, and their first frames in one depth launch), or a prompt already admitted to it.
/// A lone prompt with nothing decoding prefills serially: its first frame then needs no extra
/// decode step (c1 TTFA, Qwen3-TTS H100: 19.6 vs 21.4 ms). Beside decoding rows it packs, so those
/// rows share its launch instead of waiting out a serial prefill. A live CFG pair keeps the tick serial, and a prompt part way
/// through serial prefill keeps it serial until done (packed admission restarts a slot).
#[cfg(feature = "cuda")]
fn gpu_depth_packs(e: &crate::exec::gpu::GpuEngine, slots: &[Option<Slot>], cap: usize) -> bool {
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
fn depth_route_packs(
    enabled: bool,
    engine_packs: bool,
    slots: &[Option<Slot>],
    cap: usize,
    ready: impl Fn(usize) -> bool,
) -> bool {
    enabled && engine_packs && depth_prompts_pack(slots, cap, ready)
}

#[cfg(any(feature = "cuda", test))]
fn depth_prompts_pack(slots: &[Option<Slot>], cap: usize, ready: impl Fn(usize) -> bool) -> bool {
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
fn depth_prompt_can_pack(s: &Slot) -> bool {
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
fn depth_cached_tails(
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
fn depth_seed_rows(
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
fn speech_prefix_keys(s: &Slot) -> Option<Vec<u64>> {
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
fn configure_speech_prefix(e: &mut crate::exec::gpu::GpuEngine, i: usize, s: &Slot) {
    if s.speech.is_some() {
        let ready = speech_prefix_keys(s).is_some_and(|keys| e.stage_speech_prefix(i, &keys));
        e.set_prefix_attach(i, ready);
    }
}

#[cfg(any(feature = "cuda", test))]
fn reconcile_slot_prefix(s: &mut Slot, epoch: u64) {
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
fn fit_speech_budget(slot: &mut Slot, max_ctx: usize) {
    if slot.speech.is_some() {
        let room = max_ctx.saturating_sub(slot.prompt_ids.len()).max(1);
        slot.gen.max_tokens = slot.gen.max_tokens.min(room);
    }
}

/// Seat every waiting P/D decode job from its KV image: the slot then stands where its own
/// prefill would leave it, and the prefill rank's first token is produced here.
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn gpu_seat_imports(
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
fn gpu_export_slot(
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
fn seq_release_slot(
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

#[cfg(any(feature = "hsa", feature = "cpu", feature = "cuda"))]
fn seq_seat_imports(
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
fn gpu_prefill_advance(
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
fn gpu_speech_prefill_inputs(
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
const OVERLAY_KEEP: u32 = 0xFFFF_FFFE;

/// The chunk-relative overlay index for launch rows `[c0, c0 + window)`: the overlay rows
/// `lo..hi` whose prompt positions fall there, renumbered from 0; every other row `rest`
/// (`u32::MAX` = token-table row, [`OVERLAY_KEEP`] = the earlier embed op's row).
#[cfg(any(feature = "cuda", test))]
fn speech_overlay_index(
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
fn pack_row(slots: &[Option<Slot>], i: usize) -> Option<(&Slot, usize)> {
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
fn pack_owner(slots: &[Option<Slot>], i: usize) -> Option<usize> {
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
fn set_pack_frontier(slots: &mut [Option<Slot>], i: usize, frontier: usize) {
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
fn packed_prompt_done(slots: &[Option<Slot>], i: usize, withheld: usize) -> bool {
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
fn speech_pack_overlay(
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
fn gpu_speech_pack_inputs(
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
fn gpu_speech_pack_codes(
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
fn gpu_speech_prompt_done(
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

/// The per-step stochastic draw for one slot, with the request's OpenAI `seed`
/// mixed in.
///
/// EVERY sampling site goes through this. The three that mattered each called
/// a seedless draw helper directly, so `seed` was honoured only on the
/// no-bucket reference path — i.e. only where there is no model to sample from.
fn slot_rng01(slot: &Slot) -> f32 {
    crate::serve::seeded_unit_with(&slot.prompt_ids, &slot.out_ids, slot.step, slot.gen.seed)
}

/// The draw for the `k`-th token of a device multi-step quantum. Tokens produced inside the
/// quantum are not on the host yet, so the draw keys on the quantum-start history and the step.
#[cfg(feature = "cuda")]
fn slot_rng01_at(slot: &Slot, k: usize) -> f32 {
    crate::serve::seeded_unit_with(
        &slot.prompt_ids,
        &slot.out_ids,
        slot.step + k,
        slot.gen.seed,
    )
}

/// Device-sampling eligibility for a slot (plan stage 4). `Some(spec)` when the
/// row is `temperature>0` and needs no host logits — the device sampler handles
/// temperature/top_k/top_p/min_p and, when `pen` ([`GpuEngine::dev_penalty`]) on a non-CFG
/// row, the repetition penalty; the other penalties and the logit bias keep the host path (see
/// [`SamplingParams::needs_host_logits`]). `rng01` is the same per-step seeded
/// draw the host uses, so a fixed seed stays reproducible. Greedy rows return
/// `None` (the device argmax already equals `ARGMAX_FIN`).
#[cfg(feature = "cuda")]
fn dev_sample_spec(slot: &Slot, pen: bool) -> Option<crate::exec::gpu::DevSample> {
    let p = &slot.gen.params;
    let dev_pen = pen && slot.cfg.is_none();
    if p.is_greedy()
        || p.needs_host_logits_except_repetition()
        || (p.repetition_penalty != 1.0 && !dev_pen)
    {
        return None;
    }
    Some(crate::exec::gpu::DevSample {
        temp: p.temperature,
        top_k: p.top_k as i32,
        top_p: p.top_p,
        min_p: p.min_p,
        rng01: slot_rng01(slot),
        penalty: p.repetition_penalty,
    })
}

/// The spec a token-batch row is drawn with on the device: a stochastic, non-CFG row that needs
/// no host logits. `None` keeps the argmax and the host path.
#[cfg(feature = "cuda")]
fn dev_row_spec(slot: &Slot, pen: bool) -> Option<crate::exec::gpu::DevSample> {
    if slot.speech.as_ref().is_some_and(|s| s.depth.is_some()) {
        return None;
    }
    slot.cfg
        .is_none()
        .then(|| dev_sample_spec(slot, pen))
        .flatten()
}

/// Whether `slot` draws on the device with its repetition penalty, over the engine's history of
/// its tokens.
#[cfg(feature = "cuda")]
fn dev_pen_row(slot: &Slot) -> bool {
    dev_row_spec(slot, true).is_some_and(|s| s.penalty != 1.0)
}

/// Before a device draw: reseed the device penalty history of a penalized slot unless it counts
/// exactly the slot's emitted tokens (a new slot, a host-sampled step, a discarded suffix).
#[cfg(feature = "cuda")]
fn gpu_pen_sync_slot(e: &mut crate::exec::gpu::GpuEngine, i: usize, slot: &mut Slot) -> Result<()> {
    if e.dev_penalty() && dev_pen_row(slot) && slot.dev_pen_counted != slot.out_ids.len() {
        e.pen_seed_history(i, &slot.out_ids)?;
        slot.dev_pen_counted = slot.out_ids.len();
    }
    Ok(())
}

#[cfg(feature = "cuda")]
fn gpu_pen_sync(
    e: &mut crate::exec::gpu::GpuEngine,
    slots: &mut [Option<Slot>],
    rows: impl IntoIterator<Item = usize>,
) -> Result<()> {
    for i in rows {
        if let Some(slot) = slots.get_mut(i).and_then(Option::as_mut) {
            gpu_pen_sync_slot(e, i, slot)?;
        }
    }
    Ok(())
}

/// After a device draw of `steps` tokens per row: `plow_count` added them to the history.
#[cfg(feature = "cuda")]
fn gpu_pen_counted(
    e: &crate::exec::gpu::GpuEngine,
    slots: &mut [Option<Slot>],
    rows: impl IntoIterator<Item = usize>,
    steps: usize,
) {
    if !e.dev_penalty() {
        return;
    }
    for i in rows {
        if let Some(slot) = slots
            .get_mut(i)
            .and_then(Option::as_mut)
            .filter(|s| dev_pen_row(s))
        {
            slot.dev_pen_counted = slot.dev_pen_counted.saturating_add(steps);
        }
    }
}

/// Unmodified greedy requests keep the device argmax. Sampling adjustments
/// download logits row `row` and use the host sampler.
#[cfg(feature = "cuda")]
fn gpu_finish_token(
    e: &mut crate::exec::gpu::GpuEngine,
    row: usize,
    slot: &mut Slot,
    argmax_tok: u32,
) -> Result<u32> {
    if slot
        .speech
        .as_ref()
        .and_then(|s| s.depth.as_ref())
        .is_some()
    {
        return Ok(argmax_tok);
    }
    if let Some(run) = slot.cfg.as_mut() {
        e.logits_row(row + 1, &mut run.uncond)?;
        e.logits_row(row, &mut run.cond)?;
        return Ok(cfg_draw(slot));
    }
    if !gpu_argmax_eligible(&slot.gen.params) {
        // Filled for this step by `gpu_batch_logprobs`.
        if slot.lp.is_some() && greedy_stats_k(&slot.gen.params).is_some() {
            return Ok(argmax_tok);
        }
        if let Some(lp) = greedy_device_logprobs(e, row, &slot.gen.params, argmax_tok)? {
            slot.lp = Some(Box::new(lp));
            return Ok(argmax_tok);
        }
        let mut logits = e.take_logits_buf();
        logits.clear();
        e.logits_row(row, &mut logits)?;
        let p = &slot.gen.params;
        let stats = p
            .logprobs
            .map(|r| crate::text::logprobs::RowStats::of(&logits, r));
        let adjusted = sampling_adjusted(p);
        // Greedy logprobs rows keep the device argmax (same bf16 row, same lowest-id tie-break).
        // `early_exit_rank`: at a trace line end, close when the marker ranks high enough. This
        // runs on a plain host-fed step only, so the choice is the sampled token, not a replacement.
        let close_now = slot
            .gen
            .think
            .as_ref()
            .and_then(|t| t.probe_close())
            .filter(|&(c, r)| {
                let at = logits[c as usize];
                (logits.iter().filter(|&&x| x > at).count() as u32) < r
            });
        let tok = if let Some((close, _)) = close_now {
            close
        } else if p.is_greedy() && !adjusted {
            argmax_tok
        } else {
            thread_local! {
                static RAW_SCRATCH: std::cell::RefCell<Vec<f32>> =
                    const { std::cell::RefCell::new(Vec::new()) };
            }
            let save_raw = stats.is_some() && adjusted;
            RAW_SCRATCH.with_borrow_mut(|raw| {
                if save_raw {
                    raw.clear();
                    raw.extend_from_slice(&logits);
                }
                guide_mask(slot, e.stop_ids(), &mut logits);
                crate::text::sample::apply_penalties(&mut logits, &slot.out_ids, &slot.gen.params);
                let tok =
                    crate::text::sample::sample(&logits, &slot.gen.params, None, slot_rng01(slot));
                if save_raw {
                    std::mem::swap(&mut logits, raw);
                }
                tok
            })
        };
        if let Some(stats) = stats {
            slot.lp = Some(Box::new(stats.finish(logits[tok as usize])));
        }
        e.return_logits_buf(logits);
        return Ok(tok);
    }
    Ok(argmax_tok)
}

/// The served token for a single-sequence engine (AMD, CPU, CUDA rank group) whose step returned `token` (the
/// device argmax). Only rows that asked for logprobs or host sampling pay the vocab read. When
/// the engine exposes every sampled row (`host_sampling`), a non-greedy or penalised request is
/// drawn by the same host sampler the CUDA path uses; otherwise the argmax is served.
#[cfg(any(feature = "hsa", feature = "cpu", feature = "cuda"))]
fn seq_host_token(
    e: &dyn super::engine::SeqEngine,
    i: usize,
    slot: &mut Option<Slot>,
    token: u32,
) -> u32 {
    let Some(s) = slot.as_mut() else {
        return token;
    };
    if !seq_needs_host_row(e, &s.gen.params) {
        return token;
    }
    let adjusted = sampling_adjusted(&s.gen.params);
    let sample = (!s.gen.params.is_greedy() || adjusted) && e.host_sampling();
    let logprobs_k = s.gen.params.logprobs;
    thread_local! {
        static LOGITS_SCRATCH: std::cell::RefCell<(Vec<f32>, Vec<f32>)> =
            const { std::cell::RefCell::new((Vec::new(), Vec::new())) };
    }
    LOGITS_SCRATCH.with_borrow_mut(|(logits, raw)| {
        logits.clear();
        if !e.logits_row(i, logits) || (token as usize) >= logits.len() {
            if sample {
                tracing::warn!(
                    slot = i,
                    "host sampling: no logits row for this token; serving the device argmax"
                );
            }
            return token;
        }
        let stats = logprobs_k.map(|r| crate::text::logprobs::RowStats::of(logits, r));
        let tok = if sample {
            let save_raw = stats.is_some() && adjusted;
            if save_raw {
                raw.clear();
                raw.extend_from_slice(logits);
            }
            let rng = slot_rng01(s);
            guide_mask(s, e.stop_ids(), logits);
            crate::text::sample::apply_penalties(logits, &s.out_ids, &s.gen.params);
            let tok = crate::text::sample::sample(logits, &s.gen.params, None, rng);
            if save_raw {
                std::mem::swap(logits, raw);
            }
            tok
        } else {
            token
        };
        if let Some(stats) = stats {
            s.lp = Some(Box::new(stats.finish(logits[tok as usize])));
        }
        tok
    })
}

#[cfg(any(feature = "hsa", feature = "cpu", feature = "cuda"))]
fn sampling_adjusted(p: &crate::text::sample::SamplingParams) -> bool {
    p.repetition_penalty != 1.0
        || p.presence_penalty != 0.0
        || p.frequency_penalty != 0.0
        || !p.logit_bias.is_empty()
        || p.guided
}

/// `response_format`'s grammar over a host-sampled row; `stop`: the engine's stop ids.
#[cfg(any(feature = "hsa", feature = "cpu", feature = "cuda"))]
fn guide_mask(slot: &Slot, stop: &[u32], logits: &mut [f32]) {
    #[cfg(feature = "hf-tokenizer")]
    if let Some(Err(e)) = slot.gen.guide.as_deref().map(|g| g.mask(logits, stop)) {
        // Not reachable with a working grammar; the handler's final check reports the output.
        tracing::warn!(error = %e, "constrained decoding: no mask for this step");
    }
    #[cfg(not(feature = "hf-tokenizer"))]
    let _ = (slot, stop, logits);
}

/// Whether a seq-engine row's token needs its logits row on the host: logprobs, or a
/// non-greedy / penalised request on an engine that samples on the host.
#[cfg(any(feature = "hsa", feature = "cpu", feature = "cuda"))]
fn seq_needs_host_row(
    e: &dyn super::engine::SeqEngine,
    p: &crate::text::sample::SamplingParams,
) -> bool {
    p.logprobs.is_some() || ((!p.is_greedy() || sampling_adjusted(p)) && e.host_sampling())
}

/// The top-k a greedy, unadjusted logprobs row asks the device stats kernel for; `None` when the
/// row needs the host path.
#[cfg(feature = "cuda")]
fn greedy_stats_k(p: &crate::text::sample::SamplingParams) -> Option<u32> {
    let req = p.logprobs?;
    (p.is_greedy() && !sampling_adjusted(p))
        .then(|| u32::from(req.top.min(crate::text::logprobs::MAX_TOP_LOGPROBS)))
}

/// Logprobs from device statistics `out` (`plow_logprob_stats` layout) for `k` alternatives.
#[cfg(feature = "cuda")]
fn stats_logprobs(out: &[f32], k: usize, raw_logits: bool) -> crate::text::logprobs::TokenLogprobs {
    let top = (0..k)
        .map(|i| (out[3 + i].to_bits(), out[3 + k + i]))
        .filter(|&(t, _)| t != u32::MAX)
        .collect();
    crate::text::logprobs::RowStats::from_parts(out[0], raw_logits, top).finish(out[1])
}

/// Every greedy logprobs row of a step through one `plow_logprob_stats_rows` launch and one
/// readback, instead of a launch and a synchronous read per row. `rows` = (logits row, slot,
/// token). Fills `slot.lp` for the rows it serves; the rest (an inexact top-k, an object without
/// the batched kernel) keep [`gpu_finish_token`]'s per-row path.
#[cfg(feature = "cuda")]
fn gpu_batch_logprobs(
    e: &mut crate::exec::gpu::GpuEngine,
    rows: impl Iterator<Item = (usize, usize, u32)>,
    slots: &mut [Option<Slot>],
) -> Result<()> {
    let mut reqs: smallvec::SmallVec<[(u32, u32, u32); 32]> = Default::default();
    let mut owners: smallvec::SmallVec<[usize; 32]> = Default::default();
    for (row, i, tok) in rows {
        let Some(slot) = slots[i].as_ref().filter(|s| s.cfg.is_none()) else {
            continue;
        };
        if let Some(k) = greedy_stats_k(&slot.gen.params) {
            reqs.push((row as u32, tok, k));
            owners.push(i);
        }
    }
    if reqs.is_empty() {
        return Ok(());
    }
    let mut out = Vec::with_capacity(reqs.len());
    if !e.logprob_stats_rows(&reqs, &mut out)? {
        return Ok(());
    }
    for ((&i, &(_, _, k)), stats) in owners.iter().zip(&reqs).zip(&out) {
        if stats[2] != 0.0 {
            continue;
        }
        let slot = slots[i].as_mut().expect("checked Some");
        let raw = slot.gen.params.logprobs.is_some_and(|r| r.raw_logits);
        slot.lp = Some(Box::new(stats_logprobs(stats, k as usize, raw)));
    }
    Ok(())
}

/// A greedy, unadjusted logprobs row: its statistics come from `plow_logprob_stats` on device
/// (43 floats back instead of the 512 KiB row). `None` when the row needs the host path, the
/// sampler object has no stats kernel, or its top-k is flagged inexact.
#[cfg(feature = "cuda")]
fn greedy_device_logprobs(
    e: &mut crate::exec::gpu::GpuEngine,
    row: usize,
    p: &crate::text::sample::SamplingParams,
    tok: u32,
) -> Result<Option<crate::text::logprobs::TokenLogprobs>> {
    let (Some(req), Some(k)) = (p.logprobs, greedy_stats_k(p)) else {
        return Ok(None);
    };
    let mut out = [0f32; crate::exec::gpu::LOGPROB_STATS_MAX];
    if !e.logprob_stats(row, tok, k, &mut out)? || out[2] != 0.0 {
        return Ok(None);
    }
    Ok(Some(stats_logprobs(&out, k as usize, req.raw_logits)))
}

/// Sample compact backbone outputs through the packet's physical-slot depth interface.
#[cfg(feature = "cuda")]
fn gpu_compact_depth_frames(
    e: &mut crate::exec::gpu::GpuEngine,
    slots: &mut [Option<Slot>],
    completed: &mut [(usize, u32)],
) -> Result<()> {
    type Bufs = (
        Vec<u32>,
        Vec<(usize, DepthJob)>,
        Vec<crate::exec::gpu::FishRow>,
        Vec<u32>,
    );
    thread_local! {
        static BUFS: std::cell::RefCell<Bufs> = const {
            std::cell::RefCell::new((Vec::new(), Vec::new(), Vec::new(), Vec::new()))
        };
    }
    BUFS.with_borrow_mut(|(owners, rows, fish, codes)| {
        owners.clear();
        owners.extend(completed.iter().map(|c| c.0 as u32));
        rows.clear();
        fish.clear();
        for (k, &(i, _)) in completed.iter().enumerate() {
            let Some(s) = slots[i].as_mut() else { continue };
            let Some(job) = s.speech.as_ref().and_then(|sp| sp.depth) else {
                continue;
            };
            if s.step == 0 {
                e.fish_reset_slot(i)?;
                if let Some(plan) = job.maya2 {
                    e.maya2_bind(
                        i,
                        plan,
                        s.speech.as_ref().and_then(|sp| sp.maya2_memory.as_ref()),
                    )?;
                }
                if let Some((epoch, keys)) = s.slot_prefix_keys.take() {
                    e.keep_slot_prefix(i, epoch, keys);
                }
            }
            rows.push((k, job));
            fish.push(job.row(i, i as u32, s.step, None));
        }
        if fish.is_empty() {
            return Ok(());
        }
        codes.clear();
        let retain = rows.iter().any(|&(k, _)| {
            slots[completed[k].0]
                .as_ref()
                .and_then(|s| s.speech.as_ref())
                .is_some_and(|s| s.device_frames)
        });
        let retained = if retain {
            e.fish_depth_step_retained(fish, Some(owners), codes)?
        } else {
            e.fish_depth_step_compact(fish, owners, codes)?;
            None
        };
        let n = codes.len() / rows.len();
        for (r, &(k, job)) in rows.iter().enumerate() {
            let (token, mut frame) = job.token(&codes[r * n..(r + 1) * n]);
            completed[k].1 = token;
            if let Some(slot) = slots[completed[k].0].as_mut() {
                if slot.speech.as_ref().is_some_and(|s| s.device_frames) {
                    attach_device_frame(&mut frame, retained.as_ref(), completed[k].0)?;
                }
                slot.frame = frame;
            }
        }
        Ok(())
    })
}

#[cfg(feature = "cuda")]
fn attach_device_frame(
    frame: &mut Option<SpeechFrame>,
    retained: Option<&crate::exec::packet_runtime::PacketBuffer>,
    slot: usize,
) -> crate::Result<()> {
    if let (Some(frame), Some(buffer)) = (frame, retained) {
        let bytes = frame.len() * 4;
        let SpeechFrame::Codes { device, .. } = frame else {
            return Err(crate::RuntimeError::Rejected(
                "cannot attach code storage to completed PCM".into(),
            ));
        };
        *device = Some(buffer.slice(slot * bytes..(slot + 1) * bytes)?);
    }
    Ok(())
}

#[cfg(feature = "cuda")]
fn gpu_depth_frames(
    e: &mut crate::exec::gpu::GpuEngine,
    feeds: &[(usize, u32)],
    slots: &mut [Option<Slot>],
    toks: &mut [u32],
) -> crate::Result<()> {
    type Bufs = (
        Vec<(usize, DepthJob)>,
        Vec<crate::exec::gpu::FishRow>,
        Vec<u32>,
    );
    thread_local! {
        static BUFS: std::cell::RefCell<Bufs> = const {
            std::cell::RefCell::new((Vec::new(), Vec::new(), Vec::new()))
        };
    }
    BUFS.with_borrow_mut(|(rows, fish, codes)| {
        rows.clear();
        rows.extend(feeds.iter().enumerate().filter_map(|(k, &(i, _))| {
            let s = slots[i].as_ref()?;
            Some((k, s.speech.as_ref()?.depth?))
        }));
        if rows.is_empty() {
            return Ok(());
        }
        fish.clear();
        fish.extend(rows.iter().map(|&(k, job)| {
            let i = feeds[k].0;
            let uncond = job.cfg_scale.map(|_| i as u32 + 1);
            job.row(i, i as u32, slots[i].as_ref().map_or(0, |s| s.step), uncond)
        }));
        codes.clear();
        let t = crate::obs::host::on().then(Instant::now);
        let retain = rows.iter().any(|&(k, _)| {
            slots[feeds[k].0]
                .as_ref()
                .and_then(|s| s.speech.as_ref())
                .is_some_and(|s| s.device_frames)
        });
        let retained = if retain {
            e.fish_depth_step_retained(fish, None, codes)?
        } else {
            e.fish_depth_step(fish, codes)?;
            None
        };
        if let Some(t) = t {
            let width = fish
                .iter()
                .map(|r| r.slot + 1 + usize::from(r.cfg.is_some()))
                .max();
            crate::obs::host::depth_step(t.elapsed(), fish.len(), width.unwrap_or(0));
        }
        let n = codes.len() / rows.len();
        for (r, &(k, job)) in rows.iter().enumerate() {
            let (tok, mut frame) = job.token(&codes[r * n..(r + 1) * n]);
            toks[k] = tok;
            if let Some(slot) = slots[feeds[k].0].as_mut() {
                if slot.speech.as_ref().is_some_and(|s| s.device_frames) {
                    attach_device_frame(&mut frame, retained.as_ref(), feeds[k].0)?;
                }
                slot.frame = frame;
            }
        }
        Ok(())
    })
}

/// Draw every fed CFG owner's token from ONE download of the step's logits rows (instead of two
/// synchronous row reads per pair) into its `toks` entry. Returns whether any was drawn.
#[cfg(feature = "cuda")]
fn gpu_cfg_draws(
    e: &mut crate::exec::gpu::GpuEngine,
    feeds: &[(usize, u32)],
    slots: &mut [Option<Slot>],
    toks: &mut [u32],
) -> Result<bool> {
    if !feeds
        .iter()
        .any(|&(i, _)| slots[i].as_ref().is_some_and(host_cfg))
    {
        return Ok(false);
    }
    thread_local! {
        static RAW: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    let vocab = e.vocab();
    let rows = decode_feed_extent(feeds).unwrap_or(0);
    RAW.with_borrow_mut(|raw| {
        raw.resize(rows * vocab * 2, 0);
        e.read_tensor_range("act.logits", 0, raw)?;
        let raw: &[u8] = raw;
        let row = |r: usize| &raw[r * vocab * 2..(r + 1) * vocab * 2];
        // The owners' draws are independent (each reads its own rows, writes its own slot) and
        // ~40 us each at vocab 8194, serial they were 2.4 ms of GPU-idle time per step at 64
        // pairs: spread them over the rayon pool.
        let mut at = vec![usize::MAX; slots.len()];
        for (k, &(i, _)) in feeds.iter().enumerate() {
            at[i] = k;
        }
        let mut owners: Vec<(usize, &mut Slot)> = slots
            .iter_mut()
            .enumerate()
            .filter_map(|(i, s)| {
                let s = s.as_mut().filter(|s| host_cfg(s) && at[i] != usize::MAX)?;
                Some((i, s))
            })
            .collect();
        use rayon::prelude::*;
        let drawn: Vec<(usize, u32)> = owners
            .par_iter_mut()
            .map(|(i, slot)| (at[*i], cfg_draw_bf16(slot, row(*i), row(*i + 1))))
            .collect();
        for (k, tok) in drawn {
            toks[k] = tok;
        }
        Ok(true)
    })
}

/// A CFG owner whose draws are the generic sampler's (not a depth-stage pair's).
#[cfg(feature = "cuda")]
fn host_cfg(s: &Slot) -> bool {
    s.cfg.is_some()
        && !s
            .speech
            .as_ref()
            .and_then(|sp| sp.depth)
            .is_some_and(|d| d.cfg_scale.is_some())
}

/// A CFG owner's next token from its (cond, uncond) rows of the step's bf16 logits.
#[cfg(feature = "cuda")]
fn cfg_draw_bf16(slot: &mut Slot, cond: &[u8], uncond: &[u8]) -> u32 {
    let (Some(run), Some(cfg)) = (
        slot.cfg.as_mut(),
        slot.speech.as_ref().and_then(|s| s.cfg.as_ref()),
    ) else {
        unreachable!("cfg_draw on a CFG owner")
    };
    let u = run.rng.as_mut().map(|r| r.unit());
    let history = cfg.history.iter().chain(&slot.out_ids).copied();
    crate::text::sample::sample_cfg_bf16(&cfg.params, cond, uncond, history, u, &mut run.scratch)
}

/// A CFG owner's next token from its stashed (cond, uncond) logits.
#[cfg(feature = "cuda")]
fn cfg_draw(slot: &mut Slot) -> u32 {
    let (Some(run), Some(cfg)) = (
        slot.cfg.as_mut(),
        slot.speech.as_ref().and_then(|s| s.cfg.as_ref()),
    ) else {
        unreachable!("cfg_draw on a CFG owner")
    };
    let u = run.rng.as_mut().map(|r| r.unit());
    let history = cfg.history.iter().chain(&slot.out_ids).copied();
    crate::text::sample::sample_cfg(
        &cfg.params,
        &run.cond,
        &run.uncond,
        history,
        u,
        &mut run.scratch,
    )
}

#[cfg(feature = "cuda")]
fn gpu_argmax_eligible(params: &crate::text::sample::SamplingParams) -> bool {
    params.is_greedy() && !params.needs_host_logits()
}

/// §HOSTT: close a timed decode engine call and open its emit loop (`tokens` = the tick's count
/// so far).
fn host_engine_call(
    t_call: Option<Instant>,
    rows: usize,
    tokens: usize,
) -> Option<(Instant, usize)> {
    let t = t_call?;
    crate::obs::host::engine_call(t.elapsed().as_nanos() as u64, rows);
    Some((Instant::now(), tokens))
}

fn host_emit_done(t_emit: Option<(Instant, usize)>, tokens: usize) {
    if let Some((t, before)) = t_emit {
        crate::obs::host::emit(t.elapsed().as_nanos() as u64, tokens - before);
    }
}

#[cfg(feature = "cuda")]
fn gpu_emit_slot_token(
    slot_opt: &mut Option<Slot>,
    arena: &Option<SharedKvState>,
    bundle: &ModelBundle,
    token: u32,
    tokens_this_tick: &mut usize,
    stop: &[u32],
) -> bool {
    handle_produced_token(
        slot_opt,
        arena,
        bundle,
        token,
        1,
        tokens_this_tick,
        Some(stop),
    )
}

#[cfg(feature = "cuda")]
fn gpu_finish_and_emit_token(
    e: &mut crate::exec::gpu::GpuEngine,
    row: usize,
    slot_idx: usize,
    slot_opt: &mut Option<Slot>,
    arena: &Option<SharedKvState>,
    bundle: &ModelBundle,
    raw_token: u32,
    skip_host_sample: bool,
    tokens_this_tick: &mut usize,
    stop: &[u32],
    tick_fault: &mut Option<crate::DeviceErrorInfo>,
    disconnected: &mut [bool],
) {
    let Some(slot) = slot_opt.as_mut() else {
        return;
    };
    let finished = if skip_host_sample {
        Ok(raw_token)
    } else {
        gpu_finish_token(e, row, slot, raw_token)
    };
    match finished {
        Ok(token) => {
            tracing::debug!(token, slot = slot_idx, step = slot.step, "gpu: token");
            disconnected[slot_idx] |=
                gpu_emit_slot_token(slot_opt, arena, bundle, token, tokens_this_tick, stop);
        }
        Err(err) => {
            tracing::warn!(
                slot = slot_idx,
                error = %err,
                error_code = ?err.device_code(),
                fatal = err.is_fatal(),
                model = bundle.network(),
                "gpu: sample failed"
            );
            note_fault(tick_fault, &err);
            fail_slot(slot_opt, arena, err);
        }
    }
}

/// Greedy rows whose token is the verify argmax (logprobs are read from each emitted token's
/// verify row); penalties and logit bias reshape the logits and decode plainly.
#[cfg(feature = "cuda")]
fn gpu_spec_draftable(p: &crate::text::sample::SamplingParams) -> bool {
    p.is_greedy() && !sampling_adjusted(p)
}

/// Rows that draft: greedy ones, and with `PLOW_SPEC_SAMPLED` every row without logprobs.
#[cfg(feature = "cuda")]
fn gpu_spec_drafts(p: &crate::text::sample::SamplingParams) -> bool {
    // A guided row's mask is for its next token only; it rides a verify undrafted.
    gpu_spec_draftable(p)
        || (crate::config::RuntimeConfig::get().nv.spec_sampled
            && p.logprobs.is_none()
            && !p.guided)
}

/// How a drafting row's verify rows choose tokens: plain decode's own sampler and draws for the
/// row (device `plow_sample` where plain decode samples on the device, else the host sampler
/// with the penalties over the row's history and the span's drafts).
#[cfg(feature = "cuda")]
fn gpu_spec_draw(e: &crate::exec::gpu::GpuEngine, s: &Slot) -> crate::exec::gpu::spec::SpecDraw {
    use crate::exec::gpu::spec::SpecDraw;
    if gpu_spec_draftable(&s.gen.params) {
        return SpecDraw::Argmax;
    }
    match dev_sample_spec(s, false).filter(|_| e.dev_sample_enabled()) {
        Some(d) => SpecDraw::Device(d),
        None => SpecDraw::Host,
    }
}

/// Plain decode's draws for the verify rows of sampled spans (span `i` = `rows[i]`).
#[cfg(feature = "cuda")]
struct SlotSpecSampler<'a> {
    slots: &'a [Option<Slot>],
    rows: &'a [crate::exec::gpu::SpecRow],
    prior: Vec<u32>,
    /// The engine's stop ids, for a guided row's mask.
    stop: &'a [u32],
    /// The last host span's draws, so its rows hash the history once.
    host_draws: Option<(usize, [f32; crate::orch::speculative::SPEC_KMAX + 1])>,
}

#[cfg(feature = "cuda")]
impl SlotSpecSampler<'_> {
    fn slot(&self, i: usize) -> &Slot {
        self.slots[self.rows[i].slot].as_ref().expect("fed slot")
    }
}

#[cfg(feature = "cuda")]
impl crate::exec::gpu::spec::SpecSampler for SlotSpecSampler<'_> {
    fn draws(&mut self, i: usize, tokens: &[u32], out: &mut [f32]) {
        let s = self.slot(i);
        crate::serve::seeded_units_ext(
            &s.prompt_ids,
            &s.out_ids,
            &tokens[1..],
            s.step,
            s.gen.seed,
            out,
        );
    }

    fn host(&mut self, i: usize, tokens: &[u32], j: usize, logits: &mut [f32]) -> u32 {
        let u = match self.host_draws {
            Some((at, u)) if at == i => u,
            _ => {
                let mut u = [0f32; crate::orch::speculative::SPEC_KMAX + 1];
                self.draws(i, tokens, &mut u[..tokens.len()]);
                self.host_draws = Some((i, u));
                u
            }
        };
        let s = self.slots[self.rows[i].slot].as_ref().expect("fed slot");
        if j == 0 {
            guide_mask(s, self.stop, logits);
        }
        crate::orch::speculative::host_row_sample(
            logits,
            &s.gen.params,
            &s.out_ids,
            &tokens[1..=j],
            u[j],
            &mut self.prior,
        )
    }
}

/// Per fed row, the most drafts a speculative tick may give it (0 = it rides the verify as a
/// plain row, sampled on the host when it needs to be). `Err` names the first row that cannot
/// ride a verify at all (CFG pairs, speech rows, seeded sampled rows); such rows get cap 0.
/// `ready` = the drafter holds the row's hidden.
#[cfg(feature = "cuda")]
fn gpu_spec_caps(
    e: &crate::exec::gpu::GpuEngine,
    feeds: &[(usize, u32)],
    slots: &[Option<Slot>],
    kmax: u32,
    ready: bool,
    caps: &mut smallvec::SmallVec<[u32; 16]>,
) -> std::result::Result<(), crate::obs::serving::SpecSkip> {
    use crate::obs::serving::SpecSkip;
    caps.clear();
    let mut blocker = None;
    for &(i, _) in feeds {
        // A seeded sampled row is reproducible only at plain decode's rung: riding a verify (even
        // undrafted) changes its logits' numerics, so its ticks stay plain.
        let blocked = match slots[i].as_ref() {
            None => Some(SpecSkip::CfgRow),
            Some(s) if s.cfg.is_some() => Some(SpecSkip::CfgRow),
            Some(s) if s.plain_decode() => Some(SpecSkip::PlainRow),
            Some(s) if s.gen.seed.is_some() && !gpu_spec_draftable(&s.gen.params) => {
                Some(SpecSkip::SeededSampledRow)
            }
            Some(_) => None,
        };
        let Some(s) = slots[i].as_ref().filter(|_| blocked.is_none()) else {
            blocker = blocker.or(blocked);
            caps.push(0);
            continue;
        };
        let room = e.max_ctx().saturating_sub(e.slot_pos(i) + 1);
        // A forcing row drafts its forced ids (`spec_forced_end`); they need no drafter state.
        if let Some(f) = s.forced_drafts().filter(|_| gpu_spec_drafts(&s.gen.params)) {
            let left = s.gen.max_tokens.max(1).saturating_sub(s.step + 1);
            caps.push((kmax as usize).min(f.len()).min(left).min(room) as u32);
            continue;
        }
        let left = s
            .gen
            .max_tokens
            .max(1)
            .saturating_sub(s.step)
            .min(s.chain_left())
            .saturating_sub(1);
        let cap = if gpu_spec_drafts(&s.gen.params) && (!ready || e.spec_draft_ready(i)) {
            let kmax = if gpu_spec_draftable(&s.gen.params) {
                kmax
            } else {
                kmax.min(crate::config::RuntimeConfig::get().nv.spec_sampled_kmax)
            };
            (kmax as usize).min(left).min(room) as u32
        } else {
            0
        };
        caps.push(cap);
    }
    blocker.map_or(Ok(()), Err)
}

/// Whether a decode tick over `feeds` may speculate at all (before the policy weighs it); `caps`
/// gets [`gpu_spec_caps`] as if every drafter state were ready.
#[cfg(feature = "cuda")]
fn gpu_spec_gate(
    e: &crate::exec::gpu::GpuEngine,
    feeds: &[(usize, u32)],
    slots: &[Option<Slot>],
    limits: &crate::exec::gpu::SpecLimits,
    caps: &mut smallvec::SmallVec<[u32; 16]>,
) -> std::result::Result<(), crate::obs::serving::SpecSkip> {
    use crate::obs::serving::SpecSkip;
    gpu_spec_caps(e, feeds, slots, limits.kmax, false, caps)?;
    if feeds.len() >= limits.max_rows {
        return Err(SpecSkip::RowsOverLimit);
    }
    if caps.iter().all(|&c| c == 0) {
        return Err(SpecSkip::NoGreedyRows);
    }
    Ok(())
}

/// The tick's speculation plan for a tick [`gpu_spec_gate`] opened, or `None` for a plain tick:
/// the measured plan does not beat the plain step. Planned as if every greedy row's drafter
/// state were ready; [`gpu_spec_tick`] drafts only the rows whose is.
#[cfg(feature = "cuda")]
fn gpu_spec_plan(
    e: &crate::exec::gpu::GpuEngine,
    feeds: &[(usize, u32)],
    slots: &[Option<Slot>],
    host: &mut crate::exec::host::HostExecutor,
    limits: &crate::exec::gpu::SpecLimits,
) -> Option<crate::sched::spec::Plan> {
    let mut caps = smallvec::SmallVec::new();
    gpu_spec_caps(e, feeds, slots, limits.kmax, false, &mut caps).ok()?;
    gpu_spec_policy(e, host, limits).plan(&caps)
}

/// The engine's speculation policy, built at the first pure decode tick so it measures plain
/// steps from then on.
#[cfg(feature = "cuda")]
fn gpu_spec_policy<'h>(
    e: &crate::exec::gpu::GpuEngine,
    host: &'h mut crate::exec::host::HostExecutor,
    limits: &crate::exec::gpu::SpecLimits,
) -> &'h mut crate::sched::spec::SpecPolicy {
    host.spec.get_or_insert_with(|| {
        let widths: Vec<usize> = e
            .effective_decode_rungs()
            .iter()
            .map(|&w| w as usize)
            .collect();
        crate::sched::spec::SpecPolicy::new(
            &widths,
            limits.max_rows,
            limits.kmax,
            &limits.draft_rows,
        )
    })
}

/// One speculative decode tick over `feeds` (no prefill this tick, decode pipeline drained):
/// draft, verify, commit, then stream each row's tokens through the same funnel plain decode
/// uses. Drafting rows emit their accepted drafts plus the verify row's token (argmax, or the
/// plain-decode sample with `PLOW_SPEC_SAMPLED`); other rows take their one token from the
/// verify row's logits like a plain step. `false` leaves the tick to the
/// plain path (speculation does not pay, or the engine refused before touching any slot).
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn gpu_spec_tick(
    e: &mut crate::exec::gpu::GpuEngine,
    plan: crate::sched::spec::Plan,
    feeds: &[(usize, u32)],
    slots: &mut [Option<Slot>],
    host: &mut crate::exec::host::HostExecutor,
    metrics: &Metrics,
    arena: &Option<SharedKvState>,
    bundle: &ModelBundle,
    stop: &[u32],
    tokens_this_tick: &mut usize,
    tick_fault: &mut Option<crate::DeviceErrorInfo>,
    disconnected: &mut [bool],
) -> bool {
    use crate::exec::gpu::{SpecRow, SpecTick};
    use crate::obs::serving::SpecSkip;
    let Some(limits) = e.spec_serving() else {
        return false;
    };
    let mut caps = smallvec::SmallVec::new();
    if let Err(why) = gpu_spec_caps(e, feeds, slots, limits.kmax, true, &mut caps) {
        metrics.serving.spec.skip(why);
        return false;
    }
    let mut ks = Vec::with_capacity(feeds.len());
    crate::sched::spec::SpecPolicy::depths(&caps, plan, &mut ks);
    // `None`: the row rides the verify as a plain step finished on the host.
    let draws: Vec<Option<crate::exec::gpu::spec::SpecDraw>> = feeds
        .iter()
        .map(|&(i, _)| {
            let s = slots[i].as_ref().expect("fed slot");
            gpu_spec_drafts(&s.gen.params).then(|| gpu_spec_draw(e, s))
        })
        .collect();
    let mut fixed = Vec::new();
    let rows: Vec<SpecRow> = feeds
        .iter()
        .zip(&ks)
        .zip(&draws)
        .map(|((&(slot, token), &k), d)| {
            let forced = slots[slot]
                .as_ref()
                .and_then(Slot::forced_drafts)
                .filter(|f| k > 0 && d.is_some() && f.len() >= k as usize);
            if let Some(f) = forced {
                fixed.extend_from_slice(&f[..k as usize]);
            }
            SpecRow {
                slot,
                token,
                k,
                draw: d.unwrap_or(crate::exec::gpu::spec::SpecDraw::Argmax),
                fixed: forced.is_some(),
            }
        })
        .collect();
    let mut out = SpecTick::default();
    let mut sampler = SlotSpecSampler {
        slots,
        rows: &rows,
        prior: Vec::new(),
        stop,
        host_draws: None,
    };
    if let Err(err) = e.spec_tick(&rows, &fixed, stop, Some(&mut sampler), &mut out) {
        // A refusal that committed nothing leaves every slot as it was: the plain path serves the tick.
        if matches!(err, crate::RuntimeError::Rejected(_)) && out.committed == 0 {
            tracing::warn!(error = %err, "spec tick refused; plain step");
            metrics.serving.spec.skip(SpecSkip::Refused);
            return false;
        }
        tracing::warn!(
            error = %err,
            error_code = ?err.device_code(),
            fatal = err.is_fatal(),
            fed = feeds.len(),
            model = bundle.network(),
            "gpu: speculative decode failed"
        );
        note_fault(tick_fault, &err);
        fail_feeds(slots, feeds, arena, &err);
        metrics.serving.spec.skip(SpecSkip::Refused);
        return true;
    }
    if out.draft_rows > 0 {
        metrics.serving.spec.ticks.fetch_add(1, Ordering::Relaxed);
    } else {
        metrics.serving.spec.skip(SpecSkip::NotReady);
    }
    if let Some(p) = host.spec.as_mut() {
        p.observe_step(out.rows, out.verify_ms);
        if out.draft_rows > 0 {
            p.observe_draft(out.draft_rows, out.draft_k, out.draft_ms);
        }
    }
    for (((r, &row0), v), draw) in rows.iter().zip(&out.row0).zip(&out.verdicts).zip(&draws) {
        let i = r.slot;
        let Some(logprobs) = slots[i].as_ref().map(|s| s.gen.params.logprobs.is_some()) else {
            continue;
        };
        if r.k > 0 {
            metrics.serving.spec.record(r.k, u32::from(v.n_acc));
            if let Some(p) = host.spec.as_mut() {
                p.observe_verdict(r.k, u32::from(v.n_acc));
            }
        }
        if draw.is_none() {
            gpu_finish_and_emit_token(
                e,
                row0 as usize,
                i,
                &mut slots[i],
                arena,
                bundle,
                v.tokens[0],
                false,
                tokens_this_tick,
                stop,
                tick_fault,
                disconnected,
            );
            continue;
        }
        // Emitted token `j` is verify row `row0 + j`'s argmax or plain-decode sample.
        for (j, &token) in v.tokens[..usize::from(v.n_emit)].iter().enumerate() {
            if slots[i].is_none() {
                break;
            }
            tracing::debug!(token, slot = i, "gpu: token (speculative)");
            if logprobs {
                gpu_finish_and_emit_token(
                    e,
                    row0 as usize + j,
                    i,
                    &mut slots[i],
                    arena,
                    bundle,
                    token,
                    false,
                    tokens_this_tick,
                    stop,
                    tick_fault,
                    disconnected,
                );
            } else {
                disconnected[i] |= gpu_emit_slot_token(
                    &mut slots[i],
                    arena,
                    bundle,
                    token,
                    tokens_this_tick,
                    stop,
                );
            }
        }
    }
    true
}

/// `PLOW_SPEC_RIDE`: per decode feed riding a prefill launch, its pending token plus drafts that
/// fit `slack` padded rows, when it may draft and its tokens come from the device (argmax or
/// `plow_sample`); empty when it rides plainly.
#[cfg(feature = "cuda")]
fn gpu_spec_riders(
    e: &mut crate::exec::gpu::GpuEngine,
    feeds: &[(usize, u32)],
    slots: &[Option<Slot>],
    slack: usize,
    out: &mut Vec<smallvec::SmallVec<[u32; 8]>>,
) {
    out.clear();
    let ride_k = crate::config::RuntimeConfig::get().nv.spec_ride;
    if ride_k == 0 {
        return;
    }
    let Some(limits) = e.spec_serving() else {
        return;
    };
    let mut caps = smallvec::SmallVec::new();
    if gpu_spec_caps(e, feeds, slots, limits.kmax, true, &mut caps).is_err() {
        return;
    }
    let dev = e.dev_sample_enabled();
    for (&(i, _), cap) in feeds.iter().zip(caps.iter_mut()) {
        // Riders draft with the device drafter; a forcing row's drafts must be its forced ids.
        if slots[i]
            .as_ref()
            .is_some_and(|s| s.forced_drafts().is_some())
        {
            *cap = 0;
            continue;
        }
        let device = slots[i].as_ref().is_some_and(|s| {
            s.gen.params.logprobs.is_none()
                && (gpu_spec_draftable(&s.gen.params) || (dev && dev_row_spec(s, false).is_some()))
        });
        if !device {
            *cap = 0;
        }
    }
    // One draft launch: at most its widest program's rows draft.
    let widest = limits.draft_rows.last().copied().unwrap_or(0);
    for cap in caps.iter_mut().filter(|c| **c > 0).skip(widest) {
        *cap = 0;
    }
    // Depths within `slack` rows: every drafting row one deeper per round while rows remain.
    let mut depth: smallvec::SmallVec<[u32; 16]> = smallvec::smallvec![0; caps.len()];
    let mut left = slack;
    for d in 1..=ride_k.min(limits.kmax) {
        if left == 0 {
            break;
        }
        for (x, &c) in depth.iter_mut().zip(&caps) {
            if left > 0 && c >= d {
                *x = d;
                left -= 1;
            }
        }
    }
    let caps = depth;
    // Drafted before the launch: the draft delays the prompts in it.
    let rows: smallvec::SmallVec<[(usize, u32); 16]> = feeds
        .iter()
        .zip(&caps)
        .filter(|(_, &cap)| cap > 0)
        .map(|(&f, _)| f)
        .collect();
    let k = caps.iter().copied().max().unwrap_or(0);
    let (mut drafted, mut drafts) = (Vec::new(), Vec::new());
    if !rows.is_empty() {
        if let Err(err) = e.spec_draft_rows(&rows, k, &mut drafted, &mut drafts) {
            tracing::warn!(error = %err, "gpu: rider draft failed");
            drafted.clear();
        }
    }
    let mut at = 0;
    let mut row = 0;
    for (&(_, token), &cap) in feeds.iter().zip(&caps) {
        let mut tokens = smallvec::SmallVec::new();
        if cap > 0 {
            if drafted.get(row).copied().unwrap_or(false) {
                tokens.push(token);
                tokens.extend_from_slice(&drafts[at..at + cap as usize]);
                at += k as usize;
            }
            row += 1;
        }
        out.push(tokens);
    }
}

/// The device draw of sample row `j` of `slot` in a token batch: plain decode's, and for a verify
/// span (`spans`, per feed) the one plain decode would use at that output position once the
/// span's earlier drafts were emitted.
#[cfg(feature = "cuda")]
fn ride_row_spec(
    slots: &[Option<Slot>],
    feeds: &[(usize, u32)],
    spans: &[smallvec::SmallVec<[u32; 8]>],
    pen: bool,
    slot: u32,
    j: u32,
) -> Option<crate::exec::gpu::DevSample> {
    let s = slots.get(slot as usize)?.as_ref()?;
    let span = feeds
        .iter()
        .zip(spans)
        .find(|((i, _), t)| *i == slot as usize && t.len() > 1)
        .map(|(_, t)| t);
    // The device penalty history lacks a span's drafts: penalised span rows draw on the host.
    let mut spec = dev_row_spec(s, pen && span.is_none())?;
    if let Some(t) = span {
        let mut u = [0f32; crate::orch::speculative::SPEC_KMAX + 1];
        let n = (j as usize + 1).min(t.len());
        crate::serve::seeded_units_ext(
            &s.prompt_ids,
            &s.out_ids,
            &t[1..],
            s.step,
            s.gen.seed,
            &mut u[..n],
        );
        spec.rng01 = u[n - 1];
    }
    Some(spec)
}

/// Stream the tokens of the verify spans token batches committed since the last call.
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn gpu_emit_ride_verdicts(
    e: &mut crate::exec::gpu::GpuEngine,
    slots: &mut [Option<Slot>],
    host: &mut crate::exec::host::HostExecutor,
    metrics: &Metrics,
    arena: &Option<SharedKvState>,
    bundle: &ModelBundle,
    stop: &[u32],
    tokens_this_tick: &mut usize,
    disconnected: &mut [bool],
) {
    let mut verdicts = std::mem::take(&mut host.ride_verdicts);
    e.take_token_batch_verdicts(&mut verdicts);
    for &(i, k, ref v) in &verdicts {
        if e.slot_generation(i) != Some(v.req_gen) {
            continue;
        }
        metrics.serving.spec.record(k, u32::from(v.n_acc));
        if let Some(p) = host.spec.as_mut() {
            p.observe_verdict(k, u32::from(v.n_acc));
        }
        for &token in &v.tokens[..usize::from(v.n_emit)] {
            if slots[i].is_none() {
                break;
            }
            disconnected[i] |=
                gpu_emit_slot_token(&mut slots[i], arena, bundle, token, tokens_this_tick, stop);
        }
    }
    host.ride_verdicts = verdicts;
}

/// Incremental detokenize over a bounded window (TGI scheme): decode only
/// `out_ids[*prefix..]` — O(window) per token instead of O(total) — and emit
/// the bytes past the `*prefix..*read` span's decode. The window advances only
/// when new visible bytes appear; a trailing replacement char (partial UTF-8
/// sequence mid-multibyte-token) holds the delta back until the sequence
/// completes, unless `last`: the stream ends here and nothing will complete it.
/// Free-standing so tests can drive it without a mux.
fn incremental_delta(
    tok: &dyn crate::text::tokenizer::Tokenize,
    out_ids: &[u32],
    prefix: &mut usize,
    read: &mut usize,
    last: bool,
    keep_special: bool,
) -> String {
    let len = out_ids.len();
    // Tier 1 fast path: single-token standalone UTF-8 text with no pending multi-byte sequence.
    if len > 0 && *read == len - 1 {
        let token = out_ids[len - 1];
        if let Some(text) = tok.fast_token_text(token, keep_special) {
            if !text.is_empty() && (last || !text.ends_with('\u{FFFD}')) {
                *prefix = *read;
                *read = len;
                return text.to_string();
            }
        }
    }
    // Tier 2: windowed detokenize for multi-byte sequences, byte fallbacks, or partial UTF-8.
    const MAX_DETOKENIZE_WINDOW: usize = 16;
    let safe_start = len
        .saturating_sub(MAX_DETOKENIZE_WINDOW)
        .max((*prefix).min(len));
    let effective_read = (*read).clamp(safe_start, len);
    thread_local! {
        static TEXT: std::cell::RefCell<(String, String)> = const { std::cell::RefCell::new((String::new(), String::new())) };
    }
    TEXT.with_borrow_mut(|(prefix_text, new_text)| {
        prefix_text.clear();
        new_text.clear();
        tok.decode_append(
            &out_ids[safe_start..effective_read],
            keep_special,
            prefix_text,
        );
        tok.decode_append(&out_ids[safe_start..], keep_special, new_text);
        match new_text.get(prefix_text.len()..) {
            Some(d) if !d.is_empty() && (last || !new_text.ends_with('\u{FFFD}')) => {
                let d = d.to_string();
                *prefix = effective_read;
                *read = len;
                d
            }
            _ => String::new(),
        }
    })
}

#[cfg(any(feature = "hsa", feature = "cpu", feature = "cuda"))]
fn set_cached(slot: &mut Slot, rows: usize) {
    crate::obs::tick::trace_hit(rows.saturating_sub(slot.cached_tokens));
    slot.cached_tokens = rows;
}

/// Common per-slot bookkeeping for a produced token: append to `out_ids`,
/// stream the incremental delta, and close/free the slot on stop conditions.
/// Shared by the batched, fallback, and GPU paths so error/exit semantics
/// stay identical. `stop_ids` overrides the reference path's newline-byte
/// heuristic with the model's real eos set (GPU path).
fn handle_produced_token(
    slot_opt: &mut Option<Slot>,
    arena: &Option<SharedKvState>,
    bundle: &ModelBundle,
    token: u32,
    exec: usize,
    tokens_this_tick: &mut usize,
    stop_ids: Option<&[u32]>,
) -> bool {
    // A finished slot parked on its consumer only drains; a token past its end is not output.
    let Some(slot) = slot_opt.as_mut().filter(|s| s.held_finish.is_none()) else {
        return false;
    };
    if let Some(telemetry) = slot.telemetry.as_mut() {
        telemetry.token(slot.cached_tokens);
    }
    crate::obs::tick::trace_token(slot.arrived, slot.step == 0);
    let mut token = token;
    let mut reply_capped = false;
    if let Some(t) = slot.gen.think.as_mut() {
        let text = t
            .needs_channel_text()
            .then(|| bundle.tokenizer().decode_keep_special(&[token]));
        let c = t.commit(token, text.as_deref().unwrap_or(""));
        if c.replaced {
            // Sampled for the replaced id: neither its logprobs nor the device penalty
            // history's count describe the output any more.
            slot.lp = None;
            slot.dev_pen_counted = usize::MAX;
        }
        token = c.token;
        reply_capped = c.capped;
    }
    #[cfg(feature = "hf-tokenizer")]
    if let Some(g) = slot.gen.guide.as_mut() {
        if let Err(e) = g.advance(token, stop_ids.unwrap_or(&[])) {
            // Not reachable through the mask; the handler's final check reports the output.
            tracing::warn!(error = %e, token, "constrained decoding: token outside the grammar");
            slot.gen.guide = None;
        }
    }
    slot.out_ids.push(token);
    slot.executed += exec;
    slot.step += 1;
    if let Some(seat) = slot.session.as_mut() {
        seat.on_token(token, slot.cached_tokens);
    }
    *tokens_this_tick += 1;

    // Token sends leave one channel entry for Done/Err. Backpressure ends
    // this request explicitly without blocking another model's submission thread.
    // Stop conditions: the model's eos set when known (GPU path), else the
    // reference path's newline-byte heuristic; and max_tokens.
    //
    // COMPUTED BEFORE THE SEND, because a stop token's TEXT is framing and must not
    // reach the caller. It used to be computed after, which was invisible while every
    // stop id rendered as the empty string — `skip_special_tokens` drops a token flagged
    // `special`. Kimi-K3's turn ends at `<|close|>`, which its own
    // `added_tokens_decoder` flags `"special": false`, so it renders literally and the
    // answer came back as `The capital of France is Paris.<|close|>`.
    // `min_tokens` holds EVERY stop condition off, not just the eos set: a
    // request that asks for at least N tokens and is cut short by a `stop`
    // string at token 3 has had the parameter ignored just as surely.
    let below_min = slot.out_ids.len() < slot.gen.min_tokens;
    let stop_token = !slot.gen.ignore_eos
        && !below_min
        && (slot.gen.stop_token_ids.contains(&token)
            || match stop_ids {
                Some(ids) => ids.contains(&token),
                None => token % 256 == u32::from(b'\n'),
            });
    let stop_max = slot.step >= slot.gen.max_tokens.max(1) || reply_capped;
    // A stop token's own text stays out of the decode; the stream's last token flushes bytes held
    // for a UTF-8 continuation that will now never come.
    let delta = if slot.raw_tokens {
        String::new()
    } else {
        let n = slot.out_ids.len() - usize::from(stop_token);
        incremental_delta(
            bundle.tokenizer().as_ref(),
            &slot.out_ids[..n],
            &mut slot.prefix_offset,
            &mut slot.read_offset,
            stop_token || stop_max,
            slot.gen.keep_special_tokens,
        )
    };
    if let Some(t) = slot.gen.think.as_mut() {
        t.arm(&slot.out_ids, slot.read_offset < slot.out_ids.len());
        // Steering rides the next sample's `logit_bias`; a biased step samples on the host.
        if t.steering() {
            t.next_bias(&mut slot.gen.params.logit_bias);
        }
    }

    // OPENAI `stop` STRINGS. The request field was not parsed at all before, so
    // a client that relied on `stop` to end a step — every LangChain ReAct or
    // structured-output chain does — got an over-generated answer it then
    // mis-parsed. Matched on the streamed TEXT, not on ids, because a stop
    // sequence need not be a token and can straddle a token boundary.
    //
    // `ignore_eos` suppresses this too: a benchmark that asks for exactly
    // `--random-output-len` tokens must not be cut short by an accidental match.
    // Stop-string bookkeeping over the run of generated-but-unemitted bytes. Extracted so it
    // can be driven token by token in a test: both bugs it has carried lived in the SEQUENCING
    // of hold, release and cut, not in either helper, and nothing exercised that.
    // `reply_stop_blank_line`: a blank line after the reply began ends the request there.
    let mut delta = delta;
    let stop_blank = !stop_token
        && !below_min
        && slot
            .gen
            .think
            .as_mut()
            .and_then(|t| t.blank_line(&delta))
            .map(|cut| delta.truncate(cut))
            .is_some();
    let (delta, stop_string) = if !slot.gen.ignore_eos && !below_min && !slot.gen.stop.is_empty() {
        apply_stop_strings(
            &mut slot.stop_tail,
            &mut slot.stop_pending,
            delta,
            &slot.gen.stop,
        )
    } else {
        (delta, false)
    };
    // Held bytes are text once the request ends without a stop-string match; dropping them
    // truncated the answer.
    let delta = if (stop_token || stop_max || stop_blank)
        && !stop_string
        && !slot.stop_pending.is_empty()
    {
        let mut d = delta;
        d.push_str(&std::mem::take(&mut slot.stop_pending));
        d
    } else {
        delta
    };
    // A stop token's chunk carries only bytes released by the end of the stream.
    if !stop_token || !delta.is_empty() {
        let (id, lp, frame) = if stop_token {
            (crate::serve::stream::TEXT_ONLY, None, None)
        } else {
            (token, slot.lp.take(), slot.frame.take())
        };
        if send_or_hold(slot, (id, delta, lp, frame)) {
            if let Some(taken) = slot_opt.take() {
                release_kv(arena, taken.kv);
            }
            return true;
        }
    }
    if slot.step == 1 && crate::obs::host::on() {
        crate::obs::host::first_token(slot.prompt_ids.len(), slot.arrived.elapsed());
    }
    if stop_token || stop_max || stop_string || stop_blank {
        let ended = stop_token || stop_string || stop_blank;
        let reason = if reply_capped && !ended {
            FinishReason::ReplyCap
        } else if stop_max && !ended {
            FinishReason::Length
        } else {
            FinishReason::Stop
        };
        if slot.parked_at.is_some() {
            slot.held_finish = Some(reason);
            return false;
        }
        if let Some(telemetry) = slot.telemetry.as_mut() {
            telemetry.finish(reason, slot.executed);
        }
        let disconnected = slot
            .respond
            .try_send(StreamChunk::Done {
                executed: slot.executed,
                reason,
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
            })
            .is_err();
        if let Some(taken) = slot_opt.take() {
            release_kv(arena, taken.kv);
        }
        return disconnected;
    }
    false
}

/// Send one token chunk, or hold it and park the slot while the consumer is behind or earlier
/// chunks still wait; one channel entry stays free for the terminal. True when the consumer is
/// gone.
fn send_or_hold(slot: &mut Slot, (id, text, logprobs, frame): HeldToken) -> bool {
    if slot.parked_at.is_none() && slot.respond.capacity() > 1 {
        return slot
            .respond
            .try_send(StreamChunk::Token {
                id,
                text,
                logprobs,
                frame,
            })
            .is_err();
    }
    slot.held.push((id, text, logprobs, frame));
    slot.parked_at.get_or_insert_with(Instant::now);
    false
}

/// Drain a parked slot into its consumer's free capacity (one entry stays reserved for
/// the terminal). Returns true when the slot was freed: finished, disconnected, or parked past
/// [`PARK_TIMEOUT`].
fn flush_parked(slot_opt: &mut Option<Slot>, arena: &Option<SharedKvState>) -> bool {
    let Some(slot) = slot_opt.as_mut() else {
        return false;
    };
    let Some(since) = slot.parked_at else {
        return false;
    };
    if slot.respond.is_closed() {
        if let Some(taken) = slot_opt.take() {
            release_kv(arena, taken.kv);
        }
        return true;
    }
    let room = slot
        .respond
        .capacity()
        .saturating_sub(1)
        .min(slot.held.len());
    for (id, text, logprobs, frame) in slot.held.drain(..room) {
        let _ = slot.respond.try_send(StreamChunk::Token {
            id,
            text,
            logprobs,
            frame,
        });
    }
    // PARK_TIMEOUT bounds a consumer that stopped reading, not one that reads slowly.
    if room > 0 && !slot.held.is_empty() {
        slot.parked_at = Some(Instant::now());
        return false;
    }
    if slot.held.is_empty() {
        let Some(reason) = slot.held_finish.take() else {
            slot.parked_at = None;
            return false;
        };
        if let Some(telemetry) = slot.telemetry.as_mut() {
            telemetry.finish(reason, slot.executed);
        }
        let _ = slot.respond.try_send(StreamChunk::Done {
            executed: slot.executed,
            reason,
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
        });
    } else if since.elapsed() > PARK_TIMEOUT {
        let _ = slot
            .respond
            .try_send(StreamChunk::Err(crate::RuntimeError::Rejected(
                "response consumer is too slow".into(),
            )));
    } else {
        return false;
    }
    if let Some(taken) = slot_opt.take() {
        release_kv(arena, taken.kv);
    }
    true
}

/// One token's worth of stop-string bookkeeping.
///
/// `pending` is the run of bytes GENERATED BUT NOT YET EMITTED: whatever an earlier token
/// withheld because it could still begin a stop string. This token's `delta` goes on the END of
/// that run, and every decision is taken over the whole run, in stream order. Returns the text
/// to emit and whether a stop string ended generation.
///
/// ONE FUNCTION, because two ordering bugs lived in the seam between the steps:
///
///   * holding and releasing used to be separate blocks in that order, so a token that withheld
///     a tail met the release block in the SAME call and got those bytes prepended back in
///     front of what remained — stop "three" against "Count: " withheld the final "t" and
///     emitted "tCoun";
///   * and the cut was an index into THIS token's delta while it was applied to the run, which
///     is a different string.
///
/// The cut is computed against the run directly. `earliest_stop_cut` clamps a match that STARTS
/// before the run to 0, which is the right answer and the subtle half: those bytes are the
/// beginning of the stop string itself, so the run is dropped rather than emitted. Adding the
/// carried length back to that 0 re-emitted them — stop "France is" over " France is" returned
/// " France" instead of " ".
fn apply_stop_strings(
    tail: &mut String,
    pending: &mut String,
    delta: String,
    stops: &[String],
) -> (String, bool) {
    let carried = std::mem::take(pending);
    let carried_len = carried.len();
    let mut run = if carried.is_empty() {
        delta
    } else {
        let mut run = carried;
        run.push_str(&delta);
        run
    };
    if run.is_empty() {
        return (run, false);
    }
    let keep = stops
        .iter()
        .map(|s| s.len())
        .max()
        .unwrap_or(0)
        .saturating_sub(1);
    // Only this token's own bytes are new to the match window; the carried ones entered it when
    // they first arrived.
    tail.push_str(&run[carried_len..]);
    // The run is a suffix of the tail (the tail keeps at least `keep` bytes and a hold never
    // exceeds `keep`), so this maps a tail offset onto a run offset.
    let run_start = tail.len().saturating_sub(run.len());
    if let Some(cut) = earliest_stop_cut(tail, run_start, run.len(), stops) {
        let cut = (0..=cut)
            .rev()
            .find(|&c| run.is_char_boundary(c))
            .unwrap_or(0);
        run.truncate(cut);
        return (run, true);
    }
    if tail.len() > keep {
        let cut = tail.len() - keep;
        let cut = (0..=cut)
            .rev()
            .find(|&c| tail.is_char_boundary(c))
            .unwrap_or(0);
        tail.drain(..cut);
    }
    // WITHHOLD A TRAILING STOP PREFIX. Matching alone is not enough: the tail of the run may be
    // the start of a stop string whose remainder has not been generated yet, and sent bytes
    // cannot be recalled.
    let held = stop_prefix_held(tail, stops, run.len());
    if held > 0 {
        let keep_to = (0..=run.len() - held)
            .rev()
            .find(|&c| run.is_char_boundary(c))
            .unwrap_or(0);
        *pending = run[keep_to..].to_string();
        run.truncate(keep_to);
    }
    (run, false)
}

/// Byte offset within THIS delta at which output must stop, or `None` for no match.
///
/// `stop` is a SET, not a priority order: the cut is the earliest match in the text, over every
/// pattern. Scanning in list order and breaking on the first pattern that matched anywhere
/// returned text past an earlier stop — with `["BB", "A"]` over "xxAyyBB", "xxAyy" instead of
/// "xx". `base` is the accumulated tail's length before this delta was appended.
fn earliest_stop_cut(tail: &str, base: usize, delta_len: usize, stops: &[String]) -> Option<usize> {
    stops
        .iter()
        .filter_map(|pat| tail.find(pat.as_str()))
        .map(|i| i.saturating_sub(base).min(delta_len))
        .min()
}

/// Trailing bytes of this delta that must be withheld because they are a proper prefix of some
/// stop string whose remainder may still be generated.
///
/// Matching alone is not enough. Sent bytes cannot be recalled, so with stop "STOP" the deltas
/// "abcST" then "OPdef" match correctly on the second while the first has already emitted the
/// stop string's own prefix. Returns the longest such suffix, capped at this delta's length —
/// a prefix reaching back into earlier deltas was already sent and is not recoverable here.
fn stop_prefix_held(tail: &str, stops: &[String], delta_len: usize) -> usize {
    stops
        .iter()
        .filter_map(|pat| {
            (1..pat.len())
                .rev()
                .find(|&n| pat.is_char_boundary(n) && tail.ends_with(&pat[..n]))
        })
        .max()
        .unwrap_or(0)
        .min(delta_len)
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

/// CoDel-style sustained queue-sojourn backpressure: trips only when the standing queue head has
/// waited >= `target_ms` continuously for `sojourn` with at least one full batch queued, and
/// clears with 25% hysteresis once wait drops below `0.75 * target_ms` or queue drains.
struct CodelQueueGuard {
    target_ms: f64,
    sojourn: std::time::Duration,
    above_since: Option<Instant>,
    shedding: bool,
}

impl CodelQueueGuard {
    fn new(target_ms: f64) -> Self {
        Self {
            target_ms: target_ms.max(1_000.0),
            sojourn: std::time::Duration::from_secs(2),
            above_since: None,
            shedding: false,
        }
    }

    fn update(
        &mut self,
        now: Instant,
        oldest_wait_ms: f64,
        queued: usize,
        admission: usize,
        live: usize,
        capacity: usize,
    ) -> bool {
        let floor = admission.max(1);
        // Require total in-flight demand strictly above compiled engine capacity so closed-loop
        // `c <= capacity` workloads on any model (including slow long-context prefills) never
        // trip false 429s, while open-loop overload past capacity arms cleanly.
        let overloaded = queued >= floor
            && live.saturating_add(queued) > capacity
            && oldest_wait_ms >= self.target_ms;
        if overloaded {
            let since = *self.above_since.get_or_insert(now);
            if now.saturating_duration_since(since) >= self.sojourn {
                self.shedding = true;
            }
        } else if oldest_wait_ms < self.target_ms * 0.75
            || queued < floor
            || live.saturating_add(queued) <= capacity
        {
            self.above_since = None;
            self.shedding = false;
        }
        self.shedding
    }
}

#[cfg(test)]
mod tests {
    /// The reported defect: a stop string split across two deltas leaked its own prefix.
    ///
    /// With stop "STOP" and deltas "abcST" then "OPdef", the match is only findable on the
    /// second — by which time "abcST" has been sent. `stop_prefix_held` is what withholds the
    /// "ST" so the client sees "abc".
    #[test]
    fn speech_overlay_index_is_chunk_relative_and_compacted() {
        // Audio rows at prompt positions 3..9 of a prompt chunked 4 rows at a time.
        let pos: Vec<u32> = (3..9).collect();
        let mut index = Vec::new();
        assert_eq!(
            speech_overlay_index(&pos, 0, 4, u32::MAX, &mut index),
            (0, 1)
        );
        assert_eq!(index, [u32::MAX, u32::MAX, u32::MAX, 0]);
        assert_eq!(
            speech_overlay_index(&pos, 4, 4, u32::MAX, &mut index),
            (1, 5)
        );
        assert_eq!(index, [0, 1, 2, 3]);
        assert_eq!(
            speech_overlay_index(&pos, 8, 4, u32::MAX, &mut index),
            (5, 6)
        );
        assert_eq!(index, [0, u32::MAX, u32::MAX, u32::MAX]);
        assert_eq!(
            speech_overlay_index(&pos, 12, 4, u32::MAX, &mut index),
            (6, 6)
        );
        assert!(index.iter().all(|&i| i == u32::MAX));
        // A cloning prompt's reference frames keep their frame embedding.
        assert_eq!(
            speech_overlay_index(&pos, 8, 4, OVERLAY_KEEP, &mut index),
            (5, 6)
        );
        assert_eq!(index, [0, OVERLAY_KEEP, OVERLAY_KEEP, OVERLAY_KEEP]);
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn raw_token_jobs_stream_ids_without_text() {
        let (mut slot, mut rx) = prefill_test_slot();
        slot.as_mut().unwrap().raw_tokens = true;
        let bundle = prefill_test_bundle("raw-tokens");
        let mut n = 0;
        assert!(!handle_produced_token(
            &mut slot,
            &None,
            &bundle,
            104,
            1,
            &mut n,
            Some(&[])
        ));
        match rx.try_recv().unwrap() {
            StreamChunk::Token { id, text, .. } => assert_eq!((id, text.as_str()), (104, "")),
            _ => panic!("expected a token"),
        }
    }

    #[test]
    fn a_stop_string_split_across_deltas_does_not_leak_its_prefix() {
        let stops = vec!["STOP".to_string()];
        // First delta: no match yet, but "ST" is a live prefix and must be held back.
        assert_eq!(super::earliest_stop_cut("abcST", 0, 5, &stops), None);
        assert_eq!(super::stop_prefix_held("abcST", &stops, 5), 2);
        // Second delta completes it: nothing of "OPdef" survives.
        assert_eq!(
            super::earliest_stop_cut("abcSTOPdef", 5, 5, &stops),
            Some(0)
        );
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn co_scheduled_prefill_rows_never_collapse_to_one_token() {
        // No prefill object (`pf_max_rows() == 0`) with interleaving unbounded:
        // the bound has to come from the decode-only cap, not from 1.
        assert_eq!(
            super::co_sched_prefill_rows(0, usize::MAX),
            super::CO_SCHED_DECODE_ONLY_ROWS
        );
        // A tighter interleave setting still wins.
        assert_eq!(super::co_sched_prefill_rows(0, 32), 32);
        // With a prefill object, one bucket's rows, capped by interleave.
        assert_eq!(super::co_sched_prefill_rows(8192, usize::MAX), 8192);
        assert_eq!(super::co_sched_prefill_rows(8192, 512), 512);
        // Never zero: the caller uses this as a chunk width.
        assert_eq!(super::co_sched_prefill_rows(0, 0), 1);
    }

    /// `trim_for_riders` before any rung is measured.
    #[cfg(feature = "cuda")]
    fn unmeasured_trim(
        bucket: usize,
        spilled: usize,
        decode: usize,
        rows: usize,
        beyond: usize,
    ) -> bool {
        super::trim_for_riders(bucket, spilled, decode, rows, beyond, |_| None)
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn riders_trim_wide_launches_that_spill_a_rung() {
        assert!(unmeasured_trim(4096, 4160, 63, 4096, 4096));
        assert!(unmeasured_trim(1024, 1088, 1, 1024, 1024));
        assert!(
            unmeasured_trim(4224, 8192, 3, 4224, 0),
            "a wide spill costs more than a tail"
        );
        assert!(
            !unmeasured_trim(4096, 4096, 63, 4000, 0),
            "riders fit the bucket"
        );
        assert!(!unmeasured_trim(4096, 4160, 0, 4096, 0));
        assert!(
            !unmeasured_trim(128, 256, 63, 128, 0),
            "a narrow spill beats a tail launch"
        );
        assert!(
            !unmeasured_trim(1024, 1088, 3, 1024, 0),
            "no waiting row would join the tail"
        );
        assert!(
            unmeasured_trim(1024, 1088, 3, 1024, 600),
            "the tail joins waiting rows"
        );
        // The 128/1024/4096 ladder: 16 riders on a full 1024 launch spill into 4096 (the
        // pack budget would have planned [1024, 128] and reported no spill).
        assert!(unmeasured_trim(1024, 4096, 16, 1024, 3072));
        assert!(
            unmeasured_trim(1024, 4096, 16, 1024, 0),
            "a 3072-row spill beats a tail launch"
        );
        assert!(
            unmeasured_trim(1024, usize::MAX, 16, 1024, 0),
            "no bucket holds the riders"
        );
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn a_rider_spill_is_judged_on_the_rung_the_launch_runs() {
        let ladder = [
            128, 256, 512, 1024, 1088, 1152, 2048, 2112, 4096, 4160, 4224, 8192,
        ];
        let cover = |rows| crate::exec::gpu::cover_rung(ladder.iter().copied(), rows);
        // 4224 prompt rows + 60 riders run the 8192 rung (the cheapest cover's first launch,
        // 4160, is narrower than the rows): the riders are trimmed into the next launch.
        assert_eq!(cover(4224 + 60), 8192);
        assert!(unmeasured_trim(4224, cover(4224 + 60), 60, 4224, 0));
        // 2112 + 20 riders spill to 4096, 1152 + 10 to 2048.
        assert!(unmeasured_trim(2112, cover(2112 + 20), 20, 2112, 0));
        assert!(unmeasured_trim(1152, cover(1152 + 10), 10, 1152, 600));
        // Riders that fit the bucket keep it.
        assert_eq!(cover(1100 + 10), 1152);
        assert!(!unmeasured_trim(1152, cover(1100 + 10), 10, 1100, 0));
        assert_eq!(cover(9000), 8192);
        assert_eq!(crate::exec::gpu::cover_rung(std::iter::empty(), 10), 0);
        // A spilled rung below the bucket is not an underflow.
        assert!(!unmeasured_trim(1152, 128, 10, 1152, 0));
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn a_measured_spill_trims_only_when_it_costs_more_than_the_tail() {
        let cover = |ladder: &'static [usize]| {
            move |rows| crate::exec::gpu::cover_rung(ladder.iter().copied(), rows)
        };
        // Qwen3.8-27B FP8 on H100 (prod mix): 128 / 1024 rungs at 31 / 80 ms. 128 prompt rows + 3
        // riders spill to 1024: 49 ms more than a lone 3-row tail launch of 31 ms.
        let qwen = cover(&[128, 1024, 4096, 8192]);
        let qwen_ms = |r| match qwen(r) {
            128 => Some(31.0),
            1024 => Some(80.0),
            _ => None,
        };
        assert!(super::trim_for_riders(
            128,
            qwen(128 + 3),
            3,
            128,
            0,
            qwen_ms
        ));
        assert!(
            unmeasured_trim(128, qwen(128 + 3), 3, 128, 0),
            "an 896-row spill"
        );
        // 26B at C4: 1024 + 3 riders in 1088 (32.6 ms) beats 1021 rows (31.1 ms) + a lone tail (16 ms).
        let g26 = cover(&[
            128, 256, 512, 1024, 1088, 1152, 2048, 2112, 4096, 4160, 4224, 8192,
        ]);
        let g26_ms = |r| match g26(r) {
            128 => Some(16.0),
            1024 => Some(31.1),
            1088 => Some(32.6),
            4096 => Some(117.1),
            4160 => Some(127.0),
            _ => None,
        };
        assert!(!super::trim_for_riders(
            1024,
            g26(1024 + 3),
            3,
            1024,
            0,
            g26_ms
        ));
        // Narrow spills keep the row rule whatever was measured.
        let g26_cheap_dense = |r| match g26(r) {
            128 => Some(16.0),
            256 => Some(18.0),
            _ => None,
        };
        assert!(!super::trim_for_riders(
            128,
            g26(128 + 3),
            3,
            128,
            600,
            g26_cheap_dense
        ));
        assert!(!unmeasured_trim(128, g26(128 + 3), 3, 128, 600));
        assert!(super::trim_for_riders(
            4096,
            g26(4096 + 63),
            63,
            4096,
            4096,
            g26_ms
        ));
        assert!(super::trim_for_riders(1024, 1088, 3, 1024, 600, |r| (r
            >= 1024)
            .then_some(31.1)));
        // A bucket of the cost rows or more keeps the row rule whatever was measured: Gemma-4-12B's
        // 512 + riders in 1024 trims (a wide spill) even when 1024 measured as cheap as 512.
        assert!(super::trim_for_riders(512, 1024, 3, 512, 0, |r| Some(
            if r > 512 { 20.0 } else { 19.9 }
        )));
        // A wide spill of equal cost to its lone tail keeps the spill.
        assert!(!super::trim_for_riders(128, 1024, 3, 128, 0, |r| Some(
            if r > 128 { 62.0 } else { 31.0 }
        )));
        // A wide spill with an unmeasured rung trims.
        assert!(super::trim_for_riders(128, 1024, 3, 128, 0, |r| (r
            >= 1024)
            .then_some(80.0)));
    }

    /// Every Gemma packet's ladder (E4B, 12B, 26B) decides every bucket / spill pair exactly as the
    /// row rule did before measured rung costs, whatever the measurements say.
    #[cfg(feature = "cuda")]
    #[test]
    fn gemma_ladders_keep_the_row_rule_for_every_bucket_and_spill() {
        fn row_rule(
            bucket: usize,
            spilled: usize,
            decode: usize,
            rows: usize,
            beyond: usize,
        ) -> bool {
            let cost = super::pf_chunk_cost_rows();
            let tail = (rows + decode).saturating_sub(bucket);
            let lone_tail = tail + beyond < cost && spilled.saturating_sub(bucket) < cost;
            decode > 0 && spilled > bucket && bucket >= cost && !lone_tail
        }
        let ladders: [(&[usize], usize); 2] = [
            (&[64, 128, 256, 512, 1024, 2048, 4096, 8192], 128),
            (
                &[
                    128, 256, 512, 1024, 1088, 1152, 2048, 2112, 4096, 4160, 4224, 8192,
                ],
                128,
            ),
        ];
        let costs: [&dyn Fn(usize) -> Option<f64>; 4] =
            [&|_| None, &|_| Some(10.0), &|r| Some(r as f64), &|r| {
                Some(1e6 / r as f64)
            }];
        let mut checked = 0usize;
        for (ladder, decode_max) in ladders {
            let cover = |rows| crate::exec::gpu::cover_rung(ladder.iter().copied(), rows);
            for &bucket in ladder {
                for decode in 1..=decode_max {
                    for rows in [1, bucket / 2, bucket - decode.min(bucket - 1), bucket] {
                        let spilled = cover(rows.min(bucket) + decode);
                        for beyond in [0, 1, 100, 511, 512, 4096] {
                            let want = row_rule(bucket, spilled, decode, rows, beyond);
                            for cost in costs {
                                assert_eq!(
                                    super::trim_for_riders(bucket, spilled, decode, rows, beyond, |r| {
                                        cost(cover(r))
                                    }),
                                    want,
                                    "bucket {bucket} spilled {spilled} decode {decode} rows {rows} beyond {beyond}"
                                );
                                checked += 1;
                            }
                        }
                    }
                }
            }
        }
        assert!(checked > 10_000);
        // A planned pack is never cut on these ladders.
        for (ladder, decode_max) in ladders {
            let cover = |rows| crate::exec::gpu::cover_rung(ladder.iter().copied(), rows);
            for rows in 1..=8192 {
                for decode in 1..=decode_max {
                    for beyond in [0, 512, 4096] {
                        for cost in costs {
                            assert_eq!(
                                super::rider_cut(rows, decode, beyond, cover, |r| cost(cover(r))),
                                0,
                                "rows {rows} decode {decode} beyond {beyond}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn a_planned_pack_leaves_its_riders_room_when_the_spill_costs_more() {
        let ladder = [128, 1024, 4096, 8192];
        let cover = |rows| crate::exec::gpu::cover_rung(ladder.iter().copied(), rows);
        let ms = |r| match cover(r) {
            128 => Some(31.0),
            1024 => Some(80.0),
            _ => None,
        };
        // 128 planned rows + 1 rider: one row waits for the next launch.
        assert_eq!(super::rider_cut(128, 1, 0, cover, ms), 1);
        assert_eq!(super::rider_cut(126, 3, 900, cover, ms), 1);
        assert_eq!(super::rider_cut(100, 3, 0, cover, ms), 0, "the riders fit");
        assert_eq!(
            super::rider_cut(10, 200, 0, cover, ms),
            0,
            "a cut would empty the pack"
        );
        // A cheap spill rung keeps the pack whole.
        let dense = [128, 256, 1024, 1088];
        let dcover = |rows| crate::exec::gpu::cover_rung(dense.iter().copied(), rows);
        let dms = |r| match dcover(r) {
            128 => Some(16.0),
            1024 => Some(31.1),
            1088 => Some(32.6),
            _ => None,
        };
        assert_eq!(super::rider_cut(1024, 3, 0, dcover, dms), 0);
        // The cut walks back across spans.
        let mut pack = vec![(0, 0, 126), (1, 0, 2)];
        super::cut_pack_tail(&mut pack, 3);
        assert_eq!(pack, vec![(0, 0, 125)]);
        let mut pack = vec![(0, 0, 120), (1, 64, 8)];
        super::cut_pack_tail(&mut pack, 1);
        assert_eq!(pack, vec![(0, 0, 120), (1, 64, 7)]);
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn admission_room_under_the_itl_budget_is_the_budget_rung() {
        // 1000 rows admitted and 4 riders: an unbudgeted 8192-row launch still has room for a
        // 3000-row prompt; the budget's 1152-row launch does not, so its admission waits for the
        // launch's host window instead of running in front of it.
        let unbudgeted = super::AdmitRoom::new(1000, super::admit_launch_rows(8192, None), 4);
        assert!(unbudgeted.fits(3000));
        let budgeted = super::AdmitRoom::new(1000, super::admit_launch_rows(8192, Some(1152)), 4);
        assert!(!budgeted.fits(3000));
        assert!(budgeted.fits(148));
        assert_eq!(super::admit_launch_rows(1024, Some(2048)), 1024);
        // Nothing admitted yet: the first admission always runs before the launch.
        assert!(super::AdmitRoom::new(0, 1152, 4).fits(6000));
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn a_prompt_longer_than_its_chunk_is_admitted_when_its_slice_fits() {
        // 900 rows ready in a 1152-row launch with 4 riders leave 248: a 6000-row prompt sends
        // only its 128-row chunk into this launch, so it is admitted in front of it.
        let room = super::AdmitRoom::new(900, 1152, 4);
        assert!(room.fits_prompt(6000, 128));
        assert!(!room.fits(6000));
        assert!(
            !room.fits_prompt(6000, 512),
            "a 512-row slice does not fit 248 rows"
        );
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn ride_cost_takes_the_measured_admissions_out_of_the_launch() {
        use super::{ride_launch_ms, WindowMode, WindowTime};
        let w = |admit_ms, mode| Some(WindowTime { admit_ms, mode });
        assert_eq!(ride_launch_ms(30.0, None), Some(30.0));
        assert_eq!(
            ride_launch_ms(42.0, w(12.0, WindowMode::Serial)),
            Some(30.0)
        );
        assert_eq!(ride_launch_ms(5.0, w(12.0, WindowMode::Serial)), Some(0.0));
        assert_eq!(
            ride_launch_ms(30.0, w(12.0, WindowMode::Hidden)),
            Some(30.0)
        );
        assert_eq!(ride_launch_ms(40.0, w(35.0, WindowMode::Overran)), None);
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn overflow_counts_waiting_rows_once_every_reachable_slot_is_full() {
        use super::overflow_rows;
        let occ = |full: usize, cap: usize| (0..cap).map(move |i| i < full);
        // (a) The ladder tops out at 64 of 128 slots: slots 0..64 full and a queue is overload.
        assert_eq!(
            overflow_rows(occ(64, 128), 64, [3000, 2000].into_iter()),
            5000
        );
        // (b) A rung hold at 32 below the 64 ceiling: slots 32..64 are still reachable.
        assert_eq!(overflow_rows(occ(32, 128), 64, [3000].into_iter()), 0);
        // (c) No controller: the ceiling is every slot, as before.
        assert_eq!(overflow_rows(occ(127, 128), 128, [3000].into_iter()), 0);
        assert_eq!(overflow_rows(occ(128, 128), 128, [3000].into_iter()), 3000);
        assert_eq!(overflow_rows(occ(4, 4), 4, std::iter::empty()), 0);
    }

    #[test]
    fn codel_queue_guard_ignores_brief_spikes_and_recovers_with_hysteresis() {
        let mut g = CodelQueueGuard::new(6_000.0);
        let t0 = Instant::now();
        // Normal traffic or deep short burst (< 2s sojourn): never sheds.
        assert!(!g.update(t0, 6_500.0, 120, 32, 32, 128));
        assert!(!g.update(
            t0 + std::time::Duration::from_millis(1_500),
            7_000.0,
            120,
            32,
            32,
            128
        ));
        // Brief dip clears sojourn timer.
        assert!(!g.update(
            t0 + std::time::Duration::from_millis(1_800),
            4_000.0,
            120,
            32,
            32,
            128
        ));
        assert!(!g.update(
            t0 + std::time::Duration::from_millis(3_000),
            6_500.0,
            120,
            32,
            32,
            128
        ));
        // Small queue (< admission) never sheds even if one slow prompt waits.
        assert!(!g.update(
            t0 + std::time::Duration::from_secs(10),
            10_000.0,
            12,
            32,
            32,
            128
        ));
        // Closed-loop c <= capacity (live + queued <= capacity) never sheds even on slow prefills.
        assert!(!g.update(
            t0 + std::time::Duration::from_secs(12),
            12_000.0,
            96,
            32,
            32,
            128
        ));
        assert!(!g.update(
            t0 + std::time::Duration::from_secs(16),
            12_000.0,
            96,
            32,
            32,
            128
        ));

        // Sustained open-loop overload (live + queued > capacity, >= 6s wait for >= 2s): arms.
        let t1 = t0 + std::time::Duration::from_secs(20);
        assert!(!g.update(t1, 6_500.0, 110, 32, 32, 128));
        assert!(g.update(
            t1 + std::time::Duration::from_secs(2),
            6_500.0,
            110,
            32,
            32,
            128
        ));
        // Hysteresis holds shedding between 4.5s and 6.0s while still above capacity.
        assert!(g.update(
            t1 + std::time::Duration::from_secs(3),
            5_000.0,
            100,
            32,
            32,
            128
        ));
        // Recovers cleanly once wait drops below 0.75 * target (4.5s).
        assert!(!g.update(
            t1 + std::time::Duration::from_secs(4),
            4_400.0,
            100,
            32,
            32,
            128
        ));
        // Also recovers once total in-flight drops back within capacity.
        let t2 = t0 + std::time::Duration::from_secs(30);
        assert!(!g.update(t2, 7_000.0, 110, 32, 32, 128));
        assert!(g.update(
            t2 + std::time::Duration::from_secs(2),
            7_000.0,
            110,
            32,
            32,
            128
        ));
        assert!(!g.update(
            t2 + std::time::Duration::from_secs(3),
            7_000.0,
            96,
            32,
            32,
            128
        ));
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn effective_itl_budget_yields_past_one_launch() {
        use super::effective_itl_budget_ms;
        assert_eq!(effective_itl_budget_ms(0.0, 1000, 4096, false), None);
        assert_eq!(effective_itl_budget_ms(50.0, 4096, 4096, false), Some(50.0));
        assert_eq!(effective_itl_budget_ms(50.0, 4097, 4096, false), None);
        // Force holds base budget at any backlog.
        assert_eq!(effective_itl_budget_ms(50.0, 50000, 4096, true), Some(50.0));
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn a_waiting_admission_hands_its_prefix_key_back() {
        let key = crate::memory::vmm::PrefixKey::new(&[1, 2, 3, 4], 2);
        let mut request = None;
        super::restore_prefix(&mut request, Some(key.clone()));
        assert_eq!(
            request.as_ref().map(|k| k.hashes.len()),
            Some(key.hashes.len())
        );
        // A key the request already holds is kept.
        let other = crate::memory::vmm::PrefixKey::new(&[9, 9], 2);
        super::restore_prefix(&mut request, Some(other));
        assert_eq!(request.map(|k| k.hashes), Some(key.hashes));
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn itl_backlog_counts_remainders_and_queue_not_capped_slices() {
        // Two seated 6K prompts sliced to 2048 each (4096 of candidates) under an 8192-row
        // launch: the slices fit one launch, the backlog does not.
        let full_launch = 8192;
        let slices = 2048 + 2048;
        assert!(slices <= full_launch);
        assert!(super::itl_backlog_rows([6000, 6000], 0) > full_launch);
        // Seated rows fit, the queue behind them does not.
        assert!(super::itl_backlog_rows([1000], 0) <= full_launch);
        assert!(super::itl_backlog_rows([1000], 7500) > full_launch);
        assert_eq!(super::itl_backlog_rows(std::iter::empty(), 0), 0);
        assert_eq!(super::itl_backlog_rows([usize::MAX], 1), usize::MAX);
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn queue_pack_rows_pack_short_prompts_and_run_long_ones_alone() {
        // An empty queue leaves the static bound; a lone prompt takes its rows.
        assert_eq!(super::queue_pack_rows(&[], 256, 4224), 4224);
        assert_eq!(super::queue_pack_rows(&[1024], 256, 4224), 1024);
        // Long prompts run alone: packing a second delays the first by more than it saves.
        assert_eq!(super::queue_pack_rows(&[1024; 4], 256, 4224), 1024);
        // Short prompts share a launch, more of them the deeper the queue.
        assert_eq!(super::queue_pack_rows(&[128; 4], 256, 4224), 384);
        assert_eq!(super::queue_pack_rows(&[128; 16], 256, 4224), 1408);
        // Never past the bound, and the oldest prompt is cut to it rather than dropped.
        assert_eq!(super::queue_pack_rows(&[128; 16], 256, 512), 512);
        assert_eq!(super::queue_pack_rows(&[8192, 128], 256, 4224), 4224);
        // A long prompt's tail is topped up by the next long prompt: neither finishes sooner alone.
        assert_eq!(super::queue_pack_rows(&[2328, 4224], 256, 4221), 4221);
        // A prompt that a later launch holds whole is not split to top this one up.
        assert_eq!(super::queue_pack_rows(&[1024; 16], 512, 4224), 4096);
        assert_eq!(super::queue_pack_rows(&[4096, 4096], 512, 4224), 4096);
        // Shortest first: a long prompt behind short ones still fills the launch they lead.
        assert_eq!(
            super::queue_pack_rows(&[128, 128, 1024, 8192], 512, 4224),
            4224
        );
    }

    /// A held prefix that turns out not to begin a match is released, not dropped.
    #[test]
    fn a_prefix_that_does_not_complete_is_released() {
        let stops = vec!["STOP".to_string()];
        assert_eq!(super::stop_prefix_held("abcST", &stops, 5), 2);
        // "STx" is no longer a prefix of "STOP", so nothing is withheld and the earlier
        // "ST" is released ahead of this delta by the caller.
        assert_eq!(super::stop_prefix_held("abcSTx", &stops, 1), 0);
        assert_eq!(super::earliest_stop_cut("abcSTx", 5, 1, &stops), None);
    }

    /// Drive the whole hold/release/cut sequence over a token stream, which is where both of
    /// this function's bugs lived — each helper was already unit-tested and still correct.
    fn run_stops(stops: &[&str], tokens: &[&str]) -> (String, bool) {
        let stops: Vec<String> = stops.iter().map(|s| s.to_string()).collect();
        let (mut tail, mut pending, mut out) = (String::new(), String::new(), String::new());
        for t in tokens {
            let (emit, stopped) =
                super::apply_stop_strings(&mut tail, &mut pending, t.to_string(), &stops);
            out.push_str(&emit);
            if stopped {
                return (out, true);
            }
        }
        (out, false)
    }

    /// A hold must not be released by the very call that created it. Stop "three" over
    /// "Count: " withholds the final "t" (a live prefix) and used to emit "tCoun".
    #[test]
    fn a_hold_is_not_released_into_its_own_token() {
        let (out, stopped) = run_stops(&["three"], &["Count", ":", " one", " two"]);
        assert_eq!(out, "Count: one two");
        assert!(!stopped);
    }

    /// The same stream, now actually reaching the stop string.
    #[test]
    fn the_held_prefix_is_dropped_when_the_match_completes() {
        let (out, stopped) = run_stops(&["three"], &["Count", ":", " one", " two", " three", "!"]);
        assert_eq!(out, "Count: one two ");
        assert!(stopped);
    }

    /// A match that STARTS inside the held bytes must drop them, not re-emit them. Stop
    /// "France is" over tokens " France" + " is" returned " France" once the cut was rebased
    /// onto the run by adding the carried length to a clamped 0.
    #[test]
    fn a_match_starting_inside_the_held_bytes_drops_them() {
        let (out, stopped) = run_stops(&["France is"], &[" France", " is", " Paris"]);
        assert_eq!(out, " ");
        assert!(stopped);
    }

    /// A stop string spanning two tokens, cutting mid-token.
    #[test]
    fn a_stop_spanning_several_tokens_cuts_at_its_start() {
        let (out, stopped) = run_stops(&["STOP"], &["abcST", "OPdef"]);
        assert_eq!(out, "abc");
        assert!(stopped);
    }

    /// Nothing is lost when no stop ever matches.
    #[test]
    fn a_stream_with_no_match_emits_every_byte() {
        let (out, stopped) = run_stops(&["zzz"], &["hello", " wor", "ld", "!"]);
        assert_eq!(out, "hello world!");
        assert!(!stopped);
    }

    /// Multibyte text must not be split inside a character.
    #[test]
    fn multibyte_text_survives_the_hold() {
        let (out, stopped) = run_stops(&["END"], &["\u{65e5}\u{672c}\u{8a9e}", "E", "ND", "x"]);
        assert_eq!(out, "\u{65e5}\u{672c}\u{8a9e}");
        assert!(stopped);
    }

    /// `stop` is a set: the cut is the earliest match in the TEXT, not the first pattern listed.
    #[test]
    fn multiple_stops_cut_at_the_earliest_match_not_the_first_listed() {
        let stops = vec!["BB".to_string(), "A".to_string()];
        // "A" at 2 precedes "BB" at 5; list order would have returned 5.
        assert_eq!(super::earliest_stop_cut("xxAyyBB", 0, 7, &stops), Some(2));
    }

    /// Longest live prefix wins when several stops share a lead, and a stop already fully
    /// matched withholds nothing (the cut handles it).
    #[test]
    fn the_longest_live_prefix_is_the_one_withheld() {
        let stops = vec!["END".to_string(), "ENDING".to_string()];
        assert_eq!(super::stop_prefix_held("textEN", &stops, 6), 2);
        // Capped at the delta: bytes from earlier deltas are already sent.
        assert_eq!(super::stop_prefix_held("textEN", &stops, 1), 1);
        // No stop and no prefix.
        assert_eq!(super::stop_prefix_held("plain", &stops, 5), 0);
    }

    use super::*;
    use crate::exec::indirection::slots as ind_slots;
    use crate::serve::RunObserver;
    use plow_asset::{KvLayerPaging, KvPaging};

    /// Every ingress event deposits into λ, and the gauge reports what the rung controller
    /// reads. A one-per-second stream must settle on ~1/s, not on the reciprocal EWMA's answer.
    #[test]
    fn arrival_rate_is_updated_once_per_ingress_event() {
        let metrics = Metrics::default();
        let mut load = LoadEstimator::default();
        let first = Instant::now();

        note_arrival(first, &mut load, &metrics);
        assert_eq!(metrics.lambda_milli.load(Ordering::Relaxed), 500);
        for i in 1..30 {
            note_arrival(
                first + std::time::Duration::from_secs(i),
                &mut load,
                &metrics,
            );
        }
        let lambda = metrics.lambda_milli.load(Ordering::Relaxed) as f64 / 1000.0;
        assert!(
            (lambda - 1.0).abs() < 0.3,
            "1 req/s should read ~1, got {lambda}"
        );
    }

    /// Idle time alone must move λ, and with it the utilization gauge — the whole point of the
    /// decaying estimator. Nothing calls `note_arrival` between the two reads here.
    #[test]
    fn utilization_falls_during_a_quiet_period_with_no_ingress_event() {
        let mut load = LoadEstimator::default();
        let t0 = Instant::now();
        for i in 0..20 {
            load.lambda
                .observe(t0 + std::time::Duration::from_millis(100 * i));
        }
        load.service_ms.update(40.0);
        let busy = load.utilization(t0 + std::time::Duration::from_millis(2_000));
        let quiet = load.utilization(t0 + std::time::Duration::from_secs(12));
        assert!(
            busy > 0.0 && quiet < busy * 0.01,
            "busy {busy} quiet {quiet}"
        );
    }

    fn test_job() -> Job {
        let (respond, _rx) = crate::serve::stream::channel();
        Job {
            prompt_ids: vec![1],
            gen: GenParams::default(),
            arrived: Instant::now(),
            respond,
            opts: Default::default(),
        }
    }

    #[test]
    fn deferred_token_ring_is_row_major_and_bounds_checked() {
        let ring = [10, 11, 12, 20, 21, 22];
        assert_eq!(deferred_token(&ring, 1, 2, 3).unwrap(), 22);
        assert!(deferred_token(&ring, 2, 0, 3).is_err());
    }

    /// §B1. The AMD deferred-read quantum must not collapse at the batch sizes continuous
    /// batching actually runs at. `MultiStep::for_batch` returns 1 for every B > 8, so routing
    /// the AMD request through it made `quantum >= 2` unreachable at C16 and decode paid a full
    /// host turnaround on every token.
    #[cfg(feature = "hsa")]
    #[test]
    fn the_amd_quantum_survives_a_batch_wider_than_eight() {
        // The defect, stated as the old call would have computed it.
        for batch in [9, 16, 32, 70] {
            let collapsed = multistep_requested(512, MultiStep::for_batch(batch).steps as usize, 8);
            assert_eq!(collapsed, 1, "control: for_batch collapses at B={batch}");
        }
        // Batch size no longer bounds it; the knob does.
        assert_eq!(amd_multistep_requested(512, true, 8), 8);
        assert_eq!(amd_multistep_requested(512, true, 4), 4);
        // `--multi-step` off still means single-step, which `steps == 1` could not express.
        assert_eq!(amd_multistep_requested(512, false, 8), 1);
        // The client's remaining output still bounds it, and a zero knob cannot wedge it.
        assert_eq!(amd_multistep_requested(3, true, 8), 3);
        assert_eq!(amd_multistep_requested(0, true, 8), 0);
        assert_eq!(amd_multistep_requested(512, true, 0), 1);
        // And the nominal default is now reachable on this backend, which a ceiling of 4 made
        // impossible: `decode_quantum` clamps the request to DEFERRED_TOKEN_MAX_STEPS.
        let positions = [0u32; 16];
        assert_eq!(
            crate::sched::multistep::decode_quantum(
                0..16,
                &positions,
                81_920,
                amd_multistep_requested(512, true, 8),
                crate::exec::amd::DEFERRED_TOKEN_MAX_STEPS,
            ),
            Ok(8)
        );
    }

    #[cfg(any(feature = "cuda", feature = "hsa", feature = "cpu"))]
    #[test]
    fn multistep_honors_scheduler_runtime_and_output_caps() {
        for (batch, expected) in [(1, 4), (4, 2), (16, 1)] {
            let steps = MultiStep::for_batch(batch).steps as usize;
            assert_eq!(multistep_requested(16, steps, 8), expected);
        }
        assert_eq!(multistep_requested(16, 1, 8), 1);
        assert_eq!(multistep_requested(16, 8, 4), 4);
        assert_eq!(multistep_requested(16, 8, 1), 1);
        assert_eq!(multistep_requested(16, 8, 0), 1);
        assert_eq!(multistep_requested(3, 8, 4), 3);
        assert_eq!(multistep_requested(0, 8, 4), 0);
    }

    fn queued_test_mux(
        metrics: Arc<Metrics>,
        capacity: usize,
    ) -> (ModelMux, mpsc::Receiver<MuxMsg>) {
        let (tx, rx) = mpsc::channel(capacity + CONTROL_SLACK);
        (
            ModelMux {
                retiring: Default::default(),
                completed: Default::default(),
                tx,
                metrics,
                preempt: Arc::default(),
                preempt_notify: Arc::default(),
                arrival_notify: Arc::default(),
                ingress: Arc::default(),
                preempted: Arc::default(),
                queue_cap: capacity,
                prefix_block_rows: 0,
                mapped_rows: false,
                slot_resume_supported: false,
                overload_shed: Arc::default(),
            },
            rx,
        )
    }

    #[tokio::test]
    async fn pd_source_handoff_completes_while_actual_decode_admission_is_blocked() {
        use crate::serve::pd::{KvImage, Outcome};
        let now = Instant::now();
        let source = Arc::new(Metrics::default());
        let decode = Arc::new(Metrics::default());
        let (mux, mut rx) = queued_test_mux(decode.clone(), 1);
        assert!(mux.submit(test_job()).is_ok());
        mux.arrival_notify.notified().await;
        let (respond, mut client) = crate::serve::stream::channel();
        let mut job = test_job();
        job.respond = respond;
        job.prompt_ids = vec![1, 2, 3];
        job.gen.params.logprobs = Some(crate::text::logprobs::LogprobRequest {
            top: 1,
            raw_logits: false,
        });
        let (ptx, prx) = crate::serve::stream::channel();
        let expected = crate::text::logprobs::TokenLogprobs {
            logprob: -0.125,
            top: vec![(120, -0.125)],
        };
        ptx.try_send(StreamChunk::Token {
            id: 120,
            text: String::new(),
            logprobs: Some(Box::new(expected.clone())),
            frame: None,
        })
        .unwrap();
        ptx.try_send(StreamChunk::Done {
            executed: 1,
            reason: FinishReason::Length,
            usage: crate::serve::stream::TokenUsage {
                cached_tokens: 2,
                ..Default::default()
            },
        })
        .unwrap();
        drop(ptx);
        let (image_tx, image_rx) = tokio::sync::oneshot::channel();
        assert!(image_tx
            .send(Ok(KvImage {
                key: "key".into(),
                rows: 3,
                bytes: vec![42].into(),
                handoff_started: now
            }))
            .is_ok());
        let mut worker = Box::pin(crate::serve::pd::drive_handoff(
            &mux,
            job,
            now,
            prx,
            image_rx,
            Outcome::new(source.clone(), now),
            None,
        ));
        tokio::select! {
            _ = &mut worker => panic!("decode queue must still be full"),
            result = tokio::time::timeout(std::time::Duration::from_secs(1), mux.arrival_notify.notified()) => result.unwrap(),
        }
        // Only the completed handoff notifies while admission is blocked.
        assert_eq!(decode.queued_requests.load(Ordering::Relaxed), 1);
        let before_room = Instant::now();
        let filler = rx.try_recv().unwrap();
        note_dequeued(&filler, &decode);
        tokio::time::timeout(std::time::Duration::from_secs(1), worker)
            .await
            .unwrap();
        let msg = rx.try_recv().unwrap();
        note_dequeued(&msg, &decode);
        let MuxMsg::Job(mut queued, _) = msg else {
            panic!("missing decode job");
        };
        let import = queued.opts.import.as_mut().unwrap();
        import.poll();
        let payload = import.payload().unwrap();
        assert!(payload.first >= now && payload.first <= before_room);
        assert_eq!((payload.token, payload.cached_tokens), (120, 2));
        assert_eq!(payload.logprobs.as_deref(), Some(&expected));
        import.outcome.settle();
        assert!(client.try_recv().is_err());
        assert_eq!(decode.requests.load(Ordering::Relaxed), 1);
        assert_eq!(decode.queued_requests.load(Ordering::Relaxed), 0);
        assert_eq!(source.serving.aborted.load(Ordering::Relaxed), 0);
    }

    #[tokio::test]
    async fn bounded_ingress_reports_full_closed_and_depth() {
        let metrics = Arc::new(Metrics::default());
        let (mux, mut rx) = queued_test_mux(metrics.clone(), 1);

        let (a, b) = (mux.ingress(), mux.ingress());
        assert_eq!(mux.ingress.pending(), 2);
        drop(a);
        assert_eq!(mux.ingress.pending(), 1);
        drop(b);
        assert_eq!(mux.ingress.pending(), 0);

        assert!(mux.submit(test_job()).is_ok());
        assert_eq!(metrics.queued_requests.load(Ordering::Relaxed), 1);
        assert!(matches!(mux.submit(test_job()), Err(SubmitError::Full(_))));
        assert_eq!(metrics.queued_requests.load(Ordering::Relaxed), 1);

        assert!(tokio::time::timeout(
            std::time::Duration::from_millis(5),
            mux.submit_wait_arrived(test_job(), Instant::now(), Some(mux.ingress())),
        )
        .await
        .is_err());
        assert_eq!(metrics.queued_requests.load(Ordering::Relaxed), 1);
        assert_eq!(mux.ingress.pending(), 0);
        let submissions: Vec<_> = (0..16)
            .map(|_| {
                let mux = mux.clone();
                tokio::spawn(async move { mux.submit_wait(test_job()).await })
            })
            .collect();
        let msg = rx.try_recv().unwrap();
        note_dequeued(&msg, &metrics);
        for _ in 0..16 {
            let msg = tokio::time::timeout(std::time::Duration::from_secs(5), rx.recv())
                .await
                .unwrap()
                .unwrap();
            assert_eq!(metrics.queued_requests.load(Ordering::Relaxed), 1);
            note_dequeued(&msg, &metrics);
        }
        for task in submissions {
            assert!(task.await.unwrap().is_ok());
        }
        assert_eq!(metrics.requests.load(Ordering::Relaxed), 19);
        assert_eq!(metrics.rejected.load(Ordering::Relaxed), 1);
        assert_eq!(metrics.queued_requests.load(Ordering::Relaxed), 0);

        let now = Instant::now();
        let import_job = |prefill, respond| {
            let mut job = test_job();
            job.respond = respond;
            job.opts.import = Some(Box::new(crate::serve::pd::KvImport::ready(
                crate::serve::pd::ReadyImport {
                    image: crate::serve::pd::KvImage {
                        key: "key".into(),
                        rows: 1,
                        bytes: vec![0].into(),
                        handoff_started: now,
                    },
                    token: 1,
                    logprobs: None,

                    first: now,

                    cached_tokens: 0,
                },
                now,
                crate::serve::pd::Outcome::new(prefill, now),
            )));
            job
        };
        let imported = import_job(metrics.clone(), crate::serve::stream::channel().0);
        imported.opts.import.as_ref().unwrap().outcome.settle();
        assert!(mux.submit_wait_arrived(imported, now, None).await.is_ok());
        assert_eq!(metrics.requests.load(Ordering::Relaxed), 19);
        note_dequeued(&rx.try_recv().unwrap(), &metrics);

        assert!(mux.submit(test_job()).is_ok());
        let prefill = Arc::new(Metrics::default());
        let (respond, receiver) = crate::serve::stream::channel();
        let imported = import_job(prefill.clone(), respond);
        let outcome = Arc::downgrade(&imported.opts.import.as_ref().unwrap().outcome);
        let mut waiting = Box::pin(crate::serve::pd::submit_decode(&mux, imported, now));
        assert!(
            tokio::time::timeout(std::time::Duration::from_millis(5), waiting.as_mut())
                .await
                .is_err()
        );
        drop(receiver);
        assert!(
            tokio::time::timeout(std::time::Duration::from_secs(5), waiting)
                .await
                .unwrap()
                .is_none()
        );
        assert!(outcome.upgrade().is_none());
        assert_eq!(prefill.serving.aborted.load(Ordering::Relaxed), 1);
        assert_eq!(
            prefill.serving.aborted_before_first.load(Ordering::Relaxed),
            1
        );
        assert_eq!(metrics.queued_requests.load(Ordering::Relaxed), 1);
        assert_eq!(metrics.requests.load(Ordering::Relaxed), 20);
        assert_eq!(metrics.rejected.load(Ordering::Relaxed), 1);
        note_dequeued(&rx.try_recv().unwrap(), &metrics);
        drop(rx);
        assert!(matches!(
            mux.submit(test_job()),
            Err(SubmitError::Closed(_))
        ));
        assert_eq!(metrics.queued_requests.load(Ordering::Relaxed), 0);
    }

    /// `--serve-max-queued-requests N` holds N, however many of them the dispatcher already moved
    /// off the channel; a job leaving the queue makes room for one more.
    #[test]
    fn the_queue_bound_counts_jobs_off_the_channel_too() {
        let metrics = Arc::new(Metrics::default());
        let (mux, mut rx) = queued_test_mux(metrics.clone(), 3);
        let (mut waiting, mut load) = (std::collections::VecDeque::new(), LoadEstimator::default());
        let (mut draining, mut drain_done, mut late) = (false, None, Vec::new());
        for _ in 0..3 {
            assert!(mux.submit(test_job()).is_ok());
        }
        assert!(matches!(mux.submit(test_job()), Err(SubmitError::Full(_))));
        assert_eq!(
            drain_channel(
                &mut rx,
                &mut waiting,
                &mut load,
                &metrics,
                &mut draining,
                &mut drain_done,
                &mut late,
                None,
            ),
            3
        );
        assert_eq!((waiting.len(), mux.pending()), (3, 3));
        assert!(
            matches!(mux.submit(test_job()), Err(SubmitError::Full(_))),
            "the channel is empty, the queue is not"
        );
        waiting.pop_front();
        note_left(&metrics);
        assert!(mux.submit(test_job()).is_ok());
        assert_eq!(mux.pending(), 3);
        assert_eq!(metrics.rejected.load(Ordering::Relaxed), 2);
    }

    /// An ASR final submitted behind normal jobs is in `waiting` the same loop: the next free slot
    /// is its, and the device deadline (`tick_due`) carries its class.
    #[test]
    fn a_final_behind_normal_jobs_takes_the_next_slot_and_sets_the_deadline() {
        use crate::serve::cosched::{Band, Urgency};
        let metrics = Arc::new(Metrics::default());
        let (tx, mut rx) = mpsc::channel(8 + CONTROL_SLACK);
        let (mut waiting, mut load) = (std::collections::VecDeque::new(), LoadEstimator::default());
        let (mut draining, mut drain_done, mut late) = (false, None, Vec::new());
        let mut keep = Vec::new();
        let now = Instant::now();
        for class in [
            JobClass::Normal,
            JobClass::Normal,
            JobClass::Normal,
            JobClass::Final,
        ] {
            let ((mut job, arrived), rx) = queued_job(10, now);
            job.opts.class = class;
            keep.push(rx);
            tx.try_send(MuxMsg::Job(job, arrived)).ok().unwrap();
            Metrics::inc(&metrics.queued_requests);
        }
        drain_channel(
            &mut rx,
            &mut waiting,
            &mut load,
            &metrics,
            &mut draining,
            &mut drain_done,
            &mut late,
            None,
        );
        let mut slots: Vec<Option<Slot>> = (0..1).map(|_| None).collect();
        let due = tick_due(&slots, &waiting, 0, now);
        assert_eq!(due.band, Band::from(Urgency::Final));
        drain_waiting(
            &mut waiting,
            &mut slots,
            1,
            now,
            250.0,
            None,
            &metrics,
            &EngineHealth::Healthy,
            None,
            false,
        );
        assert_eq!(slots[0].as_ref().map(|s| s.class), Some(JobClass::Final));
        assert_eq!(
            (
                waiting.len(),
                metrics.queued_requests.load(Ordering::Relaxed)
            ),
            (3, 3)
        );
    }

    #[cfg(any(feature = "cuda", feature = "cpu"))]
    fn idle_test_mux(name: &str) -> ModelMux {
        let backend: Arc<dyn crate::device::Backend> =
            Arc::new(crate::device::cpu::CpuBackend::new(1));
        let execset = Arc::new(crate::exec::ExecutorSet::bringup(backend).unwrap());
        let state = Arc::new(AppState::new(crate::orch::Registry::new(), execset));
        spawn(
            name.into(),
            Arc::new(prefill_test_bundle(name)),
            state,
            MuxConfig::default(),
        )
    }

    #[cfg(feature = "cpu")]
    #[tokio::test]
    async fn fenced_drain_survives_a_cancelled_waiter_and_can_be_retried() {
        let mux = idle_test_mux("fenced-drain-retry");
        let held = mux.ingress_owned();
        assert!(
            tokio::time::timeout(std::time::Duration::from_millis(5), mux.drain_fenced())
                .await
                .is_err()
        );
        drop(held);
        assert!(
            tokio::time::timeout(std::time::Duration::from_secs(5), mux.drain_fenced())
                .await
                .unwrap()
        );
        assert!(
            mux.drain_fenced().await,
            "successful completion persists after channel close"
        );
        assert!(
            mux.preempt_fenced().await,
            "a later preempt observes the same completion"
        );
    }

    #[tokio::test]
    async fn dropped_acknowledgement_is_not_a_completion_fence() {
        let mut mux = scripted_mux(|_| Vec::new());
        let (tx, rx) = mpsc::channel(1);
        drop(rx);
        mux.tx = tx;
        assert!(!mux.drain_fenced().await);
        assert!(!mux.preempt_fenced().await);
    }

    #[cfg(feature = "cpu")]
    #[tokio::test]
    async fn retiring_mux_leaves_routing_but_survives_cancelled_eviction() {
        let backend: Arc<dyn crate::device::Backend> =
            Arc::new(crate::device::cpu::CpuBackend::new(1));
        let execset = Arc::new(crate::exec::ExecutorSet::bringup(backend).unwrap());
        let state = Arc::new(AppState::new(crate::orch::Registry::new(), execset));
        let mux = idle_test_mux("retiring-routing");
        state.install_mux("m".into(), mux.clone());
        let held = mux.ingress_owned();
        let retiring = state.mux_for_retirement("m").unwrap();
        assert!(state.mux("m").is_none());
        assert!(
            tokio::time::timeout(std::time::Duration::from_millis(5), retiring.drain_fenced())
                .await
                .is_err()
        );
        drop(retiring);
        drop(held);
        let resumed = state
            .mux_for_retirement("m")
            .expect("cancellation must retain the fence handle");
        assert!(resumed.drain_fenced().await);
        assert!(state.remove_mux("m").is_some());
        assert!(state.remove_mux("m").is_none());
    }

    /// A DP rank taken out mid-burst: the router stops choosing it the moment its dispatcher leaves
    /// the table, and a job already holding its (now closed) dispatcher is resubmitted to the other
    /// rank instead of failing.
    #[cfg(feature = "cuda")]
    #[tokio::test]
    async fn a_rank_removed_mid_burst_loses_no_request() {
        use crate::serve::dp::{DpRouter, DpSet, RouteCfg};
        let backend: Arc<dyn crate::device::Backend> =
            Arc::new(crate::device::cpu::CpuBackend::new(1));
        let execset = Arc::new(crate::exec::ExecutorSet::bringup(backend).unwrap());
        let state = Arc::new(AppState::new(crate::orch::Registry::new(), execset));
        let mut router = DpRouter::new(RouteCfg::default());
        router.add(DpSet::new(
            "m",
            (0..2)
                .map(|r| (r as u32, r, state.model_metrics(&format!("m#{r}"))))
                .collect(),
        ));
        state.install_dp(router);
        for r in 0..2 {
            let key = format!("m#{r}");
            let mux = spawn(
                key.clone(),
                Arc::new(prefill_test_bundle(&format!("dp-burst-{r}"))),
                Arc::clone(&state),
                MuxConfig::default(),
            );
            state.install_mux(key, mux);
        }
        let set = Arc::clone(state.dp_set("m").unwrap());
        let mut seen = [0usize; 2];
        for _ in 0..6 {
            let (rank, mux, _, _pick) = state
                .dp_route(&set, None, Some(&[1, 2, 3]), 0, false)
                .unwrap();
            seen[rank] += 1;
            assert!(state
                .submit_routed(
                    Some((&set, rank)),
                    None,
                    &mux,
                    test_job(),
                    Instant::now(),
                    None
                )
                .await
                .is_ok());
        }
        assert!(
            seen.iter().all(|&n| n > 0),
            "both ranks take work: {seen:?}"
        );

        let stale = state.mux("m#0").unwrap();
        let removed = state.remove_mux("m#0").unwrap();
        removed.drain().await;
        assert!(stale.is_closed());
        for _ in 0..16 {
            let (rank, _, _, _) = state.dp_route(&set, Some("s"), None, 0, false).unwrap();
            assert_eq!(rank, 1, "a removed rank is never routed to");
        }
        assert!(state
            .submit_routed(
                Some((&set, 0)),
                None,
                &stale,
                test_job(),
                Instant::now(),
                None
            )
            .await
            .is_ok());
        assert_eq!(set.stats.retries.load(Ordering::Relaxed), 1);
        state.remove_mux("m#1");
        assert!(state.dp_route(&set, None, None, 0, false).is_none());
        assert!(matches!(
            state
                .submit_routed(
                    Some((&set, 0)),
                    None,
                    &stale,
                    test_job(),
                    Instant::now(),
                    None
                )
                .await,
            Err(SubmitError::Closed(_))
        ));
    }

    /// An idle stream holding ingress must not hold a preempt: it completes, and the held work's
    /// later submission is told the model was preempted.
    #[cfg(feature = "cuda")]
    #[tokio::test]
    async fn preempt_does_not_wait_for_held_ingress() {
        let mux = idle_test_mux("preempt-held-ingress");
        let held = mux.ingress_owned();
        tokio::time::timeout(std::time::Duration::from_secs(5), mux.preempt())
            .await
            .expect("preempt waited on ingress");
        assert!(mux.preempted());
        assert!(matches!(
            mux.submit_wait(test_job()).await,
            Err(SubmitError::Closed(_))
        ));
        drop(held);
    }

    /// A graceful drain held only by ingress completes once that request leaves without submitting.
    #[cfg(feature = "cuda")]
    #[tokio::test]
    async fn graceful_drain_wakes_when_ingress_leaves() {
        let mux = idle_test_mux("drain-ingress-leaves");
        let held = mux.ingress_owned();
        let draining = {
            let mux = mux.clone();
            tokio::spawn(async move { mux.drain().await })
        };
        tokio::time::sleep(std::time::Duration::from_millis(100)).await;
        assert!(
            !draining.is_finished(),
            "a graceful drain closed on a request past model lookup"
        );
        drop(held);
        tokio::time::timeout(std::time::Duration::from_secs(5), draining)
            .await
            .expect("drain never woke")
            .unwrap();
        assert!(!mux.preempted());
    }

    /// A request holding ingress through a graceful drain submits into a live dispatcher: the
    /// count reaches zero only once its job is on the channel, so the drain serves it.
    #[cfg(feature = "cuda")]
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn graceful_drain_serves_the_job_that_held_ingress() {
        let mux = idle_test_mux("drain-ingress-submits");
        let held = mux.ingress();
        let draining = {
            let mux = mux.clone();
            tokio::spawn(async move { mux.drain().await })
        };
        tokio::time::sleep(std::time::Duration::from_millis(100)).await;
        assert!(!draining.is_finished());
        let ((job, arrived), _rx) = queued_job(1, Instant::now());
        assert!(
            mux.submit_arrived(job, arrived, Some(held)).is_ok(),
            "the drain closed on a request past model lookup"
        );
        assert_eq!(mux.ingress.pending(), 0);
        tokio::time::timeout(std::time::Duration::from_secs(5), draining)
            .await
            .expect("drain never finished")
            .unwrap();
    }

    #[test]
    fn disconnected_job_is_not_admitted() {
        let metrics = Arc::new(Metrics::default());
        let mut slots: Vec<Option<Slot>> = std::iter::once_with(|| None).collect();

        assert!(admit_into(
            &mut slots,
            1,
            test_job(),
            Instant::now(),
            None,
            &metrics,
            &EngineHealth::Healthy,
            None,
            false,
        )
        .is_none());
        assert!(slots[0].is_none());
    }

    /// Run a test of the SLO-derived queue TTL under the latency objective. The serving class
    /// is process-wide under `auto`: a tick in another test can observe load and switch it to
    /// high concurrency, where nothing waiting is ever shed, while this test runs.
    fn under_the_slo_ttl<R>(f: impl FnOnce() -> R) -> R {
        let mut config = crate::config::RuntimeConfig::get().clone();
        config.objective = crate::serve::policy::Objective::Latency;
        crate::config::scoped(Some(Box::leak(Box::new(config))), f)
    }

    /// A queued job whose client is still connected; the caller must keep the receiver alive.
    fn queued_job(
        prompt: usize,
        arrived: Instant,
    ) -> ((Job, Instant), crate::serve::stream::ChunkReceiver) {
        let (respond, rx) = crate::serve::stream::channel();
        let job = Job {
            prompt_ids: vec![1; prompt],
            gen: GenParams {
                max_tokens: 1,
                ..GenParams::default()
            },
            arrived,
            respond,
            opts: Default::default(),
        };
        ((job, arrived), rx)
    }

    /// 1000 rows of budget at one byte per row; a slot table nothing else is using.
    fn starvation_fixture() -> (
        Arc<Metrics>,
        Vec<Option<Slot>>,
        crate::sched::admission::KvBudget,
        Vec<crate::serve::stream::ChunkReceiver>,
    ) {
        let metrics = Arc::new(Metrics::default());
        let budget = crate::sched::admission::KvBudget::linear(1, 1_000);
        let mut slots: Vec<Option<Slot>> = (0..8).map(|_| None).collect();
        // One live sequence already holding 301 rows, so a 701-row request cannot be seated
        // until something retires, but a 101-row one can.
        let ((job, arrived), rx) = queued_job(300, Instant::now());
        assert!(admit_into(
            &mut slots,
            8,
            job,
            arrived,
            None,
            &metrics,
            &EngineHealth::Healthy,
            Some(budget),
            false,
        )
        .is_none());
        (metrics, slots, budget, vec![rx])
    }

    /// A standing queue alone keeps the K-step quantum; prefill, a seatable waiter, or (with no
    /// queue) a slot freed last tick drop it to one step.
    #[test]
    fn the_quantum_yields_only_to_work_that_can_start() {
        let never = || -> bool { panic!("not consulted") };
        assert!(quantum_yields(true, false, true, never));
        assert!(
            !quantum_yields(false, true, true, || false),
            "saturated: a freed slot went to a waiter"
        );
        assert!(quantum_yields(false, false, true, || true));
        assert!(quantum_yields(false, true, false, never));
        assert!(!quantum_yields(false, false, false, never));

        let (_metrics, mut slots, budget, mut keep) = starvation_fixture();
        let mut waiting = std::collections::VecDeque::new();
        assert!(!waiter_seatable(&waiting, &slots, 8, Some(budget), false));
        let (entry, rx) = queued_job(700, Instant::now());
        keep.push(rx);
        waiting.push_back(entry);
        assert!(
            !waiter_seatable(&waiting, &slots, 8, Some(budget), false),
            "701 rows behind 301 of 1000"
        );
        waiting[0].0.prompt_ids.truncate(100);
        assert!(waiter_seatable(&waiting, &slots, 8, Some(budget), false));
        assert!(waiter_seatable(&waiting, &slots, 8, None, false));
        assert!(
            !waiter_seatable(&waiting, &slots, 8, Some(budget), true),
            "downstream full"
        );
        assert!(
            !waiter_seatable(&waiting, &slots, 1, Some(budget), false),
            "no idle slot in the window"
        );
        slots.truncate(1);
        assert!(!waiter_seatable(&waiting, &slots, 8, Some(budget), false));
    }

    /// The backfill is a throughput win and stays on until the head has actually waited. Both
    /// halves are the contract, so both are asserted here.
    #[test]
    fn a_young_head_yields_to_backfill_and_an_aged_one_stops_it() {
        let now = Instant::now();
        let aging = queue_aging_ms(250.0);
        let young = now - std::time::Duration::from_millis(10);
        let aged = now - std::time::Duration::from_secs_f64(aging / 1e3 + 1.0);

        for (head_arrived, admitted_behind, remaining) in [(young, 3, 1), (aged, 0, 4)] {
            let (metrics, mut slots, budget, mut keep) = starvation_fixture();
            let live_before = slots.iter().flatten().count();
            let mut waiting: std::collections::VecDeque<(Job, Instant)> =
                std::collections::VecDeque::new();
            // A 701-row head that does not fit behind the live sequence...
            let (entry, rx) = queued_job(700, head_arrived);
            keep.push(rx);
            waiting.push_back(entry);
            // ...and three 101-row requests that do.
            for _ in 0..3 {
                let (entry, rx) = queued_job(100, now - std::time::Duration::from_millis(5));
                keep.push(rx);
                waiting.push_back(entry);
            }

            drain_waiting(
                &mut waiting,
                &mut slots,
                8,
                now,
                250.0,
                None,
                &metrics,
                &EngineHealth::Healthy,
                Some(budget),
                false,
            );

            assert_eq!(
                slots.iter().flatten().count() - live_before,
                admitted_behind,
                "younger requests admitted past the head"
            );
            assert_eq!(waiting.len(), remaining);
            // The head keeps its place either way — aging reorders nothing.
            assert_eq!(waiting.front().unwrap().0.prompt_ids.len(), 700);
        }
    }

    /// Repeated passes must not starve the aged head: once it blocks the backfill, the only
    /// thing it waits on is retirement, and it takes the slot the moment one frees.
    #[test]
    fn an_aged_head_is_seated_as_soon_as_a_live_sequence_retires() {
        let now = Instant::now();
        let (metrics, mut slots, budget, mut keep) = starvation_fixture();
        let mut waiting: std::collections::VecDeque<(Job, Instant)> =
            std::collections::VecDeque::new();
        let (entry, rx) = queued_job(700, now - std::time::Duration::from_secs(5));
        keep.push(rx);
        waiting.push_back(entry);
        for _ in 0..3 {
            let (entry, rx) = queued_job(100, now);
            keep.push(rx);
            waiting.push_back(entry);
        }

        let mut pass = |slots: &mut Vec<Option<Slot>>, waiting: &mut _| {
            drain_waiting(
                waiting,
                slots,
                8,
                now,
                250.0,
                None,
                &metrics,
                &EngineHealth::Healthy,
                Some(budget),
                false,
            );
        };
        pass(&mut slots, &mut waiting);
        assert_eq!(waiting.len(), 4, "blocked while the budget is held");

        // The live sequence retires, freeing its 301 rows. The head takes them, and the
        // backfill resumes behind it for as many of the 101-row requests as still fit
        // (701 + 101 + 101 = 903 of 1000; the fourth is held again, this time fairly).
        slots[0] = None;
        pass(&mut slots, &mut waiting);
        assert!(
            slots.iter().flatten().any(|s| s.prompt_ids.len() == 700),
            "the aged head goes first"
        );
        assert_eq!(waiting.len(), 1);
        assert_eq!(waiting.front().unwrap().0.prompt_ids.len(), 100);
    }

    /// A queued entry whose client vanished must be swept even when no slot is free — the
    /// per-request check inside `admit_into` only runs when there is somewhere to put it.
    #[test]
    fn waiting_entries_are_swept_for_disconnects_with_a_full_slot_table() {
        let now = Instant::now();
        let metrics = Arc::new(Metrics::default());
        let mut slots: Vec<Option<Slot>> = Vec::new();
        let mut waiting: std::collections::VecDeque<(Job, Instant)> =
            std::collections::VecDeque::new();
        metrics.queued_requests.store(2, Ordering::Relaxed);
        let (gone, rx) = queued_job(10, now);
        drop(rx);
        waiting.push_back(gone);
        let (live, keep) = queued_job(10, now);
        waiting.push_back(live);

        drain_waiting(
            &mut waiting,
            &mut slots,
            0,
            now,
            250.0,
            None,
            &metrics,
            &EngineHealth::Healthy,
            None,
            false,
        );

        assert_eq!(waiting.len(), 1, "the disconnected entry is gone");
        assert_eq!(metrics.queued_requests.load(Ordering::Relaxed), 1);
        assert_eq!(metrics.admit_shed.load(Ordering::Relaxed), 0, "not a shed");
        drop(keep);
    }

    /// The TTL is the one shed plow performs, and it only ever touches a request that has not
    /// started. It answers the stream rather than dropping it silently.
    #[test]
    fn queue_ttl_override_sets_or_disables_the_shed() {
        under_the_slo_ttl(|| {
            assert_eq!(queue_ttl_with(250.0, None), QUEUE_TTL_FLOOR_MS);
            assert_eq!(queue_ttl_with(1_000.0, None), 40_000.0);
            assert_eq!(queue_ttl_with(250.0, Some(600_000.0)), 600_000.0);
            assert!(queue_ttl_with(250.0, Some(0.0)).is_infinite());
            assert_eq!(
                queue_verdict(false, 1e9, 250.0, JobClass::Normal),
                Queued::Expired
            );
        });
    }

    #[test]
    fn a_request_past_the_queue_ttl_is_shed_with_an_answer() {
        under_the_slo_ttl(|| {
            let now = Instant::now();
            let metrics = Arc::new(Metrics::default());
            let mut slots: Vec<Option<Slot>> = Vec::new();
            let mut waiting: std::collections::VecDeque<(Job, Instant)> =
                std::collections::VecDeque::new();
            metrics.queued_requests.store(1, Ordering::Relaxed);
            let ttl = queue_ttl_ms(250.0);
            let (stale, mut rx) = queued_job(
                10,
                now - std::time::Duration::from_secs_f64(ttl / 1e3 + 1.0),
            );
            waiting.push_back(stale);

            drain_waiting(
                &mut waiting,
                &mut slots,
                0,
                now,
                250.0,
                None,
                &metrics,
                &EngineHealth::Healthy,
                None,
                false,
            );

            assert!(waiting.is_empty());
            assert_eq!(metrics.admit_shed.load(Ordering::Relaxed), 1);
            assert_eq!(metrics.queued_requests.load(Ordering::Relaxed), 0);
            assert!(matches!(
                rx.try_recv(),
                Ok(StreamChunk::Err(crate::RuntimeError::Rejected(_)))
            ));
        });
    }

    /// A critical arrival is seated ahead of older normal ones; a bulk one past its (shorter)
    /// TTL is shed while a normal one of the same age still waits.
    #[test]
    fn waiting_is_served_by_class_and_bulk_goes_stale_first() {
        under_the_slo_ttl(|| {
            let now = Instant::now();
            let metrics = Arc::new(Metrics::default());
            let mut slots: Vec<Option<Slot>> = std::iter::repeat_with(|| None).take(1).collect();
            let mut waiting = std::collections::VecDeque::new();
            let ms = |v: f64| std::time::Duration::from_secs_f64(v / 1e3);
            let (normal, _rx_n) = queued_job(10, now - ms(50.0));
            let ((mut critical, t), _rx_c) = queued_job(20, now - ms(10.0));
            critical.opts.class = JobClass::Critical;
            let stale = now - ms(queue_ttl_ms(250.0) * 0.5);
            let ((mut bulk, tb), mut rx_b) = queued_job(30, stale);
            bulk.opts.class = JobClass::Bulk;
            let (old_normal, _rx_o) = queued_job(40, stale);
            waiting.extend([normal, (critical, t), (bulk, tb), old_normal]);
            metrics.queued_requests.store(4, Ordering::Relaxed);
            drain_waiting(
                &mut waiting,
                &mut slots,
                1,
                now,
                250.0,
                None,
                &metrics,
                &EngineHealth::Healthy,
                None,
                false,
            );
            assert_eq!(slots[0].as_ref().unwrap().prompt_ids.len(), 20);
            assert!(matches!(rx_b.try_recv(), Ok(StreamChunk::Err(_))));
            let left: Vec<_> = waiting.iter().map(|(j, _)| j.prompt_ids.len()).collect();
            assert_eq!(left, [40, 10], "oldest first within a class");
        });
    }

    #[test]
    fn cache_first_seats_the_most_cached_waiter_by_a_block_within_the_head_class() {
        use super::{cache_first, JobClass::*, CACHE_FIRST_WAIT_MS};
        let n = |w: f64| (Normal, w);
        // A block better than the head wins; ties go to the earlier waiter.
        assert_eq!(
            cache_first(&[n(5.0), n(4.0), n(3.0)], &[1536, 6144, 6144], 2048),
            Some(1)
        );
        // Less than a block better: FIFO.
        assert_eq!(cache_first(&[n(5.0), n(4.0)], &[1536, 3500], 2048), None);
        // The head already holds the most cache.
        assert_eq!(cache_first(&[n(5.0), n(4.0)], &[8192, 2048], 2048), None);
        // Only the head's class competes: a cached bulk waiter never overtakes it.
        assert_eq!(cache_first(&[n(5.0), (Bulk, 9.0)], &[0, 8192], 2048), None);
        // The head keeps its seat once it has waited the bound.
        assert_eq!(
            cache_first(&[n(CACHE_FIRST_WAIT_MS), n(1.0)], &[0, 8192], 2048),
            None
        );
        assert_eq!(cache_first(&[], &[], 2048), None);
    }

    /// A continuing session turn takes the slot ahead of a session opening, but only until the
    /// opening request has waited the bound; past it, arrival order decides.
    #[test]
    fn continuing_turns_go_first_within_the_wait_bound() {
        let now = Instant::now();
        let bound = crate::serve::cosched::max_wait();
        let seat = |opening_waited: std::time::Duration| {
            let metrics = Arc::new(Metrics::default());
            let mut slots: Vec<Option<Slot>> = std::iter::repeat_with(|| None).take(1).collect();
            let (opening, _rx_o) = queued_job(10, now - opening_waited);
            let ((mut next, t), _rx_c) = queued_job(20, now);
            next.opts.continuing = true;
            let mut waiting: std::collections::VecDeque<_> = [opening, (next, t)].into();
            metrics.queued_requests.store(2, Ordering::Relaxed);
            drain_waiting(
                &mut waiting,
                &mut slots,
                1,
                now,
                250.0,
                None,
                &metrics,
                &EngineHealth::Healthy,
                None,
                false,
            );
            slots[0].as_ref().unwrap().prompt_ids.len()
        };
        assert_eq!(
            seat(bound / 2),
            20,
            "the continuing turn overtakes a young opening"
        );
        assert_eq!(
            seat(bound + std::time::Duration::from_millis(1)),
            10,
            "never past the bound"
        );

        let o = |continuing, ago_ms| {
            seat_order(
                JobClass::Normal,
                continuing,
                1,
                now - std::time::Duration::from_millis(ago_ms),
                now,
                bound,
            )
        };
        let aged = bound.as_millis() as u64 + 10;
        assert!(
            o(false, aged + 5) < o(false, aged),
            "aged requests are oldest first"
        );
        assert!(o(false, aged) < o(true, 0));
        assert!(o(true, 0) < o(false, 500));
        assert!(o(false, 500) < o(false, 100));
        let critical = seat_order(JobClass::Critical, false, 9, now, now, bound);
        assert!(critical < o(false, aged), "class still comes first");
    }

    /// Tenant A queues four jobs, then B and C one each: within the class they are seated A, B, C,
    /// A, A, A (one seat per tenant per round), A's in arrival order. Untagged jobs keep FIFO.
    #[test]
    fn tenants_are_seated_round_robin_within_a_class() {
        let now = Instant::now();
        let metrics = Arc::new(Metrics::default());
        let mut fair = Fair::default();
        let mut waiting = std::collections::VecDeque::new();
        let mut keep = Vec::new();
        for (i, (tenant, class)) in [
            (1, JobClass::Normal),
            (1, JobClass::Normal),
            (1, JobClass::Normal),
            (1, JobClass::Normal),
            (2, JobClass::Normal),
            (3, JobClass::Normal),
            (4, JobClass::Final),
        ]
        .into_iter()
        .enumerate()
        {
            let ((mut job, _), rx) = queued_job(1 + i, now);
            job.opts.tenant = Some(tenant);
            job.opts.class = class;
            keep.push(rx);
            waiting.push_back((job, now - std::time::Duration::from_millis(100 - i as u64)));
        }
        let mut seated = Vec::new();
        for _ in 0..7 {
            let mut slots: Vec<Option<Slot>> = (0..1).map(|_| None).collect();
            drain_waiting_session(
                &mut waiting,
                &mut slots,
                1,
                now,
                250.0,
                None,
                &metrics,
                &EngineHealth::Healthy,
                None,
                false,
                &mut Retention::off(),
                None,
                &mut fair,
            );
            seated.push(slots[0].as_ref().unwrap().prompt_ids.len());
        }
        assert_eq!(
            seated,
            [7, 1, 5, 6, 2, 3, 4],
            "the final first, then A B C A A A"
        );

        let mut fifo = Fair::default();
        let rounds: Vec<u64> = (0..4).map(|_| fifo.start(None)).collect();
        assert!(rounds.windows(2).all(|w| w[0] <= w[1]));
        fifo.seated(rounds[3]);
        assert_eq!(
            fifo.start(Some(9)),
            fifo.start(None),
            "a new tenant starts at the current round"
        );
    }

    fn cfg_job(prompt: usize) -> ((Job, Instant), crate::serve::stream::ChunkReceiver) {
        let ((mut job, t), rx) = queued_job(prompt, Instant::now());
        job.opts.speech = Some(Box::new(SpeechJob {
            cfg: Some(CfgJob {
                uncond_overlay: Vec::new(),
                params: crate::text::sample::CfgParams {
                    cfg_weight: 0.5,
                    temperature: 1.0,
                    min_p: 0.0,
                    top_p: 1.0,
                    repetition_penalty: 1.0,
                },
                history: Vec::new(),
                seed: None,
                uncond_ids: Vec::new(),
                uncond_overlay_pos: Vec::new(),
            }),
            ..Default::default()
        }));
        ((job, t), rx)
    }

    /// A CFG pair takes an even slot and its odd partner, charges KV for both, and keeps the
    /// partner from every other job while the owner lives; a job that finds only such slots
    /// waits instead of being refused.
    #[test]
    fn cfg_pairs_seat_on_even_odd_slots_and_reserve_the_partner() {
        let metrics = Arc::new(Metrics::default());
        let mut slots: Vec<Option<Slot>> = std::iter::repeat_with(|| None).take(4).collect();
        let admit = |slots: &mut Vec<Option<Slot>>, (job, t): (Job, Instant), budget| {
            admit_into(
                slots,
                4,
                job,
                t,
                None,
                &metrics,
                &EngineHealth::Healthy,
                budget,
                false,
            )
        };
        let (plain, _r0) = queued_job(10, Instant::now());
        assert!(admit(&mut slots, plain, None).is_none());
        let (pair, _r1) = cfg_job(10);
        assert!(admit(&mut slots, pair, None).is_none());
        assert!(slots[2].as_ref().is_some_and(|s| s.cfg.is_some()) && slots[3].is_none());
        assert!(!slot_free(&slots, 3) && slot_free(&slots, 1));
        let (plain, _r2) = queued_job(10, Instant::now());
        assert!(admit(&mut slots, plain, None).is_none());
        assert!(slots[1].is_some() && slots[3].is_none());
        // Only the reserved partner is idle: both kinds wait.
        let (pair, mut r3) = cfg_job(10);
        assert!(admit(&mut slots, pair, None).is_some());
        let (plain, mut r4) = queued_job(10, Instant::now());
        assert!(admit(&mut slots, plain, None).is_some());
        assert!(r3.try_recv().is_err() && r4.try_recv().is_err());
        // The pair's KV is charged twice: 3 live rows-holders x 11 + a new pair's 22 > 50.
        slots[1] = None;
        let budget = crate::sched::admission::KvBudget::linear(1, 50);
        let (pair, _r5) = cfg_job(10);
        assert!(admit(&mut slots, pair, Some(budget)).is_some());
    }

    /// The partner steps on its owner's token, right after it.
    #[cfg(feature = "cuda")]
    #[test]
    fn cfg_owners_feed_their_partner() {
        let (mut owner, _rx) = prefill_test_slot();
        {
            let s = owner.as_mut().unwrap();
            s.step = 1;
            s.out_ids.push(7);
            s.cfg = Some(Box::new(CfgRun {
                rng: None,
                partner_pf: 0,
                cond: Vec::new(),
                uncond: Vec::new(),
                scratch: Vec::new(),
                dev_seeded: false,
                uncond_hidden: Vec::new(),
            }));
        }
        let slots = vec![owner, None];
        assert_eq!(gpu_decode_feeds(&slots, 2), [(0, 7), (1, 7)]);
    }

    /// A failed launch fans out to each row's owner: a CFG partner row to its owner, an empty
    /// row (slot 0 included) to nobody, never to an unrelated neighbour.
    #[test]
    fn pack_owner_names_the_cfg_owner_and_nobody_else() {
        let (mut owner, _rx) = prefill_test_slot();
        owner.as_mut().unwrap().cfg = Some(Box::new(CfgRun {
            rng: None,
            partner_pf: 0,
            cond: Vec::new(),
            uncond: Vec::new(),
            scratch: Vec::new(),
            dev_seeded: false,
            uncond_hidden: Vec::new(),
        }));
        let (plain, _rx2) = prefill_test_slot();
        let slots = vec![None, owner, None, plain, None];
        assert_eq!(pack_owner(&slots, 0), None);
        assert_eq!(pack_owner(&slots, 1), Some(1));
        assert_eq!(pack_owner(&slots, 2), Some(1));
        assert_eq!(pack_owner(&slots, 3), Some(3));
        assert_eq!(pack_owner(&slots, 4), None);
        assert_eq!(pack_owner(&slots, 9), None);
    }

    /// A packed launch stages each member's overlay rows at its launch offset, in pack order: a
    /// pair's partner reads the unconditional rows, and a row no member overlays is unmapped.
    #[test]
    fn packed_overlay_rows_land_at_each_members_launch_offset() {
        let metrics = Arc::new(Metrics::default());
        let mut slots: Vec<Option<Slot>> = std::iter::repeat_with(|| None).take(4).collect();
        // Slot 0: an audio job, overlay rows at prompt positions 1..3, hidden 2.
        let ((mut job, t), _r0) = queued_job(6, Instant::now());
        job.opts.speech = Some(Box::new(SpeechJob {
            overlay: vec![1.0, 1.0, 2.0, 2.0],
            overlay_pos: vec![1, 2],
            ..Default::default()
        }));
        assert!(admit_into(
            &mut slots,
            4,
            job,
            t,
            None,
            &metrics,
            &EngineHealth::Healthy,
            None,
            false
        )
        .is_none());
        // Slots 2/3: a CFG pair whose every row is an overlay.
        let ((mut job, t), _r1) = cfg_job(3);
        {
            let sp = job.opts.speech.as_mut().unwrap();
            sp.overlay = vec![10.0, 10.0, 11.0, 11.0, 12.0, 12.0];
            sp.overlay_pos = vec![0, 1, 2];
            sp.cfg.as_mut().unwrap().uncond_overlay = vec![20.0, 20.0, 21.0, 21.0, 22.0, 22.0];
        }
        assert!(admit_into(
            &mut slots,
            4,
            job,
            t,
            None,
            &metrics,
            &EngineHealth::Healthy,
            None,
            false
        )
        .is_none());
        assert!(slots[2].as_ref().is_some_and(|s| s.cfg.is_some()) && slots[3].is_none());

        // Launch: slot 0 rows [0, 2), partner rows [1, 3), owner rows [0, 2).
        let pack = [(0, 0, 2), (3, 1, 2), (2, 0, 2)];
        let (mut rows, mut index) = (Vec::new(), Vec::new());
        speech_pack_overlay(&slots, &pack, 8, &mut rows, &mut index);
        assert_eq!(index, [u32::MAX, 0, 1, 2, 3, 4, u32::MAX, u32::MAX]);
        assert_eq!(
            rows,
            [1.0, 1.0, 21.0, 21.0, 22.0, 22.0, 10.0, 10.0, 11.0, 11.0]
        );

        // Frontiers: the partner's lives in its owner; the pair is done when both members are.
        assert_eq!(pack_row(&slots, 3).map(|(_, pf)| pf), Some(0));
        set_pack_frontier(&mut slots, 2, 2);
        assert!(!packed_prompt_done(&slots, 2, 1));
        set_pack_frontier(&mut slots, 3, 2);
        assert_eq!(pack_row(&slots, 3).map(|(_, pf)| pf), Some(2));
        assert!(packed_prompt_done(&slots, 2, 1) && !packed_prompt_done(&slots, 2, 0));
        assert!(pack_row(&slots, 1).is_none());
    }

    #[test]
    fn packed_speech_keeps_prompt_and_decode_frame_embeddings_between_overlays() {
        let (mut a, _rx) = prefill_test_slot();
        a.as_mut().unwrap().speech = Some(Box::new(prefix_test_speech()));
        let (mut b, _rx_b) = prefill_test_slot();
        b.as_mut().unwrap().speech = Some(Box::new(SpeechJob {
            overlay: vec![9.0, 8.0],
            overlay_pos: vec![0],
            ..prefix_test_speech()
        }));
        let slots = [a, None, b];
        let mut rows = Vec::new();
        let mut index = Vec::new();
        // Decode slot 0 at a position past all prompt overlays, then a new prompt on slot 2.
        speech_pack_overlay(&slots, &[(0, 100, 1), (2, 0, 2)], 5, &mut rows, &mut index);
        assert_eq!(index, [OVERLAY_KEEP, 0, OVERLAY_KEEP, u32::MAX, u32::MAX]);
        assert_eq!(rows, [9.0, 8.0]);
    }

    #[test]
    fn audio_overlay_decode_riders_embed_from_the_token_table() {
        let audio = |overlay: Vec<f32>, overlay_pos: Vec<u32>| {
            let (mut slot, rx) = prefill_test_slot();
            slot.as_mut().unwrap().speech = Some(Box::new(SpeechJob {
                overlay,
                overlay_pos,
                ..Default::default()
            }));
            (slot, rx)
        };
        let (a, _rx_a) = audio(vec![1.0, 1.0, 2.0, 2.0], vec![1, 2]);
        let (b, _rx_b) = audio(vec![5.0, 5.0, 6.0, 6.0], vec![1, 2]);
        let slots = [a, b];
        let (mut rows, mut index) = (Vec::new(), Vec::new());
        // Slot 0 decodes past its prompt as a one-row rider; slot 1 prefills rows [1, 3).
        speech_pack_overlay(&slots, &[(0, 7, 1), (1, 1, 2)], 4, &mut rows, &mut index);
        assert_eq!(index, [u32::MAX, 0, 1, u32::MAX]);
        assert_eq!(rows, [5.0, 5.0, 6.0, 6.0]);
    }

    /// A full downstream stage keeps a request queued, answered with nothing.
    #[test]
    fn a_full_downstream_keeps_the_request_queued() {
        let metrics = Arc::new(Metrics::default());
        let mut slots: Vec<Option<Slot>> = std::iter::repeat_with(|| None).take(1).collect();
        let ((job, arrived), mut rx) = queued_job(10, Instant::now());
        let held = admit_into(
            &mut slots,
            1,
            job,
            arrived,
            None,
            &metrics,
            &EngineHealth::Healthy,
            None,
            true,
        );
        assert!(held.is_some() && slots[0].is_none());
        assert!(rx.try_recv().is_err());
    }

    /// A raw-token consumer that falls behind is parked, not cut: its tokens are held in order,
    /// the slot leaves the decode feeds, and they are delivered with the terminal once it drains.
    #[cfg(feature = "cuda")]
    #[test]
    fn a_slow_raw_token_consumer_is_parked_then_drained() {
        let (mut slot, mut rx) = prefill_test_slot();
        {
            let s = slot.as_mut().unwrap();
            s.raw_tokens = true;
            s.gen.max_tokens = 40;
        }
        let bundle = prefill_test_bundle("park");
        let mut n = 0;
        for t in 0..34u32 {
            assert!(!handle_produced_token(
                &mut slot,
                &None,
                &bundle,
                t,
                1,
                &mut n,
                Some(&[99])
            ));
        }
        let s = slot.as_ref().unwrap();
        assert!(s.parked_at.is_some() && s.held.len() == 2);
        assert!(gpu_decode_feeds(std::slice::from_ref(&slot), 1).is_empty());
        assert!(!handle_produced_token(
            &mut slot,
            &None,
            &bundle,
            99,
            1,
            &mut n,
            Some(&[99])
        ));
        let mut got = Vec::new();
        while let Ok(StreamChunk::Token { id, .. }) = rx.try_recv() {
            got.push(id);
        }
        assert!(!flush_parked(&mut slot, &None) || slot.is_none());
        while let Ok(c) = rx.try_recv() {
            match c {
                StreamChunk::Token { id, .. } => got.push(id),
                StreamChunk::Done { reason, .. } => assert!(matches!(reason, FinishReason::Stop)),
                StreamChunk::Err(e) => panic!("{e}"),
            }
        }
        assert!(slot.is_none(), "finished after the drain");
        assert_eq!(got, (0..34).collect::<Vec<_>>());
    }

    /// A parked consumer that never drains is cut after the park timeout.
    #[cfg(feature = "cuda")]
    #[test]
    fn a_parked_consumer_is_cut_after_the_timeout() {
        let (mut slot, _rx) = prefill_test_slot();
        slot.as_mut().unwrap().raw_tokens = true;
        let bundle = prefill_test_bundle("park-timeout");
        let mut n = 0;
        for t in 0..40u32 {
            handle_produced_token(&mut slot, &None, &bundle, t, 1, &mut n, Some(&[]));
        }
        assert!(!flush_parked(&mut slot, &None));
        slot.as_mut().unwrap().parked_at = Some(Instant::now() - PARK_TIMEOUT - PARK_TIMEOUT);
        assert!(flush_parked(&mut slot, &None));
        assert!(slot.is_none());
    }

    /// A text consumer that falls behind is parked too, not cut at the 33rd chunk: every delta
    /// arrives in order, then the terminal.
    #[cfg(feature = "cuda")]
    #[test]
    fn a_slow_text_consumer_is_parked_then_drained() {
        let (mut slot, mut rx) = prefill_test_slot();
        slot.as_mut().unwrap().gen.max_tokens = 40;
        let bundle = prefill_test_bundle("park-text");
        let mut n = 0;
        for _ in 0..40 {
            assert!(!handle_produced_token(
                &mut slot,
                &None,
                &bundle,
                u32::from(b'a'),
                1,
                &mut n,
                Some(&[])
            ));
        }
        assert!(slot
            .as_ref()
            .is_some_and(|s| s.parked_at.is_some() && s.held_finish.is_some()));
        assert!(gpu_decode_feeds(std::slice::from_ref(&slot), 1).is_empty());
        let (mut text, mut done) = (String::new(), false);
        for _ in 0..4 {
            while let Ok(c) = rx.try_recv() {
                match c {
                    StreamChunk::Token { text: t, .. } => text.push_str(&t),
                    StreamChunk::Done { reason, .. } => {
                        done = matches!(reason, FinishReason::Length)
                    }
                    StreamChunk::Err(e) => panic!("{e}"),
                }
            }
            flush_parked(&mut slot, &None);
        }
        assert!(done && slot.is_none());
        assert_eq!(text, "a".repeat(40));
    }

    /// Aging must always come first, or a request would be shed before it ever blocks the
    /// backfill and the fairness rule would be unreachable.
    #[test]
    fn the_aging_bound_is_always_inside_the_ttl() {
        under_the_slo_ttl(|| {
            for slo in [0.0, 1.0, 250.0, 5_000.0, 1e9] {
                assert!(
                    queue_aging_ms(slo) < queue_ttl_ms(slo),
                    "slo {slo}: aging {} ttl {}",
                    queue_aging_ms(slo),
                    queue_ttl_ms(slo)
                );
            }
            // A disconnect outranks a TTL expiry: there is nobody left to answer 429.
            assert_eq!(
                queue_verdict(true, 1e9, 250.0, JobClass::Normal),
                Queued::Disconnected
            );
            assert_eq!(
                queue_verdict(false, 1e9, 250.0, JobClass::Normal),
                Queued::Expired
            );
            assert_eq!(
                queue_verdict(false, 0.0, 250.0, JobClass::Normal),
                Queued::Retry
            );
            // A nonsensical SLO must not produce a zero or negative bound.
            assert!(queue_aging_ms(f64::NAN).is_finite() && queue_aging_ms(-1.0) > 0.0);
        });
    }

    fn fault(fatal: bool) -> crate::DeviceErrorInfo {
        crate::DeviceErrorInfo {
            operation: "cuStreamSynchronize".into(),
            code: 719,
            name: "CUDA_ERROR_LAUNCH_FAILED".into(),
            fatal,
        }
    }

    #[cfg(any(feature = "cuda", feature = "hsa", feature = "cpu"))]
    #[test]
    fn fatal_tick_fault_overrides_recoverable_errors_in_either_order() {
        let recoverable = crate::RuntimeError::DeviceFault { info: fault(false) };
        let fatal = crate::RuntimeError::DeviceFault { info: fault(true) };
        for errors in [[&recoverable, &fatal], [&fatal, &recoverable]] {
            let mut tick = None;
            for error in errors {
                note_fault(&mut tick, error);
            }
            note_fault(&mut tick, &crate::RuntimeError::Msg("later message".into()));
            assert!(tick.unwrap().fatal);
        }
    }

    #[test]
    fn unretired_tick_retains_resources_and_closes_full_and_empty_client_queues() {
        let (empty, mut rx_empty) = prefill_test_slot();
        let (full, mut rx_full) = prefill_test_slot();
        let full = full.unwrap();
        for id in 0..full.respond.capacity() {
            full.respond
                .try_send(StreamChunk::Token {
                    id: id as u32,
                    text: String::new(),
                    logprobs: None,
                    frame: None,
                })
                .unwrap();
        }
        let resource = Arc::new(());
        let mut slots = [empty, Some(full)];
        quarantine_tick_resources(
            &mut slots,
            resource.clone(),
            &crate::RuntimeError::DeviceFault { info: fault(true) },
        );
        assert!(slots.iter().all(Option::is_none));
        assert_eq!(Arc::strong_count(&resource), 2);
        assert!(matches!(rx_empty.try_recv().unwrap(), StreamChunk::Err(e) if e.is_fatal()));
        assert!(matches!(
            rx_empty.try_recv(),
            Err(mpsc::error::TryRecvError::Disconnected)
        ));
        while rx_full.try_recv().is_ok() {}
        assert!(matches!(
            rx_full.try_recv(),
            Err(mpsc::error::TryRecvError::Disconnected)
        ));
    }

    #[test]
    fn health_degrades_on_nonfatal_and_recovers_on_success() {
        let h = advance_health(EngineHealth::Healthy, Some(fault(false)));
        assert!(matches!(
            h,
            EngineHealth::Degraded {
                consecutive_failures: 1
            }
        ));
        let h = advance_health(h, Some(fault(false)));
        assert!(matches!(
            h,
            EngineHealth::Degraded {
                consecutive_failures: 2
            }
        ));
        let h = advance_health(h, None);
        assert!(matches!(h, EngineHealth::Healthy));
    }

    #[test]
    fn health_dies_on_fatal_and_stays_dead() {
        let h = advance_health(EngineHealth::Healthy, Some(fault(true)));
        assert!(matches!(h, EngineHealth::Dead(_)));
        // Terminal: neither a clean tick nor a non-fatal fault revives it.
        let h = advance_health(h, None);
        assert!(matches!(h, EngineHealth::Dead(_)));
        let h = advance_health(h, Some(fault(false)));
        assert!(matches!(h, EngineHealth::Dead(_)));
    }

    #[test]
    fn health_ignores_clean_ticks() {
        assert!(matches!(
            advance_health(EngineHealth::Healthy, None),
            EngineHealth::Healthy
        ));
    }

    /// A batch failure fans out to every fed slot — the typed fault must
    /// survive the copy (a fatal fault maps to 503; a Msg would read as 500).
    #[cfg(any(feature = "cuda", feature = "hsa", feature = "cpu"))]
    #[test]
    fn fanout_preserves_the_typed_fault() {
        let f = crate::RuntimeError::DeviceFault { info: fault(true) };
        assert!(fanout_err(&f, "ignored").is_fatal());
        let plain = crate::RuntimeError::Msg("boom".into());
        assert!(matches!(
            fanout_err(&plain, "boom"),
            crate::RuntimeError::Msg(m) if m == "boom"
        ));
    }

    fn paging_2layers(max_seqs: i64) -> KvPaging {
        KvPaging {
            block_tokens: 4,
            block_bytes: 64,
            kv_heads: 2,
            head_dim: 8,
            kv_factor: 2,
            max_seqs,
            head_slot_bytes: 64,
            per_layer: vec![
                KvLayerPaging {
                    layer_idx: 0,
                    buffer_name: "kv_cache_L0".into(),
                    initial_blocks: 4,
                },
                KvLayerPaging {
                    layer_idx: 1,
                    buffer_name: "kv_cache_L1".into(),
                    initial_blocks: 4,
                },
            ],
        }
    }

    /// Prefill ticks must never enter the decode-service EWMA: the rung
    /// controller floors its SLO at eight service ticks, so one 420 ms prefill
    /// tick moves that floor past a 250 ms target on its own.
    #[test]
    fn service_sample_excludes_prefill_ticks() {
        assert_eq!(service_sample(420.0, true), None);
        assert_eq!(service_sample(18.3, false), Some(18.3));
        assert_eq!(service_sample(0.0, false), None);

        let mut svc = crate::sched::admission::Ewma::new(0.2);
        for _ in 0..16 {
            svc.update(service_sample(420.0, true).unwrap_or(18.0));
        }
        assert!(svc.get() < 250.0, "decode EWMA stays under the SLO");
        let mut poisoned = crate::sched::admission::Ewma::new(0.2);
        for _ in 0..16 {
            poisoned.update(420.0);
        }
        assert!(poisoned.get() > 250.0, "control: unfiltered EWMA blows it");
    }

    #[test]
    fn kv_reservation_keeps_generated_rows() {
        assert_eq!(reserved_kv_rows(70_000, 700, 0), 70_256);
        assert_eq!(reserved_kv_rows(70_000, 700, 512), 70_640);
        assert_eq!(reserved_kv_rows(4, 0, 0), 5);
        assert_eq!(reserved_kv_rows(4, 2, 9), 13);
    }

    #[test]
    fn decode_rung_attribution_uses_only_fed_slots() {
        let controller = RungController::new(DecodeRungs::new(&[1, 4], 4).unwrap());
        let live_slots = [0usize, 3];
        let feeds = [(live_slots[0], 7u32)];
        let extent = decode_feed_extent(&feeds).unwrap();

        assert_eq!(controller.width(controller.covering(extent)), 1);
        assert_eq!(decode_feed_extent(&[]), None);
    }

    #[test]
    fn decode_progress_uses_completed_steps_and_physical_extent() {
        let feeds = [(0, 7), (3, 9)];
        let progress = completed_decode(&feeds, 2).unwrap();
        assert_eq!(progress.extent, 4);
        assert_eq!(progress.steps.get(), 2);
        assert_eq!(completed_decode(&feeds, 0), None);
        assert_eq!(completed_decode(&[], 4), None);
    }

    fn prefill_test_bundle(name: &str) -> ModelBundle {
        let dir =
            std::env::temp_dir().join(format!("plowrt-prefill-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("weights.json"),
            r#"{"network":"prefill-test","gpu":"cpu","num_gpus":1,"parallel":"none","weight_shared":false,"buckets":[]}"#,
        )
        .unwrap();
        let bundle = ModelBundle::load(&dir).unwrap();
        std::fs::remove_dir_all(dir).unwrap();
        bundle
    }

    #[cfg(any(feature = "hsa", feature = "cpu", feature = "cuda"))]
    mod seq_pd {
        use super::*;
        use crate::serve::engine::SeqEngine;
        use crate::serve::pd::{KvExport, KvImage, KvImport, Outcome, ReadyImport};

        #[derive(Default)]
        struct Engine {
            stop: Arc<Vec<u32>>,
            live: bool,
            exports: usize,
            imports: usize,
            capacity: usize,
            seed: Option<u32>,
            logits: Vec<f32>,
            export_fault: bool,
            on_export: Option<Arc<dyn Fn() + Send + Sync>>,
            host_sampling: bool,
        }

        impl SeqEngine for Engine {
            fn logits_row(&self, _: usize, out: &mut Vec<f32>) -> bool {
                out.extend_from_slice(&self.logits);
                !self.logits.is_empty()
            }
            fn host_sampling(&self) -> bool {
                self.host_sampling
            }
            fn stop_ids(&self) -> &Arc<Vec<u32>> {
                &self.stop
            }
            fn batch(&self) -> usize {
                self.capacity.max(1)
            }
            fn release(&mut self, _: usize) {
                self.live = false;
            }
            fn kv_image_key(&self) -> Option<String> {
                Some("key".into())
            }
            fn export_kv_image(
                &mut self,
                _: usize,
                n: u32,
                out: &mut crate::serve::pd::KvBytes,
            ) -> Result<()> {
                assert!(self.live, "export must precede release");
                assert_eq!(n, 3);
                if self.export_fault {
                    return Err(crate::RuntimeError::DeviceFault { info: fault(true) });
                }
                self.exports += 1;
                *out = vec![42].into();
                Ok(())
            }
            fn export_kv_image_stream(
                &mut self,
                slot: usize,
                n: u32,
                out: &mut crate::serve::pd::KvBytes,
                publish: &mut dyn FnMut(crate::serve::pd::KvBytes),
            ) -> Result<()> {
                self.export_kv_image(slot, n, out)?;
                if let Some(hook) = &self.on_export {
                    publish(vec![42].into());
                    hook();
                    assert!(self.live, "publication precedes source release");
                }
                Ok(())
            }
            fn import_kv_image(
                &mut self,
                _: usize,
                prompt: &[u32],
                image: &crate::serve::pd::KvBytes,
                first: u32,
            ) -> Result<()> {
                assert_eq!(prompt, [1, 2, 3]);
                assert_eq!(&**image, [42]);
                self.live = true;
                self.imports += 1;
                self.seed = Some(first);
                Ok(())
            }
            fn prefill_turn(&self) -> usize {
                0
            }
            fn advance_prefill_turn(&mut self, _: usize) {
                unreachable!()
            }
            fn prefill_prog_t(&self, _: usize) -> Option<u32> {
                None
            }
            fn packable_prefill_span(&self, _: usize, _: u32) -> Option<packet::dev::PrefillSpan> {
                None
            }
            fn advance_packed_prefill(&mut self, _: &[(usize, &[u32])]) -> Result<()> {
                unreachable!()
            }
            fn prefill_frontier(&self, _: usize) -> Option<usize> {
                None
            }
            fn prefill_chunked_at_most(
                &mut self,
                _: usize,
                _: &[u32],
                _: u32,
            ) -> Result<Option<u32>> {
                unreachable!("import must skip prefill")
            }
            fn multistep_quantum(&self, _: &[(usize, u32)], _: usize) -> Option<usize> {
                None
            }
            fn multi_step(
                &mut self,
                _: &[(usize, u32)],
                _: usize,
                _: &mut Vec<u32>,
            ) -> Result<usize> {
                unreachable!()
            }
            fn step_batch(&mut self, _: &[(usize, u32)]) -> Result<Vec<(usize, u32)>> {
                unreachable!()
            }
        }

        #[test]
        fn every_import_state_is_excluded_from_prefill_and_parks_only_when_safe() {
            let now = Instant::now();
            let (mut slot, client) = prefill_test_slot();
            let s = slot.as_mut().unwrap();
            assert!(s.needs_prefill());
            let (import, deliver) = KvImport::pending(now, Outcome::new(Arc::default(), now));
            s.import = Some(Box::new(import));
            assert!(!s.needs_prefill() && s.waiting_import(false) && !s.waiting_import(true));
            assert!(!s.changes_import());
            s.import.as_mut().unwrap().prepare_with(|| Ok(())).unwrap();
            assert!(s.waiting_import(true) && !s.changes_import());
            assert!(deliver
                .send(ReadyImport {
                    image: KvImage {
                        key: "key".into(),
                        rows: 3,
                        bytes: vec![42].into(),
                        handoff_started: now
                    },
                    token: 120,
                    logprobs: None,
                    first: now,
                    cached_tokens: 0,
                })
                .is_ok());
            assert!(
                !s.changes_import(),
                "the channel is snapshotted before pipeline drain"
            );
            s.import.as_mut().unwrap().poll();
            assert!(s.changes_import() && !s.waiting_import(true) && !s.needs_prefill());
            let (import, deliver) = KvImport::pending(now, Outcome::new(Arc::default(), now));
            s.import = Some(Box::new(import));
            drop(deliver);
            s.import.as_mut().unwrap().poll();
            assert!(s.changes_import() && !s.waiting_import(false) && !s.needs_prefill());
            let (mut import, _deliver) = KvImport::pending(now, Outcome::new(Arc::default(), now));
            import.prepare_with(|| Ok(())).unwrap();
            s.import = Some(Box::new(import));
            drop(client);
            assert!(s.changes_import() && !s.waiting_import(true) && !s.needs_prefill());
        }

        #[test]
        fn the_sequential_slo_planner_never_prefills_a_pending_ready_or_abandoned_import() {
            let now = Instant::now();
            for state in ["pending", "prepared", "ready", "abandoned"] {
                let (slot, _client) = prefill_test_slot();
                let (mut active, _active_client) = prefill_test_slot();
                active.as_mut().unwrap().step = 1;
                active.as_mut().unwrap().out_ids.push(120);
                let mut slots = vec![slot, active];
                let (import, deliver) = KvImport::pending(now, Outcome::new(Arc::default(), now));
                slots[0].as_mut().unwrap().import = Some(Box::new(import));
                if state == "prepared" {
                    slots[0]
                        .as_mut()
                        .unwrap()
                        .import
                        .as_mut()
                        .unwrap()
                        .prepare_with(|| Ok(()))
                        .unwrap();
                }
                if state == "ready" {
                    assert!(deliver
                        .send(ReadyImport {
                            image: KvImage {
                                key: "key".into(),
                                rows: 3,
                                bytes: vec![42].into(),
                                handoff_started: now
                            },
                            token: 120,
                            logprobs: None,
                            first: now,
                            cached_tokens: 0,
                        })
                        .is_ok());
                    slots[0].as_mut().unwrap().import.as_mut().unwrap().poll();
                } else if state == "abandoned" {
                    drop(deliver);
                    slots[0].as_mut().unwrap().import.as_mut().unwrap().poll();
                }
                #[cfg(feature = "cuda")]
                assert_eq!(gpu_decode_feeds(&slots, 2), [(1, 120)]);
                let plan = amd_slo_plan(
                    &Engine {
                        capacity: 2,
                        ..Default::default()
                    },
                    &slots,
                    Default::default(),
                    crate::sched::step::Tick {
                        cap_rows: 128,
                        packing: false,
                        rotate: false,
                        turn: 0,
                        slots: 2,
                    },
                    crate::sched::slo::Targets {
                        ttft_ms: Some(100.),
                        tbt_ms: Some(10.),
                    },
                    &mut Default::default(),
                    now,
                );
                assert!(
                    plan.launches
                        .iter()
                        .all(|l| l.spans.iter().all(|s| s.slot != 0))
                        && plan.decodes == [1],
                    "{state}: {plan:?}"
                );
            }
        }

        #[test]
        fn engine_dead_pending_fanout_preserves_one_typed_terminal_and_abort() {
            for source_first in [false, true] {
                let now = Instant::now();
                let source = Arc::new(Metrics::default());
                let decode = Arc::new(Metrics::default());
                let outcome = Outcome::new(source.clone(), now);
                let (mut slot, mut client) = prefill_test_slot();
                let (mut import, _deliver) = KvImport::pending(now, outcome.clone());
                import.metrics = Some(decode.clone());
                slot.as_mut().unwrap().import = Some(Box::new(import));
                if source_first {
                    assert!(outcome.report_abort());
                    slot.as_ref()
                        .unwrap()
                        .respond
                        .try_send(StreamChunk::Err(crate::RuntimeError::Unavailable(
                            "source failed".into(),
                        )))
                        .unwrap();
                }
                fail_slot(
                    &mut slot,
                    &None,
                    crate::RuntimeError::DeviceFault { info: fault(true) },
                );
                assert!(slot.is_none());
                let StreamChunk::Err(error) = client.try_recv().unwrap() else {
                    panic!("missing failure");
                };
                assert_eq!(error.is_fatal(), !source_first);
                assert!(client.try_recv().is_err());
                drop(outcome);
                assert_eq!(source.serving.aborted.load(Ordering::Relaxed), 1);
                assert_eq!(decode.serving.aborted.load(Ordering::Relaxed), 0);
            }
        }

        #[test]
        fn pending_import_waits_without_prefill_then_seats_and_counts_decode_once() {
            let now = Instant::now();
            let source = Arc::new(Metrics::default());
            let decode = Arc::new(Metrics::default());
            let bundle = prefill_test_bundle("seq-pending-import");
            let (slot, mut rx) = prefill_test_slot();
            let mut slots = vec![slot];
            let s = slots[0].as_mut().unwrap();
            s.gen.max_tokens = 2;
            s.raw_tokens = true;
            let (mut import, deliver) = KvImport::pending(now, Outcome::new(source.clone(), now));
            import.metrics = Some(decode.clone());
            s.import = Some(Box::new(import));
            let mut e = Engine::default();
            assert!(!seq_seat_imports(
                &mut e,
                &mut slots,
                &None,
                &bundle,
                &[],
                &mut None
            ));
            assert_eq!(e.imports, 0);
            assert!(slots[0].as_ref().unwrap().telemetry.is_none());
            assert_eq!(decode.serving.running.load(Ordering::Relaxed), 0);
            assert!(rx.try_recv().is_err());
            assert!(deliver
                .send(ReadyImport {
                    image: KvImage {
                        key: "key".into(),
                        rows: 3,
                        bytes: vec![42].into(),
                        handoff_started: now
                    },
                    token: 120,
                    logprobs: None,
                    first: now,
                    cached_tokens: 2,
                })
                .is_ok());
            let import_work = seq_seat_imports(&mut e, &mut slots, &None, &bundle, &[], &mut None);
            assert!(import_work && service_sample(12.0, import_work).is_none());
            assert_eq!(e.imports, 1);
            assert_eq!(e.seed, Some(120));
            assert!(matches!(
                rx.try_recv().unwrap(),
                StreamChunk::Token { id: 120, .. }
            ));
            assert!(slots[0].as_ref().unwrap().telemetry.is_some());
            handle_produced_token(&mut slots[0], &None, &bundle, 121, 1, &mut 0, Some(&[]));
            assert!(slots[0].is_none());
            let snapshot = crate::obs::serving::snapshot(&[("m".into(), decode, true)]);
            let m = &snapshot.models[0];
            assert_eq!(
                (
                    m.completed,
                    m.generated_tokens,
                    m.running,
                    m.aborted,
                    m.e2e.count
                ),
                (1, 2, 0, 0, 1)
            );
            assert_eq!(source.serving.aborted.load(Ordering::Relaxed), 0);
        }

        #[test]
        fn a_source_failure_closes_the_pending_decode_without_a_second_error_or_abort() {
            let now = Instant::now();
            let source = Arc::new(Metrics::default());
            let decode = Arc::new(Metrics::default());
            let bundle = prefill_test_bundle("seq-abandoned-import");
            let (slot, mut rx) = prefill_test_slot();
            let mut slots = vec![slot];
            let outcome = Outcome::new(source.clone(), now);
            let (mut import, deliver) = KvImport::pending(now, outcome.clone());
            import.metrics = Some(decode.clone());
            slots[0].as_mut().unwrap().import = Some(Box::new(import));
            outcome.settle();
            Metrics::inc(&source.rejected);
            slots[0]
                .as_ref()
                .unwrap()
                .respond
                .try_send(StreamChunk::Err(crate::RuntimeError::Unavailable(
                    "source failed".into(),
                )))
                .unwrap();
            drop(deliver);
            let mut e = Engine::default();
            seq_seat_imports(&mut e, &mut slots, &None, &bundle, &[], &mut None);
            assert!(slots[0].is_none());
            assert_eq!(e.imports, 0);
            assert!(matches!(rx.try_recv().unwrap(), StreamChunk::Err(_)));
            assert!(rx.try_recv().is_err());
            drop(outcome);
            assert_eq!(source.rejected.load(Ordering::Relaxed), 1);
            assert_eq!(source.serving.aborted.load(Ordering::Relaxed), 0);
            assert_eq!(decode.serving.aborted.load(Ordering::Relaxed), 0);
            assert_eq!(decode.serving.running.load(Ordering::Relaxed), 0);
        }

        #[tokio::test]
        async fn preempting_an_admitted_pending_leg_counts_once_and_cancels_its_source() {
            let now = Instant::now();
            let source = Arc::new(Metrics::default());
            let decode = Arc::new(Metrics::default());
            let (slot, mut rx) = prefill_test_slot();
            let mut slots = vec![slot];
            let (mut import, mut deliver) =
                KvImport::pending(now, Outcome::new(source.clone(), now));
            import.metrics = Some(decode.clone());
            slots[0].as_mut().unwrap().import = Some(Box::new(import));
            preempt_slots(&mut slots, &None).await;
            assert!(slots[0].is_none());
            tokio::time::timeout(std::time::Duration::from_secs(1), deliver.closed())
                .await
                .unwrap();
            assert!(matches!(
                rx.try_recv().unwrap(),
                StreamChunk::Done {
                    reason: FinishReason::Preempted,
                    ..
                }
            ));
            assert!(rx.try_recv().is_err());
            assert_eq!(decode.serving.preempted.load(Ordering::Relaxed), 1);
            assert_eq!(source.serving.aborted.load(Ordering::Relaxed), 0);
            assert_eq!(decode.serving.aborted.load(Ordering::Relaxed), 0);
        }

        #[test]
        fn fatal_export_fault_reaches_tick_and_handoff() {
            let outcome = Outcome::new(Arc::default(), Instant::now());
            let (sink, mut image) = KvExport::new(outcome);
            let mut e = Engine {
                live: true,
                export_fault: true,
                ..Default::default()
            };
            let mut tick_fault = None;
            seq_release_slot(&mut e, 0, &mut [Some((sink, 3))], &mut tick_fault);
            assert!(tick_fault.unwrap().fatal);
            assert!(matches!(image.try_recv().unwrap(), Err(error) if error.is_fatal()));
            assert!(!e.live);
        }

        #[test]
        fn source_done_and_usage_are_closed_before_early_image_publication() {
            let now = Instant::now();
            let outcome = Outcome::new(Arc::default(), now);
            let (sink, image) = KvExport::new(outcome);
            let (mut prefill, prx) = prefill_test_slot();
            let s = prefill.as_mut().unwrap();
            s.gen.max_tokens = 1;
            s.cached_tokens = 2;
            s.raw_tokens = true;
            s.export = Some(sink.clone());
            handle_produced_token(
                &mut prefill,
                &None,
                &prefill_test_bundle("source-stream-closed"),
                120,
                1,
                &mut 0,
                Some(&[]),
            );
            assert!(prefill.is_none());
            let observed = Arc::new(std::sync::atomic::AtomicBool::new(false));
            let flag = observed.clone();
            let channels = parking_lot::Mutex::new((prx, image));
            let mut engine = Engine {
                live: true,
                on_export: Some(Arc::new(move || {
                    let mut channels = channels.lock();
                    assert!(matches!(
                        channels.0.try_recv().unwrap(),
                        StreamChunk::Token { id: 120, .. }
                    ));
                    assert!(
                        matches!(channels.0.try_recv().unwrap(), StreamChunk::Done { usage, .. } if usage.cached_tokens == 2)
                    );
                    assert!(matches!(
                        channels.0.try_recv(),
                        Err(tokio::sync::mpsc::error::TryRecvError::Disconnected)
                    ));
                    let image = channels.1.try_recv().unwrap().unwrap();
                    assert_eq!((image.rows, &*image.bytes), (3, &[42][..]));
                    flag.store(true, Ordering::Release);
                })),
                ..Default::default()
            };
            seq_release_slot(&mut engine, 0, &mut [Some((sink, 3))], &mut None);
            assert!(observed.load(Ordering::Acquire) && !engine.live);
        }

        /// A guided row's host draw stays inside its grammar however the model ranks the
        /// vocabulary, and the request ends on the engine's stop once the value is complete.
        #[cfg(feature = "hf-tokenizer")]
        #[test]
        fn guided_rows_sample_inside_their_grammar_and_stop_when_complete() {
            let bundle = prefill_test_bundle("seq-guided");
            let stop = 256u32;
            let mut pieces: Vec<Option<Vec<u8>>> = (0..=255u8).map(|b| Some(vec![b])).collect();
            pieces.push(None);
            let env = crate::text::guided::GrammarEnv::new(pieces, 257, Vec::new()).unwrap();
            let schema = serde_json::json!({"type": "object", "required": ["intent"],
                "additionalProperties": false,
                "properties": {"intent": {"enum": ["book", "cancel"]}}});
            // The model wants prose, then to stop: the grammar overrules both until it is done.
            let mut e = Engine {
                live: true,
                stop: Arc::new(vec![stop]),
                logits: vec![0.0; 257],
                host_sampling: true,
                ..Default::default()
            };
            for (b, l) in [
                (b'S', 9.0),
                (b'c', 3.0),
                (b'"', 2.0),
                (b'{', 1.0),
                (b'}', 1.0),
            ] {
                e.logits[b as usize] = l;
            }
            for ws in [b' ', b'\n', b'\t', b'\r'] {
                e.logits[ws as usize] = -5.0;
            }
            e.logits[stop as usize] = 8.0;
            for temperature in [0.0, 0.7] {
                let (mut slot, mut rx) = prefill_test_slot();
                let s = slot.as_mut().unwrap();
                s.gen.max_tokens = 64;
                s.gen.params.temperature = temperature;
                s.gen.params.guided = true;
                s.gen.guide = Some(Box::new(env.guide(schema.clone()).unwrap()));
                let mut text = String::new();
                for _ in 0..64 {
                    let token = seq_host_token(&e, 0, &mut slot, b'S' as u32);
                    handle_produced_token(
                        &mut slot,
                        &None,
                        &bundle,
                        token,
                        1,
                        &mut 0,
                        Some(&[stop]),
                    );
                    while let Ok(c) = rx.try_recv() {
                        if let StreamChunk::Token { text: t, .. } = c {
                            text.push_str(&t);
                        }
                    }
                    if slot.is_none() {
                        break;
                    }
                }
                assert!(slot.is_none(), "ended on the stop: {text:?}");
                let v: serde_json::Value = serde_json::from_str(&text).unwrap();
                crate::serve::tools::schema::validate(&schema, &v).unwrap();
                assert_eq!(v["intent"], "cancel", "the model's best allowed choice");
            }
        }

        #[test]
        fn handoff_preserves_prefill_logprobs_then_uses_decode_rows() {
            use crate::text::logprobs::{LogprobRequest, RowStats};

            let bundle = prefill_test_bundle("seq-pd-logprobs");
            let now = Instant::now();
            let outcome = Outcome::new(Arc::default(), now);
            let (sink, mut image) = KvExport::new(outcome.clone());
            let request = LogprobRequest {
                top: 20,
                raw_logits: false,
            };
            let mut e = Engine {
                live: true,
                logits: vec![0.0; 128],
                ..Default::default()
            };
            e.logits[120] = 3.0;
            let expected_first = RowStats::of(&e.logits, request).finish(e.logits[120]);
            let (mut prefill, mut prx) = prefill_test_slot();
            let s = prefill.as_mut().unwrap();
            s.gen.max_tokens = 1;
            s.gen.params.logprobs = Some(request);
            s.raw_tokens = true;
            s.export = Some(sink.clone());
            let token = seq_host_token(&e, 0, &mut prefill, 120);
            handle_produced_token(&mut prefill, &None, &bundle, token, 1, &mut 0, Some(&[]));
            seq_release_slot(&mut e, 0, &mut [Some((sink, 3))], &mut None);
            let StreamChunk::Token { id, logprobs, .. } = prx.try_recv().unwrap() else {
                panic!("prefill token missing");
            };
            assert_eq!(logprobs.as_deref(), Some(&expected_first));

            let (decode, mut drx) = prefill_test_slot();
            let mut slots = vec![decode];
            let s = slots[0].as_mut().unwrap();
            s.gen.max_tokens = 3;
            s.gen.params.logprobs = Some(request);
            s.raw_tokens = true;
            s.import = Some(Box::new(KvImport::ready(
                ReadyImport {
                    image: image.try_recv().unwrap().unwrap(),
                    token: id,
                    logprobs,

                    first: now,

                    cached_tokens: 0,
                },
                now,
                outcome,
            )));
            // The importing rank has no logits for token 1.
            e.logits.clear();
            seq_seat_imports(&mut e, &mut slots, &None, &bundle, &[], &mut None);
            let StreamChunk::Token { id, logprobs, .. } = drx.try_recv().unwrap() else {
                panic!("imported token missing");
            };
            assert_eq!(id, 120);
            assert_eq!(logprobs.as_deref(), Some(&expected_first));
            assert!(slots[0].as_ref().unwrap().lp.is_none());
            for id in [121, 122] {
                e.logits = vec![0.0; 128];
                e.logits[id as usize] = 5.0;
                let expected = RowStats::of(&e.logits, request).finish(e.logits[id as usize]);
                let token = seq_host_token(&e, 0, &mut slots[0], id);
                handle_produced_token(&mut slots[0], &None, &bundle, token, 1, &mut 0, Some(&[]));
                let StreamChunk::Token {
                    id: got, logprobs, ..
                } = drx.try_recv().unwrap()
                else {
                    panic!("decode token missing");
                };
                assert_eq!(got, id);
                assert_eq!(logprobs.as_deref(), Some(&expected));
                assert_ne!(logprobs.as_deref(), Some(&expected_first));
            }
            assert!(slots[0].is_none());
        }

        #[test]
        fn handoff_streams_the_prefill_token_and_counts_one_request() {
            let bundle = prefill_test_bundle("seq-pd");
            let (p, d) = (Arc::new(Metrics::default()), Arc::new(Metrics::default()));
            let now = Instant::now();
            let outcome = Outcome::new(p.clone(), now);
            let (sink, mut image) = KvExport::new(outcome.clone());
            let mut exports = vec![Some((sink.clone(), 3))];
            let (mut prefill, mut prx) = prefill_test_slot();
            let s = prefill.as_mut().unwrap();
            s.gen.max_tokens = 1;
            s.raw_tokens = true;
            s.export = Some(sink);
            s.telemetry = Some(RequestMetrics::leg(p.clone(), Leg::Prefill, now, now, 3, 1));
            let mut e = Engine {
                live: true,
                ..Default::default()
            };
            let mut tokens = 0;
            handle_produced_token(&mut prefill, &None, &bundle, 120, 1, &mut tokens, Some(&[]));
            assert!(prefill.is_none());
            seq_release_slot(&mut e, 0, &mut exports, &mut None);
            assert_eq!(e.exports, 1);
            assert!(!e.live);
            assert!(matches!(
                prx.try_recv().unwrap(),
                StreamChunk::Token { id: 120, .. }
            ));
            let image = image.try_recv().unwrap().unwrap();

            let (decode, mut drx) = prefill_test_slot();
            let mut slots = vec![decode];
            let s = slots[0].as_mut().unwrap();
            s.gen.max_tokens = 2;
            s.raw_tokens = true;
            outcome.settle();
            s.telemetry = Some(RequestMetrics::leg(
                d.clone(),
                Leg::Decode { first: now },
                now,
                now,
                3,
                2,
            ));
            s.import = Some(Box::new(KvImport::ready(
                ReadyImport {
                    image,
                    token: 120,
                    logprobs: None,

                    first: now,

                    cached_tokens: 2,
                },
                now,
                outcome,
            )));
            let mut fault = None;
            seq_seat_imports(&mut e, &mut slots, &None, &bundle, &[], &mut fault);
            let s = slots[0].as_ref().unwrap();
            assert_eq!((s.step, s.pf_pos, s.cached_tokens), (1, 3, 2));
            assert_eq!(s.out_ids, [120]);
            assert!(s.import.is_none());
            assert_eq!(e.seed, Some(120));
            assert!(fault.is_none());
            assert!(matches!(
                drx.try_recv().unwrap(),
                StreamChunk::Token { id: 120, .. }
            ));
            handle_produced_token(
                &mut slots[0],
                &None,
                &bundle,
                121,
                1,
                &mut tokens,
                Some(&[]),
            );
            assert!(slots[0].is_none());
            seq_release_slot(&mut e, 0, &mut exports, &mut None);
            assert_eq!(e.exports, 1);
            assert_eq!(tokens, 2);
            let snap =
                crate::obs::serving::snapshot(&[("m#0".into(), p, true), ("m#1".into(), d, true)]);
            let m = &snap.models[0];
            assert_eq!(
                (m.completed, m.running, m.ttft.count, m.e2e.count),
                (1, 0, 1, 1)
            );
        }

        #[test]
        fn incompatible_images_fail_without_seeding_and_cancelled_exports_are_skipped() {
            let bundle = prefill_test_bundle("seq-pd-refuse");
            for (key, rows) in [("wrong", 3), ("key", 2)] {
                let (slot, mut rx) = prefill_test_slot();
                let mut slots = vec![slot];
                let now = Instant::now();
                slots[0].as_mut().unwrap().import = Some(Box::new(KvImport::ready(
                    ReadyImport {
                        image: KvImage {
                            key: key.into(),
                            rows,
                            bytes: vec![42].into(),
                            handoff_started: now,
                        },
                        token: 120,
                        logprobs: None,

                        first: now,

                        cached_tokens: 0,
                    },
                    now,
                    Outcome::new(Arc::default(), now),
                )));
                let mut e = Engine::default();
                seq_seat_imports(&mut e, &mut slots, &None, &bundle, &[], &mut None);
                assert!(slots[0].is_none());
                assert!(e.seed.is_none());
                assert!(!e.live);
                assert!(matches!(rx.try_recv().unwrap(), StreamChunk::Err(_)));
            }
            let (sink, rx) = KvExport::new(Outcome::new(Arc::default(), Instant::now()));
            drop(rx);
            let mut e = Engine {
                live: true,
                ..Default::default()
            };
            seq_release_slot(&mut e, 0, &mut [Some((sink, 3))], &mut None);
            assert_eq!(e.exports, 0);
            assert!(!e.live);
        }
    }

    /// Thinking control on committed ids: a spent budget commits the forced end in place of the
    /// sampled tokens, and the reply cap ends the request as `ReplyCap` with the controller's report.
    #[test]
    fn thinking_control_forces_the_end_and_caps_the_reply() {
        use crate::serve::think::{ThinkCtl, ThinkLimits, ThinkMarkers, ThinkReport};
        let bundle = prefill_test_bundle("think");
        let (mut slot, mut rx) = prefill_test_slot();
        let s = slot.as_mut().unwrap();
        s.gen.max_tokens = 64;
        s.gen.think = Some(Box::new(ThinkCtl::new(
            Arc::new(ThinkMarkers {
                open: u32::from(b'{'),
                close: u32::from(b'}'),
                channel_label: None,
                newline: vec![u32::from(b'\n')],
            }),
            ThinkLimits {
                budget: Some(3),
                reply_cap: Some(2),
                forced_end: [b'O', b'K', b'}'].map(u32::from).into(),
                grace: 0,
                stop_blank_line: false,
                live: None,
                bias: Default::default(),
                spec_forced: false,
            },
            true,
        )));
        let mut tokens = 0;
        for b in *b"abcdefXYZ" {
            handle_produced_token(
                &mut slot,
                &None,
                &bundle,
                u32::from(b),
                1,
                &mut tokens,
                Some(&[]),
            );
            if slot.is_none() {
                break;
            }
        }
        assert!(slot.is_none(), "the reply cap ended the request");
        let (mut text, mut done) = (String::new(), None);
        while let Ok(chunk) = rx.try_recv() {
            match chunk {
                StreamChunk::Token { text: t, .. } => text.push_str(&t),
                StreamChunk::Done { reason, usage, .. } => done = Some((reason, usage)),
                StreamChunk::Err(e) => panic!("{e}"),
            }
        }
        assert_eq!(text, "abcOK}XY");
        let (reason, usage) = done.unwrap();
        assert!(matches!(reason, FinishReason::ReplyCap));
        assert_eq!(usage.completion_tokens, 8);
        assert_eq!(
            usage.think,
            Some(ThinkReport {
                blocks: 1,
                forced: 1,
                grace_tokens: 0,
                guard_moved: false
            })
        );
    }

    #[test]
    fn a_channel_switch_ends_the_budget_and_starts_the_reply_cap() {
        use crate::serve::think::{ThinkCtl, ThinkLimits, ThinkMarkers};
        let bundle = prefill_test_bundle("think-channel");
        let (mut slot, mut rx) = prefill_test_slot();
        let s = slot.as_mut().unwrap();
        s.gen.max_tokens = 64;
        s.gen.think = Some(Box::new(ThinkCtl::new(
            Arc::new(ThinkMarkers {
                open: u32::from(b'{'),
                close: u32::from(b'}'),
                channel_label: Some("thought".into()),
                newline: vec![u32::from(b'\n')],
            }),
            ThinkLimits {
                budget: Some(2),
                reply_cap: Some(2),
                forced_end: [b'X', b'}'].map(u32::from).into(),
                ..Default::default()
            },
            true,
        )));
        let mut tokens = 0;
        for &b in b"a{response\nHiMore" {
            handle_produced_token(
                &mut slot,
                &None,
                &bundle,
                u32::from(b),
                1,
                &mut tokens,
                Some(&[]),
            );
            if slot.is_none() {
                break;
            }
        }
        assert!(slot.is_none());
        let mut text = String::new();
        let mut done = false;
        while let Ok(chunk) = rx.try_recv() {
            match chunk {
                StreamChunk::Token { text: t, .. } => text.push_str(&t),
                StreamChunk::Done { reason, usage, .. } => {
                    assert!(matches!(reason, FinishReason::ReplyCap));
                    assert_eq!(usage.think.unwrap().forced, 0);
                    done = true;
                }
                StreamChunk::Err(e) => panic!("{e}"),
            }
        }
        assert_eq!(text, "a{response\nHi");
        assert!(done);
    }

    /// Steering lands in the slot's `logit_bias` for the next sample, over the request's own.
    #[test]
    fn steering_sets_the_next_samples_logit_bias() {
        use crate::serve::think::{ThinkBias, ThinkCtl, ThinkLimits, ThinkMarkers};
        let bundle = prefill_test_bundle("think-steer");
        let (mut slot, _rx) = prefill_test_slot();
        let s = slot.as_mut().unwrap();
        s.gen.max_tokens = 64;
        s.gen.params.logit_bias = vec![(42, 1.0)];
        s.gen.think = Some(Box::new(ThinkCtl::new(
            Arc::new(ThinkMarkers {
                open: u32::from(b'{'),
                close: u32::from(b'}'),
                channel_label: None,
                newline: vec![u32::from(b'\n')],
            }),
            ThinkLimits {
                forced_end: [u32::from(b'}')].into(),
                bias: ThinkBias {
                    base: vec![(42, 1.0)],
                    ban_reopen: true,
                    ..Default::default()
                },
                ..Default::default()
            },
            true,
        )));
        let mut tokens = 0;
        for b in *b"a}" {
            handle_produced_token(
                &mut slot,
                &None,
                &bundle,
                u32::from(b),
                1,
                &mut tokens,
                Some(&[]),
            );
        }
        let bias = &slot.as_ref().unwrap().gen.params.logit_bias;
        assert_eq!(bias, &[(42, 1.0), (u32::from(b'{'), -100.0)]);
        assert!(slot.as_ref().unwrap().gen.params.needs_host_logits());
    }

    /// `reply_stop_blank_line`: a blank line after reply text ends the request there, as a stop.
    #[test]
    fn a_blank_line_in_the_reply_stops_the_request() {
        use crate::serve::think::{ThinkCtl, ThinkLimits, ThinkMarkers};
        let bundle = prefill_test_bundle("think-blank");
        let (mut slot, mut rx) = prefill_test_slot();
        let s = slot.as_mut().unwrap();
        s.gen.max_tokens = 64;
        s.gen.think = Some(Box::new(ThinkCtl::new(
            Arc::new(ThinkMarkers {
                open: u32::from(b'{'),
                close: u32::from(b'}'),
                channel_label: None,
                newline: vec![u32::from(b'\n')],
            }),
            ThinkLimits {
                forced_end: [u32::from(b'}')].into(),
                stop_blank_line: true,
                ..Default::default()
            },
            true,
        )));
        let mut tokens = 0;
        for b in *b"a\n\nb}Hi.\n\nMore" {
            handle_produced_token(
                &mut slot,
                &None,
                &bundle,
                u32::from(b),
                1,
                &mut tokens,
                Some(&[]),
            );
            if slot.is_none() {
                break;
            }
        }
        assert!(slot.is_none());
        let (mut text, mut reason) = (String::new(), None);
        while let Ok(chunk) = rx.try_recv() {
            match chunk {
                StreamChunk::Token { text: t, .. } => text.push_str(&t),
                StreamChunk::Done { reason: r, .. } => reason = Some(r),
                StreamChunk::Err(e) => panic!("{e}"),
            }
        }
        assert_eq!(text, "a\n\nb}Hi.\n");
        assert!(matches!(reason, Some(FinishReason::Stop)));
    }

    fn prefill_test_slot() -> (Option<Slot>, crate::serve::stream::ChunkReceiver) {
        let (respond, rx) = crate::serve::stream::channel();
        (
            Some(Slot {
                output_cap: 0,
                session_end: false,
                displaces: false,
                telemetry: None,
                prompt_ids: vec![1, 2, 3],
                out_ids: Vec::new(),
                dev_pen_counted: usize::MAX,
                gen: GenParams::default(),
                respond: respond.into(),
                prefix_offset: 0,
                read_offset: 0,
                executed: 0,
                step: 0,
                pf_pos: 2,
                cached_tokens: 0,
                slot_prefix_keys: None,
                kv: None,
                arrived: Instant::now(),
                stop_tail: String::new(),
                stop_pending: String::new(),
                class: JobClass::Normal,
                raw_tokens: false,
                turn: None,
                turn_key: None,
                speech: None,
                first_out: false,
                first_handoff: 0,
                mm: None,
                export: None,
                import: None,
                cfg: None,
                held: Vec::new(),
                held_finish: None,
                parked_at: None,
                session: None,
                resume: 0,
                lp: None,
                frame: None,
                prefix: None,
            }),
            rx,
        )
    }

    fn prefix_test_speech() -> SpeechJob {
        SpeechJob {
            slot_prefix_reuse: true,
            frame_codes: vec![10, 11, 20, 21, 30, 31],
            frame_codes_per_row: 2,
            depth: Some(DepthJob {
                seed: 1,
                temperature: 1.0,
                top_p: 1.0,
                top_k: 1,
                ras_temperature: 1.0,
                ras_top_p: 1.0,
                repetition_penalty: 1.0,
                cfg_scale: None,
                semantic_base: 0,
                stop_class: 2048,
                stop_token: 2048,
                maya2: None,
            }),
            ..Default::default()
        }
    }

    #[test]
    fn speech_prefix_keys_cover_tokens_frames_and_speaker_overlays() {
        let (mut slot, _rx) = prefill_test_slot();
        let s = slot.as_mut().unwrap();
        s.speech = Some(Box::new(prefix_test_speech()));
        let a = speech_prefix_keys(s).unwrap();
        s.speech.as_mut().unwrap().frame_codes[3] += 1;
        let b = speech_prefix_keys(s).unwrap();
        assert_eq!(a[0], b[0]);
        assert_ne!(a[1], b[1]);
        s.prompt_ids[0] += 1;
        let c = speech_prefix_keys(s).unwrap();
        assert_ne!(b[0], c[0]);
        assert_eq!(b[1..], c[1..]);
        let sp = s.speech.as_mut().unwrap();
        sp.overlay_pos = vec![1];
        sp.overlay = vec![0.5, 0.75];
        let d = speech_prefix_keys(s).unwrap();
        assert_eq!(c[0], d[0]);
        assert_ne!(c[1], d[1]);
        s.speech.as_mut().unwrap().overlay[1] += 1.0;
        assert_ne!(d[1], speech_prefix_keys(s).unwrap()[1]);
    }

    #[test]
    fn speech_prefix_reuse_rejects_unfinalized_or_unkeyed_inputs() {
        let (mut slot, _rx) = prefill_test_slot();
        let s = slot.as_mut().unwrap();
        s.speech = Some(Box::new(prefix_test_speech()));
        s.speech.as_mut().unwrap().slot_prefix_reuse = false;
        assert!(speech_prefix_keys(s).is_none());
        s.speech.as_mut().unwrap().slot_prefix_reuse = true;
        s.speech.as_mut().unwrap().encode = Some(Box::new(|_, _| Ok(())));
        assert!(speech_prefix_keys(s).is_none());
        s.speech.as_mut().unwrap().encode = None;
        s.speech.as_mut().unwrap().frame_codes.pop();
        assert!(speech_prefix_keys(s).is_none());
        s.speech.as_mut().unwrap().frame_codes.clear();
        assert!(
            speech_prefix_keys(s).is_some(),
            "plain token prompts are keyed too"
        );
        s.speech.as_mut().unwrap().overlay_pos = vec![1];
        assert!(speech_prefix_keys(s).is_none());
        s.speech.as_mut().unwrap().overlay = vec![0.5];
        assert!(speech_prefix_keys(s).is_some());
        s.speech.as_mut().unwrap().overlay_pos = vec![3];
        assert!(speech_prefix_keys(s).is_none());
    }

    #[test]
    fn slot_prefix_fault_epoch_cancels_a_prepared_resume() {
        let (mut slot, _rx) = prefill_test_slot();
        let s = slot.as_mut().unwrap();
        s.resume = 2;
        s.slot_prefix_keys = Some((7, vec![1, 2, 3]));
        reconcile_slot_prefix(s, 7);
        assert_eq!(s.resume, 2);
        reconcile_slot_prefix(s, 8);
        assert_eq!(s.resume, 0);
        assert!(s.slot_prefix_keys.is_none());
        s.resume = 2;
        reconcile_slot_prefix(s, 9);
        assert_eq!(s.resume, 2, "session retention has separate provenance");
    }

    #[test]
    fn depth_packing_requires_the_terminal_decode_embedding_to_match_prefill() {
        let (mut slot, _rx) = prefill_test_slot();
        let s = slot.as_mut().unwrap();
        s.speech = Some(Box::new(prefix_test_speech()));
        assert!(depth_prompt_can_pack(s));
        s.speech.as_mut().unwrap().overlay_pos = vec![2];
        assert!(
            !depth_prompt_can_pack(s),
            "terminal speaker anchor must be prefilled"
        );
        s.speech.as_mut().unwrap().overlay_pos = vec![1];
        assert!(
            depth_prompt_can_pack(s),
            "earlier overlays are staged by packed prefill"
        );
        s.speech.as_mut().unwrap().encode = Some(Box::new(|_, _| Ok(())));
        assert!(
            !depth_prompt_can_pack(s),
            "pending encoders may create terminal overlays"
        );
        s.speech.as_mut().unwrap().encode = None;
        s.speech.as_mut().unwrap().depth = None;
        assert!(!depth_prompt_can_pack(s));
    }

    #[test]
    fn depth_pack_opt_out_keeps_warm_and_simultaneous_prompts_serial() {
        let (mut a, _ra) = prefill_test_slot();
        let (mut b, _rb) = prefill_test_slot();
        for s in [&mut a, &mut b].into_iter().flatten() {
            s.pf_pos = 0;
            s.speech = Some(Box::new(prefix_test_speech()));
        }
        // Two simultaneous prompts, one resuming a reused prefix: the packed route's best case.
        a.as_mut().unwrap().resume = 2;
        let mut slots = vec![a, b];
        assert!(depth_route_packs(true, true, &slots, 2, |_| false));
        assert!(!depth_route_packs(false, true, &slots, 2, |_| false));
        assert!(!depth_route_packs(true, false, &slots, 2, |_| false));
        // Serial prefill then advances each prompt to completion without a route change.
        for done in 1..=2 {
            slots[0].as_mut().unwrap().pf_pos = done;
            assert!(!depth_route_packs(false, true, &slots, 2, |_| false));
        }
        slots[0].as_mut().unwrap().step = 1;
        slots[1].as_mut().unwrap().step = 1;
        assert!(!depth_route_packs(false, true, &slots, 2, |_| false));
    }

    #[test]
    fn depth_packing_admits_a_warm_single_prompt_without_waiting_for_a_peer() {
        let (mut a, _ra) = prefill_test_slot();
        let (mut b, _rb) = prefill_test_slot();
        for s in [&mut a, &mut b].into_iter().flatten() {
            s.pf_pos = 0;
            s.speech = Some(Box::new(prefix_test_speech()));
        }
        let mut slots = vec![a, None];
        assert!(
            !depth_prompts_pack(&slots, 2, |_| false),
            "a cold single prompt stays serial"
        );
        let (mut live, _rl) = prefill_test_slot();
        live.as_mut().unwrap().step = 1;
        slots[1] = live;
        assert!(
            depth_prompts_pack(&slots, 2, |_| false),
            "a single prompt beside a decoding row packs"
        );
        slots[1] = None;
        slots[0].as_mut().unwrap().resume = 2;
        assert!(depth_prompts_pack(&slots, 2, |_| false));
        slots[0].as_mut().unwrap().resume = 1;
        assert!(!depth_prompts_pack(&slots, 2, |_| false));
        slots[1] = b;
        assert!(depth_prompts_pack(&slots, 2, |_| false));
        slots[0].as_mut().unwrap().pf_pos = 1;
        assert!(
            !depth_prompts_pack(&slots, 2, |_| false),
            "serial work cannot change routes mid-prompt"
        );
        assert!(depth_prompts_pack(&slots, 2, |i| i == 0));
        slots[1]
            .as_mut()
            .unwrap()
            .speech
            .as_mut()
            .unwrap()
            .overlay_pos = vec![2];
        assert!(!depth_prompts_pack(&slots, 2, |_| true));
    }

    #[test]
    fn cached_speech_tails_join_native_decode_without_prefilling_cold_peers() {
        let (mut a, _ra) = prefill_test_slot();
        let (mut b, _rb) = prefill_test_slot();
        for s in [&mut a, &mut b].into_iter().flatten() {
            s.pf_pos = 0;
            s.resume = s.prompt_ids.len() - 1;
            s.speech = Some(Box::new(prefix_test_speech()));
        }
        let mut slots = vec![a, None];
        assert!(depth_cached_tails(&slots, 2, |_| false, |_| true));
        assert!(!depth_cached_tails(&slots, 0, |_| false, |_| true));
        slots[1] = b;
        assert!(depth_cached_tails(&slots, 2, |_| false, |_| true));
        slots[1].as_mut().unwrap().resume = 0;
        assert!(!depth_cached_tails(&slots, 2, |_| false, |_| true));
        slots[1].as_mut().unwrap().pf_pos = 2;
        assert!(!depth_cached_tails(&slots, 2, |_| false, |_| true));
        assert!(depth_cached_tails(&slots, 2, |i| i == 1, |_| true));
        slots[1].as_mut().unwrap().pf_pos = 0;
        slots[1].as_mut().unwrap().step = 1;
        assert!(depth_cached_tails(&slots, 2, |_| false, |_| true));
        slots[0].as_mut().unwrap().step = 1;
        assert!(!depth_cached_tails(&slots, 2, |_| false, |_| true));
    }

    #[test]
    fn cached_speech_tails_keep_embedding_and_prefix_safety_guards() {
        let (mut slot, rx) = prefill_test_slot();
        let s = slot.as_mut().unwrap();
        s.pf_pos = 0;
        s.resume = s.prompt_ids.len() - 1;
        s.speech = Some(Box::new(prefix_test_speech()));
        let mut slots = vec![slot];
        assert!(!depth_cached_tails(&slots, 1, |_| false, |_| false));
        assert!(depth_cached_tails(&slots, 1, |_| false, |_| true));
        assert!(
            !depth_cached_tails(&slots, 1, |_| true, |_| true),
            "admitted cache misses must prefill their actual frontier"
        );
        slots[0].as_mut().unwrap().resume = usize::MAX;
        assert!(!depth_cached_tails(&slots, 1, |_| false, |_| true));
        let s = slots[0].as_mut().unwrap();
        s.resume = s.prompt_ids.len() - 1;
        s.speech.as_mut().unwrap().overlay_pos = vec![2];
        assert!(!depth_cached_tails(&slots, 1, |_| false, |_| true));
        slots[0]
            .as_mut()
            .unwrap()
            .speech
            .as_mut()
            .unwrap()
            .overlay_pos
            .clear();
        drop(rx);
        assert!(!depth_cached_tails(&slots, 1, |_| false, |_| true));
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "GPU correctness; SPEECH_BATCH_TEST_ASSETS, PLOW_VMM_PREFIX=1, RUST_MIN_STACK=67108864; run through gpuq"]
    fn cached_speech_tail_uses_native_decode_at_serving_widths() {
        use crate::asset::devblob::DevBlob;
        use crate::device::cuda::CudaBackend;
        use crate::exec::gpu::{GpuEngine, PfBatchReq};
        use plow_asset::fish_depth::Manifest;

        let assets = std::path::PathBuf::from(std::env::var("SPEECH_BATCH_TEST_ASSETS").unwrap());
        let raw = std::fs::read(assets.join("model.pkt")).unwrap();
        let blob = DevBlob::parse(&raw).unwrap();
        let m: Manifest = serde_json::from_slice(
            blob.reserved_metadata(&raw, plow_asset::fish_depth::SECTION)
                .unwrap()
                .unwrap(),
        )
        .unwrap();
        let contract = m.packed.as_ref().unwrap();
        let mut e = GpuEngine::load(
            Arc::new(CudaBackend::new(0).unwrap()),
            &assets,
            &assets.join("checkpoint"),
        )
        .unwrap();
        assert!(e.pf_compact() && e.slot_prefix_reuse_supported());
        let live = crate::config::RuntimeConfig::get().nv.vmm_live;
        assert_eq!(!e.slot_resume_supported(), live);
        let k = m.codebooks as usize;
        for n in [1, 8, 32] {
            let warm = if live { 1 } else { n };
            let mut slots = Vec::new();
            let mut receivers = Vec::new();
            for i in 0..n {
                let (mut slot, rx) = prefill_test_slot();
                let s = slot.as_mut().unwrap();
                s.prompt_ids = (0..14 + i % 3)
                    .map(|p| (31 + (i * 17 + p * 7919) as u32) % contract.input_vocab)
                    .collect();
                *s.prompt_ids.last_mut().unwrap() = m.semantic_base;
                assert!(e.depth_prompt_tail_can_decode(m.semantic_base));
                s.pf_pos = 0;
                s.gen.max_tokens = 2;
                let mut speech = prefix_test_speech();
                speech.frame_codes_per_row = k;
                speech.frame_codes = (0..s.prompt_ids.len() * k)
                    .map(|c| (i + c) as u32 % 16)
                    .collect();
                s.speech = Some(Box::new(speech));
                assert_eq!(
                    e.admit_packed_slot(i, &s.prompt_ids, s.prompt_ids.len() + 2)
                        .unwrap(),
                    Some(0)
                );
                slots.push(slot);
                receivers.push(rx);
            }
            let pack: Vec<_> = (0..n)
                .rev()
                .map(|i| (i, 0, slots[i].as_ref().unwrap().prompt_ids.len() - 1))
                .collect();
            if e.tensor_bytes("in.encoder_overlay_index").is_some() {
                gpu_speech_pack_inputs(&mut e, &slots, &pack).unwrap();
            }
            gpu_speech_pack_codes(&mut e, &slots, &pack).unwrap();
            let reqs: Vec<_> = pack
                .iter()
                .map(|&(slot, c0, len)| PfBatchReq {
                    slot,
                    prompt: &slots[slot].as_ref().unwrap().prompt_ids,
                    c0,
                    len,
                })
                .collect();
            e.prefill_batched(&reqs).unwrap();
            for s in slots.iter_mut().flatten() {
                s.pf_pos = s.prompt_ids.len() - 1;
            }
            e.fish_seed_slots(&depth_seed_rows(&slots, n, |i| e.packed_slot_ready(i)))
                .unwrap();
            let feeds: Vec<_> = (0..n)
                .rev()
                .map(|i| (i, *slots[i].as_ref().unwrap().prompt_ids.last().unwrap()))
                .collect();
            let mut tokens = Vec::new();
            e.step_slots(&feeds, &mut tokens).unwrap();
            let mut reference = vec![Vec::new(); n];
            for (i, row) in reference.iter_mut().enumerate() {
                e.logits_row(i, row).unwrap();
                let s = slots[i].as_mut().unwrap();
                if i >= warm {
                    e.rewind_slot(i, s.prompt_ids.len() - 1).unwrap();
                    s.step = 1;
                    continue;
                }
                let keys = speech_prefix_keys(s).unwrap();
                e.keep_slot_prefix(i, e.slot_prefix_epoch(), keys.clone());
                e.retire_slot(i, false);
                s.pf_pos = 0;
                s.resume = e.reuse_slot_prefix(i, &keys);
                assert_eq!(s.resume, s.prompt_ids.len() - 1, "c{n} slot{i}");
                s.slot_prefix_keys = Some((e.slot_prefix_epoch(), keys));
            }
            assert!(gpu_depth_packs(&e, &slots, n));
            let compact = e.pf_compact()
                && !depth_cached_tails(
                    &slots,
                    n,
                    |i| e.packed_slot_ready(i),
                    |token| e.depth_prompt_tail_can_decode(token),
                );
            assert!(
                !compact,
                "a cached compatible tail must stay on native decode"
            );
            let mut completed = Vec::new();
            let mut pending_feeds: Vec<_> =
                feeds.iter().copied().filter(|&(i, _)| i >= warm).collect();
            let cold = pending_feeds.is_empty();
            let live_feeds = pending_feeds.clone();
            let mut unified = Vec::new();
            let mut sampled = false;
            assert!(gpu_prefill_batched_pass(
                &mut e,
                &mut slots,
                n,
                &None,
                cold,
                compact,
                false,
                &mut completed,
                &mut pending_feeds,
                &mut unified,
                &mut sampled,
                &mut crate::sched::ride::RideCost::default(),
                std::time::Duration::ZERO,
                0,
                &mut Vec::new(),
                &crate::obs::Metrics::default(),
            )
            .is_none());
            assert!(completed.is_empty() && unified.is_empty());
            assert_eq!(pending_feeds, live_feeds);
            let seeds = depth_seed_rows(&slots, n, |i| e.packed_slot_ready(i));
            assert_eq!(seeds.len(), warm);
            e.fish_seed_slots(&seeds).unwrap();
            e.step_slots(&feeds, &mut tokens).unwrap();
            for (i, expected) in reference.iter().enumerate() {
                let mut actual = Vec::new();
                e.logits_row(i, &mut actual).unwrap();
                assert_eq!(
                    actual, *expected,
                    "c{n} slot{i} cached native logits differ"
                );
                e.retire_slot(i, false);
            }
            eprintln!("c{n}: {warm} cached tails join {} live rows without prefill; native full logits exact", n - warm);
        }
    }

    #[test]
    fn depth_packing_host_controller_requires_the_packet_capability() {
        let controller = crate::tts::maya2::Controller::parse(
            r#"{"cb0":{"temperature":0.9,"top_k":64,"top_p":1.0,"presence_penalty":0.8,
            "penalty_window":12,"stop_p":0.35,"stop_hazard":0.6,"min_frames_floor":4},
            "guard":{"dur_k":2.2,"dur_margin_s":1.2,"stall":32,"period_win":64,"period_thr":0.7,
            "pmin":2,"pmax":16,"start":32,"every":2,"boost":4.0,"backstop":24,"hist":96,"hard_cap":1500},
            "frame_s":0.08,"chunk_s":20.0,"gap_s":0.15,"frames_prior":{},"duration_prior":{}}"#,
        ).unwrap();
        let (mut slot, _rx) = prefill_test_slot();
        let s = slot.as_mut().unwrap();
        let mut sp = prefix_test_speech();
        sp.depth.as_mut().unwrap().maya2 =
            Some(controller.plan("Hello.", "en", None, controller.cb0, 1));
        sp.slot_prefix_reuse = false;
        s.speech = Some(Box::new(sp));
        assert!(!depth_prompt_can_pack(s));
        s.speech.as_mut().unwrap().slot_prefix_reuse = true;
        assert!(depth_prompt_can_pack(s));
        s.speech.as_mut().unwrap().overlay_pos = vec![2];
        assert!(!depth_prompt_can_pack(s));
    }

    #[test]
    fn depth_seed_rows_include_only_live_completed_prompt_tails_in_slot_order() {
        let mut slots = Vec::new();
        let mut receivers = Vec::new();
        for _ in 0..6 {
            let (mut slot, rx) = prefill_test_slot();
            slot.as_mut().unwrap().speech = Some(Box::new(prefix_test_speech()));
            slots.push(slot);
            receivers.push(rx);
        }
        slots[0].as_mut().unwrap().pf_pos = 1;
        slots[2].as_mut().unwrap().step = 1;
        receivers[3].close();
        slots[4]
            .as_mut()
            .unwrap()
            .speech
            .as_mut()
            .unwrap()
            .frame_codes
            .clear();
        let rows = depth_seed_rows(&slots, 6, |i| i != 5);
        assert_eq!(rows.as_slice(), [(1, &[30, 31][..]), (4, &[][..])]);
        assert!(depth_seed_rows(&slots, 1, |_| true).is_empty());
        assert!(depth_seed_rows(&slots, 6, |_| false).is_empty());
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn tick_due_takes_turn_deadlines_and_keeps_classes_without_turns() {
        use crate::serve::cosched::{Due, Urgency};
        let model = crate::sched::cost::id("mux-test-tick-due");
        let waiting = std::collections::VecDeque::new();
        let (mut prompt, _rx) = prefill_test_slot();
        let (mut fin, _rx2) = prefill_test_slot();
        let now = Instant::now();
        let arrived = prompt.as_ref().unwrap().arrived;
        fin.as_mut().unwrap().class = JobClass::Final;
        // No turns: the class mapping, anchored at the oldest job of the winning class.
        let slots = vec![prompt.take(), None];
        assert_eq!(
            tick_due(&slots, &waiting, model, now).deadline,
            Due::from_urgency(Urgency::Deadline, arrived).deadline
        );
        let mut slots = slots;
        slots[1] = fin;
        assert_eq!(
            tick_due(&slots, &waiting, model, now).deadline,
            Due::from_urgency(Urgency::Final, slots[1].as_ref().unwrap().arrived).deadline
        );
        // A prompt whose turn ended speech 1.4 s ago is tighter than a fresh ASR final.
        let speech_end = now
            .checked_sub(std::time::Duration::from_millis(1400))
            .unwrap();
        slots[0].as_mut().unwrap().turn = Some(crate::serve::turns::TurnTimes {
            speech_end: Some(speech_end),
            budget: std::time::Duration::from_millis(1500),
            ..Default::default()
        });
        let d = tick_due(&slots, &waiting, model, now);
        assert!(d.deadline <= speech_end + std::time::Duration::from_millis(1500));
        assert!(d.slack(now) < Due::from_urgency(Urgency::Final, now).slack(now));
        // The same turn with time to spare yields to the final.
        slots[0].as_mut().unwrap().turn.as_mut().unwrap().speech_end = Some(now);
        let d = tick_due(&slots, &waiting, model, now);
        assert_eq!(
            d.deadline,
            Due::from_urgency(Urgency::Final, slots[1].as_ref().unwrap().arrived).deadline
        );
    }

    #[test]
    fn a_live_slot_sees_its_turns_first_audio() {
        use crate::serve::turns::{table, Kind, Stage};
        let now = Instant::now();
        let session: Arc<str> = "mux-test-refresh-turn".into();
        let key = table()
            .join(&session, None, Kind::Llm, now, None, None, None)
            .key;
        let (mut slot, _rx) = prefill_test_slot();
        let s = slot.as_mut().unwrap();
        s.turn = table().times(&key);
        s.turn_key = Some(key.clone());
        let mut slots = vec![slot];
        refresh_turns(&mut slots);
        assert!(slots[0]
            .as_ref()
            .unwrap()
            .turn
            .unwrap()
            .tts_first_audio
            .is_none());
        table().stamp(&key, Stage::TtsFirst, now);
        refresh_turns(&mut slots);
        assert_eq!(
            slots[0].as_ref().unwrap().turn.unwrap().tts_first_audio,
            Some(now)
        );
    }

    /// A stateful-codec stream hands its downstream step the device at each frame count that
    /// step waits for until audio is heard; a plain one once, at its first tokens.
    #[test]
    fn first_audio_hands_off_at_each_step_until_heard() {
        let fa = Arc::new(FirstAudio::new(2));
        let job = SpeechJob {
            first_tokens: 2,
            first_audio: Some(fa.clone()),
            ..Default::default()
        };
        let (mut out, mut last) = (true, 0);
        let mut due = |n| first_handoff(Some(&job), n, &mut out, &mut last);
        assert!(!due(1));
        assert!(due(2));
        assert!(!due(2), "one handoff per boundary");
        assert!(!due(3), "a growing count at the same boundary");
        fa.set_next(4);
        assert!(!due(3));
        assert!(due(4));
        fa.hear();
        fa.set_next(5);
        assert!(!due(5));
        assert!(!out);
        let plain = SpeechJob {
            first_tokens: 2,
            ..Default::default()
        };
        let (mut out, mut last) = (true, 0);
        assert!(!first_handoff(Some(&plain), 1, &mut out, &mut last));
        assert!(out);
        assert!(first_handoff(Some(&plain), 2, &mut out, &mut last));
        assert!(!out);
    }

    /// A turn's speech stream is its first audio only until the tokens that audio renders from;
    /// after them its ticks are stream decode, behind the first render.
    #[test]
    fn a_speech_stream_is_first_audio_until_its_first_tokens() {
        use crate::serve::cosched::Band;
        let (model, now) = (
            crate::sched::cost::id("mux-test-first-tokens"),
            Instant::now(),
        );
        let t = crate::serve::turns::TurnTimes {
            speech_end: Some(now),
            ..Default::default()
        };
        let e = crate::serve::deadlines::Ests::default();
        let zero = std::time::Duration::ZERO;
        let band = |first: Option<usize>, step| {
            turn_job_due(
                model,
                JobClass::Critical,
                first,
                step,
                zero,
                zero,
                now,
                &t,
                &e,
                now,
            )
            .band
        };
        assert_eq!(band(Some(20), 19), Band::First);
        assert_eq!(band(Some(20), 20), Band::Stream);
        assert_eq!(band(None, 0), Band::First, "an LLM prompt");
        assert_eq!(band(None, 1), Band::Stream, "LLM decode");
        let asr = turn_job_due(
            model,
            JobClass::Final,
            Some(CRITICAL_TOKENS),
            3,
            zero,
            zero,
            now,
            &t,
            &e,
            now,
        );
        assert_eq!(asr.band, Band::Final, "an ASR final, every step");
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn device_argmax_requires_unmodified_greedy_logits() {
        let mut params = crate::text::sample::SamplingParams::default();
        assert!(!gpu_argmax_eligible(&params));
        params.temperature = 0.0;
        assert!(gpu_argmax_eligible(&params));
        params.temperature = 1.0;
        params.top_k = 1;
        assert!(gpu_argmax_eligible(&params));
        params.repetition_penalty = 1.1;
        assert!(!gpu_argmax_eligible(&params));
        params.repetition_penalty = 1.0;
        params.logit_bias.push((1, 10.0));
        assert!(!gpu_argmax_eligible(&params));
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn gpu_cold_prefill_yields_after_first_token_without_advancing_twice() {
        let bundle = prefill_test_bundle("ready");
        let (mut slot, mut rx) = prefill_test_slot();
        let feeds: Vec<(usize, u32)> = Vec::new();
        let mut tokens = 0;
        assert!(!gpu_prefill_should_yield(false, false, slot.as_ref()));
        assert!(gpu_prefill_should_yield(true, false, slot.as_ref()));

        slot.as_mut().unwrap().pf_pos = 3;
        assert!(!handle_produced_token(
            &mut slot,
            &None,
            &bundle,
            65,
            1,
            &mut tokens,
            Some(&[])
        ));
        assert!(gpu_prefill_should_yield(
            !feeds.is_empty(),
            false,
            slot.as_ref()
        ));
        assert!(!gpu_prefill_should_yield(
            !feeds.is_empty(),
            true,
            slot.as_ref()
        ));
        assert!(feeds.is_empty(), "new decoder waits for the next tick");
        let ready = slot.as_ref().unwrap();
        assert_eq!((ready.step, ready.executed, tokens), (1, 1, 1));
        assert_eq!(ready.out_ids, [65]);
        assert!(matches!(
            rx.try_recv().unwrap(),
            StreamChunk::Token { id: 65, .. }
        ));
        assert!(matches!(
            rx.try_recv(),
            Err(mpsc::error::TryRecvError::Empty)
        ));

        rx.close();
        assert!(!gpu_prefill_should_yield(false, false, slot.as_ref()));
    }

    /// Bytes held back as a possible stop-string prefix are released when the request ends on
    /// its budget or on a stop token instead of being dropped.
    #[cfg(feature = "cuda")]
    #[test]
    fn held_stop_prefix_is_released_at_finish() {
        let bundle = prefill_test_bundle("stop-held");
        // "STOP" never completes: "ST" is held, then the budget (2) or the stop token (0) ends it.
        for (ids, max_tokens) in [
            (&[b'S' as u32, b'T' as u32][..], 2),
            (&[b'S' as u32, b'T' as u32, 0][..], 8),
        ] {
            let (mut slot, mut rx) = prefill_test_slot();
            let s = slot.as_mut().unwrap();
            s.gen.max_tokens = max_tokens;
            s.gen.stop = vec!["STOP".into()];
            let mut tokens = 0;
            for &id in ids {
                handle_produced_token(&mut slot, &None, &bundle, id, 1, &mut tokens, Some(&[0]));
            }
            assert!(slot.is_none(), "the request finished");
            let mut text = String::new();
            let mut done = false;
            while let Ok(chunk) = rx.try_recv() {
                match chunk {
                    StreamChunk::Token { text: t, .. } => text.push_str(&t),
                    StreamChunk::Done { .. } => done = true,
                    StreamChunk::Err(e) => panic!("{e}"),
                }
            }
            assert!(done);
            assert_eq!(text, "ST", "max_tokens {max_tokens}");
        }
    }

    /// A partial UTF-8 sequence held for its continuation is emitted when the stream ends on its
    /// budget or a stop token, once, and the stop token's own text stays out.
    #[cfg(feature = "cuda")]
    #[test]
    fn a_held_partial_utf8_tail_is_flushed_at_finish() {
        let bundle = prefill_test_bundle("fffd-held");
        for (ids, max_tokens) in [
            (&[u32::from(b'a'), 0xC3][..], 2),
            (&[u32::from(b'a'), 0xC3, u32::from(b'Z')][..], 8),
        ] {
            let (mut slot, mut rx) = prefill_test_slot();
            slot.as_mut().unwrap().gen.max_tokens = max_tokens;
            let mut tokens = 0;
            for &id in ids {
                handle_produced_token(
                    &mut slot,
                    &None,
                    &bundle,
                    id,
                    1,
                    &mut tokens,
                    Some(&[u32::from(b'Z')]),
                );
            }
            assert!(slot.is_none(), "the request finished");
            let (mut text, mut done) = (String::new(), false);
            while let Ok(chunk) = rx.try_recv() {
                match chunk {
                    StreamChunk::Token { text: t, .. } => text.push_str(&t),
                    StreamChunk::Done { .. } => done = true,
                    StreamChunk::Err(e) => panic!("{e}"),
                }
            }
            assert!(done);
            assert_eq!(text, "a\u{FFFD}", "max_tokens {max_tokens}");
        }
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn gpu_cold_prefill_continues_after_first_token_finishes_or_cancels() {
        let bundle = prefill_test_bundle("finished");
        for (stop_ids, max_tokens, cancel) in [
            (&[65][..], 4, false),
            (&[][..], 1, false),
            (&[][..], 4, true),
        ] {
            let (mut slot, mut rx) = prefill_test_slot();
            slot.as_mut().unwrap().gen.max_tokens = max_tokens;
            if cancel {
                rx.close();
            }
            let mut tokens = 0;
            let disconnected = handle_produced_token(
                &mut slot,
                &None,
                &bundle,
                65,
                1,
                &mut tokens,
                Some(stop_ids),
            );
            assert_eq!(disconnected, cancel);
            assert!(slot.is_none());
            assert!(!gpu_prefill_should_yield(false, false, slot.as_ref()));
            assert!(!gpu_prefill_should_yield(false, true, slot.as_ref()));
            assert!(gpu_prefill_should_yield(true, false, slot.as_ref()));
        }
    }

    #[cfg(any(feature = "hsa", feature = "cpu", feature = "cuda"))]
    #[test]
    fn amd_mixed_admission_obeys_rotation_age_and_total_prefill_budget() {
        let now = Instant::now();
        let candidates = vec![
            (0, now, 512),
            (2, now - std::time::Duration::from_secs(1), 512),
            (3, now, 0),
        ];
        assert_eq!(
            amd_mixed_prefill_pack(candidates.clone(), 700, true, 1, 4),
            [(2, 512), (0, 188)]
        );
        assert_eq!(
            amd_mixed_prefill_pack(candidates.clone(), 127, false, 0, 4),
            [(2, 127)]
        );
        assert!(amd_mixed_prefill_pack(candidates, 0, true, 0, 4).is_empty());
    }

    #[cfg(any(feature = "hsa", feature = "cpu", feature = "cuda"))]
    #[test]
    fn amd_token_batch_pack_takes_whole_chunks_in_pool_order_and_never_cuts() {
        let now = Instant::now();
        let pool = vec![
            (4, now, 700),
            (1, now, 300),
            (7, now, 2048),
            (2, now, 0),
            (9, now, 900),
        ];
        // 700 + 300 fit; 2048 does not and is skipped, not sliced; 900 fits what is left.
        assert_eq!(
            amd_token_batch_pack(&pool, 2028),
            [(4, 700), (1, 300), (9, 900)]
        );
        // Exactly full.
        assert_eq!(amd_token_batch_pack(&pool, 1000), [(4, 700), (1, 300)]);
        let suffixes = vec![(0, now, 512), (1, now, 512)];
        assert_eq!(amd_token_batch_pack(&suffixes, 1024), [(0, 512), (1, 512)]);
        // Nothing fits: no member is cut to fit.
        assert!(amd_token_batch_pack(&pool, 299).is_empty());
        assert!(amd_token_batch_pack(&[], 4096).is_empty());
    }

    #[cfg(any(feature = "hsa", feature = "cpu", feature = "cuda"))]
    #[test]
    fn pf_hold_waits_for_rows_or_age_and_only_under_decode() {
        use super::{amd_pf_hold, PfHold};
        let spec = Some((8192u32, 400.0, 16usize));
        let ones = |n: usize| std::iter::repeat((1024usize, false, 1.0f64)).take(n);
        assert_eq!(amd_pf_hold(None, 128, ones(1)), PfHold::Off);
        assert_eq!(amd_pf_hold(spec, 8, ones(1)), PfHold::Off);
        assert_eq!(amd_pf_hold(spec, 128, ones(5)), PfHold::Held);
        assert_eq!(amd_pf_hold(spec, 128, ones(6)), PfHold::Release(8192));
        assert_eq!(
            amd_pf_hold(
                spec,
                128,
                [(1024, false, 10.0), (1024, false, 401.0)].into_iter()
            ),
            PfHold::Release(8192)
        );
        assert_eq!(
            amd_pf_hold(spec, 128, [(4096, false, 1.0)].into_iter()),
            PfHold::Held
        );
        assert_eq!(
            amd_pf_hold(
                spec,
                128,
                [(4096, false, 1.0), (4096, false, 1.0)].into_iter()
            ),
            PfHold::Release(8192)
        );
        assert_eq!(
            amd_pf_hold(spec, 128, [(1024, true, 1.0)].into_iter()),
            PfHold::Release(8192)
        );
        assert_eq!(
            amd_pf_hold(spec, 128, std::iter::empty()),
            PfHold::Release(8192)
        );
    }

    #[cfg(any(feature = "hsa", feature = "cpu", feature = "cuda"))]
    #[test]
    fn amd_prefill_scheduler_controls_are_bounded() {
        assert_eq!(amd_prefill_tick_cap(false, false, 2048), u32::MAX);
        assert_eq!(amd_prefill_tick_cap(true, false, 0), u32::MAX);
        assert_eq!(amd_prefill_tick_cap(true, true, 2048), u32::MAX);
        assert_eq!(amd_prefill_tick_cap(true, false, 2048), 2048);
        assert!(amd_defer_decode(true, true));
        assert!(!amd_defer_decode(true, false));
        assert!(!amd_defer_decode(false, true));

        let t0 = Instant::now();
        let t1 = t0 + std::time::Duration::from_millis(1);
        let candidates = || [(0, t0), (1, t1), (2, t1)];
        assert_eq!(amd_prefill_pick(candidates(), false, 2, 3), Some(0));
        assert_eq!(amd_prefill_pick(candidates(), true, 1, 3), Some(1));
        assert_eq!(amd_prefill_pick(candidates(), true, 2, 3), Some(2));
        assert_eq!(amd_prefill_pick(candidates(), true, 3, 3), Some(0));
        assert_eq!(amd_prefill_pick([(3, t0), (2, t0)], false, 0, 4), Some(2));
    }

    #[cfg(feature = "hsa")]
    #[test]
    fn amd_prefill_pack_rotates_filters_and_respects_budget() {
        use packet::dev::{PrefillSpan, PREFILL_SPAN_RESET_STATE};

        let span = |slot, rows, program| PrefillSpan {
            row0: 99,
            n_rows: rows,
            slot,
            flags: if slot == 0 {
                PREFILL_SPAN_RESET_STATE
            } else {
                0
            },
            kv_row0: slot * 10,
            kv_len: slot * 10 + rows,
            state_slot: slot,
            program,
        };

        // Fair rotation starts at slot 2. Its program defines compatibility;
        // program 4 is excluded and the remaining rows are densely rebased.
        let pack = amd_prefill_pack(
            [span(0, 4, 3), span(1, 2, 4), span(2, 3, 3), span(3, 2, 3)],
            7,
            2,
            4,
            |_| Some(7),
            |_| u32::MAX,
        );
        assert_eq!(pack.iter().map(|s| s.slot).collect::<Vec<_>>(), [2, 3]);
        assert_eq!(pack.iter().map(|s| s.row0).collect::<Vec<_>>(), [0, 3]);
        assert!(pack.iter().all(|s| s.program == 3));

        // A candidate that does not fit is skipped rather than exceeding the
        // token budget, allowing a later compatible short span to fill it.
        let pack = amd_prefill_pack(
            [span(0, 5, 7), span(1, 2, 7), span(2, 1, 7)],
            3,
            0,
            3,
            |_| Some(3),
            |_| u32::MAX,
        );
        assert_eq!(pack.iter().map(|s| s.slot).collect::<Vec<_>>(), [1, 2]);
        assert_eq!(pack.iter().map(|s| s.row0).collect::<Vec<_>>(), [0, 2]);
        assert_eq!(pack.iter().map(|s| s.n_rows).sum::<u32>(), 3);

        let pack = amd_prefill_pack(
            [span(0, 3, 7), span(1, 3, 7), span(2, 1, 7)],
            8,
            0,
            3,
            |_| Some(4),
            |_| u32::MAX,
        );
        assert_eq!(pack.iter().map(|s| s.slot).collect::<Vec<_>>(), [0, 2]);
        assert_eq!(pack.iter().map(|s| s.n_rows).sum::<u32>(), 4);

        // §5.4's D-class limit reaches admission: the same candidates, capped to one span. It
        // is the FIRST span in rotation order that survives, so the request that loses its span
        // is simply not admitted this tick -- and `packed.len() >= 2` at the call site then
        // routes the tick to the isolated prefill path instead of staging a plan the engine
        // would refuse.
        let pack = amd_prefill_pack(
            [span(0, 3, 7), span(1, 3, 7), span(2, 1, 7)],
            8,
            0,
            3,
            |_| Some(4),
            |_| 1,
        );
        assert_eq!(pack.iter().map(|s| s.slot).collect::<Vec<_>>(), [0]);
        assert!(
            amd_prefill_pack([span(0, 3, 7), span(1, 3, 7)], 8, 0, 3, |_| Some(4), |_| 0,)
                .is_empty()
        );
    }

    #[cfg(feature = "hsa")]
    #[test]
    fn amd_prefill_pack_rejects_invalid_descriptors() {
        use packet::dev::PrefillSpan;

        let valid = PrefillSpan {
            row0: 0,
            n_rows: 2,
            slot: 1,
            flags: 0,
            kv_row0: 8,
            kv_len: 10,
            state_slot: 1,
            program: 5,
        };
        let mut zero = valid;
        zero.n_rows = 0;
        let mut wrong_state = valid;
        wrong_state.state_slot = 0;
        let mut wrong_len = valid;
        wrong_len.kv_len = 11;
        let mut past_capacity = valid;
        past_capacity.slot = 4;
        past_capacity.state_slot = 4;

        assert_eq!(
            amd_prefill_pack(
                [zero, wrong_state, wrong_len, past_capacity],
                8,
                0,
                4,
                |_| Some(8),
                |_| u32::MAX,
            ),
            []
        );
        assert_eq!(
            amd_prefill_pack([valid], 0, 0, 4, |_| Some(8), |_| u32::MAX),
            []
        );
        assert_eq!(
            amd_prefill_pack([valid], 8, 0, 4, |_| None, |_| u32::MAX),
            []
        );
    }

    #[cfg(feature = "hsa")]
    #[test]
    fn packed_prefill_frontiers_are_all_or_error_in_member_order() {
        let updates = amd_packed_frontier_updates([2, 0, 3], |slot| Some(slot + 10)).unwrap();
        assert_eq!(updates, [(2, 12), (0, 10), (3, 13)]);
        assert_eq!(
            amd_packed_frontier_updates([2, 0, 3], |slot| (slot != 0).then_some(slot + 10)),
            Err(0)
        );
    }

    #[cfg(feature = "hsa")]
    #[test]
    fn a_failed_mixed_pack_terminates_its_decode_riders_too() {
        assert_eq!(
            amd_failed_pack_slots([4, 5], &[(0, 7), (2, 9)]),
            [4, 5, 0, 2]
        );
        assert_eq!(amd_failed_pack_slots([4, 5], &[]), [4, 5]);
    }

    #[cfg(feature = "hsa")]
    #[test]
    fn rejected_pack_slot_extracts_slot() {
        assert_eq!(rejected_pack_slot("invalid mixed decode slot 3"), Some(3));
        assert_eq!(
            rejected_pack_slot("packed prefill slot 12 has no initialized cursor"),
            Some(12)
        );
        assert_eq!(
            rejected_pack_slot("no packed prefill rung covers 128 rows"),
            None
        );
    }

    #[cfg(any(feature = "cuda", feature = "hsa", feature = "cpu"))]
    #[test]
    fn arrival_key_orders_older_requests_first() {
        let now = Instant::now();
        let older = now - std::time::Duration::from_millis(50);
        let newer = now - std::time::Duration::from_millis(5);
        assert!(arrival_key(older, now) < arrival_key(newer, now));
        assert_eq!(arrival_key(now, now), u64::MAX);
    }

    /// The incremental (windowed) detokenizer must reconstruct exactly the
    /// full decode, including multibyte UTF-8 split across ids, streaming the
    /// held-back bytes once the sequence completes.
    #[test]
    fn incremental_delta_matches_full_decode() {
        use crate::text::tokenizer::{ByteTokenizer, Tokenize};
        let tok = ByteTokenizer;
        let text = "héllo wörld — ok\n";
        let ids: Vec<u32> = text.bytes().map(u32::from).collect();

        let (mut prefix, mut read) = (0usize, 0usize);
        let mut streamed = String::new();
        let mut fed: Vec<u32> = Vec::new();
        for &id in &ids {
            fed.push(id);
            streamed.push_str(&incremental_delta(
                &tok,
                &fed,
                &mut prefix,
                &mut read,
                false,
                false,
            ));
        }
        assert_eq!(streamed, tok.decode(&ids));
        // The window stays bounded: prefix has advanced with the stream.
        assert!(
            prefix >= ids.len() - 4,
            "window failed to advance: {prefix}"
        );
    }

    #[test]
    fn kv_state_keeps_address_space_alive() {
        use crate::device::cpu::CpuBackend;
        use crate::device::Backend;
        use plow_asset::{MemoryMap, Segment};

        let backend: Arc<dyn Backend> = Arc::new(CpuBackend::new(1));
        let weak_backend = Arc::downgrade(&backend);
        let map = MemoryMap {
            arena_bytes: 64,
            growable_base: 64,
            segments: vec![Segment {
                device: 0,
                global_base: 0,
                size: 64,
                growable_base: 64,
            }],
            entries: Vec::new(),
            kv_paging: None,
        };
        let addr_space = AddressSpace::allocate(Arc::clone(&backend), map).unwrap();
        let state = KvState {
            arena: KvArena::new(paging_2layers(4), &[0x1000, 0x2000]),
            _addr_space: Some(addr_space),
        };

        drop(backend);
        assert!(weak_backend.upgrade().is_some());
        drop(state);
        assert!(weak_backend.upgrade().is_none());
    }

    #[test]
    fn refresh_populates_all_entries_for_32_layers_batch_4() {
        let mut paging = paging_2layers(4);
        paging.per_layer = (0..32)
            .map(|layer_idx| KvLayerPaging {
                layer_idx,
                buffer_name: format!("kv_cache_L{layer_idx}"),
                initial_blocks: 4,
            })
            .collect();
        let bases: Vec<u64> = (0..32).map(|layer| 0x1000 + layer * 0x10000).collect();
        let arena = Some(Arc::new(Mutex::new(KvState {
            arena: KvArena::new(paging, &bases),
            _addr_space: None,
        })));
        let handles: Vec<SlotHandle> = {
            let mut state = arena.as_ref().unwrap().lock();
            (0..4)
                .map(|_| state.arena.allocate_slot(8).unwrap())
                .collect()
        };

        let kv_pages = ind_slots::kv_pages(32, 4);
        let mut obs = RunObserver::new(false, ind_slots::table_size(32, 4));
        obs.set_kv_pages_range(kv_pages.clone());
        refresh_indirection(&mut obs, handles, &arena, kv_pages.clone());

        let populated: Vec<u64> = kv_pages.map(|slot| obs.indirection.get(slot)).collect();
        assert_eq!(populated.len(), 128);
        assert!(populated.iter().all(|&addr| addr != 0));
        for row in 0..4 {
            for layer in 0..32 {
                assert_eq!(populated[row * 32 + layer], bases[layer] + row as u64 * 64);
            }
        }
    }

    #[test]
    fn refresh_wipes_stale_kv_entries() {
        // Prior tick left non-zero KV_PAGES; refresh with zero live rows must
        // wipe them.
        let arena_inner = KvArena::new(paging_2layers(4), &[0x1000, 0x2000]);
        let arena = Some(Arc::new(Mutex::new(KvState {
            arena: arena_inner,
            _addr_space: None,
        })));
        let kv_pages = ind_slots::kv_pages(2, 4);
        let mut obs = RunObserver::new(false, ind_slots::table_size(2, 4));
        obs.set_kv_pages_range(kv_pages.clone());
        for i in kv_pages.clone() {
            obs.indirection.set(i, 0xDEADBEEF);
        }
        refresh_indirection(&mut obs, std::iter::empty(), &arena, kv_pages.clone());
        for i in kv_pages {
            assert_eq!(obs.indirection.get(i), 0, "slot {i} not wiped");
        }
    }

    #[test]
    fn refresh_without_arena_is_a_wipe() {
        let kv_pages = ind_slots::kv_pages(2, 4);
        let mut obs = RunObserver::new(false, ind_slots::table_size(2, 4));
        obs.set_kv_pages_range(kv_pages.clone());
        for i in kv_pages.clone() {
            obs.indirection.set(i, 0xDEADBEEF);
        }
        refresh_indirection(
            &mut obs,
            std::iter::empty::<SlotHandle>(),
            &None,
            kv_pages.clone(),
        );
        for i in kv_pages {
            assert_eq!(obs.indirection.get(i), 0);
        }
    }

    /// FLASH → indirection → observer trace (§4b1). Populate `KV_PAGES` by
    /// hand, run a tiny program with a `Body::Flash` gated on a `Body::Host`
    /// producer, and assert `obs.kv_writes` captured the exact snapshot the
    /// interpreter saw at fire time. Guards the compiler → runtime seam:
    /// whatever `refresh_indirection` writes reaches the FLASH consumer.
    #[test]
    fn flash_records_kv_pages_snapshot() {
        use crate::device::cpu::CpuBackend;
        use crate::device::Backend;
        use crate::exec::ExecutorSet;
        use packet::{Body, Counter, Inst, Program, ResourceKind};

        // A tiny program: one Host op producing counter 0, then a Flash op
        // gated on it. The Flash body values are arbitrary — the interpreter
        // fires it and the observer records the indirection snapshot.
        let program = Program {
            insts: vec![
                Inst {
                    resource: ResourceKind::Sm,
                    unit: 0,
                    index: 0,
                    body: Body::Host,
                    wait: vec![],
                    succ: vec![0],
                },
                Inst {
                    resource: ResourceKind::Sm,
                    unit: 0,
                    index: 1,
                    body: Body::Flash {
                        coord: [0, 0],
                        seq_q: 1,
                        seq_kv: 1,
                        head_dim: 8,
                        bq: 1,
                        bkv: 1,
                        heads: 1,
                        kv_heads: 1,
                        window: 0,
                        out: 0,
                        tmem: 0,
                        variant: packet::Opcode::VARIANT_FLASH_CAUSAL_BF16,
                    },
                    wait: vec![0],
                    succ: vec![],
                },
            ],
            counters: vec![Counter {
                id: 0,
                threshold: 1,
                scope: 1,
                _pad: [0; 3],
            }],
            bucket_id: 0,
            plan_gen: 0,
            flags: 0,
        };

        // Populate KV_PAGES with a distinctive pattern before firing so the
        // captured snapshot has content the assertion can pin.
        let kv_pages = ind_slots::kv_pages(2, 4);
        let mut obs = RunObserver::new(false, ind_slots::table_size(2, 4));
        obs.set_kv_pages_range(kv_pages.clone());
        let expected: Vec<u64> = kv_pages
            .clone()
            .enumerate()
            .map(|(i, slot)| {
                let addr = 0x1000 + i as u64 * 64;
                obs.indirection.set(slot, addr);
                addr
            })
            .collect();

        let backend: Arc<dyn Backend> = Arc::new(CpuBackend::new(1));
        let execset = ExecutorSet::bringup(backend).unwrap();
        let pool = execset.counter_pool(&program);
        let mut streams = crate::device::cpu::StreamSet::new(&program, pool.len());
        execset.run_reference_traced_reuse(&program, &pool, &mut obs, &mut streams);

        // Exactly one FLASH fired.
        assert_eq!(obs.kv_writes.len(), 1);
        let write = &obs.kv_writes[0];
        assert_eq!(write.packet_index, 1);
        assert_eq!(write.addresses, expected);
    }

    #[test]
    fn no_flash_leaves_kv_writes_empty() {
        // Programs with no attention (only Host / Token) must produce zero
        // kv_writes entries — the observer only records on FLASH fire.
        use crate::device::cpu::CpuBackend;
        use crate::device::Backend;
        use crate::exec::ExecutorSet;
        use packet::{Body, Counter, Inst, Program, ResourceKind};

        let program = Program {
            insts: vec![
                Inst {
                    resource: ResourceKind::Sm,
                    unit: 0,
                    index: 0,
                    body: Body::Host,
                    wait: vec![],
                    succ: vec![0],
                },
                Inst {
                    resource: ResourceKind::Sm,
                    unit: 0,
                    index: 1,
                    body: Body::Host,
                    wait: vec![0],
                    succ: vec![],
                },
            ],
            counters: vec![Counter {
                id: 0,
                threshold: 1,
                scope: 1,
                _pad: [0; 3],
            }],
            bucket_id: 0,
            plan_gen: 0,
            flags: 0,
        };

        let kv_pages = ind_slots::kv_pages(2, 4);
        let mut obs = RunObserver::new(false, ind_slots::table_size(2, 4));
        obs.set_kv_pages_range(kv_pages.clone());
        for slot in kv_pages {
            obs.indirection.set(slot, 0xDEADBEEF);
        }
        let backend: Arc<dyn Backend> = Arc::new(CpuBackend::new(1));
        let execset = ExecutorSet::bringup(backend).unwrap();
        let pool = execset.counter_pool(&program);
        let mut streams = crate::device::cpu::StreamSet::new(&program, pool.len());
        execset.run_reference_traced_reuse(&program, &pool, &mut obs, &mut streams);

        assert!(obs.kv_writes.is_empty());
    }
}

/// Host-path microbenchmarks, CPU only. Inputs by path: `HOSTBENCH_TOKENIZER` (a
/// `tokenizer.json`), `HOSTBENCH_PROMPTS` (a directory of `prompts-<L>.json`, JSON string arrays
/// of `vllm bench serve --dataset-name random` prompts) and `HOSTBENCH_TEXTS` (a JSON string array
/// of generated outputs to replay through the detokenizer). Encode splitting follows the serve
/// env (`PLOW_ENCODE_THREADS`, `PLOW_ENCODE_SPLIT_MIN`).
#[cfg(all(test, feature = "hf-tokenizer"))]
mod host_bench {
    use super::*;
    use crate::serve::openai::{CompletionChoice, CompletionRequest, CompletionResponse};
    use crate::text::tokenizer::{HfTokenizer, Tokenize};
    use std::time::Duration;

    fn median(mut v: Vec<f64>) -> f64 {
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        v[v.len() / 2]
    }

    fn p90(mut v: Vec<f64>) -> f64 {
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        v[v.len() * 9 / 10]
    }

    fn spin(d: Duration) -> Duration {
        let t = Instant::now();
        while t.elapsed() < d {
            std::hint::spin_loop();
        }
        t.elapsed()
    }

    fn strings(path: &std::path::Path) -> Vec<String> {
        serde_json::from_slice(&std::fs::read(path).expect("read input")).expect("string array")
    }

    #[test]
    #[ignore]
    fn host_path_microbench() {
        let var = |k: &str| std::env::var(k).unwrap_or_else(|_| panic!("set {k}"));
        let tok = HfTokenizer::from_file(std::path::Path::new(&var("HOSTBENCH_TOKENIZER")))
            .expect("tokenizer");
        let prompts_dir = std::path::PathBuf::from(var("HOSTBENCH_PROMPTS"));

        println!("HOSTBENCH request path (median of 8 prompts x 5 runs)");
        for len in [128usize, 1024, 4096, 8192, 15000] {
            let prompts = strings(&prompts_dir.join(format!("prompts-{len}.json")));
            let (mut enc, mut parse, mut ids_n) = (Vec::new(), Vec::new(), 0);
            for p in prompts.iter().take(8) {
                let body = serde_json::to_vec(&serde_json::json!({
                    "model": "m", "prompt": p, "max_tokens": 128, "stream": true,
                    "ignore_eos": true, "temperature": 0.0,
                    "stream_options": {"include_usage": true},
                }))
                .unwrap();
                for _ in 0..5 {
                    let t = Instant::now();
                    let req: CompletionRequest = serde_json::from_slice(&body).unwrap();
                    parse.push(t.elapsed().as_secs_f64() * 1e3);
                    drop(req);
                    let t = Instant::now();
                    ids_n = tok.encode_with_special_tokens(p, true).len();
                    enc.push(t.elapsed().as_secs_f64() * 1e3);
                }
            }
            println!(
                "  L={len:>5} ids={ids_n:>6} json_parse_ms={:.3} encode_ms={:.3} (p90 {:.3})",
                median(parse),
                median(enc.clone()),
                p90(enc)
            );
            // The chat path's extra step: the checkpoint template over one user turn.
            if let Some(t) = std::env::var("HOSTBENCH_ASSETS")
                .ok()
                .and_then(|d| crate::serve::template::load(std::path::Path::new(&d)))
            {
                let msgs = vec![serde_json::json!({"role": "user", "content": prompts[0]})];
                let render: Vec<f64> = (0..20)
                    .map(|_| {
                        let t0 = Instant::now();
                        std::hint::black_box(t.render(&msgs).unwrap());
                        t0.elapsed().as_secs_f64() * 1e3
                    })
                    .collect();
                println!("  L={len:>5} chat_template_render_ms={:.3}", median(render));
            }
        }

        // Per-token detokenize over real generations, and the SSE frame the handler builds.
        let texts = strings(std::path::Path::new(&var("HOSTBENCH_TEXTS")));
        let (mut detok_ns, mut n_tok) = (0u128, 0usize);
        for text in &texts {
            let ids: Vec<u32> = tok.encode(text).into_iter().take(128).collect();
            let (mut prefix, mut read) = (0usize, 0usize);
            let mut fed = Vec::with_capacity(ids.len());
            let t = Instant::now();
            for &id in &ids {
                fed.push(id);
                std::hint::black_box(incremental_delta(
                    &tok,
                    &fed,
                    &mut prefix,
                    &mut read,
                    false,
                    false,
                ));
            }
            detok_ns += t.elapsed().as_nanos();
            n_tok += ids.len();
        }
        let (model, id) = (
            "gemma-4-26b-a4b-it".to_string(),
            "cmpl-0123456789abcdef".to_string(),
        );
        let frames = 20_000;
        let t = Instant::now();
        for i in 0..frames {
            let frame = CompletionResponse {
                id: id.clone(),
                object: "text_completion",
                created: 1_789_920_673,
                model: model.clone(),
                system_fingerprint: crate::serve::openai::SYSTEM_FINGERPRINT,
                choices: vec![CompletionChoice {
                    index: 0,
                    text: if i % 2 == 0 {
                        " the".into()
                    } else {
                        ".".into()
                    },
                    logprobs: None,
                    finish_reason: None,
                    x_plow_finish_reason: None,
                }],
                usage: None,
                token_ids: None,
            };
            let _ = std::hint::black_box(
                axum::response::sse::Event::default()
                    .data(crate::serve::stream::chunk_data(&frame)),
            );
        }
        let serde_event_us = t.elapsed().as_secs_f64() * 1e6 / frames as f64;
        // The served path: the stream's fixed head serialized once, one choice per frame.
        let head =
            crate::serve::stream::FrameHead::new(&id, "text_completion", 1_789_920_673, &model);
        let t = Instant::now();
        for i in 0..frames {
            let choice = CompletionChoice {
                index: 0,
                text: if i % 2 == 0 {
                    " the".into()
                } else {
                    ".".into()
                },
                logprobs: None,
                finish_reason: None,
                x_plow_finish_reason: None,
            };
            let _ = std::hint::black_box(head.frame(&choice));
        }
        println!(
            "HOSTBENCH per token: detok_us={:.2} ({n_tok} tokens) sse_frame_us={:.2} (serde+Event {:.2})",
            detok_ns as f64 / 1e3 / n_tok.max(1) as f64,
            t.elapsed().as_secs_f64() * 1e6 / frames as f64,
            serde_event_us,
        );

        // Per-tick dispatcher <-> engine handoff around a 2 ms tick body, the mux's own shape.
        let rt = tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .build()
            .unwrap();
        let tick = Duration::from_millis(2);
        let handoff: Vec<f64> = rt.block_on(async {
            let eng = crate::exec::engine_thread::EngineThread::spawn("hostbench-eng".into());
            let mut v = Vec::new();
            for _ in 0..300 {
                let t = Instant::now();
                let body = eng.run(move || spin(tick)).await.unwrap();
                v.push((t.elapsed() - body).as_secs_f64() * 1e6);
            }
            v
        });
        let inline: Vec<f64> = (0..300)
            .map(|_| {
                let t = Instant::now();
                let body = crate::exec::engine_thread::run_inline(|| spin(tick)).unwrap();
                (t.elapsed() - body).as_secs_f64() * 1e6
            })
            .collect();
        println!(
            "HOSTBENCH per tick: engine_thread_handoff_us={:.1} (p90 {:.1}) inline_us={:.2}",
            median(handoff.clone()),
            p90(handoff),
            median(inline)
        );

        // Engine-thread emit: one try_send per live stream to a parked handler task.
        for streams in [1usize, 16] {
            let (lat_tx, mut lat_rx) = tokio::sync::mpsc::unbounded_channel::<f64>();
            let mut txs = Vec::new();
            for _ in 0..streams {
                let (tx, mut rx) = tokio::sync::mpsc::channel::<(Instant, String)>(33);
                let lat_tx = lat_tx.clone();
                rt.spawn(async move {
                    while let Some((sent, text)) = rx.recv().await {
                        std::hint::black_box(text);
                        let _ = lat_tx.send(sent.elapsed().as_secs_f64() * 1e6);
                    }
                });
                txs.push(tx);
            }
            drop(lat_tx);
            let send_us: Vec<f64> = std::thread::spawn(move || {
                let mut v = Vec::new();
                for _ in 0..200 {
                    spin(tick);
                    let t = Instant::now();
                    for tx in &txs {
                        tx.try_send((Instant::now(), " the".to_string())).unwrap();
                    }
                    v.push(t.elapsed().as_secs_f64() * 1e6 / txs.len() as f64);
                }
                v
            })
            .join()
            .unwrap();
            let wake: Vec<f64> = rt.block_on(async {
                let mut v = Vec::new();
                while let Some(x) = lat_rx.recv().await {
                    v.push(x);
                }
                v
            });
            println!(
                "HOSTBENCH emit streams={streams}: try_send_us/token={:.2} (p90 {:.2}) handler_wake_us={:.1} (p90 {:.1})",
                median(send_us.clone()),
                p90(send_us),
                median(wake.clone()),
                p90(wake)
            );
        }
    }
}

#[cfg(test)]
mod session_tests {
    use super::*;
    use crate::serve::session::{RetainTable, SessionTicket};
    use std::time::Duration;

    fn retention() -> Retention {
        // One launch width covering the whole table: seating never widens it.
        Retention::with_table(RetainTable::new(Duration::from_secs(60), 0), &[16], 0)
    }

    fn job(
        prompt: &[u32],
        session: Option<&str>,
    ) -> ((Job, Instant), crate::serve::stream::ChunkReceiver) {
        let (respond, rx) = crate::serve::stream::channel();
        let t = Instant::now();
        let job = Job {
            prompt_ids: prompt.to_vec(),
            gen: GenParams {
                max_tokens: 4,
                ..GenParams::default()
            },
            arrived: t,
            respond,
            opts: JobOpts {
                session: session.map(|s| {
                    Box::new(SessionTicket {
                        session: s.into(),
                        request: "r".into(),
                        keys: crate::serve::session::row_keys(prompt, &[], &[]),
                        report: None,
                    })
                }),
                ..Default::default()
            },
        };
        ((job, t), rx)
    }

    fn admit(
        slots: &mut [Option<Slot>],
        r: &mut Retention,
        (job, t): (Job, Instant),
        budget: Option<crate::sched::admission::KvBudget>,
    ) -> Option<(Job, Instant)> {
        let metrics = Arc::new(Metrics::default());
        admit_session(
            slots,
            slots.len(),
            job,
            t,
            None,
            &metrics,
            &EngineHealth::Healthy,
            budget,
            false,
            r,
        )
    }

    /// Run slot `i` to one produced token and free it, as a finished request would.
    fn finish(slots: &mut [Option<Slot>], r: &mut Retention, i: usize) {
        let mut slot = slots[i].take().expect("live");
        if let Some(seat) = slot.session.as_mut() {
            seat.on_token(99, 0);
        }
        drop(slot);
        r.collect(Instant::now());
    }

    #[test]
    fn a_session_resumes_its_retained_slot_and_other_requests_keep_off_it() {
        let mut slots: Vec<Option<Slot>> = std::iter::repeat_with(|| None).take(4).collect();
        let mut r = retention();
        let (a, _ra) = job(&[1, 2, 3, 4, 5, 6], Some("s"));
        assert!(admit(&mut slots, &mut r, a, None).is_none());
        assert_eq!(slots[0].as_ref().unwrap().resume, 0);
        finish(&mut slots, &mut r, 0);
        assert!(r.table.holds(0), "the finished session request is retained");

        let (plain, _rp) = job(&[1, 2, 3], None);
        assert!(admit(&mut slots, &mut r, plain, None).is_none());
        assert!(
            slots[0].is_none() && slots[1].is_some(),
            "a live request takes a free slot first"
        );
        let (other, _ro) = job(&[1, 2, 3, 4, 5, 6, 7], Some("t"));
        assert!(admit(&mut slots, &mut r, other, None).is_none());
        assert_eq!(
            slots[2].as_ref().unwrap().resume,
            0,
            "sessions never share rows"
        );

        let (next, _rn) = job(&[1, 2, 3, 4, 9, 9, 9], Some("s"));
        assert!(admit(&mut slots, &mut r, next, None).is_none());
        assert_eq!(
            slots[0].as_ref().unwrap().resume,
            4,
            "the shared prefix resumes"
        );
        assert!(!r.table.holds(0));
    }

    #[test]
    fn retained_slots_yield_to_live_requests_and_the_evicted_session_recomputes() {
        let mut slots: Vec<Option<Slot>> = std::iter::repeat_with(|| None).take(2).collect();
        let mut r = retention();
        for (i, s) in ["a", "b"].into_iter().enumerate() {
            let (j, _rx) = job(&[1, 2, 3], Some(s));
            assert!(admit(&mut slots, &mut r, j, None).is_none());
            finish(&mut slots, &mut r, i);
        }
        assert_eq!(r.table.len(), 2);
        let (plain, _rp) = job(&[5, 6], None);
        assert!(
            admit(&mut slots, &mut r, plain, None).is_none(),
            "retained KV never queues a live request"
        );
        assert!(
            slots[0].is_some() && !r.table.holds(0),
            "the least recently used session went"
        );
        let (again, _rg) = job(&[1, 2, 3], Some("a"));
        assert!(admit(&mut slots, &mut r, again, None).is_none());
        assert_eq!(
            slots[1].as_ref().unwrap().resume,
            0,
            "evicted: a plain recompute"
        );
        assert!(r.table.is_empty());
    }

    #[test]
    fn retained_slots_never_push_a_live_request_past_the_slack() {
        let mut slots: Vec<Option<Slot>> = std::iter::repeat_with(|| None).take(16).collect();
        let mut r = Retention::with_table(
            RetainTable::new(Duration::from_secs(60), 0),
            &[1, 2, 4, 8, 16],
            0,
        );
        // Ten sessions live at once (the launch is 16 wide), then all idle.
        for i in 0..10 {
            let (j, _rx) = job(&[1, 2, 3], Some(&format!("s{i}")));
            assert!(admit(&mut slots, &mut r, j, None).is_none());
        }
        for i in 0..10 {
            finish(&mut slots, &mut r, i);
        }
        assert_eq!(r.table.len(), 10);
        // Slots 0..10 are retained; the next free one (10) would widen the idle launch (1) to 16:
        // the least recently used retained slot (0) goes and the request decodes at width 1.
        let (plain, _rp) = job(&[5, 6], None);
        assert!(admit(&mut slots, &mut r, plain, None).is_none());
        assert!(slots[0].is_some() && r.table.len() == 9);
    }

    #[test]
    fn retained_rows_count_against_the_kv_budget_and_are_evicted_for_it() {
        let mut slots: Vec<Option<Slot>> = std::iter::repeat_with(|| None).take(4).collect();
        let mut r = retention();
        let (a, _ra) = job(&[1; 20], Some("a"));
        assert!(admit(&mut slots, &mut r, a, None).is_none());
        finish(&mut slots, &mut r, 0);
        assert_eq!(r.table.rows(), 20);
        // 20 retained + 24 wanted > 40: the retained rows go, the request is seated.
        let budget = crate::sched::admission::KvBudget::linear(1, 40);
        let (b, _rb) = job(&[2; 20], None);
        assert!(admit(&mut slots, &mut r, b, Some(budget)).is_none());
        assert!(r.table.is_empty());
    }

    #[test]
    fn without_a_ticket_or_with_retention_off_nothing_is_retained() {
        let mut slots: Vec<Option<Slot>> = std::iter::repeat_with(|| None).take(2).collect();
        let mut r = retention();
        let (a, _ra) = job(&[1, 2, 3], None);
        assert!(admit(&mut slots, &mut r, a, None).is_none());
        finish(&mut slots, &mut r, 0);
        let mut off = Retention::off();
        let (b, _rb) = job(&[1, 2, 3], Some("s"));
        assert!(admit(&mut slots, &mut off, b, None).is_none());
        assert!(slots[0].as_ref().unwrap().session.is_none());
        finish(&mut slots, &mut off, 0);
        assert!(r.table.is_empty() && off.table.is_empty());
    }
}
