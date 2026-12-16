use super::*;

pub(super) type DeliveryEntry = (mpsc::OwnedPermit<StreamChunk>, StreamChunk);

thread_local! {
    static TICK_DELIVERY: std::cell::RefCell<Option<Vec<DeliveryEntry>>> = const {
        std::cell::RefCell::new(None)
    };
}

pub(super) fn delivery_worker() -> &'static std::sync::mpsc::Sender<Vec<DeliveryEntry>> {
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

pub(super) struct TickDelivery;

impl TickDelivery {
    pub(super) fn run<T>(enabled: bool, f: impl FnOnce() -> T) -> T {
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

pub(super) struct TickSender {
    inner: ChunkSender,
    batched: bool,
}

impl TickSender {
    pub(super) fn new(inner: ChunkSender, batched: bool) -> Self {
        if batched {
            delivery_worker();
        }
        Self { inner, batched }
    }

    pub(super) fn try_send(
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

    pub(super) async fn send(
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
pub(super) mod packlog {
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
