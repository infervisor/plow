//! Real-time admission for codec-LM speech: every request shares the model's decode steps, so
//! each one admitted slows the others. A request is admitted only while the decode step projected
//! at one more generating request keeps every playing stream ahead of its playback: its banked
//! audio (lead) covers the deficit of its remaining frames at the projected rate. Requests wait in
//! arrival order; one that cannot be admitted within `PLOW_TTS_ADMIT_WAIT_MS` is refused (429 +
//! `Retry-After`). The step is measured from the streams' own frame times against the number of
//! generating requests, so the rule holds on any GPU and model.

use std::collections::VecDeque;
use std::sync::atomic::Ordering::Relaxed;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize};
use std::sync::Arc;
use std::time::{Duration, Instant};

use parking_lot::Mutex;

/// Lead held back from the deficit test: codec windows and emission between generation and client.
const GUARD_S: f64 = 0.25;
/// Maximum projected codec-queue drain time before admission proactively backpressures.
const CODEC_DRAIN_GUARD_S: f64 = 2.0 * GUARD_S;
/// Minimum wall-clock window between codec throughput samples.
const CODEC_SAMPLE_S: f64 = 0.20;
/// Maximum wall-clock window accepted for a codec throughput sample (older gaps reset).
const CODEC_STALE_DT_S: f64 = 1.0;
/// Unsent audio threshold (seconds) indicating the codec was continuously busy over a sample window.
const CODEC_BUSY_UNSENT_S: f64 = 4.0;
/// Lead a stream with segments to go keeps for the next one's prefill and first window.
const JOIN_S: f64 = 0.3;
/// Longest a new stream holds its first audio to bank the lead its own deficit needs.
pub const MAX_HOLD_S: f64 = 1.5;
/// Prior per-request growth of the decode step, relative to the mean step (Llama-3.2-3B BF16 on
/// L40S: 8.96 ms at B=1, 13.81 at B=32), weighted as `PRIOR_WEIGHT` samples one width apart.
const PRIOR_SLOPE_REL: f64 = 0.017;
const PRIOR_WEIGHT: f64 = 200.0;
/// Per-sample decay of the step fit.
const DECAY: f64 = 0.998;
/// Frames between step samples.
const SAMPLE_FRAMES: usize = 4;
/// Finished segments the frames-per-character quantile is taken over, and the fewest it needs;
/// until then a segment is projected at its budget.
const FPC_SAMPLES: usize = 256;
const FPC_MIN_SAMPLES: usize = 16;
/// Quantile a segment's frames are projected at, capped by its budget. A mean (or mean plus two
/// deviations) let streams underrun: Orpheus runs ~15% of segments to its budget (soak: mean
/// 1.23, p90 1.78 frames per character against a 1.8 budget), so its p95 is the budget.
const FPC_QUANTILE: f64 = 0.95;

/// Frames per input character of the last finished segments (the work generated: runs to the
/// budget and mute attempts included), and their projection quantile, kept current on `add`.
#[derive(Clone, Debug, Default)]
struct Fpc {
    samples: VecDeque<f64>,
    high: Option<f64>,
}

impl Fpc {
    fn add(&mut self, x: f64) {
        if self.samples.len() == FPC_SAMPLES {
            self.samples.pop_front();
        }
        self.samples.push_back(x);
        if self.samples.len() >= FPC_MIN_SAMPLES {
            let mut v: Vec<f64> = self.samples.iter().copied().collect();
            v.sort_by(f64::total_cmp);
            self.high = Some(v[((v.len() - 1) as f64 * FPC_QUANTILE).round() as usize]);
        }
    }

    /// The projection quantile; `None` (project at the budget) before `FPC_MIN_SAMPLES`.
    fn high(&self) -> Option<f64> {
        self.high
    }
}

/// Frames a segment of `chars` characters with a `budget` of frames is projected to generate.
fn projected(chars: usize, budget: usize, fpc: Option<f64>) -> f64 {
    fpc.map_or(budget as f64, |q| (chars as f64 * q).min(budget as f64))
}

/// Samples a width's own step needs before it is trusted, and its EWMA weight.
const WIDTH_MIN_SAMPLES: u32 = 8;
const WIDTH_ALPHA: f64 = 0.05;
/// Generating requests admitted beyond the widest width with a trusted step. Cold, with no
/// samples, that admits `RAMP_WIDTH`; then the width grows as the step is measured, so a burst
/// cannot overshoot before feedback, nor cross a ladder rung on the line's extrapolation.
const RAMP_WIDTH: usize = 8;

/// Decode seconds per token in the generating width: a line fit with exponential forgetting (the
/// slope pulled to the prior while the widths seen do not spread), and each width's own measured
/// step. The step is not linear: the decode ladder runs a width past a rung on the next rung
/// (L40S Orpheus: 13.8 ms at 32 rows, 18.5 ms at 33-64), which the line under-predicts: a width
/// with its own measured step predicts that, and an unmeasured one never below the step measured
/// at any narrower width.
#[derive(Clone, Debug, Default)]
struct StepFit {
    s0: f64,
    sx: f64,
    sy: f64,
    sxx: f64,
    sxy: f64,
    /// EWMA step and sample count per width.
    by_width: Vec<(f64, u32)>,
}

impl StepFit {
    fn add(&mut self, w: f64, y: f64) {
        for s in [
            &mut self.s0,
            &mut self.sx,
            &mut self.sy,
            &mut self.sxx,
            &mut self.sxy,
        ] {
            *s *= DECAY;
        }
        self.s0 += 1.0;
        self.sx += w;
        self.sy += y;
        self.sxx += w * w;
        self.sxy += w * y;
        let i = w as usize;
        if self.by_width.len() <= i {
            self.by_width.resize(i + 1, (0.0, 0));
        }
        let (m, n) = &mut self.by_width[i];
        *m = if *n == 0 {
            y
        } else {
            (1.0 - WIDTH_ALPHA) * *m + WIDTH_ALPHA * y
        };
        *n += 1;
    }

    fn predict(&self, w: f64) -> Option<f64> {
        if self.s0 < 1.0 {
            return None;
        }
        let (mx, my) = (self.sx / self.s0, self.sy / self.s0);
        let cxx = (self.sxx - self.s0 * mx * mx).max(0.0);
        let cxy = self.sxy - self.s0 * mx * my;
        let slope = ((cxy + PRIOR_WEIGHT * PRIOR_SLOPE_REL * my) / (cxx + PRIOR_WEIGHT)).max(0.0);
        let line = (my + slope * (w - mx)).max(0.0);
        let trusted = |&(m, n): &(f64, u32)| (n >= WIDTH_MIN_SAMPLES).then_some(m);
        if let Some(own) = self.by_width.get(w as usize).and_then(trusted) {
            return Some(own);
        }
        Some(
            self.by_width
                .iter()
                .take(w as usize + 1)
                .filter_map(trusted)
                .fold(line, f64::max),
        )
    }

    /// The widest width whose own step is trusted (0: none).
    fn explored(&self) -> usize {
        self.by_width
            .iter()
            .rposition(|&(_, n)| n >= WIDTH_MIN_SAMPLES)
            .unwrap_or(0)
    }
}

/// Online estimate of aggregate codec throughput (audio-seconds delivered per wall-clock second).
/// Learns fast upward as load rises and decays downward only when the codec stayed continuously
/// backlogged across the full sample window (so idle periods never depress capacity).
#[derive(Clone, Debug, Default)]
struct CodecRate {
    est: f64,
    samples: u32,
    last_at: Option<Instant>,
    last_delivered_ms: u64,
    last_unsent_s: f64,
}

impl CodecRate {
    fn observe(&mut self, now: Instant, delivered_ms: u64, unsent_s: f64) {
        let Some(prev_at) = self.last_at else {
            self.last_at = Some(now);
            self.last_delivered_ms = delivered_ms;
            self.last_unsent_s = unsent_s;
            return;
        };
        let dt = now.saturating_duration_since(prev_at).as_secs_f64();
        if dt < CODEC_SAMPLE_S {
            return;
        }
        let delta_s = delivered_ms.saturating_sub(self.last_delivered_ms) as f64 * 1e-3;
        let busy = self.last_unsent_s >= CODEC_BUSY_UNSENT_S && unsent_s >= CODEC_BUSY_UNSENT_S;
        self.last_at = Some(now);
        self.last_delivered_ms = delivered_ms;
        self.last_unsent_s = unsent_s;
        if dt > CODEC_STALE_DT_S || !busy || delta_s <= 0.0 {
            return;
        }
        let rate = delta_s / dt;
        if self.samples == 0 {
            self.est = rate;
            self.samples = 1;
        } else if rate >= self.est {
            self.est = 0.5 * self.est + 0.5 * rate;
            self.samples = self.samples.saturating_add(1);
        } else {
            self.est = 0.85 * self.est + 0.15 * rate;
            self.samples = self.samples.saturating_add(1);
        }
    }

    /// Trusted aggregate codec throughput (audio-s / wall-s), once at least 2 samples exist.
    fn rate(&self) -> Option<f64> {
        (self.samples >= 2 && self.est > 0.0).then_some(self.est)
    }
}

/// An admitted request's live state. Its LM drain and its stream update it with relaxed atomics,
/// off the admission lock; admission reads it under that lock only to decide.
#[derive(Debug, Default)]
struct Live {
    stream: bool,
    chars: Vec<usize>,
    budget: Vec<usize>,
    /// Nanoseconds after `RealTime::epoch` when admitted, plus one (0: unset).
    admitted_at: u64,
    seg: AtomicUsize,
    seg_frames: AtomicUsize,
    /// Total frames generated across all segments (tracks unsent codec backlog).
    total_frames: AtomicUsize,
    /// Nanoseconds after `RealTime::epoch` of the first audio, plus one (0: none yet).
    first_audio: AtomicU64,
    /// Audio sent to the client, seconds (f64 bits).
    audio_s: AtomicU64,
    /// Leading silence trimmed by onset-trim (decoded by codec, not played), seconds (f64 bits).
    trimmed_s: AtomicU64,
    /// Last audio milliseconds credited into `RealTime::codec_delivered_ms`.
    credited_ms: AtomicU64,
    lm_done: AtomicBool,
    /// Step sampling: when the current sample started (as `first_audio`), and frames since.
    sample_at: AtomicU64,
    since_sample: AtomicUsize,
}

impl Live {
    /// A segment past its projection is running on toward its budget.
    fn remaining_frames(&self, fpc: Option<f64>) -> f64 {
        if self.lm_done.load(Relaxed) {
            return 0.0;
        }
        let k = self.seg.load(Relaxed);
        let seg = |i: usize| projected(self.chars[i], self.budget[i], fpc);
        let done = self.seg_frames.load(Relaxed) as f64;
        let cur = match self.chars.get(k) {
            None => 0.0,
            Some(_) if done < seg(k) => seg(k) - done,
            Some(_) => (self.budget[k] as f64 - done).max(1.0),
        };
        cur + (k + 1..self.chars.len()).map(seg).sum::<f64>()
    }

    /// Unplayed audio at the client beyond the guard (and a join's reserve with segments to go);
    /// `None` before the first audio.
    fn lead(&self, epoch: Instant, now: Instant) -> Option<f64> {
        let first = self.first_audio.load(Relaxed).checked_sub(1)?;
        let played = now.saturating_duration_since(epoch).as_secs_f64() - first as f64 * 1e-9;
        let join = if self.seg.load(Relaxed) + 1 < self.chars.len() {
            JOIN_S
        } else {
            0.0
        };
        Some(f64::from_bits(self.audio_s.load(Relaxed)) - played - GUARD_S - join)
    }

    /// Unplayed audio currently buffered at the client (seconds); `None` before audio is sent.
    fn buffered(&self, epoch: Instant, now: Instant) -> Option<f64> {
        let first = self.first_audio.load(Relaxed).checked_sub(1)?;
        let audio = f64::from_bits(self.audio_s.load(Relaxed));
        if audio <= 0.0 {
            return None;
        }
        let played = now.saturating_duration_since(epoch).as_secs_f64() - first as f64 * 1e-9;
        Some(audio - played)
    }

    /// Seconds elapsed since admission while still awaiting first audio; `None` once audio starts
    /// or when admission time was not recorded.
    fn admitted_wait(&self, epoch: Instant, now: Instant) -> Option<f64> {
        if self.first_audio.load(Relaxed) != 0 {
            return None;
        }
        let admitted = self.admitted_at.checked_sub(1)?;
        let elapsed = now.saturating_duration_since(epoch).as_secs_f64() - admitted as f64 * 1e-9;
        Some(elapsed.max(0.0))
    }
}

struct Inner {
    next: u64,
    active: Vec<(u64, Arc<Live>)>,
    /// Arrival-ordered wait queue with per-waiter notifier so only the queue head wakes.
    queue: VecDeque<(u64, Arc<tokio::sync::Notify>)>,
    fit: StepFit,
    fpc: Fpc,
    codec: CodecRate,
}

impl Inner {
    /// Seconds per frame at `width` generating requests; `None` before any sample.
    fn frame_s(&self, width: usize, frame_codes: f64) -> Option<f64> {
        self.fit.predict(width as f64).map(|s| s * frame_codes)
    }

    fn wake_head(&self) {
        if let Some((_, notify)) = self.queue.front() {
            notify.notify_one();
        }
    }

    /// Aggregate audio seconds already generated by LM across active streams awaiting codec output.
    fn total_unsent_s(&self, audio_per_frame: f64) -> f64 {
        self.active
            .iter()
            .map(|(_, s)| {
                let gen = s.total_frames.load(Relaxed) as f64 * audio_per_frame;
                let decoded = f64::from_bits(s.audio_s.load(Relaxed))
                    + f64::from_bits(s.trimmed_s.load(Relaxed));
                (gen - decoded).max(0.0)
            })
            .sum()
    }
}

/// What a request will generate: whether it plays as it generates, and per segment its
/// characters and frame budget.
#[derive(Clone, Debug)]
pub struct Need {
    pub stream: bool,
    pub chars: Vec<usize>,
    pub budget: Vec<usize>,
}

pub struct RealTime {
    inner: Mutex<Inner>,
    /// Admitted requests still generating.
    width: AtomicUsize,
    /// Cumulative audio milliseconds delivered by the codec across all streams (lock-free).
    codec_delivered_ms: AtomicU64,
    epoch: Instant,
    /// Seconds of audio per codec frame.
    audio_per_frame: f64,
    frame_codes: f64,
    enabled: bool,
    wait: Duration,
}

/// The admission rule: whether one more generating request stays within `RAMP_WIDTH` of the
/// widest measured width and keeps every playing stream, and the new request itself after at most
/// [`MAX_HOLD_S`] of held first audio, ahead of playback.
fn fits(inner: &Inner, width: usize, need: &Need, rt: (f64, f64, Instant), now: Instant) -> bool {
    let (audio_per_frame, frame_codes, epoch) = rt;
    if inner.active.is_empty() {
        return true;
    }
    let a = audio_per_frame;
    // Even when LM decode stays faster than real time (`p <= a`), downstream mux/prefill/codec
    // saturation can starve playing streams or pile up unstarted requests.
    let mut unstarted = 0usize;
    let mut max_unstarted_wait = 0.0f64;
    let mut total_unsent_s = 0.0f64;
    for (_, s) in &inner.active {
        let audio = f64::from_bits(s.audio_s.load(Relaxed));
        let decoded = audio + f64::from_bits(s.trimmed_s.load(Relaxed));
        let unsent = (s.total_frames.load(Relaxed) as f64 * a - decoded).max(0.0);
        total_unsent_s += unsent;
        if !s.stream {
            continue;
        }
        if let Some(buf) = s.buffered(epoch, now) {
            if buf <= 0.0
                || (audio > GUARD_S + a
                    && buf < GUARD_S
                    && (!s.lm_done.load(Relaxed) || unsent > a))
            {
                return false;
            }
        } else if let Some(wait_s) = s.admitted_wait(epoch, now) {
            unstarted += 1;
            max_unstarted_wait = max_unstarted_wait.max(wait_s);
        }
    }
    if unstarted >= RAMP_WIDTH && max_unstarted_wait >= GUARD_S {
        return false;
    }
    if total_unsent_s >= CODEC_BUSY_UNSENT_S {
        if let Some(rate) = inner.codec.rate() {
            if total_unsent_s / rate > CODEC_DRAIN_GUARD_S {
                return false;
            }
        }
    }
    if width == 0 {
        return true;
    }
    if width + 1 > inner.fit.explored() + RAMP_WIDTH {
        return false;
    }
    let Some(p) = inner.frame_s(width + 1, frame_codes) else {
        return true;
    };
    if p <= a {
        return true;
    }
    let fpc = inner.fpc.high();
    for (_, s) in inner
        .active
        .iter()
        .filter(|(_, s)| s.stream && !s.lm_done.load(Relaxed))
    {
        let Some(lead) = s.lead(epoch, now) else {
            continue;
        };
        if s.remaining_frames(fpc) * (p - a) > lead {
            return false;
        }
    }
    let frames: f64 = need
        .chars
        .iter()
        .zip(&need.budget)
        .map(|(&c, &b)| projected(c, b, fpc))
        .sum();
    !need.stream || frames * (p - a) <= MAX_HOLD_S * a / p
}

impl RealTime {
    pub fn new(audio_per_frame: f64, frame_codes: usize) -> Arc<Self> {
        let rt = crate::config::RuntimeConfig::get();
        Self::with(
            audio_per_frame,
            frame_codes,
            rt.tts_realtime,
            Duration::from_millis(rt.tts_admit_wait_ms),
        )
    }

    fn with(audio_per_frame: f64, frame_codes: usize, enabled: bool, wait: Duration) -> Arc<Self> {
        Arc::new(RealTime {
            inner: Mutex::new(Inner {
                next: 0,
                active: Vec::new(),
                queue: VecDeque::new(),
                fit: StepFit::default(),
                fpc: Fpc::default(),
                codec: CodecRate::default(),
            }),
            width: AtomicUsize::new(0),
            codec_delivered_ms: AtomicU64::new(0),
            epoch: Instant::now(),
            audio_per_frame,
            frame_codes: frame_codes as f64,
            enabled,
            wait,
        })
    }

    fn since_epoch(&self, t: Instant) -> u64 {
        t.saturating_duration_since(self.epoch).as_nanos() as u64 + 1
    }

    /// Wait in arrival order for admission; `Err` is the `Retry-After` of a refusal. Disabled,
    /// every request is admitted at once and nothing is tracked.
    pub async fn admit(self: &Arc<Self>, need: Need) -> Result<Ticket, Duration> {
        let live = |need: Need, admitted_at: u64| {
            Arc::new(Live {
                stream: need.stream,
                chars: need.chars,
                budget: need.budget,
                admitted_at,
                ..Live::default()
            })
        };
        if !self.enabled {
            return Ok(Ticket {
                rt: Arc::clone(self),
                id: 0,
                live: live(need, 0),
            });
        }
        let notify = Arc::new(tokio::sync::Notify::new());
        let id = {
            let mut g = self.inner.lock();
            g.next += 1;
            let id = g.next;
            g.queue.push_back((id, Arc::clone(&notify)));
            id
        };
        // A request dropped while it waits (client gone) leaves the queue with it.
        let mut queued = Queued {
            rt: self,
            id,
            armed: true,
        };
        let deadline = Instant::now() + self.wait;
        loop {
            let notified = notify.notified();
            let now = Instant::now();
            let head;
            {
                let mut g = self.inner.lock();
                head = g.queue.front().is_some_and(|(q, _)| *q == id);
                if head {
                    let unsent_s = g.total_unsent_s(self.audio_per_frame);
                    g.codec
                        .observe(now, self.codec_delivered_ms.load(Relaxed), unsent_s);
                }
                let width = self.width.load(Relaxed);
                if head
                    && fits(
                        &g,
                        width,
                        &need,
                        (self.audio_per_frame, self.frame_codes, self.epoch),
                        now,
                    )
                {
                    g.queue.pop_front();
                    queued.armed = false;
                    let l = live(need, self.since_epoch(now));
                    g.active.push((id, Arc::clone(&l)));
                    self.width.fetch_add(1, Relaxed);
                    g.wake_head();
                    return Ok(Ticket {
                        rt: Arc::clone(self),
                        id,
                        live: l,
                    });
                }
                if now >= deadline {
                    let retry = self.retry_after(&g);
                    tracing::debug!(
                        retry_s = retry.as_secs(),
                        "tts: admission wait exceeded; refusing"
                    );
                    return Err(retry);
                }
            }
            let rem = deadline.saturating_duration_since(now);
            let poll = if head {
                rem.min(Duration::from_millis(20))
            } else {
                rem
            };
            let _ = tokio::time::timeout(poll, notified).await;
        }
    }

    /// Until the soonest generating request is projected to finish, 1..=30 s.
    fn retry_after(&self, g: &Inner) -> Duration {
        let p = g
            .frame_s(self.width.load(Relaxed), self.frame_codes)
            .unwrap_or(self.audio_per_frame);
        let fpc = g.fpc.high();
        let soonest = g
            .active
            .iter()
            .map(|(_, s)| s.remaining_frames(fpc) * p)
            .filter(|&t| t > 0.0)
            .fold(f64::INFINITY, f64::min);
        if soonest.is_finite() {
            Duration::from_secs(soonest.ceil().clamp(1.0, 30.0) as u64)
        } else {
            Duration::from_secs(1)
        }
    }
}

struct Queued<'a> {
    rt: &'a RealTime,
    id: u64,
    armed: bool,
}

impl Drop for Queued<'_> {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        let mut g = self.rt.inner.lock();
        let len = g.queue.len();
        g.queue.retain(|(q, _)| *q != self.id);
        if g.queue.len() != len {
            g.wake_head();
        }
    }
}

/// An admitted request's seat; dropping it frees the seat. Every per-frame call is O(1) on the
/// request's own atomics; only a step sample (every `SAMPLE_FRAMES` frames) takes the lock.
pub struct Ticket {
    rt: Arc<RealTime>,
    /// 0: admission disabled, nothing tracked.
    id: u64,
    live: Arc<Live>,
}

impl Ticket {
    fn tracked(&self) -> bool {
        self.id != 0
    }

    /// Segment `k` starts generating (its prefill is not a decode-step sample). If `k` is a retry
    /// of the current segment, discard the retried attempt's frames from `total_frames`.
    pub fn segment(&self, k: usize) {
        if !self.tracked() {
            return;
        }
        let l = &self.live;
        let prev_k = l.seg.swap(k, Relaxed);
        let prev_frames = l.seg_frames.swap(0, Relaxed);
        if prev_k == k && prev_frames > 0 {
            let _ = l.total_frames.try_update(Relaxed, Relaxed, |cur| {
                Some(cur.saturating_sub(prev_frames))
            });
        }
        l.sample_at.store(0, Relaxed);
        l.since_sample.store(0, Relaxed);
    }

    /// One more frame generated.
    pub fn frame(&self) {
        if !self.tracked() {
            return;
        }
        let l = &self.live;
        l.seg_frames.fetch_add(1, Relaxed);
        l.total_frames.fetch_add(1, Relaxed);
        let now = Instant::now();
        let at = l.sample_at.load(Relaxed);
        if at == 0 {
            l.sample_at.store(self.rt.since_epoch(now), Relaxed);
            return;
        }
        if l.since_sample.fetch_add(1, Relaxed) + 1 < SAMPLE_FRAMES {
            return;
        }
        let t = self.rt.since_epoch(now);
        l.sample_at.store(t, Relaxed);
        l.since_sample.store(0, Relaxed);
        let step =
            t.saturating_sub(at) as f64 * 1e-9 / (SAMPLE_FRAMES as f64 * self.rt.frame_codes);
        let width = self.rt.width.load(Relaxed);
        self.rt.inner.lock().fit.add(width as f64, step);
    }

    /// The current segment ended: it teaches frames per character.
    pub fn segment_done(&self) {
        if !self.tracked() {
            return;
        }
        let l = &self.live;
        let (k, frames) = (l.seg.load(Relaxed), l.seg_frames.load(Relaxed));
        if let Some(&chars) = l.chars.get(k).filter(|&&c| c > 0 && frames > 0) {
            self.rt.inner.lock().fpc.add(frames as f64 / chars as f64);
        }
    }

    /// Every segment has generated: no longer part of the decode width.
    pub fn lm_done(&self) {
        if self.tracked() && !self.live.lm_done.swap(true, Relaxed) {
            self.rt.width.fetch_sub(1, Relaxed);
            self.rt.inner.lock().wake_head();
        }
    }

    /// Audio sent to the client so far, seconds.
    pub fn sent(&self, audio_s: f64) {
        if self.tracked() {
            self.live.audio_s.store(audio_s.to_bits(), Relaxed);
            if audio_s > 0.0 {
                let ms = (audio_s * 1e3) as u64;
                let prev = self.live.credited_ms.fetch_max(ms, Relaxed);
                if ms > prev {
                    self.rt.codec_delivered_ms.fetch_add(ms - prev, Relaxed);
                }
            }
        }
    }

    /// Leading silence trimmed by onset trim (already decoded by the codec, never played), seconds.
    pub fn trimmed(&self, trimmed_s: f64) {
        if self.tracked() && trimmed_s >= 0.0 {
            self.live.trimmed_s.store(trimmed_s.to_bits(), Relaxed);
        }
    }

    pub fn first_audio(&self) {
        if self.tracked() {
            let t = self.rt.since_epoch(Instant::now());
            if self
                .live
                .first_audio
                .compare_exchange(0, t, Relaxed, Relaxed)
                .is_ok()
            {
                self.rt.inner.lock().wake_head();
            }
        }
    }

    /// Frames this request is projected still to generate (0 when admission is off).
    pub fn remaining_frames(&self) -> f64 {
        if !self.tracked() {
            return 0.0;
        }
        let fpc = self.rt.inner.lock().fpc.high();
        self.live.remaining_frames(fpc)
    }
}

impl Drop for Ticket {
    fn drop(&mut self) {
        if !self.tracked() {
            return;
        }
        if !self.live.lm_done.swap(true, Relaxed) {
            self.rt.width.fetch_sub(1, Relaxed);
        }
        let mut g = self.rt.inner.lock();
        g.active.retain(|(id, _)| *id != self.id);
        g.wake_head();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const A: f64 = 2048.0 / 24000.0;

    fn inner(step_at: impl Fn(f64) -> f64) -> Inner {
        let mut fit = StepFit::default();
        for i in 0..2000 {
            let w = (1 + i % 48) as f64;
            fit.add(w, step_at(w));
        }
        let mut fpc = Fpc::default();
        for _ in 0..FPC_MIN_SAMPLES {
            fpc.add(1.0);
        }
        Inner {
            next: 0,
            active: Vec::new(),
            queue: VecDeque::new(),
            fit,
            fpc,
            codec: CodecRate::default(),
        }
    }

    /// A request whose budget (2 frames per character) never binds the 1.0 learnt rate.
    fn need(stream: bool, chars: Vec<usize>) -> Need {
        Need {
            stream,
            budget: chars.iter().map(|c| 2 * c).collect(),
            chars,
        }
    }

    fn live(chars: Vec<usize>, budget: Vec<usize>, frames: usize) -> Live {
        Live {
            stream: true,
            chars,
            budget,
            seg_frames: AtomicUsize::new(frames),
            ..Live::default()
        }
    }

    struct Bench {
        inner: Inner,
        epoch: Instant,
        now: Instant,
    }

    impl Bench {
        fn new(step_at: impl Fn(f64) -> f64) -> Self {
            let epoch = Instant::now();
            Bench {
                inner: inner(step_at),
                epoch,
                now: epoch + Duration::from_secs(100),
            }
        }

        /// A stream that generated `frames` (all sent) and has played `played_s`.
        fn play(&mut self, chars: usize, frames: usize, played_s: f64) -> Arc<Live> {
            let l = live(vec![chars], vec![2 * chars], frames);
            l.audio_s.store((frames as f64 * A).to_bits(), Relaxed);
            let first = (self.now - Duration::from_secs_f64(played_s))
                .saturating_duration_since(self.epoch)
                .as_nanos() as u64
                + 1;
            l.first_audio.store(first, Relaxed);
            let l = Arc::new(l);
            self.inner
                .active
                .push((self.inner.active.len() as u64 + 1, Arc::clone(&l)));
            l
        }

        fn width(&self) -> usize {
            self.inner
                .active
                .iter()
                .filter(|(_, l)| !l.lm_done.load(Relaxed))
                .count()
        }

        fn fits(&self, need: &Need) -> bool {
            fits(
                &self.inner,
                self.width(),
                need,
                (A, 7.0, self.epoch),
                self.now,
            )
        }
    }

    /// The L40S Orpheus step: 8.96 ms at B=1, 13.81 at B=32.
    fn l40s(w: f64) -> f64 {
        (8.96 + (w - 1.0) * (13.81 - 8.96) / 31.0) * 1e-3
    }

    #[test]
    fn fit_recovers_a_linear_step_and_falls_back_to_the_prior() {
        let i = inner(l40s);
        for w in [1.0, 16.0, 40.0] {
            assert!((i.fit.predict(w).unwrap() - l40s(w)).abs() < 1e-4, "w={w}");
        }
        let mut one = StepFit::default();
        assert_eq!(one.predict(2.0), None);
        for _ in 0..100 {
            one.add(4.0, 0.010);
        }
        let p = one.predict(5.0).unwrap();
        assert!(p > 0.010 && p < 0.0102, "{p}");
    }

    /// Past a ladder rung the step jumps: once a width there is measured, no wider prediction
    /// falls back to the line below it.
    #[test]
    fn fit_never_predicts_below_a_measured_rung() {
        let rung = |w: f64| if w <= 32.0 { l40s(w) } else { 18.5e-3 };
        let mut f = StepFit::default();
        for i in 0..2000 {
            f.add((1 + i % 32) as f64, rung((1 + i % 32) as f64));
        }
        assert!(f.predict(34.0).unwrap() < 15e-3, "unseen: the line");
        assert_eq!(f.explored(), 32);
        for _ in 0..WIDTH_MIN_SAMPLES {
            f.add(33.0, rung(33.0));
        }
        assert!(f.predict(33.0).unwrap() >= 18.4e-3 && f.predict(40.0).unwrap() >= 18.4e-3);
        assert!(
            f.predict(16.0).unwrap() < 12e-3,
            "narrower widths keep their own step"
        );
    }

    #[test]
    fn segments_project_at_the_tail_capped_by_their_budget() {
        let mut f = Fpc::default();
        assert_eq!(
            projected(100, 180, f.high()),
            180.0,
            "no samples: the budget"
        );
        // Orpheus-like: 85% speak at ~1.1 frames per character, 15% run to the 1.8 budget.
        for i in 0..200 {
            f.add(if i % 20 < 3 { 1.8 } else { 1.1 });
        }
        assert_eq!(f.high(), Some(1.8));
        assert_eq!(projected(100, 180, f.high()), 180.0);
        assert_eq!(projected(100, 150, f.high()), 150.0);
        let mut v = Fpc::default();
        for i in 0..200 {
            v.add(0.7 + 0.001 * (i % 100) as f64);
        }
        assert!((projected(100, 130, v.high()) - 79.5).abs() < 0.6);
        // A segment past its projection runs on toward its budget.
        let a = live(vec![100, 50], vec![180, 90], 120);
        assert_eq!(a.remaining_frames(Some(1.0)), 60.0 + 50.0);
        assert_eq!(a.remaining_frames(None), 60.0 + 90.0);
    }

    #[test]
    fn admits_freely_while_the_step_stays_real_time() {
        let mut b = Bench::new(l40s);
        // 7 x 11.5 ms = 80 ms < 85 ms a frame: real time at width 17 whatever the backlog.
        for _ in 0..16 {
            b.play(2000, 10, 0.5);
        }
        assert!(b.fits(&need(true, vec![2000])));
    }

    #[test]
    fn a_stream_without_lead_blocks_widening_past_real_time() {
        let mut b = Bench::new(l40s);
        let short = need(true, vec![40]);
        for _ in 0..24 {
            // Plenty of lead: generated 100 frames (8.5 s), played 2 s, 60 frames to go.
            b.play(160, 100, 2.0);
        }
        assert!(b.fits(&short), "every stream is far ahead");
        // One long stream barely ahead: 30 frames banked, 2.4 s played, 1500 frames to go.
        let long = b.play(1530, 30, 2.4);
        assert!(!b.fits(&short));
        // A whole (non-playing) request is held back by the same stream.
        assert!(!b.fits(&need(false, vec![40])));
        // Finished generating: no longer constrained, no longer in the width.
        long.lm_done.store(true, Relaxed);
        assert!(b.fits(&short));
    }

    #[test]
    fn a_long_new_stream_waits_for_a_real_time_width() {
        let mut b = Bench::new(l40s);
        for _ in 0..30 {
            b.play(160, 100, 2.0);
        }
        assert!(b.fits(&need(true, vec![40])));
        assert!(!b.fits(&need(true, vec![150; 10])));
        b.inner.active.truncate(8);
        assert!(b.fits(&need(true, vec![150; 10])));
    }

    /// Cold (no step sample yet) a burst is admitted only `RAMP_WIDTH` wide, and later only
    /// `RAMP_WIDTH` past the widest width whose step has been measured.
    #[tokio::test(flavor = "current_thread")]
    async fn a_cold_burst_does_not_overshoot() {
        let rt = RealTime::with(A, 7, true, Duration::from_millis(30));
        let mut held = Vec::new();
        while let Ok(t) = rt.admit(need(false, vec![40])).await {
            held.push(t);
            assert!(held.len() <= 64);
        }
        assert_eq!(held.len(), RAMP_WIDTH);
        // The step measured up to width 8 (real time there): 8 more may join.
        {
            let mut g = rt.inner.lock();
            for w in 1..=RAMP_WIDTH {
                for _ in 0..WIDTH_MIN_SAMPLES {
                    g.fit.add(w as f64, l40s(w as f64));
                }
            }
        }
        while let Ok(t) = rt.admit(need(false, vec![40])).await {
            held.push(t);
            assert!(held.len() <= 64);
        }
        assert_eq!(held.len(), 2 * RAMP_WIDTH);
    }

    #[tokio::test(flavor = "current_thread")]
    async fn waits_in_order_then_refuses_with_retry_after() {
        let rt = RealTime::with(A, 7, true, Duration::from_millis(100));
        rt.inner.lock().fit = inner(l40s).fit;
        let blocker = rt.admit(need(true, vec![1530])).await.unwrap();
        blocker.sent(30.0 * A);
        blocker.first_audio();
        // Whole requests widen the step freely while it stays real time, then until the blocker's
        // lead no longer covers its deficit; the next waits out the bound and is refused.
        let mut held = Vec::new();
        let retry = loop {
            match rt.admit(need(false, vec![40])).await {
                Ok(t) => held.push(t),
                Err(retry) => break retry,
            }
            assert!(held.len() < 64);
        };
        assert!((16..40).contains(&held.len()), "{}", held.len());
        assert!(retry >= Duration::from_secs(1) && retry <= Duration::from_secs(30));
        assert!(rt.inner.lock().queue.is_empty());
        drop(held);
        drop(blocker);
        assert!(rt.inner.lock().active.is_empty() && rt.width.load(Relaxed) == 0);
        let next = rt.admit(need(true, vec![1530])).await;
        assert!(next.is_ok() && rt.inner.lock().active.len() == 1);
    }

    /// A waiter whose request is dropped (client gone) does not hold the queue head.
    #[tokio::test(flavor = "current_thread")]
    async fn a_dropped_waiter_leaves_the_queue() {
        let rt = RealTime::with(A, 7, true, Duration::from_secs(60));
        rt.inner.lock().fit = inner(l40s).fit;
        let blocker = rt.admit(need(true, vec![1530])).await.unwrap();
        blocker.first_audio();
        let mut held = Vec::new();
        for _ in 0..40 {
            let r =
                tokio::time::timeout(Duration::from_millis(50), rt.admit(need(false, vec![40])))
                    .await;
            match r {
                Ok(t) => held.push(t.unwrap()),
                Err(_) => break,
            }
        }
        assert!(held.len() < 40, "the blocker never filled");
        assert!(
            rt.inner.lock().queue.is_empty(),
            "the timed-out waiter left the queue"
        );
        drop(held);
        assert!(rt.admit(need(false, vec![40])).await.is_ok());
    }

    /// Disabled: everything is admitted and nothing is tracked.
    #[tokio::test(flavor = "current_thread")]
    async fn disabled_admits_all_and_tracks_nothing() {
        let rt = RealTime::with(A, 7, false, Duration::from_millis(10));
        let held: Vec<_> =
            futures::future::join_all((0..100).map(|_| rt.admit(need(true, vec![1000])))).await;
        assert!(held.iter().all(Result::is_ok));
        let t = held[0].as_ref().unwrap();
        t.frame();
        t.sent(1.0);
        assert!(
            rt.inner.lock().active.is_empty()
                && rt.width.load(Relaxed) == 0
                && t.remaining_frames() == 0.0
        );
    }

    /// The per-frame path stays O(1): its cost does not grow with the number of streams.
    #[tokio::test(flavor = "current_thread")]
    async fn per_frame_cost_is_flat_in_width() {
        let rt = RealTime::with(A, 7, true, Duration::from_millis(10));
        {
            let mut g = rt.inner.lock();
            for w in 1..=128 {
                for _ in 0..WIDTH_MIN_SAMPLES {
                    g.fit.add(w as f64, 1e-4);
                }
            }
        }
        let mut held = Vec::new();
        for _ in 0..128 {
            held.push(rt.admit(need(false, vec![100])).await.unwrap());
        }
        let per_frame = |n: usize| {
            let t0 = Instant::now();
            for i in 0..20_000 {
                held[i % n].frame();
            }
            t0.elapsed().as_secs_f64() / 20_000.0
        };
        let (narrow, wide) = (per_frame(2), per_frame(128));
        assert!(
            wide < 4.0 * narrow + 2e-6,
            "{narrow:e} vs {wide:e} s per frame"
        );
        eprintln!(
            "per-frame bookkeeping: {:.0} ns (2 streams) / {:.0} ns (128 streams)",
            narrow * 1e9,
            wide * 1e9
        );
    }

    #[test]
    fn codec_backlog_blocks_admission_even_when_lm_is_faster_than_realtime() {
        // Fast LM (1 ms/step << 85 ms/frame): `p <= a` holds at every width.
        let mut b = Bench::new(|_| 1e-3);
        let s = b.play(100, 10, 0.70); // audio_s = 0.853 s, played = 0.70 s -> buf = 0.153 s < GUARD_S
        s.total_frames.store(40, Relaxed); // 30 frames still queued in codec
        s.lm_done.store(true, Relaxed);
        assert!(
            !b.fits(&need(true, vec![40])),
            "codec-draining stream below GUARD_S must block new admissions"
        );
        // Once codec delivers more audio so buffer exceeds GUARD_S, admission resumes.
        s.audio_s.store((20.0 * A).to_bits(), Relaxed);
        assert!(b.fits(&need(true, vec![40])));
        // Even if a stream has only sent its initial short chunk, actively underrunning (buf <= 0)
        // must still block.
        let short = b.play(40, 2, 0.20); // audio_s = 0.171 s, played = 0.20 s -> buf < 0
        assert!(!b.fits(&need(true, vec![40])));
        short.audio_s.store((6.0 * A).to_bits(), Relaxed);
        assert!(b.fits(&need(true, vec![40])));
    }

    #[tokio::test(flavor = "current_thread")]
    async fn unstarted_first_audio_backlog_blocks_and_sheds_with_retry_after() {
        let rt = RealTime::with(A, 1, true, Duration::from_millis(60));
        {
            let mut g = rt.inner.lock();
            for w in 1..=64 {
                for _ in 0..WIDTH_MIN_SAMPLES {
                    g.fit.add(w as f64, 4e-3); // 4 ms << 85 ms
                }
            }
        }
        // Admit RAMP_WIDTH streaming requests that never emit first_audio and let them age past
        // GUARD_S to simulate prefill/mux/codec saturation.
        let mut held = Vec::new();
        for _ in 0..RAMP_WIDTH {
            held.push(rt.admit(need(true, vec![40])).await.unwrap());
        }
        tokio::time::sleep(Duration::from_millis((GUARD_S * 1e3) as u64 + 30)).await;
        // Admission must now refuse with Retry-After rather than admitting unboundedly.
        let err = rt.admit(need(true, vec![40])).await.err();
        assert!(
            err.is_some(),
            "expected 429 refusal under unstarted backlog"
        );
        let retry = err.unwrap();
        assert!(retry >= Duration::from_secs(1) && retry <= Duration::from_secs(30));
        // Once one stream emits first audio (unstarted drops below RAMP_WIDTH), admission resumes.
        held[0].first_audio();
        assert!(rt.admit(need(true, vec![40])).await.is_ok());
        drop(held);
    }

    #[test]
    fn proactive_codec_drain_rate_blocks_before_streams_stall() {
        let mut b = Bench::new(|_| 1e-3); // fast LM: p << a
        let t0 = b.epoch;
        // Teach codec throughput = 100 audio-s / wall-s across two busy windows.
        b.inner.codec.observe(t0, 0, 20.0);
        b.inner
            .codec
            .observe(t0 + Duration::from_millis(250), 25_000, 20.0);
        b.inner
            .codec
            .observe(t0 + Duration::from_millis(500), 50_000, 20.0);
        assert!(
            (b.inner.codec.rate().unwrap() - 100.0).abs() < 1.0,
            "{:?}",
            b.inner.codec
        );
        // 30 playing streams each have healthy buffer (audio_s = 1.7s, played = 0.2s -> buf = 1.5s),
        // but 60 frames (~5.1 s) total generated -> ~3.4 s unsent each = 102 s total unsent
        // -> drain = 102 / 100 = 1.02 s > CODEC_DRAIN_GUARD_S (0.50 s) -> must proactively block!
        let mut streams = Vec::new();
        for _ in 0..30 {
            let s = b.play(100, 20, 0.2);
            s.total_frames.store(60, Relaxed);
            streams.push(s);
        }
        assert!(
            !b.fits(&need(true, vec![40])),
            "proactive codec drain guard must block before playing streams stall"
        );
        // Once codec drains backlog down to ~0.34 s each (10.2 s / 100 = 0.10 s < 0.50 s), admit.
        for s in &streams {
            s.audio_s.store((56.0 * A).to_bits(), Relaxed);
        }
        assert!(b.fits(&need(true, vec![40])));
    }

    #[test]
    fn non_busy_low_rps_warmup_never_chokes_codec_rate() {
        let mut c = CodecRate::default();
        let t0 = Instant::now();
        // Low-RPS warmup (unsent < CODEC_BUSY_UNSENT_S) must not establish a low rate estimate.
        c.observe(t0, 0, 0.2);
        c.observe(t0 + Duration::from_millis(300), 500, 0.2);
        c.observe(t0 + Duration::from_millis(600), 1200, 0.2);
        assert_eq!(
            c.rate(),
            None,
            "non-busy traffic must not poison codec rate"
        );
        // Stale idle gap (> CODEC_STALE_DT_S) must reset rather than dragging rate down.
        c.observe(t0 + Duration::from_secs(5), 2_000, 10.0);
        assert_eq!(c.rate(), None);
        c.observe(
            t0 + Duration::from_secs(5) + Duration::from_millis(250),
            27_000,
            10.0,
        );
        c.observe(
            t0 + Duration::from_secs(5) + Duration::from_millis(500),
            52_000,
            10.0,
        );
        assert!((c.rate().unwrap() - 100.0).abs() < 1.0);
    }
}
