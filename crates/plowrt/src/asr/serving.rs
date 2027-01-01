use axum::{
    extract::{
        ws::{Message, WebSocket, WebSocketUpgrade},
        DefaultBodyLimit, Multipart, State,
    },
    http::StatusCode,
    response::{IntoResponse, Response},
    routing::{get, post},
    Json, Router,
};
use serde_json::json;
use std::collections::{HashMap, VecDeque};
use std::sync::{
    atomic::{AtomicBool, AtomicUsize, Ordering},
    Arc,
};
use std::time::{Duration, Instant};
use tokio::sync::{mpsc, oneshot, watch, OwnedSemaphorePermit, Semaphore};

use super::{
    endpoint::{EndpointConfig, Endpointer, Segment},
    frontend::{
        decode_wav, decode_wav_chunk, decode_wav_within, AudioError, Resampler, MAX_SAMPLES,
        SAMPLE_RATE,
    },
    vad::{speech_samples, speech_segments},
    FinalizationPolicy, StreamPush, Transcriber, Transcript, TranscriptionInput,
};
use crate::serve::session::RequestIds;

mod listen;
mod realtime;
#[cfg(feature = "cuda")]
mod shared;
#[cfg(feature = "cuda")]
pub(crate) use shared::is_audio_lm;
#[cfg(feature = "cuda")]
pub use shared::{bind, preload, release};

#[cfg(not(feature = "cuda"))]
pub(crate) fn is_audio_lm(_dir: &std::path::Path) -> crate::Result<bool> {
    Ok(false)
}

#[cfg(not(feature = "cuda"))]
pub fn bind(_state: &crate::serve::AppState, _slug: &str) -> crate::Result<()> {
    Ok(())
}
#[cfg(not(feature = "cuda"))]
pub fn preload(_state: &crate::serve::AppState, _slug: &str) -> crate::Result<()> {
    Ok(())
}
#[cfg(not(feature = "cuda"))]
pub fn release(_dir: &std::path::Path, _device: u8) {}

const BATCH_FORMATION_WINDOW: Duration = Duration::from_millis(1);
const ADAPTIVE_UPLOAD_COALESCE_MAX: Duration = Duration::from_micros(500);
const ADAPTIVE_UPLOAD_COALESCE_IDLE: Duration = Duration::from_micros(150);
const ADAPTIVE_STREAM_COALESCE_MAX: Duration = Duration::from_micros(300);
const ADAPTIVE_STREAM_COALESCE_IDLE: Duration = Duration::from_micros(100);
const ADAPTIVE_STREAM_COALESCE_BUSY_MAX: Duration = Duration::from_millis(4);
const ADAPTIVE_STREAM_COALESCE_BUSY_IDLE: Duration = Duration::from_millis(1);
const LJF_MAX_WAIT: Duration = Duration::from_millis(500);

/// HTTP `/v1/audio/transcriptions` uploads currently active in this process (including multipart
/// read and WAV decode). Lets an idle cohort mux coalesce concurrent arrivals while staying at
/// zero wait for a lone `c=1` upload.
static ACTIVE_UPLOADS: AtomicUsize = AtomicUsize::new(0);

struct ActiveUploadGuard;
impl ActiveUploadGuard {
    fn enter() -> Self {
        ACTIVE_UPLOADS.fetch_add(1, Ordering::Relaxed);
        Self
    }
}
impl Drop for ActiveUploadGuard {
    fn drop(&mut self) {
        ACTIVE_UPLOADS.fetch_sub(1, Ordering::Relaxed);
    }
}

pub struct AsrServer {
    backend: Backend,
    uploads: Arc<Semaphore>,
    sessions: Arc<Semaphore>,
    /// OpenAI Realtime transcription sessions (`/v1/realtime`): host-side VAD + per-turn submit,
    /// so they do not hold GPU KV stream slots.
    realtime_sessions: Arc<Semaphore>,
    /// Set on shutdown: new work is refused (503) and sessions still receiving audio end.
    shutdown: watch::Sender<bool>,
    /// Admission-to-answer deadline of one transcription (`--asr-request-timeout-ms`).
    request_timeout: Option<Duration>,
    /// A WebSocket stream with no audio or control message for this long ends.
    idle_timeout: Duration,
    /// Recordings sent as `append` uploads, by (model, `X-Session-Id`).
    recordings: parking_lot::Mutex<HashMap<(String, Arc<str>), Arc<tokio::sync::Mutex<Recording>>>>,
    /// `--asr-vad-packet`: `/v1/audio/vad`, the no-speech upload gate and streaming endpointing.
    vad: Option<Arc<crate::asr::vad::Vad>>,
}

/// One session's recording so far (HTTP `append` uploads), until its `final` upload.
#[derive(Default)]
struct Recording {
    samples: Vec<f32>,
    windows: Arc<parking_lot::Mutex<WindowCache>>,
    used: Option<Instant>,
    /// The last partial transcript and when the next may run (`--asr-partial-duty`).
    partial: Option<(String, Instant)>,
}

/// Recordings a process keeps at once; past it the least recently used idle one goes.
const MAX_RECORDINGS: usize = 1024;

enum Backend {
    /// `plowrt asr`: one model on a private cohort engine.
    Cohort {
        model: String,
        mux: AsrMux,
        finalization: FinalizationPolicy,
    },
    /// `plowrt serve`: any registry model with a causal audio pipeline, through its text mux.
    #[cfg(feature = "cuda")]
    Serve(Arc<crate::serve::AppState>),
}

/// Where one request's transcription runs.
#[derive(Clone)]
enum Route {
    Cohort(AsrMux),
    /// The ingress taken at routing covers the first submission (an evicting drain waits for it).
    #[cfg(feature = "cuda")]
    Shared(
        Arc<shared::SharedAsr>,
        crate::serve::mux::ModelMux,
        Arc<parking_lot::Mutex<Option<crate::serve::mux::OwnedIngress>>>,
    ),
}

/// Incremental log-mel frame cache for a growing streaming recording, populated on caller worker
/// threads in parallel with GPU execution. Keeps a bounded sliding tail in O(1) memory.
#[derive(Default)]
struct StreamMelCache {
    samples_len: usize,
    base_frame: usize,
    complete: usize,
    bins: usize,
    values: Vec<f32>,
}

/// Owned slice of precomputed streaming log-mel frames (`from_frame..from_frame + frames`)
/// attached to a single `AsrJob`.
struct OwnedStreamMel {
    from_frame: usize,
    frames: usize,
    bins: usize,
    complete: usize,
    samples_len: usize,
    values: Vec<f32>,
}

/// Incrementally extract only newly arrived streaming log-mel frames on the caller thread so
/// `PacketRnntTranscriber::stream_push_round` does not stall the GPU thread on CPU FFTs.
fn precompute_stream_mel(
    fe: &crate::asr::frontend::PacketLogMelFrontend,
    win: &Arc<parking_lot::Mutex<WindowCache>>,
    samples: &[f32],
    sample_offset: usize,
    finish: bool,
) -> Option<OwnedStreamMel> {
    /// Retain 320 frames (3.2 s) of lookback before the previous complete watermark so any
    /// subsampling overlap or in-flight partial under peak load always finds `window_start(steps) >= from_frame`.
    const LOOKBACK_FRAMES: usize = 320;
    const COMPACT_THRESHOLD_FRAMES: usize = 640;
    let total_samples = sample_offset.checked_add(samples.len())?;
    let from_frame = {
        let mut g = win.lock();
        if total_samples < g.mel.samples_len {
            g.mel.samples_len = 0;
            g.mel.base_frame = 0;
            g.mel.complete = 0;
            g.mel.values.clear();
        }
        g.mel.complete
    };
    let (extracted, new_complete) = fe
        .extract_partial_at(samples, sample_offset, from_frame)
        .ok()?;
    let bins = extracted.bins;
    if bins == 0 {
        return None;
    }
    let mut g = win.lock();
    if g.mel.complete != from_frame || (g.mel.bins != 0 && g.mel.bins != bins) {
        return None;
    }
    g.mel.bins = bins;
    let keep_from = from_frame
        .saturating_sub(LOOKBACK_FRAMES)
        .max(g.mel.base_frame);
    let prefix_lo = (keep_from - g.mel.base_frame) * bins;
    let prefix_hi = (from_frame - g.mel.base_frame) * bins;
    if finish {
        let cached_prefix = g.mel.values.get(prefix_lo..prefix_hi)?;
        let mut values = Vec::with_capacity(cached_prefix.len() + extracted.values.len());
        values.extend_from_slice(cached_prefix);
        values.extend_from_slice(&extracted.values);
        let frames = (from_frame - keep_from) + extracted.frames;
        return Some(OwnedStreamMel {
            from_frame: keep_from,
            frames,
            bins,
            complete: new_complete,
            samples_len: total_samples,
            values,
        });
    }
    let add_complete = new_complete
        .saturating_sub(from_frame)
        .min(extracted.frames);
    if add_complete > 0 {
        g.mel
            .values
            .extend_from_slice(&extracted.values[..add_complete * bins]);
        g.mel.complete = from_frame + add_complete;
    }
    g.mel.samples_len = total_samples;
    // Compact cached mel prefix once more than 3.2 s accumulates, keeping O(1) memory on long turns.
    if g.mel.complete.saturating_sub(g.mel.base_frame) > COMPACT_THRESHOLD_FRAMES {
        let new_base = g.mel.complete.saturating_sub(LOOKBACK_FRAMES);
        let drop_frames = new_base.saturating_sub(g.mel.base_frame);
        if drop_frames > 0 {
            g.mel.values.drain(..drop_frames * bins);
            g.mel.base_frame = new_base;
        }
    }
    let total_complete = g.mel.complete;
    let out_from = keep_from.max(g.mel.base_frame);
    let slice = g
        .mel
        .values
        .get((out_from - g.mel.base_frame) * bins..(total_complete - g.mel.base_frame) * bins)?;
    Some(OwnedStreamMel {
        from_frame: out_from,
        frames: total_complete - out_from,
        bins,
        complete: new_complete,
        samples_len: total_samples,
        values: slice.to_vec(),
    })
}

/// Encoder rows of a growing recording's completed attention windows, one entry per window, kept
/// for its later partial transcripts.
#[derive(Default)]
pub(crate) struct WindowCache {
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    rows: Vec<Arc<[f32]>>,
    /// The last partial's output tokens: the next partial forces all but their tail.
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    draft: Vec<u32>,
    /// Incremental complete log-mel frames extracted on request threads for batched streams.
    mel: StreamMelCache,
}

/// How one transcription runs beyond its audio.
#[derive(Default)]
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) struct AsrOpts {
    /// The answer a client waits on (a final); otherwise a revisable partial.
    pub final_pass: bool,
    /// With a session: the decoder rows are retained for, and resumed from, its requests.
    pub ids: Option<RequestIds>,
    /// A partial of a growing recording: reuse (and extend) its completed windows' encoder rows.
    /// On a final (routes with stream finals): the recording whose engine stream it ends.
    pub windows: Option<Arc<parking_lot::Mutex<WindowCache>>>,
    /// Transcript text deltas as the decoder produces them.
    pub deltas: Option<mpsc::UnboundedSender<String>>,
    /// What the session's admission reused.
    pub report: Option<crate::serve::session::Report>,
    /// Counts the request against its mux until the job is submitted (an evicting drain waits).
    #[cfg(feature = "cuda")]
    pub ingress: Option<crate::serve::mux::OwnedIngress>,
    /// Precomputed log-mel features for one-shot uploads (overlapped with GPU execution).
    pub mel: Option<crate::asr::frontend::LogMelFeatures>,
    /// Interactive realtime turn: preempts bulk uploads in `pop_next_upload` (within fairness floor).
    pub priority: bool,
    /// Global sample index of `samples[0]` when a long streaming turn compacts consumed leading PCM.
    pub sample_offset: usize,
    /// A final sent before the turn is known to be over: keep the recording's stream open.
    pub speculative: bool,
    /// Trailing silence (ms) already present at the end of a streaming turn on finalization.
    pub trailing_silence_ms: u32,
}

/// The language to transcribe again in when `detected` is outside `allowed` (names as the model's
/// packet reports them; empty = any language).
fn auto_language_retry<'a>(detected: &str, allowed: &'a [String]) -> Option<&'a str> {
    let first = allowed.first()?;
    (!allowed.iter().any(|l| l.eq_ignore_ascii_case(detected))).then_some(first.as_str())
}

impl Route {
    fn mel_frontend(&self) -> Option<Arc<crate::asr::frontend::PacketLogMelFrontend>> {
        match self {
            Route::Cohort(mux) => mux.mel_frontend.clone(),
            #[cfg(feature = "cuda")]
            Route::Shared(..) => None,
        }
    }

    /// [`Self::submit_once`], then the transcript's output policy, on a final pass:
    /// - with the client's context: once more without it when the transcript reads the context back
    ///   ([`echoes`]), loops ([`collapse_repeats`]) or overruns its token limit;
    /// - with no language named: once more in the first `--asr-auto-languages` language when the
    ///   model detected another.
    /// Then repeats are collapsed and spoken digits written as numerals (`--asr-numerals`).
    fn submit(
        &self,
        samples: Vec<f32>,
        language: Option<String>,
        context: String,
        cancel: Arc<AtomicBool>,
        opts: AsrOpts,
    ) -> Result<oneshot::Receiver<crate::Result<Transcript>>, SubmitError> {
        let config = crate::config::RuntimeConfig::get();
        let allowed: Vec<String> = config
            .asr_auto_languages
            .iter()
            .map(|l| l.trim().to_owned())
            .filter(|l| !l.is_empty())
            .collect();
        let second_pass =
            opts.final_pass && (!context.is_empty() || language.is_none() && !allowed.is_empty());
        let saved = second_pass.then(|| {
            (
                samples.clone(),
                language.clone(),
                context.clone(),
                cancel.clone(),
            )
        });
        let numerals = config.asr_numerals;
        let first = self.submit_once(samples, language, context, cancel, opts)?;
        let route = self.clone();
        let (tx, rx) = oneshot::channel();
        tokio::spawn(async move {
            let Ok(mut result) = first.await else { return };
            if let Some((samples, language, mut context, cancel)) = saved {
                let again = |language: Option<String>, context: String| {
                    let opts = AsrOpts {
                        final_pass: true,
                        ..Default::default()
                    };
                    route
                        .submit_once(samples.clone(), language, context, cancel.clone(), opts)
                        .ok()
                };
                let misled = !context.is_empty()
                    && match &result {
                        Ok(t) => echoes(&context, &t.text) || collapse_repeats(&t.text).is_some(),
                        Err(error) => error.to_string().contains("output token limit"),
                    };
                if misled {
                    tracing::debug!("ASR transcript followed its context; transcribing without it");
                    context.clear();
                    if let Some(rx) = again(language.clone(), String::new()) {
                        if let Ok(retried) = rx.await {
                            result = retried;
                        }
                    }
                }
                let detected = result.as_ref().ok().and_then(|t| t.language.clone());
                if let (None, Some(detected)) = (&language, detected) {
                    if let Some(retry) = auto_language_retry(&detected, &allowed) {
                        tracing::debug!(%detected, %retry, "ASR language outside --asr-auto-languages");
                        if let Some(rx) = again(Some(retry.to_owned()), context) {
                            if let Ok(retried) = rx.await {
                                result = retried;
                            }
                        }
                    }
                }
            }
            if let Ok(transcript) = &mut result {
                if let Some(collapsed) = collapse_repeats(&transcript.text) {
                    transcript.text = collapsed;
                }
                if numerals {
                    transcript.text =
                        crate::asr::numerals::spoken_digits_to_numerals(&transcript.text);
                }
            }
            let _ = tx.send(result);
        });
        Ok(rx)
    }

    fn submit_once(
        &self,
        samples: Vec<f32>,
        language: Option<String>,
        context: String,
        cancel: Arc<AtomicBool>,
        opts: AsrOpts,
    ) -> Result<oneshot::Receiver<crate::Result<Transcript>>, SubmitError> {
        match self {
            Route::Cohort(mux) => {
                let stream = opts.windows.as_ref().map(Arc::downgrade);
                mux.submit_with_mel(
                    samples,
                    opts.sample_offset,
                    opts.mel,
                    language,
                    context,
                    cancel,
                    opts.deltas,
                    stream,
                    opts.final_pass,
                    opts.priority,
                    opts.speculative,
                    opts.trailing_silence_ms,
                )
            }
            #[cfg(feature = "cuda")]
            Route::Shared(asr, mux, routed) => {
                let ingress = routed.lock().take().unwrap_or_else(|| mux.ingress_owned());
                let opts = AsrOpts {
                    ingress: Some(ingress),
                    ..opts
                };
                asr.submit(mux.clone(), samples, language, context, cancel, opts)
            }
        }
    }

    /// The dispatcher behind this route is leaving (out of the routing table, preempted or
    /// exited): route again.
    fn stale(&self, server: &AsrServer) -> bool {
        #[cfg(feature = "cuda")]
        if let (Route::Shared(asr, mux, _), Backend::Serve(state)) = (self, &server.backend) {
            return mux.preempted() || mux.is_closed() || state.mux(asr.key()).is_none();
        }
        let _ = server;
        false
    }

    /// Whether finals come from the session's engine stream: its partials then run as audio
    /// arrives, whether or not the client shows them.
    fn stream_finals(&self) -> bool {
        matches!(self, Route::Cohort(mux) if mux.stream_finals)
    }

    /// Approximate in-flight ASR jobs (queued + currently stepping, lock-free) for adaptive speculation.
    fn asr_in_flight(&self) -> u64 {
        match self {
            Route::Cohort(mux) => {
                mux.metrics.serving.asr.queued.load(Ordering::Relaxed)
                    + mux.metrics.serving.asr.running.load(Ordering::Relaxed)
            }
            #[cfg(feature = "cuda")]
            Route::Shared(..) => 0,
        }
    }

    /// Smoothed GPU stream-round duration (us) for latency-aware speculative finalization.
    fn asr_step_us(&self) -> u64 {
        match self {
            Route::Cohort(mux) => mux.step_us.load(Ordering::Relaxed),
            #[cfg(feature = "cuda")]
            Route::Shared(..) => 0,
        }
    }

    fn stream_stride(&self) -> Option<(usize, usize)> {
        match self {
            Route::Cohort(mux) => mux.stream_stride,
            #[cfg(feature = "cuda")]
            Route::Shared(..) => None,
        }
    }

    /// Whether this route keeps session state (retained decoder rows, appended audio).
    fn sessions(&self) -> bool {
        #[cfg(feature = "cuda")]
        if matches!(self, Route::Shared(..)) {
            return true;
        }
        false
    }
}

fn words(text: &str) -> Vec<String> {
    text.split_whitespace()
        .map(|w| {
            w.chars()
                .filter(|c| c.is_alphanumeric())
                .collect::<String>()
                .to_lowercase()
        })
        .filter(|w| !w.is_empty())
        .collect()
}

/// Whether `text` reads back `context`: eight consecutive context words in it.
fn echoes(context: &str, text: &str) -> bool {
    const RUN: usize = 8;
    let context = words(context);
    let seen: std::collections::HashSet<&[String]> = context.windows(RUN).collect();
    words(text).windows(RUN).any(|w| seen.contains(w))
}

/// `text` with every phrase (one to eight words) said five or more times in a row kept once:
/// the shape of a decoder loop, not of speech. `None` when nothing repeats so.
fn collapse_repeats(text: &str) -> Option<String> {
    const TIMES: usize = 5;
    let tokens: Vec<&str> = text.split_whitespace().collect();
    let keys: Vec<String> = tokens.iter().map(|t| words(t).concat()).collect();
    let mut keep = Vec::with_capacity(tokens.len());
    let mut i = 0;
    let mut collapsed = false;
    'scan: while i < tokens.len() {
        for n in 1..=8 {
            let unit = &keys[i..(i + n).min(keys.len())];
            if unit.len() < n || unit.iter().all(String::is_empty) {
                break;
            }
            let mut times = 1;
            while keys.get(i + times * n..i + (times + 1) * n) == Some(unit) {
                times += 1;
            }
            if times >= TIMES {
                keep.extend_from_slice(&tokens[i..i + n]);
                i += times * n;
                collapsed = true;
                continue 'scan;
            }
        }
        keep.push(tokens[i]);
        i += 1;
    }
    collapsed.then(|| keep.join(" "))
}

/// Bounded job queue with condvar wakeup so the engine thread can wait with an idle timeout when
/// open streams exist (sweeping disconnected sessions and reclaiming demand-mapped VRAM) and wake
/// immediately on job submission.
struct AsrQueueState {
    buf: VecDeque<AsrJob>,
    cap: usize,
    senders: usize,
    rx_closed: bool,
    closed: bool,
}

struct AsrQueueInner {
    state: std::sync::Mutex<AsrQueueState>,
    cvar: std::sync::Condvar,
}

struct AsrQueueTx(Arc<AsrQueueInner>);

impl Clone for AsrQueueTx {
    fn clone(&self) -> Self {
        let mut g = self.0.state.lock().unwrap_or_else(|e| e.into_inner());
        g.senders += 1;
        drop(g);
        Self(self.0.clone())
    }
}

impl Drop for AsrQueueTx {
    fn drop(&mut self) {
        let mut g = self.0.state.lock().unwrap_or_else(|e| e.into_inner());
        g.senders = g.senders.saturating_sub(1);
        if g.senders == 0 {
            self.0.cvar.notify_all();
        }
    }
}

impl AsrQueueTx {
    fn try_send(&self, job: AsrJob) -> Result<(), SubmitError> {
        let mut g = self.0.state.lock().unwrap_or_else(|e| e.into_inner());
        if g.rx_closed || g.closed {
            return Err(SubmitError::Closed);
        }
        if g.buf.len() >= g.cap {
            return Err(SubmitError::Full);
        }
        g.buf.push_back(job);
        self.0.cvar.notify_one();
        Ok(())
    }

    fn close(&self) {
        let mut g = self.0.state.lock().unwrap_or_else(|e| e.into_inner());
        g.closed = true;
        self.0.cvar.notify_all();
    }

    fn is_closed(&self) -> bool {
        let g = self.0.state.lock().unwrap_or_else(|e| e.into_inner());
        g.rx_closed || g.closed
    }
}

struct AsrQueueRx(Arc<AsrQueueInner>);

enum RecvEvent {
    Job(AsrJob),
    Timeout,
    Disconnected,
}

impl Drop for AsrQueueRx {
    fn drop(&mut self) {
        let mut g = self.0.state.lock().unwrap_or_else(|e| e.into_inner());
        g.rx_closed = true;
    }
}

impl AsrQueueRx {
    fn recv(&self, timeout: Option<Duration>) -> RecvEvent {
        let mut g = self.0.state.lock().unwrap_or_else(|e| e.into_inner());
        let deadline = timeout.map(|d| Instant::now() + d);
        loop {
            if let Some(job) = g.buf.pop_front() {
                return RecvEvent::Job(job);
            }
            if g.senders == 0 || g.closed {
                return RecvEvent::Disconnected;
            }
            match deadline {
                None => {
                    g = self.0.cvar.wait(g).unwrap_or_else(|e| e.into_inner());
                }
                Some(dl) => {
                    let rem = dl.saturating_duration_since(Instant::now());
                    if rem.is_zero() {
                        return RecvEvent::Timeout;
                    }
                    let (next, _) = self
                        .0
                        .cvar
                        .wait_timeout(g, rem)
                        .unwrap_or_else(|e| e.into_inner());
                    g = next;
                }
            }
        }
    }

    fn try_recv(&self) -> Option<AsrJob> {
        self.0
            .state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .buf
            .pop_front()
    }
}

fn asr_queue(cap: usize) -> (AsrQueueTx, AsrQueueRx) {
    let inner = Arc::new(AsrQueueInner {
        state: std::sync::Mutex::new(AsrQueueState {
            buf: VecDeque::with_capacity(cap.min(1024)),
            cap: cap.max(1),
            senders: 1,
            rx_closed: false,
            closed: false,
        }),
        cvar: std::sync::Condvar::new(),
    });
    (AsrQueueTx(inner.clone()), AsrQueueRx(inner))
}

#[derive(Clone)]
struct AsrMux {
    tx: AsrQueueTx,
    metrics: Arc<crate::obs::Metrics>,
    /// The engine's batched streams: how many sessions can hold one (upload streams keep the
    /// rest), and whether they answer finals.
    stream_slots: Option<usize>,
    stream_finals: bool,
    stream_stride: Option<(usize, usize)>,
    /// Optional thread-safe log-mel frontend for overlapping feature extraction on HTTP workers.
    mel_frontend: Option<Arc<crate::asr::frontend::PacketLogMelFrontend>>,
    /// Smoothed `step_streams` GPU round duration in microseconds.
    step_us: Arc<std::sync::atomic::AtomicU64>,
}

struct AsrJob {
    metrics: Arc<crate::obs::Metrics>,
    queued_at: Instant,
    samples: Vec<f32>,
    /// Global sample index of `samples[0]` (0 for normal turns; >0 when long turns compact prefix).
    sample_offset: usize,
    mel: Option<crate::asr::frontend::LogMelFeatures>,
    stream_mel: Option<OwnedStreamMel>,
    language: Option<String>,
    context: String,
    cancel: Arc<AtomicBool>,
    respond: oneshot::Sender<crate::Result<Transcript>>,
    /// Transcript text as it grows; honoured when the job runs alone (`transcribe_streaming`).
    deltas: Option<mpsc::UnboundedSender<String>>,
    /// A partial of the recording this cache belongs to: continue its engine stream.
    stream: Option<std::sync::Weak<parking_lot::Mutex<WindowCache>>>,
    /// Interactive realtime turn: scheduled ahead of bulk uploads (under the fairness floor).
    priority: bool,
    /// A final: with `stream` (and stream finals), it ends the recording's engine stream.
    finish: bool,
    /// A final the recording may outgrow: it ends a copy of the stream where the engine has them.
    speculative: bool,
    /// Trailing silence (ms) already present at the end of the turn on a streaming final.
    trailing_silence_ms: u32,
}

/// An engine stream (`Transcriber::stream_open`) following one recording's partials; closed once
/// the recording's window cache is dropped (session or segment over).
struct OpenStream {
    key: std::sync::Weak<parking_lot::Mutex<WindowCache>>,
    id: u64,
    /// Samples of the recording already pushed.
    pushed: usize,
    /// A copy answering a speculative final: the recording's later jobs take its own stream.
    fork: bool,
}

/// Audio a final may have left to push into its stream before considering offline fallback;
/// offline fallback only triggers when the remaining unstepped lag also exceeds half the turn
/// so long live turns never throw away already-encoded prefix work under burst load.
const FINAL_STREAM_LAG: usize = 6 * SAMPLE_RATE as usize;
/// Short turns whose final arrives before any partial opened a stream still run on the batched
/// live stream path instead of stalling all live streams behind an unbatched offline pass.
const SHORT_FINAL_STREAM_MAX: usize = 2 * SAMPLE_RATE as usize;

/// Upload streams a round steps while sessions hold engine streams: scales down with active
/// session count so live streams keep low tail latency while mixed uploads stay saturated.
fn upload_lanes_beside_streams(live_streams: usize, upload_batch: usize) -> usize {
    if live_streams == 0 {
        upload_batch
    } else if live_streams <= 32 {
        32.min(upload_batch)
    } else if live_streams <= 128 {
        24.min(upload_batch)
    } else {
        16.min(upload_batch)
    }
}

/// A whole recording stepping in an engine upload stream (`Transcriber::upload_open`).
struct Upload {
    job: AsrJob,
    id: u64,
    /// Its audio went in with its first round's push.
    pushed: bool,
}

/// Opens upload streams for queued whole recordings up to `batch` stepping; the rest wait.
/// For `batch >= 4`, picks Longest-Job-First (with a `LJF_MAX_WAIT` FIFO fairness floor) so long
/// clips start early instead of draining alone as a straggler tail.
fn open_uploads(
    engine: &mut dyn Transcriber,
    uploading: &mut Vec<Upload>,
    offline: &mut VecDeque<AsrJob>,
    batch: usize,
) {
    while uploading.len() < batch {
        let Some(mut job) = pop_next_upload(offline, batch) else {
            break;
        };
        // An upload stream's push carries no prompt: refused as the offline pass refuses it.
        if !job.context.is_empty() && !engine.accepts_context() {
            finish_job(
                job,
                Err(crate::RuntimeError::Rejected(
                    crate::asr::CONTEXT_UNSUPPORTED.into(),
                )),
            );
            continue;
        }
        match engine.upload_open_with_mel_and_language(&mut job.mel, job.language.as_deref()) {
            Ok(Some(id)) => uploading.push(Upload {
                job,
                id,
                pushed: false,
            }),
            Ok(None) => {
                offline.push_front(job);
                break;
            }
            Err(error) => finish_job(job, Err(error)),
        }
    }
}

fn pop_next_upload(offline: &mut VecDeque<AsrJob>, batch: usize) -> Option<AsrJob> {
    if offline.len() <= 1 {
        return offline.pop_front();
    }
    if offline
        .front()
        .is_some_and(|j| j.queued_at.elapsed() >= LJF_MAX_WAIT)
    {
        return offline.pop_front();
    }
    if let Some(idx) = offline.iter().position(|j| j.priority) {
        return offline.remove(idx);
    }
    if batch < 4 {
        return offline.pop_front();
    }
    let idx = offline
        .iter()
        .enumerate()
        .max_by_key(|(_, j)| j.samples.len())
        .map(|(i, _)| i)?;
    offline.remove(idx)
}

/// One round of upload streams: the oldest `lanes` push (all their audio, the round they join)
/// and step a window; each answers its job once its stream has decoded everything.
fn step_uploads(engine: &mut dyn Transcriber, uploading: &mut Vec<Upload>, lanes: usize) {
    for upload in std::mem::take(uploading) {
        if upload.job.cancel.load(Ordering::Relaxed) || upload.job.respond.is_closed() {
            engine.stream_close(upload.id);
            finish_job(
                upload.job,
                Err(crate::RuntimeError::Rejected("ASR cancelled".into())),
            );
        } else {
            uploading.push(upload);
        }
    }
    let waiting = uploading.split_off(lanes.min(uploading.len()));
    let pushes: Vec<_> = uploading
        .iter()
        .map(|upload| StreamPush {
            id: upload.id,
            samples: if upload.pushed {
                &[]
            } else {
                &upload.job.samples
            },
            finish: true,
            mel: None,
            trailing_silence_ms: 0,
            full_samples: None,
        })
        .collect();
    let results = engine.stream_push_round(&pushes);
    drop(pushes);
    for (mut upload, result) in std::mem::take(uploading).into_iter().zip(results) {
        upload.pushed = true;
        let text = match result {
            Ok(None) => {
                uploading.push(upload);
                continue;
            }
            Ok(Some(text)) => Ok(text),
            Err(error) => Err(error),
        };
        let result = text.and_then(|text| {
            Ok(Transcript {
                text,
                language: engine.language(upload.job.language.as_deref())?,
            })
        });
        finish_job(upload.job, result);
    }
    uploading.extend(waiting);
}

/// One round of the recordings' engine streams. Jobs that continue their recording's stream
/// (partials, and finals when the engine answers them from the stream) take it one at a time:
/// `stepping` holds those that pushed their audio and step a window per round until the stream has
/// stepped all of it, `waiting` those whose stream has one stepping. A job with no stream to take it
/// (the engine has none, or a final whose stream is not open) goes to `offline`, to transcribe its
/// whole recording.
fn step_streams(
    engine: &mut dyn Transcriber,
    streams: &mut Vec<OpenStream>,
    stepping: &mut Vec<(AsrJob, u64)>,
    waiting: &mut Vec<AsrJob>,
    jobs: Vec<AsrJob>,
    offline: &mut VecDeque<AsrJob>,
) {
    // A job nobody awaits stops (a partial's final supersedes it): the stream's next job steps on.
    let abandoned = |job: &AsrJob| job.cancel.load(Ordering::Relaxed) || job.respond.is_closed();
    let cancelled = || Err(crate::RuntimeError::Rejected("ASR cancelled".into()));
    for (job, id) in std::mem::take(stepping) {
        if !abandoned(&job) {
            stepping.push((job, id));
            continue;
        }
        if job.finish {
            engine.stream_close(id);
            streams.retain(|open| open.id != id);
        }
        finish_job(job, cancelled());
    }
    waiting.extend(jobs);
    for job in std::mem::take(waiting) {
        let key = job.stream.clone().expect("stream jobs");
        if stepping
            .iter()
            .any(|(queued, _)| queued.stream.as_ref().is_some_and(|k| k.ptr_eq(&key)))
        {
            waiting.push(job);
            continue;
        }
        if abandoned(&job) {
            finish_job(job, cancelled());
            continue;
        }
        // The stream push carries no prompt: refused here as the offline pass refuses it, or
        // whether a prompt is accepted depends on how far the recording's stream got.
        if !job.context.is_empty() && !engine.accepts_context() {
            finish_job(
                job,
                Err(crate::RuntimeError::Rejected(
                    crate::asr::CONTEXT_UNSUPPORTED.into(),
                )),
            );
            continue;
        }
        let total_samples = job.sample_offset + job.samples.len();
        let id = match streams
            .iter()
            .position(|open| !open.fork && open.key.ptr_eq(&key))
        {
            // A final far ahead of its stream goes offline only when stepping it would exceed half
            // the recording (and never after prefix compaction on >30 s turns).
            Some(index)
                if streams[index].pushed >= job.sample_offset
                    && streams[index].pushed <= total_samples
                    && (job.sample_offset > 0
                        || !(job.finish && {
                            let lag = total_samples - streams[index].pushed;
                            lag > FINAL_STREAM_LAG && lag.saturating_mul(2) > total_samples
                        })) =>
            {
                let (id, pushed) = (streams[index].id, streams[index].pushed);
                // A speculative final ends a copy: if speech resumes, the recording's stream steps
                // on instead of starting over. Without a copy it ends the stream itself.
                match job.speculative.then(|| engine.stream_fork(id)) {
                    Some(Ok(Some(fork))) => {
                        streams.push(OpenStream {
                            key,
                            id: fork,
                            pushed,
                            fork: true,
                        });
                        fork
                    }
                    Some(Err(error)) => {
                        finish_job(job, Err(error));
                        continue;
                    }
                    _ => id,
                }
            }
            found => {
                // A speculative final too far ahead of its stream goes offline beside it.
                if let Some(index) = found.filter(|_| !job.speculative) {
                    engine.stream_close(streams.swap_remove(index).id);
                }
                if job.finish
                    && (found.is_some()
                        || engine.stream_slots().is_none()
                        || job.sample_offset > 0
                        || total_samples > SHORT_FINAL_STREAM_MAX)
                {
                    offline.push_back(AsrJob {
                        stream: None,
                        ..job
                    });
                    continue;
                }
                match engine.stream_open() {
                    Ok(Some(id)) => {
                        streams.push(OpenStream {
                            key,
                            id,
                            pushed: 0,
                            fork: job.speculative,
                        });
                        id
                    }
                    Ok(None) => {
                        if !job.finish
                            && engine.stream_slots().is_some()
                            && job.samples.len() > 2 * SAMPLE_RATE as usize
                        {
                            let language = engine.language(job.language.as_deref());
                            finish_job(
                                job,
                                language.map(|language| Transcript {
                                    text: String::new(),
                                    language,
                                }),
                            );
                        } else {
                            offline.push_back(AsrJob {
                                stream: None,
                                ..job
                            });
                        }
                        continue;
                    }
                    Err(error) => {
                        finish_job(job, Err(error));
                        continue;
                    }
                }
            }
        };
        stepping.push((job, id));
    }
    if stepping.is_empty() {
        return;
    }
    // A job pushes its audio the round it joins, then nothing more.
    let pushes: Vec<_> = stepping
        .iter()
        .map(|(job, id)| {
            let total = job.sample_offset + job.samples.len();
            let pushed = streams
                .iter()
                .find(|o| o.id == *id)
                .map_or(total, |o| o.pushed);
            let rel = pushed
                .saturating_sub(job.sample_offset)
                .min(job.samples.len());
            StreamPush {
                id: *id,
                samples: &job.samples[rel..],
                finish: job.finish,
                mel: (pushed < total || job.finish)
                    .then(|| {
                        job.stream_mel.as_ref().map(|m| crate::asr::StreamMel {
                            from_frame: m.from_frame,
                            frames: m.frames,
                            bins: m.bins,
                            complete: m.complete,
                            samples_len: m.samples_len,
                            values: &m.values,
                        })
                    })
                    .flatten(),
                trailing_silence_ms: if job.finish {
                    job.trailing_silence_ms
                } else {
                    0
                },
                full_samples: Some((job.samples.as_slice(), job.sample_offset)),
            }
        })
        .collect();
    let results = engine.stream_push_round(&pushes);
    drop(pushes);
    for ((job, id), result) in std::mem::take(stepping).into_iter().zip(results) {
        let index = streams.iter().position(|o| o.id == id);
        if let Some(index) = index {
            streams[index].pushed = job.sample_offset + job.samples.len();
        }
        let text = match result {
            Ok(None) => {
                stepping.push((job, id));
                continue;
            }
            Ok(Some(text)) => Ok(text),
            Err(error) => Err(error),
        };
        if let Some(index) = index {
            if job.finish {
                streams.swap_remove(index);
            } else if text.is_err() {
                // The stream's state is unknown: the next partial reopens it from the start.
                engine.stream_close(streams.swap_remove(index).id);
            }
        }
        let result = text.and_then(|text| {
            Ok(Transcript {
                text,
                language: engine.language(job.language.as_deref())?,
            })
        });
        finish_job(job, result);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SubmitError {
    Full,
    Closed,
}

impl AsrMux {
    fn spawn(engine: Box<dyn Transcriber>) -> (Self, usize, FinalizationPolicy) {
        Self::spawn_with(engine, Arc::new(crate::obs::Metrics::default()), 4)
    }

    /// `min_queue` floors the ingress queue (four batches otherwise; an engine with batched streams
    /// queues three jobs per stream slot: a partial and two finals).
    fn spawn_with(
        engine: Box<dyn Transcriber>,
        metrics: Arc<crate::obs::Metrics>,
        min_queue: usize,
    ) -> (Self, usize, FinalizationPolicy) {
        let (mux, cap, fin, _worker) = Self::spawn_with_handle(engine, metrics, min_queue);
        (mux, cap, fin)
    }

    fn spawn_with_handle(
        mut engine: Box<dyn Transcriber>,
        metrics: Arc<crate::obs::Metrics>,
        min_queue: usize,
    ) -> (Self, usize, FinalizationPolicy, std::thread::JoinHandle<()>) {
        metrics.serving.asr.cohort.store(true, Ordering::Relaxed);
        engine.observe_buckets(&metrics.buckets);
        let _ = crate::obs::serving::started_at_unix_ms();
        let batch_capacity = engine.batch_capacity().max(1);
        let finalization = engine.finalization_policy();
        let stream_slots = engine.stream_slots();
        let stream_stride = engine.stream_stride();
        let upload_batch = engine.upload_batch();
        let continuous_uploads = engine.continuous_batch_uploads();
        let mel_frontend = engine.mel_frontend();
        let stream_finals =
            engine.stream_finals() && crate::config::RuntimeConfig::get().asr_stream_finals;
        let ingress_capacity = batch_capacity
            .max(upload_batch)
            .saturating_mul(4)
            .max(min_queue);
        let queue = match stream_slots {
            Some(slots) => (ingress_capacity + slots.saturating_mul(3)).max(4096),
            None => ingress_capacity,
        };
        let (tx, rx) = asr_queue(queue);
        let step_us = Arc::new(std::sync::atomic::AtomicU64::new(0));
        let step_us_bg = step_us.clone();
        let worker = std::thread::Builder::new()
            .name("plow-asr-engine".into())
            .spawn(move || {
                let mut offline = VecDeque::with_capacity(batch_capacity);
                let mut streams: Vec<OpenStream> = Vec::new();
                let (mut stepping, mut waiting) = (Vec::new(), Vec::new());
                let mut uploading: Vec<Upload> = Vec::new();
                let mut idle_trim_deadline: Option<Instant> = None;
                let mut had_work = false;
                loop {
                    let mut cohort = Vec::with_capacity(batch_capacity);
                    if offline.is_empty()
                        && stepping.is_empty()
                        && waiting.is_empty()
                        && uploading.is_empty()
                    {
                        if !streams.is_empty() {
                            had_work = true;
                            idle_trim_deadline = None;
                        } else if had_work && idle_trim_deadline.is_none() {
                            idle_trim_deadline = Some(Instant::now() + Duration::from_secs(6));
                        }
                        let idle_timeout = if !streams.is_empty() {
                            Some(Duration::from_millis(500))
                        } else {
                            idle_trim_deadline
                                .map(|dl| dl.saturating_duration_since(Instant::now()))
                        };
                        let first = match rx.recv(idle_timeout) {
                            RecvEvent::Job(job) => {
                                had_work = true;
                                idle_trim_deadline = None;
                                job
                            }
                            RecvEvent::Disconnected => break,
                            RecvEvent::Timeout => {
                                if !streams.is_empty() {
                                    streams.retain(|open: &OpenStream| {
                                        let live = open.key.strong_count() > 0;
                                        if !live {
                                            engine.stream_close(open.id);
                                        }
                                        live
                                    });
                                } else if idle_trim_deadline.is_some() {
                                    engine.trim_idle();
                                    idle_trim_deadline = None;
                                    had_work = false;
                                }
                                continue;
                            }
                        };
                        let first_is_stream = first.stream.is_some();
                        let first_metrics = first.metrics.clone();
                        cohort.push(first);
                        if batch_capacity > 1 {
                            let deadline = Instant::now() + BATCH_FORMATION_WINDOW;
                            while cohort.len() < batch_capacity {
                                let rem = deadline.saturating_duration_since(Instant::now());
                                if rem.is_zero() {
                                    break;
                                }
                                match rx.recv(Some(rem)) {
                                    RecvEvent::Job(job) => cohort.push(job),
                                    RecvEvent::Timeout | RecvEvent::Disconnected => break,
                                }
                            }
                        } else if upload_batch > 1 {
                            // Zero wait for a lone c=1 request; brief adaptive coalescing only
                            // when peer requests/sessions are known in flight.
                            let (target, max_wait, idle_gap) = if first_is_stream {
                                let ws = first_metrics
                                    .serving
                                    .asr
                                    .active_sessions
                                    .load(Ordering::Relaxed)
                                    as usize;
                                let (max_w, idle_g) = if ws > 32 {
                                    (
                                        ADAPTIVE_STREAM_COALESCE_BUSY_MAX,
                                        ADAPTIVE_STREAM_COALESCE_BUSY_IDLE,
                                    )
                                } else {
                                    (ADAPTIVE_STREAM_COALESCE_MAX, ADAPTIVE_STREAM_COALESCE_IDLE)
                                };
                                (ws.min(stream_slots.unwrap_or(ws)), max_w, idle_g)
                            } else {
                                let in_flight = ACTIVE_UPLOADS.load(Ordering::Relaxed);
                                (
                                    in_flight.min(upload_batch),
                                    ADAPTIVE_UPLOAD_COALESCE_MAX,
                                    ADAPTIVE_UPLOAD_COALESCE_IDLE,
                                )
                            };
                            if target > 1 {
                                let deadline = Instant::now() + max_wait;
                                let mut last_arrival = Instant::now();
                                while cohort.len() < target {
                                    if let Some(job) = rx.try_recv() {
                                        cohort.push(job);
                                        last_arrival = Instant::now();
                                        continue;
                                    }
                                    let now = Instant::now();
                                    let rem_total = deadline.saturating_duration_since(now);
                                    let rem_gap = idle_gap.saturating_sub(
                                        now.saturating_duration_since(last_arrival),
                                    );
                                    let wait = rem_total.min(rem_gap);
                                    if wait.is_zero() {
                                        break;
                                    }
                                    match rx.recv(Some(wait)) {
                                        RecvEvent::Job(job) => {
                                            cohort.push(job);
                                            last_arrival = Instant::now();
                                        }
                                        RecvEvent::Timeout | RecvEvent::Disconnected => break,
                                    }
                                }
                            }
                        }
                    }
                    // Batched streams: every queued job joins, so its stream steps in this round.
                    if stream_slots.is_some() {
                        while let Some(job) = rx.try_recv() {
                            cohort.push(job);
                        }
                    }
                    for job in &cohort {
                        let metrics = &job.metrics.serving.asr;
                        metrics.queued.fetch_sub(1, Ordering::Relaxed);
                        metrics.running.fetch_add(1, Ordering::Relaxed);
                        metrics.queue.duration(job.queued_at.elapsed());
                    }
                    // Partials of a growing recording continue its encoder stream (engines with one).
                    streams.retain(|open: &OpenStream| {
                        let live = open.key.strong_count() > 0;
                        if !live {
                            engine.stream_close(open.id);
                        }
                        live
                    });
                    let mut continuing = Vec::new();
                    for job in cohort {
                        match &job.stream {
                            Some(_) if !job.finish || stream_finals => continuing.push(job),
                            _ => offline.push_back(AsrJob {
                                stream: None,
                                ..job
                            }),
                        }
                    }
                    let had_stream_work =
                        !continuing.is_empty() || !stepping.is_empty() || !waiting.is_empty();
                    let step_start = had_stream_work.then(Instant::now);
                    step_streams(
                        &mut *engine,
                        &mut streams,
                        &mut stepping,
                        &mut waiting,
                        continuing,
                        &mut offline,
                    );
                    if let Some(t0) = step_start {
                        let dt = t0.elapsed().as_micros() as u64;
                        if dt >= 500 {
                            let prev = step_us_bg.load(Ordering::Relaxed);
                            let next = if prev == 0 { dt } else { (prev * 3 + dt) / 4 };
                            step_us_bg.store(next, Ordering::Relaxed);
                        }
                    }
                    // Whole recordings: engines with continuous upload batching (e.g. encdec) or
                    // concurrent HTTP uploads step through `open_uploads`/`step_uploads` so new
                    // arrivals join the active decode batch without phase-locking into blocking
                    // single-clip `transcribe_with_mel`.
                    let single_non_stream_upload =
                        !offline.is_empty() && offline.front().is_some_and(|j| j.deltas.is_none());
                    let peer_upload_active = single_non_stream_upload
                        && (continuous_uploads || ACTIVE_UPLOADS.load(Ordering::Relaxed) > 1);
                    if upload_batch != 0
                        && (!uploading.is_empty() || offline.len() > 1 || peer_upload_active)
                    {
                        let lanes = upload_lanes_beside_streams(streams.len(), upload_batch);
                        open_uploads(&mut *engine, &mut uploading, &mut offline, lanes);
                        if !uploading.is_empty() {
                            step_uploads(&mut *engine, &mut uploading, lanes);
                            continue;
                        }
                    }
                    // One batch of whole recordings per round: stream rounds go between them.
                    let take = offline.len().min(batch_capacity);
                    if take == 0 {
                        continue;
                    }
                    let mut cohort: VecDeque<AsrJob> = offline.drain(..take).collect();
                    if let [job] = cohort.make_contiguous() {
                        if let Some(deltas) = job.deltas.clone() {
                            let job = cohort.pop_front().expect("one job");
                            let mut shown = String::new();
                            let result = engine.transcribe_streaming(
                                &job.samples,
                                job.language.as_deref(),
                                &job.context,
                                &job.cancel,
                                &mut |text| {
                                    // Only text that extends what was sent; the final pass sends any rest.
                                    if let Some(rest) =
                                        text.strip_prefix(shown.as_str()).filter(|r| !r.is_empty())
                                    {
                                        let _ = deltas.send(rest.to_owned());
                                        shown.push_str(rest);
                                    }
                                },
                            );
                            finish_job(job, result);
                            continue;
                        }
                        if job.mel.is_some() {
                            let mut job = cohort.pop_front().expect("one job");
                            let result = engine.transcribe_with_mel(
                                &job.samples,
                                job.mel.take(),
                                job.language.as_deref(),
                                &job.context,
                                &job.cancel,
                            );
                            finish_job(job, result);
                            continue;
                        }
                    }
                    cohort
                        .make_contiguous()
                        .sort_by_key(|job| std::cmp::Reverse(job.samples.len()));
                    let requests: Vec<_> = cohort
                        .iter()
                        .map(|job| TranscriptionInput {
                            samples: &job.samples,
                            language: job.language.as_deref(),
                            context: &job.context,
                            cancel: &job.cancel,
                        })
                        .collect();
                    match engine.transcribe_batch(&requests) {
                        Ok(results) if results.len() == cohort.len() => {
                            for (job, result) in cohort.drain(..).zip(results) {
                                finish_job(job, result);
                            }
                        }
                        Ok(results) => {
                            let error = crate::RuntimeError::Msg(format!(
                                "ASR engine returned {} results for {} requests",
                                results.len(),
                                cohort.len()
                            ));
                            fanout_batch_error(&mut cohort, error);
                        }
                        Err(error) => fanout_batch_error(&mut cohort, error),
                    }
                }
            })
            .expect("failed to spawn ASR engine thread");
        (
            Self {
                tx,
                metrics,
                stream_slots: stream_slots.map(|slots| slots.saturating_sub(upload_batch)),
                stream_finals,
                stream_stride,
                mel_frontend,
                step_us,
            },
            ingress_capacity,
            finalization,
            worker,
        )
    }

    fn submit(
        &self,
        samples: Vec<f32>,
        language: Option<String>,
        context: String,
        cancel: Arc<AtomicBool>,
    ) -> Result<oneshot::Receiver<crate::Result<Transcript>>, SubmitError> {
        self.submit_with(samples, language, context, cancel, None, None, false)
    }

    #[allow(clippy::too_many_arguments)]
    fn submit_with(
        &self,
        samples: Vec<f32>,
        language: Option<String>,
        context: String,
        cancel: Arc<AtomicBool>,
        deltas: Option<mpsc::UnboundedSender<String>>,
        stream: Option<std::sync::Weak<parking_lot::Mutex<WindowCache>>>,
        finish: bool,
    ) -> Result<oneshot::Receiver<crate::Result<Transcript>>, SubmitError> {
        self.submit_with_mel(
            samples, 0, None, language, context, cancel, deltas, stream, finish, false, false, 0,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn submit_with_mel(
        &self,
        samples: Vec<f32>,
        sample_offset: usize,
        mel: Option<crate::asr::frontend::LogMelFeatures>,
        language: Option<String>,
        context: String,
        cancel: Arc<AtomicBool>,
        deltas: Option<mpsc::UnboundedSender<String>>,
        stream: Option<std::sync::Weak<parking_lot::Mutex<WindowCache>>>,
        finish: bool,
        priority: bool,
        speculative: bool,
        trailing_silence_ms: u32,
    ) -> Result<oneshot::Receiver<crate::Result<Transcript>>, SubmitError> {
        let stream_mel = if mel.is_none()
            && self.stream_stride.is_some()
            && self.stream_slots.is_some_and(|s| s > 0)
            && !samples.is_empty()
            && (!finish || self.stream_finals)
        {
            self.mel_frontend
                .as_ref()
                .filter(|fe| fe.supports_streaming_partial())
                .and_then(|fe| {
                    let win = stream.as_ref()?.upgrade()?;
                    precompute_stream_mel(fe, &win, &samples, sample_offset, finish)
                })
        } else {
            None
        };
        let (respond, receive) = oneshot::channel();
        let job = AsrJob {
            metrics: self.metrics.clone(),
            queued_at: Instant::now(),
            samples,
            sample_offset,
            mel,
            stream_mel,
            language,
            context,
            cancel,
            respond,
            deltas,
            stream,
            priority,
            finish,
            speculative,
            trailing_silence_ms,
        };
        if let Err(err) = self.tx.try_send(job) {
            self.metrics
                .serving
                .asr
                .rejected
                .fetch_add(1, Ordering::Relaxed);
            return Err(err);
        }
        self.metrics
            .serving
            .asr
            .jobs
            .fetch_add(1, Ordering::Relaxed);
        self.metrics
            .serving
            .asr
            .queued
            .fetch_add(1, Ordering::Relaxed);
        Ok(receive)
    }
}

fn finish_job(job: AsrJob, result: crate::Result<Transcript>) {
    let metrics = &job.metrics.serving.asr;
    let elapsed = job.queued_at.elapsed();
    metrics.running.fetch_sub(1, Ordering::Relaxed);
    metrics.e2e.duration(elapsed);
    if job.cancel.load(Ordering::Relaxed) || job.respond.is_closed() {
        metrics.cancelled.fetch_add(1, Ordering::Relaxed);
    } else if result.is_ok() {
        metrics.completed.fetch_add(1, Ordering::Relaxed);
        metrics.first_transcript.duration(elapsed);
        metrics.audio_duration_ms.fetch_add(
            (job.samples.len() as u64 * 1000) / SAMPLE_RATE as u64,
            Ordering::Relaxed,
        );
    } else {
        metrics.errors.fetch_add(1, Ordering::Relaxed);
    }
    let _ = job.respond.send(result);
}

fn fanout_batch_error(cohort: &mut VecDeque<AsrJob>, error: crate::RuntimeError) {
    let message = error.to_string();
    for job in cohort.drain(..) {
        let error = match &error {
            crate::RuntimeError::Rejected(reason) => crate::RuntimeError::Rejected(reason.clone()),
            crate::RuntimeError::ContextLength(reason) => {
                crate::RuntimeError::ContextLength(reason.clone())
            }
            crate::RuntimeError::DeviceFault { info } => {
                crate::RuntimeError::DeviceFault { info: info.clone() }
            }
            _ => crate::RuntimeError::Msg(message.clone()),
        };
        finish_job(job, Err(error));
    }
}

struct AsrSessionMetrics(Option<Arc<crate::obs::Metrics>>);
impl AsrSessionMetrics {
    fn new(metrics: Option<Arc<crate::obs::Metrics>>) -> Self {
        if let Some(m) = &metrics {
            m.serving
                .asr
                .websocket_sessions
                .fetch_add(1, Ordering::Relaxed);
            m.serving
                .asr
                .active_sessions
                .fetch_add(1, Ordering::Relaxed);
        }
        Self(metrics)
    }
}
impl Drop for AsrSessionMetrics {
    fn drop(&mut self) {
        if let Some(m) = &self.0 {
            m.serving
                .asr
                .active_sessions
                .fetch_sub(1, Ordering::Relaxed);
        }
    }
}

struct Cancellation(Arc<AtomicBool>);
impl Drop for Cancellation {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
    }
}

impl AsrServer {
    pub fn new(model: String, engine: impl Transcriber + 'static) -> Arc<Self> {
        let (mux, ingress_capacity, finalization) = AsrMux::spawn(Box::new(engine));
        // Each WebSocket session streams through one engine stream slot when it has them.
        let sessions = mux.stream_slots.unwrap_or(ingress_capacity);
        Arc::new(Self {
            backend: Backend::Cohort {
                model,
                mux,
                finalization,
            },
            uploads: Arc::new(Semaphore::new(ingress_capacity)),
            sessions: Arc::new(Semaphore::new(sessions)),
            realtime_sessions: Arc::new(Semaphore::new(sessions.max(4096))),
            shutdown: watch::channel(false).0,
            request_timeout: configured_timeout(),
            idle_timeout: IDLE_TIMEOUT,
            recordings: Default::default(),
            vad: configured_vad(),
        })
    }

    /// Replace the configured transcription deadline; only before the server is shared.
    pub fn with_request_timeout(mut self: Arc<Self>, timeout: Option<Duration>) -> Arc<Self> {
        Arc::get_mut(&mut self)
            .expect("AsrServer already shared")
            .request_timeout = timeout;
        self
    }

    /// A stream endpointer: the VAD packet at `threshold` (default: the packet's) when one is
    /// loaded, else energy.
    fn endpointer(&self, config: EndpointConfig, threshold: Option<f32>) -> Endpointer {
        match &self.vad {
            Some(vad) => Endpointer::with_vad(config, vad.clone(), threshold),
            None => Endpointer::new(config),
        }
    }

    #[cfg(test)]
    fn with_vad(mut self: Arc<Self>, vad: Arc<crate::asr::vad::Vad>) -> Arc<Self> {
        Arc::get_mut(&mut self)
            .expect("AsrServer already shared")
            .vad = Some(vad);
        self
    }

    #[cfg(test)]
    fn with_idle_timeout(mut self: Arc<Self>, timeout: Duration) -> Arc<Self> {
        Arc::get_mut(&mut self)
            .expect("AsrServer already shared")
            .idle_timeout = timeout;
        self
    }

    /// Stop admitting work: requests and new sessions get 503, sessions still receiving audio get
    /// a terminal error and close 1001, transcriptions already submitted run to their answer.
    pub fn begin_shutdown(&self) {
        self.shutdown.send_replace(true);
    }

    fn draining(&self) -> bool {
        *self.shutdown.borrow()
    }

    /// No queued or running job and no open session (the `plowrt asr` drain condition).
    pub fn idle(&self) -> bool {
        let Some(metrics) = self.metrics("") else {
            return true;
        };
        let asr = &metrics.serving.asr;
        asr.queued.load(Ordering::Relaxed) == 0
            && asr.running.load(Ordering::Relaxed) == 0
            && asr.active_sessions.load(Ordering::Relaxed) == 0
    }

    /// Ready to take work: not shutting down and (cohort) the engine worker still running.
    fn ready(&self) -> bool {
        match &self.backend {
            Backend::Cohort { mux, .. } => !self.draining() && !mux.tx.is_closed(),
            #[cfg(feature = "cuda")]
            Backend::Serve(_) => !self.draining(),
        }
    }

    /// Transcription for every model `state` serves whose packet declares a causal audio pipeline:
    /// the prompt and encoder run here, the decoder on the model's continuous-batching mux.
    #[cfg(feature = "cuda")]
    pub fn for_serve(state: Arc<crate::serve::AppState>) -> Arc<Self> {
        Arc::new(Self {
            shutdown: state.shutdown.clone(),
            backend: Backend::Serve(state),
            uploads: Arc::new(Semaphore::new(shared::UPLOADS)),
            sessions: Arc::new(Semaphore::new(shared::UPLOADS)),
            realtime_sessions: Arc::new(Semaphore::new(shared::UPLOADS.max(4096))),
            request_timeout: configured_timeout(),
            idle_timeout: IDLE_TIMEOUT,
            recordings: Default::default(),
            vad: configured_vad(),
        })
    }

    /// A session's recording, created on first use. Idle recordings go after the session TTL
    /// (60 s when retention is off), and past [`MAX_RECORDINGS`] the least recently used idle one.
    fn recording(&self, model: &str, session: &Arc<str>) -> Arc<tokio::sync::Mutex<Recording>> {
        let ttl = Some(crate::serve::session::retention_ttl())
            .filter(|t| !t.is_zero())
            .unwrap_or(Duration::from_secs(60));
        let now = Instant::now();
        let idle = |r: &Arc<tokio::sync::Mutex<Recording>>| r.try_lock().ok().map(|r| r.used);
        let mut map = self.recordings.lock();
        map.retain(|_, r| !matches!(idle(r), Some(Some(used)) if now.saturating_duration_since(used) >= ttl));
        let key = (model.to_owned(), session.clone());
        if map.len() >= MAX_RECORDINGS && !map.contains_key(&key) {
            let lru = map
                .iter()
                .filter_map(|(k, r)| Some((k.clone(), idle(r)?.unwrap_or(now))))
                .min_by_key(|&(_, used)| used)
                .map(|(k, _)| k);
            if let Some(k) = lru {
                map.remove(&k);
            }
        }
        map.entry(key).or_default().clone()
    }

    /// The served model's bounded atomic counters.
    fn metrics(&self, _model: &str) -> Option<Arc<crate::obs::Metrics>> {
        match &self.backend {
            Backend::Cohort { mux, .. } => Some(mux.metrics.clone()),
            #[cfg(feature = "cuda")]
            Backend::Serve(state) => Some(state.model_metrics(_model)),
        }
    }

    fn default_model(&self) -> Option<String> {
        match &self.backend {
            Backend::Cohort { model, .. } => Some(model.clone()),
            #[cfg(feature = "cuda")]
            Backend::Serve(state) => {
                let packets = packet_models().read();
                let mut active = packets.keys().filter(|k| !state.is_standby(k));
                if let (Some(first), None) = (active.next(), active.next()) {
                    return Some(first.clone());
                }
                if packets.len() == 1 {
                    return packets.keys().next().cloned();
                }
                if packets.is_empty() {
                    let loaded = state.registry.slugs();
                    if loaded.len() == 1 {
                        return loaded.into_iter().next();
                    }
                }
                None
            }
        }
    }

    async fn route(
        &self,
        model: &str,
        session: Option<&str>,
    ) -> Result<(Route, FinalizationPolicy), Response> {
        match &self.backend {
            Backend::Cohort {
                model: served,
                mux,
                finalization,
            } => {
                if model != served {
                    return Err(failure(StatusCode::NOT_FOUND, "unknown ASR model"));
                }
                Ok((Route::Cohort(mux.clone()), *finalization))
            }
            #[cfg(feature = "cuda")]
            Backend::Serve(state) => {
                if state.is_standby(model) {
                    return Err(crate::serve::AppState::standby_error(model));
                }
                if let Some(hosted) = packet_models().read().get(model) {
                    return Ok((Route::Cohort(hosted.mux.clone()), hosted.finalization));
                }
                if packet_model_specs().read().contains_key(model) {
                    return Err(failure(
                        StatusCode::SERVICE_UNAVAILABLE,
                        "model was unloaded by the operator — load it again to serve it",
                    ));
                }
                let canonical = state
                    .registry
                    .resolve(model)
                    .unwrap_or_else(|| model.to_string());
                if state.is_standby(&canonical) {
                    return Err(crate::serve::AppState::standby_error(&canonical));
                }
                shared::route(state, model, session).await
            }
        }
    }
    pub fn router(self: Arc<Self>, websocket: bool) -> Router {
        let model = match &self.backend {
            Backend::Cohort { model, .. } => Some(model.clone()),
            #[cfg(feature = "cuda")]
            Backend::Serve(_) => None,
        };
        let metrics = match &self.backend {
            Backend::Cohort { model, mux, .. } => Some((model.clone(), mux.metrics.clone())),
            #[cfg(feature = "cuda")]
            Backend::Serve(_) => None,
        };
        let health = Arc::clone(&self);
        let mut router = self.transcription_router(websocket).route(
            "/health",
            get(move || {
                let ready = health.ready();
                async move {
                    if ready {
                        (StatusCode::OK, "ok")
                    } else {
                        (StatusCode::SERVICE_UNAVAILABLE, "unavailable")
                    }
                }
            }),
        );
        if let Some((model, metrics)) = metrics {
            let models = vec![(model, metrics, true)];
            let json_models = models.clone();
            router = router
                .route(
                    "/metrics",
                    get(move || {
                        let mut out = String::new();
                        crate::obs::serving::ServingMetrics::write(&mut out, &models);
                        async move {
                            (
                                [("content-type", "text/plain; version=0.0.4; charset=utf-8")],
                                out,
                            )
                        }
                    }),
                )
                .route(
                    "/v1/metrics",
                    get(move || {
                        let snapshot = crate::obs::serving::snapshot(&json_models);
                        async move { Json(snapshot) }
                    }),
                );
        }
        if let Some(model) = model {
            let mut endpoints = vec!["audio/transcriptions"];
            if websocket {
                endpoints.push("audio/transcriptions/stream");
            }
            let card = json!({"id": model, "root": model, "object": "model", "created": 0,
                "owned_by": "plow", "x_plow_endpoints": endpoints,
                "input_modalities": ["audio"], "output_modalities": ["text"]});
            let list_card = card.clone();
            router = router
                .route(
                    "/v1/models",
                    get(move || {
                        let card = list_card.clone();
                        async move { Json(json!({"object": "list", "data": [card]})) }
                    }),
                )
                .route(
                    "/v1/models/:model",
                    get(
                        move |axum::extract::Path(id): axum::extract::Path<String>| {
                            let card = card.clone();
                            async move {
                                if card["id"] == id {
                                    Json(card).into_response()
                                } else {
                                    failure(StatusCode::NOT_FOUND, "unknown ASR model")
                                }
                            }
                        },
                    ),
                );
        }
        router
    }

    /// The transcription routes alone, to merge into another server's router.
    pub fn transcription_router(self: Arc<Self>, websocket: bool) -> Router {
        let mut router = Router::new().route("/v1/audio/transcriptions", post(transcription));
        if websocket {
            router = router
                .route("/v1/audio/transcriptions/stream", get(upgrade))
                .route("/v1/realtime", get(realtime::upgrade))
                .route("/v1/listen", get(listen::upgrade));
        }
        // 10 minutes of 16 kHz 16-bit audio is 19 MB; without VAD, 30 s of 48 kHz stereo is 5.8 MB.
        let upload_limit = if self.vad.is_some() {
            32 * 1024 * 1024
        } else {
            8 * 1024 * 1024
        };
        let vad = Router::new()
            .route("/v1/audio/vad", post(detect_speech))
            .layer(DefaultBodyLimit::max(32 * 1024 * 1024));
        router
            .layer(DefaultBodyLimit::max(upload_limit))
            .merge(vad)
            .with_state(self)
    }
}

/// Served models (on `plowrt serve`) whose ASR encoder thread or packet engine has exited.
#[cfg(feature = "cuda")]
pub fn dead_encoders() -> Vec<String> {
    let mut dead = shared::dead_encoders();
    dead.extend(
        packet_models()
            .read()
            .iter()
            .filter(|(_, h)| h.mux.tx.is_closed())
            .map(|(n, _)| n.clone()),
    );
    dead
}

#[cfg(feature = "cuda")]
struct HostedPacketModel {
    mux: AsrMux,
    finalization: FinalizationPolicy,
    worker: Option<std::thread::JoinHandle<()>>,
}

/// Packet ASR models `plowrt serve` hosts on their own cohort engines (`--asr-packet`), by name.
#[cfg(feature = "cuda")]
fn packet_models() -> &'static parking_lot::RwLock<HashMap<String, HostedPacketModel>> {
    static MODELS: std::sync::OnceLock<parking_lot::RwLock<HashMap<String, HostedPacketModel>>> =
        std::sync::OnceLock::new();
    MODELS.get_or_init(Default::default)
}

/// Registered packet ASR model specs (retained across unload so `/v1/models/load` can reload by slug).
#[cfg(feature = "cuda")]
fn packet_model_specs() -> &'static parking_lot::RwLock<HashMap<String, crate::config::AsrPacket>> {
    static SPECS: std::sync::OnceLock<
        parking_lot::RwLock<HashMap<String, crate::config::AsrPacket>>,
    > = std::sync::OnceLock::new();
    SPECS.get_or_init(Default::default)
}

/// Requests a packet model on `plowrt serve` queues before 429. Its engine runs one utterance at a
/// time (~0.1-0.2 s on an L40S), so four slots refused a burst of 16 clients on an idle server and
/// shed WebSocket partials at a fraction of capacity; 32 bounds the queue wait to a few seconds.
#[cfg(any(feature = "cuda", test))]
const SERVE_PACKET_QUEUE: usize = 32;

/// Remember `spec` so an unloaded packet ASR model can be reloaded by name via `/v1/models/load`.
#[cfg(feature = "cuda")]
pub fn register_packet_spec(spec: crate::config::AsrPacket) {
    packet_model_specs().write().insert(spec.name.clone(), spec);
}

/// Look up a registered packet ASR spec by model name.
#[cfg(feature = "cuda")]
pub fn packet_spec(name: &str) -> Option<crate::config::AsrPacket> {
    packet_model_specs().read().get(name).cloned()
}

/// True if `name` is currently resident as a hosted packet ASR model.
#[cfg(feature = "cuda")]
pub fn is_packet_hosted(name: &str) -> bool {
    packet_models().read().contains_key(name)
}

/// True if `name` is known to the packet ASR host (resident or unloaded).
#[cfg(feature = "cuda")]
pub fn packet_model_known(name: &str) -> bool {
    packet_models().read().contains_key(name) || packet_model_specs().read().contains_key(name)
}

/// Sorted union of resident and unloaded registered packet ASR model names.
#[cfg(feature = "cuda")]
pub fn packet_registered_names() -> Vec<String> {
    let mut names: Vec<_> = packet_models().read().keys().cloned().collect();
    names.extend(packet_model_specs().read().keys().cloned());
    names.sort();
    names.dedup();
    names
}

/// Serve `engine` as `name` on `plowrt serve`, counting into that model's serve metrics.
#[cfg(feature = "cuda")]
pub fn host_packet_model(
    state: &crate::serve::AppState,
    name: String,
    engine: Box<dyn Transcriber>,
) {
    let (mux, _, finalization, worker) =
        AsrMux::spawn_with_handle(engine, state.model_metrics(&name), SERVE_PACKET_QUEUE);
    packet_models().write().insert(
        name,
        HostedPacketModel {
            mux,
            finalization,
            worker: Some(worker),
        },
    );
}

/// Stop a hosted packet ASR model, wait up to `drain_timeout_ms` for in-flight requests/sessions,
/// close the queue so leaked WS sessions cannot block unload, join its worker thread so GPU memory
/// is freed before returning, and optionally forget its reload spec (`deregister`).
/// Returns `(stop_ms, unload_ms)`.
#[cfg(feature = "cuda")]
pub fn unhost_packet_model(name: &str, deregister: bool, drain_timeout_ms: u64) -> (f64, f64) {
    let t0 = Instant::now();
    let hosted = packet_models().write().remove(name);
    if deregister {
        packet_model_specs().write().remove(name);
    }
    let Some(mut hosted) = hosted else {
        return (0.0, 0.0);
    };
    let deadline = Instant::now() + Duration::from_millis(drain_timeout_ms);
    while Instant::now() < deadline {
        let asr = &hosted.mux.metrics.serving.asr;
        if asr.queued.load(Ordering::Relaxed) == 0
            && asr.running.load(Ordering::Relaxed) == 0
            && asr.active_sessions.load(Ordering::Relaxed) == 0
        {
            break;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    hosted.mux.tx.close();
    let stop_ms = t0.elapsed().as_secs_f64() * 1e3;
    let t1 = Instant::now();
    drop(hosted.mux);
    if let Some(worker) = hosted.worker.take() {
        let _ = worker.join();
    }
    let unload_ms = t1.elapsed().as_secs_f64() * 1e3;
    (stop_ms, unload_ms)
}

/// Names of the packet ASR models `plowrt serve` hosts, sorted.
#[cfg(feature = "cuda")]
pub fn packet_model_names() -> Vec<String> {
    let mut names: Vec<_> = packet_models().read().keys().cloned().collect();
    names.sort();
    names
}

#[cfg(not(feature = "cuda"))]
pub fn packet_model_names() -> Vec<String> {
    Vec::new()
}

/// No packet-model transcription queued, running, or holding an open session (the serve drain condition).
#[cfg(feature = "cuda")]
pub fn packet_models_idle() -> bool {
    packet_models().read().values().all(|h| {
        let asr = &h.mux.metrics.serving.asr;
        asr.queued.load(Ordering::Relaxed) == 0
            && asr.running.load(Ordering::Relaxed) == 0
            && asr.active_sessions.load(Ordering::Relaxed) == 0
    })
}

#[cfg(not(feature = "cuda"))]
pub fn packet_models_idle() -> bool {
    true
}

/// Whether `slug` serves `/v1/audio/transcriptions` on `plowrt serve`.
pub fn serves_audio(state: &crate::serve::AppState, slug: &str) -> bool {
    let Ok(bundle) = state.registry.get(slug) else {
        return false;
    };
    bundle.is_audio()
}

fn configured_vad() -> Option<Arc<crate::asr::vad::Vad>> {
    crate::asr::vad::configured().unwrap_or_else(|error| {
        tracing::error!(%error, "ASR VAD packet did not load; energy endpointing, no /v1/audio/vad");
        None
    })
}

fn configured_timeout() -> Option<Duration> {
    let ms = crate::config::RuntimeConfig::get().asr_request_timeout_ms;
    (ms > 0).then(|| Duration::from_millis(ms))
}

fn failure(status: StatusCode, message: impl ToString) -> Response {
    (
        status,
        Json(json!({"error":{"message":message.to_string(),"type":"transcription_error"}})),
    )
        .into_response()
}

/// 429 with `Retry-After`: a full queue, retryable.
fn busy(message: impl ToString) -> Response {
    let mut response = failure(StatusCode::TOO_MANY_REQUESTS, message);
    response.headers_mut().insert(
        axum::http::header::RETRY_AFTER,
        axum::http::HeaderValue::from_static("1"),
    );
    response
}

const SHUTTING_DOWN: &str = "server shutting down";
const DEADLINE: &str = "transcription deadline exceeded";

fn runtime_failure(error: crate::RuntimeError) -> Response {
    let status = match &error {
        crate::RuntimeError::Overloaded(_) => return busy(error),
        crate::RuntimeError::Unavailable(_) => StatusCode::SERVICE_UNAVAILABLE,
        crate::RuntimeError::Rejected(_) | crate::RuntimeError::ContextLength(_) => {
            StatusCode::BAD_REQUEST
        }
        crate::RuntimeError::DeviceFault { ref info } if info.fatal => {
            StatusCode::SERVICE_UNAVAILABLE
        }
        _ => StatusCode::INTERNAL_SERVER_ERROR,
    };
    failure(status, error)
}

async fn transcription(
    State(state): State<Arc<AsrServer>>,
    headers: axum::http::HeaderMap,
    multipart: Multipart,
) -> Response {
    let mut ids = match RequestIds::from_headers(&headers) {
        Ok(ids) => ids,
        Err(e) => return failure(StatusCode::BAD_REQUEST, e),
    };
    let mut response = transcribe_upload(state, multipart, &mut ids).await;
    ids.stamp(&mut response);
    response
}

fn form_bool(
    fields: &std::collections::HashMap<String, String>,
    name: &str,
) -> Result<bool, Response> {
    match fields
        .get(name)
        .map(|v| v.trim().to_ascii_lowercase())
        .as_deref()
    {
        None | Some("false" | "0") => Ok(false),
        Some("true" | "1") => Ok(true),
        Some(_) => Err(failure(
            StatusCode::BAD_REQUEST,
            format!("{name} must be true or false"),
        )),
    }
}

async fn transcribe_upload(
    state: Arc<AsrServer>,
    mut multipart: Multipart,
    ids: &mut RequestIds,
) -> Response {
    if state.draining() {
        return failure(StatusCode::SERVICE_UNAVAILABLE, SHUTTING_DOWN);
    }
    let upload = match state.uploads.clone().try_acquire_owned() {
        Ok(p) => p,
        Err(_) => return busy("too many ASR uploads"),
    };
    let _active_upload = ActiveUploadGuard::enter();
    let mut file = None;
    let mut fields = std::collections::HashMap::new();
    let deadline = tokio::time::Instant::now() + Duration::from_secs(30);
    loop {
        let field = match tokio::time::timeout_at(deadline, multipart.next_field()).await {
            Ok(Ok(Some(f))) => f,
            Ok(Ok(None)) => break,
            Ok(Err(e)) => return failure(e.status(), e),
            Err(_) => return failure(StatusCode::REQUEST_TIMEOUT, "upload timed out"),
        };
        let name = field.name().unwrap_or("").to_owned();
        if name == "file" {
            if file.is_some() {
                return failure(StatusCode::BAD_REQUEST, "duplicate file");
            }
            file = match tokio::time::timeout_at(deadline, field.bytes()).await {
                Ok(Ok(b)) => Some(b),
                Ok(Err(e)) => return failure(e.status(), e),
                Err(_) => return failure(StatusCode::REQUEST_TIMEOUT, "upload timed out"),
            };
        } else {
            if !matches!(
                name.as_str(),
                "model"
                    | "language"
                    | "prompt"
                    | "response_format"
                    | "temperature"
                    | "stream"
                    | "append"
                    | "final"
                    | "offset"
                    | "session_id"
                    | "prompt_cache_key"
                    | "turn_id"
                    | "turn_budget_ms"
            ) || fields.contains_key(&name)
            {
                return failure(StatusCode::BAD_REQUEST, "unknown or duplicate field");
            }
            let value = match tokio::time::timeout_at(deadline, field.text()).await {
                Ok(Ok(v)) => v,
                Ok(Err(e)) => return failure(e.status(), e),
                Err(_) => return failure(StatusCode::REQUEST_TIMEOUT, "upload timed out"),
            };
            fields.insert(name, value);
        }
    }
    // Form fields as the JSON endpoints' body fallbacks: `session_id` > `X-Session-Id`; `turn_id` / `turn_budget_ms` below their headers.
    let route_fields = crate::serve::session::RouteFields {
        session_id: fields.remove("session_id"),
        prompt_cache_key: fields.remove("prompt_cache_key"),
        metadata: Some(
            ["turn_id", "turn_budget_ms"]
                .into_iter()
                .filter_map(|k| Some((k.to_owned(), serde_json::Value::String(fields.remove(k)?))))
                .collect(),
        ),
        trace: None,
    };
    if let Err(e) = ids.apply_body(&route_fields) {
        return failure(StatusCode::BAD_REQUEST, e);
    }
    if let Some(r) = crate::serve::overload::gate(ids) {
        return r;
    }
    let ids = &*ids;
    let Some(model) = fields.get("model").cloned() else {
        return failure(StatusCode::BAD_REQUEST, "model is required");
    };
    let route = match state.route(&model, ids.session.as_deref()).await {
        Ok((route, _)) => route,
        Err(response) => return response,
    };
    let metrics = state.metrics(&model);
    if let Some(metrics) = &metrics {
        metrics
            .serving
            .asr
            .http_requests
            .fetch_add(1, Ordering::Relaxed);
    }
    let format = fields
        .remove("response_format")
        .unwrap_or_else(|| "json".into());
    if !matches!(format.as_str(), "json" | "text" | "verbose_json") {
        return failure(
            StatusCode::BAD_REQUEST,
            "response_format must be json, text or verbose_json",
        );
    }
    if fields
        .get("temperature")
        .is_some_and(|v| v.parse::<f32>().ok() != Some(0.0))
    {
        return failure(StatusCode::BAD_REQUEST, "ASR supports greedy decoding only");
    }
    let (stream, append, finish) = match (
        form_bool(&fields, "stream"),
        form_bool(&fields, "append"),
        form_bool(&fields, "final"),
    ) {
        (Ok(s), Ok(a), Ok(f)) => (s, a, f),
        (Err(e), ..) | (_, Err(e), _) | (.., Err(e)) => return e,
    };
    let recorded = append || finish;
    if recorded && (ids.session.is_none() || !route.sessions()) {
        return failure(
            StatusCode::BAD_REQUEST,
            "append/final need an X-Session-Id on plowrt serve",
        );
    }
    let Some(in_flight) = ids.begin(&model) else {
        return failure(
            StatusCode::CONFLICT,
            format!(
                "request {} is already in flight in this session",
                ids.request
            ),
        );
    };
    if file.is_none() && !finish {
        return failure(StatusCode::BAD_REQUEST, "file is required");
    }
    let offset = match fields.get("offset").map(|v| v.trim().parse::<usize>()) {
        None => None,
        Some(Ok(offset)) if recorded => Some(offset),
        Some(_) => {
            return failure(
                StatusCode::BAD_REQUEST,
                "offset must be a sample count, with append or final",
            )
        }
    };
    let language = fields.remove("language");
    let context = fields.remove("prompt").unwrap_or_default();
    // A whole upload is gated on detected speech; recording pieces are not (speech may follow).
    let vad = state.vad.clone().filter(|_| !recorded);
    let pre_mel = if !recorded {
        match &route {
            Route::Cohort(mux) => mux.mel_frontend.clone(),
            #[cfg(feature = "cuda")]
            Route::Shared(..) => None,
        }
    } else {
        None
    };
    let (samples, speech, precomputed_mel, long_segments) = match file {
        None => (Vec::new(), None, None, None),
        Some(file) => match tokio::task::spawn_blocking(move || {
            let samples = if recorded {
                decode_wav_chunk(&file)
            } else if vad.is_some() {
                decode_wav_within(&file, VAD_MAX_SAMPLES)
            } else {
                decode_wav(&file)
            }?;
            let mut long_segments = None;
            let speech = vad.map(|vad| {
                let probabilities = vad.probabilities(&samples);
                let (mut options, least) = vad.gate();
                if samples.len() > MAX_SAMPLES {
                    options.max_speech_s = options.max_speech_s.min(28.0);
                }
                let ranges = speech_segments(
                    &probabilities,
                    vad.frame,
                    vad.sample_rate,
                    samples.len(),
                    options,
                );
                let total = speech_samples(&ranges);
                if samples.len() > MAX_SAMPLES && total >= least {
                    long_segments = Some(slice_long_segments(&samples, ranges));
                }
                (total, least)
            });
            let mel = if speech.is_some_and(|(s, least)| s < least) || long_segments.is_some() {
                None
            } else {
                pre_mel.and_then(|fe| fe.extract(&samples).ok())
            };
            Ok((samples, speech, mel, long_segments))
        })
        .await
        {
            Ok(Ok(decoded)) => decoded,
            Ok(Err(error)) => return audio_failure(error),
            Err(error) => return failure(StatusCode::INTERNAL_SERVER_ERROR, error),
        },
    };
    drop(upload);
    if speech.is_some_and(|(speech, least)| speech < least)
        || long_segments.as_ref().is_some_and(Vec::is_empty)
    {
        // No speech: an audio-LM would transcribe the noise (or echo its prompt); nothing runs.
        tracing::debug!(
            speech_ms = speech.map_or(0, |(s, _)| s) / 16,
            "upload has no speech"
        );
        return if stream {
            sse_events(vec![transcript_event(
                "transcript.text.done",
                ids,
                json!({"text": "", "language": language, "final": true}),
            )])
        } else if format == "text" {
            String::new().into_response()
        } else if format == "verbose_json" {
            let dur = samples.len() as f64 / SAMPLE_RATE as f64;
            let lang = language.as_deref().unwrap_or("english");
            Json(json!({
                "task": "transcribe",
                "language": lang,
                "duration": dur,
                "text": "",
            }))
            .into_response()
        } else {
            Json(json!({"text": ""})).into_response()
        };
    }
    let finals = !recorded || finish;
    let mut run = crate::serve::turns::StageRun::start(
        ids,
        crate::serve::turns::Kind::Asr,
        &model,
        metrics,
        Instant::now(),
        finals,
    );
    let ids = &RequestIds {
        session_end: false,
        turn_key: run.key(),
        ..ids.clone()
    };
    let (report, report_rx) = ids.report();
    let mut opts = AsrOpts {
        final_pass: finals,
        ids: Some(ids.clone()),
        report,
        mel: precomputed_mel,
        ..Default::default()
    };
    // A session recording: append, then transcribe all of it (partial) or finish it (final).
    let mut recorded_samples = 0;
    let (samples, mut recording) = if recorded {
        let session = ids.session.clone().expect("checked");
        let recording = state.recording(&model, &session);
        let mut rec = recording.clone().lock_owned().await;
        // The client's count of samples it sent before this upload: a recording this process lost
        // (restart, failover, TTL) or one out of step is refused with what it holds, and the client
        // resends from there.
        if offset.is_some_and(|o| o != rec.samples.len()) {
            let expected = rec.samples.len();
            return (
                StatusCode::CONFLICT,
                Json(json!({"error":{"message":format!("session recording holds {expected} samples; resend from offset {expected}"),
                    "type":"transcription_error","code":"session_audio_offset"},"expected_offset":expected})),
            )
                .into_response();
        }
        if rec.samples.len() + samples.len() > MAX_SAMPLES {
            return failure(
                StatusCode::PAYLOAD_TOO_LARGE,
                "session audio exceeds 30 seconds",
            );
        }
        rec.samples.extend_from_slice(&samples);
        rec.used = Some(Instant::now());
        recorded_samples = rec.samples.len();
        let all = if finish {
            rec.windows = Default::default();
            rec.partial = None;
            std::mem::take(&mut rec.samples)
        } else {
            // Inside the session's partial duty cycle: answer the last partial again.
            if let Some((text, _)) = rec
                .partial
                .as_ref()
                .filter(|(_, next)| !stream && Instant::now() < *next)
            {
                let reply = json!({"text": text, "final": false, "offset": recorded_samples});
                return if format == "text" {
                    text.clone().into_response()
                } else {
                    Json(reply).into_response()
                };
            }
            opts.windows = Some(rec.windows.clone());
            rec.samples.clone()
        };
        if !finish && all.len() < SAMPLE_RATE as usize / 2 {
            let reply = json!({"text": "", "final": false, "offset": recorded_samples});
            return if stream {
                sse_events(vec![transcript_event("transcript.text.done", ids, reply)])
            } else if format == "text" {
                String::new().into_response()
            } else {
                Json(reply).into_response()
            };
        }
        (all, Some(rec))
    } else {
        (samples, None)
    };
    let deadline = state
        .request_timeout
        .map(|t| tokio::time::Instant::now() + t);
    if let Some(segments) = long_segments {
        let samples_len = samples.len();
        drop(samples);
        let cancel = Cancellation(Arc::new(AtomicBool::new(false)));
        let mut combined = String::new();
        let mut detected_lang = None;
        for segment in segments {
            if state.draining() {
                return failure(StatusCode::SERVICE_UNAVAILABLE, SHUTTING_DOWN);
            }
            let seg_opts = AsrOpts {
                final_pass: true,
                ids: Some(ids.clone()),
                ..Default::default()
            };
            let work = match route.submit(
                segment,
                language.clone(),
                context.clone(),
                cancel.0.clone(),
                seg_opts,
            ) {
                Ok(work) => work,
                Err(SubmitError::Full) => return busy("ASR queue full"),
                Err(SubmitError::Closed) => {
                    return failure(StatusCode::SERVICE_UNAVAILABLE, "ASR engine unavailable")
                }
            };
            let res = match deadline {
                Some(dl) => match tokio::time::timeout_at(dl, work).await {
                    Ok(res) => res,
                    Err(_) => {
                        cancel.0.store(true, Ordering::Relaxed);
                        return failure(StatusCode::GATEWAY_TIMEOUT, DEADLINE);
                    }
                },
                None => work.await,
            };
            match res {
                Ok(Ok(tr)) => {
                    if detected_lang.is_none() {
                        detected_lang = tr.language;
                    }
                    let piece = tr.text.trim();
                    if !piece.is_empty() {
                        if !combined.is_empty() {
                            combined.push(' ');
                        }
                        combined.push_str(piece);
                    }
                }
                Ok(Err(error)) => return runtime_failure(error),
                Err(error) => return failure(StatusCode::SERVICE_UNAVAILABLE, error),
            }
        }
        drop(in_flight);
        run.admitted(None);
        run.first();
        run.done();
        let mut response = if stream {
            sse_events(vec![transcript_event(
                "transcript.text.done",
                ids,
                json!({"text": combined, "language": detected_lang.as_deref().or(language.as_deref()), "final": true}),
            )])
        } else if format == "text" {
            combined.into_response()
        } else if format == "verbose_json" {
            let dur = samples_len as f64 / SAMPLE_RATE as f64;
            let lang = detected_lang
                .as_deref()
                .or(language.as_deref())
                .unwrap_or("english");
            Json(json!({
                "task": "transcribe",
                "language": lang,
                "duration": dur,
                "text": combined,
            }))
            .into_response()
        } else {
            Json(json!({"text": combined})).into_response()
        };
        run.stamp(&mut response);
        return response;
    }
    let cancel = Cancellation(Arc::new(AtomicBool::new(false)));
    let (delta_tx, delta_rx) = mpsc::unbounded_channel();
    if stream {
        opts.deltas = Some(delta_tx);
    }
    let samples_len = samples.len();
    let reply_lang = language.clone();
    let work = match route.submit(samples, language, context, cancel.0.clone(), opts) {
        Ok(work) => work,
        Err(SubmitError::Full) => return busy("ASR queue full"),
        Err(SubmitError::Closed) => {
            return failure(StatusCode::SERVICE_UNAVAILABLE, "ASR engine unavailable")
        }
    };
    let offset = recorded.then_some(recorded_samples);
    if stream {
        let cache = crate::serve::session::CacheOutcome::received(report_rx).await;
        run.admitted(cache.and_then(|c| c.at));
        let stamped = run.headers();
        let mut response = sse_transcript(
            work,
            delta_rx,
            ids.clone(),
            finals,
            offset,
            cache,
            cancel.0.clone(),
            deadline,
            (in_flight, cancel, recording),
            run,
        );
        response.headers_mut().extend(stamped);
        if let Some(cache) = cache {
            cache.stamp(&mut response);
        }
        return response;
    }
    let started = Instant::now();
    let result = match deadline {
        Some(deadline) => match tokio::time::timeout_at(deadline, work).await {
            Ok(result) => result,
            Err(_) => {
                cancel.0.store(true, Ordering::Relaxed);
                return failure(StatusCode::GATEWAY_TIMEOUT, DEADLINE);
            }
        },
        None => work.await,
    };
    if let (Some(rec), false, Ok(Ok(result))) = (recording.as_mut(), finals, &result) {
        let duty = crate::config::RuntimeConfig::get()
            .asr_partial_duty
            .clamp(0.01, 1.0)
            * if crate::serve::overload::level() >= 1 {
                0.5
            } else {
                1.0
            };
        let rest = started.elapsed().mul_f64(1.0 / duty - 1.0);
        rec.partial = Some((result.text.clone(), Instant::now() + rest));
    }
    drop((in_flight, recording));
    let cache = crate::serve::session::CacheOutcome::received(report_rx).await;
    run.admitted(cache.and_then(|c| c.at));
    if matches!(result, Ok(Ok(_))) {
        run.first();
        run.done();
    }
    let mut response = match result {
        Ok(Ok(result)) if format == "text" => result.text.into_response(),
        Ok(Ok(result)) if format == "verbose_json" => {
            let dur = samples_len as f64 / SAMPLE_RATE as f64;
            let lang = result
                .language
                .as_deref()
                .or(reply_lang.as_deref())
                .unwrap_or("english");
            Json(json!({
                "task": "transcribe",
                "language": lang,
                "duration": dur,
                "text": result.text,
            }))
            .into_response()
        }
        Ok(Ok(result)) if recorded => {
            Json(json!({"text":result.text,"final":finals,"offset":recorded_samples}))
                .into_response()
        }
        Ok(Ok(result)) => Json(json!({"text":result.text})).into_response(),
        Ok(Err(error)) => return runtime_failure(error),
        Err(error) => return failure(StatusCode::SERVICE_UNAVAILABLE, error),
    };
    run.stamp(&mut response);
    if let Some(cache) = cache {
        cache.stamp(&mut response);
    }
    response
}

/// Longest audio `/v1/audio/vad` and VAD-segmented `/v1/audio/transcriptions` take (10 minutes).
const VAD_MAX_SAMPLES: usize = 10 * 60 * SAMPLE_RATE as usize;

/// Coalesce nearby VAD speech spans up to 25 s and cap every slice at <= 28 s (`<= MAX_SAMPLES`),
/// padding tiny tails to the 0.5 s model minimum.
fn slice_long_segments(samples: &[f32], ranges: Vec<std::ops::Range<usize>>) -> Vec<Vec<f32>> {
    const MERGE_CAP: usize = 25 * SAMPLE_RATE as usize;
    const CHUNK_CAP: usize = 28 * SAMPLE_RATE as usize;
    const MIN_LEN: usize = SAMPLE_RATE as usize / 2;
    let mut merged: Vec<std::ops::Range<usize>> = Vec::new();
    for r in ranges {
        let start = r.start.min(samples.len());
        let end = r.end.min(samples.len());
        if end <= start {
            continue;
        }
        if let Some(last) = merged.last_mut() {
            if end.saturating_sub(last.start) <= MERGE_CAP {
                last.end = last.end.max(end);
                continue;
            }
        }
        merged.push(start..end);
    }
    let mut out = Vec::with_capacity(merged.len());
    for r in merged {
        let mut pos = r.start;
        while pos < r.end {
            let next = (pos + CHUNK_CAP).min(r.end);
            let mut slice = samples[pos..next].to_vec();
            if slice.len() < MIN_LEN {
                slice.resize(MIN_LEN, 0.0);
            }
            out.push(slice);
            pos = next;
        }
    }
    out
}

fn audio_failure(error: AudioError) -> Response {
    let status = match &error {
        AudioError::Invalid(_) => StatusCode::BAD_REQUEST,
        AudioError::Unsupported(_) => StatusCode::UNSUPPORTED_MEDIA_TYPE,
        AudioError::TooLong(_) => StatusCode::PAYLOAD_TOO_LARGE,
    };
    failure(status, error)
}

/// `POST /v1/audio/vad`: Silero speech segments of a WAV upload (multipart `file`, optional
/// `threshold`, `min_speech_duration_ms`, `min_silence_duration_ms`, `speech_pad_ms`,
/// `max_speech_duration_s`), in seconds.
async fn detect_speech(State(state): State<Arc<AsrServer>>, mut multipart: Multipart) -> Response {
    let Some(vad) = state.vad.clone() else {
        return failure(
            StatusCode::NOT_FOUND,
            "no VAD packet is loaded (--asr-vad-packet)",
        );
    };
    if state.draining() {
        return failure(StatusCode::SERVICE_UNAVAILABLE, SHUTTING_DOWN);
    }
    let Ok(_upload) = state.uploads.clone().try_acquire_owned() else {
        return busy("too many ASR uploads");
    };
    let (mut file, mut options, bound) =
        (None, vad.segment_options(), vad.max_override_ms() as f32);
    let deadline = tokio::time::Instant::now() + Duration::from_secs(30);
    loop {
        let field = match tokio::time::timeout_at(deadline, multipart.next_field()).await {
            Ok(Ok(Some(f))) => f,
            Ok(Ok(None)) => break,
            Ok(Err(e)) => return failure(e.status(), e),
            Err(_) => return failure(StatusCode::REQUEST_TIMEOUT, "upload timed out"),
        };
        let name = field.name().unwrap_or("").to_owned();
        let value = match tokio::time::timeout_at(deadline, field.bytes()).await {
            Ok(Ok(b)) => b,
            Ok(Err(e)) => return failure(e.status(), e),
            Err(_) => return failure(StatusCode::REQUEST_TIMEOUT, "upload timed out"),
        };
        if name == "file" {
            if file.replace(value).is_some() {
                return failure(StatusCode::BAD_REQUEST, "duplicate file");
            }
            continue;
        }
        let number = std::str::from_utf8(&value)
            .ok()
            .and_then(|v| v.trim().parse::<f32>().ok())
            .filter(|v| v.is_finite() && *v >= 0.0);
        let Some(number) = number else {
            return failure(
                StatusCode::BAD_REQUEST,
                format!("{name} must be a non-negative number"),
            );
        };
        match name.as_str() {
            "threshold" if number <= 1.0 => options.threshold = number,
            "min_speech_duration_ms" if number <= bound => options.min_speech_ms = number as u32,
            "min_silence_duration_ms" if number <= bound => options.min_silence_ms = number as u32,
            "speech_pad_ms" if number <= bound => options.speech_pad_ms = number as u32,
            "max_speech_duration_s" if number > 0.0 => options.max_speech_s = number,
            _ => {
                return failure(
                    StatusCode::BAD_REQUEST,
                    format!("unknown or invalid field {name:?}"),
                )
            }
        }
    }
    let Some(file) = file else {
        return failure(StatusCode::BAD_REQUEST, "file is required");
    };
    let detected = tokio::task::spawn_blocking(move || {
        let samples = decode_wav_within(&file, VAD_MAX_SAMPLES)?;
        let probabilities = vad.probabilities(&samples);
        Ok::<_, AudioError>((
            samples.len(),
            speech_segments(
                &probabilities,
                vad.frame,
                vad.sample_rate,
                samples.len(),
                options,
            ),
        ))
    })
    .await;
    let seconds =
        |samples: usize| (samples as f64 / f64::from(SAMPLE_RATE) * 1000.0).round() / 1000.0;
    match detected {
        Ok(Ok((samples, segments))) => Json(json!({
            "duration": seconds(samples),
            "speech_duration": seconds(speech_samples(&segments)),
            "segments": segments.iter().map(|s| json!({"start": seconds(s.start), "end": seconds(s.end)})).collect::<Vec<_>>(),
        }))
        .into_response(),
        Ok(Err(error)) => audio_failure(error),
        Err(error) => failure(StatusCode::INTERNAL_SERVER_ERROR, error),
    }
}

fn transcript_event(
    kind: &str,
    ids: &RequestIds,
    mut body: serde_json::Value,
) -> axum::response::sse::Event {
    body["type"] = kind.into();
    body["request_id"] = ids.request.as_ref().into();
    if let Some(session) = &ids.session {
        body["session_id"] = session.as_ref().into();
    }
    if let Some(key) = &ids.turn_key {
        body["turn_id"] = key.turn.as_ref().into();
    }
    axum::response::sse::Event::default().data(body.to_string())
}

/// `deadline`, or never.
async fn sleep_until(deadline: Option<tokio::time::Instant>) {
    match deadline {
        Some(deadline) => tokio::time::sleep_until(deadline).await,
        None => std::future::pending().await,
    }
}

fn sse_events(events: Vec<axum::response::sse::Event>) -> Response {
    let stream = futures::stream::iter(events.into_iter().map(Ok::<_, std::convert::Infallible>));
    axum::response::sse::Sse::new(stream).into_response()
}

/// OpenAI streamed transcription: `transcript.text.delta` events as the decoder produces text, then
/// `transcript.text.done` with the whole transcript (`final: false` for a session's partial).
fn sse_transcript<H: Send + 'static>(
    mut work: oneshot::Receiver<crate::Result<Transcript>>,
    mut deltas: mpsc::UnboundedReceiver<String>,
    ids: RequestIds,
    finals: bool,
    offset: Option<usize>,
    cache: Option<crate::serve::session::CacheOutcome>,
    cancel: Arc<AtomicBool>,
    deadline: Option<tokio::time::Instant>,
    held: H,
    mut run: crate::serve::turns::StageRun,
) -> Response {
    let (tx, mut rx) = mpsc::channel::<axum::response::sse::Event>(64);
    tokio::spawn(async move {
        let _held = held;
        let mut shown = String::new();
        let result = loop {
            tokio::select! {
                _ = tx.closed() => {
                    cancel.store(true, Ordering::Relaxed);
                    let _ = work.await;
                    return;
                },
                Some(delta) = deltas.recv() => {
                    shown.push_str(&delta);
                    if tx.send(transcript_event("transcript.text.delta", &ids, json!({"delta": delta}))).await.is_err() {
                        cancel.store(true, Ordering::Relaxed);
                        let _ = work.await;
                        return;
                    }
                }
                result = &mut work => break result,
                _ = sleep_until(deadline) => {
                    cancel.store(true, Ordering::Relaxed);
                    let _ = tx.send(transcript_event("error", &ids, json!({"message": DEADLINE, "code": "timeout"}))).await;
                    let _ = work.await;
                    return;
                }
            }
        };
        let event = match result {
            Ok(Ok(result)) => {
                while let Ok(delta) = deltas.try_recv() {
                    shown.push_str(&delta);
                    let _ = tx
                        .send(transcript_event(
                            "transcript.text.delta",
                            &ids,
                            json!({"delta": delta}),
                        ))
                        .await;
                }
                if let Some(rest) = result
                    .text
                    .strip_prefix(shown.as_str())
                    .filter(|r| !r.is_empty())
                {
                    let _ = tx
                        .send(transcript_event(
                            "transcript.text.delta",
                            &ids,
                            json!({"delta": rest}),
                        ))
                        .await;
                }
                let mut done =
                    json!({"text": result.text, "language": result.language, "final": finals});
                if let Some(offset) = offset {
                    done["offset"] = offset.into();
                }
                if let Some(cache) = cache {
                    done["session_cache"] = cache.status.as_str().into();
                    done["cached_tokens"] = cache.rows.into();
                }
                run.first();
                run.done();
                let _ = tx
                    .send(transcript_event("transcript.text.done", &ids, done))
                    .await;
                run.sse_comment()
            }
            Ok(Err(error)) => {
                transcript_event("error", &ids, json!({"message": error.to_string()}))
            }
            Err(error) => transcript_event("error", &ids, json!({"message": error.to_string()})),
        };
        let _ = tx.send(event).await;
    });
    let stream = futures::stream::poll_fn(move |cx| {
        rx.poll_recv(cx)
            .map(|e| e.map(Ok::<_, std::convert::Infallible>))
    });
    axum::response::sse::Sse::new(stream).into_response()
}

async fn upgrade(
    State(state): State<Arc<AsrServer>>,
    headers: axum::http::HeaderMap,
    ws: WebSocketUpgrade,
) -> Response {
    let mut ids = match RequestIds::from_headers(&headers) {
        Ok(ids) => ids,
        Err(e) => return failure(StatusCode::BAD_REQUEST, e),
    };
    if state.draining() {
        return failure(StatusCode::SERVICE_UNAVAILABLE, SHUTTING_DOWN);
    }
    if let Some(r) = crate::serve::overload::gate(&ids) {
        return r;
    }
    let permit = match state.sessions.clone().try_acquire_owned() {
        Ok(p) => p,
        Err(_) => return busy("too many ASR sessions"),
    };
    // Each connection is a session: its partials resume the decoder rows the last one retained.
    ids.session
        .get_or_insert_with(|| crate::serve::session::minted::session().into());
    let echo = ids.clone();
    let mut response = ws
        .max_message_size(65536)
        .max_frame_size(65536)
        .on_upgrade(move |socket| async move {
            stream(state, socket, permit, ids).await;
        })
        .into_response();
    echo.stamp(&mut response);
    response
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct Start {
    #[serde(rename = "type")]
    kind: String,
    version: u32,
    model: String,
    sample_rate: u32,
    format: String,
    language: Option<String>,
    #[serde(default)]
    prompt: String,
    /// Revisable partial transcripts while audio arrives (`"type":"partial"` events).
    #[serde(default)]
    partials: bool,
    /// The final transcript's text as it decodes (`"type":"delta"` events before `final`).
    #[serde(default)]
    deltas: bool,
    /// `utterance` (default): one transcript per connection. `continuous`: unbounded audio,
    /// endpointed into segments with one `final` each.
    #[serde(default)]
    mode: Option<String>,
    /// Continuous mode: silence that ends a segment (200..=2000 ms, default 600).
    min_silence_ms: Option<u32>,
    /// Continuous mode: a longer segment is cut at its quietest recent frame (default 25000 ms).
    max_segment_ms: Option<u32>,
}

/// Client PCM rates the stream accepts; audio is resampled to 16 kHz as it arrives.
const STREAM_RATES: [u32; 7] = [8_000, 16_000, 22_050, 24_000, 32_000, 44_100, 48_000];
/// Server pings a stream this often, and ends one whose peer has not answered for `PONG_TIMEOUT`.
const PING_INTERVAL: Duration = Duration::from_secs(15);
const PONG_TIMEOUT: Duration = Duration::from_secs(45);
/// A stream with no audio or control message for this long ends.
const IDLE_TIMEOUT: Duration = Duration::from_secs(30);

/// Audio between partial transcriptions. On `plowrt serve` a partial encodes only the open encoder
/// window and resumes the connection's retained decoder rows; the cohort engine re-transcribes the
/// whole buffer.
const PARTIAL_STRIDE: usize = SAMPLE_RATE as usize;
/// Audio between pushes into a session's engine stream when finals come from it: one 320 ms
/// encoder step, so a final has a step or two of audio left to run.
const STREAM_STRIDE: usize = SAMPLE_RATE as usize * 8 / 25;

fn common_prefix_bytes(a: &str, b: &str) -> usize {
    a.char_indices()
        .zip(b.chars())
        .take_while(|((_, x), y)| x == y)
        .map(|((i, x), _)| i + x.len_utf8())
        .last()
        .unwrap_or(0)
}

async fn send(socket: &mut WebSocket, value: serde_json::Value) -> bool {
    matches!(
        tokio::time::timeout(
            Duration::from_secs(30),
            socket.send(Message::Text(value.to_string()))
        )
        .await,
        Ok(Ok(()))
    )
}

fn append_final_padding(samples: &mut Vec<f32>, count: usize, amplitude: f32) {
    if amplitude == 0.0 {
        samples.resize(samples.len() + count, 0.0);
        return;
    }
    let mut state = 0x9e3779b97f4a7c15u64;
    samples.reserve(count);
    for _ in 0..count {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        let centered = ((state >> 48) as i32 - 32768) as f32 / 32768.0;
        samples.push(centered * amplitude);
    }
}

/// A terminal error, then close 1001 (going away).
async fn going_away(socket: &mut WebSocket, message: &str) {
    send(
        socket,
        json!({"type":"error","message":message,"terminal":true}),
    )
    .await;
    close(socket, 1001, message).await;
}

/// The idle timeout passed with nothing from the client: say so before closing, so it is not
/// mistaken for a dropped connection.
async fn idle_close(socket: &mut WebSocket, after: Duration) {
    let message = format!("no audio or control message for {} s", after.as_secs_f32());
    send(
        socket,
        json!({"type":"error","message":message,"code":"timeout","terminal":true}),
    )
    .await;
    close(socket, 1000, "idle timeout").await;
}

/// Send a close frame and wait (5 s at most) for the peer's: dropping the socket first resets the
/// connection under the client's close reply, which clients report as an I/O error.
pub(super) async fn close(socket: &mut WebSocket, code: u16, reason: &str) {
    let frame = Message::Close(Some(axum::extract::ws::CloseFrame {
        code,
        reason: reason.to_owned().into(),
    }));
    let _ = tokio::time::timeout(Duration::from_secs(5), async {
        if socket.send(frame).await.is_ok() {
            while let Some(Ok(message)) = socket.recv().await {
                if matches!(message, Message::Close(_)) {
                    break;
                }
            }
        }
    })
    .await;
}

async fn stream(
    state: Arc<AsrServer>,
    mut socket: WebSocket,
    permit: OwnedSemaphorePermit,
    ids: RequestIds,
) {
    let cancel = Cancellation(Arc::new(AtomicBool::new(false)));
    let mut shutdown = state.shutdown.subscribe();
    let Some(Ok(Message::Text(text))) = tokio::time::timeout(state.idle_timeout, socket.recv())
        .await
        .ok()
        .flatten()
    else {
        return;
    };
    let routed = match serde_json::from_str::<Start>(&text) {
        Ok(s)
            if s.kind == "start"
                && s.version == 1
                && STREAM_RATES.contains(&s.sample_rate)
                && s.format == "pcm_s16le" =>
        {
            state
                .route(&s.model, ids.session.as_deref())
                .await
                .ok()
                .map(|r| (s, r))
        }
        _ => None,
    };
    let (start, (route, finalization)) = match routed {
        Some(routed) => routed,
        None => {
            send(
                &mut socket,
                json!({"type":"error","message":"invalid start","terminal":true}),
            )
            .await;
            return;
        }
    };
    if state.draining() {
        going_away(&mut socket, SHUTTING_DOWN).await;
        return;
    }
    match start.mode.as_deref() {
        None | Some("utterance") => {}
        Some("continuous") => {
            return continuous(state, socket, ids, start, route, finalization, cancel).await
        }
        Some(_) => {
            send(
                &mut socket,
                json!({"type":"error","message":"invalid start","terminal":true}),
            )
            .await;
            return;
        }
    }
    let _metrics = AsrSessionMetrics::new(state.metrics(&start.model));
    let language = start.language.clone();
    let partials = start.partials;
    // Finals from the engine stream: its partials run as audio arrives, shown or not.
    let streaming = route.stream_finals();
    let stride = if streaming {
        STREAM_STRIDE
    } else {
        PARTIAL_STRIDE
    };
    let session = ids.session.clone().unwrap_or_default();
    let windows: Arc<parking_lot::Mutex<WindowCache>> = Default::default();
    let request = |final_pass, turn_key: Option<crate::serve::turns::TurnKey>| AsrOpts {
        final_pass,
        ids: Some(RequestIds {
            session_end: false,
            turn_key,
            ..ids.with_new_request()
        }),
        windows: (!final_pass || streaming).then(|| windows.clone()),
        deltas: None,
        report: None,
        ..Default::default()
    };
    // Credit and limits count the client's samples; `samples` holds them resampled to 16 kHz.
    let rate = start.sample_rate as usize;
    let mut resampler = Resampler::new(start.sample_rate).expect("a listed stream rate");
    let max_audio_samples = MAX_SAMPLES.saturating_sub(finalization.final_padding_samples) * rate
        / SAMPLE_RATE as usize;
    let initial_credit = rate.min(max_audio_samples);
    if !send(&mut socket,json!({"type":"ready","version":1,"session_id":&*session,"request_id":&*ids.request,
        "sample_rate":start.sample_rate,"format":"pcm_s16le","max_chunk_bytes":32000,"credit_samples":initial_credit,
        "max_audio_samples":max_audio_samples,"partial_mode":if partials {"revision"} else {"final_only"},
        "deltas":start.deltas,"mode":"utterance"})).await{return;}
    let mut samples = Vec::new();
    let mut received = 0usize;
    let mut sequence = 0u64;
    let mut credit = initial_credit;
    let (mut revision, mut last_partial, mut partial_at) = (0u64, String::new(), 0usize);
    let mut pending: Option<oneshot::Receiver<crate::Result<Transcript>>> = None;
    let mut ping =
        tokio::time::interval_at(tokio::time::Instant::now() + PING_INTERVAL, PING_INTERVAL);
    let mut last_pong = tokio::time::Instant::now();
    let mut idle_at = tokio::time::Instant::now() + state.idle_timeout;
    loop {
        let message = tokio::select! {
            m = tokio::time::timeout_at(idle_at, socket.recv()) => match m {
                Ok(Some(Ok(m))) => m,
                Err(_) => {
                    idle_close(&mut socket, state.idle_timeout).await;
                    return;
                }
                _ => return,
            },
            Ok(result) = async { pending.as_mut().expect("guarded").await }, if pending.is_some() => {
                pending = None;
                if let Err(error) = &result {
                    tracing::warn!(%error, samples = samples.len(), "ASR partial failed");
                }
                if let (true, Ok(result)) = (partials, result) {
                    revision += 1;
                    let stable = common_prefix_bytes(&last_partial, &result.text);
                    if !send(&mut socket, json!({"type":"partial","revision":revision,"text":result.text,
                        "language":result.language,"stable_prefix_bytes":stable})).await {
                        return;
                    }
                    last_partial = result.text;
                }
                continue;
            }
            _ = ping.tick() => {
                if last_pong.elapsed() >= PONG_TIMEOUT {
                    going_away(&mut socket, "ping timeout").await;
                    return;
                }
                if socket.send(Message::Ping(Vec::new())).await.is_err() {
                    return;
                }
                continue;
            }
            Ok(()) = shutdown.changed() => {
                if *shutdown.borrow() {
                    going_away(&mut socket, SHUTTING_DOWN).await;
                    return;
                }
                continue;
            }
        };
        let finish = match message {
            Message::Binary(bytes) => {
                if bytes.len() < 10
                    || bytes.len() > 32008
                    || (bytes.len() - 8) % 2 != 0
                    || u64::from_le_bytes(bytes[..8].try_into().unwrap()) != sequence
                    || (bytes.len() - 8) / 2 > credit
                    || received + (bytes.len() - 8) / 2 > max_audio_samples
                {
                    send(&mut socket,json!({"type":"error","message":"invalid PCM sequence or credit/length exceeded","terminal":true})).await;
                    return;
                }
                idle_at = tokio::time::Instant::now() + state.idle_timeout;
                sequence += 1;
                credit -= (bytes.len() - 8) / 2;
                received += (bytes.len() - 8) / 2;
                let pcm: Vec<f32> = bytes[8..]
                    .chunks_exact(2)
                    .map(|b| i16::from_le_bytes([b[0], b[1]]) as f32 / 32768.0)
                    .collect();
                samples.extend(resampler.push(&pcm));
                false
            }
            Message::Text(text) => match serde_json::from_str::<serde_json::Value>(&text)
                .ok()
                .and_then(|v| v["type"].as_str().map(str::to_owned))
                .as_deref()
            {
                Some("finish") => true,
                Some("cancel") => return,
                _ => {
                    send(&mut socket,json!({"type":"error","message":"expected finish or cancel","terminal":true})).await;
                    return;
                }
            },
            Message::Close(_) => return,
            Message::Pong(_) => {
                last_pong = tokio::time::Instant::now();
                continue;
            }
            Message::Ping(_) => continue,
        };
        if finish {
            samples.extend(resampler.finish());
            if samples.len() < SAMPLE_RATE as usize / 2 {
                send(&mut socket,json!({"type":"error","message":"audio must contain at least 0.5 seconds","terminal":true})).await;
                return;
            }
            append_final_padding(
                &mut samples,
                finalization.final_padding_samples,
                finalization.final_padding_amplitude,
            );
            // The final supersedes an in-flight partial; dropping its receiver cancels it.
            drop(pending.take());
            let mut run = crate::serve::turns::StageRun::start(
                &ids,
                crate::serve::turns::Kind::Asr,
                &start.model,
                state.metrics(&start.model),
                Instant::now(),
                true,
            );
            let (delta_tx, mut delta_rx) = mpsc::unbounded_channel();
            let mut opts = request(true, run.key());
            if start.deltas {
                opts.deltas = Some(delta_tx);
            }
            let mut work = match route.submit(
                samples,
                language,
                start.prompt,
                cancel.0.clone(),
                opts,
            ) {
                Ok(work) => work,
                Err(SubmitError::Full) => {
                    send(
                        &mut socket,
                        json!({"type":"error","message":"ASR queue full","code":"overloaded","terminal":true}),
                    )
                    .await;
                    return;
                }
                Err(SubmitError::Closed) => {
                    send(
                        &mut socket,
                        json!({"type":"error","message":"ASR engine unavailable","terminal":true}),
                    )
                    .await;
                    return;
                }
            };
            // A final already submitted runs to its answer through shutdown (the drain bounds it).
            let deadline = state
                .request_timeout
                .map(|t| tokio::time::Instant::now() + t);
            let mut shown = String::new();
            let result = loop {
                tokio::select! {
                    result=&mut work=>break result,
                    Some(delta) = delta_rx.recv(), if start.deltas => {
                        shown.push_str(&delta);
                        if !send(&mut socket, json!({"type":"delta","text":delta})).await {
                            cancel.0.store(true,Ordering::Relaxed);
                            retire(work, permit);
                            return;
                        }
                    }
                    _ = sleep_until(deadline) => {
                        cancel.0.store(true,Ordering::Relaxed);
                        retire(work, permit);
                        send(&mut socket,json!({"type":"error","message":DEADLINE,"code":"timeout","terminal":true})).await;
                        return;
                    }
                    _ = ping.tick() => {
                        if last_pong.elapsed() >= PONG_TIMEOUT || socket.send(Message::Ping(Vec::new())).await.is_err() {
                            cancel.0.store(true,Ordering::Relaxed);
                            retire(work, permit);
                            return;
                        }
                    }
                    incoming=socket.recv()=>match incoming {
                        Some(Ok(Message::Pong(_)))=>last_pong=tokio::time::Instant::now(),
                        Some(Ok(Message::Ping(_)))=>{},
                        other=>{
                            let cancelled=matches!(&other,Some(Ok(Message::Text(text))) if serde_json::from_str::<serde_json::Value>(text)
                                .ok().is_some_and(|v|v["type"]=="cancel"));
                            cancel.0.store(true,Ordering::Relaxed);
                            retire(work, permit);
                            if !cancelled {send(&mut socket,json!({"type":"error","message":"input sent after finish or invalid event","terminal":true})).await;}
                            return;
                        }
                    }
                }
            };
            match result {
                Ok(Ok(result)) => {
                    if start.deltas {
                        // A route that decodes without deltas (the cohort engine) sends the whole
                        // text as one delta here.
                        while let Ok(delta) = delta_rx.try_recv() {
                            shown.push_str(&delta);
                            send(&mut socket, json!({"type":"delta","text":delta})).await;
                        }
                        if let Some(rest) = result
                            .text
                            .strip_prefix(shown.as_str())
                            .filter(|r| !r.is_empty())
                        {
                            send(&mut socket, json!({"type":"delta","text":rest})).await;
                        }
                    }
                    run.first();
                    run.done();
                    send(
                        &mut socket,
                        json!({"type":"final","revision":revision + 1,
                        "text":result.text,"language":result.language,
                        "stable_prefix_bytes":result.text.len(),
                        "turn_id":run.turn_id.as_deref(),"traceparent":run.traceparent(),
                        "server_timing":run.timing().header()}),
                    )
                    .await;
                }
                Ok(Err(error)) => {
                    let code = match &error {
                        crate::RuntimeError::Overloaded(_) => Some("overloaded"),
                        crate::RuntimeError::Unavailable(_) => Some("unavailable"),
                        _ => None,
                    };
                    send(
                        &mut socket,
                        json!({"type":"error","message":error.to_string(),"code":code,"terminal":true}),
                    )
                    .await;
                }
                Err(_) => {
                    send(&mut socket,json!({"type":"error","message":"ASR engine response channel closed","terminal":true})).await;
                }
            }
            return;
        }
        if (partials || streaming) && pending.is_none() && samples.len() >= partial_at + stride {
            partial_at = samples.len();
            // A full queue skips this partial; the next stride retries.
            pending = route
                .submit(
                    samples.clone(),
                    language.clone(),
                    start.prompt.clone(),
                    cancel.0.clone(),
                    request(false, None),
                )
                .ok();
        }
        let grant = (rate - received % rate)
            .min(max_audio_samples - received)
            .saturating_sub(credit);
        credit += grant;
        if grant > 0 && !send(&mut socket, json!({"type":"credit","credit_samples":grant})).await {
            return;
        }
    }
}

/// Cancelled work the stream no longer waits on (a stalled engine must not hold its reply): the
/// session permit stays with it until the engine lets go.
fn retire<T: Send + 'static>(work: oneshot::Receiver<T>, permit: OwnedSemaphorePermit) {
    tokio::spawn(async move {
        let _ = work.await;
        drop(permit);
    });
}

/// Segments a continuous session may have awaiting results; past it credit is withheld.
const MAX_SEGMENTS_IN_FLIGHT: usize = 2;

/// One continuous-session segment submitted for its final.
struct Flight {
    segment: u64,
    start_ms: u64,
    end_ms: u64,
    work: oneshot::Receiver<crate::Result<Transcript>>,
    deltas: mpsc::UnboundedReceiver<String>,
    shown: String,
    deadline: Option<tokio::time::Instant>,
    run: crate::serve::turns::StageRun,
    /// Dropping the flight cancels its work.
    _cancel: Cancellation,
    /// The segment's engine stream (stream finals) lives until its final is answered.
    _stream: Option<Arc<parking_lot::Mutex<WindowCache>>>,
}

enum FrontEvent {
    Delta(String),
    Done(Result<crate::Result<Transcript>, oneshot::error::RecvError>),
    Timeout,
}

/// The oldest segment's next delta, its answer, or its deadline: finals leave in segment order.
async fn front_event(flights: &mut VecDeque<Flight>) -> FrontEvent {
    let f = flights.front_mut().expect("guarded");
    tokio::select! {
        biased;
        Some(delta) = f.deltas.recv() => FrontEvent::Delta(delta),
        result = &mut f.work => FrontEvent::Done(result),
        _ = sleep_until(f.deadline) => FrontEvent::Timeout,
    }
}

/// `mode: continuous`: unbounded audio, endpointed into segments that are transcribed while
/// audio keeps arriving; one `final` per segment, in order, then `done` after `finish`.
async fn continuous(
    state: Arc<AsrServer>,
    mut socket: WebSocket,
    ids: RequestIds,
    start: Start,
    route: Route,
    finalization: FinalizationPolicy,
    _cancel: Cancellation,
) {
    let cap_ms = (MAX_SAMPLES.saturating_sub(finalization.final_padding_samples) / 16) as u32;
    let min_silence_ms = start.min_silence_ms.unwrap_or(600);
    let max_segment_ms = start.max_segment_ms.unwrap_or(cap_ms.min(25_000));
    if !(200..=2000).contains(&min_silence_ms) || !(4_000..=cap_ms).contains(&max_segment_ms) {
        send(
            &mut socket,
            json!({"type":"error","message":"invalid start","terminal":true}),
        )
        .await;
        return;
    }
    let _metrics = AsrSessionMetrics::new(state.metrics(&start.model));
    let mut shutdown = state.shutdown.subscribe();
    let session = ids.session.clone().unwrap_or_default();
    let rate = start.sample_rate as usize;
    // Finals from the engine stream: each segment's audio streams as it arrives, up to what the
    // segment keeps when it closes; partials are shown only when asked for.
    let streaming = route.stream_finals();
    let stride = if streaming {
        STREAM_STRIDE
    } else {
        PARTIAL_STRIDE
    };
    let mut resampler = Resampler::new(start.sample_rate).expect("a listed stream rate");
    let mut endpointer = state.endpointer(
        EndpointConfig {
            min_silence_ms,
            max_segment_ms,
        },
        None,
    );
    if !send(&mut socket, json!({"type":"ready","version":1,"session_id":&*session,"request_id":&*ids.request,
        "sample_rate":start.sample_rate,"format":"pcm_s16le","max_chunk_bytes":32000,"credit_samples":rate,
        "max_audio_samples":null,"partial_mode":if start.partials {"revision"} else {"final_only"},
        "deltas":start.deltas,"mode":"continuous","min_silence_ms":min_silence_ms,
        "max_segment_ms":max_segment_ms})).await {
        return;
    }
    let opts = |final_pass, turn_key, windows, deltas| AsrOpts {
        final_pass,
        ids: Some(RequestIds {
            session_end: false,
            turn_key,
            ..ids.with_new_request()
        }),
        windows,
        deltas,
        report: None,
        ..Default::default()
    };
    let launch = |(segment, stream): &(Segment, Option<Arc<parking_lot::Mutex<WindowCache>>>)|
     -> Result<Flight, SubmitError> {
        let mut samples = segment.samples.clone();
        if samples.len() < SAMPLE_RATE as usize / 2 {
            samples.resize(SAMPLE_RATE as usize / 2, 0.0);
        }
        append_final_padding(
            &mut samples,
            finalization.final_padding_samples,
            finalization.final_padding_amplitude,
        );
        let run = crate::serve::turns::StageRun::start(
            &ids,
            crate::serve::turns::Kind::Asr,
            &start.model,
            state.metrics(&start.model),
            Instant::now(),
            true,
        );
        let (tx, deltas) = mpsc::unbounded_channel();
        let cancel = Cancellation(Arc::new(AtomicBool::new(false)));
        let work = route.submit(
            samples,
            start.language.clone(),
            start.prompt.clone(),
            cancel.0.clone(),
            opts(true, run.key(), stream.clone(), start.deltas.then_some(tx)),
        )?;
        Ok(Flight {
            segment: segment.index,
            start_ms: segment.start / 16,
            end_ms: segment.end / 16,
            work,
            deltas,
            shown: String::new(),
            deadline: state
                .request_timeout
                .map(|t| tokio::time::Instant::now() + t),
            run,
            _cancel: cancel,
            _stream: stream.clone(),
        })
    };
    // A closed segment takes its engine stream along (stream finals).
    let closed = |segments: Vec<Segment>,
                  partial_segment: u64,
                  windows: &Arc<parking_lot::Mutex<WindowCache>>| {
        segments
            .into_iter()
            .map(|segment| {
                let stream =
                    (streaming && segment.index == partial_segment).then(|| windows.clone());
                (segment, stream)
            })
            .collect::<Vec<_>>()
    };
    let mut credit = rate;
    let mut sequence = 0u64;
    let mut waiting: VecDeque<(Segment, Option<Arc<parking_lot::Mutex<WindowCache>>>)> =
        VecDeque::new();
    let mut flights: VecDeque<Flight> = VecDeque::new();
    let mut emitted = 0u64;
    let mut finishing = false;
    let mut partial: Option<(
        u64,
        Cancellation,
        oneshot::Receiver<crate::Result<Transcript>>,
    )> = None;
    let (mut partial_segment, mut partial_at, mut revision) = (u64::MAX, 0usize, 0u64);
    let mut last_partial = String::new();
    let mut windows: Arc<parking_lot::Mutex<WindowCache>> = Default::default();
    let mut ping =
        tokio::time::interval_at(tokio::time::Instant::now() + PING_INTERVAL, PING_INTERVAL);
    let mut last_pong = tokio::time::Instant::now();
    let mut idle_at = tokio::time::Instant::now() + state.idle_timeout;
    loop {
        while flights.len() < MAX_SEGMENTS_IN_FLIGHT {
            let Some(segment) = waiting.front() else {
                break;
            };
            match launch(segment) {
                Ok(flight) => {
                    waiting.pop_front();
                    flights.push_back(flight);
                }
                Err(SubmitError::Full) if !flights.is_empty() => break,
                Err(SubmitError::Full) => {
                    send(&mut socket, json!({"type":"error","message":"ASR queue full","code":"overloaded","terminal":true})).await;
                    return;
                }
                Err(SubmitError::Closed) => {
                    send(&mut socket, json!({"type":"error","message":"ASR engine unavailable","code":"unavailable","terminal":true})).await;
                    return;
                }
            }
        }
        if finishing && flights.is_empty() && waiting.is_empty() {
            send(&mut socket, json!({"type":"done","segments":emitted})).await;
            let close = Message::Close(Some(axum::extract::ws::CloseFrame {
                code: 1000,
                reason: "done".into(),
            }));
            let _ = tokio::time::timeout(Duration::from_secs(5), socket.send(close)).await;
            return;
        }
        let backpressured = flights.len() + waiting.len() >= MAX_SEGMENTS_IN_FLIGHT;
        if !finishing && !backpressured && credit < rate {
            let grant = rate - credit;
            credit = rate;
            if !send(&mut socket, json!({"type":"credit","credit_samples":grant})).await {
                return;
            }
        }
        if finishing || backpressured {
            // The client may not send: no idle deadline while the server holds it up.
            idle_at = tokio::time::Instant::now() + state.idle_timeout;
        }
        let message = tokio::select! {
            m = tokio::time::timeout_at(idle_at, socket.recv()) => match m {
                Ok(Some(Ok(m))) => m,
                Err(_) => {
                    idle_close(&mut socket, state.idle_timeout).await;
                    return;
                }
                _ => return,
            },
            event = front_event(&mut flights), if !flights.is_empty() => {
                match event {
                    FrontEvent::Delta(delta) => {
                        let f = flights.front_mut().expect("guarded");
                        f.shown.push_str(&delta);
                        if !send(&mut socket, json!({"type":"delta","segment":f.segment,"text":delta})).await {
                            return;
                        }
                    }
                    FrontEvent::Timeout => {
                        // Dropping the flight cancels its work without waiting for a stalled engine;
                        // the work releases its slot and ingress when it ends.
                        let f = flights.pop_front().expect("guarded");
                        emitted += 1;
                        if !send(&mut socket, json!({"type":"error","segment":f.segment,"message":DEADLINE,
                            "code":"timeout","terminal":false})).await {
                            return;
                        }
                    }
                    FrontEvent::Done(result) => {
                        let mut f = flights.pop_front().expect("guarded");
                        emitted += 1;
                        if partial.as_ref().is_some_and(|p| p.0 == f.segment) {
                            partial = None;
                        }
                        let sent = match result {
                            Ok(Ok(result)) => {
                                if start.deltas {
                                    // A route that decodes without deltas (the cohort engine)
                                    // sends the whole text as one delta.
                                    while let Ok(delta) = f.deltas.try_recv() {
                                        f.shown.push_str(&delta);
                                        send(&mut socket, json!({"type":"delta","segment":f.segment,"text":delta})).await;
                                    }
                                    if let Some(rest) = result.text.strip_prefix(f.shown.as_str()).filter(|r| !r.is_empty()) {
                                        send(&mut socket, json!({"type":"delta","segment":f.segment,"text":rest})).await;
                                    }
                                }
                                f.run.first();
                                f.run.done();
                                send(&mut socket, json!({"type":"final","segment":f.segment,"start_ms":f.start_ms,
                                    "end_ms":f.end_ms,"text":result.text,"language":result.language,
                                    "stable_prefix_bytes":result.text.len(),"turn_id":f.run.turn_id.as_deref(),
                                    "traceparent":f.run.traceparent(),"server_timing":f.run.timing().header()})).await
                            }
                            Ok(Err(error)) => {
                                let code = match &error {
                                    crate::RuntimeError::Overloaded(_) => Some("overloaded"),
                                    crate::RuntimeError::Unavailable(_) => Some("unavailable"),
                                    _ => None,
                                };
                                send(&mut socket, json!({"type":"error","segment":f.segment,"message":error.to_string(),
                                    "code":code,"terminal":false})).await
                            }
                            Err(_) => {
                                send(&mut socket, json!({"type":"error","segment":f.segment,
                                    "message":"ASR engine response channel closed","terminal":false})).await
                            }
                        };
                        if !sent {
                            return;
                        }
                    }
                }
                continue;
            }
            Ok(result) = async { (&mut partial.as_mut().expect("guarded").2).await }, if partial.is_some() => {
                let (segment, _, _) = partial.take().expect("guarded");
                if let Ok(result) = result {
                    if start.partials && segment == partial_segment && segment >= emitted {
                        revision += 1;
                        let stable = common_prefix_bytes(&last_partial, &result.text);
                        if !send(&mut socket, json!({"type":"partial","segment":segment,"revision":revision,
                            "text":result.text,"language":result.language,"stable_prefix_bytes":stable})).await {
                            return;
                        }
                        last_partial = result.text;
                    }
                }
                continue;
            }
            _ = ping.tick() => {
                if last_pong.elapsed() >= PONG_TIMEOUT {
                    going_away(&mut socket, "ping timeout").await;
                    return;
                }
                if socket.send(Message::Ping(Vec::new())).await.is_err() {
                    return;
                }
                continue;
            }
            Ok(()) = shutdown.changed() => {
                if *shutdown.borrow() && !finishing {
                    going_away(&mut socket, SHUTTING_DOWN).await;
                    return;
                }
                continue;
            }
        };
        match message {
            Message::Binary(bytes) if !finishing => {
                if bytes.len() < 10
                    || bytes.len() > 32008
                    || (bytes.len() - 8) % 2 != 0
                    || u64::from_le_bytes(bytes[..8].try_into().unwrap()) != sequence
                    || (bytes.len() - 8) / 2 > credit
                {
                    send(&mut socket, json!({"type":"error","message":"invalid PCM sequence or credit exceeded","terminal":true})).await;
                    return;
                }
                idle_at = tokio::time::Instant::now() + state.idle_timeout;
                sequence += 1;
                credit -= (bytes.len() - 8) / 2;
                let pcm: Vec<f32> = bytes[8..]
                    .chunks_exact(2)
                    .map(|b| i16::from_le_bytes([b[0], b[1]]) as f32 / 32768.0)
                    .collect();
                let segments = endpointer.push(&resampler.push(&pcm));
                waiting.extend(closed(segments, partial_segment, &windows));
                if (start.partials || streaming) && partial.is_none() {
                    let open = if streaming {
                        endpointer.open_kept_audio()
                    } else {
                        endpointer.open_audio()
                    };
                    if let Some((segment, audio)) = open {
                        if segment != partial_segment {
                            (partial_segment, partial_at, revision) = (segment, 0, 0);
                            last_partial.clear();
                            windows = Default::default();
                        }
                        if audio.len() >= (partial_at + stride).max(SAMPLE_RATE as usize / 2) {
                            partial_at = audio.len();
                            let cancel = Cancellation(Arc::new(AtomicBool::new(false)));
                            // A full queue skips this partial; the next stride retries.
                            if let Ok(work) = route.submit(
                                audio.to_vec(),
                                start.language.clone(),
                                start.prompt.clone(),
                                cancel.0.clone(),
                                opts(false, None, Some(windows.clone()), None),
                            ) {
                                partial = Some((segment, cancel, work));
                            }
                        }
                    }
                }
            }
            Message::Text(text) if !finishing => {
                match serde_json::from_str::<serde_json::Value>(&text)
                    .ok()
                    .and_then(|v| v["type"].as_str().map(str::to_owned))
                    .as_deref()
                {
                    Some("finish") => {
                        finishing = true;
                        partial = None;
                        let tail = resampler.finish();
                        let mut segments = endpointer.push(&tail);
                        segments.extend(endpointer.finish());
                        waiting.extend(closed(segments, partial_segment, &windows));
                    }
                    Some("cancel") => return,
                    _ => {
                        send(&mut socket, json!({"type":"error","message":"expected finish or cancel","terminal":true})).await;
                        return;
                    }
                }
            }
            Message::Text(text)
                if serde_json::from_str::<serde_json::Value>(&text)
                    .ok()
                    .is_some_and(|v| v["type"] == "cancel") =>
            {
                return
            }
            Message::Pong(_) => last_pong = tokio::time::Instant::now(),
            Message::Ping(_) => {}
            Message::Close(_) => return,
            _ => {
                send(&mut socket, json!({"type":"error","message":"input sent after finish or invalid event","terminal":true})).await;
                return;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{body::Body, http::Request};
    use futures::{SinkExt, StreamExt};
    use http_body_util::BodyExt;
    use tower::ServiceExt;

    #[test]
    fn final_padding_noise_is_bounded_and_deterministic() {
        let mut left = vec![0.5];
        let mut right = left.clone();
        append_final_padding(&mut left, 1024, 100.0 / 32768.0);
        append_final_padding(&mut right, 1024, 100.0 / 32768.0);
        assert_eq!(left, right);
        assert!(left[1..].iter().any(|sample| *sample != 0.0));
        assert!(left[1..]
            .iter()
            .all(|sample| sample.abs() <= 100.0 / 32768.0));
    }

    #[tokio::test]
    async fn mux_forms_one_batch_and_preserves_member_results() {
        struct Batched {
            sizes: Arc<std::sync::Mutex<Vec<usize>>>,
            sample_lengths: Arc<std::sync::Mutex<Vec<usize>>>,
        }
        impl Transcriber for Batched {
            fn language(&self, language: Option<&str>) -> crate::Result<Option<String>> {
                Ok(language.map(str::to_owned))
            }
            fn batch_capacity(&self) -> usize {
                4
            }
            fn transcribe(
                &mut self,
                _: &[f32],
                _: Option<&str>,
                _: &str,
                _: &AtomicBool,
            ) -> crate::Result<Transcript> {
                unreachable!("batch override must be used")
            }
            fn transcribe_batch(
                &mut self,
                requests: &[TranscriptionInput<'_>],
            ) -> crate::Result<Vec<crate::Result<Transcript>>> {
                self.sizes.lock().unwrap().push(requests.len());
                self.sample_lengths
                    .lock()
                    .unwrap()
                    .extend(requests.iter().map(|request| request.samples.len()));
                Ok(requests
                    .iter()
                    .map(|request| {
                        if request.cancel.load(Ordering::Relaxed) {
                            Err(crate::RuntimeError::Rejected("cancelled".into()))
                        } else {
                            Ok(Transcript {
                                text: request.context.to_owned(),
                                language: request.language.map(str::to_owned),
                            })
                        }
                    })
                    .collect())
            }
        }
        let sizes = Arc::new(std::sync::Mutex::new(Vec::new()));
        let sample_lengths = Arc::new(std::sync::Mutex::new(Vec::new()));
        let (mux, _, _) = AsrMux::spawn(Box::new(Batched {
            sizes: sizes.clone(),
            sample_lengths: sample_lengths.clone(),
        }));
        let cancels: Vec<_> = (0..4).map(|i| Arc::new(AtomicBool::new(i == 2))).collect();
        let mut replies = Vec::new();
        for (i, cancel) in cancels.into_iter().enumerate() {
            replies.push(
                mux.submit(
                    vec![i as f32; i + 1],
                    Some(format!("language-{i}")),
                    format!("request-{i}"),
                    cancel,
                )
                .unwrap(),
            );
        }
        for (i, reply) in replies.into_iter().enumerate() {
            let result = reply.await.unwrap();
            if i == 2 {
                assert!(result.is_err());
            } else {
                let result = result.unwrap();
                assert_eq!(result.text, format!("request-{i}"));
                assert_eq!(
                    result.language.as_deref(),
                    Some(format!("language-{i}").as_str())
                );
            }
        }
        assert_eq!(*sizes.lock().unwrap(), [4]);
        assert_eq!(*sample_lengths.lock().unwrap(), [4, 3, 2, 1]);
        let stats = mux.metrics.serving.asr.snapshot().unwrap();
        assert_eq!(
            (stats.jobs, stats.completed, stats.cancelled, stats.errors),
            (4, 3, 1, 0)
        );
        assert_eq!((stats.queued, stats.running), (0, 0));
        assert_eq!(
            (
                stats.e2e.count,
                stats.queue.count,
                stats.first_transcript.count
            ),
            (4, 4, 3)
        );
    }

    #[tokio::test]
    async fn cohort_partials_continue_the_recording_stream() {
        #[derive(Default)]
        struct Log {
            opened: u64,
            pushed: Vec<(u64, usize)>,
            closed: Vec<u64>,
        }
        struct Streaming(Arc<parking_lot::Mutex<Log>>);
        impl Transcriber for Streaming {
            fn language(&self, _: Option<&str>) -> crate::Result<Option<String>> {
                Ok(None)
            }
            fn transcribe(
                &mut self,
                samples: &[f32],
                _: Option<&str>,
                _: &str,
                _: &AtomicBool,
            ) -> crate::Result<Transcript> {
                Ok(Transcript {
                    text: format!("final {}", samples.len()),
                    language: None,
                })
            }
            fn stream_open(&mut self) -> crate::Result<Option<u64>> {
                let mut log = self.0.lock();
                log.opened += 1;
                Ok(Some(log.opened))
            }
            fn stream_push(
                &mut self,
                id: u64,
                samples: &[f32],
                _: &mut dyn FnMut(&str),
            ) -> crate::Result<String> {
                let mut log = self.0.lock();
                log.pushed.push((id, samples.len()));
                Ok(format!("stream {id}"))
            }
            fn stream_close(&mut self, id: u64) {
                self.0.lock().closed.push(id);
            }
        }
        let log = Arc::new(parking_lot::Mutex::new(Log::default()));
        let (mux, _, _) = AsrMux::spawn(Box::new(Streaming(log.clone())));
        let recording: Arc<parking_lot::Mutex<WindowCache>> = Default::default();
        let run = |samples: usize, stream| {
            mux.submit_with(
                vec![0.0; samples],
                None,
                String::new(),
                Arc::new(AtomicBool::new(false)),
                None,
                stream,
                false,
            )
            .unwrap()
        };
        assert_eq!(
            run(100, Some(Arc::downgrade(&recording)))
                .await
                .unwrap()
                .unwrap()
                .text,
            "stream 1"
        );
        assert_eq!(
            run(250, Some(Arc::downgrade(&recording)))
                .await
                .unwrap()
                .unwrap()
                .text,
            "stream 1"
        );
        assert_eq!(run(300, None).await.unwrap().unwrap().text, "final 300");
        drop(recording);
        let next: Arc<parking_lot::Mutex<WindowCache>> = Default::default();
        assert_eq!(
            run(50, Some(Arc::downgrade(&next)))
                .await
                .unwrap()
                .unwrap()
                .text,
            "stream 2"
        );
        let log = log.lock();
        assert_eq!(log.pushed, [(1, 100), (1, 150), (2, 50)]);
        assert_eq!(log.closed, [1]);
    }

    #[tokio::test]
    async fn stream_jobs_step_a_window_per_round_and_a_superseded_partial_never_runs() {
        type Round = Vec<(u64, usize, bool)>;
        /// A window per 100 samples (a final two more); each round waits for the test's go.
        struct Rounds {
            rounds: std::sync::mpsc::Sender<Round>,
            go: std::sync::mpsc::Receiver<()>,
            streams: std::collections::HashMap<u64, (usize, usize)>,
        }
        impl Transcriber for Rounds {
            fn language(&self, _: Option<&str>) -> crate::Result<Option<String>> {
                Ok(None)
            }
            fn transcribe(
                &mut self,
                _: &[f32],
                _: Option<&str>,
                _: &str,
                _: &AtomicBool,
            ) -> crate::Result<Transcript> {
                Err(crate::RuntimeError::Rejected("offline".into()))
            }
            fn stream_open(&mut self) -> crate::Result<Option<u64>> {
                let id = self.streams.len() as u64 + 1;
                self.streams.insert(id, (0, 0));
                Ok(Some(id))
            }
            fn stream_finals(&self) -> bool {
                true
            }
            fn stream_slots(&self) -> Option<usize> {
                Some(8)
            }
            fn stream_push_round(
                &mut self,
                pushes: &[StreamPush<'_>],
            ) -> Vec<crate::Result<Option<String>>> {
                let round = pushes.iter().map(|p| (p.id, p.samples.len(), p.finish));
                self.rounds.send(round.collect()).unwrap();
                self.go.recv().unwrap();
                pushes
                    .iter()
                    .map(|push| {
                        let (samples, stepped) = self.streams.get_mut(&push.id).unwrap();
                        *samples += push.samples.len();
                        let windows = *samples / 100 + if push.finish { 2 } else { 0 };
                        *stepped += 1;
                        Ok((*stepped == windows).then(|| format!("{} {stepped}", push.id)))
                    })
                    .collect()
            }
        }
        let (rounds, observed) = std::sync::mpsc::channel();
        let (go, gate) = std::sync::mpsc::channel();
        let engine = Rounds {
            rounds,
            go: gate,
            streams: Default::default(),
        };
        let (mux, _, _) = AsrMux::spawn(Box::new(engine));
        let recordings: [Arc<parking_lot::Mutex<WindowCache>>; 3] = Default::default();
        let submit = |recording: usize, samples: usize, finish: bool| {
            mux.submit_with(
                vec![0.0; samples],
                None,
                String::new(),
                Arc::new(AtomicBool::new(false)),
                None,
                Some(Arc::downgrade(&recordings[recording])),
                finish,
            )
            .unwrap()
        };
        let round = |expected: Round| {
            let pushes = observed.recv_timeout(Duration::from_secs(5)).unwrap();
            assert_eq!(pushes, expected);
            go.send(()).unwrap();
        };
        let text = |reply: crate::Result<Transcript>| reply.unwrap().text;
        let a = submit(0, 100, false);
        round(vec![(1, 100, false)]);
        assert_eq!(text(a.await.unwrap()), "1 1");
        let b = submit(1, 100, false);
        round(vec![(2, 100, false)]);
        assert_eq!(text(b.await.unwrap()), "2 1");
        // A's final has four windows to go; B's final supersedes a partial nobody awaits.
        let mut a = submit(0, 300, true);
        let observed_round = observed.recv_timeout(Duration::from_secs(5)).unwrap();
        assert_eq!(observed_round, vec![(1, 200, true)]);
        drop(submit(1, 200, false));
        let mut b = submit(1, 300, true);
        go.send(()).unwrap();
        let observed_round = observed.recv_timeout(Duration::from_secs(5)).unwrap();
        assert_eq!(observed_round, vec![(1, 0, true), (2, 200, true)]);
        // A new recording's partial answers in its first round, between the finals' rounds.
        let c = submit(2, 100, false);
        go.send(()).unwrap();
        round(vec![(1, 0, true), (2, 0, true), (3, 100, false)]);
        assert_eq!(text(c.await.unwrap()), "3 1");
        assert!(a.try_recv().is_err() && b.try_recv().is_err());
        round(vec![(1, 0, true), (2, 0, true)]);
        assert_eq!(text(a.await.unwrap()), "1 5");
        round(vec![(2, 0, true)]);
        assert_eq!(text(b.await.unwrap()), "2 5");
    }

    #[tokio::test]
    async fn a_lone_upload_runs_offline_and_a_burst_steps_as_upload_streams() {
        type Round = Vec<(u64, usize)>;
        /// Two upload streams a round, a window per 100 samples; each call waits for the go.
        struct Uploads {
            rounds: std::sync::mpsc::Sender<Round>,
            go: std::sync::mpsc::Receiver<()>,
            streams: HashMap<u64, (usize, usize)>,
            opened: u64,
        }
        impl Transcriber for Uploads {
            fn language(&self, _: Option<&str>) -> crate::Result<Option<String>> {
                Ok(None)
            }
            fn transcribe(
                &mut self,
                samples: &[f32],
                _: Option<&str>,
                _: &str,
                _: &AtomicBool,
            ) -> crate::Result<Transcript> {
                self.rounds.send(vec![(0, samples.len())]).unwrap();
                self.go.recv().unwrap();
                Ok(Transcript {
                    text: format!("offline {}", samples.len()),
                    language: None,
                })
            }
            fn accepts_context(&self) -> bool {
                false
            }
            fn stream_slots(&self) -> Option<usize> {
                Some(4)
            }
            fn upload_batch(&self) -> usize {
                2
            }
            fn upload_open(&mut self) -> crate::Result<Option<u64>> {
                self.opened += 1;
                self.streams.insert(self.opened, (0, 0));
                Ok(Some(self.opened))
            }
            fn stream_push_round(
                &mut self,
                pushes: &[StreamPush<'_>],
            ) -> Vec<crate::Result<Option<String>>> {
                let round = pushes.iter().map(|p| (p.id, p.samples.len()));
                self.rounds.send(round.collect()).unwrap();
                self.go.recv().unwrap();
                pushes
                    .iter()
                    .map(|push| {
                        assert!(push.finish);
                        let (samples, stepped) = self.streams.get_mut(&push.id).unwrap();
                        *samples += push.samples.len();
                        *stepped += 1;
                        Ok((*stepped == *samples / 100).then(|| format!("upload {stepped}")))
                    })
                    .collect()
            }
        }
        let (rounds, observed) = std::sync::mpsc::channel();
        let (go, gate) = std::sync::mpsc::channel();
        let engine = Uploads {
            rounds,
            go: gate,
            streams: Default::default(),
            opened: 0,
        };
        let (mux, uploads, _) = AsrMux::spawn(Box::new(engine));
        assert_eq!((uploads, mux.stream_slots), (8, Some(2)));
        let submit_with = |samples: usize, context: &str| {
            mux.submit_with(
                vec![0.0; samples],
                None,
                context.to_owned(),
                Arc::new(AtomicBool::new(false)),
                None,
                None,
                true,
            )
            .unwrap()
        };
        let submit = |samples: usize| submit_with(samples, "");
        let round = |expected: Round| {
            let pushes = observed.recv_timeout(Duration::from_secs(5)).unwrap();
            assert_eq!(pushes, expected);
            go.send(()).unwrap();
        };
        let text = |reply: crate::Result<Transcript>| reply.unwrap().text;
        // Alone: the offline pass. Three more queue behind it and step as upload streams, two
        // at a time, oldest first; the third opens when the second finishes.
        let a = submit(200);
        let observed_round = observed.recv_timeout(Duration::from_secs(5)).unwrap();
        assert_eq!(observed_round, vec![(0, 200)]);
        let (b, c, d) = (submit(300), submit(100), submit(200));
        go.send(()).unwrap();
        assert_eq!(text(a.await.unwrap()), "offline 200");
        round(vec![(1, 300), (2, 100)]);
        assert_eq!(text(c.await.unwrap()), "upload 1");
        round(vec![(1, 0), (3, 200)]);
        round(vec![(1, 0), (3, 0)]);
        assert_eq!(text(b.await.unwrap()), "upload 3");
        assert_eq!(text(d.await.unwrap()), "upload 2");
        // A prompt the engine cannot take is refused in a burst as it is offline.
        let e = submit(100);
        let observed_round = observed.recv_timeout(Duration::from_secs(5)).unwrap();
        assert_eq!(observed_round, vec![(0, 100)]);
        let (prompted, f) = (submit_with(100, "a prompt"), submit(100));
        go.send(()).unwrap();
        assert_eq!(text(e.await.unwrap()), "offline 100");
        assert!(prompted
            .await
            .unwrap()
            .is_err_and(|e| e.to_string().contains(crate::asr::CONTEXT_UNSUPPORTED)));
        round(vec![(4, 100)]);
        assert_eq!(text(f.await.unwrap()), "upload 1");
        assert!(observed.try_recv().is_err());
    }

    #[tokio::test]
    async fn cohort_reopens_a_stream_whose_push_failed() {
        #[derive(Default)]
        struct Log {
            opened: u64,
            pushed: Vec<(u64, usize)>,
            closed: Vec<u64>,
        }
        struct Failing(Arc<parking_lot::Mutex<Log>>);
        impl Transcriber for Failing {
            fn language(&self, _: Option<&str>) -> crate::Result<Option<String>> {
                Ok(None)
            }
            fn transcribe(
                &mut self,
                _: &[f32],
                _: Option<&str>,
                _: &str,
                _: &AtomicBool,
            ) -> crate::Result<Transcript> {
                unreachable!("partials stream")
            }
            fn stream_open(&mut self) -> crate::Result<Option<u64>> {
                let mut log = self.0.lock();
                log.opened += 1;
                Ok(Some(log.opened))
            }
            fn stream_push(
                &mut self,
                id: u64,
                samples: &[f32],
                _: &mut dyn FnMut(&str),
            ) -> crate::Result<String> {
                let mut log = self.0.lock();
                log.pushed.push((id, samples.len()));
                if log.pushed.len() == 2 {
                    return Err(crate::RuntimeError::Msg("step failed".into()));
                }
                Ok(format!("stream {id}"))
            }
            fn stream_close(&mut self, id: u64) {
                self.0.lock().closed.push(id);
            }
        }
        let log = Arc::new(parking_lot::Mutex::new(Log::default()));
        let (mux, _, _) = AsrMux::spawn(Box::new(Failing(log.clone())));
        let recording: Arc<parking_lot::Mutex<WindowCache>> = Default::default();
        let run = |samples: usize| {
            mux.submit_with(
                vec![0.0; samples],
                None,
                String::new(),
                Arc::new(AtomicBool::new(false)),
                None,
                Some(Arc::downgrade(&recording)),
                false,
            )
            .unwrap()
        };
        assert_eq!(run(100).await.unwrap().unwrap().text, "stream 1");
        assert!(run(250).await.unwrap().is_err());
        assert_eq!(run(300).await.unwrap().unwrap().text, "stream 2");
        let log = log.lock();
        assert_eq!(log.pushed, [(1, 100), (1, 150), (2, 300)]);
        assert_eq!(log.closed, [1]);
    }

    /// An engine that cannot condition on a prompt refuses one on the stream path as offline: a
    /// final continuing an open stream used to drop its context and answer.
    #[tokio::test]
    async fn a_streamed_final_refuses_a_prompt_the_engine_cannot_take() {
        struct NoContext;
        impl Transcriber for NoContext {
            fn language(&self, _: Option<&str>) -> crate::Result<Option<String>> {
                Ok(None)
            }
            fn accepts_context(&self) -> bool {
                false
            }
            fn transcribe(
                &mut self,
                _: &[f32],
                _: Option<&str>,
                context: &str,
                _: &AtomicBool,
            ) -> crate::Result<Transcript> {
                if !context.is_empty() {
                    return Err(crate::RuntimeError::Rejected(
                        crate::asr::CONTEXT_UNSUPPORTED.into(),
                    ));
                }
                Ok(Transcript {
                    text: "offline".into(),
                    language: None,
                })
            }
            fn stream_open(&mut self) -> crate::Result<Option<u64>> {
                Ok(Some(1))
            }
            fn stream_push(
                &mut self,
                _: u64,
                _: &[f32],
                _: &mut dyn FnMut(&str),
            ) -> crate::Result<String> {
                Ok("streamed".into())
            }
            fn stream_finals(&self) -> bool {
                true
            }
        }
        let (mux, _, _) = AsrMux::spawn(Box::new(NoContext));
        let recording: Arc<parking_lot::Mutex<WindowCache>> = Default::default();
        let run = |samples: usize, context: &str, finish: bool, stream: bool| {
            mux.submit_with(
                vec![0.0; samples],
                None,
                context.to_owned(),
                Arc::new(AtomicBool::new(false)),
                None,
                stream.then(|| Arc::downgrade(&recording)),
                finish,
            )
            .unwrap()
        };
        assert_eq!(
            run(100, "", false, true).await.unwrap().unwrap().text,
            "streamed"
        );
        let unsupported = |r: crate::Result<Transcript>| {
            r.is_err_and(|e| e.to_string().contains(crate::asr::CONTEXT_UNSUPPORTED))
        };
        assert!(
            unsupported(run(150, "a prompt", true, true).await.unwrap()),
            "streamed final"
        );
        assert!(
            unsupported(run(150, "a prompt", true, false).await.unwrap()),
            "offline final"
        );
        assert!(
            unsupported(run(200, "a prompt", false, true).await.unwrap()),
            "partial"
        );
    }

    #[tokio::test]
    async fn cohort_streams_growing_text_as_deltas() {
        struct Growing;
        impl Transcriber for Growing {
            fn language(&self, _: Option<&str>) -> crate::Result<Option<String>> {
                Ok(None)
            }
            fn transcribe(
                &mut self,
                _: &[f32],
                _: Option<&str>,
                _: &str,
                _: &AtomicBool,
            ) -> crate::Result<Transcript> {
                Ok(Transcript {
                    text: "Hello world".into(),
                    language: None,
                })
            }
            fn transcribe_streaming(
                &mut self,
                _: &[f32],
                _: Option<&str>,
                _: &str,
                _: &AtomicBool,
                on_text: &mut dyn FnMut(&str),
            ) -> crate::Result<Transcript> {
                for text in ["Hello", "Hello", "Hello wor", "Hello world"] {
                    on_text(text);
                }
                Ok(Transcript {
                    text: "Hello world".into(),
                    language: None,
                })
            }
        }
        let (mux, _, _) = AsrMux::spawn(Box::new(Growing));
        let (tx, mut rx) = mpsc::unbounded_channel();
        let result = mux
            .submit_with(
                vec![0.0],
                None,
                String::new(),
                Arc::new(AtomicBool::new(false)),
                Some(tx),
                None,
                false,
            )
            .unwrap()
            .await
            .unwrap()
            .unwrap();
        let mut deltas = Vec::new();
        while let Ok(delta) = rx.try_recv() {
            deltas.push(delta);
        }
        assert_eq!(deltas, ["Hello", " wor", "ld"]);
        assert_eq!(result.text, deltas.concat());
    }

    #[tokio::test]
    async fn mux_rejects_only_after_its_bounded_queue_is_full() {
        assert_eq!(bounded_queue(AsrMux::spawn).await, 4);
    }

    #[tokio::test]
    async fn serve_packet_mux_queues_a_burst() {
        let spawn = |e| {
            AsrMux::spawn_with(
                e,
                Arc::new(crate::obs::Metrics::default()),
                SERVE_PACKET_QUEUE,
            )
        };
        assert_eq!(bounded_queue(spawn).await, SERVE_PACKET_QUEUE);
    }

    /// Holds one transcription, fills the queue, checks the next submit is refused; returns the depth.
    async fn bounded_queue(
        spawn: impl FnOnce(Box<dyn Transcriber>) -> (AsrMux, usize, FinalizationPolicy),
    ) -> usize {
        struct Held {
            started: Arc<tokio::sync::Notify>,
            release: Arc<(std::sync::Mutex<bool>, std::sync::Condvar)>,
        }
        impl Transcriber for Held {
            fn language(&self, _: Option<&str>) -> crate::Result<Option<String>> {
                Ok(None)
            }
            fn transcribe(
                &mut self,
                _: &[f32],
                _: Option<&str>,
                _: &str,
                _: &AtomicBool,
            ) -> crate::Result<Transcript> {
                self.started.notify_one();
                let (lock, condition) = &*self.release;
                let mut released = lock.lock().unwrap();
                while !*released {
                    released = condition.wait(released).unwrap();
                }
                Ok(Transcript {
                    text: "done".into(),
                    language: None,
                })
            }
        }
        let started = Arc::new(tokio::sync::Notify::new());
        let release = Arc::new((std::sync::Mutex::new(false), std::sync::Condvar::new()));
        let (mux, ingress_capacity, _) = spawn(Box::new(Held {
            started: started.clone(),
            release: release.clone(),
        }));
        let submit = || {
            mux.submit(
                vec![0.0],
                None,
                String::new(),
                Arc::new(AtomicBool::new(false)),
            )
        };
        let active = submit().unwrap();
        tokio::time::timeout(Duration::from_secs(5), started.notified())
            .await
            .unwrap();
        let queued: Vec<_> = (0..ingress_capacity).map(|_| submit().unwrap()).collect();
        assert_eq!(submit().unwrap_err(), SubmitError::Full);
        let metrics = mux.metrics.serving.asr.snapshot().unwrap();
        assert_eq!(
            (metrics.running, metrics.queued, metrics.rejected),
            (1, ingress_capacity as u64, 1)
        );
        *release.0.lock().unwrap() = true;
        release.1.notify_one();
        assert!(active.await.unwrap().is_ok());
        for reply in queued {
            assert!(reply.await.unwrap().is_ok());
        }
        ingress_capacity
    }

    struct Fake;
    impl Transcriber for Fake {
        fn language(&self, language: Option<&str>) -> crate::Result<Option<String>> {
            if language.is_some_and(|l| l != "English") {
                return Err(crate::RuntimeError::Rejected("language".into()));
            }
            Ok(language.map(str::to_owned))
        }
        fn transcribe(
            &mut self,
            samples: &[f32],
            language: Option<&str>,
            _: &str,
            cancel: &AtomicBool,
        ) -> crate::Result<Transcript> {
            assert!(samples.len() >= 8000);
            std::thread::sleep(Duration::from_millis(30));
            if cancel.load(Ordering::Relaxed) {
                return Err(crate::RuntimeError::Rejected("cancelled".into()));
            }
            Ok(Transcript {
                text: "hello".into(),
                language: self.language(language)?,
            })
        }
    }

    fn request(model: &str, format: &str) -> Request<Body> {
        request_wav(model, format, 16000, 8000)
    }

    fn request_wav(model: &str, format: &str, sample_rate: u32, samples: usize) -> Request<Body> {
        let mut wav = std::io::Cursor::new(Vec::new());
        let mut writer = hound::WavWriter::new(
            &mut wav,
            hound::WavSpec {
                channels: 1,
                sample_rate,
                bits_per_sample: 16,
                sample_format: hound::SampleFormat::Int,
            },
        )
        .unwrap();
        for _ in 0..samples {
            writer.write_sample(0i16).unwrap();
        }
        writer.finalize().unwrap();
        let mut body=format!("--audio\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\n{model}\r\n--audio\r\nContent-Disposition: form-data; name=\"response_format\"\r\n\r\n{format}\r\n--audio\r\nContent-Disposition: form-data; name=\"file\"; filename=\"test.wav\"\r\nContent-Type: audio/wav\r\n\r\n").into_bytes();
        body.extend(wav.into_inner());
        body.extend(b"\r\n--audio--\r\n");
        Request::post("/v1/audio/transcriptions")
            .header("content-type", "multipart/form-data; boundary=audio")
            .body(Body::from(body))
            .unwrap()
    }

    fn upload(path: &str, fields: &[(&str, &str)], samples: &[f32]) -> Request<Body> {
        let mut wav = std::io::Cursor::new(Vec::new());
        let spec = hound::WavSpec {
            channels: 1,
            sample_rate: 16_000,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        let mut writer = hound::WavWriter::new(&mut wav, spec).unwrap();
        for &x in samples {
            writer
                .write_sample((x.clamp(-1.0, 1.0) * 32767.0) as i16)
                .unwrap();
        }
        writer.finalize().unwrap();
        let mut body = Vec::new();
        for (name, value) in fields {
            body.extend(
                format!(
                    "--audio\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}\r\n"
                )
                .bytes(),
            );
        }
        body.extend(b"--audio\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\nContent-Type: audio/wav\r\n\r\n");
        body.extend(wav.into_inner());
        body.extend(b"\r\n--audio--\r\n");
        Request::post(path)
            .header("content-type", "multipart/form-data; boundary=audio")
            .body(Body::from(body))
            .unwrap()
    }

    #[tokio::test]
    async fn vad_answers_silent_uploads_without_the_model_and_reports_speech() {
        let dir = std::path::Path::new("/home/ssm-user/models/silero-vad-v5");
        let Ok(vad) = crate::asr::vad::load(&dir.join("silero_vad.pkt")) else {
            return;
        };
        let reference: serde_json::Value =
            serde_json::from_slice(&std::fs::read(dir.join("reference.json")).unwrap()).unwrap();
        let signal: Vec<f32> = reference["signal"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap() as f32)
            .collect();
        let app = AsrServer::new("test".into(), Fake)
            .with_vad(Arc::new(vad))
            .router(false);
        let text =
            |samples: &[f32]| upload("/v1/audio/transcriptions", &[("model", "test")], samples);
        let response = app.clone().oneshot(text(&[0.0; 16_000])).await.unwrap();
        assert_eq!(
            &response.into_body().collect().await.unwrap().to_bytes()[..],
            br#"{"text":""}"#
        );
        let verbose_silent = upload(
            "/v1/audio/transcriptions",
            &[("model", "test"), ("response_format", "verbose_json")],
            &[0.0; 16_000],
        );
        let response = app.clone().oneshot(verbose_silent).await.unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let val: serde_json::Value =
            serde_json::from_slice(&response.into_body().collect().await.unwrap().to_bytes())
                .unwrap();
        assert_eq!(val["task"], "transcribe");
        assert_eq!(val["text"], "");
        assert_eq!(val["duration"], 1.0);
        assert_eq!(val["language"], "english");
        let response = app.clone().oneshot(text(&signal)).await.unwrap();
        assert_eq!(
            &response.into_body().collect().await.unwrap().to_bytes()[..],
            br#"{"text":"hello"}"#
        );

        let response = app
            .clone()
            .oneshot(upload("/v1/audio/vad", &[("speech_pad_ms", "0")], &signal))
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let detected: serde_json::Value =
            serde_json::from_slice(&response.into_body().collect().await.unwrap().to_bytes())
                .unwrap();
        assert_eq!(detected["duration"], 4.0);
        let segments = detected["segments"].as_array().unwrap();
        assert_eq!(segments.len(), 1);
        // The tone burst spans 1..2 s of the reference signal.
        let (start, end) = (
            segments[0]["start"].as_f64().unwrap(),
            segments[0]["end"].as_f64().unwrap(),
        );
        assert!(
            (0.9..1.2).contains(&start) && (1.8..2.2).contains(&end),
            "{segments:?}"
        );
        let response = app
            .clone()
            .oneshot(upload("/v1/audio/vad", &[("model", "test")], &signal))
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    }

    #[test]
    fn slice_long_segments_merges_splits_and_pads() {
        let rate = SAMPLE_RATE as usize;
        let samples = vec![0.1f32; 90 * rate];
        // Adjacent short spans within 25 s coalesce; a 40 s continuous span splits <= 28 s;
        // a 0.1 s tail pads to the 0.5 s model minimum.
        let slices = slice_long_segments(
            &samples,
            vec![
                0..(10 * rate),
                (12 * rate)..(22 * rate),
                (30 * rate)..(70 * rate),
                (80 * rate)..(80 * rate + rate / 10),
            ],
        );
        assert_eq!(slices.len(), 4);
        assert_eq!(slices[0].len(), 22 * rate);
        assert_eq!(slices[1].len(), 28 * rate);
        assert_eq!(slices[2].len(), 12 * rate);
        assert_eq!(slices[3].len(), rate / 2);
        assert!(slices.iter().all(|s| s.len() <= MAX_SAMPLES));
    }

    #[tokio::test]
    async fn stereo_48k_25s_upload_over_4mb_is_accepted() {
        let app = AsrServer::new("test".into(), Fake).router(false);
        let mut wav = std::io::Cursor::new(Vec::new());
        let mut writer = hound::WavWriter::new(
            &mut wav,
            hound::WavSpec {
                channels: 2,
                sample_rate: 48_000,
                bits_per_sample: 16,
                sample_format: hound::SampleFormat::Int,
            },
        )
        .unwrap();
        // 25 s * 48 kHz * 2 ch * 2 B = 4.8 MB (> old 4 MiB body limit).
        for _ in 0..(25 * 48_000 * 2) {
            writer.write_sample(0i16).unwrap();
        }
        writer.finalize().unwrap();
        let mut body = Vec::new();
        body.extend(
            b"--audio\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\ntest\r\n\
              --audio\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\n\
              Content-Type: audio/wav\r\n\r\n",
        );
        body.extend(wav.into_inner());
        body.extend(b"\r\n--audio--\r\n");
        let req = Request::post("/v1/audio/transcriptions")
            .header("content-type", "multipart/form-data; boundary=audio")
            .body(Body::from(body))
            .unwrap();
        let response = app.oneshot(req).await.unwrap();
        assert_eq!(response.status(), StatusCode::OK);
    }

    /// Detects Hindi unless told the language; reads out a phone number.
    struct Codeswitch(Arc<std::sync::atomic::AtomicUsize>);
    impl Transcriber for Codeswitch {
        fn language(&self, language: Option<&str>) -> crate::Result<Option<String>> {
            Ok(language.map(str::to_owned))
        }
        fn transcribe(
            &mut self,
            _: &[f32],
            language: Option<&str>,
            _: &str,
            _: &AtomicBool,
        ) -> crate::Result<Transcript> {
            self.0.fetch_add(1, Ordering::Relaxed);
            Ok(match language {
                None => Transcript {
                    text: "मेरा नंबर".into(),
                    language: Some("Hindi".into()),
                },
                Some(l) => Transcript {
                    text: "My number is nine one eight seven three four one five three eight."
                        .into(),
                    language: Some(l.into()),
                },
            })
        }
    }

    #[test]
    fn outside_auto_languages_retries_in_the_first() {
        let allowed = ["English".to_owned(), "Spanish".to_owned()];
        assert_eq!(auto_language_retry("Hindi", &allowed), Some("English"));
        assert_eq!(auto_language_retry("spanish", &allowed), None);
        assert_eq!(auto_language_retry("Hindi", &[]), None);
    }

    #[tokio::test]
    async fn default_accepts_any_language_and_writes_numerals() {
        let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let app = AsrServer::new("test".into(), Codeswitch(calls.clone())).router(false);
        let body = |r: Response| async { r.into_body().collect().await.unwrap().to_bytes() };
        let response = app
            .clone()
            .oneshot(upload(
                "/v1/audio/transcriptions",
                &[("model", "test")],
                &[0.1; 16_000],
            ))
            .await
            .unwrap();
        assert_eq!(
            &body(response).await[..],
            r#"{"text":"मेरा नंबर"}"#.as_bytes()
        );
        assert_eq!(calls.load(Ordering::Relaxed), 1);
        let response = app
            .clone()
            .oneshot(upload(
                "/v1/audio/transcriptions",
                &[("model", "test"), ("language", "English")],
                &[0.1; 16_000],
            ))
            .await
            .unwrap();
        assert_eq!(
            &body(response).await[..],
            br#"{"text":"My number is 918-734-1538."}"#
        );
        assert_eq!(calls.load(Ordering::Relaxed), 2);
    }

    #[tokio::test]
    async fn clips_under_half_a_second_are_padded_not_refused() {
        let app = AsrServer::new("test".into(), Fake).router(false);
        let response = app
            .clone()
            .oneshot(upload(
                "/v1/audio/transcriptions",
                &[("model", "test")],
                &[0.0; 1_600],
            ))
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let response = app
            .oneshot(upload(
                "/v1/audio/transcriptions",
                &[("model", "test")],
                &[],
            ))
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    }

    #[test]
    fn echoes_need_eight_consecutive_context_words() {
        let context = "A phone call to the front desk of a US law firm. Callers give their name.";
        assert!(echoes(
            context,
            "Okay. A phone call to the front desk of a US law firm."
        ));
        assert!(!echoes(
            context,
            "I'm calling the law firm about my phone call to the front office."
        ));
        assert!(!echoes("", "anything at all here in this text"));
    }

    #[test]
    fn decoder_loops_collapse_and_speech_stays() {
        assert_eq!(
            collapse_repeats("Beep. Beep. Beep. Beep. Beep. Beep. Hello?").as_deref(),
            Some("Beep. Hello?")
        );
        assert_eq!(
            collapse_repeats(
                "I said thank you, thank you, thank you, thank you, thank you, thank you bye"
            )
            .as_deref(),
            Some("I said thank you, bye")
        );
        for speech in [
            "No, no, no, I didn't.",
            "Okay. Okay. Thank you.",
            "nine one one",
            "",
        ] {
            assert_eq!(collapse_repeats(speech), None);
        }
    }

    /// Reads back any context it is given (a short or near-silent turn under a forced language);
    /// without one, transcribes; with `loop` as the language, overruns its token limit.
    struct Echo(Arc<std::sync::atomic::AtomicUsize>);
    impl Transcriber for Echo {
        fn language(&self, language: Option<&str>) -> crate::Result<Option<String>> {
            Ok(language.map(str::to_owned))
        }
        fn transcribe(
            &mut self,
            _: &[f32],
            language: Option<&str>,
            context: &str,
            _: &AtomicBool,
        ) -> crate::Result<Transcript> {
            self.0.fetch_add(1, Ordering::Relaxed);
            if !context.is_empty() && language == Some("loop") {
                return Err(crate::RuntimeError::Rejected(
                    "ASR exceeded output token limit".into(),
                ));
            }
            let text = if context.is_empty() {
                "Yes, please."
            } else {
                context
            };
            Ok(Transcript {
                text: text.into(),
                language: language.map(str::to_owned),
            })
        }
    }

    #[tokio::test]
    async fn a_transcript_misled_by_its_context_is_redone_without_it() {
        let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let app = AsrServer::new("test".into(), Echo(calls.clone())).router(false);
        let prompt = "A phone call to the front desk of a US law firm. Callers give their name.";
        let body = |r: Response| async { r.into_body().collect().await.unwrap().to_bytes() };
        for language in ["English", "loop"] {
            let before = calls.load(Ordering::Relaxed);
            let fields = [
                ("model", "test"),
                ("language", language),
                ("prompt", prompt),
            ];
            let response = app
                .clone()
                .oneshot(upload("/v1/audio/transcriptions", &fields, &[0.1; 16_000]))
                .await
                .unwrap();
            assert_eq!(
                &body(response).await[..],
                br#"{"text":"Yes, please."}"#,
                "{language}"
            );
            assert_eq!(calls.load(Ordering::Relaxed) - before, 2);
        }
    }

    #[tokio::test]
    async fn vad_route_is_absent_without_a_packet() {
        let app = AsrServer::new("test".into(), Fake).router(false);
        let response = app
            .oneshot(upload("/v1/audio/vad", &[], &[0.0; 16_000]))
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::NOT_FOUND);
    }

    #[tokio::test]
    async fn standalone_discovery_preserves_model_identity_and_audio_capabilities() {
        let app = AsrServer::new("nemotron-asr-0.6b".into(), Fake).router(true);
        let response = app
            .clone()
            .oneshot(Request::get("/v1/models").body(Body::empty()).unwrap())
            .await
            .unwrap();
        let body = response.into_body().collect().await.unwrap().to_bytes();
        let list: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(list["data"][0]["id"], "nemotron-asr-0.6b");
        assert_eq!(
            list["data"][0]["x_plow_endpoints"],
            json!(["audio/transcriptions", "audio/transcriptions/stream"])
        );
        for (name, status) in [("nemotron-asr-0.6b", 200), ("transcribe", 404)] {
            assert_eq!(
                app.clone()
                    .oneshot(
                        Request::get(format!("/v1/models/{name}"))
                            .body(Body::empty())
                            .unwrap()
                    )
                    .await
                    .unwrap()
                    .status(),
                status
            );
            assert_eq!(
                app.clone()
                    .oneshot(request(name, "json"))
                    .await
                    .unwrap()
                    .status(),
                status
            );
        }
    }

    #[tokio::test]
    async fn offline_api_formats_and_admission() {
        let server = AsrServer::new("test".into(), Fake);
        let app = server.clone().router(false);
        for (format, expected) in [("json", r#"{"text":"hello"}"#), ("text", "hello")] {
            let response = app.clone().oneshot(request("test", format)).await.unwrap();
            assert_eq!(response.status(), StatusCode::OK);
            assert_eq!(
                response.into_body().collect().await.unwrap().to_bytes(),
                expected
            );
        }
        let response = app
            .clone()
            .oneshot(request("test", "verbose_json"))
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let val: serde_json::Value =
            serde_json::from_slice(&response.into_body().collect().await.unwrap().to_bytes())
                .unwrap();
        assert_eq!(val["task"], "transcribe");
        assert_eq!(val["text"], "hello");
        assert_eq!(val["duration"], 0.5);

        struct MultilingualFake;
        impl Transcriber for MultilingualFake {
            fn language(&self, language: Option<&str>) -> crate::Result<Option<String>> {
                Ok(match language {
                    Some("zh") | Some("chinese") => Some("chinese".into()),
                    Some(other) => Some(other.into()),
                    None => Some("french".into()),
                })
            }
            fn transcribe(
                &mut self,
                _: &[f32],
                language: Option<&str>,
                _: &str,
                _: &AtomicBool,
            ) -> crate::Result<Transcript> {
                Ok(Transcript {
                    text: "bonjour".into(),
                    language: self.language(language)?,
                })
            }
        }
        let multi_app = AsrServer::new("multi".into(), MultilingualFake).router(false);
        // Language omitted -> detected "french" reported
        let req = upload(
            "/v1/audio/transcriptions",
            &[("model", "multi"), ("response_format", "verbose_json")],
            &[0.1; 8000],
        );
        let resp = multi_app.clone().oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let val: serde_json::Value =
            serde_json::from_slice(&resp.into_body().collect().await.unwrap().to_bytes()).unwrap();
        assert_eq!(val["language"], "french");
        assert_eq!(val["text"], "bonjour");

        // Language supplied as "zh" -> normalized "chinese" reported
        let req = upload(
            "/v1/audio/transcriptions",
            &[
                ("model", "multi"),
                ("language", "zh"),
                ("response_format", "verbose_json"),
            ],
            &[0.1; 8000],
        );
        let resp = multi_app.clone().oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let val: serde_json::Value =
            serde_json::from_slice(&resp.into_body().collect().await.unwrap().to_bytes()).unwrap();
        assert_eq!(val["language"], "chinese");

        assert_eq!(
            app.clone()
                .oneshot(request("missing", "json"))
                .await
                .unwrap()
                .status(),
            StatusCode::NOT_FOUND
        );
        assert_eq!(
            app.clone()
                .oneshot(request("test", "srt"))
                .await
                .unwrap()
                .status(),
            StatusCode::BAD_REQUEST
        );
        for (rate, samples, status) in [
            (7000, 7000, StatusCode::UNSUPPORTED_MEDIA_TYPE),
            (16000, 7999, StatusCode::OK),
            (16000, 480001, StatusCode::PAYLOAD_TOO_LARGE),
        ] {
            assert_eq!(
                app.clone()
                    .oneshot(request_wav("test", "json", rate, samples))
                    .await
                    .unwrap()
                    .status(),
                status
            );
        }
        let upload_capacity = server.uploads.available_permits();
        let permit = server
            .uploads
            .clone()
            .acquire_many_owned(upload_capacity as u32)
            .await
            .unwrap();
        assert_eq!(
            app.clone()
                .oneshot(request("test", "json"))
                .await
                .unwrap()
                .status(),
            StatusCode::TOO_MANY_REQUESTS
        );
        drop(permit);
        assert_eq!(
            app.oneshot(
                Request::get("/v1/audio/transcriptions/stream")
                    .body(Body::empty())
                    .unwrap()
            )
            .await
            .unwrap()
            .status(),
            StatusCode::NOT_FOUND
        );
    }

    #[tokio::test]
    async fn dropped_http_audio_stream_cancels_engine_work_and_balances_metrics() {
        struct UntilCancelled(
            Arc<tokio::sync::Notify>,
            Arc<(std::sync::Mutex<bool>, std::sync::Condvar)>,
        );
        impl Transcriber for UntilCancelled {
            fn language(&self, _: Option<&str>) -> crate::Result<Option<String>> {
                Ok(None)
            }
            fn transcribe(
                &mut self,
                _: &[f32],
                _: Option<&str>,
                _: &str,
                cancel: &AtomicBool,
            ) -> crate::Result<Transcript> {
                while !cancel.load(Ordering::Relaxed) {
                    std::thread::sleep(Duration::from_millis(1));
                }
                self.0.notify_one();
                let mut released = self.1 .0.lock().unwrap();
                while !*released {
                    released = self.1 .1.wait(released).unwrap();
                }
                Err(crate::RuntimeError::Rejected("cancelled".into()))
            }
        }
        let cancelled = Arc::new(tokio::sync::Notify::new());
        let release = Arc::new((std::sync::Mutex::new(false), std::sync::Condvar::new()));
        let server = AsrServer::new(
            "test".into(),
            UntilCancelled(cancelled.clone(), release.clone()),
        );
        let (mut parts, body) = request("test", "json").into_parts();
        parts
            .headers
            .insert("x-session-id", "http-cancellation-session".parse().unwrap());
        parts
            .headers
            .insert("x-request-id", "http-cancellation-request".parse().unwrap());
        let ids = RequestIds::from_headers(&parts.headers).unwrap();
        let mut body = body.collect().await.unwrap().to_bytes().to_vec();
        body.truncate(body.len() - b"--audio--\r\n".len());
        body.extend_from_slice(b"--audio\r\nContent-Disposition: form-data; name=\"stream\"\r\n\r\ntrue\r\n--audio--\r\n");
        let response = server
            .clone()
            .router(true)
            .oneshot(Request::from_parts(parts, Body::from(body)))
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        drop(response);
        tokio::time::timeout(Duration::from_secs(1), cancelled.notified())
            .await
            .unwrap();
        let metrics = server.metrics("test").unwrap();
        let retained = ids.begin("test").is_none();
        let running = metrics.serving.asr.running.load(Ordering::Relaxed);
        *release.0.lock().unwrap() = true;
        release.1.notify_one();
        assert!(
            retained,
            "request identity remains in flight until the cancelled worker returns"
        );
        assert_eq!(running, 1);
        tokio::time::timeout(Duration::from_secs(1), async {
            while metrics.serving.asr.cancelled.load(Ordering::Relaxed) == 0 {
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();
        let stats = metrics.serving.asr.snapshot().unwrap();
        assert_eq!(
            (
                stats.jobs,
                stats.cancelled,
                stats.running,
                stats.queued,
                stats.errors
            ),
            (1, 1, 0, 0, 0)
        );
    }

    #[tokio::test]
    async fn standalone_metrics_count_work_and_publish_the_served_identity() {
        let server = AsrServer::new("named-asr".into(), Fake);
        let app = server.clone().router(true);
        let ok = app
            .clone()
            .oneshot(request("named-asr", "json"))
            .await
            .unwrap();
        assert_eq!(ok.status(), StatusCode::OK);
        let bad = app
            .clone()
            .oneshot(request("named-asr", "xml"))
            .await
            .unwrap();
        assert_eq!(bad.status(), StatusCode::BAD_REQUEST);
        let Backend::Cohort { mux, .. } = &server.backend else {
            panic!("cohort")
        };
        let error = mux
            .submit(
                vec![0.0; 8000],
                Some("Invalid".into()),
                String::new(),
                Arc::new(AtomicBool::new(false)),
            )
            .unwrap()
            .await
            .unwrap();
        assert!(error.is_err());
        let response = app
            .clone()
            .oneshot(Request::get("/v1/metrics").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let body = response.into_body().collect().await.unwrap().to_bytes();
        let snapshot: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(snapshot["object"], "runtime.metrics");
        assert!(
            snapshot["started_at_unix_ms"].as_u64().unwrap()
                <= snapshot["observed_at_unix_ms"].as_u64().unwrap()
        );
        let model = &snapshot["models"][0];
        assert_eq!(model["id"], "named-asr");
        assert_eq!(model["requests"], 2);
        assert_eq!(model["completed"], 1);
        assert_eq!(model["asr"]["errors"], 1);
        assert_eq!(model["asr"]["http_requests"], 2);
        assert_eq!(model["asr"]["first_transcript"]["count"], 1);
        assert_eq!(model["asr"]["e2e"]["count"], 2);
        assert!(
            model["ttft"]["p95_ms"].is_null(),
            "audio transcripts must not invent token latency"
        );
        let response = app
            .oneshot(Request::get("/metrics").body(Body::empty()).unwrap())
            .await
            .unwrap();
        let body = response.into_body().collect().await.unwrap().to_bytes();
        let text = String::from_utf8(body.to_vec()).unwrap();
        assert!(
            text.contains("plowrt_asr_jobs_errors_total{model_name=\"named-asr\",engine=\"0\"} 1")
        );
        assert!(text.contains("plowrt_asr_jobs_running{model_name=\"named-asr\",engine=\"0\"} 0"));
    }

    #[tokio::test]
    async fn http_discovery_and_transcription_reuse_one_tcp_socket() {
        use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let app = AsrServer::new("test".into(), Fake).router(true);
        let task =
            tokio::spawn(
                async move { axum::serve(listener, app).tcp_nodelay(true).await.unwrap() },
            );
        let mut socket = BufReader::new(tokio::net::TcpStream::connect(address).await.unwrap());
        let request = request("test", "json");
        let (parts, body) = request.into_parts();
        let body = body.collect().await.unwrap().to_bytes();
        for transcription in [false, true, false] {
            let head = if transcription {
                format!("POST /v1/audio/transcriptions HTTP/1.1\r\nHost: {address}\r\nContent-Type: {}\r\nContent-Length: {}\r\n\r\n", parts.headers["content-type"].to_str().unwrap(), body.len())
            } else {
                format!("GET /v1/models HTTP/1.1\r\nHost: {address}\r\n\r\n")
            };
            socket.get_mut().write_all(head.as_bytes()).await.unwrap();
            if transcription {
                socket.get_mut().write_all(&body).await.unwrap();
            }
            let mut line = String::new();
            socket.read_line(&mut line).await.unwrap();
            assert!(line.starts_with("HTTP/1.1 200"), "{line}");
            let mut length = None;
            loop {
                line.clear();
                assert!(socket.read_line(&mut line).await.unwrap() > 0);
                if line == "\r\n" {
                    break;
                }
                if let Some((name, value)) = line.split_once(':') {
                    if name.eq_ignore_ascii_case("content-length") {
                        length = Some(value.trim().parse::<usize>().unwrap());
                    }
                }
            }
            let mut response = vec![0; length.expect("bounded JSON response")];
            socket.read_exact(&mut response).await.unwrap();
            let response: serde_json::Value = serde_json::from_slice(&response).unwrap();
            if transcription {
                assert_eq!(response["text"], "hello");
            } else {
                assert_eq!(response["data"][0]["id"], "test");
            }
        }
        task.abort();
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn unix_socket_supports_audio_websocket_upgrade() {
        let (client, server) = tokio::net::UnixStream::pair().unwrap();
        let app = AsrServer::new("test".into(), Fake).router(true);
        let task = tokio::spawn(async move {
            hyper_util::server::conn::auto::Builder::new(hyper_util::rt::TokioExecutor::new())
                .serve_connection_with_upgrades(
                    hyper_util::rt::TokioIo::new(server),
                    hyper_util::service::TowerToHyperService::new(app),
                )
                .await
                .unwrap();
        });
        let (mut socket, _) = tokio_tungstenite::client_async(
            "ws://localhost/v1/audio/transcriptions/stream",
            client,
        )
        .await
        .unwrap();
        socket.send(tokio_tungstenite::tungstenite::Message::Text(json!({"type":"start","version":1,"model":"test","sample_rate":16000,"format":"pcm_s16le"}).to_string())).await.unwrap();
        let ready = socket.next().await.unwrap().unwrap().into_text().unwrap();
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&ready).unwrap()["type"],
            "ready"
        );
        socket.close(None).await.unwrap();
        task.await.unwrap();
    }

    #[tokio::test]
    async fn websocket_finishes_and_rejects_bad_sequence() {
        use tokio_tungstenite::{connect_async, tungstenite::Message as ClientMessage};
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let app = AsrServer::new("test".into(), Fake).router(true);
        let task = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let url = format!("ws://{address}/v1/audio/transcriptions/stream");
        for invalid in [false, true] {
            let (mut socket, _) = connect_async(&url).await.unwrap();
            socket.send(ClientMessage::Text(json!({"type":"start","version":1,"model":"test","sample_rate":16000,"format":"pcm_s16le"}).to_string())).await.unwrap();
            let ready = socket.next().await.unwrap().unwrap().into_text().unwrap();
            assert_eq!(
                serde_json::from_str::<serde_json::Value>(&ready).unwrap()["type"],
                "ready"
            );
            let mut audio = vec![0u8; 32008];
            if invalid {
                audio[0] = 1;
            }
            socket.send(ClientMessage::Binary(audio)).await.unwrap();
            if !invalid {
                socket
                    .send(ClientMessage::Text(r#"{"type":"finish"}"#.into()))
                    .await
                    .unwrap();
            }
            loop {
                let message = tokio::time::timeout(Duration::from_secs(5), socket.next())
                    .await
                    .unwrap()
                    .unwrap()
                    .unwrap();
                let event: serde_json::Value =
                    serde_json::from_str(&message.into_text().unwrap()).unwrap();
                if invalid {
                    assert_eq!(event["type"], "error");
                    break;
                }
                if event["type"] == "final" {
                    assert_eq!(event["text"], "hello");
                    break;
                }
            }
            let _ = socket.close(None).await;
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        task.abort();
    }

    #[tokio::test]
    async fn websocket_idle_timeout_sends_an_error_and_a_close_frame() {
        use tokio_tungstenite::{connect_async, tungstenite::Message as ClientMessage};
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let app = AsrServer::new("test".into(), Fake)
            .with_idle_timeout(Duration::from_millis(300))
            .router(true);
        let task = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let url = format!("ws://{address}/v1/audio/transcriptions/stream");
        for mode in ["utterance", "continuous"] {
            let (mut socket, _) = connect_async(&url).await.unwrap();
            socket
                .send(ClientMessage::Text(
                    json!({"type":"start","version":1,"model":"test","sample_rate":16000,
                "format":"pcm_s16le","mode":mode})
                    .to_string(),
                ))
                .await
                .unwrap();
            let (mut error, mut close) = (None, None);
            while let Some(message) = tokio::time::timeout(Duration::from_secs(10), socket.next())
                .await
                .unwrap()
            {
                match message.unwrap() {
                    ClientMessage::Text(text) => {
                        let event: serde_json::Value = serde_json::from_str(&text).unwrap();
                        if event["type"] == "error" {
                            error = Some(event);
                        }
                    }
                    ClientMessage::Close(frame) => {
                        close = frame.map(|f| u16::from(f.code));
                        break;
                    }
                    _ => {}
                }
            }
            let error = error.expect("a terminal error before the close");
            assert_eq!(
                (error["code"].as_str(), error["terminal"].as_bool()),
                (Some("timeout"), Some(true)),
                "{mode}"
            );
            assert_eq!(close, Some(1000), "{mode}");
        }
        task.abort();
    }

    #[tokio::test]
    async fn websocket_streams_audio_into_one_padded_final() {
        use tokio_tungstenite::{connect_async, tungstenite::Message as ClientMessage};
        struct Counting {
            calls: Arc<std::sync::atomic::AtomicUsize>,
            sample_lengths: Arc<std::sync::Mutex<Vec<usize>>>,
        }
        impl Transcriber for Counting {
            fn language(&self, _: Option<&str>) -> crate::Result<Option<String>> {
                Ok(None)
            }
            fn transcribe(
                &mut self,
                samples: &[f32],
                _: Option<&str>,
                _: &str,
                _: &AtomicBool,
            ) -> crate::Result<Transcript> {
                self.calls.fetch_add(1, Ordering::Relaxed);
                self.sample_lengths.lock().unwrap().push(samples.len());
                Ok(Transcript {
                    text: "hello".into(),
                    language: None,
                })
            }
            fn finalization_policy(&self) -> FinalizationPolicy {
                FinalizationPolicy {
                    final_padding_samples: 8000,
                    ..FinalizationPolicy::default()
                }
            }
        }
        let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let sample_lengths = Arc::new(std::sync::Mutex::new(Vec::new()));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let app = AsrServer::new(
            "test".into(),
            Counting {
                calls: calls.clone(),
                sample_lengths: sample_lengths.clone(),
            },
        )
        .router(true);
        let task = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let (mut socket, _) =
            connect_async(format!("ws://{address}/v1/audio/transcriptions/stream"))
                .await
                .unwrap();
        socket.send(ClientMessage::Text(json!({"type":"start","version":1,"model":"test","sample_rate":16000,"format":"pcm_s16le"}).to_string())).await.unwrap();
        socket.next().await.unwrap().unwrap();
        for sequence in 0u64..2 {
            let mut audio = Vec::with_capacity(32008);
            audio.extend(sequence.to_le_bytes());
            audio.resize(32008, 0);
            socket.send(ClientMessage::Binary(audio)).await.unwrap();
            if sequence == 0 {
                loop {
                    let event: serde_json::Value = serde_json::from_str(
                        &socket.next().await.unwrap().unwrap().into_text().unwrap(),
                    )
                    .unwrap();
                    if event["type"] == "credit" {
                        break;
                    }
                }
            }
        }
        socket
            .send(ClientMessage::Text(r#"{"type":"finish"}"#.into()))
            .await
            .unwrap();
        loop {
            let event: serde_json::Value =
                serde_json::from_str(&socket.next().await.unwrap().unwrap().into_text().unwrap())
                    .unwrap();
            if event["type"] == "final" {
                break;
            }
        }
        assert_eq!(calls.load(Ordering::Relaxed), 1);
        assert_eq!(*sample_lengths.lock().unwrap(), [40000]);
        task.abort();
    }

    #[tokio::test]
    async fn websocket_cancel_retains_session_until_worker_returns() {
        held_websocket_cancellation(false).await;
    }

    #[tokio::test]
    async fn websocket_disconnect_retains_session_until_worker_returns() {
        held_websocket_cancellation(true).await;
    }

    async fn held_websocket_cancellation(disconnect: bool) {
        use tokio_tungstenite::{connect_async, tungstenite::Message as ClientMessage};
        struct Held {
            started: Arc<tokio::sync::Notify>,
            cancelled: Arc<tokio::sync::Notify>,
            release: Arc<(std::sync::Mutex<bool>, std::sync::Condvar)>,
        }
        impl Transcriber for Held {
            fn language(&self, _: Option<&str>) -> crate::Result<Option<String>> {
                Ok(None)
            }
            fn transcribe(
                &mut self,
                _: &[f32],
                _: Option<&str>,
                _: &str,
                cancel: &AtomicBool,
            ) -> crate::Result<Transcript> {
                self.started.notify_one();
                while !cancel.load(Ordering::Relaxed) {
                    std::thread::sleep(Duration::from_millis(1));
                }
                self.cancelled.notify_one();
                let (lock, condition) = &*self.release;
                let mut released = lock.lock().unwrap();
                while !*released {
                    released = condition.wait(released).unwrap();
                }
                Err(crate::RuntimeError::Rejected("cancelled".into()))
            }
        }
        let started = Arc::new(tokio::sync::Notify::new());
        let cancelled = Arc::new(tokio::sync::Notify::new());
        let release = Arc::new((std::sync::Mutex::new(false), std::sync::Condvar::new()));
        let server = AsrServer::new(
            "test".into(),
            Held {
                started: started.clone(),
                cancelled: cancelled.clone(),
                release: release.clone(),
            },
        );
        let session_capacity = server.sessions.available_permits();
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let app = server.clone().router(true);
        let task = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let (mut socket, _) =
            connect_async(format!("ws://{address}/v1/audio/transcriptions/stream"))
                .await
                .unwrap();
        socket.send(ClientMessage::Text(json!({"type":"start","version":1,"model":"test","sample_rate":16000,"format":"pcm_s16le"}).to_string())).await.unwrap();
        socket.next().await.unwrap().unwrap();
        socket
            .send(ClientMessage::Binary(vec![0; 32008]))
            .await
            .unwrap();
        socket
            .send(ClientMessage::Text(r#"{"type":"finish"}"#.into()))
            .await
            .unwrap();
        tokio::time::timeout(Duration::from_secs(5), started.notified())
            .await
            .unwrap();
        socket
            .send(ClientMessage::Ping(b"alive".to_vec()))
            .await
            .unwrap();
        tokio::time::timeout(Duration::from_secs(1), async {
            loop {
                match socket.next().await.unwrap().unwrap() {
                    ClientMessage::Pong(payload) => {
                        assert_eq!(payload, b"alive");
                        break;
                    }
                    ClientMessage::Text(_) => {} // Buffered credit event.
                    message => panic!("unexpected heartbeat reply: {message:?}"),
                }
            }
        })
        .await
        .unwrap();
        if disconnect {
            drop(socket);
        } else {
            socket
                .send(ClientMessage::Text(r#"{"type":"cancel"}"#.into()))
                .await
                .unwrap();
        }
        let observed = tokio::time::timeout(Duration::from_secs(5), cancelled.notified()).await;
        let held = server.sessions.available_permits() + 1 == session_capacity;
        *release.0.lock().unwrap() = true;
        release.1.notify_one();
        observed.unwrap();
        assert!(held, "cancellation cannot retire an active engine job");
        let permits = tokio::time::timeout(
            Duration::from_secs(5),
            server
                .sessions
                .clone()
                .acquire_many_owned(session_capacity as u32),
        )
        .await
        .unwrap()
        .unwrap();
        drop(permits);
        let metrics = server.metrics("test").unwrap();
        let stats = metrics.serving.asr.snapshot().unwrap();
        assert_eq!(
            (
                stats.websocket_sessions,
                stats.active_sessions,
                stats.cancelled,
                stats.running
            ),
            (1, 0, 1, 0)
        );
        task.abort();
    }

    #[tokio::test]
    async fn errors_map_to_retryable_statuses() {
        let busy = runtime_failure(crate::RuntimeError::Overloaded("ASR queue full".into()));
        assert_eq!(busy.status(), StatusCode::TOO_MANY_REQUESTS);
        assert_eq!(busy.headers()[axum::http::header::RETRY_AFTER], "1");
        let gone = runtime_failure(crate::RuntimeError::Unavailable("draining".into()));
        assert_eq!(gone.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(
            runtime_failure(crate::RuntimeError::Rejected("bad".into())).status(),
            StatusCode::BAD_REQUEST
        );
    }

    struct UntilCancelled(Arc<tokio::sync::Notify>);
    impl Transcriber for UntilCancelled {
        fn language(&self, _: Option<&str>) -> crate::Result<Option<String>> {
            Ok(None)
        }
        fn transcribe(
            &mut self,
            _: &[f32],
            _: Option<&str>,
            _: &str,
            cancel: &AtomicBool,
        ) -> crate::Result<Transcript> {
            while !cancel.load(Ordering::Relaxed) {
                std::thread::sleep(Duration::from_millis(1));
            }
            self.0.notify_one();
            Err(crate::RuntimeError::Rejected("cancelled".into()))
        }
    }

    #[tokio::test]
    async fn deadline_answers_504_and_cancels_the_work() {
        let cancelled = Arc::new(tokio::sync::Notify::new());
        let server = AsrServer::new("test".into(), UntilCancelled(cancelled.clone()))
            .with_request_timeout(Some(Duration::from_millis(50)));
        let response = server
            .clone()
            .router(false)
            .oneshot(request("test", "json"))
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::GATEWAY_TIMEOUT);
        tokio::time::timeout(Duration::from_secs(5), cancelled.notified())
            .await
            .unwrap();
    }

    /// A stream's deadline answers while the engine is still stalled; the session's permit stays
    /// with the work until the engine lets go of it.
    #[tokio::test]
    async fn stream_deadline_answers_without_waiting_for_a_stalled_engine() {
        use tokio_tungstenite::{connect_async, tungstenite::Message as ClientMessage};
        type Gate = Arc<(std::sync::Mutex<bool>, std::sync::Condvar)>;
        struct Stalled(Gate);
        impl Transcriber for Stalled {
            fn language(&self, _: Option<&str>) -> crate::Result<Option<String>> {
                Ok(None)
            }
            fn transcribe(
                &mut self,
                _: &[f32],
                _: Option<&str>,
                _: &str,
                _: &AtomicBool,
            ) -> crate::Result<Transcript> {
                let mut open = self.0 .0.lock().unwrap();
                while !*open {
                    open = self.0 .1.wait(open).unwrap();
                }
                Ok(Transcript {
                    text: "late".into(),
                    language: None,
                })
            }
        }
        let gate: Gate = Default::default();
        let server = AsrServer::new("test".into(), Stalled(gate.clone()))
            .with_request_timeout(Some(Duration::from_millis(100)));
        let capacity = server.sessions.available_permits();
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let app = server.clone().router(true);
        let task = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let (mut socket, _) =
            connect_async(format!("ws://{address}/v1/audio/transcriptions/stream"))
                .await
                .unwrap();
        socket.send(ClientMessage::Text(json!({"type":"start","version":1,"model":"test","sample_rate":16000,"format":"pcm_s16le"}).to_string())).await.unwrap();
        socket.next().await.unwrap().unwrap();
        socket
            .send(ClientMessage::Binary(vec![0; 32008]))
            .await
            .unwrap();
        socket
            .send(ClientMessage::Text(r#"{"type":"finish"}"#.into()))
            .await
            .unwrap();
        let error = tokio::time::timeout(Duration::from_secs(5), async {
            loop {
                if let ClientMessage::Text(text) = socket.next().await.unwrap().unwrap() {
                    let event: serde_json::Value = serde_json::from_str(&text).unwrap();
                    if event["type"] == "error" {
                        return event;
                    }
                }
            }
        })
        .await
        .expect("the deadline waited for the stalled engine");
        assert_eq!(
            (error["code"].as_str(), error["terminal"].as_bool()),
            (Some("timeout"), Some(true))
        );
        assert_eq!(
            server.sessions.available_permits() + 1,
            capacity,
            "the stalled work let go of its permit"
        );
        *gate.0.lock().unwrap() = true;
        gate.1.notify_all();
        tokio::time::timeout(Duration::from_secs(5), async {
            while server.sessions.available_permits() != capacity {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .expect("the retired work never released its permit");
        task.abort();
    }

    #[tokio::test]
    async fn full_queue_is_429_with_retry_after() {
        struct Blocks(Arc<tokio::sync::Notify>);
        impl Transcriber for Blocks {
            fn language(&self, _: Option<&str>) -> crate::Result<Option<String>> {
                Ok(None)
            }
            fn transcribe(
                &mut self,
                _: &[f32],
                _: Option<&str>,
                _: &str,
                cancel: &AtomicBool,
            ) -> crate::Result<Transcript> {
                self.0.notify_one();
                while !cancel.load(Ordering::Relaxed) {
                    std::thread::sleep(Duration::from_millis(1));
                }
                Err(crate::RuntimeError::Rejected("cancelled".into()))
            }
        }
        let started = Arc::new(tokio::sync::Notify::new());
        let server = AsrServer::new("test".into(), Blocks(started.clone()));
        let Backend::Cohort { mux, .. } = &server.backend else {
            panic!("cohort")
        };
        let cancel = Arc::new(AtomicBool::new(false));
        let mut held = vec![mux
            .submit(vec![0.0; 8000], None, String::new(), cancel.clone())
            .unwrap()];
        tokio::time::timeout(Duration::from_secs(5), started.notified())
            .await
            .unwrap();
        while let Ok(reply) = mux.submit(vec![0.0; 8000], None, String::new(), cancel.clone()) {
            held.push(reply);
        }
        let response = server
            .clone()
            .router(false)
            .oneshot(request("test", "json"))
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::TOO_MANY_REQUESTS);
        assert_eq!(response.headers()[axum::http::header::RETRY_AFTER], "1");
        cancel.store(true, Ordering::Relaxed);
    }

    #[tokio::test]
    async fn health_and_admission_follow_shutdown_and_engine_exit() {
        let health = |app: Router| async move {
            app.oneshot(Request::get("/health").body(Body::empty()).unwrap())
                .await
                .unwrap()
                .status()
        };
        let server = AsrServer::new("test".into(), Fake);
        let app = server.clone().router(true);
        assert_eq!(health(app.clone()).await, StatusCode::OK);
        server.begin_shutdown();
        assert_eq!(health(app.clone()).await, StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(
            app.oneshot(request("test", "json")).await.unwrap().status(),
            StatusCode::SERVICE_UNAVAILABLE
        );

        struct Crashes;
        impl Transcriber for Crashes {
            fn language(&self, _: Option<&str>) -> crate::Result<Option<String>> {
                Ok(None)
            }
            fn transcribe(
                &mut self,
                _: &[f32],
                _: Option<&str>,
                _: &str,
                _: &AtomicBool,
            ) -> crate::Result<Transcript> {
                panic!("engine worker exits");
            }
        }
        let server = AsrServer::new("test".into(), Crashes);
        let app = server.clone().router(false);
        assert_eq!(health(app.clone()).await, StatusCode::OK);
        let _ = app.clone().oneshot(request("test", "json")).await.unwrap();
        tokio::time::timeout(Duration::from_secs(5), async {
            while health(app.clone()).await != StatusCode::SERVICE_UNAVAILABLE {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .unwrap();
    }

    #[tokio::test]
    async fn wav_at_48k_is_resampled() {
        let app = AsrServer::new("test".into(), Fake).router(false);
        let response = app
            .oneshot(request_wav("test", "json", 48_000, 24_000))
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
    }

    type ClientSocket = tokio_tungstenite::WebSocketStream<
        tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>,
    >;

    /// The next text event, or `{"type":"close","code":..}`; pings and pongs skipped.
    async fn next_event(socket: &mut ClientSocket) -> serde_json::Value {
        use tokio_tungstenite::tungstenite::Message as ClientMessage;
        loop {
            match tokio::time::timeout(Duration::from_secs(5), socket.next())
                .await
                .unwrap()
                .unwrap()
                .unwrap()
            {
                ClientMessage::Text(text) => return serde_json::from_str(&text).unwrap(),
                ClientMessage::Close(frame) => {
                    return json!({"type":"close","code":u16::from(frame.unwrap().code)})
                }
                _ => {}
            }
        }
    }

    #[tokio::test]
    async fn websocket_resamples_48k_streams_deltas_and_ends_on_shutdown() {
        use tokio_tungstenite::{connect_async, tungstenite::Message as ClientMessage};
        struct Lengths(Arc<std::sync::Mutex<Vec<usize>>>);
        impl Transcriber for Lengths {
            fn language(&self, _: Option<&str>) -> crate::Result<Option<String>> {
                Ok(None)
            }
            fn transcribe(
                &mut self,
                samples: &[f32],
                _: Option<&str>,
                _: &str,
                _: &AtomicBool,
            ) -> crate::Result<Transcript> {
                self.0.lock().unwrap().push(samples.len());
                Ok(Transcript {
                    text: "hello".into(),
                    language: None,
                })
            }
        }
        let lengths = Arc::new(std::sync::Mutex::new(Vec::new()));
        let server = AsrServer::new("test".into(), Lengths(lengths.clone()));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let app = server.clone().router(true);
        let task = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let url = format!("ws://{address}/v1/audio/transcriptions/stream");

        let (mut socket, _) = connect_async(&url).await.unwrap();
        socket.send(ClientMessage::Text(json!({"type":"start","version":1,"model":"test","sample_rate":48000,"format":"pcm_s16le","deltas":true}).to_string())).await.unwrap();
        let ready = next_event(&mut socket).await;
        assert_eq!(
            (
                ready["type"].as_str(),
                ready["sample_rate"].as_u64(),
                ready["credit_samples"].as_u64()
            ),
            (Some("ready"), Some(48_000), Some(48_000))
        );
        for sequence in 0u64..3 {
            let mut audio = sequence.to_le_bytes().to_vec();
            audio.resize(32_008, 0);
            socket.send(ClientMessage::Binary(audio)).await.unwrap();
        }
        socket
            .send(ClientMessage::Text(r#"{"type":"finish"}"#.into()))
            .await
            .unwrap();
        let mut events = Vec::new();
        loop {
            let event = next_event(&mut socket).await;
            if event["type"] == "credit" {
                continue;
            }
            events.push((
                event["type"].as_str().unwrap().to_owned(),
                event["text"].as_str().unwrap_or("").to_owned(),
            ));
            if event["type"] == "final" {
                break;
            }
        }
        assert_eq!(
            events,
            [
                ("delta".to_owned(), "hello".to_owned()),
                ("final".to_owned(), "hello".to_owned())
            ]
        );
        assert_eq!(*lengths.lock().unwrap(), [16_000]);

        let (mut socket, _) = connect_async(&url).await.unwrap();
        socket.send(ClientMessage::Text(json!({"type":"start","version":1,"model":"test","sample_rate":8000,"format":"pcm_s16le"}).to_string())).await.unwrap();
        assert_eq!(next_event(&mut socket).await["type"], "ready");
        server.begin_shutdown();
        let error = next_event(&mut socket).await;
        assert_eq!(
            (
                error["type"].as_str(),
                error["message"].as_str(),
                error["terminal"].as_bool()
            ),
            (Some("error"), Some(SHUTTING_DOWN), Some(true))
        );
        assert_eq!(
            next_event(&mut socket).await,
            json!({"type":"close","code":1001})
        );
        match connect_async(&url).await {
            Err(tokio_tungstenite::tungstenite::Error::Http(response)) => {
                assert_eq!(response.status(), 503)
            }
            other => panic!(
                "a new session after shutdown must be refused: {:?}",
                other.map(|_| ())
            ),
        }
        task.abort();
    }

    /// Numbers each transcription (`seg0`, `seg1`, ...); `gate` holds every call until opened.
    struct Numbered {
        calls: Arc<std::sync::atomic::AtomicUsize>,
        gate: Arc<(std::sync::Mutex<bool>, std::sync::Condvar)>,
    }
    impl Transcriber for Numbered {
        fn language(&self, _: Option<&str>) -> crate::Result<Option<String>> {
            Ok(None)
        }
        fn transcribe(
            &mut self,
            samples: &[f32],
            _: Option<&str>,
            _: &str,
            _: &AtomicBool,
        ) -> crate::Result<Transcript> {
            assert!(samples.len() >= 8_000 && samples.len() <= MAX_SAMPLES);
            let (open, wake) = &*self.gate;
            let mut open = open.lock().unwrap();
            while !*open {
                open = wake.wait(open).unwrap();
            }
            let n = self.calls.fetch_add(1, Ordering::Relaxed);
            Ok(Transcript {
                text: format!("seg{n}"),
                language: None,
            })
        }
    }

    fn numbered(open: bool) -> (Numbered, Arc<(std::sync::Mutex<bool>, std::sync::Condvar)>) {
        let gate = Arc::new((std::sync::Mutex::new(open), std::sync::Condvar::new()));
        (
            Numbered {
                calls: Default::default(),
                gate: gate.clone(),
            },
            gate,
        )
    }

    fn tone_or_silence(spans: &[(f32, bool)]) -> Vec<f32> {
        spans
            .iter()
            .flat_map(|&(seconds, tone)| {
                (0..(seconds * 16_000.0) as usize).map(move |i| {
                    if tone {
                        crate::asr::endpoint::speechlike(i)
                    } else {
                        0.0
                    }
                })
            })
            .collect()
    }

    async fn continuous_server(engine: Numbered) -> (String, tokio::task::JoinHandle<()>) {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let app = AsrServer::new("test".into(), engine).router(true);
        let task = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        (
            format!("ws://{address}/v1/audio/transcriptions/stream"),
            task,
        )
    }

    /// Streams `audio` under credit, then `finish`; every event after `ready` until the close.
    /// `stall` (ms) reports how long the client last waited at zero credit with audio left.
    async fn run_continuous(
        url: &str,
        start: serde_json::Value,
        audio: &[f32],
    ) -> (serde_json::Value, Vec<serde_json::Value>) {
        use tokio_tungstenite::{connect_async, tungstenite::Message as ClientMessage};
        let (mut socket, _) = connect_async(url).await.unwrap();
        socket
            .send(ClientMessage::Text(start.to_string()))
            .await
            .unwrap();
        let ready = next_event(&mut socket).await;
        let mut credit = ready["credit_samples"].as_u64().unwrap() as usize;
        let pcm: Vec<i16> = audio.iter().map(|x| (x * 32767.0) as i16).collect();
        let (mut sent, mut sequence, mut events) = (0usize, 0u64, Vec::new());
        while sent < pcm.len() {
            if credit == 0 {
                let event = next_event(&mut socket).await;
                if event["type"] == "credit" {
                    credit += event["credit_samples"].as_u64().unwrap() as usize;
                } else {
                    events.push(event);
                }
                continue;
            }
            let n = credit.min(16_000).min(pcm.len() - sent);
            let mut frame = sequence.to_le_bytes().to_vec();
            frame.extend(pcm[sent..sent + n].iter().flat_map(|s| s.to_le_bytes()));
            socket.send(ClientMessage::Binary(frame)).await.unwrap();
            (sent, sequence, credit) = (sent + n, sequence + 1, credit - n);
        }
        socket
            .send(ClientMessage::Text(r#"{"type":"finish"}"#.into()))
            .await
            .unwrap();
        loop {
            let event = next_event(&mut socket).await;
            if event["type"] == "close" {
                events.push(event);
                return (ready, events);
            }
            if event["type"] != "credit" {
                events.push(event);
            }
        }
    }

    fn finals(events: &[serde_json::Value]) -> Vec<&serde_json::Value> {
        events.iter().filter(|e| e["type"] == "final").collect()
    }

    #[tokio::test]
    async fn continuous_session_finals_each_segment_in_order() {
        let (engine, _) = numbered(true);
        let (url, task) = continuous_server(engine).await;
        let spans: Vec<_> = (0..7).flat_map(|_| [(8.0, true), (2.0, false)]).collect();
        let start = json!({"type":"start","version":1,"model":"test","sample_rate":16000,"format":"pcm_s16le","mode":"continuous","deltas":true});
        let (ready, events) = run_continuous(&url, start, &tone_or_silence(&spans)).await;
        assert_eq!(
            (
                ready["mode"].as_str(),
                ready["min_silence_ms"].as_u64(),
                ready["max_audio_samples"].is_null()
            ),
            (Some("continuous"), Some(600), true)
        );
        let finals = finals(&events);
        assert_eq!(finals.len(), 7);
        for (i, f) in finals.iter().enumerate() {
            assert_eq!(
                (f["segment"].as_u64(), f["text"].as_str()),
                (Some(i as u64), Some(format!("seg{i}").as_str()))
            );
            let (start_ms, end_ms) = (
                f["start_ms"].as_u64().unwrap(),
                f["end_ms"].as_u64().unwrap(),
            );
            assert!(
                start_ms + 200 >= i as u64 * 10_000 && end_ms <= i as u64 * 10_000 + 8_300,
                "{f}"
            );
        }
        assert!(finals
            .windows(2)
            .all(|w| w[0]["end_ms"].as_u64() <= w[1]["start_ms"].as_u64()));
        // Every final is preceded by its whole text as a delta (the cohort route has no token deltas).
        let deltas = events.iter().filter(|e| e["type"] == "delta").count();
        assert_eq!(deltas, 7);
        let n = events.len();
        assert_eq!(
            (&events[n - 2]["type"], &events[n - 2]["segments"]),
            (&json!("done"), &json!(7))
        );
        assert_eq!(events[n - 1], json!({"type":"close","code":1000}));
        task.abort();
    }

    #[tokio::test]
    async fn continuous_session_cuts_long_speech_and_ignores_silence() {
        let (engine, _) = numbered(true);
        let (url, task) = continuous_server(engine).await;
        let start = json!({"type":"start","version":1,"model":"test","sample_rate":16000,"format":"pcm_s16le","mode":"continuous","max_segment_ms":20000});
        let (_, events) =
            run_continuous(&url, start.clone(), &tone_or_silence(&[(60.0, true)])).await;
        let finals = finals(&events);
        assert!(finals.len() >= 3);
        assert!(finals
            .iter()
            .all(|f| f["end_ms"].as_u64().unwrap() - f["start_ms"].as_u64().unwrap() <= 20_000));
        assert_eq!(finals.last().unwrap()["end_ms"].as_u64(), Some(60_000));

        let (_, events) = run_continuous(&url, start, &tone_or_silence(&[(10.0, false)])).await;
        assert_eq!(
            events,
            [
                json!({"type":"done","segments":0}),
                json!({"type":"close","code":1000})
            ]
        );
        task.abort();
    }

    #[tokio::test]
    async fn continuous_session_withholds_credit_while_segments_wait() {
        use tokio_tungstenite::{connect_async, tungstenite::Message as ClientMessage};
        let (engine, gate) = numbered(false);
        let (url, task) = continuous_server(engine).await;
        let (mut socket, _) = connect_async(&url).await.unwrap();
        socket
            .send(ClientMessage::Text(
                json!({"type":"start","version":1,"model":"test","sample_rate":16000,
            "format":"pcm_s16le","mode":"continuous"})
                .to_string(),
            ))
            .await
            .unwrap();
        let mut credit = next_event(&mut socket).await["credit_samples"]
            .as_u64()
            .unwrap() as usize;
        let spans: Vec<_> = (0..6).flat_map(|_| [(1.5, true), (1.0, false)]).collect();
        let pcm: Vec<i16> = tone_or_silence(&spans)
            .iter()
            .map(|x| (x * 32767.0) as i16)
            .collect();
        let (mut sent, mut sequence) = (0usize, 0u64);
        // With the engine held, credit stops once two segments wait; the stream cannot finish.
        let starved = loop {
            if credit == 0 {
                match tokio::time::timeout(Duration::from_millis(500), socket.next()).await {
                    Err(_) => break sent,
                    Ok(Some(Ok(ClientMessage::Text(text)))) => {
                        let event: serde_json::Value = serde_json::from_str(&text).unwrap();
                        assert_eq!(event["type"], "credit");
                        credit += event["credit_samples"].as_u64().unwrap() as usize;
                    }
                    Ok(_) => {}
                }
                continue;
            }
            assert!(sent < pcm.len(), "credit never ran out");
            let n = credit.min(16_000).min(pcm.len() - sent);
            let mut frame = sequence.to_le_bytes().to_vec();
            frame.extend(pcm[sent..sent + n].iter().flat_map(|s| s.to_le_bytes()));
            socket.send(ClientMessage::Binary(frame)).await.unwrap();
            (sent, sequence, credit) = (sent + n, sequence + 1, credit - n);
        };
        assert!(starved < pcm.len());
        *gate.0.lock().unwrap() = true;
        gate.1.notify_all();
        let mut finals = 0;
        loop {
            if credit > 0 && sent < pcm.len() {
                let n = credit.min(16_000).min(pcm.len() - sent);
                let mut frame = sequence.to_le_bytes().to_vec();
                frame.extend(pcm[sent..sent + n].iter().flat_map(|s| s.to_le_bytes()));
                socket.send(ClientMessage::Binary(frame)).await.unwrap();
                (sent, sequence, credit) = (sent + n, sequence + 1, credit - n);
                if sent == pcm.len() {
                    socket
                        .send(ClientMessage::Text(r#"{"type":"finish"}"#.into()))
                        .await
                        .unwrap();
                }
                continue;
            }
            let event = next_event(&mut socket).await;
            match event["type"].as_str() {
                Some("credit") => credit += event["credit_samples"].as_u64().unwrap() as usize,
                Some("final") => finals += 1,
                Some("done") => break,
                other => panic!("unexpected {other:?}"),
            }
        }
        assert_eq!(finals, 6);
        task.abort();
    }

    #[tokio::test]
    async fn utterance_mode_is_the_default_and_bad_continuous_settings_fail() {
        let (engine, _) = numbered(true);
        let (url, task) = continuous_server(engine).await;
        use tokio_tungstenite::{connect_async, tungstenite::Message as ClientMessage};
        for (start, expect) in [
            (
                json!({"type":"start","version":1,"model":"test","sample_rate":16000,"format":"pcm_s16le"}),
                "ready",
            ),
            (
                json!({"type":"start","version":1,"model":"test","sample_rate":16000,"format":"pcm_s16le","mode":"continuous","min_silence_ms":100}),
                "error",
            ),
            (
                json!({"type":"start","version":1,"model":"test","sample_rate":16000,"format":"pcm_s16le","mode":"continuous","max_segment_ms":40000}),
                "error",
            ),
            (
                json!({"type":"start","version":1,"model":"test","sample_rate":16000,"format":"pcm_s16le","mode":"batch"}),
                "error",
            ),
        ] {
            let (mut socket, _) = connect_async(&url).await.unwrap();
            socket
                .send(ClientMessage::Text(start.to_string()))
                .await
                .unwrap();
            let event = next_event(&mut socket).await;
            assert_eq!(event["type"], expect, "{start}");
            if expect == "ready" {
                assert_eq!(event["mode"], "utterance");
            }
        }
        task.abort();
    }

    #[cfg(feature = "cuda")]
    #[tokio::test]
    async fn serve_hosts_packet_models_beside_the_registry() {
        let backend: Arc<dyn crate::device::Backend> =
            Arc::new(crate::device::cpu::CpuBackend::new(1));
        let execset = Arc::new(crate::exec::ExecutorSet::bringup(backend).unwrap());
        let state = Arc::new(crate::serve::AppState::new(
            crate::orch::Registry::new(),
            execset,
        ));
        host_packet_model(&state, "packet-host-test".into(), Box::new(Fake));
        assert!(packet_model_names().contains(&"packet-host-test".to_owned()));
        let app = AsrServer::for_serve(Arc::clone(&state)).transcription_router(true);
        let response = app
            .clone()
            .oneshot(request("packet-host-test", "text"))
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(
            &response.into_body().collect().await.unwrap().to_bytes()[..],
            b"hello"
        );
        assert_eq!(
            state
                .model_metrics("packet-host-test")
                .serving
                .asr
                .completed
                .load(Ordering::Relaxed),
            1
        );
        assert_eq!(
            app.oneshot(request("packet-host-missing", "text"))
                .await
                .unwrap()
                .status(),
            StatusCode::NOT_FOUND
        );
        let list = crate::serve::models::list_models(State(Arc::clone(&state)))
            .await
            .0;
        let card = list
            .data
            .iter()
            .find(|c| c.id == "packet-host-test")
            .unwrap();
        assert_eq!(
            card.x_plow_endpoints,
            ["audio/transcriptions", "audio/transcriptions/stream"]
        );
        assert!(!dead_encoders().contains(&"packet-host-test".to_owned()));
        assert!(packet_models_idle());
    }

    /// A text route on an audio model is refused before submission: on a co-resident GPU a speech
    /// or audio LM fed text ids faults the context and kills every engine on it.
    #[cfg(feature = "cuda")]
    #[tokio::test]
    async fn text_routes_refuse_a_model_that_does_not_serve_them() {
        let backend: Arc<dyn crate::device::Backend> =
            Arc::new(crate::device::cpu::CpuBackend::new(1));
        let execset = Arc::new(crate::exec::ExecutorSet::bringup(backend).unwrap());
        let state = Arc::new(crate::serve::AppState::new(
            crate::orch::Registry::new(),
            execset,
        ));
        host_packet_model(&state, "packet-route-test".into(), Box::new(Fake));
        let app = crate::serve::app(Arc::clone(&state));
        let post = |path: &str, body: serde_json::Value| {
            Request::post(path)
                .header("content-type", "application/json")
                .body(Body::from(body.to_string()))
                .unwrap()
        };
        for (path, body) in [
            (
                "/v1/completions",
                json!({"model": "packet-route-test", "prompt": "<bos>The capital of France is", "max_tokens": 3}),
            ),
            (
                "/v1/chat/completions",
                json!({"model": "packet-route-test", "messages": [{"role": "user", "content": "hi"}]}),
            ),
        ] {
            let response = app.clone().oneshot(post(path, body)).await.unwrap();
            assert_eq!(response.status(), StatusCode::BAD_REQUEST, "{path}");
            let err: serde_json::Value =
                serde_json::from_slice(&response.into_body().collect().await.unwrap().to_bytes())
                    .unwrap();
            assert_eq!(
                err["error"]["code"], "model_not_supported_for_endpoint",
                "{path}"
            );
            assert_eq!(err["error"]["param"], "model");
            assert!(
                err["error"]["message"]
                    .as_str()
                    .unwrap()
                    .contains("/v1/audio/transcriptions"),
                "{err}"
            );
        }
        assert_eq!(
            state
                .model_metrics("packet-route-test")
                .serving
                .asr
                .completed
                .load(Ordering::Relaxed),
            0
        );
        // An unknown model is not refused here: the handler's own 404 answers it.
        let unknown = app
            .oneshot(post(
                "/v1/completions",
                json!({"model": "nope", "prompt": "x"}),
            ))
            .await
            .unwrap();
        assert_eq!(unknown.status(), StatusCode::NOT_FOUND);
    }
}
