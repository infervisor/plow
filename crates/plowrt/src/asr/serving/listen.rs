//! Deepgram-compatible streaming transcription sessions: `GET /v1/listen`.
//!
//! Raw binary PCM frames (`encoding=linear16|mulaw|alaw`, `sample_rate=8000..48000`, `channels=1`)
//! arrive over WebSocket and are resampled to 16 kHz. While a turn is open, interim partials
//! (`{"type":"Results","is_final":false,...}`) stream from the engine's incremental cache-aware
//! stream (when available), and a read-only silence detector triggers speculative finalization
//! after sustained trailing silence without trimming any audio. `{"type":"Finalize","seq":N}`
//! returns `{"type":"Results","is_final":true,"seq":N,...}` and resets the turn; `{"type":"CloseStream"}`
//! flushes pending finals (and the open turn's) and closes with code 1000. With `endpointing=<ms>`
//! (default `--asr-listen-endpointing-ms`, off) the server also ends a turn itself after that much
//! trailing silence. Finals say who ended the turn: `from_finalize` is false for the server's own,
//! which carry no `seq`; a `Finalize` that arrives after one still gets its (usually empty) answer.
//!
//! The model hears each call through an [`AudioFrontend`]: with `normalize=agc` (default
//! `--asr-listen-input-gain`) its volume is levelled, and `audio_stats=true` adds the turn's signal
//! measurements to its final. Turn detection always reads the audio as it arrived.

use super::*;
use crate::asr::audio_frontend::{AgcParams, AudioFrontend, FrontendConfig};

/// One client WebSocket frame (max 1 MiB, covers multi-second PCM chunks).
const MAX_MESSAGE_BYTES: usize = 1 << 20;
/// Idle timeout between frames/keepalives (matching Realtime sessions).
const LISTEN_IDLE: Duration = Duration::from_secs(120);
/// Maximum queued `Finalize` responses awaiting completion on one connection.
const MAX_PENDING_FINALS: usize = 16;
/// Trailing silence after speech before launching a speculative final flush on the live stream.
/// 440 ms avoids short mid-sentence pause forks while still completing ~200+ ms before typical
/// 650-700 ms endpointing `Finalize` messages.
const SPEC_SILENCE_MS: u32 = 440;
/// Pause speculative forks once total in-flight ASR jobs (queued + stepping) exceed this depth
/// so peak concurrency dedicates 100% of GPU compute to real partials and 1-step `Finalize`s.
const SPEC_MAX_IN_FLIGHT: u64 = 96;
/// When a single GPU stream round exceeds 60 ms (e.g. full-precision FP32), non-speculative
/// `Finalize` cannot stay under 150 ms p90; allow speculative finals up to ~1.4x one steady batch
/// while queue depth is flat, pausing immediately if a backlog begins to form.
const SPEC_SLOW_ROUND_US: u64 = 60_000;
const SPEC_SLOW_MAX_IN_FLIGHT: u64 = 160;
/// Trailing silence (ms) kept after speech before pausing background partials or trimming excess
/// dead trailing silence on `Finalize` (560 ms = 7 full 80 ms encoder rows > 480 ms RNNT delay).
const MAX_TRAILING_SILENCE_MS: u32 = 560;
/// Minimum speech duration before silence can trigger a speculative final.
const MIN_SPEC_SPEECH_MS: u32 = 120;
/// Minimum audio (100 ms) required to run ASR on `Finalize`; shorter turns return empty text.
const MIN_FINAL_SAMPLES: usize = SAMPLE_RATE as usize / 10;
/// Maximum pre-speech silence retained before voice onset (720 ms): leaves normal turns untouched
/// (zero TTFT or consonant impact) while capping long dead-air pauses before speech starts.
const PRE_SPEECH_SAMPLES: usize = (SAMPLE_RATE as usize * 72) / 100;
/// Fast-path RMS gate (-54 dBFS) to skip neural VAD frames during pure silence when idle.
const VAD_SILENCE_GATE: f32 = 0.002;

/// 20 ms analysis frame for fallback energy silence detection.
const ENERGY_FRAME: usize = 320;
/// Rolling 3 s window for adaptive energy floor.
const ENERGY_FLOOR_FRAMES: usize = 150;
const ENERGY_MARGIN: f32 = 3.5;
const ENERGY_MIN_LEVEL: f32 = 0.004;
/// Upper bound on the adaptive noise floor (-34 dBFS): prevents a turn that begins immediately
/// with loud speech (no leading silence) from setting the noise floor to the speech level.
const ENERGY_MAX_FLOOR: f32 = 0.02;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Encoding {
    Linear16,
    Mulaw,
    Alaw,
}

impl Encoding {
    fn parse(name: &str) -> Option<Self> {
        match name.to_ascii_lowercase().as_str() {
            "linear16" | "pcm16" | "pcm_s16le" => Some(Self::Linear16),
            "mulaw" | "ulaw" | "g711_ulaw" | "pcmu" => Some(Self::Mulaw),
            "alaw" | "g711_alaw" | "pcma" => Some(Self::Alaw),
            _ => None,
        }
    }

    fn decode(self, bytes: &[u8]) -> Option<Vec<f32>> {
        match self {
            Self::Linear16 => (bytes.len() % 2 == 0).then(|| {
                bytes
                    .chunks_exact(2)
                    .map(|b| i16::from_le_bytes([b[0], b[1]]) as f32 / 32768.0)
                    .collect()
            }),
            Self::Mulaw => Some(
                bytes
                    .iter()
                    .map(|&b| realtime::ulaw(b) as f32 / 32768.0)
                    .collect(),
            ),
            Self::Alaw => Some(
                bytes
                    .iter()
                    .map(|&b| realtime::alaw(b) as f32 / 32768.0)
                    .collect(),
            ),
        }
    }
}

/// Read-only silence tracker: observes 16 kHz audio to trigger speculative finalization during
/// trailing silence without ever modifying or trimming the turn's audio buffer.
enum SilenceDetector {
    Vad {
        vad: Arc<crate::asr::vad::Vad>,
        stream: crate::asr::vad::VadStream,
        threshold: f32,
        release: f32,
        speaking: bool,
    },
    Energy {
        levels: VecDeque<f32>,
    },
}

struct SilenceTracker {
    detector: SilenceDetector,
    frame: usize,
    frame_ms: u32,
    pending: Vec<f32>,
    speech_ms: u32,
    quiet_ms: u32,
    speech_generation: u64,
    /// Consecutive speech frames seen while currently quiet (2-frame debounce blocks 32 ms clicks).
    onset_streak: u8,
    turns: TurnRule,
    /// Speech flag of each frame since the turn's first speech, newest last; kept only while a
    /// share of silent frames (not a run of them) ends turns.
    recent: VecDeque<bool>,
}

/// How `/v1/listen` decides that a caller spoke and then stopped.
#[derive(Clone, Copy, Debug, PartialEq)]
struct TurnRule {
    /// Speech probability that opens speech, in place of the VAD packet's own.
    vad_threshold: Option<f32>,
    /// Least speech (ms) a turn needs before the server may end it.
    min_speech_ms: u32,
    /// Share (percent) of the frames in the endpointing window that must be silent. 100 is the
    /// plain rule: that much unbroken silence.
    silent_pct: u32,
}

impl Default for TurnRule {
    fn default() -> Self {
        Self {
            vad_threshold: None,
            min_speech_ms: MIN_SPEC_SPEECH_MS,
            silent_pct: 100,
        }
    }
}

impl TurnRule {
    /// The probabilities at which speech opens and closes: the packet's policy, with this rule's
    /// opening threshold in place of the packet's and the packet's own hysteresis below it.
    fn thresholds(&self, mut policy: crate::asr::vad::SegmentOptions) -> (f32, f32) {
        if let Some(threshold) = self.vad_threshold {
            policy.threshold = threshold;
        }
        (policy.threshold, policy.release_threshold())
    }
}

/// Longest endpointing window a connection may ask for (ms).
const MAX_ENDPOINTING_MS: u32 = 10_000;

impl SilenceTracker {
    fn new(vad: Option<Arc<crate::asr::vad::Vad>>, turns: TurnRule) -> Self {
        match vad {
            Some(vad) => {
                let frame = vad.frame;
                let frame_ms = ((frame as u64 * 1000) / SAMPLE_RATE as u64).max(1) as u32;
                let (threshold, release) = turns.thresholds(vad.segment_options());
                let stream = vad.open();
                Self {
                    detector: SilenceDetector::Vad {
                        vad,
                        stream,
                        threshold,
                        release,
                        speaking: false,
                    },
                    frame,
                    frame_ms,
                    pending: Vec::with_capacity(frame * 2),
                    speech_ms: 0,
                    quiet_ms: 0,
                    speech_generation: 0,
                    onset_streak: 0,
                    turns,
                    recent: VecDeque::new(),
                }
            }
            None => Self {
                detector: SilenceDetector::Energy {
                    levels: VecDeque::with_capacity(ENERGY_FLOOR_FRAMES),
                },
                frame: ENERGY_FRAME,
                frame_ms: 20,
                pending: Vec::with_capacity(ENERGY_FRAME * 2),
                speech_ms: 0,
                quiet_ms: 0,
                speech_generation: 0,
                onset_streak: 0,
                turns,
                recent: VecDeque::new(),
            },
        }
    }

    fn push(&mut self, samples: &[f32]) {
        self.pending.extend_from_slice(samples);
        let mut offset = 0usize;
        while offset + self.frame <= self.pending.len() {
            let chunk = &self.pending[offset..offset + self.frame];
            let is_speech = match &mut self.detector {
                SilenceDetector::Vad {
                    vad,
                    stream,
                    threshold,
                    release,
                    speaking,
                } => {
                    // Fast-path digital/line silence when not currently speaking: avoids neural
                    // VAD LSTM inference on dead silence while preserving full VAD sensitivity
                    // on any audio above -54 dBFS.
                    let energy_sq: f32 =
                        chunk.iter().map(|x| x * x).sum::<f32>() / chunk.len() as f32;
                    if !*speaking && energy_sq < VAD_SILENCE_GATE * VAD_SILENCE_GATE {
                        false
                    } else {
                        let p = vad.step(stream, chunk);
                        if p >= *threshold {
                            *speaking = true;
                        } else if p < *release {
                            *speaking = false;
                        }
                        *speaking
                    }
                }
                SilenceDetector::Energy { levels } => {
                    let rms =
                        (chunk.iter().map(|x| x * x).sum::<f32>() / chunk.len() as f32).sqrt();
                    if levels.len() == ENERGY_FLOOR_FRAMES {
                        levels.pop_front();
                    }
                    levels.push_back(rms);
                    let mut sorted: Vec<f32> = levels.iter().copied().collect();
                    sorted.sort_by(f32::total_cmp);
                    let p10 = sorted[sorted.len() / 10];
                    let floor = p10.min(ENERGY_MAX_FLOOR);
                    rms > (floor * ENERGY_MARGIN).max(ENERGY_MIN_LEVEL)
                }
            };
            if is_speech {
                // Require 2 consecutive active frames to break out of trailing silence so a single
                // 20-32 ms telephony click/breath cannot wipe out `quiet_ms` or re-trigger onset.
                if self.quiet_ms > 0 && self.onset_streak == 0 {
                    self.onset_streak = 1;
                    self.quiet_ms = self.quiet_ms.saturating_add(self.frame_ms);
                } else {
                    self.onset_streak = 0;
                    self.speech_ms = self.speech_ms.saturating_add(self.frame_ms);
                    self.quiet_ms = 0;
                    self.speech_generation = self.speech_generation.wrapping_add(1);
                }
            } else {
                self.onset_streak = 0;
                if self.speech_ms > 0 {
                    self.quiet_ms = self.quiet_ms.saturating_add(self.frame_ms);
                }
            }
            if self.turns.silent_pct < 100 && self.speech_ms > 0 {
                if self.recent.len() == (MAX_ENDPOINTING_MS / self.frame_ms) as usize {
                    self.recent.pop_front();
                }
                self.recent.push_back(is_speech);
            }
            offset += self.frame;
        }
        if offset > 0 {
            self.pending.drain(..offset);
        }
    }

    fn is_neural_vad(&self) -> bool {
        matches!(self.detector, SilenceDetector::Vad { .. })
    }

    fn effective_trailing_silence_ms(&self, quiet_ms: u32) -> u32 {
        if self.is_neural_vad() {
            quiet_ms
        } else {
            quiet_ms.saturating_sub(80)
        }
    }

    fn speech_seen(&self) -> bool {
        self.speech_ms > 0
    }

    fn should_speculate(&self, last_spec_gen: Option<u64>) -> bool {
        self.speech_ms >= MIN_SPEC_SPEECH_MS
            && self.quiet_ms >= SPEC_SILENCE_MS
            && last_spec_gen != Some(self.speech_generation)
    }

    /// The caller stopped: speech, then `silence_ms` without any. With a silent share under 100
    /// percent, that share of the last `silence_ms` since the turn's first speech is enough, so a
    /// click or a breath in the pause does not hold the turn open.
    fn turn_ended(&self, silence_ms: u32) -> bool {
        if self.speech_ms < self.turns.min_speech_ms {
            return false;
        }
        if self.turns.silent_pct >= 100 {
            return self.quiet_ms >= silence_ms;
        }
        let window = (silence_ms / self.frame_ms).max(1) as usize;
        if self.quiet_ms == 0 || self.recent.len() < window {
            return false;
        }
        let silent = self
            .recent
            .iter()
            .rev()
            .take(window)
            .filter(|s| !**s)
            .count();
        silent * 100 >= window * self.turns.silent_pct as usize
    }

    fn reset_turn(&mut self) {
        self.pending.clear();
        self.speech_ms = 0;
        self.quiet_ms = 0;
        self.onset_streak = 0;
        self.recent.clear();
        if let SilenceDetector::Vad {
            vad,
            stream,
            speaking,
            ..
        } = &mut self.detector
        {
            *stream = vad.open();
            *speaking = false;
        }
    }
}

/// Measure trailing low-energy duration (ms) in the last 2 s of 16 kHz PCM so `Finalize` can
/// identify foreground end-of-speech silence even when faint background chatter kept neural VAD
/// active. Conservative relative threshold (`p90 * 0.15`, capped at 0.025) never cuts speech.
fn tail_low_energy_ms(samples: &[f32]) -> u32 {
    const FRAME: usize = ENERGY_FRAME; // 20 ms at 16 kHz
    const MAX_FRAMES: usize = 100; // last 2.0 s
    let tail_start = samples.len().saturating_sub(FRAME * MAX_FRAMES);
    let tail = &samples[tail_start..];
    let n = tail.len() / FRAME;
    if n < 15 {
        return 0;
    }
    let mut lvls = [0.0f32; MAX_FRAMES];
    for (i, slot) in lvls[..n].iter_mut().enumerate() {
        let seg = &tail[i * FRAME..(i + 1) * FRAME];
        let sum_sq: f32 = seg.iter().map(|x| x * x).sum();
        *slot = (sum_sq / FRAME as f32).sqrt();
    }
    let mut sorted = [0.0f32; MAX_FRAMES];
    sorted[..n].copy_from_slice(&lvls[..n]);
    sorted[..n].sort_by(f32::total_cmp);
    let p10 = sorted[n / 10];
    let p90 = sorted[(n * 9) / 10];
    if p90 <= 0.003 {
        return 0;
    }
    let thr = (p10 * 3.0).max((p90 * 0.15).min(0.025)).max(0.003);
    let mut quiet_ms = 0u32;
    let mut streak = 0u8;
    for &v in lvls[..n].iter().rev() {
        if v <= thr {
            quiet_ms += 20;
            streak = 0;
        } else {
            streak += 1;
            if streak >= 2 {
                break;
            }
            quiet_ms += 20;
        }
    }
    quiet_ms
}

struct PartialFlight {
    samples_len: usize,
    _cancel: Cancellation,
    work: oneshot::Receiver<crate::Result<Transcript>>,
}

enum SpecState {
    Running {
        work: oneshot::Receiver<crate::Result<Transcript>>,
        cancel: Cancellation,
        _stream: Option<Arc<parking_lot::Mutex<WindowCache>>>,
    },
    Ready(crate::Result<Transcript>),
}

struct SpecFinal {
    generation: u64,
    samples_len: usize,
    state: SpecState,
}

enum FinalState {
    Running {
        work: oneshot::Receiver<crate::Result<Transcript>>,
        _cancel: Cancellation,
        _stream: Option<Arc<parking_lot::Mutex<WindowCache>>>,
    },
    Ready(Option<crate::Result<Transcript>>),
}

struct FinalFlight {
    seq: Option<serde_json::Value>,
    from_finalize: bool,
    /// The turn's signal measurements, for a connection that asked for them.
    audio: Option<serde_json::Value>,
    start_s: f64,
    duration_s: f64,
    finalize_at: Instant,
    deadline: Option<tokio::time::Instant>,
    run: crate::serve::turns::StageRun,
    state: FinalState,
}

enum FrontFinal {
    Done(Result<crate::Result<Transcript>, oneshot::error::RecvError>),
    Timeout,
}

async fn next_final(flights: &mut VecDeque<FinalFlight>) -> FrontFinal {
    let f = flights.front_mut().expect("guarded");
    match &mut f.state {
        FinalState::Ready(res) => FrontFinal::Done(Ok(res.take().expect("ready once"))),
        FinalState::Running { work, .. } => tokio::select! {
            biased;
            res = work => FrontFinal::Done(res),
            _ = sleep_until(f.deadline) => FrontFinal::Timeout,
        },
    }
}

async fn poll_spec(
    spec: &mut Option<SpecFinal>,
) -> Result<crate::Result<Transcript>, oneshot::error::RecvError> {
    let s = spec.as_mut().expect("guarded");
    let SpecState::Running { work, .. } = &mut s.state else {
        unreachable!("guarded by is_running");
    };
    work.await
}

fn spec_is_running(spec: &Option<SpecFinal>) -> bool {
    matches!(
        spec,
        Some(SpecFinal {
            state: SpecState::Running { .. },
            ..
        })
    )
}

/// Who ended the open turn: the client's `Finalize` (with its `seq`), or this server, on trailing
/// silence (`endpointing`) or because `CloseStream` left the turn open.
struct TurnEnd {
    seq: Option<serde_json::Value>,
    from_finalize: bool,
}

/// `endpointing=<ms>` (100..=10000) or `false`; absent or `true` is the server's default.
fn endpointing(raw: Option<&str>, default_ms: u64) -> Result<Option<u32>, String> {
    match raw.map(str::to_ascii_lowercase).as_deref() {
        None | Some("" | "true") => {
            Ok((default_ms > 0).then_some(default_ms.min(u64::from(MAX_ENDPOINTING_MS)) as u32))
        }
        Some("false" | "0") => Ok(None),
        Some(ms) => match ms.parse::<u32>() {
            Ok(ms) if (100..=MAX_ENDPOINTING_MS).contains(&ms) => Ok(Some(ms)),
            _ => Err(format!(
                "unsupported endpointing {ms:?} (false or 100..=10000 ms)"
            )),
        },
    }
}

/// `normalize=agc|off`: whether this call's volume is levelled; absent is the server's default.
fn normalize(
    raw: Option<&str>,
    default: Option<AgcParams>,
    configured: AgcParams,
) -> Result<Option<AgcParams>, String> {
    match raw.map(str::to_ascii_lowercase).as_deref() {
        None | Some("") => Ok(default),
        Some("agc" | "true" | "on") => Ok(Some(configured)),
        Some("off" | "false" | "none") => Ok(None),
        Some(other) => Err(format!("unsupported normalize {other:?} (agc or off)")),
    }
}

/// `vad_threshold=<0.05..=0.95>`: the speech probability that opens speech on this call.
fn vad_threshold(raw: Option<&str>, default: Option<f32>) -> Result<Option<f32>, String> {
    match raw {
        None | Some("") => Ok(default),
        Some(raw) => match raw.parse::<f32>() {
            Ok(p) if (0.05..=0.95).contains(&p) => Ok(Some(p)),
            _ => Err(format!("unsupported vad_threshold {raw:?} (0.05..=0.95)")),
        },
    }
}

fn flag(raw: Option<&str>, default: bool) -> bool {
    match raw.map(str::to_ascii_lowercase).as_deref() {
        Some("true" | "1" | "on") => true,
        Some("false" | "0" | "off") => false,
        _ => default,
    }
}

struct ListenParams {
    /// Trailing silence (ms) that ends a turn without a client `Finalize`.
    endpointing_ms: Option<u32>,
    turns: TurnRule,
    /// What the model's audio goes through.
    frontend: FrontendConfig,
    /// Finals carry the turn's signal measurements.
    audio_stats: bool,
    encoding: Encoding,
    sample_rate: u32,
    language: Option<String>,
    model: String,
    interim_results: bool,
}

pub(super) async fn upgrade(
    State(state): State<Arc<AsrServer>>,
    headers: axum::http::HeaderMap,
    axum::extract::Query(query): axum::extract::Query<HashMap<String, String>>,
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
    let encoding = match query.get("encoding").map(String::as_str) {
        None | Some("") => Encoding::Linear16,
        Some(raw) => match Encoding::parse(raw) {
            Some(enc) => enc,
            None => {
                return failure(
                    StatusCode::BAD_REQUEST,
                    format!("unsupported encoding {raw:?}"),
                )
            }
        },
    };
    let sample_rate = match query.get("sample_rate") {
        None => SAMPLE_RATE,
        Some(raw) => match raw.parse::<u32>() {
            Ok(rate) if STREAM_RATES.contains(&rate) => rate,
            _ => {
                return failure(
                    StatusCode::BAD_REQUEST,
                    format!("unsupported sample_rate {raw:?}"),
                )
            }
        },
    };
    if let Some(ch) = query.get("channels") {
        if ch != "1" {
            return failure(StatusCode::BAD_REQUEST, "only channels=1 is supported");
        }
    }
    let language = query
        .get("language")
        .filter(|l| !l.is_empty() && !l.eq_ignore_ascii_case("auto"))
        .cloned();
    let interim_results = !query
        .get("interim_results")
        .is_some_and(|v| v.eq_ignore_ascii_case("false") || v == "0");
    let endpointing_ms = match endpointing(
        query.get("endpointing").map(String::as_str),
        crate::config::RuntimeConfig::get().asr_listen_endpointing_ms,
    ) {
        Ok(ms) => ms,
        Err(e) => return failure(StatusCode::BAD_REQUEST, e),
    };
    let config = crate::config::RuntimeConfig::get();
    let agc = match normalize(
        query.get("normalize").map(String::as_str),
        config
            .asr_listen_input_gain
            .then(|| config.asr_listen_agc()),
        config.asr_listen_agc(),
    ) {
        Ok(agc) => agc,
        Err(e) => return failure(StatusCode::BAD_REQUEST, e),
    };
    let turns = match vad_threshold(
        query.get("vad_threshold").map(String::as_str),
        config.asr_listen_vad_threshold.map(|p| p as f32),
    ) {
        Ok(vad_threshold) => TurnRule {
            vad_threshold,
            min_speech_ms: config.asr_listen_min_speech_ms as u32,
            silent_pct: config.asr_listen_endpointing_silent_pct as u32,
        },
        Err(e) => return failure(StatusCode::BAD_REQUEST, e),
    };
    let frontend = FrontendConfig {
        agc,
        highpass_hz: (config.asr_listen_highpass_hz > 0.0).then_some(config.asr_listen_highpass_hz),
    };
    let audio_stats = flag(
        query.get("audio_stats").map(String::as_str),
        config.asr_listen_audio_stats,
    );
    let model = match query.get("model").filter(|m| !m.is_empty()).cloned() {
        Some(m) => m,
        None => match state.default_model() {
            Some(m) => m,
            None => {
                return failure(
                    StatusCode::BAD_REQUEST,
                    "no default ASR model available; specify ?model=",
                )
            }
        },
    };
    if let Some(call_id) = query.get("call_id").filter(|c| !c.is_empty()) {
        ids.session
            .get_or_insert_with(|| Arc::from(call_id.as_str()));
    } else {
        ids.session
            .get_or_insert_with(|| crate::serve::session::minted::session().into());
    }
    let (route, finalization) = match state.route(&model, ids.session.as_deref()).await {
        Ok(r) => r,
        Err(resp) => return resp,
    };
    let permit = match state.realtime_sessions.clone().try_acquire_owned() {
        Ok(p) => p,
        Err(_) => return busy("too many ASR sessions"),
    };
    let params = ListenParams {
        endpointing_ms,
        turns,
        frontend,
        audio_stats,
        encoding,
        sample_rate,
        language,
        model,
        interim_results,
    };
    let echo = ids.clone();
    let mut response = ws
        .max_message_size(MAX_MESSAGE_BYTES)
        .max_frame_size(MAX_MESSAGE_BYTES)
        .on_upgrade(move |socket| async move {
            let _permit = permit;
            session(state, socket, ids, params, route, finalization).await;
        })
        .into_response();
    echo.stamp(&mut response);
    response
}

/// A final, marked with who ended its turn.
fn final_message(
    transcript: &str,
    from_finalize: bool,
    start_s: f64,
    duration_s: f64,
    seq: Option<&serde_json::Value>,
    server_ms: f64,
    audio: Option<serde_json::Value>,
) -> serde_json::Value {
    let mut body = results_message(transcript, true, start_s, duration_s, seq, Some(server_ms));
    body["from_finalize"] = json!(from_finalize);
    if let Some(audio) = audio {
        body["audio"] = audio;
    }
    body
}

fn results_message(
    transcript: &str,
    is_final: bool,
    start_s: f64,
    duration_s: f64,
    seq: Option<&serde_json::Value>,
    server_ms: Option<f64>,
) -> serde_json::Value {
    let mut body = json!({
        "type": "Results",
        "is_final": is_final,
        "speech_final": is_final,
        "start": (start_s * 1000.0).round() / 1000.0,
        "duration": (duration_s * 1000.0).round() / 1000.0,
        "channel": {
            "alternatives": [{
                "transcript": transcript,
            }]
        }
    });
    if let Some(seq) = seq {
        body["seq"] = seq.clone();
    }
    if let Some(ms) = server_ms {
        body["server_ms"] = json!((ms * 100.0).round() / 100.0);
    }
    body
}

async fn session(
    state: Arc<AsrServer>,
    mut socket: WebSocket,
    ids: RequestIds,
    params: ListenParams,
    route: Route,
    finalization: FinalizationPolicy,
) {
    let _metrics = AsrSessionMetrics::new(state.metrics(&params.model));
    let mut shutdown = state.shutdown.subscribe();
    let streaming = route.stream_finals();
    // Only true incremental cache-aware streaming engines (`stream_stride().is_some()`, e.g.
    // Conformer RNNT/TDT) maintain sliding encoder state across partials; offline-window encdec
    // models (`PacketEncDec`, `stream_finals() == true` with `stream_stride() == None`) must keep
    // the 30 s turn cap and must never compact leading audio.
    let incremental = streaming && route.stream_stride().is_some();
    let (first_partial, step_partial) = route.stream_stride().unwrap_or(if incremental {
        (STREAM_STRIDE, STREAM_STRIDE)
    } else {
        (PARTIAL_STRIDE, PARTIAL_STRIDE)
    });
    let max_turn_samples = MAX_SAMPLES.saturating_sub(finalization.final_padding_samples);
    let mut resampler = Resampler::new(params.sample_rate).expect("a listed stream rate");
    let mut tracker = SilenceTracker::new(state.vad.clone(), params.turns);
    let mut frontend = AudioFrontend::new(&params.frontend);
    let log_audio = crate::config::RuntimeConfig::get().asr_listen_audio_stats;

    let mut conn_audio_samples: u64 = 0;
    let mut turn_start_samples: u64 = 0;
    /// Global sample index of `turn_samples[0]` when long streaming turns (>22 s) compact prefix.
    let mut turn_base_samples: usize = 0;
    let mut turn_samples: Vec<f32> = Vec::new();
    let mut windows: Arc<parking_lot::Mutex<WindowCache>> = Default::default();
    let mut partial: Option<PartialFlight> = None;
    let mut partial_at: usize = 0;
    let mut submitted_partial_at: usize = 0;
    /// Highest sample count confirmed stepped by a completed partial (safe compaction watermark).
    let mut committed_partial_at: usize = 0;
    let mut last_partial = String::new();
    let mut spec: Option<SpecFinal> = None;
    let mut last_spec_gen: Option<u64> = None;
    let mut final_flights: VecDeque<FinalFlight> = VecDeque::new();
    let mut closing = false;

    let mut ping =
        tokio::time::interval_at(tokio::time::Instant::now() + PING_INTERVAL, PING_INTERVAL);
    let mut last_pong = tokio::time::Instant::now();
    let mut idle_at = tokio::time::Instant::now() + LISTEN_IDLE;

    let make_opts = |final_pass: bool,
                     turn_key: Option<crate::serve::turns::TurnKey>,
                     win: Option<Arc<parking_lot::Mutex<WindowCache>>>,
                     priority: bool,
                     sample_offset: usize| AsrOpts {
        final_pass,
        ids: Some(RequestIds {
            session_end: false,
            turn_key,
            ..ids.with_new_request()
        }),
        windows: win,
        deltas: None,
        report: None,
        priority,
        sample_offset,
        ..Default::default()
    };

    loop {
        if closing && final_flights.is_empty() {
            close(&mut socket, 1000, "done").await;
            return;
        }
        if !final_flights.is_empty() {
            idle_at = tokio::time::Instant::now() + LISTEN_IDLE;
        }

        let message = tokio::select! {
            biased;
            event = next_final(&mut final_flights), if !final_flights.is_empty() => {
                let mut f = final_flights.pop_front().expect("guarded");
                let sent = match event {
                    FrontFinal::Done(Ok(Ok(result))) => {
                        f.run.first();
                        f.run.done();
                        let server_ms = f.finalize_at.elapsed().as_secs_f64() * 1000.0;
                        send(
                            &mut socket,
                            final_message(
                                &result.text,
                                f.from_finalize,
                                f.start_s,
                                f.duration_s,
                                f.seq.as_ref(),
                                server_ms,
                                f.audio.take(),
                            ),
                        )
                        .await
                    }
                    FrontFinal::Done(Ok(Err(err))) => {
                        tracing::warn!(%err, "listen final failed");
                        send(
                            &mut socket,
                            json!({"type": "Warning", "code": "transcription_error", "message": err.to_string()}),
                        )
                        .await
                    }
                    FrontFinal::Done(Err(_)) => {
                        close(&mut socket, 1011, "ASR engine closed").await;
                        return;
                    }
                    FrontFinal::Timeout => {
                        send(
                            &mut socket,
                            json!({"type": "Warning", "code": "timeout", "message": DEADLINE}),
                        )
                        .await
                    }
                };
                if !sent {
                    return;
                }
                continue;
            }
            res = poll_spec(&mut spec), if spec_is_running(&spec) => {
                if let Some(s) = spec.as_mut() {
                    match res {
                        Ok(result) => {
                            if params.interim_results {
                                if let Ok(tr) = &result {
                                    if !tr.text.is_empty() && tr.text != last_partial {
                                        let start_s = turn_start_samples as f64 / SAMPLE_RATE as f64;
                                        let dur_s = s.samples_len as f64 / SAMPLE_RATE as f64;
                                        if !send(
                                            &mut socket,
                                            results_message(&tr.text, false, start_s, dur_s, None, None),
                                        )
                                        .await
                                        {
                                            return;
                                        }
                                        last_partial = tr.text.clone();
                                    }
                                }
                            }
                            s.state = SpecState::Ready(result);
                        }
                        Err(_) => {
                            spec = None;
                        }
                    }
                }
                continue;
            }
            res = async { (&mut partial.as_mut().expect("guarded").work).await }, if partial.is_some() => {
                let p = partial.take().expect("guarded");
                if let Ok(Ok(result)) = res {
                    committed_partial_at = committed_partial_at.max(p.samples_len);
                    if params.interim_results
                        && (!result.text.is_empty() || !last_partial.is_empty())
                    {
                        let start_s = turn_start_samples as f64 / SAMPLE_RATE as f64;
                        let dur_s = p.samples_len as f64 / SAMPLE_RATE as f64;
                        if !send(
                            &mut socket,
                            results_message(&result.text, false, start_s, dur_s, None, None),
                        )
                        .await
                        {
                            return;
                        }
                        last_partial = result.text;
                    }
                }
                continue;
            }
            m = tokio::time::timeout_at(idle_at, socket.recv()) => match m {
                Ok(Some(Ok(m))) => m,
                Err(_) => {
                    close(&mut socket, 1000, "idle timeout").await;
                    return;
                }
                _ => return,
            },
            _ = ping.tick() => {
                if last_pong.elapsed() >= PONG_TIMEOUT {
                    close(&mut socket, 1001, "ping timeout").await;
                    return;
                }
                if socket.send(Message::Ping(Vec::new())).await.is_err() {
                    return;
                }
                continue;
            }
            Ok(()) = shutdown.changed() => {
                if *shutdown.borrow() {
                    close(&mut socket, 1001, SHUTTING_DOWN).await;
                    return;
                }
                continue;
            }
        };

        let mut turn_end: Option<TurnEnd> = None;
        match message {
            Message::Binary(bytes) => {
                if closing {
                    continue;
                }
                idle_at = tokio::time::Instant::now() + LISTEN_IDLE;
                let Some(decoded) = params.encoding.decode(&bytes) else {
                    let _ = send(
                        &mut socket,
                        json!({"type": "Warning", "code": "invalid_audio", "message": "odd PCM byte length"}),
                    )
                    .await;
                    continue;
                };
                let pcm = resampler.push(&decoded);
                if pcm.is_empty() {
                    continue;
                }
                conn_audio_samples += pcm.len() as u64;
                // The model's view of the same samples (levelled when the call asks for it); the
                // tracker below keeps reading the audio as it arrived.
                let heard = frontend.push(&pcm);
                if incremental {
                    // Cache-aware streaming encoders have constant sliding KV/conv state, so
                    // single turns are unbounded in length (consumed PCM compacts below).
                    turn_samples.extend_from_slice(&heard);
                } else {
                    let avail = max_turn_samples.saturating_sub(turn_samples.len());
                    turn_samples.extend_from_slice(&heard[..avail.min(heard.len())]);
                }
                let prev_gen = tracker.speech_generation;
                tracker.push(&pcm);
                // Before voice onset, cap pre-speech dead air at 1.0 s while leaving normal turns
                // untouched.
                if !tracker.speech_seen()
                    && turn_base_samples == 0
                    && partial_at == 0
                    && partial.is_none()
                    && turn_samples.len() > PRE_SPEECH_SAMPLES
                {
                    let drop_len = turn_samples.len() - PRE_SPEECH_SAMPLES;
                    turn_samples.drain(..drop_len);
                    turn_start_samples += drop_len as u64;
                }
                if tracker.speech_generation != prev_gen {
                    // Speech resumed after a pause: drop any speculative final. It ended a copy of
                    // the turn's stream, so the next partial steps on from where the turn paused
                    // (or reopens the stream from the start where the engine has no copies).
                    if spec.take().is_some() {
                        partial = None;
                    }
                }

                // Compact already-stepped leading PCM on long unbroken streaming turns (>22 s) so
                // host RAM and partial clone cost stay O(1) (~2-4 s) even on multi-hour turns.
                // Compaction uses `committed_partial_at` (confirmed completed on the engine) and
                // aligns to an exact multiple of 320 samples (20 ms = 2 * 160 hop).
                const LONG_TURN_COMPACT_AFTER: usize = 22 * SAMPLE_RATE as usize;
                const LONG_TURN_SPEC_LIMIT: usize = 20 * SAMPLE_RATE as usize;
                const LONG_TURN_KEEP_BEHIND: usize = 2 * SAMPLE_RATE as usize;
                const LONG_TURN_MIN_COMPACT: usize = 4 * SAMPLE_RATE as usize;
                const LONG_TURN_ALIGN_SAMPLES: usize = 320;
                if incremental
                    && partial.is_none()
                    && spec.is_none()
                    && turn_base_samples + turn_samples.len() > LONG_TURN_COMPACT_AFTER
                    && committed_partial_at > turn_base_samples + LONG_TURN_MIN_COMPACT
                {
                    let target_base = ((committed_partial_at - LONG_TURN_KEEP_BEHIND)
                        / LONG_TURN_ALIGN_SAMPLES)
                        * LONG_TURN_ALIGN_SAMPLES;
                    let drop_len = target_base.saturating_sub(turn_base_samples);
                    if drop_len > 0 && drop_len < turn_samples.len() {
                        turn_samples.drain(..drop_len);
                        turn_base_samples += drop_len;
                    }
                }

                let turn_total = turn_base_samples + turn_samples.len();

                // Speculative finalization once sustained silence follows speech (for normal
                // turns <=20 s; paused automatically when GPU load is high so peak concurrency
                // avoids fork/discard churn).
                let slow_round = route.asr_step_us() >= SPEC_SLOW_ROUND_US;
                let spec_limit = if slow_round {
                    SPEC_SLOW_MAX_IN_FLIGHT
                } else {
                    SPEC_MAX_IN_FLIGHT
                };
                if tracker.should_speculate(last_spec_gen)
                    && route.asr_in_flight() < spec_limit
                    && (!slow_round || partial.is_none())
                    && turn_base_samples == 0
                    && turn_total >= SAMPLE_RATE as usize / 2
                    && (!incremental || turn_total <= LONG_TURN_SPEC_LIMIT)
                {
                    last_spec_gen = Some(tracker.speech_generation);
                    partial = None;
                    let mut audio = turn_samples.clone();
                    // The copy also takes the part-frame the front end still holds, so a
                    // speculative final hears every sample the turn has so far.
                    let held = frontend.pending();
                    if incremental || audio.len() + held.len() <= max_turn_samples {
                        audio.extend(held);
                    }
                    append_final_padding(
                        &mut audio,
                        finalization.final_padding_samples,
                        finalization.final_padding_amplitude,
                    );
                    let cancel = Cancellation(Arc::new(AtomicBool::new(false)));
                    let win = incremental.then(|| windows.clone());
                    if let Ok(work) = route.submit(
                        audio,
                        params.language.clone(),
                        String::new(),
                        cancel.0.clone(),
                        AsrOpts {
                            speculative: true,
                            trailing_silence_ms: tracker
                                .effective_trailing_silence_ms(tracker.quiet_ms),
                            ..make_opts(true, None, win.clone(), true, turn_base_samples)
                        },
                    ) {
                        spec = Some(SpecFinal {
                            generation: tracker.speech_generation,
                            samples_len: turn_total,
                            state: SpecState::Running {
                                work,
                                cancel,
                                _stream: win,
                            },
                        });
                    }
                } else if (params.interim_results || incremental)
                    && tracker.speech_seen()
                    && tracker.quiet_ms < MAX_TRAILING_SILENCE_MS
                    && spec.is_none()
                    && partial.is_none()
                    && ((partial_at == 0 && turn_total >= first_partial)
                        || (partial_at > 0 && turn_total >= partial_at + step_partial))
                {
                    // Advance on exact packet-window stride boundaries to avoid 100 ms frame
                    // quantization drift (`640 ms` cadence instead of `700 ms`).
                    let mut next_at = if partial_at == 0 {
                        first_partial
                    } else {
                        partial_at + step_partial
                    };
                    while next_at + step_partial <= turn_total {
                        next_at += step_partial;
                    }
                    partial_at = next_at;
                    submitted_partial_at = submitted_partial_at.max(turn_total);
                    let cancel = Cancellation(Arc::new(AtomicBool::new(false)));
                    if let Ok(work) = route.submit(
                        turn_samples.clone(),
                        params.language.clone(),
                        String::new(),
                        cancel.0.clone(),
                        make_opts(false, None, Some(windows.clone()), false, turn_base_samples),
                    ) {
                        partial = Some(PartialFlight {
                            samples_len: turn_total,
                            _cancel: cancel,
                            work,
                        });
                    }
                }
                if params
                    .endpointing_ms
                    .is_some_and(|ms| tracker.turn_ended(ms))
                {
                    turn_end = Some(TurnEnd {
                        seq: None,
                        from_finalize: false,
                    });
                }
            }
            Message::Text(text) => {
                idle_at = tokio::time::Instant::now() + LISTEN_IDLE;
                let Ok(val) = serde_json::from_str::<serde_json::Value>(&text) else {
                    continue;
                };
                match val["type"].as_str().unwrap_or_default() {
                    "Finalize" => {
                        turn_end = Some(TurnEnd {
                            seq: val.get("seq").cloned(),
                            from_finalize: true,
                        });
                    }
                    "CloseStream" => {
                        // A turn still open gets its final before the close.
                        if !closing && tracker.speech_seen() {
                            turn_end = Some(TurnEnd {
                                seq: None,
                                from_finalize: false,
                            });
                        } else {
                            partial = None;
                            spec = None;
                        }
                        closing = true;
                    }
                    "KeepAlive" => {}
                    _ => {}
                }
            }
            Message::Pong(_) => {
                last_pong = tokio::time::Instant::now();
            }
            Message::Ping(_) => {}
            Message::Close(_) => return,
        }

        // End the turn: finalize its audio, then start the next one on this connection.
        if let Some(TurnEnd { seq, from_finalize }) = turn_end {
            let finalize_at = Instant::now();
            let tail = resampler.finish();
            resampler = Resampler::new(params.sample_rate).expect("a listed stream rate");
            conn_audio_samples += tail.len() as u64;
            // The front end's held part-frame belongs to this turn: after the flush the model's
            // view and the arriving audio are the same length again.
            let mut heard = frontend.push(&tail).into_owned();
            heard.extend(frontend.flush());
            if incremental {
                turn_samples.extend_from_slice(&heard);
            } else {
                let avail = max_turn_samples.saturating_sub(turn_samples.len());
                turn_samples.extend_from_slice(&heard[..avail.min(heard.len())]);
            }
            let turn_audio = frontend.end_turn();
            if log_audio {
                tracing::info!(
                    target: "plowrt::asr::audio",
                    session = ids.session.as_deref().unwrap_or_default(),
                    from_finalize,
                    audio = %turn_audio.json(),
                    "listen turn audio"
                );
            }
            let audio = params.audio_stats.then(|| turn_audio.json());
            let turn_total = turn_base_samples + turn_samples.len();
            let start_s = turn_start_samples as f64 / SAMPLE_RATE as f64;
            let duration_s = turn_total as f64 / SAMPLE_RATE as f64;
            let run = crate::serve::turns::StageRun::start(
                &ids,
                crate::serve::turns::Kind::Asr,
                &params.model,
                state.metrics(&params.model),
                finalize_at,
                true,
            );
            let deadline = state
                .request_timeout
                .map(|t| tokio::time::Instant::now() + t);

            let spec_hit = spec
                .take()
                .filter(|s| s.generation == tracker.speech_generation);
            let flight_state = if let Some(hit) = spec_hit {
                match hit.state {
                    SpecState::Ready(res) => FinalState::Ready(Some(res)),
                    SpecState::Running {
                        work,
                        cancel,
                        _stream,
                    } => FinalState::Running {
                        work,
                        _cancel: cancel,
                        _stream,
                    },
                }
            } else if turn_total < MIN_FINAL_SAMPLES {
                FinalState::Ready(Some(Ok(Transcript {
                    text: String::new(),
                    language: params.language.clone(),
                })))
            } else {
                drop(partial.take());
                let mut audio = std::mem::take(&mut turn_samples);
                // Trim excess dead trailing silence past MAX_TRAILING_SILENCE_MS
                // (keeping full speech + 560 ms post-speech tail, and never trimming
                // past audio already stepped by partials) so Finalize stays 1 step.
                let energy_quiet_ms = tail_low_energy_ms(&audio);
                let mut kept_quiet_ms = tracker.quiet_ms.max(energy_quiet_ms);
                if incremental && kept_quiet_ms > MAX_TRAILING_SILENCE_MS {
                    let excess_ms = kept_quiet_ms - MAX_TRAILING_SILENCE_MS;
                    let excess_samples = (excess_ms as usize * SAMPLE_RATE as usize) / 1000;
                    let min_total = submitted_partial_at
                        .max(partial_at)
                        .max(committed_partial_at)
                        .max(MIN_FINAL_SAMPLES);
                    let min_len = min_total.saturating_sub(turn_base_samples);
                    let trim = excess_samples.min(audio.len().saturating_sub(min_len));
                    if trim > 0 {
                        audio.truncate(audio.len() - trim);
                        let trimmed_ms = ((trim as u64 * 1000) / SAMPLE_RATE as u64) as u32;
                        kept_quiet_ms = kept_quiet_ms.saturating_sub(trimmed_ms);
                    }
                }
                if turn_base_samples == 0 && audio.len() < SAMPLE_RATE as usize / 2 {
                    audio.resize(SAMPLE_RATE as usize / 2, 0.0);
                }
                append_final_padding(
                    &mut audio,
                    finalization.final_padding_samples,
                    finalization.final_padding_amplitude,
                );
                let cancel = Cancellation(Arc::new(AtomicBool::new(false)));
                let win = incremental.then(|| windows.clone());
                let trailing_ms = if tracker.quiet_ms >= energy_quiet_ms {
                    tracker.effective_trailing_silence_ms(kept_quiet_ms)
                } else {
                    kept_quiet_ms
                };
                match route.submit(
                    audio,
                    params.language.clone(),
                    String::new(),
                    cancel.0.clone(),
                    AsrOpts {
                        trailing_silence_ms: trailing_ms,
                        ..make_opts(true, run.key(), win.clone(), true, turn_base_samples)
                    },
                ) {
                    Ok(work) => FinalState::Running {
                        work,
                        _cancel: cancel,
                        _stream: win,
                    },
                    Err(SubmitError::Full) => {
                        let _ = send(
                                        &mut socket,
                                        json!({"type": "Warning", "code": "audio_dropped", "message": "ASR queue full"}),
                                    )
                                    .await;
                        FinalState::Ready(Some(Ok(Transcript {
                            text: String::new(),
                            language: params.language.clone(),
                        })))
                    }
                    Err(SubmitError::Closed) => {
                        close(&mut socket, 1013, "ASR engine unavailable").await;
                        return;
                    }
                }
            };

            // Fast path: reply immediately when already ready and no earlier finals wait.
            if final_flights.is_empty() {
                if let FinalState::Ready(Some(Ok(result))) = flight_state {
                    let mut run = run;
                    run.first();
                    run.done();
                    let server_ms = finalize_at.elapsed().as_secs_f64() * 1000.0;
                    if !send(
                        &mut socket,
                        final_message(
                            &result.text,
                            from_finalize,
                            start_s,
                            duration_s,
                            seq.as_ref(),
                            server_ms,
                            audio,
                        ),
                    )
                    .await
                    {
                        return;
                    }
                } else {
                    final_flights.push_back(FinalFlight {
                        seq,
                        from_finalize,
                        audio,
                        start_s,
                        duration_s,
                        finalize_at,
                        deadline,
                        run,
                        state: flight_state,
                    });
                }
            } else if final_flights.len() < MAX_PENDING_FINALS {
                final_flights.push_back(FinalFlight {
                    seq,
                    from_finalize,
                    audio,
                    start_s,
                    duration_s,
                    finalize_at,
                    deadline,
                    run,
                    state: flight_state,
                });
            } else {
                close(&mut socket, 1013, "too many pending finalizations").await;
                return;
            }

            // Reset turn state cleanly for the next turn on the same connection.
            turn_start_samples = conn_audio_samples;
            turn_base_samples = 0;
            turn_samples.clear();
            windows = Default::default();
            partial = None;
            partial_at = 0;
            submitted_partial_at = 0;
            committed_partial_at = 0;
            last_partial.clear();
            spec = None;
            last_spec_gen = None;
            tracker.reset_turn();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use futures::{SinkExt, StreamExt};
    use std::sync::atomic::AtomicUsize;
    use tokio_tungstenite::tungstenite::Message as ClientMsg;

    struct FakeStreamEngine {
        calls: Arc<AtomicUsize>,
        streams: HashMap<u64, Vec<f32>>,
        next_id: u64,
        /// Whether `stream_fork` copies streams; streams opened and samples pushed so far.
        forks: bool,
        opened: Arc<AtomicUsize>,
        pushed: Arc<AtomicUsize>,
    }

    impl FakeStreamEngine {
        fn new(calls: Arc<AtomicUsize>) -> Self {
            Self {
                calls,
                streams: HashMap::new(),
                next_id: 1,
                forks: false,
                opened: Default::default(),
                pushed: Default::default(),
            }
        }
    }

    impl Transcriber for FakeStreamEngine {
        fn language(&self, requested: Option<&str>) -> crate::Result<Option<String>> {
            Ok(requested.map(str::to_owned).or_else(|| Some("en".into())))
        }

        fn transcribe(
            &mut self,
            samples: &[f32],
            language: Option<&str>,
            _context: &str,
            _cancel: &AtomicBool,
        ) -> crate::Result<Transcript> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            Ok(Transcript {
                text: format!("offline:{}", samples.len()),
                language: self.language(language)?,
            })
        }

        fn stream_finals(&self) -> bool {
            true
        }

        fn stream_slots(&self) -> Option<usize> {
            Some(16)
        }

        fn stream_stride(&self) -> Option<(usize, usize)> {
            Some((11_040, 10_240))
        }

        fn stream_open(&mut self) -> crate::Result<Option<u64>> {
            let id = self.next_id;
            self.next_id += 1;
            self.streams.insert(id, Vec::new());
            self.opened.fetch_add(1, Ordering::Relaxed);
            Ok(Some(id))
        }

        fn stream_fork(&mut self, id: u64) -> crate::Result<Option<u64>> {
            if !self.forks {
                return Ok(None);
            }
            let copy = self.streams[&id].clone();
            let fork = self.next_id;
            self.next_id += 1;
            self.streams.insert(fork, copy);
            Ok(Some(fork))
        }

        fn stream_close(&mut self, id: u64) {
            self.streams.remove(&id);
        }

        fn stream_push_round(
            &mut self,
            pushes: &[StreamPush<'_>],
        ) -> Vec<crate::Result<Option<String>>> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            pushes
                .iter()
                .map(|p| {
                    let buf = self.streams.get_mut(&p.id).expect("open stream");
                    buf.extend_from_slice(p.samples);
                    self.pushed.fetch_add(p.samples.len(), Ordering::Relaxed);
                    let loud = buf.iter().filter(|&&x| x.abs() > 0.05).count();
                    let label = if p.finish { "final" } else { "partial" };
                    let text = format!("{label}:{}:loud={loud}", buf.len());
                    if p.finish {
                        self.streams.remove(&p.id);
                    }
                    Ok(Some(text))
                })
                .collect()
        }
    }

    async fn spawn_server(calls: Arc<AtomicUsize>) -> std::net::SocketAddr {
        let server = AsrServer::new("test-asr".into(), FakeStreamEngine::new(calls));
        let app = server.router(true);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        addr
    }

    fn pcm8k_tone(ms: usize, amp: i16) -> Vec<u8> {
        let n = 8 * ms;
        let mut out = Vec::with_capacity(n * 2);
        for i in 0..n {
            let s = if (i / 4) % 2 == 0 { amp } else { -amp };
            out.extend_from_slice(&s.to_le_bytes());
        }
        out
    }

    fn pcm8k_silence(ms: usize) -> Vec<u8> {
        vec![0u8; 8 * ms * 2]
    }

    #[tokio::test]
    async fn listen_multi_turn_partials_speculative_finalize_and_close() {
        let calls = Arc::new(AtomicUsize::new(0));
        let addr = spawn_server(calls.clone()).await;
        let url = format!(
            "ws://{addr}/v1/listen?encoding=linear16&sample_rate=8000&channels=1&call_id=c1"
        );
        let (mut ws, _) = tokio_tungstenite::connect_async(&url).await.unwrap();

        // Turn 1: 900 ms speech + 700 ms silence -> triggers partial AND speculative finalize!
        for _ in 0..9 {
            ws.send(ClientMsg::Binary(pcm8k_tone(100, 8000).into()))
                .await
                .unwrap();
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        for _ in 0..7 {
            ws.send(ClientMsg::Binary(pcm8k_silence(100).into()))
                .await
                .unwrap();
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        let t_fin = Instant::now();
        ws.send(ClientMsg::Text(r#"{"type":"Finalize","seq":1}"#.into()))
            .await
            .unwrap();

        let mut partials = 0usize;
        let mut final1 = None;
        while let Some(Ok(msg)) = tokio::time::timeout(Duration::from_secs(5), ws.next())
            .await
            .unwrap()
        {
            if let ClientMsg::Text(txt) = msg {
                let v: serde_json::Value = serde_json::from_str(&txt).unwrap();
                assert_eq!(v["type"], "Results");
                if v["is_final"] == true {
                    final1 = Some((v, t_fin.elapsed()));
                    break;
                } else {
                    partials += 1;
                    assert!(v["start"].as_f64().is_some());
                    assert!(v["duration"].as_f64().is_some());
                }
            }
        }
        let (f1, elapsed1) = final1.expect("received final 1");
        assert!(partials >= 1, "expected at least one interim partial");
        assert_eq!(f1["seq"], 1);
        assert!(f1["server_ms"].as_f64().unwrap() < 100.0);
        assert!(elapsed1 < Duration::from_millis(100));
        let t1 = f1["channel"]["alternatives"][0]["transcript"]
            .as_str()
            .unwrap();
        assert!(t1.starts_with("final:"), "unexpected transcript: {t1}");

        // Turn 2: speech + 400 ms pause (triggers speculation) + RESUMED speech + Finalize!
        // Ensures resumed speech invalidates speculation and preserves ALL speech samples.
        for _ in 0..5 {
            ws.send(ClientMsg::Binary(pcm8k_tone(100, 8000).into()))
                .await
                .unwrap();
        }
        for _ in 0..4 {
            ws.send(ClientMsg::Binary(pcm8k_silence(100).into()))
                .await
                .unwrap();
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        // Resume speech for another 500 ms before immediate Finalize.
        for _ in 0..5 {
            ws.send(ClientMsg::Binary(pcm8k_tone(100, 8000).into()))
                .await
                .unwrap();
        }
        ws.send(ClientMsg::Text(r#"{"type":"Finalize","seq":2}"#.into()))
            .await
            .unwrap();

        let mut final2 = None;
        while let Some(Ok(msg)) = tokio::time::timeout(Duration::from_secs(5), ws.next())
            .await
            .unwrap()
        {
            if let ClientMsg::Text(txt) = msg {
                let v: serde_json::Value = serde_json::from_str(&txt).unwrap();
                if v["is_final"] == true {
                    final2 = Some(v);
                    break;
                }
            }
        }
        let f2 = final2.expect("received final 2");
        assert_eq!(f2["seq"], 2);
        let t2 = f2["channel"]["alternatives"][0]["transcript"]
            .as_str()
            .unwrap();
        // Both speech bursts (500ms + 500ms = ~16000 loud samples at 16 kHz) must be preserved!
        let loud: usize = t2.split("loud=").nth(1).unwrap().parse().unwrap();
        assert!(
            loud > 10_000,
            "resumed speech must not be lost after speculation invalidation: {t2}"
        );

        ws.send(ClientMsg::Text(r#"{"type":"CloseStream"}"#.into()))
            .await
            .unwrap();
        while let Some(Ok(msg)) = tokio::time::timeout(Duration::from_secs(5), ws.next())
            .await
            .unwrap()
        {
            if let ClientMsg::Close(frame) = msg {
                assert_eq!(frame.map(|f| u16::from(f.code)), Some(1000));
                break;
            }
        }
    }

    /// One turn with a mid-turn pause long enough for a speculative final: its final transcript,
    /// the streams the engine opened and the samples pushed to it.
    async fn paused_turn(forks: bool) -> (String, usize, usize) {
        let mut engine = FakeStreamEngine::new(Default::default());
        engine.forks = forks;
        let (opened, pushed) = (engine.opened.clone(), engine.pushed.clone());
        let app = AsrServer::new("test-asr".into(), engine).router(true);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let url = format!("ws://{addr}/v1/listen?encoding=linear16&sample_rate=8000&channels=1");
        let (mut ws, _) = tokio_tungstenite::connect_async(&url).await.unwrap();
        let (speech, pause) = (pcm8k_tone(100, 8000), pcm8k_silence(100));
        for (chunk, count) in [(&speech, 30), (&pause, 5), (&speech, 20), (&pause, 5)] {
            for _ in 0..count {
                ws.send(ClientMsg::Binary(chunk.clone().into()))
                    .await
                    .unwrap();
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        }
        ws.send(ClientMsg::Text(r#"{"type":"Finalize","seq":1}"#.into()))
            .await
            .unwrap();
        while let Some(Ok(msg)) = tokio::time::timeout(Duration::from_secs(5), ws.next())
            .await
            .unwrap()
        {
            if let ClientMsg::Text(txt) = msg {
                let v: serde_json::Value = serde_json::from_str(&txt).unwrap();
                if v["is_final"] == true {
                    let text = v["channel"]["alternatives"][0]["transcript"].as_str();
                    return (
                        text.unwrap().to_owned(),
                        opened.load(Ordering::Relaxed),
                        pushed.load(Ordering::Relaxed),
                    );
                }
            }
        }
        panic!("no final");
    }

    #[tokio::test]
    async fn listen_resumed_speech_steps_the_same_stream_on() {
        let (text, opened, pushed) = paused_turn(true).await;
        let (restarted, reopened, repushed) = paused_turn(false).await;
        assert_eq!(text, restarted, "a kept stream must not change the final");
        assert_eq!((opened, reopened), (1, 2));
        // Without copies the 3.5 s before the resumption are pushed again.
        assert!(pushed + 40_000 < repushed, "{pushed} vs {repushed}");
    }

    /// Sends `turns` of 900 ms speech + 1 s silence and no `Finalize`, then `CloseStream` after
    /// `tail_ms` more speech; returns the finals.
    async fn finals_without_finalize(
        endpointing: &str,
        turns: usize,
        tail_ms: usize,
    ) -> Vec<serde_json::Value> {
        let addr = spawn_server(Arc::new(AtomicUsize::new(0))).await;
        let url = format!("ws://{addr}/v1/listen?sample_rate=8000&endpointing={endpointing}");
        let (mut ws, _) = tokio_tungstenite::connect_async(&url).await.unwrap();
        for _ in 0..turns {
            for chunk in vec![pcm8k_tone(100, 8000); 9]
                .into_iter()
                .chain(vec![pcm8k_silence(100); 10])
            {
                ws.send(ClientMsg::Binary(chunk.into())).await.unwrap();
                tokio::time::sleep(Duration::from_millis(2)).await;
            }
        }
        if tail_ms > 0 {
            ws.send(ClientMsg::Binary(pcm8k_tone(tail_ms, 8000).into()))
                .await
                .unwrap();
        }
        ws.send(ClientMsg::Text(r#"{"type":"CloseStream"}"#.into()))
            .await
            .unwrap();
        let mut finals = Vec::new();
        while let Some(Ok(msg)) = tokio::time::timeout(Duration::from_secs(5), ws.next())
            .await
            .unwrap()
        {
            if let ClientMsg::Text(txt) = msg {
                let v: serde_json::Value = serde_json::from_str(&txt).unwrap();
                if v["is_final"] == true {
                    finals.push(v);
                }
            }
        }
        finals
    }

    #[tokio::test]
    async fn listen_endpointing_ends_turns_the_client_does_not() {
        let finals = finals_without_finalize("640", 2, 0).await;
        assert_eq!(finals.len(), 2, "{finals:?}");
        for f in &finals {
            assert_eq!(f["from_finalize"], false);
            assert!(f.get("seq").is_none());
            let text = f["channel"]["alternatives"][0]["transcript"].as_str();
            assert!(text.unwrap().contains("loud="), "{f}");
        }
        assert!(finals[1]["start"].as_f64().unwrap() > 1.0);
        assert!(endpointing(Some("50"), 0).is_err());
        assert_eq!(endpointing(None, 640), Ok(Some(640)));
        assert_eq!(endpointing(Some("false"), 640), Ok(None));
    }

    #[tokio::test]
    async fn listen_close_stream_finalizes_the_open_turn() {
        let finals = finals_without_finalize("false", 1, 500).await;
        assert_eq!(finals.len(), 1, "{finals:?}");
        assert_eq!(finals[0]["from_finalize"], false);
    }

    #[tokio::test]
    async fn listen_long_unbroken_turn_past_30s_streams_and_compacts() {
        let calls = Arc::new(AtomicUsize::new(0));
        let addr = spawn_server(calls).await;
        let url = format!("ws://{addr}/v1/listen?encoding=linear16&sample_rate=8000&channels=1");
        let (mut ws, _) = tokio_tungstenite::connect_async(&url).await.unwrap();

        // Stream a 45-second unbroken turn (well past the 30 s offline bucket cap) in 500 ms
        // chunks, draining partials along the way so compaction fires cleanly mid-turn.
        let chunk = pcm8k_tone(500, 8000);
        let mut partials = 0usize;
        for _ in 0..90 {
            ws.send(ClientMsg::Binary(chunk.clone().into()))
                .await
                .unwrap();
            while let Ok(Some(Ok(ClientMsg::Text(txt)))) =
                tokio::time::timeout(Duration::from_millis(2), ws.next()).await
            {
                let v: serde_json::Value = serde_json::from_str(&txt).unwrap();
                if v["type"] == "Results" && v["is_final"] == false {
                    partials += 1;
                }
            }
        }
        ws.send(ClientMsg::Text(r#"{"type":"Finalize","seq":1}"#.into()))
            .await
            .unwrap();

        let mut final_msg = None;
        while let Some(Ok(msg)) = tokio::time::timeout(Duration::from_secs(10), ws.next())
            .await
            .unwrap()
        {
            if let ClientMsg::Text(txt) = msg {
                let v: serde_json::Value = serde_json::from_str(&txt).unwrap();
                if v["is_final"] == true {
                    final_msg = Some(v);
                    break;
                } else if v["type"] == "Results" {
                    partials += 1;
                }
            }
        }
        assert!(
            partials >= 10,
            "expected continuous partials over 45s turn, got {partials}"
        );
        let f = final_msg.expect("received final for 45s turn");
        assert_eq!(f["seq"], 1);
        let dur = f["duration"].as_f64().unwrap();
        assert!(
            dur >= 44.5 && dur <= 45.5,
            "expected ~45s turn duration without 30s truncation, got {dur}"
        );
        let transcript = f["channel"]["alternatives"][0]["transcript"]
            .as_str()
            .unwrap();
        let loud: usize = transcript.split("loud=").nth(1).unwrap().parse().unwrap();
        // 45 s * 16 kHz = 720,000 samples (must be >> 30 s = 480,000).
        assert!(
            loud > 600_000,
            "expected full 45s audio preserved through streaming compaction, got {transcript}"
        );
    }

    /// Models `PacketEncDecTranscriber` (e.g., Cohere-Transcribe-2): `stream_finals() == true`,
    /// `stream_slots() == Some(max_slots)`, `upload_batch() == max_slots`, NO `stream_open`, and
    /// NO `stream_stride`. Ensures `/v1/listen` caps at 30 s and never compacts leading audio.
    struct FakeEncDecEngine;

    impl Transcriber for FakeEncDecEngine {
        fn language(&self, requested: Option<&str>) -> crate::Result<Option<String>> {
            Ok(requested.map(str::to_owned).or_else(|| Some("en".into())))
        }

        fn batch_capacity(&self) -> usize {
            16
        }

        fn stream_finals(&self) -> bool {
            true
        }

        fn stream_slots(&self) -> Option<usize> {
            Some(16)
        }

        fn upload_batch(&self) -> usize {
            16
        }

        fn transcribe(
            &mut self,
            samples: &[f32],
            language: Option<&str>,
            _context: &str,
            _cancel: &AtomicBool,
        ) -> crate::Result<Transcript> {
            if samples.len() > MAX_SAMPLES {
                return Err(crate::RuntimeError::Rejected(format!(
                    "encdec audio {} exceeds 30 s bucket {}",
                    samples.len(),
                    MAX_SAMPLES
                )));
            }
            let loud = samples.iter().filter(|&&x| x.abs() > 0.05).count();
            Ok(Transcript {
                text: format!("encdec:{}:loud={loud}", samples.len()),
                language: self.language(language)?,
            })
        }
    }

    #[tokio::test]
    async fn listen_non_incremental_encdec_caps_at_30s_without_compacting() {
        let server = AsrServer::new("test-encdec".into(), FakeEncDecEngine);
        let app = server.router(true);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });

        let url = format!("ws://{addr}/v1/listen?encoding=linear16&sample_rate=8000&channels=1");
        let (mut ws, _) = tokio_tungstenite::connect_async(&url).await.unwrap();

        // Send 35 s of continuous speech (past both 22 s compaction threshold and 30 s cap).
        let chunk = pcm8k_tone(500, 8000);
        for _ in 0..70 {
            ws.send(ClientMsg::Binary(chunk.clone().into()))
                .await
                .unwrap();
            while let Ok(Some(Ok(_))) =
                tokio::time::timeout(Duration::from_millis(2), ws.next()).await
            {}
        }
        ws.send(ClientMsg::Text(r#"{"type":"Finalize","seq":1}"#.into()))
            .await
            .unwrap();

        let mut final_msg = None;
        while let Some(Ok(msg)) = tokio::time::timeout(Duration::from_secs(10), ws.next())
            .await
            .unwrap()
        {
            if let ClientMsg::Text(txt) = msg {
                let v: serde_json::Value = serde_json::from_str(&txt).unwrap();
                if v["is_final"] == true {
                    final_msg = Some(v);
                    break;
                }
            }
        }
        let f = final_msg.expect("received encdec final without 30s overflow error");
        let transcript = f["channel"]["alternatives"][0]["transcript"]
            .as_str()
            .unwrap();
        let loud: usize = transcript.split("loud=").nth(1).unwrap().parse().unwrap();
        // Full 30 s capped window (~480k samples, ~440k+ loud) must be preserved — never compacted!
        assert!(
            loud > 400_000,
            "encdec must preserve full 30 s window without compaction, got {transcript}"
        );
    }

    /// Answers with the level of what it was given, so a test can tell what the model heard.
    struct LevelEngine;

    impl Transcriber for LevelEngine {
        fn language(&self, requested: Option<&str>) -> crate::Result<Option<String>> {
            Ok(requested.map(str::to_owned))
        }

        fn transcribe(
            &mut self,
            samples: &[f32],
            language: Option<&str>,
            _context: &str,
            _cancel: &AtomicBool,
        ) -> crate::Result<Transcript> {
            // One second from 0.5 s in: past the gain's first rise, before any padding. The head
            // is the tone's first 150 ms (it starts 300 ms in).
            let rms = |from: usize, to: usize| {
                let part = &samples[from.min(samples.len())..to.min(samples.len())];
                (part.iter().map(|x| x * x).sum::<f32>() / part.len().max(1) as f32).sqrt()
            };
            Ok(Transcript {
                text: format!(
                    "rms={:.4}:head={:.4}:n={}",
                    rms(8_000, 24_000),
                    rms(5_200, 7_600),
                    samples.len()
                ),
                language: self.language(language)?,
            })
        }
    }

    /// The final of one turn, 300 ms of silence then 2 s of a quiet tone, sent in 100 ms pieces.
    async fn quiet_turn_final(query: &str) -> serde_json::Value {
        quiet_turn_finals(query, 1).await.remove(0)
    }

    /// The finals of `turns` such turns on one connection.
    async fn quiet_turn_finals(query: &str, turns: usize) -> Vec<serde_json::Value> {
        let server = AsrServer::new("test-asr".into(), LevelEngine);
        let app = server.router(true);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        let url = format!(
            "ws://{addr}/v1/listen?encoding=linear16&sample_rate=8000&interim_results=false{query}"
        );
        let (mut ws, _) = tokio_tungstenite::connect_async(&url).await.unwrap();
        let mut finals = Vec::new();
        for turn in 1..=turns {
            ws.send(ClientMsg::Binary(pcm8k_silence(300).into()))
                .await
                .unwrap();
            for _ in 0..20 {
                ws.send(ClientMsg::Binary(pcm8k_tone(100, 655).into()))
                    .await
                    .unwrap();
            }
            ws.send(ClientMsg::Text(
                format!(r#"{{"type":"Finalize","seq":{turn}}}"#).into(),
            ))
            .await
            .unwrap();
            loop {
                let msg = tokio::time::timeout(Duration::from_secs(5), ws.next())
                    .await
                    .unwrap()
                    .unwrap()
                    .unwrap();
                if let ClientMsg::Text(txt) = msg {
                    let v: serde_json::Value = serde_json::from_str(&txt).unwrap();
                    if v["is_final"] == true {
                        assert_eq!(v["seq"], turn);
                        finals.push(v);
                        break;
                    }
                }
            }
        }
        finals
    }

    /// The level of the tone's first 150 ms, as the model heard it.
    fn heard_head(f: &serde_json::Value) -> f32 {
        let text = f["channel"]["alternatives"][0]["transcript"]
            .as_str()
            .unwrap();
        let head = text.split_once(":head=").unwrap().1;
        head.split_once(':').unwrap().0.parse().unwrap()
    }

    #[tokio::test]
    async fn listen_gain_carries_into_the_next_turn_and_moves_no_position() {
        let plain = quiet_turn_finals("", 2).await;
        let levelled = quiet_turn_finals("&normalize=agc&audio_stats=true", 2).await;
        for (p, l) in plain.iter().zip(&levelled) {
            assert_eq!((&p["start"], &p["duration"]), (&l["start"], &l["duration"]));
            assert_eq!(heard_rms(p).1, heard_rms(l).1, "same samples, turn by turn");
        }
        assert!(
            levelled[1]["start"].as_f64().unwrap() >= 2.3,
            "{}",
            levelled[1]
        );
        // The first turn's opening is still rising to the target; the second starts on it.
        let (first, second) = (heard_head(&levelled[0]), heard_head(&levelled[1]));
        assert!(first < 0.043, "{first}");
        assert!((0.045..0.055).contains(&second), "{second}");
        let gain = |f: &serde_json::Value| f["audio"]["gain_db"].as_f64().unwrap();
        assert!((gain(&levelled[0]) - gain(&levelled[1])).abs() < 0.2);
        assert_eq!(
            levelled[1]["audio"]["speech_ms"], 2000,
            "each turn is measured alone"
        );
    }

    #[tokio::test]
    async fn listen_server_ended_turns_are_levelled_and_measured_too() {
        let count = |f: &serde_json::Value| -> usize {
            let text = f["channel"]["alternatives"][0]["transcript"]
                .as_str()
                .unwrap();
            let rest = text.strip_prefix("final:").unwrap();
            rest.split_once(':').unwrap().0.parse().unwrap()
        };
        let plain = finals_without_finalize("640", 2, 0).await;
        let levelled = finals_without_finalize("640&normalize=agc&audio_stats=true", 2, 0).await;
        assert_eq!((plain.len(), levelled.len()), (2, 2));
        for (p, l) in plain.iter().zip(&levelled) {
            assert_eq!(l["from_finalize"], false);
            assert_eq!(
                count(p),
                count(l),
                "the stream is given every sample either way"
            );
            assert_eq!((&p["start"], &p["duration"]), (&l["start"], &l["duration"]));
            assert!(p.get("audio").is_none());
            assert!(l["audio"]["peak_dbfs"].is_number(), "{l}");
        }
        // The first turn opens on the tone, so nothing yet tells it from the line's noise; after
        // the pause the second is speech: a 1 kHz square at 24% of full scale, cut towards -26 dBFS.
        assert!(
            levelled[1]["audio"]["gain_db"].as_f64().unwrap() < -5.0,
            "{}",
            levelled[1]
        );
        // 900 ms of tone, plus the resampler's ringing at its edges.
        let speech_ms = levelled[1]["audio"]["speech_ms"].as_u64().unwrap();
        assert!((900..=960).contains(&speech_ms), "{speech_ms}");
        // The open turn a `CloseStream` ends carries its measurements as well.
        let closed = finals_without_finalize("false&audio_stats=true", 1, 500).await;
        assert_eq!(closed.len(), 1);
        assert!(
            closed[0]["audio"]["speech_dbfs"].is_number(),
            "{}",
            closed[0]
        );
        assert!(closed[0]["audio"]["gain_db"].is_null());
    }

    #[test]
    fn a_vad_threshold_keeps_the_packets_hysteresis() {
        let policy = crate::asr::vad::SegmentOptions {
            threshold: 0.5,
            release_offset: 0.15,
            release_floor: 0.01,
            min_speech_ms: 250,
            max_speech_s: f32::INFINITY,
            min_silence_ms: 100,
            speech_pad_ms: 30,
            min_silence_at_max_speech_ms: 98,
        };
        let close = |a: f32, b: f32| (a - b).abs() < 1e-6;
        let (open, release) = TurnRule::default().thresholds(policy);
        assert!(close(open, 0.5) && close(release, 0.35));
        let rule = |p: f32| TurnRule {
            vad_threshold: Some(p),
            ..TurnRule::default()
        };
        let (open, release) = rule(0.7).thresholds(policy);
        assert!(close(open, 0.7) && close(release, 0.55));
        let (open, release) = rule(0.1).thresholds(policy);
        assert!(close(open, 0.1) && close(release, 0.01), "the floor holds");
    }

    fn heard_rms(f: &serde_json::Value) -> (f32, usize) {
        let text = f["channel"]["alternatives"][0]["transcript"]
            .as_str()
            .unwrap();
        let (rms, rest) = text.strip_prefix("rms=").unwrap().split_once(':').unwrap();
        let n = rest.split_once(":n=").unwrap().1;
        (rms.parse().unwrap(), n.parse().unwrap())
    }

    #[tokio::test]
    async fn listen_normalize_levels_what_the_model_hears() {
        // A 1 kHz square at 2% of full scale: -34 dBFS.
        let plain = quiet_turn_final("").await;
        let (rms, samples) = heard_rms(&plain);
        assert!((0.017..0.023).contains(&rms), "{plain}");
        assert!(plain.get("audio").is_none(), "{plain}");

        let levelled = quiet_turn_final("&normalize=agc&audio_stats=true").await;
        let (rms, levelled_samples) = heard_rms(&levelled);
        // -26 dBFS is 0.050.
        assert!((0.045..0.055).contains(&rms), "{levelled}");
        assert_eq!(levelled_samples, samples, "the model hears every sample");
        let audio = &levelled["audio"];
        assert!(
            (7.0..10.0).contains(&audio["gain_db"].as_f64().unwrap()),
            "{audio}"
        );
        assert!(
            (-35.0..-33.0).contains(&audio["speech_dbfs"].as_f64().unwrap()),
            "{audio}"
        );
        assert_eq!(audio["speech_ms"], 2000);
        assert_eq!(audio["clipped_pct"], 0.0);

        let measured = quiet_turn_final("&normalize=off&audio_stats=true").await;
        assert_eq!(
            heard_rms(&measured),
            heard_rms(&plain),
            "measuring changes nothing"
        );
        assert!(measured["audio"]["gain_db"].is_null(), "{measured}");
    }

    #[test]
    fn listen_audio_parameters_parse_or_refuse() {
        let agc = AgcParams::default();
        assert_eq!(normalize(None, None, agc), Ok(None));
        assert_eq!(normalize(None, Some(agc), agc), Ok(Some(agc)));
        assert_eq!(normalize(Some("AGC"), None, agc), Ok(Some(agc)));
        assert_eq!(normalize(Some("off"), Some(agc), agc), Ok(None));
        assert!(normalize(Some("loud"), None, agc).is_err());
        assert_eq!(vad_threshold(None, Some(0.4)), Ok(Some(0.4)));
        assert_eq!(vad_threshold(Some("0.6"), Some(0.4)), Ok(Some(0.6)));
        assert!(vad_threshold(Some("1.5"), None).is_err());
        assert!(flag(Some("true"), false) && !flag(Some("0"), true) && flag(None, true));
    }

    fn tone16k(ms: usize, amp: f32) -> Vec<f32> {
        (0..16 * ms)
            .map(|i| if (i / 8) % 2 == 0 { amp } else { -amp })
            .collect()
    }

    #[test]
    fn a_silent_share_ends_a_turn_that_noise_in_the_pause_holds_open() {
        // 400 ms of speech, then a pause with a 40 ms burst every 240 ms.
        let run = |silent_pct: u32| {
            let mut tracker = SilenceTracker::new(
                None,
                TurnRule {
                    silent_pct,
                    ..TurnRule::default()
                },
            );
            tracker.push(&tone16k(400, 0.25));
            for step in 0..8 {
                tracker.push(&vec![0.0; 16 * 200]);
                if tracker.turn_ended(640) {
                    return Some(400 + step * 240 + 200);
                }
                tracker.push(&tone16k(40, 0.25));
            }
            None
        };
        assert_eq!(run(100), None, "unbroken silence never reaches 640 ms");
        let ended = run(80).expect("80% of the window silent ends the turn");
        assert!((1_040..=1_360).contains(&ended), "{ended}");

        // Unbroken silence ends both the same way, and never before the window has passed.
        for pct in [80, 100] {
            let mut tracker = SilenceTracker::new(
                None,
                TurnRule {
                    silent_pct: pct,
                    ..TurnRule::default()
                },
            );
            tracker.push(&tone16k(1_000, 0.25));
            tracker.push(&vec![0.0; 16 * 400]);
            assert!(!tracker.turn_ended(640), "{pct}");
            tracker.push(&vec![0.0; 16 * 300]);
            assert!(tracker.turn_ended(640), "{pct}");
            tracker.reset_turn();
            assert!(!tracker.turn_ended(640), "{pct}");
        }
    }

    #[test]
    fn min_speech_gates_the_servers_turn_end() {
        let mut tracker = SilenceTracker::new(
            None,
            TurnRule {
                min_speech_ms: 300,
                ..TurnRule::default()
            },
        );
        tracker.push(&tone16k(200, 0.25));
        tracker.push(&vec![0.0; 16 * 800]);
        assert!(
            !tracker.turn_ended(640),
            "200 ms of speech is under the 300 ms minimum"
        );
        let mut tracker = SilenceTracker::new(None, TurnRule::default());
        tracker.push(&tone16k(200, 0.25));
        tracker.push(&vec![0.0; 16 * 800]);
        assert!(tracker.turn_ended(640));
    }
}
