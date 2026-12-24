//! Unified runtime configuration for the plow serving engine.
//!
//! Every field has a clap `env` attribute so existing shell scripts / systemd envfiles
//! continue to work. CLI args take precedence over env.
//!
//! # Hot-path access
//!
//! After CLI parse, call [`RuntimeConfig::init`] to store the config globally. All
//! modules then read it through [`RuntimeConfig::get`] — a single atomic load,
//! identical cost to the old `env_flag!` macro.
//!
//! Read with `get()`, not [`RuntimeConfig::global`]: `global()` panics when the
//! config was never installed, which is the normal state for every library
//! embedder (GPU tests, examples, benches — none of them run `main()`'s CLI
//! parse). `get()` falls back to an env-only parse there, so the `PLOW_*`
//! contract holds identically whoever is driving the engine.

use clap::Args;
use std::sync::OnceLock;

/// A secret: `Debug` never prints it, since the parsed config is logged at startup.
#[derive(Clone, PartialEq, Eq)]
pub struct ApiKey(pub String);

impl std::str::FromStr for ApiKey {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        let key = s.trim();
        if key.is_empty() {
            return Err("an API key must not be empty".into());
        }
        Ok(ApiKey(key.to_owned()))
    }
}

impl std::fmt::Debug for ApiKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("ApiKey(<redacted>)")
    }
}

/// `--asr-packet NAME=PATH.pkt[,tokenizer=PATH|,checkpoint=PATH][,backend=NAME]`: a packet ASR
/// model (Nemotron RNNT, or a Qwen audio-LM packet) served by `plowrt serve` on its own cohort
/// engine. `checkpoint=` (alias `tokenizer=`) names the HF directory an audio-LM packet reads its
/// tokenizer and chat template from; an RNNT packet carries its vocabulary and ignores it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AsrPacket {
    pub name: String,
    pub packet: std::path::PathBuf,
    /// The tokenizer (a GGUF for Nemotron) or HF checkpoint dir; default `<packet dir>/checkpoint`.
    pub tokenizer: std::path::PathBuf,
    pub backend: String,
}

#[cfg(test)]
#[test]
fn asr_packet_specs_parse() {
    let p: AsrPacket = "nemo=/m/nemo.pkt,tokenizer=/m/t.gguf".parse().unwrap();
    assert_eq!(
        (
            p.name.as_str(),
            p.packet.to_str(),
            p.tokenizer.to_str(),
            p.backend.as_str()
        ),
        ("nemo", Some("/m/nemo.pkt"), Some("/m/t.gguf"), "cuda")
    );
    let p: AsrPacket = "q=/a/model.pkt,backend=cpu".parse().unwrap();
    assert_eq!(
        (p.tokenizer.to_str(), p.backend.as_str()),
        (Some("/a/checkpoint"), "cpu")
    );
    let p: AsrPacket = "q=/a/model.pkt,checkpoint=/hf/qwen3-asr".parse().unwrap();
    assert_eq!(p.tokenizer.to_str(), Some("/hf/qwen3-asr"));
    for bad in [
        "",
        "nemo",
        "=/x.pkt",
        "n=",
        "n=/x.pkt,tok=/y",
        "n=/x.pkt,tokenizer=",
        "n=/x.pkt,checkpoint=",
        "n=/x.pkt,tokenizer=/a,checkpoint=/b",
    ] {
        assert!(bad.parse::<AsrPacket>().is_err(), "{bad}");
    }
}

impl std::str::FromStr for AsrPacket {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        let usage = || {
            format!("--asr-packet {s:?}: expected NAME=PATH.pkt[,tokenizer=PATH|,checkpoint=PATH][,backend=NAME]")
        };
        let mut fields = s.trim().split(',');
        let (name, packet) = fields
            .next()
            .and_then(|f| f.split_once('='))
            .ok_or_else(usage)?;
        if name.is_empty() || packet.is_empty() {
            return Err(usage());
        }
        let packet = std::path::PathBuf::from(packet);
        let mut tokenizer = packet
            .parent()
            .unwrap_or(std::path::Path::new("."))
            .join("checkpoint");
        let mut named = false;
        let mut backend = "cuda".to_owned();
        for field in fields {
            match field.split_once('=') {
                Some(("tokenizer" | "checkpoint", path)) if !path.is_empty() && !named => {
                    tokenizer = path.into();
                    named = true;
                }
                Some(("backend", name)) if !name.is_empty() => backend = name.to_owned(),
                _ => return Err(usage()),
            }
        }
        Ok(AsrPacket {
            name: name.to_owned(),
            packet,
            tokenizer,
            backend,
        })
    }
}

/// Runtime configuration for the plow serving engine.
///
/// Stored in a global `OnceLock` after CLI parse for hot-path access (single
/// atomic load). Replaces the scattered `env_flag!` / `env_usize!` macros.
#[derive(Args, Debug, Clone)]
#[command(next_help_heading = "Runtime knobs")]
pub struct RuntimeConfig {
    // ──────────────────────────────────────────────────────────────────────────
    // Shared (both NVIDIA + AMD backends)
    // ──────────────────────────────────────────────────────────────────────────
    /// Checkpoint directory for weight binding. Overrides <assets>/checkpoint.
    ///
    /// Explicit `id` for the reason spelled out on `hsaco` below: the long was
    /// already `--rt-checkpoint`, but the clap id defaulted to the FIELD name and
    /// collided with `amd-bench --checkpoint`.
    #[arg(
        id = "rt_checkpoint",
        long = "rt-checkpoint",
        env = "PLOW_CHECKPOINT",
        global = true
    )]
    pub checkpoint: Option<String>,

    /// Root of the local asset store (`blobs/`, `refs/`, `bundles/`).
    /// Defaults to `$HOME/.plow`.
    #[arg(long = "plow-home", env = "PLOW_HOME", global = true)]
    pub plow_home: Option<String>,

    /// Asset registry a bare model reference resolves against. A `file://` URL
    /// or an absolute path selects a local mirror and needs no HTTP client.
    #[arg(
        long = "registry",
        env = "PLOW_REGISTRY",
        default_value = crate::dist::reference::DEFAULT_REGISTRY,
        global = true
    )]
    pub registry: String,

    /// Checkpoint prefetch depth in tensors.
    #[arg(
        long = "rt-prefetch",
        env = "PLOW_PREFETCH",
        default_value_t = 256,
        global = true
    )]
    pub prefetch: usize,

    /// Prefetch threads per rank. 0 disables prefetch.
    #[arg(
        long = "rt-prefetch-threads",
        env = "PLOW_PREFETCH_THREADS",
        default_value_t = 16,
        global = true
    )]
    pub prefetch_threads: usize,

    /// Single-allocation weight slab (both backends). --no-weight-slab to disable.
    #[arg(long = "rt-weight-slab", env = "PLOW_WEIGHT_SLAB", default_value_t = true, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub weight_slab: bool,

    /// Pack prefill and decode into a shared GPU launch when supported.
    #[arg(long = "fusion", env = "PLOW_FUSION", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub fusion: bool,

    /// Prefix reuse on compatible AMD and NVIDIA assets.
    #[arg(long = "prefix-cache", env = "PLOW_PREFIX_CACHE", default_value_t = true, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub prefix_cache: bool,

    /// Frames of right context a speech stream's FIRST audio waits for (later windows keep the
    /// codec's own lookahead): Veena needs one frame fewer before it speaks. Capped by the codec's.
    #[arg(
        long = "tts-first-lookahead",
        env = "PLOW_TTS_FIRST_LOOKAHEAD",
        default_value_t = 1,
        global = true
    )]
    pub tts_first_lookahead: usize,

    /// New frames a speech stream's FIRST stateful codec step waits for (stateful `codec.pkt`
    /// only); each later step waits for as many new frames as were already emitted, up to
    /// `stream.step_frames`. Unset: the packet's `stream.first_frames`, else 1.
    #[arg(
        long = "tts-stream-first-frames",
        env = "PLOW_TTS_STREAM_FIRST_FRAMES",
        global = true
    )]
    pub tts_stream_first_frames: Option<usize>,

    /// Most new frames one stateful codec step decodes (capped by the packet's
    /// `stream.step_frames`): batched steps pay their launch's longest step, so equal short steps
    /// pad less than a ramp to the packet's cap. Unset: the packet's cap.
    #[arg(
        long = "tts-stream-step-frames",
        env = "PLOW_TTS_STREAM_STEP_FRAMES",
        global = true
    )]
    pub tts_stream_step_frames: Option<usize>,

    /// Strip markup and insert runtime pauses on speech packets without a tag map. Unset: legacy text path.
    #[arg(long = "tts-tags-default", env = "PLOW_TTS_TAGS_DEFAULT", value_parser = ["strip"], global = true)]
    pub tts_tags_default: Option<String>,

    /// A later stateful codec step of a stream waits up to this long before its playback
    /// would reach the end of the audio already sent, so steps of several streams share one
    /// launch (0: every step launches at once).
    #[arg(
        long = "tts-codec-hold-ms",
        env = "PLOW_TTS_CODEC_HOLD_MS",
        default_value_t = 0,
        global = true
    )]
    pub tts_codec_hold_ms: usize,

    /// Bound on one stateful codec launch, µs: a stream-step launch whose measured time exceeds
    /// it runs the measured capacity under it that decodes the most frames per second, the rest
    /// as later pieces, so a first audio waits at most about this long (0: unbounded).
    #[arg(
        long = "tts-codec-launch-us",
        env = "PLOW_TTS_CODEC_LAUNCH_US",
        default_value_t = 0,
        global = true
    )]
    pub tts_codec_launch_us: usize,

    /// Deadline scheduling of the codec stage: launch order by (band, slack) to each job's first
    /// audio target (`stream.first_audio_target_ms`) or playback due, and the stream-step launch
    /// in front of a waiting first audio bounded by that job's slack (OPT_IN, screened).
    #[arg(long = "tts-codec-sched", env = "PLOW_TTS_CODEC_SCHED", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub tts_codec_sched: bool,

    /// Windowed codec streams ramp their chunk after the first audio (1, 2, .. the packet's chunk);
    /// unset: the codec packet's `stream.chunk_ramp`.
    #[arg(long = "tts-chunk-ramp", env = "PLOW_TTS_CHUNK_RAMP", value_parser = clap::builder::BoolishValueParser::new(), global = true)]
    pub tts_chunk_ramp: Option<bool>,

    /// Stateful codec steps launch planned: a decode tick's burst of steps is gathered into one
    /// launch, and a launch of mixed step lengths splits where padding costs more than a second
    /// launch, by measured cost (`false`: launch on the first job, pad to the longest; rollback).
    #[arg(long = "tts-codec-plan", env = "PLOW_TTS_CODEC_PLAN", default_value_t = true, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub tts_codec_plan: bool,

    /// Stateful codec streams step early when the audio ahead of playback is under two frame
    /// periods, instead of waiting for as many new frames as were already emitted (`false`: the
    /// doubling steps only; A/B).
    #[arg(long = "tts-stream-deadline", env = "PLOW_TTS_STREAM_DEADLINE", default_value_t = true, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub tts_stream_deadline: bool,

    /// Depth-stage packets may take the packed prefill pass (`false`: every depth prompt prefills
    /// serially; A/B and operational escape hatch).
    #[arg(long = "tts-depth-pack", env = "PLOW_TTS_DEPTH_PACK", default_value_t = true, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub tts_depth_pack: bool,

    /// Staged depth programs: `auto` plans each frame's launches over the row capacities the
    /// packet declares, by measured launch cost; `cover` runs the single smallest program covering
    /// the highest live row; a capacity list (`16,4`) plans over those capacities only (debugging).
    #[arg(
        long = "tts-depth-plan",
        env = "PLOW_TTS_DEPTH_PLAN",
        default_value = "auto",
        global = true
    )]
    pub tts_depth_plan: String,

    /// Keep a packet's controlled sampler and state on the GPU between depth frames.
    #[arg(long = "tts-device-control", env = "PLOW_TTS_DEVICE_CONTROL", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub tts_device_control: bool,

    /// Apply a speech packet's declared leading-silence trim to streamed replies
    /// (`stream.onset_trim_*`); `false` streams every sample (first-byte latency runs).
    #[arg(long = "tts-onset-trim", env = "PLOW_TTS_ONSET_TRIM", default_value_t = true, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub tts_onset_trim: bool,

    /// Real-time admission of codec-LM speech (`tts::realtime`): a request starts only while the
    /// decode step projected at one more request keeps every playing stream ahead of playback.
    #[arg(long = "tts-realtime", env = "PLOW_TTS_REALTIME", default_value_t = true, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub tts_realtime: bool,

    /// Longest a speech request waits for real-time admission before 429 + `Retry-After`.
    #[arg(
        long = "tts-admit-wait-ms",
        env = "PLOW_TTS_ADMIT_WAIT_MS",
        default_value_t = 6000,
        global = true
    )]
    pub tts_admit_wait_ms: u64,

    /// Voices a speech model serves, narrowing the model's own list: any other voice is refused
    /// and the model card advertises only these. A deployment's choice; comma-separated. A model
    /// sharing no voice with the list keeps its own, so one list names the voices of one model
    /// among several. Unset = every voice the model has.
    #[arg(
        long = "tts-voice",
        env = "PLOW_TTS_VOICES",
        value_delimiter = ',',
        global = true
    )]
    pub tts_voices: Vec<String>,

    /// Share of a streaming ASR session's time its partial transcripts may keep the model busy:
    /// after a partial that took `t`, the session's appends answer the previous partial's text
    /// until `t * (1 / duty - 1)` has passed. Idle, partials take far less than the 1 s append
    /// cadence and all run; loaded, they stop crowding out finals. 1 = every append transcribes.
    #[arg(
        long = "asr-partial-duty",
        env = "PLOW_ASR_PARTIAL_DUTY",
        hide = true,
        default_value_t = 0.5,
        global = true
    )]
    pub asr_partial_duty: f64,

    /// Total deadline (ms) for one transcription, from its admission to its answer: past it the
    /// work is cancelled and the client gets 504 (HTTP) or a terminal error (WebSocket). 0 = none.
    #[arg(
        long = "asr-request-timeout-ms",
        env = "PLOW_ASR_REQUEST_TIMEOUT_MS",
        default_value_t = 120_000,
        global = true
    )]
    pub asr_request_timeout_ms: u64,

    /// Packed audio-encoder hold (ms): while `PLOW_ASR_ENCODE_HOLD_INFLIGHT` requests are in flight
    /// and the queued audio is short of a full launch, the encoder waits up to this long from its
    /// oldest queued request for more, trading that wait for fewer per-launch fixed costs. 0 =
    /// launch whatever is queued. 50 (Qwen3-ASR 1.7B, H100, open loop): holds 150 req/s at 99%
    /// under 1 s where 0 holds 100, saturation 985 -> 1277 audio s/s, c1 and c16 unchanged.
    #[arg(
        long = "asr-encode-hold-ms",
        env = "PLOW_ASR_ENCODE_HOLD_MS",
        default_value_t = 50,
        global = true
    )]
    pub asr_encode_hold_ms: u64,

    /// Requests in flight (admitted, unanswered) at which `PLOW_ASR_ENCODE_HOLD_MS` applies: below
    /// it the GPU has room, and a held request only waits.
    #[arg(
        long = "asr-encode-hold-inflight",
        env = "PLOW_ASR_ENCODE_HOLD_INFLIGHT",
        hide = true,
        default_value_t = 32,
        global = true
    )]
    pub asr_encode_hold_inflight: usize,

    /// Upper bound (tokens) on an audio-LM request's context (`prompt`). The context is otherwise
    /// sized per request to what the window leaves after the template, the audio and the output
    /// reserve, trimmed from its oldest words. 0 = no bound beyond the window.
    #[arg(
        long = "asr-context-max-tokens",
        env = "PLOW_ASR_CONTEXT_MAX_TOKENS",
        default_value_t = 0,
        global = true
    )]
    pub asr_context_max_tokens: usize,

    /// A `vad.frame.v1` VAD packet (`plowc --emit devblob`), run on the CPU: it serves
    /// `/v1/audio/vad`, answers uploads without speech with an empty transcript before any model
    /// runs, and ends streaming turns in place of the energy endpointer. Unset = none of these.
    #[arg(long = "asr-vad-packet", env = "PLOW_ASR_VAD_PACKET", global = true)]
    pub asr_vad_packet: Option<std::path::PathBuf>,

    /// `/v1/listen`: trailing silence (ms) after which the server ends a turn whose client has not
    /// sent `Finalize`; a connection's `endpointing=<ms>|false` overrides it. 0 = only the client
    /// ends turns.
    #[arg(
        long = "asr-listen-endpointing-ms",
        env = "PLOW_ASR_LISTEN_ENDPOINTING_MS",
        default_value_t = 0,
        global = true
    )]
    pub asr_listen_endpointing_ms: u64,

    /// `/v1/listen`: share (percent) of the frames in the endpointing window that must be silent
    /// for the server to end a turn. 100 = that much unbroken silence; 80 with a 640 ms window ends
    /// a turn about half a second after speech even when a click or a breath falls in the pause.
    #[arg(
        long = "asr-listen-endpointing-silent-pct",
        env = "PLOW_ASR_LISTEN_ENDPOINTING_SILENT_PCT",
        default_value_t = 100,
        value_parser = clap::value_parser!(u64).range(50..=100),
        global = true
    )]
    pub asr_listen_endpointing_silent_pct: u64,

    /// `/v1/listen`: least speech (ms) a turn needs before the server may end it on silence.
    #[arg(
        long = "asr-listen-min-speech-ms",
        env = "PLOW_ASR_LISTEN_MIN_SPEECH_MS",
        default_value_t = 120,
        value_parser = clap::value_parser!(u64).range(32..=1000),
        global = true
    )]
    pub asr_listen_min_speech_ms: u64,

    /// `/v1/listen`: speech probability (0.05..=0.95) at which the VAD packet opens speech, in
    /// place of the packet's own; a connection's `vad_threshold=` overrides it.
    #[arg(long = "asr-listen-vad-threshold", env = "PLOW_ASR_LISTEN_VAD_THRESHOLD", value_parser = |s: &str| ranged(s, 0.05, 0.95), global = true)]
    pub asr_listen_vad_threshold: Option<f64>,

    /// `/v1/listen`: level each call's volume before the model hears it (automatic gain control
    /// with a peak limiter; turn detection keeps the audio as it arrived). A connection's
    /// `normalize=agc|off` overrides it.
    #[arg(long = "asr-listen-input-gain", env = "PLOW_ASR_LISTEN_INPUT_GAIN", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub asr_listen_input_gain: bool,

    /// Gain control: the speech level (dBFS, -40..=-6) the model should hear.
    #[arg(long = "asr-listen-gain-target-dbfs", env = "PLOW_ASR_LISTEN_GAIN_TARGET_DBFS", default_value_t = -26.0, allow_hyphen_values = true, value_parser = |s: &str| ranged(s, -40.0, -6.0), global = true)]
    pub asr_listen_gain_target_dbfs: f64,

    /// Gain control: most boost (dB, 0..=40).
    #[arg(long = "asr-listen-gain-max-db", env = "PLOW_ASR_LISTEN_GAIN_MAX_DB", default_value_t = 20.0, value_parser = |s: &str| ranged(s, 0.0, 40.0), global = true)]
    pub asr_listen_gain_max_db: f64,

    /// Gain control: most cut (dB, -40..=0).
    #[arg(long = "asr-listen-gain-min-db", env = "PLOW_ASR_LISTEN_GAIN_MIN_DB", default_value_t = -10.0, allow_hyphen_values = true, value_parser = |s: &str| ranged(s, -40.0, 0.0), global = true)]
    pub asr_listen_gain_min_db: f64,

    /// Gain control: the boost never lifts the line's noise floor above this level (dBFS,
    /// -80..=-20), so a noisy line gets less gain than a quiet one. Unset = no such bound.
    #[arg(long = "asr-listen-gain-noise-ceiling-dbfs", env = "PLOW_ASR_LISTEN_GAIN_NOISE_CEILING_DBFS", allow_hyphen_values = true, value_parser = |s: &str| ranged(s, -80.0, -20.0), global = true)]
    pub asr_listen_gain_noise_ceiling_dbfs: Option<f64>,

    /// `/v1/listen`: corner (Hz, 20..=400) of a high-pass on the model's audio that removes DC and
    /// rumble. 0 = off.
    #[arg(long = "asr-listen-highpass-hz", env = "PLOW_ASR_LISTEN_HIGHPASS_HZ", default_value_t = 0.0, value_parser = |s: &str| if s.trim().parse() == Ok(0.0) { Ok(0.0) } else { ranged(s, 20.0, 400.0) }, global = true)]
    pub asr_listen_highpass_hz: f64,

    /// `/v1/listen`: finals carry the turn's signal measurements (`audio`: speech and noise level,
    /// peak, clipping, gain), and each turn's are logged. Numbers only. A connection's
    /// `audio_stats=true|false` overrides the reply part.
    #[arg(long = "asr-listen-audio-stats", env = "PLOW_ASR_LISTEN_AUDIO_STATS", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub asr_listen_audio_stats: bool,

    /// WebSocket finals from the session's batched encoder stream (packets with one): the stream
    /// runs as audio arrives and its final decodes the offline transcription's rows. Off: each
    /// final transcribes the whole recording again.
    #[arg(long = "asr-stream-finals", env = "PLOW_ASR_STREAM_FINALS", default_value_t = true, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub asr_stream_finals: bool,

    /// Write spoken digit runs in transcripts as numerals (`asr::numerals`): "nine one eight seven
    /// three four one five three eight" becomes "918-734-1538".
    #[arg(long = "asr-numerals", env = "PLOW_ASR_NUMERALS", default_value_t = true, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub asr_numerals: bool,

    /// Languages (as the model's packet names them, its `languages` string) a transcript may be
    /// detected in when the request names none: a final transcript detected in another is
    /// transcribed again in the first of these. A deployment's choice; comma-separated; unset = any.
    #[arg(
        long = "asr-auto-languages",
        env = "PLOW_ASR_AUTO_LANGUAGES",
        value_delimiter = ',',
        global = true
    )]
    pub asr_auto_languages: Vec<String>,

    /// API keys a request must present as `Authorization: Bearer <key>` or `x-api-key: <key>`.
    /// Repeatable; the environment form is comma-separated. `/health` and `/healthz` stay open.
    /// Unset = no authentication.
    #[arg(
        long = "api-key",
        env = "PLOW_API_KEYS",
        value_delimiter = ',',
        hide_env_values = true,
        global = true
    )]
    pub api_keys: Vec<ApiKey>,

    /// Packet ASR models `plowrt serve` hosts beside its registry, each on its own cohort engine
    /// and loaded before the VRAM planner sizes the rest: `NAME=PATH.pkt[,tokenizer=PATH]
    /// [,backend=NAME]`. Repeatable; the environment form is `;`-separated.
    #[arg(
        long = "asr-packet",
        env = "PLOW_ASR_PACKETS",
        value_delimiter = ';',
        global = true
    )]
    pub asr_packets: Vec<AsrPacket>,

    /// Hosted models to start in hot standby: weights stay resident in VRAM for 0 ms switchover,
    /// while inference requests return 503 `model_standby` until activated via the control plane
    /// (`POST /v1/models/activate`). Repeatable; comma-separated in `PLOW_STANDBY_MODELS`.
    #[arg(
        long = "standby-model",
        env = "PLOW_STANDBY_MODELS",
        value_delimiter = ',',
        global = true
    )]
    pub standby_models: Vec<String>,

    /// Under `--co-sched deadline`, most streams one vocoder render launch takes (0 = the packet's
    /// largest capacity). A launch is one cooperative grid that holds the device to its end (1.4 s
    /// at 64 streams, 0.45 s at 16), so this bounds how long ASR finals and prompts wait behind
    /// speech.
    #[arg(
        long = "tts-turn-batch",
        env = "PLOW_TTS_TURN_BATCH",
        hide = true,
        default_value_t = 16,
        global = true
    )]
    pub tts_turn_batch: usize,

    /// Under `--co-sched deadline`, a vocoder render yields the device between CFM steps to a
    /// waiter whose slack is more than this many ms below the render's own.
    #[arg(
        long = "render-yield-margin-ms",
        env = "PLOW_RENDER_YIELD_MARGIN_MS",
        hide = true,
        default_value_t = 5,
        global = true
    )]
    pub render_yield_margin_ms: u64,

    /// Overload control (`serve::overload`): degrade, then shed new sessions with 429, on
    /// sustained deadline misses. Unset = on under `--co-sched deadline` only.
    #[arg(long = "overload", env = "PLOW_OVERLOAD", value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", hide = true, global = true)]
    pub overload: Option<bool>,

    /// Overload control's sliding window of deadline outcomes, ms.
    #[arg(
        long = "overload-window-ms",
        env = "PLOW_OVERLOAD_WINDOW_MS",
        hide = true,
        default_value_t = 5000,
        global = true
    )]
    pub overload_window_ms: u64,

    /// Missed-deadline fractions entering overload levels 1, 2 and 3 (comma-separated); a level
    /// is left below half its entry fraction.
    #[arg(
        long = "overload-miss",
        env = "PLOW_OVERLOAD_MISS",
        hide = true,
        default_value = "0.05,0.1,0.2",
        global = true
    )]
    pub overload_miss: String,

    /// Streams of a guided speech model render windows (new tokens + left context) on the
    /// vocoder packet's cached-prompt capacities when it has them; off: every chunk re-renders
    /// the stream's whole prefix with the prompt.
    #[arg(long = "tts-stream-windows", env = "PLOW_TTS_STREAM_WINDOWS", default_value_t = true, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub tts_stream_windows: bool,

    /// Most images one multimodal request may carry (more answers 400).
    #[arg(
        long = "mm-max-images",
        env = "PLOW_MM_MAX_IMAGES",
        default_value_t = 8,
        global = true
    )]
    pub mm_max_images: usize,

    /// Most audio clips one multimodal request may carry (more answers 400).
    #[arg(
        long = "mm-max-audio",
        env = "PLOW_MM_MAX_AUDIO",
        default_value_t = 4,
        global = true
    )]
    pub mm_max_audio: usize,

    /// Largest decoded image accepted, in pixels (larger answers 400 before resizing).
    #[arg(
        long = "mm-max-image-pixels",
        env = "PLOW_MM_MAX_IMAGE_PIXELS",
        default_value_t = 40_000_000,
        global = true
    )]
    pub mm_max_image_pixels: u64,

    /// Longest audio clip accepted, in seconds (also capped by the model's processor).
    #[arg(
        long = "mm-max-audio-seconds",
        env = "PLOW_MM_MAX_AUDIO_SECONDS",
        default_value_t = 30,
        global = true
    )]
    pub mm_max_audio_seconds: u64,

    /// How long a finished `X-Session-Id` request's KV (and an ASR session's audio and encoder
    /// windows) stays retained for the session's next request, in ms. 0 disables retention.
    #[arg(
        long = "session-ttl-ms",
        env = "PLOW_SESSION_TTL_MS",
        default_value_t = 60_000,
        global = true
    )]
    pub session_ttl_ms: u64,

    /// Retained session sequences per model; 0 = bounded by the slots (a live request that needs a
    /// slot always evicts the least recently used one).
    #[arg(
        long = "session-max",
        env = "PLOW_SESSION_MAX",
        default_value_t = 0,
        global = true
    )]
    pub session_max: usize,

    /// Slots a live request may be seated past because retained sessions hold the ones below:
    /// decode launches cover every slot up to the highest live one, so by default (0) retention
    /// never widens the launch the live requests already run; a request seated higher evicts the
    /// least recently used retained slot below it.
    #[arg(
        long = "session-slack",
        env = "PLOW_SESSION_SLACK",
        default_value_t = 0,
        global = true
    )]
    pub session_slack: usize,

    /// Voice turn budget, ms: end of user speech to first agent audio, when the client sends no
    /// `X-Turn-Budget-Ms` (`serve::turns`).
    #[arg(
        long = "turn-budget-ms",
        env = "PLOW_TURN_BUDGET_MS",
        default_value_t = 1500,
        global = true
    )]
    pub turn_budget_ms: u64,

    /// Stage targets, ms, for `Server-Timing` slack and `plowrt_deadline_slack_seconds`: ASR final
    /// transcript, LLM first token, TTS first audio, each from its own request's arrival.
    #[arg(
        long = "turn-asr-final-ms",
        env = "PLOW_TURN_ASR_FINAL_MS",
        default_value_t = 500,
        global = true
    )]
    pub turn_asr_final_ms: u64,
    #[arg(
        long = "turn-llm-ttft-ms",
        env = "PLOW_TURN_LLM_TTFT_MS",
        default_value_t = 800,
        global = true
    )]
    pub turn_llm_ttft_ms: u64,
    #[arg(
        long = "turn-tts-ttfa-ms",
        env = "PLOW_TURN_TTS_TTFA_MS",
        default_value_t = 800,
        global = true
    )]
    pub turn_tts_ttfa_ms: u64,

    /// Tokenize prompts without computing offsets (same ids).
    #[arg(long = "encode-fast", env = "PLOW_ENCODE_FAST", default_value_t = true, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub encode_fast: bool,

    /// Tokenize long prompts in pieces on a pool of this many threads, for tokenizers whose
    /// pre-tokenizer makes the pieces' ids identical to a whole-text encode; others stay serial.
    /// Unset: 16 for a metaspace one-word BPE (Gemma-class), serial otherwise; `0` = serial.
    #[arg(long = "encode-threads", env = "PLOW_ENCODE_THREADS", global = true)]
    pub encode_threads: Option<u32>,

    /// Smallest piece a split encode hands a thread, in bytes (unset: 512 for a metaspace one-word
    /// BPE, 4096 otherwise). This, not the
    /// thread count, is what caps the parallelism of a given prompt: the split encode takes
    /// `min(len / this, threads)` pieces, so an 8192-token prompt (~32 KB) uses at most 8 threads
    /// at the default no matter how large the pool is.
    #[arg(
        long = "encode-split-min",
        env = "PLOW_ENCODE_SPLIT_MIN",
        global = true
    )]
    pub encode_split_min: Option<u32>,

    /// Explicit soft cap on prefix blocks and boundary snapshots in MiB.
    /// Unset or 0 = dynamic headroom budgeting (OOM-driven pressure eviction only).
    #[arg(long = "vmm-cache-mib", env = "PLOW_VMM_CACHE_MIB", global = true)]
    pub vmm_cache_mib: Option<u32>,

    /// Keep every cached prefix (whole shared blocks and private boundary snapshots alike)
    /// until free device memory would drop below this many MiB, instead of trimming as soon
    /// as `--vmm-cache-mib` bytes of cache are held. Unset (the default) derives 4% of the
    /// device; `=0` is the rollback to the static byte budget as the only trim trigger.
    /// Needs the backend to report free device memory cheaply (`VmmOps::free_bytes`); a
    /// backend that cannot degrades to the static budget unchanged.
    #[arg(
        long = "vmm-cache-min-free-mib",
        env = "PLOW_VMM_CACHE_MIN_FREE_MIB",
        global = true
    )]
    pub vmm_cache_min_free_mib: Option<u32>,

    /// Share content below the shared-prefix cache's physical block floor (the 2 MiB VMM
    /// granule — unshrinkable, measured: `hsa_vmm.rs`'s sub-granule probe) at this many rows
    /// per chunk instead of leaving it an unshareable, per-request private copy. Unset (the
    /// default) leaves the floor as today's ceiling for any sharing at all. Must divide the
    /// coarsest cache group's own block size evenly for every group in one `SharedPrefix` to
    /// agree on the same matched row count (`AmdSharedPrefix::new` picks one shared value
    /// for every group, never a group's own finer native granularity).
    #[arg(
        long = "amd-prefix-fine-rows",
        env = "PLOW_AMD_PREFIX_FINE_ROWS",
        global = true
    )]
    pub amd_prefix_fine_rows: Option<u32>,

    /// VMM sharing block size (MiB) for the prefix pools on either vendor. 2 MiB ≈ 4096 tokens
    /// at hd256 bf16; raise (e.g. 64) for 128k-dedup work.
    #[arg(
        long = "vmm-block-mib",
        env = "PLOW_VMM_BLOCK_MIB",
        default_value_t = 2,
        global = true
    )]
    pub vmm_block_mib: u32,

    /// VMM lazy-commit weight slab. Unset = the vendor default: on for CUDA (the slab reserves
    /// VA in µs and commits pages overlapped with the upload — measured), off for AMD (the flat
    /// slab already saved 7–8.5 s/rank there; the residual win is unmeasured). `=0`/`=1`
    /// overrides on either vendor.
    #[arg(long = "weight-vmm", env = "PLOW_WEIGHT_VMM", value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub weight_vmm: Option<bool>,

    /// Serving objective: `latency`, `throughput`, or `auto` (per tick, from live decode width
    /// and queue depth). Every scheduling mechanism is derived from it (`serve::policy`).
    #[arg(
        long = "objective",
        env = "PLOW_OBJECTIVE",
        default_value = "auto",
        global = true
    )]
    pub objective: crate::serve::policy::Objective,

    /// Expert: prefill rows admitted per tick while requests decode. Unset or 0 = the widest
    /// compiled prefill launch.
    #[arg(
        long = "pf-interleave",
        env = "PLOW_PF_INTERLEAVE",
        hide = true,
        global = true
    )]
    pub pf_interleave: Option<u32>,

    /// Expert: per-request prefill chunk-row cap; AMD also rotates isolated admission across
    /// slots under it. 0 = off.
    #[arg(
        long = "pf-chunk",
        env = "PLOW_PF_CHUNK",
        default_value_t = 0,
        hide = true,
        global = true
    )]
    pub pf_chunk: u32,

    /// ITL budget for a prefill launch that carries live decode rows (ms; 0 = off). With decode
    /// rows riding, the launch takes the widest prefill rung whose measured launch time fits the
    /// budget; without decode rows the launch width is unchanged. Learned per engine
    /// (`sched::ride::RideCost`), so it is model- and GPU-agnostic.
    #[arg(
        long = "pf-itl-budget-ms",
        env = "PLOW_PF_ITL_BUDGET_MS",
        default_value_t = 0,
        hide = true,
        global = true
    )]
    pub pf_itl_budget_ms: u32,

    /// Force enforcement of ITL budget even when there is prefill backlog (`itl_owed_rows > budget_max`).
    /// When disabled (default), ITL budget yields to prefill throughput when backlog exceeds a full launch.
    /// When enabled, prefill rungs stay clamped to the budget under backlog: on the G26 FP8 production replay
    /// (6.5 req/s) budget 12 ms + force took TTFT p50 44 ms -> 12.7 s as the prefill queue grew without bound.
    #[arg(long = "pf-itl-force", env = "PLOW_PF_ITL_FORCE", hide = true, default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub pf_itl_force: bool,

    /// CUDA VMM prefix cache: enforce strict publish where a request must hold all whole blocks
    /// matched by radix lookup before publishing a boundary snapshot (default). When false,
    /// sequential requests sharing a common system prompt can publish their shared-end boundary
    /// over blocks another prefill wrote, pairing them with this prefill's FP8 full-layer scales:
    /// on G26 FP8, cache-hit greedy output then differed from cold output on 12 of 15 prompts vs 7.
    #[arg(long = "vmm-strict-publish", env = "PLOW_VMM_STRICT_PUBLISH", hide = true, default_value_t = true, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub vmm_strict_publish: bool,

    /// CUDA unified token batch: admit (begin_slot + prefix attach) requests the next launch
    /// takes while the current prefill launch runs on the device, instead of before it, whenever
    /// the launch is already full of admitted rows. Admission then costs no GPU time.
    #[arg(long = "pf-admit-overlap", env = "PLOW_PF_ADMIT_OVERLAP", hide = true, default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub pf_admit_overlap: bool,

    /// Adaptive KV output token reservation cap: when nonzero, bounds initial output token
    /// reservation against the KV budget to min(max_tokens, max(generated + 128, cap))
    /// instead of locking down the full client `max_tokens` (e.g. 4096) upfront.
    /// `0` restores full static `max_tokens` reservation.
    #[arg(
        long = "kv-reserve-output-tokens",
        env = "PLOW_KV_RESERVE_OUTPUT_TOKENS",
        default_value_t = 256,
        hide = true,
        global = true
    )]
    pub kv_reserve_output_tokens: u32,

    /// Soft admission KV output token reservation cap: when the KV pool is under pressure
    /// and cannot fit the full `kv_reserve_output_tokens` (e.g. 256), a request can be softly
    /// admitted with this initial output reservation (e.g. 64) so prefill starts immediately
    /// without stalling in the queue. `0` disables soft admission.
    #[arg(
        long = "kv-soft-reserve-output-tokens",
        env = "PLOW_KV_SOFT_RESERVE_OUTPUT_TOKENS",
        default_value_t = 64,
        hide = true,
        global = true
    )]
    pub kv_soft_reserve_output_tokens: u32,

    /// Load shedding at the capacity knee: refuse a new request with 429 + `Retry-After` while
    /// this many requests already wait for their first token (queued plus seated in prefill),
    /// so a load balancer spills it to another backend instead of queueing it into a long
    /// TTFT. 0 = off.
    #[arg(
        long = "shed-queue-depth",
        env = "PLOW_SHED_QUEUE_DEPTH",
        default_value_t = 0,
        hide = true,
        global = true
    )]
    pub shed_queue_depth: u32,

    /// Expert: run prefill chains to completion, skip decode until all prompts are resident.
    /// Trades streaming latency for aggregate tok/s (CUDA 8x127k +7.1%, Veena c128 -3%).
    #[arg(long = "pf-defer-decode", env = "PLOW_PF_DEFER_DECODE", hide = true, default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub pf_defer_decode: bool,

    /// Expert (AMD): keep launching prefill chunks within one tick — a prompt's remaining chunks
    /// and further waiting prompts — until the tick's `PLOW_PF_INTERLEAVE` row budget is spent,
    /// then run the decode step. Off: one chunk per slot and one fresh prompt per tick.
    #[arg(long = "pf-back-to-back", env = "PLOW_PF_BACK_TO_BACK", hide = true, default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub pf_back_to_back: bool,

    /// AMD span-sampling packed prefill: the live decode rows ride the tick's packed prefill
    /// launches as one-row spans (the H100 unified token batch's lowering), and the separate
    /// decode step is skipped for that tick. `=0` rollback: prefill launches, then a decode step.
    #[arg(long = "amd-mixed-pack", env = "PLOW_AMD_MIXED_PACK", default_value_t = true, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub amd_mixed_pack: bool,

    /// Expert (AMD prefix cache): a prompt sharing no cached prefix snapshots its recurrent state
    /// after its LAST chunk instead of at a split 32 rows before the end, so a cold prompt runs
    /// no extra tail launch. A continuation (prompt + reply + ...) resumes at the full prompt; an
    /// identical re-sent prompt resumes there too and takes the first token (and its logits row)
    /// kept with the snapshot, running no chunk.
    #[arg(long = "prefix-arm-end", env = "PLOW_PREFIX_ARM_END", hide = true, default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub prefix_arm_end: bool,

    /// Runtime max context override. If set, limits or configures the maximum sequence length at runtime.
    /// If unset, defaults to the context length declared by the packet.
    #[arg(long = "rt-max-ctx", env = "PLOW_RT_MAX_CTX", global = true)]
    pub rt_max_ctx: Option<usize>,

    /// AMD inter-token (TBT) target, ms. While requests decode, each tick takes the largest
    /// prefill it can while the predicted tick stays at or under this value; decode rows always
    /// run. Unset = the objective's schedule.
    #[arg(long = "tbt-slo-ms", env = "PLOW_TBT_SLO_MS", global = true)]
    pub tbt_slo_ms: Option<f64>,

    /// AMD time-to-first-token target, ms. Prefill candidates are ordered by deadline slack
    /// (EDF), prompts finishing this tick first, requests that can no longer make it last.
    /// Unset = arrival order.
    #[arg(long = "ttft-slo-ms", env = "PLOW_TTFT_SLO_MS", global = true)]
    pub ttft_slo_ms: Option<f64>,

    /// Override whether freed slabs remain in the process reuse pool.
    #[arg(long = "rt-slab-keep", env = "PLOW_SLAB_KEEP", value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub slab_keep: Option<bool>,

    /// Per-decode-step timing interval (N = every Nth step). 0 = off.
    #[arg(long = "rt-dstep-every", env = "PLOW_DSTEP_EVERY", global = true)]
    pub dstep_every: Option<u32>,

    // ──────────────────────────────────────────────────────────────────────────
    // Multi-model (S1 switching; see perf-data/multi-model-review-gh200.md)
    // ──────────────────────────────────────────────────────────────────────────
    /// S1 switch drain deadline (ms): past it the victim's live generations are
    /// preempted (`Preempted` finish, queued jobs 429). 0 = preempt immediately;
    /// unset = unbounded drain. Also bounds the SIGTERM/SIGINT drain (30 s when unset).
    #[arg(
        long = "drain-timeout-ms",
        env = "PLOW_DRAIN_TIMEOUT_MS",
        global = true
    )]
    pub drain_timeout_ms: Option<u64>,

    /// `plowrt serve`: exit non-zero (after a drain of at most 5 s) once an engine is dead from a
    /// fatal device fault, so a supervisor restarts the process. Off: `/health` answers 503 and
    /// the process stays up.
    #[arg(long = "exit-on-engine-death", env = "PLOW_EXIT_ON_ENGINE_DEATH", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub exit_on_engine_death: bool,

    /// How long a request waits (ms) for another model switch to release the switch lock before
    /// it is shed with 503 + Retry-After. 0 = unbounded; unset = 600 000.
    #[arg(
        long = "switch-timeout-ms",
        env = "PLOW_SWITCH_TIMEOUT_MS",
        global = true
    )]
    pub switch_timeout_ms: Option<u64>,

    /// HTTP/1 request-head deadline (ms), also the idle keep-alive bound: hyper arms it whenever
    /// a connection waits for the next request. 0 = off; unset = 30 000.
    #[arg(
        long = "http-header-timeout-ms",
        env = "PLOW_HTTP_HEADER_TIMEOUT_MS",
        global = true
    )]
    pub http_header_timeout_ms: Option<u64>,

    /// Concurrent HTTP connections per listener; past it accepting pauses. 0 = unbounded;
    /// unset = 4096.
    #[arg(
        long = "http-max-connections",
        env = "PLOW_HTTP_MAX_CONNECTIONS",
        global = true
    )]
    pub http_max_connections: Option<usize>,

    /// Device ordinals to serve on, e.g. `--devices 0,1,2,3`. Unset = every
    /// visible GPU.
    ///
    /// These index the VISIBLE set, not the physical one: `CUDA_VISIBLE_DEVICES`
    /// and `ROCR_VISIBLE_DEVICES` are applied by the vendor runtime before
    /// plowrt sees a device, so with `ROCR_VISIBLE_DEVICES=4,5` the two visible
    /// GPUs are `--devices 0,1`. Startup logs the mask in force and the visible
    /// count, and an out-of-range ordinal is refused by name.
    ///
    /// On a node with GPUs of two vendors, name them `nv:N` / `amd:N` (bare ordinals mean CUDA
    /// devices): `--devices nv:0,amd:1` serves on exactly those two, and naming only `amd:`
    /// devices leaves CUDA closed.
    #[arg(
        long = "devices",
        env = "PLOW_DEVICES",
        value_delimiter = ',',
        value_parser = parse_device,
        global = true
    )]
    pub devices: Vec<(Option<hwspec::Vendor>, u32)>,

    /// Devices of a process rank group, in rank order: one `CUDA_VISIBLE_DEVICES` value per rank
    /// (a GPU index or UUID, or a MIG instance UUID), e.g. `MIG-a,MIG-b`. A tensor- or
    /// pipeline-parallel packet is served by one process per device: this process takes the
    /// first and starts a worker for each other one. Unset = no group (single-device packets).
    #[arg(
        long = "group-devices",
        env = "PLOW_GROUP_DEVICES",
        value_delimiter = ',',
        global = true
    )]
    pub group_devices: Vec<String>,

    /// How models are laid out over the visible devices: `spread` (one model
    /// per GPU where possible), `pack` (fill a GPU while models fit), or
    /// `explicit` (every model must name its device).
    #[arg(
        long = "place",
        env = "PLOW_PLACE",
        default_value = "spread",
        global = true
    )]
    pub place: crate::serve::placement::Place,

    /// Pin a model to a device: `--pin slug@2`, repeatable. The ordinal is the
    /// first device of the group the model must occupy. Required for every
    /// model under `--place explicit`; an override elsewhere.
    #[arg(long = "pin", env = "PLOW_PIN", value_delimiter = ',', global = true)]
    pub pin: Vec<String>,

    /// Data-parallel ranks per model on one serve (CUDA TP1 bundles; AMD any TP): `--dp 8`, `--dp all`
    /// (one per device group), or per model `--dp gemma=4,asr=2`. Each rank is a full copy on its
    /// own device group; requests route by session, prefix cache and load. Unset = 1.
    #[arg(long = "dp", env = "PLOW_DP", value_delimiter = ',', global = true)]
    pub dp: Vec<String>,

    /// Start with every managed model and `--dp` rank registered but not loaded. Nothing loads
    /// on demand: each one stays down until `POST /v1/models/load` names it (a rank by `device`
    /// or `rank`), so a platform decides what each GPU runs and when.
    #[arg(long = "start-unloaded", env = "PLOW_START_UNLOADED", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub start_unloaded: bool,

    /// Prefill/decode disaggregation over a `--dp` model's ranks: `--pd gemma=0/1` prefills on
    /// rank 0 and decodes on rank 1 (`0+1/2+3` for pools of several). The first token is
    /// sampled on the prefill rank; the KV moves through host memory (docs/arch/30 §7).
    #[arg(long = "pd", env = "PLOW_PD", value_delimiter = ',', global = true)]
    pub pd: Vec<String>,

    /// DP routing: send a prompt to the rank whose prefix cache already holds it.
    #[arg(long = "route-prefix", env = "PLOW_ROUTE_PREFIX", default_value_t = true, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub route_prefix: bool,

    /// DP routing: queued requests past which a session or prefix match stops pinning a rank.
    /// Unset = max(4, slots / 4).
    #[arg(long = "route-spill", env = "PLOW_ROUTE_SPILL", global = true)]
    pub route_spill: Option<u32>,

    /// DP routing: load a prefix match may carry over the least-loaded rank, as a multiple of
    /// the fraction of the prompt it saves.
    #[arg(long = "route-prefix-slack", env = "PLOW_ROUTE_PREFIX_SLACK", default_value_t = 0.5, value_parser = clap::value_parser!(f64), global = true)]
    pub route_prefix_slack: f64,

    /// Pin each DP rank's dispatcher thread to the CPU socket of its GPU.
    #[arg(long = "dp-numa-pin", env = "PLOW_DP_NUMA_PIN", default_value_t = true, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub dp_numa_pin: bool,

    /// Expert: how co-resident models take a shared GPU: `free` (private streams), `rr`
    /// (round-robin turns) or `deadline` (turns by urgency, see `serve::cosched`). Unset =
    /// derived from the objective and backend (`serve::policy::co_sched`).
    #[arg(long = "co-sched", env = "PLOW_CO_SCHED", hide = true, global = true)]
    pub co_sched: Option<crate::serve::cosched::CoSched>,

    /// Expert: `--co-sched deadline` starvation bound, ms: a model waiting this long for the
    /// device is due now. Unset = `serve::cosched::MAX_WAIT` (2000).
    #[arg(
        long = "cosched-max-wait-ms",
        env = "PLOW_COSCHED_MAX_WAIT_MS",
        hide = true,
        global = true
    )]
    pub cosched_max_wait_ms: Option<u32>,

    /// Expert: under `--co-sched rr|deadline`, hand a spent device turn on as soon as the tick
    /// returns instead of at the model's next tick (`serve::cosched::Turn::finish`); `false` is
    /// the rollback.
    #[arg(long = "cosched-early-release", env = "PLOW_COSCHED_EARLY_RELEASE", default_value_t = true, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", hide = true, global = true)]
    pub cosched_early_release: bool,

    /// `serve --max-queued-requests` when that flag is 0 (a packet serve default lands here).
    #[arg(
        long = "serve-max-queued-requests",
        env = "PLOW_MAX_QUEUED_REQUESTS",
        global = true
    )]
    pub serve_max_queued_requests: Option<usize>,

    /// Directories under which `POST /v1/models/load` may take an assets dir.
    /// Repeatable; `PLOW_MODELS_ROOT` takes a `:`-separated list.
    ///
    /// This is a security boundary, not ergonomics: loading a bundle loads and
    /// EXECUTES its cubins/hsaco, so an unconstrained path in a request body is
    /// arbitrary code execution. Always reachable as well: the parents of the
    /// assets dirs the process was started with, and the local store's
    /// `bundles/` (signature-checked pulls). Never the working directory.
    #[arg(
        long = "models-root",
        env = "PLOW_MODELS_ROOT",
        value_delimiter = ':',
        global = true
    )]
    pub models_root: Vec<String>,

    /// Speculative next-model preload after an S1 switch. --no-preload disables.
    #[arg(long = "preload", env = "PLOW_PRELOAD", default_value_t = true, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub preload: bool,

    /// Per-engine KV physical-block reuse pool cap (MiB). 0 disables pooling.
    #[arg(
        long = "kv-pool-mib",
        env = "PLOW_KV_POOL_MIB",
        default_value_t = 512,
        global = true
    )]
    pub kv_pool_mib: u64,

    /// AMD VMM KV: recycle a slot by retiring its previous occupant's block
    /// mappings on the pool's background thread (private row-0 blocks are kept
    /// in place) instead of unmapping every block synchronously on the engine
    /// thread. `0` restores the synchronous unmap.
    #[arg(long = "vmm-deferred-reclaim", env = "PLOW_VMM_DEFERRED_RECLAIM", default_value_t = true, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub vmm_deferred_reclaim: bool,

    /// CUDA VMM KV (with `--vmm-deferred-reclaim`): leave a retired window's private blocks
    /// mapped for the slot's next occupant, within the `--kv-pool-mib` cap, instead of unmapping
    /// them on the pool thread and mapping fresh ones at the next admission. `0` is the rollback.
    #[arg(long = "vmm-stale-reserve", env = "PLOW_VMM_STALE_RESERVE", default_value_t = true, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub vmm_stale_reserve: bool,

    /// CUDA VMM prefix cache: snapshot a sequence's boundary into the cache only once its
    /// leading 32 tokens were seen on another sequence, so unique-prompt workloads pay no
    /// snapshot copies. `0` publishes every sequence.
    #[arg(long = "vmm-publish-shared", env = "PLOW_VMM_PUBLISH_SHARED", default_value_t = true, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub vmm_publish_shared: bool,

    /// Pinned host memory for the KV cache's host tier (the second level of the prefix cache's
    /// LRU: evicted boundaries spill there and attach from there), as `<n>MB` or `<n>GB`
    /// (binary: MiB, GiB; case-insensitive). Unset or `auto` = sized by
    /// `memory::vmm::host_tier_default`: `MemAvailable` minus the host reserve (an eighth of RAM,
    /// at least 16 GiB), capped at a quarter of RAM (AMD: no host tier); `0` = no host tier.
    #[arg(
        long = "host-kvcache-size",
        env = "PLOW_HOST_KVCACHE_SIZE",
        value_parser = parse_host_kvcache_size,
        global = true
    )]
    pub host_kvcache_size: Option<HostKvcacheSize>,

    /// Pin the whole host tier when the KV block store arms, before the server is ready, so
    /// serving never registers host memory (a registration holds the driver's context lock).
    #[arg(long = "kv-host-prepin", env = "PLOW_KV_HOST_PREPIN", default_value_t = true, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub kv_host_prepin: bool,

    /// CUDA VMM prefix cache: seconds a request with
    /// `X-Session-Id` keeps its newest boundary protected from LRU after its last use; then the
    /// boundary and the blocks only it kept attachable are demoted (freed). `0` = sessions get
    /// no special retention.
    #[arg(
        long = "prefix-session-ttl-s",
        env = "PLOW_PREFIX_SESSION_TTL_S",
        default_value_t = 150,
        global = true
    )]
    pub prefix_session_ttl_s: u32,

    /// CUDA packed prefill: a request whose prompt shares whole KV blocks with a prompt another
    /// slot is still prefilling waits (bounded) for that slot's checkpoint and attaches to it
    /// instead of recomputing the shared rows beside it. `0` admits it at once.
    #[arg(long = "prefix-inflight-wait", env = "PLOW_PREFIX_INFLIGHT_WAIT", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub prefix_inflight_wait: bool,

    /// CUDA token-batch prefill: publish the whole-block checkpoints a prompt chunk completed
    /// when the chunk lands, not only at the prompt's end, so a request waiting on a long
    /// prompt's shared blocks attaches after the first chunk that covers them. `0` publishes
    /// them at the prompt's end only.
    #[arg(long = "prefix-chunk-publish", env = "PLOW_PREFIX_CHUNK_PUBLISH", default_value_t = true, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub prefix_chunk_publish: bool,

    /// AMD shared-prefix VMM KV: when a request finishes, settle its slot's cache-shared row-0
    /// block on the pool's background thread, so the next admission finds row 0 private instead
    /// of paying the unmap/map inline in `begin_slot`. Needs `--vmm-deferred-reclaim`.
    /// Default on (checkpoint P, perf-certs/rt.vmm_release_retire.json); `=0` is the rollback.
    #[arg(long = "vmm-release-retire", env = "PLOW_VMM_RELEASE_RETIRE", default_value_t = true, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub vmm_release_retire: bool,

    /// Row-band attention (`PLOW_GLM_ROWBAND_ATTN` siblings in the packet): each rank runs its
    /// `T/8` rows at full head width, which deletes the Q/O all-to-all and the o_proj
    /// reduce-scatter from the 8192 prefill seam. Read ONCE at engine build, never per request:
    /// the cost is the full-width `q_absorb`/`q_rope`/`o_proj` twins resident on every rank, so
    /// turning it off has to skip BINDING them, not just dispatching to them. Off, a packet that
    /// carries the siblings costs only their program records.
    #[arg(long = "rowband", env = "PLOW_ROWBAND", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub rowband: bool,
    /// Enable packet-declared mapped decode bodies.
    #[arg(long = "row-decode", env = "PLOW_ROW_DECODE", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub row_decode: bool,
    /// Enable packet-declared batched speech delivery.
    #[arg(long = "tick-delivery", env = "PLOW_TICK_DELIVERY", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub tick_delivery: bool,
    /// Expert: widest decode rung a serving engine admits; unset = no ceiling.
    #[arg(
        long = "decode-max-rung",
        env = "PLOW_DECODE_MAX_RUNG",
        hide = true,
        global = true
    )]
    pub decode_max_rung: Option<u32>,

    /// Expert: nominal decode rung ceiling during steady-state (e.g. 32).
    #[arg(
        long = "decode-nominal-rung",
        env = "PLOW_DECODE_NOMINAL_RUNG",
        hide = true,
        global = true
    )]
    pub decode_nominal_rung: Option<u32>,

    /// Expert: elastic burst decode rung ceiling during queue backlog (e.g. 40).
    #[arg(
        long = "decode-elastic-rung",
        env = "PLOW_DECODE_ELASTIC_RUNG",
        hide = true,
        global = true
    )]
    pub decode_elastic_rung: Option<u32>,

    /// Expert: queue wait time threshold in ms before elastic burst expansion activates (default 250).
    #[arg(
        long = "decode-elastic-wait-ms",
        env = "PLOW_DECODE_ELASTIC_WAIT_MS",
        default_value_t = 250,
        hide = true,
        global = true
    )]
    pub decode_elastic_wait_ms: u32,

    // ──────────────────────────────────────────────────────────────────────────
    // Diagnostic / observability (shared, off by default)
    // ──────────────────────────────────────────────────────────────────────────
    /// TTFT timeline breakdown (`PLOW_TTFT_LOG=1`).
    #[arg(long = "ttft-log", env = "PLOW_TTFT_LOG", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub ttft_log: bool,

    /// Serving host-path timing (`PLOW_HOST_TIMING=1`): per-request first-token phases and a
    /// per-window decode-tick split (engine call, token emit, handoff, dispatcher).
    #[arg(long = "host-timing", env = "PLOW_HOST_TIMING", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub host_timing: bool,

    /// Seconds between `bucket demand:` log lines (launch rows the packet's capacities pad;
    /// `obs::bucket`). 0 = no log; the `plowrt_bucket_*` metrics are always on.
    #[arg(
        long = "bucket-log-s",
        env = "PLOW_BUCKET_LOG_S",
        default_value_t = 300,
        hide = true,
        global = true
    )]
    pub bucket_log_s: u32,

    /// Prefix-cache timing (`PLOW_PFX_LOG=1`).
    #[arg(long = "pfx-log", env = "PLOW_PFX_LOG", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub pfx_log: bool,

    /// Per-request prefix-cache trace as JSONL at this path (`PLOW_PFX_TRACE=<path>`): attach
    /// point and kind, ideal match, boundary fates (`obs::pfx_trace`, `scripts/bench/pfx_shadow.py`).
    #[arg(long = "pfx-trace", env = "PLOW_PFX_TRACE", global = true)]
    pub pfx_trace: Option<std::path::PathBuf>,

    /// Per-model chat request defaults: thinking budget, reply cap, forced end string, seeded
    /// trace, `max_tokens`, template kwargs. A JSON object keyed by served model name
    /// (`serve::config::ChatDefaults`); an unknown key is a startup error.
    #[arg(long = "chat-defaults", env = "PLOW_CHAT_DEFAULTS", global = true)]
    pub chat_defaults: Option<std::path::PathBuf>,

    // REASONING AND GENERATION DEFAULTS UNDER OTHER ENGINES' FLAG NAMES, so a vLLM, SGLang or
    // llama.cpp command line serves the same behavior here. Every model gets them; its
    // `--chat-defaults` entry goes on top, a request's own field on top of that.
    /// vLLM / SGLang `--reasoning-parser`: checked against the model's template (the trace is
    /// always split by the template's own markers).
    #[arg(
        long = "reasoning-parser",
        env = "PLOW_REASONING_PARSER",
        global = true
    )]
    pub reasoning_parser: Option<String>,

    /// vLLM `--reasoning-config` JSON: `reasoning_parser`, `reasoning_start_str`,
    /// `reasoning_end_str` (the forced end, a bridge phrase allowed before the close marker).
    #[arg(
        long = "reasoning-config",
        env = "PLOW_REASONING_CONFIG",
        global = true
    )]
    pub reasoning_config: Option<String>,

    /// vLLM `--default-chat-template-kwargs` / llama.cpp `--chat-template-kwargs` JSON, under a
    /// request's own `chat_template_kwargs`.
    #[arg(
        long = "default-chat-template-kwargs",
        visible_alias = "chat-template-kwargs",
        env = "PLOW_DEFAULT_CHAT_TEMPLATE_KWARGS",
        global = true
    )]
    pub default_chat_template_kwargs: Option<String>,

    /// vLLM `--generation-config`: `auto` (the checkpoint's sampling defaults), `vllm` (none of
    /// them), or a directory holding a `generation_config.json`.
    #[arg(
        long = "generation-config",
        env = "PLOW_GENERATION_CONFIG",
        global = true
    )]
    pub generation_config: Option<String>,

    /// vLLM `--override-generation-config` JSON: temperature, top_p, top_k, min_p,
    /// repetition/presence/frequency penalties, max_new_tokens (a default max_tokens).
    #[arg(
        long = "override-generation-config",
        env = "PLOW_OVERRIDE_GENERATION_CONFIG",
        global = true
    )]
    pub override_generation_config: Option<String>,

    /// vLLM / SGLang `--chat-template`: a template file, or the template text, for every model.
    #[arg(long = "chat-template", env = "PLOW_CHAT_TEMPLATE", global = true)]
    pub chat_template: Option<String>,

    /// vLLM < 0.10 `--enable-reasoning`: accepted; reasoning is always split here.
    #[arg(long = "enable-reasoning", env = "PLOW_ENABLE_REASONING", value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", default_value_t = false, global = true)]
    pub enable_reasoning: bool,

    /// llama.cpp `--reasoning-budget` (vLLM's request `thinking_token_budget`): the default
    /// thinking budget; -1 none, 0 thinking off.
    #[arg(
        long = "reasoning-budget",
        visible_alias = "thinking-token-budget",
        env = "PLOW_REASONING_BUDGET",
        allow_hyphen_values = true,
        global = true
    )]
    pub reasoning_budget: Option<i64>,

    /// llama.cpp `--reasoning-budget-message`: text committed before the close marker when the
    /// budget ends a trace.
    #[arg(
        long = "reasoning-budget-message",
        env = "PLOW_REASONING_BUDGET_MESSAGE",
        global = true
    )]
    pub reasoning_budget_message: Option<String>,

    /// The whole forced end (bridge + close marker); vLLM's `reasoning_end_str`.
    #[arg(long = "reasoning-end", env = "PLOW_REASONING_END", global = true)]
    pub reasoning_end: Option<String>,

    /// llama.cpp `--reasoning-format`: `none` keeps the trace in `content`; `auto` / `deepseek`
    /// split it.
    #[arg(
        long = "reasoning-format",
        env = "PLOW_REASONING_FORMAT",
        global = true
    )]
    pub reasoning_format: Option<String>,

    /// llama.cpp `--reasoning on|off|auto`: the template's thinking switch by default.
    #[arg(long = "reasoning", env = "PLOW_REASONING", global = true)]
    pub reasoning: Option<String>,

    /// llama.cpp `--reasoning-effort` (OpenAI `reasoning_effort`): the default effort.
    #[arg(
        long = "reasoning-effort",
        env = "PLOW_REASONING_EFFORT",
        global = true
    )]
    pub reasoning_effort: Option<String>,

    /// The default `max_reply_tokens`: the answer's own cap, apart from the trace's budget.
    #[arg(
        long = "max-reply-tokens",
        env = "PLOW_MAX_REPLY_TOKENS",
        global = true
    )]
    pub max_reply_tokens: Option<u32>,

    /// Per-tick AMD serve breakdown: prefill launches, decode dispatch, host remainder
    /// (`PLOW_TICK_LOG=1`).
    #[arg(long = "tick-log", env = "PLOW_TICK_LOG", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub tick_log: bool,

    /// AMD serve tick timeline: one JSON line per tick (launch kinds, rows, rungs, enqueue and
    /// drain timestamps, per-rank drain skew, emitted slots) appended to this path
    /// (`PLOW_TICK_TRACE=<path>`). `scripts/bench/tick_trace_report.py` turns it into a table.
    #[arg(
        long = "tick-trace",
        env = "PLOW_TICK_TRACE",
        hide = true,
        global = true
    )]
    pub tick_trace: Option<std::path::PathBuf>,

    /// AMD prefill hold (`PLOW_PF_HOLD=rows[,ms[,min_decode]]`): while at least `min_decode`
    /// (default 16) rows decode, waiting prompts wait until 3/4 of `rows` prompt rows are pending
    /// or the oldest has waited `ms` (default 400), so they run as one wide pack instead of one
    /// lone padded launch per arrival. The tick budget is raised to `rows` on release. Unset = off.
    #[arg(long = "pf-hold", env = "PLOW_PF_HOLD", hide = true, global = true)]
    pub pf_hold: Option<String>,

    /// Decode-step host-phase breakdown (`PLOW_DSTEP_LOG=1`).
    #[arg(long = "dstep-log", env = "PLOW_DSTEP_LOG", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub dstep_log: bool,

    /// Prefill pack-log: one line per batched-prefill launch showing R, rows,
    /// bucket (`PLOW_PF_PACKLOG=1`).
    #[arg(long = "pf-packlog", env = "PLOW_PF_PACKLOG", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub pf_packlog: bool,

    /// Model-load timeline profiling (`PLOW_LOAD_PROFILE=1`).
    #[arg(long = "load-profile", env = "PLOW_LOAD_PROFILE", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub load_profile: bool,

    // ──────────────────────────────────────────────────────────────────────────
    // NVIDIA-specific (feature = "cuda")
    // ──────────────────────────────────────────────────────────────────────────
    #[command(flatten)]
    pub nv: NvidiaRuntimeConfig,

    // ──────────────────────────────────────────────────────────────────────────
    // AMD-specific (feature = "hsa")
    // ──────────────────────────────────────────────────────────────────────────
    #[command(flatten)]
    pub amd: AmdRuntimeConfig,

    // ──────────────────────────────────────────────────────────────────────────
    // CPU engine (feature = "cpu")
    // ──────────────────────────────────────────────────────────────────────────
    #[command(flatten)]
    pub cpu: CpuRuntimeConfig,

    #[command(flatten)]
    pub apple: AppleRuntimeConfig,

    // ──────────────────────────────────────────────────────────────────────────
    // Heterogeneous prefill (feature = "cpu")
    // ──────────────────────────────────────────────────────────────────────────
    #[command(flatten)]
    pub het: HetRuntimeConfig,
}

#[derive(Args, Debug, Clone)]
#[command(next_help_heading = "Apple runtime (experimental)")]
pub struct AppleRuntimeConfig {
    /// Select CPU instead of Metal on a Metal-enabled serving build.
    #[arg(long = "apple-backend", env = "PLOW_BACKEND", global = true)]
    pub backend: Option<String>,
    /// Dispatch Metal instructions individually.
    #[arg(long = "metal-serial", env = "PLOW_METAL_SERIAL", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub serial: bool,
    /// Iterations a threadgroup spins on an unmet dependency before it faults the dispatch.
    /// This bounds how long a wrong packet can hold the GPU — and on Apple Silicon that GPU
    /// also draws the display, so the budget is a responsiveness knob, not just a timeout.
    /// Measured at 120 ns/iteration on an M4 Pro (16 threadgroups), so the default is ~0.5 s;
    /// raise it only if a legitimately slow producer starts faulting.
    #[arg(long = "metal-spin-max", env = "PLOW_METAL_SPIN_MAX", global = true)]
    pub spin_max: Option<u32>,
    /// Override dot4 QKV decode specialization selected by model tuning.
    #[arg(long = "metal-qkv-dot4", env = "PLOW_METAL_QKV_DOT4", value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub qkv_dot4: Option<bool>,
    /// Override single-workitem decode heads selected by model tuning.
    #[arg(long = "metal-decode-heads", env = "PLOW_METAL_DECODE_HEADS", value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub decode_heads: Option<bool>,
    /// Compile the paired GLU Metal specialization.
    #[arg(long = "metal-glu-pair", env = "PLOW_METAL_GLU_PAIR", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub glu_pair: bool,
    /// Use the dedicated MXFP4 Metal pipeline.
    #[arg(long = "metal-mx4-dedicated", env = "PLOW_METAL_MX4_DEDICATED", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub mx4_dedicated: bool,
    /// Reuse one plain-BF16 projection weight load across two decode rows (batched-decode kernels).
    #[arg(long = "metal-bf16-m2", env = "PLOW_METAL_BF16_M2", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub bf16_m2: bool,
    /// Reuse one plain-BF16 projection weight load across four decode rows.
    #[arg(long = "metal-bf16-m4", env = "PLOW_METAL_BF16_M4", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub bf16_m4: bool,
    /// Reuse one plain-BF16 projection weight load across eight decode rows.
    #[arg(long = "metal-bf16-m8", env = "PLOW_METAL_BF16_M8", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub bf16_m8: bool,
    /// CPU decode column share: percent[:instruction count].
    #[arg(long = "apple-cpu-share", env = "PLOW_CPU_SHARE", global = true)]
    pub cpu_share: Option<String>,
    /// Legacy per-instruction ANE selection: count, all, or program:instruction.
    #[arg(long = "apple-ane", env = "PLOW_ANE", global = true)]
    pub ane: Option<String>,
    /// Enable explicit v3 channel-MLP execution. Not a calibrated policy.
    #[arg(long = "ane-mlp", env = "PLOW_ANE_MLP", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub ane_mlp: bool,
    /// Offload only the first N planned layers; unset selects all planned layers.
    #[arg(long = "ane-mlp-layers", env = "PLOW_ANE_MLP_LAYERS", global = true)]
    pub ane_mlp_layers: Option<usize>,
    /// Built ane_placement probe required for channel graph admission.
    #[arg(
        long = "ane-mlp-placement",
        env = "PLOW_ANE_MLP_PLACEMENT",
        global = true
    )]
    pub ane_mlp_placement: Option<std::path::PathBuf>,
    /// Channel compiled-model cache directory.
    #[arg(long = "ane-mlp-cache", env = "PLOW_ANE_MLP_CACHE", global = true)]
    pub ane_mlp_cache: Option<std::path::PathBuf>,
    /// Inject before_submit, after_submit, or after_join channel failure.
    #[arg(
        long = "ane-mlp-fail",
        env = "PLOW_ANE_MLP_FAIL",
        hide = true,
        global = true
    )]
    pub ane_mlp_fail: Option<String>,
    /// Quantize legacy row-ANE weights to eight bits.
    #[arg(long = "ane-w8", env = "PLOW_ANE_W8", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub ane_w8: bool,
    /// Legacy row-ANE compute units override.
    #[arg(long = "ane-units", env = "PLOW_ANE_UNITS", global = true)]
    pub ane_units: Option<String>,
    /// Legacy row-ANE residual mode; fused keeps the addition in the graph.
    #[arg(long = "ane-resid", env = "PLOW_ANE_RESID", global = true)]
    pub ane_resid: Option<String>,
    /// Enable legacy CoreML output-range diagnostics when present.
    #[arg(long = "ane-out-range", env = "PLOW_OUT_RANGE", global = true)]
    pub out_range: Option<String>,
}

/// Core reservation for the CPU prefill-head pool.
///
/// OFF unless one of these is set, and off means the process places no thread it
/// did not place before. The head pool spends CPU the serving path is not using,
/// so the reservation has to be stated rather than guessed: an under-reservation
/// costs GPU tick latency, which is the one thing this must not do.
#[derive(Args, Debug, Clone)]
#[command(next_help_heading = "Heterogeneous prefill")]
pub struct HetRuntimeConfig {
    /// Logical CPUs the prefill-head pool may use (`4-7,12`). The serving path
    /// takes the rest. Overrides `--het-reserve-cores`.
    #[arg(long = "het-cores", env = "PLOW_HET_CORES", global = true)]
    pub cores: Option<String>,

    /// Physical cores reserved for the serving path — engine threads, H2D
    /// staging, interrupt/completion work — with the head pool taking what is
    /// left. 0 leaves heterogeneous prefill off entirely.
    ///
    /// WHOLE cores including their SMT siblings: a sibling running a head shares
    /// the core's execution resources with the engine thread, so reserving one
    /// thread of a core and handing the other to the head pool reserves nothing.
    #[arg(
        long = "het-reserve-cores",
        env = "PLOW_HET_RESERVE_CORES",
        default_value_t = 0,
        global = true
    )]
    pub reserve_cores: u32,

    /// The CPU-executable packet a prefill head runs. Defaults to
    /// `<assets>/cpu-twin/model.pkt` when that exists.
    ///
    /// A twin is not a new artifact class: it is another VARIANT of the same
    /// model — same `--max-ctx`, a target the CPU interpreter accepts — so a
    /// distribution selects and pulls it the way it selects any variant, and
    /// this names the bundle that selection materialised.
    #[arg(long = "het-twin", env = "PLOW_HET_TWIN", global = true)]
    pub twin: Option<String>,
}

/// Kernel-tier ceiling for the CPU engine (`--cpu-isa`).
#[derive(clap::ValueEnum, Clone, Copy, Debug, PartialEq, Eq)]
#[value(rename_all = "lowercase")]
pub enum CpuIsa {
    /// Highest tier cpuid reports.
    Auto,
    Amx,
    Avx512,
    Scalar,
}

/// CPU engine knobs. See `plans/cpu-backend.md` §2.1.
#[derive(Args, Debug, Clone)]
#[command(next_help_heading = "CPU runtime")]
pub struct CpuRuntimeConfig {
    /// Persistent workers. 0 = model-selected physical-core or logical-CPU width.
    #[arg(
        long = "cpu-threads",
        env = "PLOW_CPU_THREADS",
        default_value_t = 0,
        global = true
    )]
    pub threads: u32,

    /// NUMA: auto interleaves large tensors across allowed nodes (best effort);
    /// off keeps OS memory policy; a node list (0,1) requires successful placement.
    #[arg(
        long = "cpu-numa",
        env = "PLOW_CPU_NUMA",
        default_value = "auto",
        global = true
    )]
    pub numa: crate::exec::cpu::topology::NumaMode,

    /// Override transparent huge-page advice. By default, use ordinary pages
    /// for interleaved tensors and huge-page advice for single-node/OS placement.
    #[arg(long = "cpu-huge-pages", env = "PLOW_CPU_HUGE_PAGES", value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub huge_pages: Option<bool>,

    /// Kernel tier ceiling (for A/B and hosts without AMX).
    #[arg(
        long = "cpu-isa",
        env = "PLOW_CPU_ISA",
        default_value = "auto",
        value_enum,
        global = true
    )]
    pub isa: CpuIsa,

    /// Spin budget (µs) before a blocked worker yields/parks. Decode packets are
    /// 100-500 µs apart; parking on every gap measured +17% TPOT at 50 µs vs 1000.
    #[arg(
        long = "cpu-spin-us",
        env = "PLOW_CPU_SPIN_US",
        default_value_t = 2000,
        global = true
    )]
    pub spin_us: u32,

    /// Combining-tree completion counters: a counter bumped by at least 2x this many static
    /// executors gets one sub-counter per group of this many executors on the same node; the
    /// group's last arrival adds the group's share to the real counter. 0 = off (every producer
    /// slice bumps the shared counter directly, so up to n_cu atomics contend on one line).
    #[arg(
        long = "cpu-combine",
        env = "PLOW_CPU_COMBINE",
        default_value_t = 0,
        global = true
    )]
    pub combine: u32,

    /// Directory holding the MXFP4 weight twin (`mxfp4/<name>` + `_scale`, quantize_mxfp4.py).
    #[arg(long = "cpu-mxfp4-dir", env = "PLOW_MXFP4_DIR", global = true)]
    pub mxfp4_dir: Option<String>,

    /// Directory holding unsigned affine Q4 weights and BF16 group64 scales/biases.
    #[arg(long = "affine-q4-dir", env = "PLOW_AFFINE_Q4_DIR", global = true)]
    pub affine_q4_dir: Option<String>,

    /// Pseudo-lock the head of each worker's scratch into its core's L2 through
    /// `/dev/pseudo_lock` (runtime/cpu/driver). Inert when the driver is not loaded.
    #[arg(long = "cpu-sram", env = "PLOW_CPU_SRAM", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub sram: bool,

    /// Bind each decode GEMV slice's weight rows to the NUMA node of the executor that streams
    /// them (instead of page-interleaving every weight across the nodes).
    #[arg(long = "cpu-weight-affine", env = "PLOW_CPU_WEIGHT_AFFINE", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub weight_affine: bool,

    /// Serve weights read only as embedding-gather tables from the mmapped checkpoint instead
    /// of copying them (only gathered rows become resident).
    #[arg(long = "cpu-mmap-gather", env = "PLOW_CPU_MMAP_GATHER", default_value_t = true, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub mmap_gather: bool,

    /// While a static worker waits on its next entry's gates, prefetch that slice's decode GEMV
    /// weight rows into L2.
    #[arg(long = "cpu-gate-pf", env = "PLOW_CPU_GATE_PF", default_value_t = true, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub gate_pf: bool,

    /// A fresh prompt copies the KV rows of its longest common prefix from another slot
    /// (live, mid-prefill or released) and prefills only the rest.
    #[arg(long = "cpu-prefix-share", env = "PLOW_CPU_PREFIX_SHARE", default_value_t = true, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub prefix_share: bool,

    /// Prefill the waiting requests' prompts together in one launch (rows concatenated, each
    /// span attending only its own slot's KV), so the weights stream once per tick, not per prompt.
    #[arg(long = "cpu-pack-prefill", env = "PLOW_CPU_PACK_PREFILL", default_value_t = true, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub pack_prefill: bool,
}

/// NVIDIA / sm_120 runtime knobs.
#[derive(Args, Debug, Clone)]
#[command(next_help_heading = "Scheduling and NVIDIA runtime")]
pub struct NvidiaRuntimeConfig {
    /// Tensor-parallel transport: host, or experimental auto / p2p probe selection.
    #[arg(long = "tp-transport", env = "PLOW_TP_TRANSPORT", default_value = "host", value_parser = ["host", "auto", "p2p"], global = true)]
    pub tp_transport: String,

    /// Expert: decode steps per host sync (2..64; 0/1 = single-step). Unset = derived from the
    /// objective (`serve::policy::decode_k`).
    #[arg(long = "multistep", env = "PLOW_MULTISTEP", hide = true, global = true)]
    pub multistep: Option<u32>,

    /// Lookahead-1 decode pipeline (CUDA): the next decode step is enqueued before the host waits
    /// on the current one, so streaming, stop checks and scheduling overlap the device step and
    /// every token streams as it is produced. On wherever the decode mode supports it; `=0` is
    /// the diagnostic rollback.
    #[arg(long = "decode-pipeline", env = "PLOW_DECODE_PIPELINE", hide = true, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub decode_pipeline: Option<bool>,

    /// Minimum decode rung rows to route through cuBLASLt (CUDA). Rungs narrower than this run
    /// natively in the decode interpreter, leaving them available for speculative decode verify.
    /// Default 0 uses the emitted packet's projection roles as-is.
    #[arg(
        long = "decode-cublaslt-min-rows",
        env = "PLOW_DECODE_CUBLASLT_MIN_ROWS",
        default_value_t = 0,
        global = true
    )]
    pub decode_cublaslt_min_rows: u32,

    /// DeepSeek V4.1: pin prefill GEMMs to the mma.sync kernels instead of wgmma (`dsv41_wg.cu`).
    #[arg(long = "dsv41-no-wg", env = "PLOW_DSV41_NO_WG", hide = true, default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub dsv41_no_wg: bool,

    /// DeepSeek V4.1 profiling: `1` per-stage milliseconds, `2` also per-kernel GPU time.
    #[arg(
        long = "dsv41-profile",
        env = "PLOW_DSV41_PROFILE",
        hide = true,
        default_value_t = 0,
        global = true
    )]
    pub dsv41_profile: u32,

    /// Speculative decoding with the packet's drafter (CUDA; packets emitted with
    /// `PLOW_EMIT_SPEC`): pure decode ticks of greedy rows draft and verify when the measured
    /// plan beats the plain step. Off by default.
    #[arg(long = "spec", env = "PLOW_SPEC", value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", default_value_t = false, global = true)]
    pub spec: bool,

    /// With `PLOW_SPEC`: sampled rows (temperature > 0, penalties, logit bias) draft too, and
    /// each verify row is sampled exactly as plain decode would sample it (lossless rejection
    /// sampling against the deterministic drafter). On by default: without it sampled traffic
    /// never drafts (G26 prod-shape replay at t=0.7: 0 drafts, TPOT p50 17 ms vs 10 ms with it).
    /// Off: such rows decode plainly in the verify.
    #[arg(long = "spec-sampled", env = "PLOW_SPEC_SAMPLED", value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", default_value_t = true, global = true)]
    pub spec_sampled: bool,

    /// With `PLOW_SPEC_SAMPLED`: the most drafts a sampled row carries per tick (greedy rows keep
    /// the drafter's depth). G26 prod at t=1.0 accepted 0.1% of draft position 4 and nothing past.
    #[arg(
        long = "spec-sampled-kmax",
        env = "PLOW_SPEC_SAMPLED_KMAX",
        default_value_t = 3,
        global = true
    )]
    pub spec_sampled_kmax: u32,

    /// With `PLOW_SPEC`: decode rows riding a prefill launch carry up to this many drafts as
    /// verify rows in the rows its bucket pads (drafted just before the launch); their tokens are
    /// accepted like a speculative tick's. 0 = off.
    #[arg(
        long = "spec-ride",
        env = "PLOW_SPEC_RIDE",
        default_value_t = 0,
        global = true
    )]
    pub spec_ride: u32,

    /// VMM prefix reuse. Automatically enabled for eligible Hopper hybrid BF16-KV packets.
    #[arg(long = "vmm-prefix", env = "PLOW_VMM_PREFIX", value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub vmm_prefix: Option<bool>,

    /// Grow packet-described full KV backing with the live frontier, without prefix reuse.
    #[arg(long = "vmm-live", env = "PLOW_VMM_LIVE", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub vmm_live: bool,

    /// Allocate sliding rings per live slot. Unset selects by capacity; false preallocates them.
    #[arg(long = "vmm-live-rings", env = "PLOW_VMM_LIVE_RINGS", value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub vmm_live_rings: Option<bool>,

    /// `--vmm-live-rings=true` for these served names only (`<name>[,...]`), over
    /// `--vmm-live-rings`: a co-served packet with a VMM prefix layout allocates its sliding
    /// rings per live slot while the others keep theirs.
    #[arg(
        long = "vmm-live-rings-models",
        env = "PLOW_VMM_LIVE_RINGS_MODELS",
        global = true
    )]
    pub vmm_live_rings_models: Option<String>,

    /// Track NV dense decode KV-split count from the LIVE `kv_len` instead of
    /// the `max_ctx` the emitter baked it from (NVIDIA twin of `PLOW_MLA_NS_LIVE`).
    #[arg(long = "nv-ns-live", env = "PLOW_NV_NS_LIVE", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub nv_ns_live: bool,

    /// Direct upload path (CUDA). --no-nv-upload-direct to disable.
    #[arg(long = "nv-upload-direct", env = "PLOW_UPLOAD_DIRECT", default_value_t = true, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub upload_direct: bool,

    /// Force decode cubin path (bypass discovery).
    #[arg(long = "nv-cubin", env = "PLOW_NV_CUBIN", global = true)]
    pub cubin: Option<String>,

    /// Force prefill cubin path.
    #[arg(long = "nv-cubin-pf", env = "PLOW_NV_CUBIN_PF", global = true)]
    pub cubin_pf: Option<String>,

    /// Force decode kernel entry-point symbol.
    #[arg(long = "nv-kernel", env = "PLOW_NV_KERNEL", global = true)]
    pub kernel: Option<String>,

    /// Force prefill kernel entry-point symbol.
    #[arg(long = "nv-kernel-pf", env = "PLOW_NV_KERNEL_PF", global = true)]
    pub kernel_pf: Option<String>,

    /// Override decode dynamic-smem arena bytes.
    #[arg(long = "nv-smem", env = "PLOW_NV_SMEM", global = true)]
    pub smem: Option<u32>,

    /// Override prefill dynamic-smem arena bytes.
    #[arg(long = "nv-smem-pf", env = "PLOW_NV_SMEM_PF", global = true)]
    pub smem_pf: Option<u32>,

    /// Device sampler enable ("0" to force off, "1" to enable).
    #[arg(long = "dev-sample", env = "PLOW_DEV_SAMPLE", global = true)]
    pub dev_sample: Option<String>,

    /// Sample cubin path override.
    #[arg(long = "nv-cubin-sample", env = "PLOW_NV_CUBIN_SAMPLE", global = true)]
    pub cubin_sample: Option<String>,

    /// libcuda.so path override.
    #[arg(long = "libcuda", env = "PLOW_LIBCUDA", global = true)]
    pub libcuda: Option<String>,

    /// Cap the ModelManager VRAM budget (MiB).
    #[arg(long = "vram-budget-mib", env = "PLOW_VRAM_BUDGET_MIB", global = true)]
    pub vram_budget_mib: Option<u64>,

    /// Keep every registered model resident: startup fails unless all of them fit, and no
    /// model is ever evicted (no S1 switch, no eviction for another model's KV growth).
    #[arg(long = "pin-resident", env = "PLOW_PIN_RESIDENT", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub pin_resident: bool,

    /// Per-decode-step host-op timing.
    #[arg(long = "step-time", env = "PLOW_STEP_TIME", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub step_time: bool,

    /// Accept an L2-placed blob on a backend that cannot VERIFY the interpreter honours the
    /// dispatch axis. NVIDIA only, and deliberately still `false`.
    ///
    /// AMD does not read this: `AmdEngine::load` parses with `l2_dispatch_ok = true` and then
    /// checks each code object for `plow_l2_place_dispatch_1`, which is strictly stronger than
    /// an operator assertion — a placed blob against an unplaced object is refused by
    /// inspection. Defaulting this to `true` would therefore buy AMD nothing and would remove
    /// the ONLY guard on the CUDA path, where nothing inspects the cubin. `plowc` places
    /// gfx942/gfx950 blobs by default and no other arch, so an NVIDIA blob is placed only when
    /// someone asked for it, and this flag is how they say the cubin can take it.
    #[arg(long = "l2-place-dispatch", env = "PLOW_L2_PLACE_DISPATCH", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub l2_place_dispatch: bool,

    // ──────────────────────────────────────────────────────────────────────────
    // Segmented prefill (sm_90a T9c..T35 campaign; see
    // perf-data/gemma12b-gh200-prefill-campaign.md)
    // ──────────────────────────────────────────────────────────────────────────
    /// Segmented-prefill object dir (interp_sm90a_pfseg/_pfgemm[/_pffa].cubin).
    /// Unset = single-object prefill.
    #[arg(long = "pf-seg-dir", env = "PLOW_PF_SEG_DIR", global = true)]
    pub pf_seg_dir: Option<String>,

    /// Exact-shape BF16 TMA object; the cubin ABI controls eligible packet segments.
    #[arg(
        long = "pf-seg-gemm-small",
        env = "PLOW_PF_SEG_GEMM_SMALL",
        global = true
    )]
    pub pf_seg_gemm_small: Option<String>,

    /// Serve-side segment classing, mirroring the emit-side PLOW_SEG_PURE_GEMM:
    /// "1" = every plain tiled GEMM is GEMM-class, "fp8" = only TMA-mapped fp8
    /// GEMMs (the ws-entry object's sole arm). Must match the blob's emit classing.
    #[arg(long = "pf-seg-pure", env = "PLOW_PF_SEG_PURE", global = true)]
    pub pf_seg_pure: Option<String>,

    /// hd512 flash segments on the dedicated *_pffa object: "1" = hd512 only,
    /// "all" = both head dims (needs an object built PLOW_BUILD_FA_HD256=1 —
    /// the loader refuses a mismatch).
    #[arg(long = "pf-seg-fa512", env = "PLOW_PF_SEG_FA512", global = true)]
    pub pf_seg_fa512: Option<String>,

    /// Route exact packed Gemma HD256/GQA2 BF16 attention to its isolated object.
    #[arg(long = "pf-seg-fa256-gqa2", env = "PLOW_PF_SEG_FA256_GQA2", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub pf_seg_fa256_gqa2: bool,

    /// T35: submit each prefill chunk's segment chain as ONE CUDA graph.
    #[arg(long = "pf-seg-graph", env = "PLOW_PF_SEG_GRAPH", default_value_t = true, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub pf_seg_graph: bool,

    /// Packed prefill runs a KV-shared model's trailing KV-shared layers for the sampled rows
    /// only (`plow_asset::kv_shared_tail`); `false` runs every row through every layer.
    #[arg(long = "pf-shared-tail", env = "PLOW_PF_SHARED_TAIL", hide = true, default_value_t = true, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub pf_shared_tail: bool,

    /// Multi-segment prefill buckets drop the waits and counter bumps a segment launch boundary
    /// already orders (`exec::gpu::segment_gates`).
    #[arg(long = "pf-segment-gates", env = "PLOW_PF_SEGMENT_GATES", hide = true, default_value_t = true, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub pf_segment_gates: bool,

    /// Segment-classing v2 ("1") / q8 variant ("q8").
    #[arg(long = "pf-seg-v2", env = "PLOW_PF_SEG_V2", global = true)]
    pub pf_seg_v2: Option<String>,

    /// Vendor-GEMM attention for the full-attention prefill segments: cuBLASLt
    /// `Q.K^T` and `P.V` around `attn_softmax_sm90a.cubin` (looked up in `--pf-seg-dir`, then the
    /// asset dir). Routed launches run the segment graph pieces around those segments. Unset = on
    /// when that object exists and the KV admission budget left after the route's scratch still
    /// admits every live request at full context; `=1` forces it on, `=0` is the rollback.
    #[arg(long = "pf-attn-gemm", env = "PLOW_PF_ATTN_GEMM", value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub pf_attn_gemm: Option<bool>,

    /// Query rows per score tile of `--pf-attn-gemm` (capped at the widest routed bucket).
    /// Scratch = rows x heads x max_ctx x 2 B.
    #[arg(
        long = "pf-attn-gemm-tile",
        env = "PLOW_PF_ATTN_GEMM_TILE",
        default_value_t = 2048,
        global = true
    )]
    pub pf_attn_gemm_tile: u32,

    /// `--pf-attn-gemm` routes a bucket of at least this many rows, and a launch only when some
    /// request in its pack has at least this many query rows; a pack of short slices keeps its
    /// segment graph, which beats three library launches per request at short lengths
    /// (128-token cells +0.8-4 ms at C1/C4 and +8% at C16 when routed).
    #[arg(
        long = "pf-attn-gemm-min-rows",
        env = "PLOW_PF_ATTN_GEMM_MIN_ROWS",
        default_value_t = 1024,
        global = true
    )]
    pub pf_attn_gemm_min_rows: u32,

    /// `--pf-attn-gemm` keeps the scores in f32 between the GEMM and the softmax (twice the
    /// scratch and score traffic; the bf16 score rounding is what limits the route's numerics).
    #[arg(long = "pf-attn-gemm-s32", env = "PLOW_PF_ATTN_GEMM_S32", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub pf_attn_gemm_s32: bool,

    /// Softmax launch grid of `--pf-attn-gemm`, in blocks per SM (8 fills the SM: one score row
    /// per warp, latency-bound below that; measured 1.33 -> 0.83 ms at 12K KV from 1 to 4).
    #[arg(
        long = "pf-attn-gemm-grid",
        env = "PLOW_PF_ATTN_GEMM_GRID",
        default_value_t = 8,
        global = true
    )]
    pub pf_attn_gemm_grid: u32,

    /// `--pf-attn-gemm` serves every request of a launch with one grouped cuBLASLt call per
    /// GEMM (device-side shapes, one table upload per launch, each shape bucket's algorithm
    /// timed on first use) instead of per-request launches. Served C16 4096-15000 within 1% of
    /// the per-request form, C4 identical: opt-in.
    #[arg(long = "pf-attn-gemm-grouped", env = "PLOW_PF_ATTN_GEMM_GROUPED", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub pf_attn_gemm_grouped: bool,

    /// Run the packet-declared library prefill attention segments (`segment_roles.json`
    /// `library`). `=0` runs their declared native roles instead (A/B and rollback).
    #[arg(long = "pf-attn-library", env = "PLOW_PF_ATTN_LIBRARY", default_value_t = true, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub pf_attn_library: bool,

    /// Diagnostic: per-class wall attribution via one event pair per segment.
    #[arg(long = "pf-seg-time", env = "PLOW_PF_SEG_TIME", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub pf_seg_time: bool,

    /// Per-op attribution: dump block 0's gate/body/signal per opcode after each prefill
    /// chunk and, at slot retire, the decode objects' (needs `-DPLOW_NV_TRACE=1` cubins).
    #[arg(long = "pf-trace-log", env = "PLOW_PF_TRACE_LOG", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub pf_trace_log: bool,

    /// Diagnostic: directory to write a slot's KV into after a prefix attach and at retire
    /// (`GpuEngine::dump_slot_kv`). Unset = none.
    #[arg(
        long = "nv-dump-kv",
        env = "PLOW_NV_DUMP_KV",
        hide = true,
        global = true
    )]
    pub nv_dump_kv: Option<std::path::PathBuf>,

    /// Diagnostic, with `PLOW_NV_DUMP_KV`: `<prompt_len>:<pc>[,<pc>...]`. A packed prefill launch
    /// carrying a request of that prompt length first runs the segment chain up to the segment
    /// holding each prefill instruction `pc` and dumps that request's activation rows, then runs
    /// the whole chain as usual (`GpuEngine::dump_prefill_acts`).
    #[arg(
        long = "nv-dump-act",
        env = "PLOW_NV_DUMP_ACT",
        hide = true,
        global = true
    )]
    pub nv_dump_act: Option<String>,

    /// Diagnostic: name why a decode rung failed ladder normalization (widest-rung fallback).
    #[arg(long = "ladder-debug", env = "PLOW_LADDER_DEBUG", hide = true, default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub ladder_debug: bool,

    /// Per-shape cuBLASLt algorithm table (JSONL, see `device::cuda::lt::StoredAlgo`): each
    /// `(m, n, k)` BF16 shape (single or pair plan) uses the pinned algorithm after
    /// `cublasLtMatmulAlgoCheck` accepts it; a rejected entry falls back to the heuristic plus
    /// load-time timing.
    #[arg(long = "lt-algos", env = "PLOW_LT_ALGOS", global = true)]
    pub lt_algos: Option<String>,

    /// Append every load-time cuBLASLt algorithm selection to this JSONL file — the producer of
    /// a `--lt-algos` table (a build stage with the GPU, or a first serve).
    #[arg(long = "lt-algos-write", env = "PLOW_LT_ALGOS_WRITE", global = true)]
    pub lt_algos_write: Option<String>,

    /// Prefill and routed decode rungs run two adjacent cuBLASLt projections of one input and
    /// shape (k/v, gate/up) as one strided-batch matmul.
    #[arg(long = "lt-pair", env = "PLOW_LT_PAIR", default_value_t = true, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub lt_pair: bool,

    /// Each narrower routed decode rung times its own cuBLASLt algorithms (singles, pairs, fused
    /// q|k|v) instead of reusing the widest rung's. Opt-in per model (a rung's tokens can change
    /// with its algorithm: E4B B=64 digest moves). Veena step_bench ctx 384: B=32/48/64
    /// -4/-5/-3%, digests equal.
    #[arg(long = "lt-rung-algos", env = "PLOW_LT_RUNG_ALGOS", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub lt_rung_algos: bool,

    /// A packet's native block-scaled FP8 decode object serves its declared projections; `=0`
    /// keeps them on cuBLASLt (same-packet A/B).
    #[arg(long = "nv-fp8-block-native", env = "PLOW_NV_FP8_BLOCK_NATIVE", default_value_t = true, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub fp8_block_native: bool,

    /// Prefill FP8 (W8A8 vector-scale) cuBLASLt projections with K at most this run with
    /// `CUBLASLT_MATMUL_DESC_FAST_ACCUM` (wgmma accumulation without periodic FP32 promotion, as
    /// vLLM's CUTLASS FP8 kernels). Unset = off. H100 standalone at M=4096: q 102 -> 88 us,
    /// gate 374 -> 331 us; down (K 15360) unchanged with 2x the rel-L2, hence the K bound.
    /// cuBLASLt decode rungs keep promoted accumulation (no measured gain at B=64).
    #[arg(
        long = "lt-fp8-fast-accum-max-k",
        env = "PLOW_LT_FP8_FAST_ACCUM_MAX_K",
        global = true
    )]
    pub lt_fp8_fast_accum_max_k: Option<u32>,

    /// Prefill light NormResidual+RmsNorm launches of at most this many rows run one block per
    /// row when the segment object supports it (`plow_norm_rms_pf` ABI 2); larger launches keep
    /// one warp per row. 0 = always warp per row.
    #[arg(
        long = "pf-norm-row-blocks",
        env = "PLOW_PF_NORM_ROW_BLOCKS",
        default_value_t = 0,
        global = true
    )]
    pub pf_norm_row_blocks: u32,

    /// A routed decode rung's one-instruction AddNorm / Glu segments run as ordinary launches
    /// of the decode object's light kernel instead of interpreter windows.
    #[arg(long = "decode-light", env = "PLOW_DECODE_LIGHT", default_value_t = true, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub decode_light: bool,

    /// A light attention level that is one hd128 FlashDecode (nsplit 1, merge folded) runs the
    /// streamed body (`plow_<arch>_light_flash`): a producer warp feeds K/V through a smem ring
    /// across the block's items. Bit-identical to the row-group body.
    #[arg(long = "decode-light-flash", env = "PLOW_DECODE_LIGHT_FLASH", default_value_t = true, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub decode_light_flash: bool,

    /// Unified token batch (sm_90a): decode rows riding a packed prefill launch attend through
    /// split-KV flash decode (`plow_<arch>_rider_*` in the decode object) instead of as one-row
    /// requests of the prefill FlashAttention. Arms only when the decode object carries the
    /// rider kernels; `=false` is the rollback.
    #[arg(long = "tb-split-attn", env = "PLOW_TB_SPLIT_ATTN", default_value_t = true, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub tb_split_attn: bool,

    /// Riders attend through the packet's generated flash-decode object (catalog
    /// `gen_flash_decode_v1`, one launch per site) when it carries one at the site's geometry;
    /// `=false` keeps the decode object's `rider_*` split-KV kernels.
    #[arg(long = "tb-gen-decode", env = "PLOW_TB_GEN_DECODE", default_value_t = true, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub tb_gen_decode: bool,

    /// Decode rungs of at least this many rows run each attention pair the packet declares
    /// with the generated decode role (an isolated FlashDecode + FlashMerge) as one launch of
    /// the generated flash-decode object between interpreter windows; narrower rungs, and 0,
    /// run the untouched interpreter pair in one launch. 4: the object wins from four rows on a
    /// packet whose decode rungs are one interpreter launch (Qwen3.8-27B BF16 H100, knob_spec
    /// evidence; 1 measured slower there at one and two rows). The Qwen3.8-27B FP8 H100 packet,
    /// whose projections already split each rung into windows, wins from one row (ctx 4096):
    /// its recipe sets 1.
    #[arg(
        long = "gen-decode-step",
        env = "PLOW_GEN_DECODE_STEP",
        default_value_t = 4,
        global = true
    )]
    pub gen_decode_step: u32,

    /// The generated flash decode's split count is the SM cover alone (it no longer drops with
    /// the step's widest KV length below two tiles per split), so a routed rung's launch
    /// arguments are static and the rung is graph-captured. Off: the split count follows the KV
    /// length and the rung enqueues its chain every step.
    #[arg(long = "gen-decode-pin-nsplit", env = "PLOW_GEN_DECODE_PIN_NSPLIT", default_value_t = true, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub gen_decode_pin_nsplit: bool,

    /// Gemma hd256 light attention levels run `plow_<arch>_light_attn_s` (hd256 bodies only,
    /// two blocks per SM, twice the blocks): E4B B=64/128 ctx 1024 7.63/9.70 -> 7.56/9.54 ms,
    /// digests equal. Off: they run `light_attn`, one block per SM.
    #[arg(long = "decode-light-attn-s", env = "PLOW_DECODE_LIGHT_ATTN_S", default_value_t = true, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub decode_light_attn_s: bool,

    /// A routed decode rung whose unaligned lm_head runs through the light head kernel computes
    /// the greedy argmax there too, and skips the packet's Argmax/ArgmaxFin window.
    #[arg(long = "decode-head-argmax", env = "PLOW_DECODE_HEAD_ARGMAX", default_value_t = true, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub decode_head_argmax: bool,

    /// Counter-free PDL/CUDA-graph execution for speech depth stages when an arch-matched
    /// `interp_<arch>_depth_pdl.cubin` is present beside the packet (`=0` falls back to the
    /// cooperative interpreter).
    #[arg(long = "depth-pdl", env = "PLOW_DEPTH_PDL", default_value_t = true, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub depth_pdl: bool,

    /// Counter-free PDL/CUDA-graph decode for dense BF16/W8A16 speech talkers when an arch-matched
    /// `interp_<arch>_depth_pdl.cubin` is present beside the packet (`=0` falls back to the
    /// cooperative interpreter / cuBLASLt decode rungs).
    #[arg(long = "talker-pdl", env = "PLOW_TALKER_PDL", default_value_t = true, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub talker_pdl: bool,

    /// Hardware Hopper FP8 tensor-core (`mma.m16n8k32.e4m3`) dynamic per-row activation route
    /// for W8A16 speech talker + depth stages at `M >= 3` (`=0` keeps W8A16 BF16 activations).
    #[arg(long = "depth-fp8-tc", env = "PLOW_DEPTH_FP8_TC", default_value_t = true, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub depth_fp8_tc: bool,

    /// The packed compact terminal's lm_head (the pack's gathered last rows) runs as one cuBLASLt
    /// matmul at the terminal's capacity between its gather/norm and argmax windows.
    #[arg(long = "terminal-lt", env = "PLOW_TERMINAL_LT", default_value_t = true, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub terminal_lt: bool,

    /// A prefill bucket's lone RmsNorm / Residual / SiLU Glu segments run as ordinary launches
    /// of the decode object's `plow_<arch>_light_pf` kernel instead of interpreter windows.
    #[arg(long = "prefill-light", env = "PLOW_PREFILL_LIGHT", default_value_t = true, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub prefill_light: bool,

    /// The Qwen3.5 chain's pointwise prefill segments (buckets of >= 1024 rows) run as launches
    /// of the prefill object's `plow_<arch>_light_pf` kernel on this many blocks per SM instead
    /// of interpreter windows. 0 = windows.
    #[arg(
        long = "gdn-light-occ",
        env = "PLOW_GDN_LIGHT_OCC",
        default_value_t = 4,
        global = true
    )]
    pub gdn_light_occ: u32,

    /// A cuBLASLt-routed decode rung's Qwen3.5 pointwise windows (norms, gates, rope) run as
    /// `plow_<arch>_light_pf` launches on the `--gdn-light-occ` grid instead of interpreter
    /// windows (the same block-per-row bodies: the outputs are the window's).
    #[arg(long = "gdn-light-decode", env = "PLOW_GDN_LIGHT_DECODE", default_value_t = true, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub gdn_light_decode: bool,

    /// A routed decode segment [producer -> QuantFp8 in 1x128 groups] (RMSNorm, gated norm,
    /// SiLU Glu, sigmoid gate) runs as one `plow_<arch>_light_quant[_norm]` launch instead of an
    /// interpreter window; needs the object's `plow_light_quant_abi` 1 or 2.
    #[arg(long = "light-quant", env = "PLOW_LIGHT_QUANT", default_value_t = true, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub light_quant: bool,

    /// A packed Qwen3.5 prefill chunk's segments between its per-tick launches (the external GDN
    /// segments, the rider attention) replay as CUDA graph pieces captured once per bucket
    /// (needs `--pf-seg-graph`).
    #[arg(long = "gdn-pf-graph", env = "PLOW_GDN_PF_GRAPH", default_value_t = true, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub gdn_pf_graph: bool,

    /// A routed decode rung's q, k and v projections run as one cuBLASLt matmul when their
    /// weights are contiguous and a light attention launch reads the three outputs.
    #[arg(long = "decode-lt-qkv", env = "PLOW_DECODE_LT_QKV", default_value_t = true, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub decode_lt_qkv: bool,

    /// Serve a packet's `MOE_PREFILL_CUBLASLT` segments (emit `PLOW_EMIT_MOE_PF_LT`) with
    /// cuBLASLt grouped matmuls in every prefill bucket of at least this many rows. Unset = every
    /// bucket that carries them; `0` = the segments run in the interpreter.
    #[arg(long = "moe-pf-lt", env = "PLOW_MOE_PF_LT", global = true)]
    pub moe_pf_lt: Option<u32>,

    /// Serve a packet's `MOE_DECODE_CUBLASLT` segments (emit `PLOW_EMIT_MOE_DEC_LT`) with
    /// cuBLASLt grouped matmuls on every decode rung of at least this many rows. Unset = every
    /// rung that carries them; `0` = the rungs run in the interpreter. A routed rung is a
    /// captured graph, so multistep still enqueues it K times per quantum.
    #[arg(long = "moe-dec-lt", env = "PLOW_MOE_DEC_LT", global = true)]
    pub moe_dec_lt: Option<u32>,
}

impl NvidiaRuntimeConfig {
    /// Smallest prefill bucket `PLOW_MOE_PF_LT` routes, `None` when off. Unset routes every
    /// bucket: only the buckets whose packet declares the segments can be routed at all.
    pub fn moe_pf_lt_min_rows(&self) -> Option<u32> {
        match self.moe_pf_lt {
            Some(0) => None,
            Some(rows) => Some(rows),
            None => Some(1),
        }
    }

    /// Smallest decode rung `PLOW_MOE_DEC_LT` routes, `None` when off. Unset follows the packet:
    /// `packet_min` is the narrowest rung that declares the segments.
    pub fn moe_dec_lt_min_rows(&self, packet_min: Option<u32>) -> Option<u32> {
        match self.moe_dec_lt {
            Some(0) => None,
            Some(rows) => Some(rows),
            None => packet_min,
        }
    }
}

/// A finite number within `lo..=hi`.
fn ranged(s: &str, lo: f64, hi: f64) -> Result<f64, String> {
    match s.trim().parse::<f64>() {
        Ok(v) if (lo..=hi).contains(&v) => Ok(v),
        _ => Err(format!("expected a number in {lo}..={hi}")),
    }
}

impl RuntimeConfig {
    /// The gain control `/v1/listen` runs for a call that asks for one.
    pub fn asr_listen_agc(&self) -> crate::asr::audio_frontend::AgcParams {
        crate::asr::audio_frontend::AgcParams {
            target_db: self.asr_listen_gain_target_dbfs,
            max_db: self.asr_listen_gain_max_db,
            min_db: self.asr_listen_gain_min_db,
            noise_ceiling_db: self.asr_listen_gain_noise_ceiling_dbfs,
        }
    }
}

fn parse_device(s: &str) -> Result<(Option<hwspec::Vendor>, u32), String> {
    crate::serve::placement::parse_dev(s)
}

impl RuntimeConfig {
    /// CUDA ordinals `--devices` names (bare or `nv:`). Empty = every visible CUDA device, unless
    /// only AMD devices were named ([`Self::cuda_closed`]).
    pub fn cuda_devices(&self) -> Vec<u32> {
        self.devices
            .iter()
            .filter(|(v, _)| *v != Some(hwspec::Vendor::Amd))
            .map(|&(_, o)| o)
            .collect()
    }

    /// AMD ordinals `--devices` names (`amd:`). Empty = every visible AMD agent.
    pub fn amd_devices(&self) -> Vec<u32> {
        self.devices
            .iter()
            .filter(|(v, _)| *v == Some(hwspec::Vendor::Amd))
            .map(|&(_, o)| o)
            .collect()
    }

    /// `--devices` names only AMD devices: CUDA is not opened.
    pub fn cuda_closed(&self) -> bool {
        !self.devices.is_empty() && self.cuda_devices().is_empty()
    }

    /// `--devices` names only CUDA devices: HSA is not opened beside CUDA.
    pub fn amd_closed(&self) -> bool {
        !self.devices.is_empty() && self.amd_devices().is_empty()
    }

    /// CUDA prefill rows per tick: `usize::MAX` (the widest launch) unless `--pf-interleave` pins
    /// a nonzero cap.
    pub fn pf_interleave_rows(&self) -> usize {
        match self.pf_interleave.unwrap_or(0) {
            0 => usize::MAX,
            rows => rows as usize,
        }
    }

    /// AMD per-tick prefill row cap. `0`, the default, is read by
    /// `serve::mux::amd_prefill_tick_cap` as uncapped: one tick may admit up to the widest
    /// compiled prefill rung.
    pub fn pf_interleave_amd(&self) -> u32 {
        self.pf_interleave.unwrap_or(0)
    }

    /// `PLOW_PF_HOLD=rows[,ms[,min_decode]]` as `(rows, ms, min_decode)`; unset, empty, `0` or
    /// malformed = off.
    pub fn pf_hold(&self) -> Option<(u32, f64, usize)> {
        parse_pf_hold(self.pf_hold.as_deref()?)
    }

    /// AMD per-rank NUMA-local kernarg ring and host staging (`PLOW_AMD_NUMA_HOST_POOLS`). Unset →
    /// on; `=0` → the single first-CPU-agent placement.
    pub fn amd_numa_host_pools(&self) -> bool {
        self.amd.numa_host_pools.unwrap_or(true)
    }

    /// Size a ragged chunk's sequence-parallel seams by its live rows (`PLOW_AMD_RAGGED_SEAMS`).
    /// Unset → on; `=0` → the seams move the whole bucket whatever the live rows.
    pub fn amd_ragged_seams(&self) -> bool {
        self.amd.ragged_seams.unwrap_or(true)
    }

    /// AMD kernarg ring in the GPU's own VRAM through the large BAR (`PLOW_AMD_KERNARG_VRAM`).
    /// Unset → on; `=0` → the host kernarg pool.
    pub fn amd_kernarg_vram(&self) -> bool {
        self.amd.kernarg_vram.unwrap_or(true)
    }

    /// AMD long-context tail placement floor (`PLOW_AMD_TAIL_SPARSE_CTX`). Unset → 8192
    /// rows; `0` → off. Acts only on packets with a sparse (DSA) prefill rung.
    pub fn amd_tail_sparse_ctx(&self) -> Option<u32> {
        match self.amd.tail_sparse_ctx.unwrap_or(8192) {
            0 => None,
            rows => Some(rows),
        }
    }

    /// AMD serving latency targets (`PLOW_TBT_SLO_MS`, `PLOW_TTFT_SLO_MS`). A non-positive or
    /// non-finite value counts as unset.
    pub fn slo_targets(&self) -> crate::sched::slo::Targets {
        let valid = |v: Option<f64>| v.filter(|ms| ms.is_finite() && *ms > 0.0);
        crate::sched::slo::Targets {
            tbt_ms: valid(self.tbt_slo_ms),
            ttft_ms: valid(self.ttft_slo_ms),
        }
    }

    /// Narrowest decode rung a TP engine selects. Unset → 8: on GLM-5.3 TP8 a lone row on the
    /// native-GEMM rung-8 program decodes in 41.4 ms against 51.9 ms on rung 1, whose one-row GEMVs
    /// run over every workgroup. Single-GPU engines keep the plain ladder.
    pub fn amd_decode_min_rung(&self) -> usize {
        self.amd.decode_min_rung.unwrap_or(8).max(1) as usize
    }

    /// Rotate AMD isolated admission across slots instead of serving the oldest request first.
    /// Only a per-request chunk cap makes rotation meaningful: each turn is one chunk, so the
    /// concurrent prompts share prefill fairly. Without one, admission is FCFS.
    pub fn pf_rotate(&self) -> bool {
        self.pf_chunk != 0
    }

    /// Per-request prefill chunk-row cap with "zero = unbounded" semantics.
    /// 0 → `usize::MAX`, else the configured value.
    pub fn pf_chunk_rows(&self) -> usize {
        if self.pf_chunk == 0 {
            usize::MAX
        } else {
            self.pf_chunk as usize
        }
    }

    /// Adaptive KV output token reservation cap.
    #[inline]
    pub fn kv_reserve_output_tokens(&self) -> usize {
        self.kv_reserve_output_tokens as usize
    }

    /// Soft admission KV output token reservation cap.
    #[inline]
    pub fn kv_soft_reserve_output_tokens(&self) -> usize {
        self.kv_soft_reserve_output_tokens as usize
    }
}

/// AMD / gfx950 runtime knobs.
#[derive(Args, Debug, Clone)]
#[command(next_help_heading = "AMD runtime")]
pub struct AmdRuntimeConfig {
    /// Counter double-buffering (default ON). --no-amd-ctr-dbuf to disable.
    #[arg(long = "amd-ctr-dbuf", env = "PLOW_CTR_DBUF", default_value_t = true, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub ctr_dbuf: bool,

    /// Clear per-slot recurrent state with one device kernel per rank (default ON).
    #[arg(long = "amd-state-clear-device", env = "PLOW_STATE_CLEAR_DEVICE", default_value_t = true, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub state_clear_device: bool,

    /// Load the exact-capability MLA and KDA packed-prefill operator-family objects.
    ///
    /// Unset = automatic: on when the packet carries packed-prefill sibling or token-batch
    /// body programs, off otherwise. When on, a missing family object is a load error naming
    /// the file (never a silent fallback); `=0` is the rollback, `=1` forces the load on a
    /// packet without siblings.
    ///
    /// This flag does NOT gate dense/GQA co-packing, which needs no family object: the dense
    /// consumers are compiled into the ordinary prefill and flash objects
    /// (`PLOW_PACKED_PREFILL_DENSE_CONSUMERS=1` in `scripts/build_gfx942.sh`) and route through
    /// the same interpreter. Dense co-packing needs only two concurrent prefills
    /// and — the binding constraint in practice — a prefill chunk small enough that at least two
    /// of them fit in one compiled prefill rung. It works at TP1 and under TP alike; the TP
    /// engine has its own all-rank `prefill_packed_chunk`. See
    /// `docs/amd/gemma4-31b-mi300x.md`, "Dense packed prefill is unreachable at chunk 8192".
    #[arg(long = "amd-packed-prefill-route", env = "PLOW_PACKED_PREFILL_ROUTE", hide = true, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub packed_prefill_route: Option<bool>,

    /// Spill-isolated KDA-family object for ordinary prefill segments. Set false to disable.
    #[arg(long = "amd-kda-family-route", env = "PLOW_KDA_FAMILY_ROUTE", default_value_t = true, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub kda_family_route: bool,

    /// Global-queue scheduler. "0" = static per-block-stream, "1" = GQ.
    #[arg(long = "amd-global-queue", env = "PLOW_GLOBAL_QUEUE", global = true)]
    pub global_queue: Option<String>,

    /// Force the static scheduler: `both` (also `1`/`true`), `decode` or `prefill`. Unset
    /// keeps the global queue wherever the blob carries its appendix.
    #[arg(long = "amd-static", env = "PLOW_STATIC", value_parser = clap::builder::PossibleValuesParser::new(["both", "1", "true", "decode", "prefill"]), require_equals = true, num_args = 0..=1, default_missing_value = "both", global = true)]
    pub static_sched: Option<String>,

    /// Segment enqueue/drain windowing. --no-amd-seg-window to disable.
    #[arg(long = "amd-seg-window", env = "PLOW_SEG_WINDOW", default_value_t = true, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub seg_window: bool,

    /// Enqueue prefill segments in segment-major rank order and drain once per chunk.
    #[arg(long = "amd-tp-prefill-segment-major", env = "PLOW_TP_PREFILL_SEGMENT_MAJOR", default_value_t = true, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub tp_prefill_segment_major: bool,

    /// Packed (multi-prompt / mixed) prefill chunks enqueue every segment on every rank and
    /// drain once, as isolated chunks do under `PLOW_TP_PREFILL_SEGMENT_MAJOR`; off = a host
    /// drain after every segment.
    #[arg(long = "amd-packed-seg-major", env = "PLOW_AMD_PACKED_SEG_MAJOR", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub packed_seg_major: bool,
    /// A packed prefill launch runs a packet's marked lean KDA chunk segments (intra wave-item,
    /// lean Wu, register-state/key-fed carry; `PLOW_GLM53_PACKED_LEAN_KDA` emits them) as the
    /// single-sequence objects once per span when every span has >= 512 rows; `=0` keeps the
    /// packed interpreter arms. Bit-identical: the objects match the interpreter arms.
    #[arg(long = "amd-packed-lean-kda", env = "PLOW_AMD_PACKED_LEAN_KDA", default_value_t = true, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub packed_lean_kda: bool,
    /// Packed lean KDA segments run every span in ONE dispatch (the `*_spans_gfx950.elf`
    /// objects) instead of one barrier-separated launch per span, so the spans' chunk carries
    /// run side by side. Missing objects fall back to per-span launches.
    #[arg(long = "amd-packed-lean-kda-batch", env = "PLOW_AMD_PACKED_LEAN_KDA_BATCH", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub packed_lean_kda_batch: bool,
    /// The packed KDA family object built with PLOW_PACKED_KDA_PAR (`interp_packed_kda_par.elf`):
    /// one-row spans (decode riders) run as a flat (span, channel) item space.
    #[arg(long = "amd-packed-kda-par", env = "PLOW_AMD_PACKED_KDA_PAR", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub packed_kda_par: bool,
    /// The prompts a packed prefill launch finishes take their prefix-cache state snapshots
    /// behind one completion wait per rank instead of one per prompt; `=0` restores per-prompt.
    #[arg(long = "amd-packed-snap-batch", env = "PLOW_AMD_PACKED_SNAP_BATCH", default_value_t = true, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub packed_snap_batch: bool,
    /// Prefix-cache state snapshots run as one queue-ordered copy dispatch
    /// (`copy_pairs_gfx950.elf`) instead of ~300 DMA copies per prompt behind a host wait.
    #[arg(long = "amd-snap-kernel", env = "PLOW_AMD_SNAP_KERNEL", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub snap_kernel: bool,

    /// A planned prefill pack filling less than 3/4 of its rung runs as packs that each fit the
    /// next narrower rung (four 1024-row chunks: two 2048 packs, not one half-empty 8192 pack).
    #[arg(long = "amd-pack-fill", env = "PLOW_AMD_PACK_FILL", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub pack_fill: bool,

    /// Decode rows ride a packed prefill launch (`PLOW_AMD_MIXED_PACK`) only while at most this
    /// many rows decode; more step as a separate decode launch. Unset = no cap.
    #[arg(
        long = "amd-mixed-ride-max",
        env = "PLOW_AMD_MIXED_RIDE_MAX",
        global = true
    )]
    pub mixed_ride_max: Option<u32>,

    /// Packed launches run their leading one-row spans (decode riders) through the decode KDA
    /// chain (`kda_rider_gfx950.elf`, one workgroup per rider and head) instead of the packed
    /// BT64 chunk arms, which walk every span on every workgroup.
    #[arg(long = "amd-rider-kda", env = "PLOW_AMD_RIDER_KDA", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub rider_kda: bool,
    /// The pack decode rows ride fills its row budget less the riders: the oldest planned chunk
    /// that does not fit is cut to the gap instead of the pack running short.
    #[arg(long = "amd-ride-fill", env = "PLOW_AMD_RIDE_FILL", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub ride_fill: bool,

    /// Per-segment all-rank barrier timing for prefill (diagnostic; disables segment-major).
    #[arg(long = "amd-prefill-seg-timing", env = "PLOW_PREFILL_SEG_TIMING", hide = true, default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub prefill_seg_timing: bool,

    /// Skip a GLM sparse prefill program's `IndexUnionPf` segments while the native sparse
    /// attention route is active (prior >= 2047): that route gathers `iidx_pf`, so the union
    /// table is unread. Default on (checkpoint P, perf-certs/rt.union_skip.json); `=0` is the
    /// rollback.
    #[arg(long = "amd-union-skip", env = "PLOW_AMD_UNION_SKIP", default_value_t = true, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub union_skip: bool,

    /// Launch the TP indexer's threshold selection (`plow_dsa_tp_select_thr`: the same top-k set in
    /// two row scans instead of five). Needs `dsa_tp_adapter_gfx942.elf` built with
    /// `-DPLOW_DSA_TP_SELECT_THR=1`; the load fails by name otherwise. Off by default.
    #[arg(long = "amd-dsa-select-threshold", env = "PLOW_DSA_SELECT_THRESHOLD", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub dsa_select_threshold: bool,

    /// Write `--trace-raw` output for every TP rank (`<path>.rk<N>`), not only rank 0.
    #[arg(long = "amd-trace-allranks", env = "PLOW_TRACE_ALLRANKS", hide = true, default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub trace_allranks: bool,

    /// Persistent workgroup count for the f32-mix AttnRes object (sweep override).
    #[arg(
        long = "amd-attnres-f32mix-grid",
        env = "PLOW_ATTNRES_F32MIX_GRID",
        hide = true,
        global = true
    )]
    pub attnres_f32mix_grid: Option<u32>,

    /// Per-segment prefill launch geometry (`exec/amd/seg_geom.rs`): `[T<rows>:]<family|s<i>>=g<grid>[+alt]`.
    #[arg(
        long = "amd-seg-geom",
        env = "PLOW_SEG_GEOM",
        hide = true,
        global = true
    )]
    pub seg_geom: Option<String>,

    /// Directory of alternate prefill/flash interpreter objects for `PLOW_SEG_GEOM` `alt` segments.
    #[arg(
        long = "amd-seg-alt-dir",
        env = "PLOW_SEG_ALT_DIR",
        hide = true,
        global = true
    )]
    pub seg_alt_dir: Option<std::path::PathBuf>,

    /// Audited extra resident bytes per rank a replicated-input MoE EP packet may claim.
    #[arg(
        long = "amd-moe-prefill-ep-max-extra-bytes",
        env = "PLOW_MOE_PREFILL_EP_MAX_EXTRA_BYTES",
        hide = true,
        global = true
    )]
    pub moe_prefill_ep_max_extra_bytes: Option<u64>,

    /// Graph-derived spill-isolated prefill phase objects with one prebuilt AQL replay per rank.
    /// Default off until an exact full-network gate demonstrates a device-time win.
    #[arg(long = "amd-phase-objects", env = "PLOW_PHASE_OBJECTS", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub phase_objects: bool,

    /// Serve this context bound instead of the one the packet was emitted at.
    ///
    /// The emitted `ctx` is a CEILING: it sizes the KV caches and every cache
    /// stride, so a packet emitted at 81920 with a decode ladder topping at 32
    /// holds 135 GiB of latent cache per rank whether or not anyone sends an
    /// 80k prompt. This re-declares the ctx-scaled tensors and rewrites the
    /// strides at load, which is the packet `plowc` would have written at this
    /// bound — so ONE packet serves 8k and 70k and the two stacks are the same
    /// artifact. Values at or above the emitted ceiling are a no-op.
    ///
    /// See `exec::ctx_bound` for what stays at the ceiling (the emitter's
    /// policy terms, which saturate from 16384 up) and what is refused.
    #[arg(long = "live-ctx", env = "PLOW_LIVE_CTX", global = true)]
    pub live_ctx: Option<u32>,

    /// Per-model live bound, `<served name>=<ctx>[,...]`, over `--live-ctx`: co-served models
    /// size their KV apart (an ASR and a TTS packet at 1024 next to an LLM at its ceiling).
    #[arg(long = "live-ctx-models", env = "PLOW_LIVE_CTX_MODELS", global = true)]
    pub live_ctx_models: Option<String>,

    /// Fraction of the free-after-load device memory the mux may commit to admitted
    /// sequences' KV. Below 1.0 so transient prefill workspaces and allocator fragmentation
    /// are not competing with a budget that already counts every byte. `0` disables the
    /// KV-capacity gate and admits on free slots alone, which is what crashed 20x70k.
    #[arg(long = "kv-admit-headroom", env = "PLOW_KV_ADMIT_HEADROOM", default_value_t = 0.9, value_parser = clap::value_parser!(f64), global = true)]
    pub kv_admit_headroom: f64,

    /// Caps the KV admission budget so the process, KV fully admitted, holds at most this
    /// fraction of device memory (vLLM's `--gpu-memory-utilization`). 0 = uncapped.
    #[arg(long = "kv-mem-util", env = "PLOW_KV_MEM_UTIL", default_value_t = 0.0, value_parser = clap::value_parser!(f64), global = true)]
    pub kv_mem_util: f64,

    /// VMM-backed KV on ROCr. Automatic when a flat tensor slab cannot fit;
    /// an explicit true/false forces the route (requires hsa_amd_vmem_*).
    #[arg(long = "amd-vmm-kv", env = "PLOW_VMM_KV", value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub vmm_kv: Option<bool>,

    /// Map the KV block after a prefill chunk's last row while the chunk drains, so the
    /// decode that follows never maps on the engine thread (`PLOW_KV_MAP_AHEAD=0` disables).
    #[arg(long = "amd-kv-map-ahead", env = "PLOW_KV_MAP_AHEAD", default_value_t = true, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub kv_map_ahead: bool,

    /// While a prefill chunk drains, also map the KV rows of the same prompt's NEXT chunk, so
    /// that chunk's `prefill_prepare` maps nothing on the engine thread.
    #[arg(long = "amd-kv-map-next-chunk", env = "PLOW_KV_MAP_NEXT_CHUNK", default_value_t = true, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub kv_map_next_chunk: bool,

    /// Run a completed chunk's shared-prefix publish (snapshot allocation and copy) in the next
    /// GPU drain window, the following chunk's or decode's, instead of before the decode.
    #[arg(long = "amd-publish-defer", env = "PLOW_AMD_PUBLISH_DEFER", default_value_t = true, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub publish_defer: bool,

    /// Drain with a blocked (interrupt-backed) wait on the queue's completion signal instead of
    /// busy-polling it, so the host core stops contending for the line the GPU decrements once
    /// per dispatch. GLM-5.3-Flash TP8 MI350X: prefill 8k median 293 -> 272 ms (the ~18 ms
    /// stall in a third of busy-polled chunks is gone), decode r1/b32/b128 -3%. `=0` rolls back.
    #[arg(long = "amd-hsa-drain-blocked", env = "PLOW_HSA_DRAIN_BLOCKED", default_value_t = true, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub hsa_drain_blocked: bool,

    /// Seconds a queue drain may wait before it fails with the queue indices and the counting
    /// signal named, instead of hanging the engine thread on a wedged dispatch. `0` waits forever.
    #[arg(
        long = "amd-hang-timeout-s",
        env = "PLOW_AMD_HANG_TIMEOUT_S",
        default_value_t = 300,
        global = true
    )]
    pub hang_timeout_s: u64,

    /// Where the AMD engine thread runs: `auto` pins it to the CPU socket holding rank 0's GPU
    /// (from the device's sysfs NUMA node), `off` leaves it to the scheduler, or a CPU list
    /// such as `72-95,264-287`.
    #[arg(
        long = "amd-engine-affinity",
        env = "PLOW_AMD_ENGINE_AFFINITY",
        default_value = "auto",
        global = true
    )]
    pub engine_affinity: String,

    /// Share completed MLA prefixes through ROCr VMM (auto on supported gfx942 packets).
    #[arg(long = "amd-shared-prefix", env = "PLOW_AMD_SHARED_PREFIX", value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub shared_prefix: Option<bool>,

    /// VMM block size for AMD KV (MiB).
    /// Upload-ring pipeline depth. Values above one are experimental on ROCm:
    /// concurrent copies into one large allocation fault on current gfx950 drivers.
    #[arg(
        long = "amd-upload-slots",
        env = "PLOW_UPLOAD_SLOTS",
        default_value_t = 1,
        global = true
    )]
    pub upload_slots: u32,

    /// Accept oversubscribed grid (blob.n_cu > device CUs).
    #[arg(long = "amd-oversub", env = "PLOW_OVERSUB", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub oversub: bool,

    /// Shared (vs per-rank) checkpoint mapping across TP ranks.
    #[arg(long = "amd-share-ckpt", env = "PLOW_SHARE_CKPT", default_value_t = true, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub share_ckpt: bool,

    /// Cross-rank agreement interval (every Nth step).
    #[arg(
        long = "amd-tp-agree-every",
        env = "PLOW_TP_AGREE_EVERY",
        default_value_t = 1,
        global = true
    )]
    pub tp_agree_every: u32,

    /// Disable redundant-rank audit (for timing runs).
    #[arg(long = "amd-tp-no-audit", env = "PLOW_TP_NO_AUDIT", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub tp_no_audit: bool,

    /// Read the TP counter audit through host-mapped large BAR memory.
    #[arg(long = "amd-tp-audit-direct", env = "PLOW_TP_AUDIT_DIRECT", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub tp_audit_direct: bool,

    /// Compact the exact TP counter audit on device, then read one status word per rank.
    #[arg(long = "amd-tp-audit-compact", env = "PLOW_TP_AUDIT_COMPACT", default_value_t = true, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub tp_audit_compact: bool,

    /// Bytes per tagged one-shot XReduce slot; must equal the decode object's
    /// `PLOW_XR_TAG_SLOT_BYTES` (a non-default object exports `plow_xr_tag_slot_<N>`).
    #[arg(
        long = "amd-xr-tag-slot",
        env = "PLOW_XR_TAG_SLOT",
        default_value_t = 20480,
        global = true
    )]
    pub xr_tag_slot: u32,

    /// Read each TP prefill chunk's exact counter audit and the collectives' status word with one
    /// pinned D2H copy per rank. Same gates, same expectations. Takes precedence over
    /// `--amd-tp-prefill-audit-direct`.
    #[arg(long = "amd-tp-prefill-audit-pinned", env = "PLOW_TP_PREFILL_AUDIT_PINNED", default_value_t = true, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub tp_prefill_audit_pinned: bool,

    /// Override prefill pad/launch-rows tradeoff.
    #[arg(long = "amd-launch-rows", env = "PLOW_LAUNCH_ROWS", global = true)]
    pub launch_rows: Option<u32>,

    /// Unified token batch: restrict bucket selection to one compiled row count.
    ///
    /// An ATTRIBUTION knob, not a tuning one. The route is confined to buckets with
    /// `nsplit == 1`, so for a given prompt it may run a different rung from the ordinary
    /// route — which means a differing greedy token has two candidate causes at once, the
    /// packing and the reduction order. Pinning the rung holds the packing fixed and moves
    /// only the second.
    #[arg(
        long = "amd-token-batch-rows",
        env = "PLOW_TOKEN_BATCH_ROWS",
        global = true
    )]
    pub token_batch_rows: Option<u32>,

    /// Expert: narrowest decode rung a serving engine admits; `1` = no floor. A TP engine reads
    /// it through `RuntimeConfig::amd_decode_min_rung`, which supplies its default of 8.
    #[arg(
        long = "decode-min-rung",
        env = "PLOW_DECODE_MIN_RUNG",
        hide = true,
        global = true
    )]
    pub decode_min_rung: Option<u32>,

    /// Prior-context floor (rows) above which a request's DENSE final chunk is planned into
    /// the sparse (DSA) prefill bucket instead of the smallest bucket that holds it; `0` = off
    /// (the tail stays in the smallest bucket). Read through `RuntimeConfig::amd_tail_sparse_ctx`,
    /// which supplies the default. See `serve::engine::retarget_dense_tail`.
    #[arg(
        long = "amd-tail-sparse-ctx",
        env = "PLOW_AMD_TAIL_SPARSE_CTX",
        global = true
    )]
    pub tail_sparse_ctx: Option<u32>,

    /// DSA sparse prefill chunk floor: a chunk on the sparse prefill rung whose context end
    /// (`c0 + clen`) is at most this many tokens skips the indexer selection and runs the dense
    /// flash. Unset = every chunk of the sparse rung is sparse.
    #[arg(long = "dsa-pf-min-ctx", env = "PLOW_DSA_PF_MIN_CTX", global = true)]
    pub dsa_pf_min_ctx: Option<u32>,

    /// With the tail-sparse floor: the dense final chunk moves only when `prior x tail rows` (the
    /// query-key pairs its dense attention scores) reaches this many; unset = no pair floor.
    #[arg(
        long = "amd-tail-sparse-min-pairs",
        env = "PLOW_AMD_TAIL_SPARSE_MIN_PAIRS",
        global = true
    )]
    pub tail_sparse_min_pairs: Option<u32>,

    /// Unified token batch: keep the WIDE dense-GEMM rungs plowc chose per shape.
    ///
    /// The token-batch object is the mixed object's shape, and at four waves the fused-GLU
    /// epilogue's `SN == 2` pins `GM_BN` to 128 — so its plain `Gemm` body is one tile for every
    /// projection. The synthesizer collapses `GemmWide` (128x256) and `GemmC5` (192x256) onto
    /// `Gemm`, which throws away the per-shape choice plowc measured. With this on the two wide
    /// opcodes survive synthesis; they are separate instantiations already compiled into the
    /// object, and only the token-batch route may ask for them (the mixed route splits every
    /// projection into a decode GEMV band and a prefill GEMM band, which the wide arms have no
    /// form of).
    #[arg(long = "amd-token-batch-wide-tiles", env = "PLOW_TOKEN_BATCH_WIDE", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub token_batch_wide_tiles: bool,

    /// RAGGED-M prefill: cover a prompt in the FEWEST launches and run the last
    /// chunk at its real row count instead of its padded bucket width.
    ///
    /// **Default ON since the facts gate.** `PLOW_RAGGED_CHUNK=0` restores the
    /// padding-vs-launch DP byte-identically and is the control arm for any A/B
    /// in this area — an arm that merely omits the flag is no longer a control.
    ///
    /// What landing it accepts, stated plainly: **57.8% of prompt LENGTHS produce
    /// different long-form wording than they did**, diverging ~11% into the
    /// answer. That is large, and the reasons it is acceptable are measured, not
    /// assumed: an identical plan gives byte-identical text (62/62); the
    /// determinant is the LAST chunk's executed row count, so this DELETES the
    /// narrow-tail numeric regime rather than adding one, moving prompts into the
    /// wide-chunk regime every on-rung prompt already used; and the quality gate
    /// that had been missing now exists, was proven able to fail, and passed —
    /// `perf-data/probes/facts_gate.py`,
    /// `perf-data/plow-gfx942/glm52-facts-gate.md`.
    ///
    /// ON, the last chunk's bucket is the smallest one that COVERS the remainder
    /// (rather than the cheapest padded cover of it) and every prefill row-count
    /// operand is rewritten from the bucket width to the chunk's real length, so
    /// the padding costs nothing. That is what removes the tail launch a prompt
    /// one token past a bucket used to pay -- measured -239 ms at 4097 tokens.
    /// See `exec::amd::rebase_chunk_rows` and
    /// `perf-data/plow-gfx942/glm52-ragged-tail-chunk.md`.
    ///
    /// The engine REFUSES to serve a packet whose prefill collectives are
    /// row-banded (`PLOW_GLM_XR_BAND`) under this flag rather than half-applying
    /// the shrink.
    ///
    /// On the CUDA engine the same flag drives the MoE RAGGED TAIL only
    /// (`GpuEngine::patch_moe_rows`): the Gemma MoE prefill row operands follow the
    /// launch's real rows while the dense ops keep the bucket width, because their
    /// cuBLASLt plans are shape-static. Bucket choice is unchanged there.
    #[arg(long = "amd-ragged-chunk", env = "PLOW_RAGGED_CHUNK", hide = true, default_value_t = true, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub ragged_chunk: bool,

    /// Size a ragged chunk's sequence-parallel seams (`PLOW_GLM_SEQ_PAR`) by its live rows
    /// instead of the bucket: each rank's band becomes `ceil(live / tp)` rows, the
    /// reduce-scatter / all-gather move `tp * band` rows, and the band views are rebound per
    /// chunk. Only acts under `PLOW_RAGGED_CHUNK` on a packet that carries the seams. Read through
    /// `RuntimeConfig::amd_ragged_seams`, which supplies the default (on); `=0` is the rollback.
    #[arg(long = "amd-ragged-seams", env = "PLOW_AMD_RAGGED_SEAMS", hide = true, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub ragged_seams: Option<bool>,

    /// Track the MLA decode's KV-split count from the LIVE `kv_len` instead of
    /// the `max_ctx` the emitter baked it from.
    ///
    /// `devgen::mla::glm_nsplit` sizes `nsplit` for the top of the range a blob
    /// serves, so one blob runs ONE split count at every context — a 32768-max-ctx
    /// server blob runs `ns=64` at live 1024 where the measured chain optimum is
    /// 16. The kernel takes `nsplit` as a runtime argument, so this patches the
    /// flash's and the merge's `i[4]` per step (in practice a handful of times per
    /// generation — the live value is a step function of `kv_len`) and changes no
    /// dispatch, buffer or counter. See `exec::kvrow::mla_live_nsplit`.
    ///
    /// Opt-in: a different partition reassociates the online-softmax merge, so
    /// this is a numerics-visible policy change and not a free win. It is inert on
    /// any packet that is not a plain dense MLA decode (the DSA gather arm splits
    /// over selected rows, not the KV window).
    #[arg(long = "mla-ns-live", env = "PLOW_MLA_NS_LIVE", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub mla_ns_live: bool,

    /// Experimental BF16 persistent MLA work-map reuse within one ordered decode replay.
    #[arg(long = "mla-bf16-metadata-hoist", env = "PLOW_MLA_BF16_METADATA_HOIST", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub mla_bf16_metadata_hoist: bool,

    /// Run the dense-exact decode rung of a `PLOW_GLM_DECODE_DENSE_EXACT` packet instead of the
    /// DSA rung of the same width on TP steps where every advanced row holds at most the
    /// selection width of keys (the selection would keep all of them). Not bit-identical: the
    /// selection order reassociates the softmax.
    #[arg(long = "amd-decode-dense-exact", env = "PLOW_AMD_DECODE_DENSE_EXACT", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub amd_decode_dense_exact: bool,

    /// With `PLOW_AMD_DECODE_DENSE_EXACT`: run the dense twin while every advanced row holds at
    /// most this many keys (raised to the selection width), on every rung that has a twin.
    #[arg(
        long = "amd-decode-dense-max-ctx",
        env = "PLOW_AMD_DECODE_DENSE_MAX_CTX",
        global = true
    )]
    pub amd_decode_dense_max_ctx: Option<u32>,

    /// Diagnostic: restrict every rank's AQL queue to a CU subset (`N` = N CUs strided evenly,
    /// `^N` = the complement). Grids sized to the full chip deadlock persistent objects.
    #[arg(long = "amd-cu-mask", env = "PLOW_AMD_CU_MASK", global = true)]
    pub cu_mask: Option<String>,

    /// hsaco directory override. Default: <assets>/hsaco.
    ///
    /// The clap **id** and **long** are both `rt-hsaco`, not `hsaco`. A
    /// `global = true` arg is propagated into every subcommand, so sharing an id
    /// with `amd-bench`'s own `--hsaco` (a required `PathBuf` where this is an
    /// `Option<String>`) made clap hold two definitions under one id and PANIC on
    /// the type downcast — "Mismatch between definition and access of hsaco" —
    /// on EVERY `amd-bench` invocation in the tree (every script under scripts/
    /// that benches a blob). `checkpoint` above had the same collision. The
    /// `rt-` prefix is the convention the other globals here already use.
    #[arg(id = "rt_hsaco", long = "rt-hsaco", env = "PLOW_HSACO", global = true)]
    pub hsaco: Option<String>,

    /// fp8 checkpoint directory.
    #[arg(long = "fp8-dir", env = "PLOW_FP8_DIR", global = true)]
    pub fp8_dir: Option<String>,

    /// Raw trace output path (per-packet timeline).
    #[arg(long = "trace-raw", env = "PLOW_TRACE_RAW", global = true)]
    pub trace_raw: Option<String>,

    /// Directory for per-tick rank-0 counter snapshots (diagnostic).
    #[arg(
        long = "amd-ctr-snap",
        env = "PLOW_CTR_SNAP",
        hide = true,
        global = true
    )]
    pub ctr_snap: Option<String>,

    /// Directory for per-tick tensor snapshots (diagnostic).
    #[arg(
        long = "amd-tens-snap",
        env = "PLOW_TENS_SNAP",
        hide = true,
        global = true
    )]
    pub tens_snap: Option<String>,

    /// Comma-separated named tensors captured by `--amd-tens-snap`.
    #[arg(
        long = "amd-snap-tensors",
        env = "PLOW_SNAP_TENSORS",
        hide = true,
        global = true
    )]
    pub snap_tensors: Option<String>,

    /// Sequence slot captured by `--amd-tens-snap`.
    #[arg(
        long = "amd-snap-slot",
        env = "PLOW_SNAP_SLOT",
        default_value_t = 5,
        hide = true,
        global = true
    )]
    pub snap_slot: usize,

    /// Additional decode-object tiers: `dir:max[,dir:max]`, or one legacy dir.
    #[arg(long = "amd-hsaco-lowrung", env = "PLOW_HSACO_LOWRUNG", global = true)]
    pub hsaco_lowrung: Option<String>,

    /// Route `FlashMlaPrefill` segments onto a 4-wave V2 object. On gfx950 a pure dense
    /// bf16 segment prefers the dedicated scratch-free V2+SV object; the general flash
    /// object is the capability-checked fallback. Set false only to run legacy blobs.
    ///
    /// SERVE-TIME AND LOAD-BEARING, not a tuning knob: a `PLOW_GLM_OFOLD=1` blob
    /// is REFUSED without it, because on the 8-wave kernel that blob leaves
    /// unnormalized f32 partials for the fused GEMM to read as bf16 — finite,
    /// fluent, and wrong. Enabled by default for production AMD packets.
    #[arg(long = "amd-mla-pf-v2", env = "PLOW_MLA_PF_V2", default_value_t = true, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub mla_pf_v2: bool,

    /// Use the qualified gfx942 sparse MLA assembly object at isolated prefill boundaries.
    #[arg(long = "amd-mla-pf-aiter", env = "PLOW_MLA_PF_AITER", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub mla_pf_aiter: bool,

    /// Run eligible NoPE bf16 MLA flash-prefill segments on the dedicated gfx950 object
    /// `mla_pf_dense_gfx950.elf` (built with `PLOW_MLA_PF_DENSE=1`). Not bit-identical to the
    /// interpreter flash; a missing object is a load error.
    #[arg(long = "amd-mla-pf-dense", env = "PLOW_MLA_PF_DENSE", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub mla_pf_dense: bool,

    /// Sequence-split the key-fed KDA carry into at most this many segments (0 = off): the
    /// segments run in parallel from zero / identity states and a combine + output-fix pass
    /// restores the serial recurrence (`kda_chunk_carry_split_gfx950.elf`). Segments are at least
    /// 1024 tokens. Not bit-identical to the serial carry.
    #[arg(
        long = "amd-kda-carry-split",
        env = "PLOW_KDA_CARRY_SPLIT",
        default_value_t = 0,
        global = true
    )]
    pub kda_carry_split: u32,

    /// Run a packed binding's per-span key-fed KDA carries that are not split as one launch per
    /// 16 spans (`kda_chunk_carry_multi_gfx950.elf`)
    /// instead of one 64-workgroup launch per span. Bit-identical per span.
    #[arg(long = "amd-kda-carry-multi", env = "PLOW_KDA_CARRY_MULTI", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub kda_carry_multi: bool,

    /// Split a sparse-rung prefill chunk that starts below 2047 prior keys: rows holding all 2048
    /// causal keys take the AITER sparse route, the earlier rows the interpreter gather arm.
    /// Default on (checkpoint P, perf-certs/rt.mla_pf_row_split.json); `=0` is the rollback.
    #[arg(long = "amd-mla-pf-row-split", env = "PLOW_MLA_PF_ROW_SPLIT", default_value_t = true, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub mla_pf_row_split: bool,

    /// With `PLOW_MLA_PF_ROW_SPLIT`: the rows below the cut (fewer than 2048 causal keys) run the
    /// AITER kernel too, over a ragged identity CSR, instead of the interpreter gather arm.
    /// Default on (checkpoint P, perf-certs/rt.mla_pf_row_split_native_lo.json); `=0` is the rollback.
    #[arg(long = "amd-mla-pf-row-split-native-lo", env = "PLOW_MLA_PF_ROW_SPLIT_NATIVE_LO", default_value_t = true, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub mla_pf_row_split_native_lo: bool,

    /// gfx950: run each group of a `GemmGroupPf` segment (the KDA fused in-projection) as its own
    /// pinned hipBLASLt launch (`glm_lt_gfx950.elf`) instead of `plow_gemm_group_pf_gfx950`.
    #[arg(long = "amd-gemm-group-lt", env = "PLOW_AMD_GEMM_GROUP_LT", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub gemm_group_lt: bool,

    /// Run native GLM MoE prefill rows >= 1024 on AITER's 64-row persistent tile
    /// (`..._psx_64x256.co`), the object its GLM-5 gfx942 tuning selects there.
    /// Unset = on when the object dir carries the pinned object and a tile64-marked
    /// adapter; `=1` requires them; `=0` keeps the 32x256 object at every rung.
    #[arg(long = "amd-moe-aiter-tile64", env = "PLOW_MOE_AITER_TILE64", value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub moe_aiter_tile64: Option<bool>,

    /// Launch the sorted AITER MoE blocks of the 32x256 object in XCD-swizzled order: the
    /// consecutive blocks of one expert sit 8 positions apart so they run concurrently on one
    /// XCD and share its L2 for the expert's weights (the 64-row psx object remaps workgroups
    /// itself). Unset = on when the adapter carries `plow_moe_aiter_swizzle_abi_1`; `=1`
    /// requires it; `=0` keeps the sorted order.
    #[arg(long = "amd-moe-aiter-xcd", env = "PLOW_MOE_AITER_XCD", value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub moe_aiter_xcd: Option<bool>,

    /// Prequantize sorted MXFP4 MoE stage-1 activations once and reuse them across N tiles.
    #[arg(long = "amd-moe-stage1-a4-reuse", env = "PLOW_MOE_STAGE1_A4_REUSE", default_value_t = true, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub moe_stage1_a4_reuse: bool,

    /// Run isolated block-fp8 grouped-MoE prefill GLU / down segments on the
    /// dedicated `moe_fp8_pf_gfx950.elf` object (bit-identical). `=0` runs them on the interpreter.
    #[arg(long = "amd-moe-fp8-pf", env = "PLOW_MOE_FP8_PF", default_value_t = true, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub moe_fp8_pf: bool,

    /// PLOW_MOE_W8A8_DEC segments run GLU + DOWN as ONE launch (`plow_moe_w8a8_dec_pair`, DOWN
    /// items wait on per-half GLU counters) instead of two. Same bodies: bit-identical.
    #[arg(long = "amd-moe-w8a8-dec-fused", env = "PLOW_MOE_W8A8_DEC_FUSED", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub moe_w8a8_dec_fused: bool,

    /// Download rank 0's copy of act tensors after the prefill/step:
    /// `name:path[,name:path...]`. A measurement instrument, not a serving path.
    #[arg(long = "amd-dump-act", env = "PLOW_DUMP_ACT", global = true)]
    pub dump_act: Option<String>,

    /// Allocate each rank's kernarg ring and fine-grained host staging from the CPU agent nearest
    /// its GPU (`HSA_AMD_AGENT_INFO_NEAREST_CPU`) instead of the first CPU agent, so a GPU on the
    /// far socket reads its kernargs from local memory. `=0` = the single-agent placement. Read
    /// through `RuntimeConfig::amd_numa_host_pools`, which supplies the default (on).
    #[arg(long = "amd-numa-host-pools", env = "PLOW_AMD_NUMA_HOST_POOLS", value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub numa_host_pools: Option<bool>,

    /// Put each rank's kernarg ring in its own GPU's VRAM through the large-BAR host mapping, so
    /// the GPU reads kernargs locally with no host-cache snoop; host stores are posted and are
    /// made visible (CLR's `DeviceKernelArgsReadback`) before the packet header is published.
    /// Falls back to the host kernarg pool when the BAR cannot map it. `=0` = host kernarg ring.
    /// Read through `RuntimeConfig::amd_kernarg_vram`, which supplies the default (on).
    #[arg(long = "amd-kernarg-vram", env = "PLOW_AMD_KERNARG_VRAM", value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub kernarg_vram: Option<bool>,
    /// Deferred AQL chains carry the queue completion signal on their last packet only (the
    /// barrier bit orders every earlier packet before it), not on every dispatch.
    #[arg(long = "amd-tail-signal", env = "PLOW_AMD_TAIL_SIGNAL", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub tail_signal: bool,
    /// Deferred AQL chains read the VRAM kernarg BAR back once at commit (the chain's last slot)
    /// instead of once per packet.
    #[arg(long = "amd-karg-chain-flush", env = "PLOW_AMD_KARG_CHAIN_FLUSH", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub karg_chain_flush: bool,
    /// Decode hipBLASLt segments that neither read nor write an output of the GEMM segments
    /// queued since the last barrier packet drop the AQL barrier bit, so independent projections
    /// of one layer run concurrently.
    #[arg(long = "amd-lt-concurrent", env = "PLOW_AMD_LT_CONCURRENT", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub lt_concurrent: bool,
    /// Diagnostic: gfx950 hipBLASLt kernel (index into `glm_lt_gfx950.json`) of the GLM-5.3 TP8
    /// lm_head decode route (`PLOW_GLM53_GEMM_LT_DEC=lm_head`). Unset = 23 (MT64x32x128).
    #[arg(long = "amd-lt-lm-head-kernel", env = "PLOW_AMD_LT_LM_HEAD_KERNEL", value_parser = clap::value_parser!(u32).range(0..=32), global = true)]
    pub lt_lm_head_kernel: Option<u32>,
    /// Diagnostic: split-K (8, 16, 32 or 64; unset = 64) of the PLOW_GLM_HC_AITER decode pair.
    #[arg(long = "amd-hc-split-k", env = "PLOW_AMD_HC_SPLIT_K", global = true)]
    pub hc_split_k: Option<u32>,
    /// Diagnostic: tile_m (16 or 32; unset = AITER's picker) of the PLOW_GLM_HC_AITER post kernel.
    #[arg(long = "amd-hc-tile-m", env = "PLOW_AMD_HC_TILE_M", global = true)]
    pub hc_tile_m: Option<u32>,
    /// Diagnostic: `<acquire>,<release>` HSA fence scopes (0 none, 1 agent, 2 system) on every
    /// dispatch packet. Unset = agent,agent. Not ordering-safe below agent.
    #[arg(long = "amd-pkt-fence", env = "PLOW_AMD_PKT_FENCE", global = true)]
    pub pkt_fence: Option<String>,
    /// Diagnostic: `<prefix>` — per-dispatch GPU start/end to `<prefix>.dev<N>.csv`.
    #[arg(
        long = "amd-dispatch-times",
        env = "PLOW_AMD_DISPATCH_TIMES",
        global = true
    )]
    pub dispatch_times: Option<String>,
    /// TP decode: per-rank synchronous host copies (staging, token readback, id seeding) run
    /// on one thread per rank so their SDMA round trips overlap.
    #[arg(long = "amd-tp-par-host", env = "PLOW_TP_PAR_HOST", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub tp_par_host: bool,
    /// TP decode: append the compact counter audit to each rank's decode chain instead of a
    /// second submit and drain after it.
    #[arg(long = "amd-tp-audit-tail", env = "PLOW_TP_AUDIT_TAIL", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub tp_audit_tail: bool,
    /// TP decode: per-rank host work (the decode chain fill and, with PLOW_TP_PAR_HOST, the
    /// per-rank copies) runs on persistent workers instead of threads spawned per token.
    #[arg(long = "amd-tp-rank-pool", env = "PLOW_TP_RANK_POOL", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub tp_rank_pool: bool,
    /// Decode rungs: a segment holding only an XReduce / XReduceTwoShot of at least this many
    /// elements runs as its own kernel (`xr_native_gfx950.elf`) instead of an interpreter launch.
    #[arg(long = "amd-xr-native", env = "PLOW_AMD_XR_NATIVE", global = true)]
    pub xr_native: Option<u32>,
    /// Decode rungs: the router segment (GemmF32 score + MoeRouterTopkPf) runs as two native
    /// kernels from the gfx950 MoE adapter instead of an interpreter launch.
    #[arg(long = "amd-router-native", env = "PLOW_AMD_ROUTER_NATIVE", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub router_native: bool,
    /// Diagnostic: force `GFX950_TILES[i]` for AITER MoE calls of at most 256 rows.
    #[arg(
        long = "amd-moe-tile-dec",
        env = "PLOW_AMD_MOE_TILE_DEC",
        global = true
    )]
    pub moe_tile_dec: Option<u32>,
    /// Diagnostic: launch width of a native one-shot decode collective (default: the
    /// instruction's workgroup count).
    #[arg(
        long = "amd-xr-native-grid",
        env = "PLOW_AMD_XR_NATIVE_GRID",
        global = true
    )]
    pub xr_native_grid: Option<u32>,
    /// GLM-5.3 gfx950 AITER MoE: 16x128 up to 32 rows and 32x256 up to 256 rows (decode rungs).
    #[arg(long = "amd-moe-dec-tiles", env = "PLOW_AMD_MOE_DEC_TILES", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub moe_dec_tiles: bool,
    /// Decode rungs: adjacent native GEMMs of one input (GLM-5.3's KDA in-projection) run as
    /// one split-K MFMA pass from `glm_inproj_gfx950.elf`.
    #[arg(long = "amd-lt-fuse", env = "PLOW_AMD_LT_FUSE", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub lt_fuse: bool,
    /// Decode rungs: GLM-5.3's dense FFN layers (one-expert grouped block-FP8 pair + combine +
    /// collective) run as `glm_inproj_gfx950.elf`'s split-K FP8 passes and the native collective.
    /// Needs `PLOW_AMD_XR_NATIVE` to cover the layer's collective.
    #[arg(long = "amd-dense-native", env = "PLOW_AMD_DENSE_NATIVE", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub dense_native: bool,
    /// With `PLOW_AMD_ROUTER_NATIVE`: the router score GEMM and top-k as one launch.
    #[arg(long = "amd-router-fused", env = "PLOW_AMD_ROUTER_FUSED", default_value_t = false, value_parser = clap::builder::BoolishValueParser::new(), action = clap::ArgAction::Set, require_equals = true, num_args = 0..=1, default_missing_value = "true", global = true)]
    pub router_fused: bool,
}

/// Global runtime config, initialized once at startup from CLI parse.
static RUNTIME_CONFIG: OnceLock<RuntimeConfig> = OnceLock::new();

/// The OpenAI model id a bundle is served under (`weights.json` `served_name`), which the
/// per-model knobs (`--live-ctx-models`, `--vmm-live-rings-models`) key on.
fn served_name(assets_dir: &std::path::Path) -> Option<String> {
    let bytes = std::fs::read(assets_dir.join("weights.json")).ok()?;
    let v: serde_json::Value = serde_json::from_slice(&bytes).ok()?;
    Some(v.get("served_name")?.as_str()?.to_owned())
}

fn select_compat<T>(parsed: T, environment: Option<T>, allow_environment: bool) -> T {
    if allow_environment {
        environment.unwrap_or(parsed)
    } else {
        parsed
    }
}

impl RuntimeConfig {
    /// The environment as a fallback for an env-backed field, read only before the process
    /// config exists (library embedders): an initialized config already parsed it, and an
    /// engine config deliberately ignores what startup exported for another bundle.
    fn env_fallback(var: &str) -> Option<String> {
        (!Self::is_initialized())
            .then(|| Self::env_nonempty(var))
            .flatten()
    }

    fn env_bool(var: &str) -> Option<bool> {
        let value = std::env::var(var).ok()?;
        Some(matches!(
            value.to_ascii_lowercase().as_str(),
            "1" | "true" | "yes" | "y" | "on"
        ))
    }

    fn env_parse<T: std::str::FromStr>(var: &str) -> Option<T> {
        std::env::var(var).ok()?.parse().ok()
    }

    fn env_nonempty(var: &str) -> Option<String> {
        std::env::var(var).ok().filter(|value| !value.is_empty())
    }

    /// `PLOW_PUBLISH_URL` and `PLOW_PUBLISH_KEY`: the registry `plowrt publish`
    /// sends a build to and the API key it sends. Publish settings, not serve
    /// knobs, so they have no flag here (`publish --to/--key` override them).
    pub fn publish_env() -> (Option<String>, Option<String>) {
        (
            Self::env_nonempty("PLOW_PUBLISH_URL"),
            Self::env_nonempty("PLOW_PUBLISH_KEY"),
        )
    }

    /// `PLOW_SIGNING_KEY`: the file holding the ed25519 key `push` signs a
    /// model index with. `PLOW_TRUSTED_KEYS`: the comma-separated public keys
    /// (`<name>:<base64>`) a `load`/`pull`/`upgrade` accepts an index from;
    /// with any set, an unsigned or foreign-signed index is refused.
    pub fn signing_env() -> (Option<String>, Option<String>) {
        (
            Self::env_nonempty("PLOW_SIGNING_KEY"),
            Self::env_nonempty("PLOW_TRUSTED_KEYS"),
        )
    }

    /// `PLOW_READELF`: the `readelf` the manifest generator reads an object's
    /// `.symtab` with (`plowrt pack --recipe`). A publish-side tool setting,
    /// not a serve knob, so it has no flag here. `nix develop` exports it
    /// pointing at the toolchain's `llvm-readelf`, which is what
    /// `scripts/build_gfx942.sh` itself requires; without it the generator
    /// falls back to `llvm-readelf` then `readelf` on PATH.
    pub fn readelf_env() -> Option<String> {
        Self::env_nonempty("PLOW_READELF")
    }

    /// `PLOW_THROUGHPUT_K`: the decode quantum under the throughput objective (default 8); a
    /// packet's `serve.json` can carry the model's measured value.
    pub(crate) fn throughput_k() -> Option<u32> {
        Self::env_parse("PLOW_THROUGHPUT_K").filter(|&k: &u32| k > 0)
    }

    /// `PLOW_DEBUG_MAX_INST`: interpreter instruction cap, a fault-bisect aid. Applied to
    /// the decode module and to every prefill object, which share one `e.inst` scale.
    #[cfg(feature = "cuda")]
    pub(crate) fn debug_max_inst() -> Option<u32> {
        Self::env_parse("PLOW_DEBUG_MAX_INST")
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn nv_vmm_live(&self) -> bool {
        select_compat(
            self.nv.vmm_live,
            Self::env_bool("PLOW_VMM_LIVE"),
            !Self::is_initialized(),
        )
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn nv_live_kv_enabled(
        &self,
        packed_prefill: bool,
        full_cache: bool,
        prefix: bool,
    ) -> bool {
        !prefix && (self.nv_vmm_live() || (packed_prefill && full_cache))
    }

    /// The prefix cache exists only where the packet has a VMM prefix layout (also under
    /// `PLOW_VMM_LIVE=1`). Without one, `PLOW_VMM_PREFIX=1` builds no cache, so it must not cost
    /// live KV or packed prefill (audio/voice overlay packets, heads below one granule).
    #[cfg(feature = "cuda")]
    pub(crate) fn nv_prefix_requested(&self, layout: bool) -> bool {
        layout
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn nv_vmm_live_rings(&self) -> Option<bool> {
        select_compat(
            self.nv.vmm_live_rings,
            Self::env_bool("PLOW_VMM_LIVE_RINGS").map(Some),
            !Self::is_initialized(),
        )
    }

    /// [`Self::nv_vmm_live_rings`] for the packet in `assets_dir`: `Some(true)` when its served
    /// name is listed in `--vmm-live-rings-models`.
    #[cfg(feature = "cuda")]
    pub(crate) fn nv_vmm_live_rings_for(&self, assets_dir: &std::path::Path) -> Option<bool> {
        let spec = self
            .nv
            .vmm_live_rings_models
            .clone()
            .or_else(|| Self::env_fallback("PLOW_VMM_LIVE_RINGS_MODELS"));
        let listed = spec.is_some_and(|spec| {
            served_name(assets_dir).is_some_and(|slug| spec.split(',').any(|m| m.trim() == slug))
        });
        if listed {
            Some(true)
        } else {
            self.nv_vmm_live_rings()
        }
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn nv_vmm_live_rings_explicitly_pinned(&self, assets_dir: &std::path::Path) -> bool {
        let spec = self
            .nv
            .vmm_live_rings_models
            .clone()
            .or_else(|| Self::env_fallback("PLOW_VMM_LIVE_RINGS_MODELS"));
        spec.is_some_and(|spec| {
            served_name(assets_dir).is_some_and(|slug| spec.split(',').any(|m| m.trim() == slug))
        })
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn nv_ns_live(&self) -> bool {
        select_compat(
            self.nv.nv_ns_live,
            Self::env_bool("PLOW_NV_NS_LIVE"),
            !Self::is_initialized(),
        )
    }

    pub fn live_ctx(&self) -> Option<u32> {
        self.amd
            .live_ctx
            .or_else(|| Self::env_fallback("PLOW_LIVE_CTX").and_then(|v| v.parse().ok()))
    }

    /// Live bound for the packet in `assets_dir`: its served name's `--live-ctx-models` entry,
    /// else [`Self::live_ctx`].
    pub fn live_ctx_for(&self, assets_dir: &std::path::Path) -> Option<u32> {
        let spec = self
            .amd
            .live_ctx_models
            .clone()
            .or_else(|| Self::env_fallback("PLOW_LIVE_CTX_MODELS"));
        let per_model = spec.and_then(|spec| {
            let slug = served_name(assets_dir)?;
            spec.split(',').find_map(|kv| {
                let (k, n) = kv.split_once('=')?;
                (k.trim() == slug).then(|| n.trim().parse().ok()).flatten()
            })
        });
        per_model.or_else(|| self.live_ctx())
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn nv_vmm_prefix(&self) -> Option<bool> {
        if !self.prefix_cache {
            return Some(false);
        }
        if Self::is_initialized() {
            self.nv.vmm_prefix
        } else {
            Self::env_bool("PLOW_VMM_PREFIX").or(self.nv.vmm_prefix)
        }
    }

    #[cfg(any(feature = "cuda", feature = "hsa"))]
    pub(crate) fn vmm_block_mib(&self) -> u32 {
        select_compat(
            self.vmm_block_mib,
            Self::env_parse("PLOW_VMM_BLOCK_MIB"),
            !Self::is_initialized(),
        )
    }

    /// Prefix-cache soft cap in bytes for a device with `device_bytes` of memory.
    /// An explicit `--vmm-cache-mib` wins; otherwise 0 (dynamic headroom budgeting).
    pub(crate) fn prefix_cache_cap_bytes(&self, _device_bytes: u64) -> u64 {
        let allow_env = !Self::is_initialized();
        let explicit: Option<u32> = if allow_env {
            Self::env_parse("PLOW_VMM_CACHE_MIB").or(self.vmm_cache_mib)
        } else {
            self.vmm_cache_mib
        };
        if let Some(mib) = explicit {
            return (mib as u64) << 20;
        }
        0
    }

    /// The free-device-memory floor the prefix cache evicts to hold, in bytes, for a device
    /// with `device_bytes` of memory. `None` disables pressure mode and leaves the static
    /// budget from [`Self::prefix_cache_cap_bytes`] as the only trim trigger.
    ///
    /// An explicit `--vmm-cache-min-free-mib` wins; `=0` is the rollback to the static-budget
    /// behaviour. Unset derives [`Self::VMM_CACHE_MIN_FREE_FRACTION`] of the device, because a
    /// fixed MiB figure that is right on a 192 GiB MI300X is a third of a small card. A caller
    /// that knows `free_after_load` (the CUDA engine) gets
    /// [`Self::VMM_CACHE_MIN_FREE_FRACTION_LOADED`] instead (the serving-time transient the
    /// load does not preallocate), capped at half of `free_after_load`. That needs room for the
    /// cache's static budget beside it; a card whose KV rings leave less (Gemma-4-26B on an
    /// 80 GiB H100: 4.8 GiB free) keeps an eighth
    /// of `free_after_load` instead, because a larger floor evicts its shared checkpoints
    /// (57/67 prefix-repetition hits at 602 MiB, 52 at 764, 8 at 2409). A backend that cannot
    /// report free bytes degrades to the static budget on its own
    /// ([`crate::memory::vmm::VmmKv::enable_pressure_eviction`]), so arming this is safe
    /// everywhere.
    pub(crate) fn vmm_cache_min_free_bytes(
        &self,
        device_bytes: u64,
        free_after_load: Option<u64>,
    ) -> Option<u64> {
        let allow_env = !Self::is_initialized();
        let mib: Option<u32> = if allow_env {
            Self::env_parse("PLOW_VMM_CACHE_MIN_FREE_MIB").or(self.vmm_cache_min_free_mib)
        } else {
            self.vmm_cache_min_free_mib
        };
        match mib {
            Some(0) => None,
            Some(mib) => Some((mib as u64) << 20),
            None if device_bytes == 0 => Some(4096u64 << 20),
            // Whole MiB, so the figure in logs reads like the knob.
            None => {
                let derived = match free_after_load {
                    Some(free) => {
                        let vllm =
                            (device_bytes as f64 * Self::VMM_CACHE_MIN_FREE_FRACTION_LOADED) as u64;
                        let room = self
                            .prefix_cache_cap_bytes(device_bytes)
                            .max((device_bytes as f64 * Self::VMM_CACHE_MIN_ROOM_FRACTION) as u64);
                        if free.saturating_sub(vllm) >= room {
                            vllm.min(free / 2)
                        } else {
                            free / 8
                        }
                    }
                    None => (device_bytes as f64 * Self::VMM_CACHE_MIN_FREE_FRACTION) as u64,
                };
                Some(derived >> 20 << 20)
            }
        }
    }

    /// `--kv-admit-headroom`, clamped to a sane range. 0 disables the gate.
    pub(crate) fn kv_admit_headroom(&self) -> f64 {
        select_compat(
            self.amd.kv_admit_headroom,
            Self::env_parse("PLOW_KV_ADMIT_HEADROOM"),
            !Self::is_initialized(),
        )
        .clamp(0.0, 1.0)
    }

    /// KV admission budget from the device's `free`/`total` bytes after load: the headroom share
    /// of free, capped by `--kv-mem-util` of the device when that is set.
    pub(crate) fn kv_admit_budget(&self, free: u64, total: u64) -> u64 {
        self.kv_admit_capped((free as f64 * self.kv_admit_headroom()) as u64, free, total)
    }

    /// The live admission share of `free`: everything above the absolute `reserve` fixed at load
    /// (free-after-load minus the load-time budget). A fraction of the *current* free would hand
    /// out 90% of whatever is left on every re-read and leave no margin for the blocks already
    /// promised to live sequences; the reserve keeps that margin constant.
    pub(crate) fn kv_admit_live(&self, free: u64, total: u64, reserve: u64) -> u64 {
        self.kv_admit_capped(free.saturating_sub(reserve), free, total)
    }

    fn kv_admit_capped(&self, budget: u64, free: u64, total: u64) -> u64 {
        let util = select_compat(
            self.amd.kv_mem_util,
            Self::env_parse("PLOW_KV_MEM_UTIL"),
            !Self::is_initialized(),
        )
        .clamp(0.0, 1.0);
        if util == 0.0 || budget == 0 {
            return budget;
        }
        let used = total.saturating_sub(free);
        budget.min(((total as f64 * util) as u64).saturating_sub(used))
    }

    /// Cache room, as a fraction of the device, that free-after-load must hold beside the loaded
    /// floor before the pressure floor is that fraction; below it (Gemma-4-26B on an 80 GiB H100) the
    /// floor is an eighth of free-after-load so the shared checkpoints stay cached.
    const VMM_CACHE_MIN_ROOM_FRACTION: f64 = 0.05;

    /// Fraction of device memory the prefix cache keeps free by default. 4% is ~7.7 GiB on a
    /// 192 GiB MI300X: above the largest transient the 8192 prefill rung takes, and small
    /// enough that the cache is not evicting on an idle device.
    const VMM_CACHE_MIN_FREE_FRACTION: f64 = 0.04;

    /// The CUDA engine preallocates activations, workspaces and rings at load; what serving adds
    /// outside the prefix pool is lazily captured prefill graphs and the reuse pool (Gemma-4-12B
    /// BF16 KV, agentic16k c32-c128: at most +1.0 GiB over the whole run). Snapshots and KV
    /// blocks evict and retry on OOM. 2% (1.6 GiB on an 80 GiB H100) covers that; vLLM's 10%
    /// held 6.5 GiB idle that the cache could use.
    const VMM_CACHE_MIN_FREE_FRACTION_LOADED: f64 = 0.02;

    /// `--amd-prefix-fine-rows` / `PLOW_AMD_PREFIX_FINE_ROWS`, or `None` when unset (fine
    /// matching off, the default). See [`crate::memory::vmm::VmmKv::enable_fine_matching`].
    pub(crate) fn amd_prefix_fine_rows(&self) -> Option<u32> {
        let allow_env = !Self::is_initialized();
        if allow_env {
            Self::env_parse("PLOW_AMD_PREFIX_FINE_ROWS").or(self.amd_prefix_fine_rows)
        } else {
            self.amd_prefix_fine_rows
        }
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn nv_dev_sample(&self) -> Option<String> {
        select_compat(
            self.nv.dev_sample.clone(),
            Self::env_nonempty("PLOW_DEV_SAMPLE").map(Some),
            !Self::is_initialized(),
        )
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn nv_cubin_sample(&self) -> Option<String> {
        select_compat(
            self.nv.cubin_sample.clone(),
            Self::env_nonempty("PLOW_NV_CUBIN_SAMPLE").map(Some),
            !Self::is_initialized(),
        )
    }

    pub(crate) fn slab_keep_override(&self) -> Option<bool> {
        select_compat(
            self.slab_keep,
            Self::env_bool("PLOW_SLAB_KEEP").map(Some),
            !Self::is_initialized(),
        )
    }

    pub(crate) fn kv_pool_mib(&self) -> u64 {
        select_compat(
            self.kv_pool_mib,
            Self::env_parse("PLOW_KV_POOL_MIB"),
            !Self::is_initialized(),
        )
    }

    pub(crate) fn vmm_deferred_reclaim(&self) -> bool {
        select_compat(
            self.vmm_deferred_reclaim,
            Self::env_bool("PLOW_VMM_DEFERRED_RECLAIM"),
            !Self::is_initialized(),
        )
    }

    pub(crate) fn vmm_stale_reserve(&self) -> bool {
        select_compat(
            self.vmm_stale_reserve,
            Self::env_bool("PLOW_VMM_STALE_RESERVE"),
            !Self::is_initialized(),
        )
    }

    pub(crate) fn vmm_publish_shared(&self) -> bool {
        select_compat(
            self.vmm_publish_shared,
            Self::env_bool("PLOW_VMM_PUBLISH_SHARED"),
            !Self::is_initialized(),
        )
    }

    pub(crate) fn vmm_strict_publish(&self) -> bool {
        select_compat(
            self.vmm_strict_publish,
            Self::env_bool("PLOW_VMM_STRICT_PUBLISH"),
            !Self::is_initialized(),
        )
    }

    pub(crate) fn pf_itl_force(&self) -> bool {
        select_compat(
            self.pf_itl_force,
            Self::env_bool("PLOW_PF_ITL_FORCE"),
            !Self::is_initialized(),
        )
    }

    /// `None` = unset or `auto` (the store sizes its host tier by the host-reserve rule);
    /// `Some(0)` = off.
    pub(crate) fn host_kvcache_bytes(&self) -> Option<u64> {
        let size = if Self::is_initialized() {
            self.host_kvcache_size
        } else {
            std::env::var("PLOW_HOST_KVCACHE_SIZE")
                .ok()
                .and_then(|v| parse_host_kvcache_size(&v).ok())
                .or(self.host_kvcache_size)
        };
        match size? {
            HostKvcacheSize::Auto => None,
            HostKvcacheSize::Bytes(b) => Some(b),
        }
    }

    pub(crate) fn prefix_session_ttl(&self) -> std::time::Duration {
        let s = if Self::is_initialized() {
            self.prefix_session_ttl_s
        } else {
            Self::env_parse("PLOW_PREFIX_SESSION_TTL_S").unwrap_or(self.prefix_session_ttl_s)
        };
        std::time::Duration::from_secs(u64::from(s))
    }

    pub(crate) fn prefix_inflight_wait(&self) -> bool {
        select_compat(
            self.prefix_inflight_wait,
            Self::env_bool("PLOW_PREFIX_INFLIGHT_WAIT"),
            !Self::is_initialized(),
        )
    }

    pub(crate) fn prefix_chunk_publish(&self) -> bool {
        select_compat(
            self.prefix_chunk_publish,
            Self::env_bool("PLOW_PREFIX_CHUNK_PUBLISH"),
            !Self::is_initialized(),
        )
    }

    pub(crate) fn vmm_release_retire(&self) -> bool {
        select_compat(
            self.vmm_release_retire,
            Self::env_bool("PLOW_VMM_RELEASE_RETIRE"),
            !Self::is_initialized(),
        )
    }

    pub(crate) fn rowband(&self) -> bool {
        select_compat(
            self.rowband,
            Self::env_bool("PLOW_ROWBAND"),
            !Self::is_initialized(),
        )
    }

    pub fn drain_timeout_ms(&self) -> Option<u64> {
        let environment = Self::env_parse("PLOW_DRAIN_TIMEOUT_MS").map(Some);
        select_compat(self.drain_timeout_ms, environment, !Self::is_initialized())
    }

    /// Store the parsed config globally. Call once from `main()` after CLI parse.
    ///
    /// # Panics
    /// Panics if called more than once.
    pub fn init(cfg: RuntimeConfig) {
        RUNTIME_CONFIG
            .set(cfg)
            .expect("RuntimeConfig::init called more than once");
    }

    /// Access the global runtime config.
    ///
    /// # Panics
    /// Panics if [`Self::init`] was not called (programming error — should be
    /// unreachable after main() sets it up).
    pub fn global() -> &'static RuntimeConfig {
        RUNTIME_CONFIG
            .get()
            .expect("RuntimeConfig not initialized — call RuntimeConfig::init() from main")
    }

    /// Whether the global config has been initialized (for tests that don't go through main).
    pub fn is_initialized() -> bool {
        RUNTIME_CONFIG.get().is_some()
    }

    /// The initialized global when present, else a cached env-only snapshot.
    ///
    /// Library embedders (GPU tests, examples, benches) construct engines
    /// without running `main()`'s CLI parse; parsing an empty argv lets clap's
    /// `env` attributes do the reading, so the `PLOW_*` contract holds for
    /// every entry point. Cold-path accessor — one atomic load once cached.
    ///
    /// Engine code (`exec/`, `memory/`, the dispatcher) must run under its model's scope once
    /// models diverge: an unscoped read there would take another model's knobs. That is checked
    /// at the caller — a panic in debug builds, one warning per call site in release.
    #[track_caller]
    #[inline]
    pub fn get() -> &'static RuntimeConfig {
        if let Some(c) = SCOPED.with(std::cell::Cell::get) {
            return c;
        }
        if ENGINES_DIVERGE.load(std::sync::atomic::Ordering::Relaxed) {
            unscoped_engine_read(std::panic::Location::caller());
        }
        Self::process()
    }

    /// The process config, for a process-scoped knob read in engine code (exempt from the
    /// engine-scope check of [`Self::get`]).
    pub fn process_get() -> &'static RuntimeConfig {
        Self::process()
    }

    /// The process config, ignoring any engine scope.
    fn process() -> &'static RuntimeConfig {
        if let Some(c) = RUNTIME_CONFIG.get() {
            return c;
        }
        static FALLBACK: OnceLock<RuntimeConfig> = OnceLock::new();
        FALLBACK.get_or_init(|| {
            use clap::Parser;
            // Fails like the parse below does on a bad value.
            if let Err(e) = crate::knob_spec::refuse_renamed_env(|k| std::env::var(k).ok()) {
                eprintln!("plowrt: {e}");
                std::process::exit(2);
            }
            #[derive(Parser)]
            struct EnvOnly {
                #[command(flatten)]
                cfg: RuntimeConfig,
            }
            EnvOnly::parse_from(["plowrt"]).cfg
        })
    }
}

thread_local! {
    /// The engine config of the model this thread is working for ([`scoped`]): what
    /// [`RuntimeConfig::get`] returns while it is set.
    static SCOPED: std::cell::Cell<Option<&'static RuntimeConfig>> =
        const { std::cell::Cell::new(None) };
}

/// Some engine runs a config other than the process one ([`bundle_config`]): from then on an
/// unscoped config read in engine code is a wrong-model read.
static ENGINES_DIVERGE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Source files whose code runs for one model's engine, relative to this crate's `src/`.
const ENGINE_SOURCES: &[&str] = &["exec/", "memory/", "serve/engine.rs", "serve/mux.rs"];

fn engine_source(file: &str) -> bool {
    // `Location::file` spells paths as `file!()` does in this build (workspace-relative,
    // absolute or remapped): strip the same prefix this file has.
    let src = file!().strip_suffix("config.rs").unwrap_or("");
    let Some(rel) = file.strip_prefix(src) else {
        return false;
    };
    ENGINE_SOURCES.iter().any(|p| rel.starts_with(p))
}

/// Mark engine configs as diverged, so the engine-scope check of [`RuntimeConfig::get`] runs
/// without a co-served bundle (tests).
#[doc(hidden)]
pub fn check_engine_scope() {
    ENGINES_DIVERGE.store(true, std::sync::atomic::Ordering::Relaxed);
}

#[cold]
#[inline(never)]
fn unscoped_engine_read(at: &'static std::panic::Location<'static>) {
    use std::hash::{Hash, Hasher};
    use std::sync::atomic::{AtomicU64, Ordering};
    // Sites already reported (release): one bit per hashed site, so a repeated read costs one
    // load and no lock (a collision only drops a second site's warning).
    static SEEN: [AtomicU64; 64] = [const { AtomicU64::new(0) }; 64];
    let mut h = std::collections::hash_map::DefaultHasher::new();
    (at.file(), at.line(), at.column()).hash(&mut h);
    let h = h.finish() as usize % (64 * 64);
    let (word, bit) = (&SEEN[h / 64], 1u64 << (h % 64));
    if word.load(Ordering::Relaxed) & bit != 0 || !engine_source(at.file()) {
        return;
    }
    let first = word.fetch_or(bit, Ordering::Relaxed) & bit == 0;
    let thread = std::thread::current();
    let msg = format!(
        "engine code read the runtime config with no engine scope at {at} on thread {:?}: \
         with co-served models it gets the process config, not its own model's",
        thread.name().unwrap_or("<unnamed>")
    );
    if cfg!(debug_assertions) {
        panic!("{msg}");
    }
    if first {
        tracing::warn!("{msg}");
    }
}

/// The engine scope this thread runs under, to carry onto a thread or task it starts.
pub fn current_scope() -> Option<&'static RuntimeConfig> {
    SCOPED.with(std::cell::Cell::get)
}

/// Run `f` with `cfg` as this thread's engine scope (`None` = the process config), restoring
/// the previous scope after, also on unwind.
pub fn scoped<R>(cfg: Option<&'static RuntimeConfig>, f: impl FnOnce() -> R) -> R {
    struct Restore(Option<&'static RuntimeConfig>);
    impl Drop for Restore {
        fn drop(&mut self) {
            SCOPED.with(|s| s.set(self.0));
        }
    }
    let _restore = Restore(SCOPED.with(|s| s.replace(cfg)));
    f()
}

/// `f` under the calling thread's engine scope, for a thread an engine starts (its host-tier
/// grower, spill-ahead, store workers): without it, the thread read the process config.
pub fn inherit<R>(f: impl FnOnce() -> R) -> impl FnOnce() -> R {
    let scope = current_scope();
    move || scoped(scope, f)
}

/// A future polled (and dropped) under an engine scope: a model's dispatcher task, which tokio
/// may poll on any worker thread.
pub struct Scoped<F: std::future::Future> {
    cfg: Option<&'static RuntimeConfig>,
    fut: Option<std::pin::Pin<Box<F>>>,
}

impl<F: std::future::Future> Scoped<F> {
    pub fn new(cfg: Option<&'static RuntimeConfig>, fut: F) -> Self {
        Scoped {
            cfg,
            fut: Some(Box::pin(fut)),
        }
    }
}

impl<F: std::future::Future> std::future::Future for Scoped<F> {
    type Output = F::Output;
    fn poll(
        self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<F::Output> {
        let this = self.get_mut();
        let fut = this.fut.as_mut().expect("polled after completion");
        scoped(this.cfg, || fut.as_mut().poll(cx))
    }
}

impl<F: std::future::Future> Drop for Scoped<F> {
    fn drop(&mut self) {
        let fut = self.fut.take();
        scoped(self.cfg, || drop(fut));
    }
}

/// The settings every engine config starts from: runtime args given on the command line, and
/// the packet serve defaults startup exported into the environment (which are not the
/// operator's, and so lose to each engine's own bundle).
pub struct Startup {
    cli: Vec<(String, Vec<std::ffi::OsString>)>,
    exported: std::collections::BTreeMap<String, String>,
}

static STARTUP: OnceLock<Startup> = OnceLock::new();

impl Startup {
    /// `cli`: arg id -> raw values given on the command line; `exported`: what startup exported.
    pub fn new(
        cli: Vec<(String, Vec<std::ffi::OsString>)>,
        exported: std::collections::BTreeMap<String, String>,
    ) -> Startup {
        Startup { cli, exported }
    }

    pub fn from_matches(
        m: &clap::ArgMatches,
        exported: impl IntoIterator<Item = (String, String)>,
    ) -> Startup {
        use clap::Args;
        let cmd = RuntimeConfig::augment_args(clap::Command::new("plowrt"));
        let cli = cmd
            .get_arguments()
            .map(|a| a.get_id().as_str())
            .filter(|id| m.value_source(id) == Some(clap::parser::ValueSource::CommandLine))
            .filter_map(|id| {
                let raw = m.get_raw(id)?.map(|v| v.to_os_string()).collect();
                Some((id.to_string(), raw))
            })
            .collect();
        Startup {
            cli,
            exported: exported.into_iter().collect(),
        }
    }
}

/// Record the startup inputs of [`bundle_config`] (once, from `main`, after the CLI parse).
pub fn record_startup(startup: Startup) {
    let _ = STARTUP.set(startup);
}

/// The config of an engine whose bundle asks `defaults` (engine-scoped `(env, value)` pairs).
/// Per engine-scoped knob: the command line, else the operator's environment, else `defaults`,
/// else the built-in default; every process-scoped knob as the process has it.
///
/// Built by the same clap parse as the process config, with each packet default as the arg's
/// default value (one value parser, one precedence), never by rewriting argv or the environment.
pub fn resolve_engine(
    st: &Startup,
    defaults: &[(String, String)],
) -> std::result::Result<RuntimeConfig, String> {
    resolve_engine_with(st, defaults, &[])
}

/// [`resolve_engine`] with `overrides`: engine-scoped `(env, value)` pairs a control-plane load
/// names, which win over the command line too. Each must pass [`check_engine_overrides`].
pub fn resolve_engine_with(
    st: &Startup,
    defaults: &[(String, String)],
    overrides: &[(String, String)],
) -> std::result::Result<RuntimeConfig, String> {
    use clap::{Args, FromArgMatches};
    fn leak(v: &str) -> &'static str {
        Box::leak(v.to_owned().into_boxed_str())
    }
    refuse_non_engine_knobs(overrides)?;
    let mut cmd = RuntimeConfig::augment_args(clap::Command::new("plowrt"));
    let args: Vec<(String, Option<String>)> = cmd
        .get_arguments()
        .map(|a| {
            let env = a.get_env().map(|e| e.to_string_lossy().into_owned());
            (a.get_id().to_string(), env)
        })
        .collect();
    for (id, env) in args {
        if let Some((_, v)) = env
            .as_deref()
            .and_then(|e| overrides.iter().find(|(k, _)| k == e))
        {
            let v = leak(v);
            cmd = cmd.mut_arg(&id, |a| a.env(None::<&'static str>).default_value(v));
            continue;
        }
        if let Some((_, raw)) = st.cli.iter().find(|(i, _)| *i == id) {
            let vals: Vec<&'static std::ffi::OsStr> = raw
                .iter()
                .map(|v| &*Box::leak(v.clone().into_boxed_os_str()))
                .collect();
            cmd = cmd.mut_arg(&id, |a| a.env(None::<&'static str>).default_values(vals));
            continue;
        }
        let Some(env) = env else { continue };
        if crate::knob_spec::knob_scope(&env) != Some(crate::knob_spec::KnobScope::Engine) {
            continue;
        }
        let exported = st.exported.contains_key(&env);
        if !exported && std::env::var_os(&env).is_some() {
            continue;
        }
        let own = defaults
            .iter()
            .find(|(k, _)| *k == env)
            .map(|(_, v)| leak(v));
        cmd = cmd.mut_arg(&id, |a| {
            let a = if exported {
                a.env(None::<&'static str>)
            } else {
                a
            };
            match own {
                Some(v) => a.default_value(v),
                None => a,
            }
        });
    }
    let m = cmd
        .try_get_matches_from(["plowrt"])
        .map_err(|e| e.to_string())?;
    RuntimeConfig::from_arg_matches(&m).map_err(|e| e.to_string())
}

/// The engine config for the bundle in `dir`: [`resolve_engine`] over its packet's engine-scoped
/// serve defaults, resolved once per bundle and defaults (an engine owns the `&'static` and
/// every reload of the bundle shares it). The process config itself when they agree — a
/// single-model serve, whose startup exported exactly this bundle's defaults. Without a
/// recorded startup (a library embedder) the process config.
pub fn bundle_config(dir: &std::path::Path) -> crate::Result<&'static RuntimeConfig> {
    bundle_config_with(dir, &[])
}

/// Refuse load overrides that are not engine-scoped runtime knobs (a process-wide knob has one
/// value for every engine, and an unknown name would be silently ignored) or whose value the
/// knob's parser rejects. A control-plane load checks this before touching any model.
pub fn check_engine_overrides(overrides: &[(String, String)]) -> std::result::Result<(), String> {
    resolve_engine_with(
        &Startup::new(Vec::new(), Default::default()),
        &[],
        overrides,
    )
    .map(|_| ())
}

fn refuse_non_engine_knobs(overrides: &[(String, String)]) -> std::result::Result<(), String> {
    use clap::Args;
    let cmd = RuntimeConfig::augment_args(clap::Command::new("plowrt"));
    let refused: Vec<&str> = overrides
        .iter()
        .map(|(k, _)| k.as_str())
        .filter(|k| {
            crate::knob_spec::knob_scope(k) != Some(crate::knob_spec::KnobScope::Engine)
                || !cmd
                    .get_arguments()
                    .any(|a| a.get_env() == Some(std::ffi::OsStr::new(k)))
        })
        .collect();
    if refused.is_empty() {
        Ok(())
    } else {
        Err(format!(
            "not an engine-scoped runtime knob (a load can set only those): {}",
            refused.join(", ")
        ))
    }
}

/// [`bundle_config`] with a control-plane load's engine-scoped `overrides` on top
/// ([`resolve_engine_with`]); empty `overrides` is exactly [`bundle_config`].
pub fn bundle_config_with(
    dir: &std::path::Path,
    overrides: &[(String, String)],
) -> crate::Result<&'static RuntimeConfig> {
    let process = RuntimeConfig::process();
    let Some(st) = STARTUP.get() else {
        if !overrides.is_empty() {
            return Err(crate::RuntimeError::Rejected(
                "load knobs need the serve's recorded startup config".into(),
            ));
        }
        return Ok(process);
    };
    let all = crate::asset::serve::bundle_serve_defaults(dir)?
        .map(|(_, d)| d)
        .unwrap_or_default();
    let (defaults, shared): (Vec<_>, Vec<_>) = all.into_iter().partition(|(k, _)| {
        crate::knob_spec::knob_scope(k) == Some(crate::knob_spec::KnobScope::Engine)
    });
    for (key, value) in &shared {
        if std::env::var(key).ok().as_deref() != Some(value.as_str()) {
            tracing::warn!(
                bundle = %dir.display(), knob = %key, packet = %value,
                "packet serve default is process-wide; this model runs with the process value"
            );
        }
    }
    // Keyed by the overrides too: one rank may run a bundle with knobs another rank of it lacks.
    static CACHE: std::sync::Mutex<
        Vec<(
            std::path::PathBuf,
            Vec<(String, String)>,
            Vec<(String, String)>,
            &'static RuntimeConfig,
        )>,
    > = std::sync::Mutex::new(Vec::new());
    let canon = dir.canonicalize().unwrap_or_else(|_| dir.to_path_buf());
    let mut cache = CACHE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((_, _, _, cfg)) = cache
        .iter()
        .find(|(d, k, o, _)| *d == canon && *k == defaults && o.as_slice() == overrides)
    {
        return Ok(cfg);
    }
    let cfg = resolve_engine_with(st, &defaults, overrides).map_err(|e| {
        crate::RuntimeError::Rejected(format!("{}: engine config: {e}", dir.display()))
    })?;
    let cfg: &'static RuntimeConfig = if format!("{cfg:?}") == format!("{process:?}") {
        process
    } else {
        tracing::info!(bundle = %dir.display(), defaults = ?defaults, overrides = ?overrides, "engine config resolved for the bundle");
        ENGINES_DIVERGE.store(true, std::sync::atomic::Ordering::Relaxed);
        Box::leak(Box::new(cfg))
    };
    cache.push((canon, defaults, overrides.to_vec(), cfg));
    Ok(cfg)
}

/// Explicit runtime settings from the resolved CLI, in replayable environment spelling.
pub fn serve_replay(m: &clap::ArgMatches) -> std::collections::BTreeMap<String, String> {
    use clap::Args;
    let cmd = RuntimeConfig::augment_args(clap::Command::new("plowrt"));
    let mut out = std::collections::BTreeMap::new();
    for arg in cmd.get_arguments() {
        let id = arg.get_id().as_str();
        if !matches!(
            m.value_source(id),
            Some(clap::parser::ValueSource::EnvVariable | clap::parser::ValueSource::CommandLine)
        ) {
            continue;
        }
        let Some(env) = arg.get_env().map(|e| e.to_string_lossy().into_owned()) else {
            continue;
        };
        let val = m
            .get_raw(id)
            .map(|v| {
                v.map(|s| s.to_string_lossy().into_owned())
                    .collect::<Vec<_>>()
                    .join(",")
            })
            .unwrap_or_default();
        let val = if is_secret_env(&env) {
            "<redacted>".into()
        } else {
            val
        };
        out.insert(env, val);
    }
    out
}

/// An environment variable whose value must never reach a log (`PLOW_API_KEYS`, tokens, ...).
pub fn is_secret_env(name: &str) -> bool {
    // Suffix tests for KEY/TOKEN: `PLOW_TOKEN_BATCH` and friends are knobs, not credentials.
    let upper = name.to_ascii_uppercase();
    ["API_KEY", "SECRET", "PASSWORD", "CREDENTIAL"]
        .iter()
        .any(|needle| upper.contains(needle))
        || ["_KEY", "_KEYS", "_TOKEN", "_TOKENS"]
            .iter()
            .any(|suffix| upper.ends_with(suffix))
}

/// `PLOW_HOST_KVCACHE_SIZE`: the host KV tier's size, or `auto` (the host-reserve rule).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HostKvcacheSize {
    Auto,
    Bytes(u64),
}

/// `<n>MB` / `<n>GB` (binary units, any case, optional space), `0` (off) or `auto`. A bare
/// number is refused: the old knob took MiB, so its meaning would be a guess.
pub fn parse_host_kvcache_size(s: &str) -> std::result::Result<HostKvcacheSize, String> {
    let t = s.trim();
    if t.eq_ignore_ascii_case("auto") {
        return Ok(HostKvcacheSize::Auto);
    }
    if t == "0" {
        return Ok(HostKvcacheSize::Bytes(0));
    }
    let lower = t.to_ascii_lowercase();
    let unit = |suffix: &str, shift: u32| {
        lower
            .strip_suffix(suffix)
            .map(|n| (n.trim_end().to_owned(), shift))
    };
    let Some((num, shift)) = unit("gb", 30).or_else(|| unit("mb", 20)) else {
        let hint = if t.bytes().all(|b| b.is_ascii_digit()) {
            format!(" (did you mean {t}MB?)")
        } else {
            String::new()
        };
        return Err(format!(
            "{s:?} needs a unit: <n>MB or <n>GB (MiB, GiB), 0 = off, auto = sized from free \
             RAM{hint}"
        ));
    };
    num.parse::<u64>()
        .ok()
        .filter(|_| num.bytes().all(|b| b.is_ascii_digit()))
        .and_then(|n| n.checked_mul(1 << shift))
        .map(HostKvcacheSize::Bytes)
        .ok_or_else(|| format!("{s:?} is not a size: <n>MB or <n>GB (MiB, GiB), 0 or auto"))
}

fn parse_pf_hold(spec: &str) -> Option<(u32, f64, usize)> {
    let mut it = spec.split(',').map(str::trim);
    let rows: u32 = it.next()?.parse().ok().filter(|&r| r > 0)?;
    let ms: f64 = match it.next() {
        Some(v) => v
            .parse()
            .ok()
            .filter(|m: &f64| m.is_finite() && *m >= 0.0)?,
        None => 400.0,
    };
    let min_decode: usize = match it.next() {
        Some(v) => v.parse().ok()?,
        None => 16,
    };
    it.next().is_none().then_some((rows, ms, min_decode))
}

#[cfg(test)]
mod scope_tests {
    use super::*;

    /// The scope follows the thread and the tasks and threads an engine starts, and is
    /// restored after.
    #[test]
    fn engine_scope_follows_its_threads_and_restores() {
        let cfg: &'static RuntimeConfig = Box::leak(Box::new(RuntimeConfig::process().clone()));
        let is = move |c: &RuntimeConfig| std::ptr::eq(c, cfg);
        assert!(!is(RuntimeConfig::get()));
        scoped(Some(cfg), || {
            assert!(is(RuntimeConfig::get()));
            let inherited = std::thread::spawn(inherit(move || is(RuntimeConfig::get())));
            assert!(
                inherited.join().unwrap(),
                "a spawned helper inherits the scope"
            );
            let bare = std::thread::spawn(move || is(RuntimeConfig::get()));
            assert!(!bare.join().unwrap());
            scoped(None, || assert!(!is(RuntimeConfig::get())));
            assert!(
                is(RuntimeConfig::get()),
                "an inner scope restores the outer one"
            );
        });
        assert!(!is(RuntimeConfig::get()));
        let r = std::panic::catch_unwind(|| scoped(Some(cfg), || panic!("unwind")));
        assert!(r.is_err());
        assert!(!is(RuntimeConfig::get()), "restored on unwind");
        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .build()
            .unwrap();
        let polled = rt.block_on(async move {
            let fut = Scoped::new(Some(cfg), async move { is(RuntimeConfig::get()) });
            tokio::spawn(fut).await.unwrap()
        });
        assert!(polled, "polled under the scope");
    }

    /// The check covers the engine's sources and nothing on the request path.
    #[test]
    fn engine_sources_are_the_engine_and_dispatcher() {
        let src = file!().strip_suffix("config.rs").unwrap();
        for (f, engine) in [
            ("exec/gpu.rs", true),
            ("memory/vmm.rs", true),
            ("serve/mux.rs", true),
            ("serve/chat.rs", false),
            ("main.rs", false),
        ] {
            assert_eq!(engine_source(&format!("{src}{f}")), engine, "{f}");
        }
        assert!(
            !engine_source("exec/gpu.rs"),
            "a path outside this crate's sources"
        );
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn tts_tags_default_is_opt_in_and_rejects_unknown_policies() {
        use clap::{Args, FromArgMatches};
        let command = super::RuntimeConfig::augment_args(clap::Command::new("test"));
        let arg = command
            .get_arguments()
            .find(|a| a.get_id() == "tts_tags_default")
            .unwrap();
        assert!(arg.get_default_values().is_empty());
        let matches = command
            .clone()
            .try_get_matches_from(["test", "--tts-tags-default", "strip"])
            .unwrap();
        assert_eq!(
            super::RuntimeConfig::from_arg_matches(&matches)
                .unwrap()
                .tts_tags_default
                .as_deref(),
            Some("strip")
        );
        assert!(command
            .try_get_matches_from(["test", "--tts-tags-default", "typo"])
            .is_err());
    }

    /// Serve knobs the Gemma-4 H100 recipes used to pin: unset follows the engine or the packet,
    /// an explicit value wins, `0` rolls back.
    #[test]
    fn recipe_serve_knobs_default_from_engine_and_packet() {
        use clap::{Args, FromArgMatches};
        let command = super::RuntimeConfig::augment_args(clap::Command::new("test"));
        let parse = |argv: &[&str]| {
            let matches = command.clone().try_get_matches_from(argv).unwrap();
            super::RuntimeConfig::from_arg_matches(&matches).unwrap()
        };
        let unset = parse(&["test"]);
        assert_eq!(unset.nv.pf_attn_gemm, None);
        assert_eq!(unset.nv.moe_pf_lt_min_rows(), Some(1));
        assert_eq!(unset.nv.moe_dec_lt_min_rows(Some(4)), Some(4));
        assert_eq!(unset.nv.moe_dec_lt_min_rows(None), None);
        let pinned = parse(&["test", "--moe-pf-lt=1", "--moe-dec-lt=4"]);
        assert_eq!(
            pinned.nv.moe_pf_lt_min_rows(),
            unset.nv.moe_pf_lt_min_rows()
        );
        assert_eq!(
            pinned.nv.moe_dec_lt_min_rows(Some(4)),
            unset.nv.moe_dec_lt_min_rows(Some(4))
        );
        let off = parse(&["test", "--moe-pf-lt=0", "--moe-dec-lt=0"]);
        assert_eq!(off.nv.moe_pf_lt_min_rows(), None);
        assert_eq!(off.nv.moe_dec_lt_min_rows(Some(4)), None);
    }

    #[test]
    fn fusion_is_an_opt_in_runtime_flag() {
        use clap::{Args, FromArgMatches};
        let command = super::RuntimeConfig::augment_args(clap::Command::new("test"));
        let arg = command
            .get_arguments()
            .find(|arg| arg.get_id() == "fusion")
            .unwrap();
        assert_eq!(arg.get_default_values(), ["false"]);
        for (flag, enabled) in [("--fusion", true), ("--fusion=false", false)] {
            let matches = command
                .clone()
                .try_get_matches_from(["test", flag])
                .unwrap();
            assert_eq!(
                super::RuntimeConfig::from_arg_matches(&matches)
                    .unwrap()
                    .fusion,
                enabled
            );
        }
    }

    #[test]
    fn numa_host_pools_default_on_and_false_turns_them_off() {
        use clap::{Args, FromArgMatches};
        let command = super::RuntimeConfig::augment_args(clap::Command::new("test"));
        for (args, want) in [
            (&["test"][..], true),
            (&["test", "--amd-numa-host-pools=false"][..], false),
            (&["test", "--amd-numa-host-pools=0"][..], false),
            (&["test", "--amd-numa-host-pools"][..], true),
        ] {
            let matches = command.clone().try_get_matches_from(args).unwrap();
            let cfg = super::RuntimeConfig::from_arg_matches(&matches).unwrap();
            assert_eq!(cfg.amd_numa_host_pools(), want, "{args:?}");
        }
    }

    /// Qualified by the combined tier 4 (job `1789228962-combined-t4`): tail chunks −16.0% with
    /// retrieval 18/18 + 21/21 in every arm. `=0` is the rollback to whole-bucket seams.
    #[test]
    fn ragged_seams_default_on_and_false_turns_them_off() {
        use clap::{Args, FromArgMatches};
        let command = super::RuntimeConfig::augment_args(clap::Command::new("test"));
        for (args, want) in [
            (&["test"][..], true),
            (&["test", "--amd-ragged-seams=false"][..], false),
            (&["test", "--amd-ragged-seams=0"][..], false),
            (&["test", "--amd-ragged-seams"][..], true),
        ] {
            let matches = command.clone().try_get_matches_from(args).unwrap();
            let cfg = super::RuntimeConfig::from_arg_matches(&matches).unwrap();
            assert_eq!(cfg.amd_ragged_seams(), want, "{args:?}");
        }
    }

    #[test]
    fn kernarg_vram_default_on_and_false_turns_it_off() {
        use clap::{Args, FromArgMatches};
        let command = super::RuntimeConfig::augment_args(clap::Command::new("test"));
        for (args, want) in [
            (&["test"][..], true),
            (&["test", "--amd-kernarg-vram=false"][..], false),
            (&["test", "--amd-kernarg-vram=0"][..], false),
            (&["test", "--amd-kernarg-vram"][..], true),
        ] {
            let matches = command.clone().try_get_matches_from(args).unwrap();
            let cfg = super::RuntimeConfig::from_arg_matches(&matches).unwrap();
            assert_eq!(cfg.amd_kernarg_vram(), want, "{args:?}");
        }
    }

    #[test]
    fn slo_targets_default_unset_and_parse_both_flags() {
        use clap::{Args, FromArgMatches};
        let command = super::RuntimeConfig::augment_args(clap::Command::new("test"));
        let parse = |args: &[&str]| {
            let matches = command.clone().try_get_matches_from(args).unwrap();
            super::RuntimeConfig::from_arg_matches(&matches)
                .unwrap()
                .slo_targets()
        };
        assert!(!parse(&["test"]).active());
        assert_eq!(parse(&["test"]), crate::sched::slo::Targets::default());
        let both = parse(&["test", "--tbt-slo-ms", "500", "--ttft-slo-ms=30000"]);
        assert_eq!((both.tbt_ms, both.ttft_ms), (Some(500.0), Some(30000.0)));
        assert!(!parse(&["test", "--tbt-slo-ms", "0"]).active());
    }

    #[test]
    fn tail_sparse_ctx_defaults_on_and_zero_turns_it_off() {
        use clap::{Args, FromArgMatches};
        let command = super::RuntimeConfig::augment_args(clap::Command::new("test"));
        for (args, want) in [
            (&["test"][..], Some(8192)),
            (&["test", "--amd-tail-sparse-ctx=0"][..], None),
            (&["test", "--amd-tail-sparse-ctx=32768"][..], Some(32768)),
        ] {
            let matches = command.clone().try_get_matches_from(args).unwrap();
            let cfg = super::RuntimeConfig::from_arg_matches(&matches).unwrap();
            assert_eq!(cfg.amd_tail_sparse_ctx(), want);
        }
    }

    #[test]
    fn compatibility_overrides_apply_only_without_initialized_cli() {
        assert_eq!(super::select_compat(true, Some(false), false), true);
        assert_eq!(super::select_compat(true, Some(false), true), false);
        assert_eq!(
            super::select_compat(Some(7_u64), Some(None), false),
            Some(7)
        );
        assert_eq!(super::select_compat(Some(7_u64), None, true), Some(7));
    }

    #[test]
    fn shared_prefix_defaults_on_with_rollback() {
        use clap::{Args, FromArgMatches};
        let command = super::RuntimeConfig::augment_args(clap::Command::new("test"));
        assert_eq!(
            command
                .get_arguments()
                .find(|arg| arg.get_id() == "prefix_cache")
                .unwrap()
                .get_default_values(),
            ["true"]
        );
        let defaults = super::RuntimeConfig::from_arg_matches(
            &command.clone().try_get_matches_from(["test"]).unwrap(),
        )
        .unwrap();
        assert!(defaults.prefix_cache);
        assert!(!defaults.fusion && !defaults.pf_defer_decode);
        assert!(!defaults.pf_rotate());
        assert_eq!(defaults.objective, crate::serve::policy::Objective::Auto);
        assert_eq!(
            (
                defaults.nv.multistep,
                defaults.nv.decode_pipeline,
                defaults.co_sched
            ),
            (None, None, None)
        );
        assert_eq!(defaults.amd.packed_prefill_route, None);
        assert!(!defaults.amd.token_batch_wide_tiles);

        let matches = command
            .try_get_matches_from([
                "test",
                "--prefix-cache=false",
                "--vmm-prefix=true",
                "--vmm-cache-mib=512",
            ])
            .unwrap();
        let config = super::RuntimeConfig::from_arg_matches(&matches).unwrap();
        assert!(!config.prefix_cache);
        assert_eq!(config.vmm_cache_mib, Some(512));
        // Explicit MiB wins over the percentage, whatever the device size.
        assert_eq!(config.prefix_cache_cap_bytes(192 << 30), 512 << 20);
        #[cfg(feature = "cuda")]
        assert_eq!(config.nv_vmm_prefix(), Some(false));
    }

    #[test]
    fn decode_min_rung_defaults_to_eight_and_one_turns_it_off() {
        use clap::{Args, FromArgMatches};
        let command = super::RuntimeConfig::augment_args(clap::Command::new("test"));
        for (args, want) in [
            (&["test"][..], 8),
            (&["test", "--decode-min-rung=1"][..], 1),
            (&["test", "--decode-min-rung=0"][..], 1),
            (&["test", "--decode-min-rung=16"][..], 16),
        ] {
            let matches = command.clone().try_get_matches_from(args).unwrap();
            let cfg = super::RuntimeConfig::from_arg_matches(&matches).unwrap();
            assert_eq!(cfg.amd_decode_min_rung(), want);
        }
    }

    #[test]
    fn prefix_cache_defaults_to_auto_with_a_bounded_budget_and_explicit_overrides() {
        use clap::{Args, FromArgMatches};
        let command = super::RuntimeConfig::augment_args(clap::Command::new("test"));
        let prefix = command
            .get_arguments()
            .find(|arg| arg.get_id() == "vmm_prefix")
            .unwrap();
        assert!(prefix.get_default_values().is_empty());
        let budget = command
            .get_arguments()
            .find(|arg| arg.get_id() == "vmm_cache_mib")
            .unwrap();
        assert!(budget.get_default_values().is_empty());
        // No static cap by default: dynamic headroom budgeting partitions usable VRAM.
        let matches = command.clone().try_get_matches_from(["test"]).unwrap();
        let config = super::RuntimeConfig::from_arg_matches(&matches).unwrap();
        assert_eq!(config.prefix_cache_cap_bytes(80 << 30), 0);
        assert_eq!(config.prefix_cache_cap_bytes(0), 0);
        // An explicit --vmm-cache-mib sets the soft cap.
        let matches = command
            .clone()
            .try_get_matches_from(["test", "--vmm-cache-mib=4096"])
            .unwrap();
        let config = super::RuntimeConfig::from_arg_matches(&matches).unwrap();
        assert_eq!(config.prefix_cache_cap_bytes(80 << 30), 4096 << 20);
        for (flag, expected) in [("--vmm-prefix", true), ("--vmm-prefix=false", false)] {
            let matches = command
                .clone()
                .try_get_matches_from(["test", flag])
                .unwrap();
            assert_eq!(
                super::RuntimeConfig::from_arg_matches(&matches)
                    .unwrap()
                    .nv
                    .vmm_prefix,
                Some(expected)
            );
        }
    }

    #[test]
    fn vmm_cache_min_free_derives_from_the_device_and_free_after_load() {
        use clap::{Args, FromArgMatches};
        let command = super::RuntimeConfig::augment_args(clap::Command::new("test"));
        let config = super::RuntimeConfig::from_arg_matches(
            &command.clone().try_get_matches_from(["test"]).unwrap(),
        )
        .unwrap();
        let four_pct = ((80u64 << 30) as f64 * 0.04) as u64 >> 20 << 20;
        assert_eq!(
            config.vmm_cache_min_free_bytes(80 << 30, None),
            Some(four_pct)
        );
        let two_pct = ((80u64 << 30) as f64 * 0.02) as u64 >> 20 << 20;
        assert_eq!(
            config.vmm_cache_min_free_bytes(80 << 30, Some(60 << 30)),
            Some(two_pct)
        );
        // A card whose rings leave 5 GiB free keeps an eighth of it, not 10% of the device.
        assert_eq!(
            config.vmm_cache_min_free_bytes(80 << 30, Some(5 << 30)),
            Some(640 << 20)
        );
        assert_eq!(
            config.vmm_cache_min_free_bytes(80 << 30, Some(14546 << 20)),
            Some(two_pct)
        );
        // 5.4 GiB free cannot hold 2% plus 5% of cache room: an eighth.
        assert_eq!(
            config.vmm_cache_min_free_bytes(80 << 30, Some(5530 << 20)),
            Some(691 << 20)
        );
        let config = super::RuntimeConfig::from_arg_matches(
            &command
                .clone()
                .try_get_matches_from(["test", "--vmm-cache-min-free-mib=100"])
                .unwrap(),
        )
        .unwrap();
        assert_eq!(
            config.vmm_cache_min_free_bytes(80 << 30, Some(5 << 30)),
            Some(100 << 20)
        );
        let config = super::RuntimeConfig::from_arg_matches(
            &command
                .try_get_matches_from(["test", "--vmm-cache-min-free-mib=0"])
                .unwrap(),
        )
        .unwrap();
        assert_eq!(
            config.vmm_cache_min_free_bytes(80 << 30, Some(5 << 30)),
            None
        );
    }

    #[test]
    fn amd_shared_prefix_defaults_to_auto_and_accepts_explicit_overrides() {
        use clap::{Args, FromArgMatches};
        let command = super::RuntimeConfig::augment_args(clap::Command::new("test"));
        assert!(command
            .get_arguments()
            .find(|arg| arg.get_id() == "shared_prefix")
            .unwrap()
            .get_default_values()
            .is_empty());
        for (flag, expected) in [
            ("--amd-shared-prefix", true),
            ("--amd-shared-prefix=false", false),
        ] {
            let matches = command
                .clone()
                .try_get_matches_from(["test", flag])
                .unwrap();
            assert_eq!(
                super::RuntimeConfig::from_arg_matches(&matches)
                    .unwrap()
                    .amd
                    .shared_prefix,
                Some(expected)
            );
        }
    }

    #[test]
    fn amd_vmm_kv_defaults_to_auto_and_accepts_explicit_overrides() {
        use clap::{Args, FromArgMatches};
        let command = super::AmdRuntimeConfig::augment_args(clap::Command::new("test"));
        assert!(command
            .get_arguments()
            .find(|arg| arg.get_id() == "vmm_kv")
            .unwrap()
            .get_default_values()
            .is_empty());
        for (flag, expected) in [("--amd-vmm-kv", true), ("--amd-vmm-kv=false", false)] {
            let matches = command
                .clone()
                .try_get_matches_from(["test", flag])
                .unwrap();
            assert_eq!(
                super::AmdRuntimeConfig::from_arg_matches(&matches)
                    .unwrap()
                    .vmm_kv,
                Some(expected)
            );
        }
    }

    #[test]
    fn apple_channel_defaults_off_and_has_explicit_cli_overrides() {
        use clap::{Args, FromArgMatches};
        let command = super::AppleRuntimeConfig::augment_args(clap::Command::new("test"));
        let arg = command
            .get_arguments()
            .find(|a| a.get_id() == "ane_mlp")
            .unwrap();
        assert_eq!(arg.get_default_values(), ["false"]);
        for (flag, enabled) in [("--ane-mlp", true), ("--ane-mlp=false", false)] {
            let matches = command
                .clone()
                .try_get_matches_from([
                    "test",
                    flag,
                    "--ane-mlp-layers",
                    "2",
                    "--ane-mlp-placement",
                    "/tmp/probe",
                ])
                .unwrap();
            let config = super::AppleRuntimeConfig::from_arg_matches(&matches).unwrap();
            assert_eq!(config.ane_mlp, enabled);
            assert_eq!(config.ane_mlp_layers, Some(2));
            assert_eq!(
                config.ane_mlp_placement.as_deref(),
                Some(std::path::Path::new("/tmp/probe"))
            );
        }
    }

    #[test]
    fn live_kv_defaults_off_and_can_be_enabled_without_prefix_reuse() {
        use clap::{Args, FromArgMatches};
        let command = super::NvidiaRuntimeConfig::augment_args(clap::Command::new("test"));
        let arg = command
            .get_arguments()
            .find(|arg| arg.get_id() == "vmm_live")
            .unwrap();
        assert_eq!(arg.get_default_values(), ["false"]);
        let matches = command
            .try_get_matches_from(["test", "--vmm-live=true", "--vmm-prefix=false"])
            .unwrap();
        let config = super::NvidiaRuntimeConfig::from_arg_matches(&matches).unwrap();
        assert!(config.vmm_live);
        assert_eq!(config.vmm_prefix, Some(false));
        assert_eq!(config.vmm_live_rings, None);
        let command = super::NvidiaRuntimeConfig::augment_args(clap::Command::new("test"));
        let arg = command
            .get_arguments()
            .find(|arg| arg.get_id() == "vmm_live_rings")
            .unwrap();
        assert!(arg.get_default_values().is_empty());
        let matches = command
            .try_get_matches_from(["test", "--vmm-live=true", "--vmm-live-rings=true"])
            .unwrap();
        assert_eq!(
            super::NvidiaRuntimeConfig::from_arg_matches(&matches)
                .unwrap()
                .vmm_live_rings,
            Some(true)
        );
        let command = super::NvidiaRuntimeConfig::augment_args(clap::Command::new("test"));
        let matches = command
            .try_get_matches_from(["test", "--vmm-live-rings=false"])
            .unwrap();
        assert_eq!(
            super::NvidiaRuntimeConfig::from_arg_matches(&matches)
                .unwrap()
                .vmm_live_rings,
            Some(false)
        );
    }

    /// The startup replay line goes to the journal: API keys must not.
    #[test]
    fn serve_replay_redacts_secrets() {
        use clap::Args;
        let command = super::RuntimeConfig::augment_args(clap::Command::new("plowrt"));
        let matches = command
            .try_get_matches_from([
                "plowrt",
                "--api-key",
                "sk-live-123",
                "--session-ttl-ms",
                "5000",
            ])
            .unwrap();
        let replay = super::serve_replay(&matches);
        assert_eq!(
            replay.get("PLOW_API_KEYS").map(String::as_str),
            Some("<redacted>")
        );
        assert_eq!(
            replay.get("PLOW_SESSION_TTL_MS").map(String::as_str),
            Some("5000")
        );
        assert!(!format!("{replay:?}").contains("sk-live-123"));
        let exit = super::RuntimeConfig::augment_args(clap::Command::new("plowrt"));
        use clap::FromArgMatches;
        let parse = |args: &[&str]| {
            super::RuntimeConfig::from_arg_matches(
                &exit.clone().try_get_matches_from(args).unwrap(),
            )
            .unwrap()
        };
        assert!(!parse(&["plowrt"]).exit_on_engine_death);
        assert!(parse(&["plowrt", "--exit-on-engine-death"]).exit_on_engine_death);
        for secret in [
            "PLOW_API_KEYS",
            "HF_TOKEN",
            "AWS_SECRET_ACCESS_KEY",
            "DB_PASSWORD",
            "X_KEY",
        ] {
            assert!(super::is_secret_env(secret), "{secret}");
        }
        for knob in [
            "PLOW_TOKEN_BATCH",
            "PLOW_SESSION_TTL_MS",
            "PLOW_KV_POOL_MIB",
        ] {
            assert!(!super::is_secret_env(knob), "{knob}");
        }
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn per_model_live_rings_and_pinned_residency() {
        use clap::Parser;
        #[derive(Parser)]
        struct Cli {
            #[command(flatten)]
            cfg: super::RuntimeConfig,
        }
        let root =
            std::env::temp_dir().join(format!("plow-live-rings-models-{}", std::process::id()));
        let (llm, tts) = (root.join("llm"), root.join("tts"));
        for (dir, name) in [(&llm, "gemma-4-e4b"), (&tts, "chatterbox-mtl")] {
            std::fs::create_dir_all(dir).unwrap();
            std::fs::write(
                dir.join("weights.json"),
                format!(r#"{{"served_name": "{name}"}}"#),
            )
            .unwrap();
        }
        let cfg = Cli::parse_from([
            "plowrt",
            "--vmm-live-rings-models",
            "qwen3-asr, gemma-4-e4b",
            "--vmm-live-rings=false",
        ])
        .cfg;
        assert_eq!(cfg.nv_vmm_live_rings_for(&llm), Some(true));
        assert!(cfg.nv_vmm_live_rings_explicitly_pinned(&llm));
        assert_eq!(
            cfg.nv_vmm_live_rings_for(&tts),
            Some(false),
            "an unlisted model keeps the global setting"
        );
        assert!(!cfg.nv_vmm_live_rings_explicitly_pinned(&tts));
        assert_eq!(
            cfg.nv_vmm_live_rings_for(&root.join("missing")),
            Some(false)
        );
        assert!(!cfg.nv_vmm_live_rings_explicitly_pinned(&root.join("missing")));
        assert!(!cfg.nv.pin_resident);
        let cfg = Cli::parse_from([
            "plowrt",
            "--pin-resident",
            "--live-ctx-models",
            "chatterbox-mtl=512",
        ])
        .cfg;
        assert!(cfg.nv.pin_resident);
        assert_eq!(cfg.nv.vmm_live_rings_models, None);
        assert_eq!(cfg.live_ctx_for(&tts), Some(512));
        assert_eq!(cfg.live_ctx_for(&llm), cfg.live_ctx());
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn device_state_clear_defaults_on_and_has_a_false_rollback() {
        use clap::{Args, FromArgMatches};

        let command = super::AmdRuntimeConfig::augment_args(clap::Command::new("test"));
        let arg = command
            .get_arguments()
            .find(|arg| arg.get_id() == "state_clear_device")
            .expect("state-clear argument");
        assert_eq!(arg.get_default_values(), ["true"]);

        let matches = command
            .try_get_matches_from(["test", "--amd-state-clear-device=false"])
            .expect("explicit state-clear rollback");
        let config = super::AmdRuntimeConfig::from_arg_matches(&matches).expect("AMD config");
        assert!(!config.state_clear_device);
    }

    #[test]
    fn pf_hold_parses_rows_ms_and_min_decode() {
        assert_eq!(super::parse_pf_hold("8192"), Some((8192, 400.0, 16)));
        assert_eq!(super::parse_pf_hold("4096, 250"), Some((4096, 250.0, 16)));
        assert_eq!(super::parse_pf_hold("2048,100,8"), Some((2048, 100.0, 8)));
        assert_eq!(super::parse_pf_hold("0"), None);
        assert_eq!(super::parse_pf_hold(""), None);
        assert_eq!(super::parse_pf_hold("8192,x"), None);
        assert_eq!(super::parse_pf_hold("8192,1,2,3"), None);
    }

    #[test]
    fn tp_prefill_segment_major_defaults_on_and_has_a_false_rollback() {
        use clap::{Args, FromArgMatches};

        let command = super::AmdRuntimeConfig::augment_args(clap::Command::new("test"));
        let arg = command
            .get_arguments()
            .find(|arg| arg.get_id() == "tp_prefill_segment_major")
            .expect("TP prefill segment-major argument");
        assert_eq!(arg.get_default_values(), ["true"]);

        let matches = command
            .try_get_matches_from(["test", "--amd-tp-prefill-segment-major=false"])
            .expect("explicit TP prefill segment-major rollback");
        let config = super::AmdRuntimeConfig::from_arg_matches(&matches).expect("AMD config");
        assert!(!config.tp_prefill_segment_major);
    }

    #[test]
    fn packed_prefill_route_defaults_to_auto_and_prefill_budget_to_the_widest_launch() {
        use clap::{Args, FromArgMatches};

        // UNSET IS AUTOMATIC, NOT OFF. The route follows the packet: `exec/amd.rs` arms it when
        // the blob carries packed-prefill siblings or token-batch bodies and refuses by object
        // name when a family object is missing. `=false` is the rollback; `=true` forces the
        // load on a packet without siblings (the legacy opt-in).
        let command = super::AmdRuntimeConfig::augment_args(clap::Command::new("test"));
        let arg = command
            .get_arguments()
            .find(|arg| arg.get_id() == "packed_prefill_route")
            .expect("packed-prefill route argument");
        assert!(arg.get_default_values().is_empty());
        for (flag, want) in [
            ("--amd-packed-prefill-route=true", Some(true)),
            ("--amd-packed-prefill-route=false", Some(false)),
        ] {
            let matches = command
                .clone()
                .try_get_matches_from(["test", flag])
                .expect("explicit packed-prefill route");
            assert_eq!(
                super::AmdRuntimeConfig::from_arg_matches(&matches)
                    .expect("AMD config")
                    .packed_prefill_route,
                want
            );
        }
        let matches = command
            .clone()
            .try_get_matches_from(["test"])
            .expect("unset packed-prefill route");
        assert_eq!(
            super::AmdRuntimeConfig::from_arg_matches(&matches)
                .expect("AMD config")
                .packed_prefill_route,
            None
        );

        // The KDA family object is a SEPARATE axis and defaults ON: it doubles as the
        // spill-isolation object for ordinary KDA prefill segments, which needs no packing.
        let arg = command
            .get_arguments()
            .find(|arg| arg.get_id() == "kda_family_route")
            .expect("KDA family route argument");
        assert_eq!(arg.get_default_values(), ["true"]);

        // Admission rotates only under a per-request chunk cap.
        let shared = super::RuntimeConfig::augment_args(clap::Command::new("test"));
        let cfg = |args: &[&str]| {
            let matches = shared
                .clone()
                .try_get_matches_from(args)
                .expect("runtime args");
            super::RuntimeConfig::from_arg_matches(&matches).expect("runtime config")
        };
        let unset = cfg(&["test"]);
        assert!(!unset.pf_rotate());
        assert!(cfg(&["test", "--pf-chunk=8192"]).pf_rotate());

        // The step budget: unset is the widest launch on both vendors; an explicit value clamps
        // both.
        assert_eq!(unset.pf_interleave_rows(), usize::MAX);
        assert_eq!(unset.pf_interleave_amd(), 0);
        let capped = cfg(&["test", "--pf-interleave=512"]);
        assert_eq!(capped.pf_interleave_rows(), 512);
        assert_eq!(capped.pf_interleave_amd(), 512);
        assert_eq!(
            cfg(&["test", "--pf-interleave=0"]).pf_interleave_rows(),
            usize::MAX
        );
    }

    #[test]
    fn phase_objects_default_off_and_have_an_explicit_opt_in() {
        use clap::{Args, FromArgMatches};

        let command = super::AmdRuntimeConfig::augment_args(clap::Command::new("test"));
        let arg = command
            .get_arguments()
            .find(|arg| arg.get_id() == "phase_objects")
            .expect("phase-object argument");
        assert_eq!(arg.get_default_values(), ["false"]);

        let matches = command
            .try_get_matches_from(["test", "--amd-phase-objects=true"])
            .expect("explicit phase-object opt-in");
        let config = super::AmdRuntimeConfig::from_arg_matches(&matches).expect("AMD config");
        assert!(config.phase_objects);
    }

    #[test]
    fn moe_stage1_a4_reuse_defaults_on_and_has_a_false_rollback() {
        use clap::{Args, FromArgMatches};

        let command = super::AmdRuntimeConfig::augment_args(clap::Command::new("test"));
        let arg = command
            .get_arguments()
            .find(|arg| arg.get_id() == "moe_stage1_a4_reuse")
            .expect("MoE stage-1 A4 reuse argument");
        assert_eq!(arg.get_default_values(), ["true"]);

        let matches = command
            .try_get_matches_from(["test", "--amd-moe-stage1-a4-reuse=false"])
            .expect("explicit MoE stage-1 A4 reuse rollback");
        let config = super::AmdRuntimeConfig::from_arg_matches(&matches).expect("AMD config");
        assert!(!config.moe_stage1_a4_reuse);
    }

    /// A `RuntimeConfig` field that nothing reads is a CLI flag that silently does nothing.
    ///
    /// This is not hypothetical and it is why the test exists: `amd.trace_raw` was parsed here,
    /// carried a `--trace-raw` flag, and had NO reader anywhere — while `main.rs` and
    /// `exec/amd.rs` read `PLOW_TRACE_RAW` through `env::var_os` in four places. The env var
    /// worked, so nothing looked broken; the flag was decoration. Same duplicated-parse shape as
    /// the `PLOW_XR_CUS` defect, and `devgen::emit_config` already carries the twin of this test.
    ///
    /// Coarse on purpose — "does any plowrt source mention `.field`". A
    /// reachability analysis needs the feature cross-product and a wrong one fails working
    /// builds; naming is the cheap 90%, and what it catches is "nobody named it at all".
    #[test]
    fn every_field_has_a_reader() {
        let src_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        let me = std::fs::read_to_string(src_dir.join("config.rs")).expect("own source");

        // Field names from the struct bodies, not a hand-kept list — a hand-kept list is the
        // thing that goes stale when someone adds a field.
        let mut fields: Vec<String> = Vec::new();
        for marker in [
            "pub struct RuntimeConfig {",
            "pub struct NvidiaRuntimeConfig {",
            "pub struct AmdRuntimeConfig {",
            "pub struct AppleRuntimeConfig {",
        ] {
            let start = me
                .find(marker)
                .unwrap_or_else(|| panic!("{marker} not found"));
            let body = &me[start..];
            let end = body.find("\n}").expect("struct end");
            for line in body[..end].lines() {
                if let Some(rest) = line.trim().strip_prefix("pub ") {
                    if let Some((name, _)) = rest.split_once(':') {
                        fields.push(name.to_string());
                    }
                }
            }
        }
        assert!(
            fields.len() > 30,
            "parsed {} fields; the parser is wrong",
            fields.len()
        );

        let others: String = walk(&src_dir);
        assert!(!others.is_empty(), "no runtime sources readable");
        let readers = format!("{me}\n{others}");

        let dead: Vec<&String> = fields
            .iter()
            // `amd`/`nvidia` are the sub-struct handles; reads go through them as `.amd.x`.
            .filter(|f| !readers.contains(&format!(".{f}")))
            .collect();
        assert!(
            dead.is_empty(),
            "RuntimeConfig fields parsed but never read: {dead:?}. Each is a --flag that does \
             nothing while its env var keeps working through a direct read elsewhere, which is \
             exactly how `trace_raw` went unnoticed. Wire it, or delete the field and leave the \
             env var to whoever already reads it."
        );
    }

    /// The inverse: a knob read straight from the environment, bypassing `RuntimeConfig`.
    /// Such a knob has no `--flag`, is absent from `--help`, and cannot be set any other way.
    #[test]
    fn no_raw_env_reads() {
        let src_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        let mut offenders: Vec<String> = Vec::new();
        for (path, text) in files(&src_dir) {
            if path.file_name().is_some_and(|n| n == "config.rs") {
                continue;
            }
            // Whole-file test modules (`exec/amd/tests.rs`, `*_tests.rs`) are `#[cfg(test)]`
            // at their `mod` declaration, so the inline marker below never appears in them;
            // their fixture reads (`PLOW_TEST_*`) are exempt for the same reason as below.
            if path.file_name().is_some_and(|n| {
                let n = n.to_string_lossy();
                n == "tests.rs" || n.ends_with("_tests.rs")
            }) {
                continue;
            }
            // A `#[cfg(test)] mod tests` reads the environment to locate FIXTURES, not to
            // configure the runtime: `PLOW_DSA_VERIFY_CKPT` points an `#[ignore]`d test at a
            // 200 GiB checkpoint and has no business in `--help`. The rule this guard enforces
            // is about knobs a SERVE honours, so it stops at the test module.
            //
            // Both lines are required, and the attribute alone is not enough: a bare
            // `#[cfg(test)]` on a single item would otherwise blind the scan for the rest of
            // the file. Test modules are last and are spelled this way throughout the crate.
            let lines: Vec<&str> = text.lines().collect();
            let cut = lines
                .windows(2)
                .position(|w| {
                    let attr = w[0].trim();
                    (attr == "#[cfg(test)]" || attr.starts_with("#[cfg(all(test, "))
                        && w[1].trim_start().starts_with("mod tests")
                })
                .unwrap_or(lines.len());
            for (i, line) in lines[..cut].iter().enumerate() {
                for pat in ["std::env::var(\"", "std::env::var_os(\""] {
                    let Some(pos) = line.find(pat) else { continue };
                    let rest = &line[pos + pat.len()..];
                    let Some(end) = rest.find('"') else { continue };
                    let var = &rest[..end];
                    if var.starts_with("PLOW_") || var.starts_with("GLM_") {
                        let f = path.file_name().unwrap().to_string_lossy().to_string();
                        offenders.push(format!("{f}:{} {var}", i + 1));
                    }
                }
            }
        }
        assert!(
            offenders.is_empty(),
            "plowrt reads these knobs straight from the environment, bypassing RuntimeConfig: \
             {offenders:?}. Declare the field (with its `env =` attribute) and read it via \
             `RuntimeConfig::get()`, so the knob also has a CLI flag and shows up in --help."
        );
    }

    fn files(dir: &std::path::Path) -> Vec<(std::path::PathBuf, String)> {
        let mut out = Vec::new();
        let Ok(rd) = std::fs::read_dir(dir) else {
            return out;
        };
        for e in rd.filter_map(|e| e.ok()) {
            let p = e.path();
            if p.is_dir() {
                out.extend(files(&p));
            } else if p.extension().is_some_and(|x| x == "rs") {
                if let Ok(t) = std::fs::read_to_string(&p) {
                    out.push((p, t));
                }
            }
        }
        out
    }

    fn walk(dir: &std::path::Path) -> String {
        files(dir).into_iter().map(|(_, t)| t).collect()
    }
}

#[cfg(test)]
mod host_kvcache_size_tests {
    use super::{parse_host_kvcache_size as parse, HostKvcacheSize::*};

    #[test]
    fn parses_binary_mb_and_gb_in_any_case() {
        assert_eq!(parse("65536MB"), Ok(Bytes(64 << 30)));
        assert_eq!(parse("64GB"), Ok(Bytes(64 << 30)));
        assert_eq!(parse("64 gb"), Ok(Bytes(64 << 30)));
        assert_eq!(parse("512Mb"), Ok(Bytes(512 << 20)));
        assert_eq!(parse("0"), Ok(Bytes(0)));
        assert_eq!(parse("0GB"), Ok(Bytes(0)));
        assert_eq!(parse("auto"), Ok(Auto));
        assert_eq!(parse("AUTO"), Ok(Auto));
    }

    #[test]
    fn refuses_a_bare_number_and_garbage() {
        let bare = parse("65536").unwrap_err();
        assert!(bare.contains("did you mean 65536MB"), "{bare}");
        for bad in [
            "", "MB", "64KB", "64 G", "1.5GB", "-1GB", "+64GB", "64GiB", "x64MB",
        ] {
            assert!(parse(bad).is_err(), "{bad}");
        }
        assert!(parse("18446744073709551615GB").is_err());
    }
}

#[cfg(test)]
mod listen_audio_tests {
    use clap::Parser;

    #[derive(Parser)]
    struct Cli {
        #[command(flatten)]
        cfg: super::RuntimeConfig,
    }

    #[test]
    fn listen_audio_flags_default_off_and_parse() {
        let cfg = Cli::parse_from(["plowrt"]).cfg;
        assert!(!cfg.asr_listen_input_gain && !cfg.asr_listen_audio_stats);
        assert_eq!(cfg.asr_listen_highpass_hz, 0.0);
        assert_eq!(cfg.asr_listen_vad_threshold, None);
        assert_eq!(
            (
                cfg.asr_listen_endpointing_silent_pct,
                cfg.asr_listen_min_speech_ms
            ),
            (100, 120)
        );
        assert_eq!(cfg.asr_listen_agc(), Default::default());

        let cfg = Cli::parse_from([
            "plowrt",
            "--asr-listen-input-gain",
            "--asr-listen-gain-target-dbfs",
            "-30",
            "--asr-listen-gain-min-db=-6.5",
            "--asr-listen-gain-max-db",
            "12",
            "--asr-listen-gain-noise-ceiling-dbfs",
            "-50",
            "--asr-listen-highpass-hz",
            "80",
            "--asr-listen-vad-threshold",
            "0.6",
            "--asr-listen-endpointing-silent-pct",
            "80",
            "--asr-listen-audio-stats=true",
        ])
        .cfg;
        assert!(cfg.asr_listen_input_gain && cfg.asr_listen_audio_stats);
        let agc = cfg.asr_listen_agc();
        assert_eq!((agc.target_db, agc.max_db, agc.min_db), (-30.0, 12.0, -6.5));
        assert_eq!(agc.noise_ceiling_db, Some(-50.0));
        assert_eq!(cfg.asr_listen_highpass_hz, 80.0);
        assert_eq!(cfg.asr_listen_vad_threshold, Some(0.6));
        assert_eq!(cfg.asr_listen_endpointing_silent_pct, 80);
        let zero = Cli::parse_from(["plowrt", "--asr-listen-highpass-hz", "0.0"]).cfg;
        assert_eq!(zero.asr_listen_highpass_hz, 0.0);
    }

    #[test]
    fn listen_audio_flags_refuse_values_out_of_range() {
        for bad in [
            ["--asr-listen-gain-target-dbfs", "0"],
            ["--asr-listen-gain-max-db", "60"],
            ["--asr-listen-gain-min-db", "3"],
            ["--asr-listen-gain-noise-ceiling-dbfs", "-5"],
            ["--asr-listen-highpass-hz", "5"],
            ["--asr-listen-highpass-hz", "nan"],
            ["--asr-listen-vad-threshold", "1.5"],
            ["--asr-listen-endpointing-silent-pct", "20"],
            ["--asr-listen-min-speech-ms", "5"],
        ] {
            assert!(
                Cli::try_parse_from(["plowrt", bad[0], bad[1]]).is_err(),
                "{bad:?}"
            );
        }
    }
}
