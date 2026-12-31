//! Leher's ElevenLabs-style wire protocol, using the same speech path as OpenAI requests.
use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;

use axum::body::{Body, Bytes};
use axum::extract::ws::{CloseFrame, Message, WebSocket, WebSocketUpgrade};
use axum::extract::{OriginalUri, Path, Query, State};
use axum::http::{header, HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use base64::{engine::general_purpose::STANDARD, Engine as _};
use futures::{FutureExt, StreamExt};
use serde::Deserialize;
use serde_json::{json, Value};
use tokio::sync::mpsc;
use tokio::time::{timeout, Instant};

use super::api::SpeechSpec;
use super::serving::{speech, speech_spec, SpeechRequest};
use crate::serve::AppState;

pub(crate) fn routes(router: Router<Arc<AppState>>) -> Router<Arc<AppState>> {
    router
        .route("/readyz", get(ready))
        .route("/v1/voices", get(voices))
        .route("/v1/text-to-speech/:voice_id", post(http))
        .route("/v1/text-to-speech/:voice_id/stream", post(http))
        .route("/v1/text-to-speech/:voice_id/stream-input", get(ws))
        .route("/v1/text-to-speech/:voice_id/multi-stream-input", get(ws))
}

async fn ready(state: State<Arc<AppState>>) -> impl IntoResponse {
    let (code, _) = crate::serve::healthz(state).await;
    (code, Json(json!({"ready":code.is_success()})))
}

fn catalog<'a>(
    state: &'a AppState,
    params: &HashMap<String, String>,
) -> impl Iterator<Item = (String, SpeechSpec)> + 'a {
    // Provider model_id values are advisory. An explicit PlowRT model must match.
    let model = params
        .get("model")
        .or_else(|| {
            params
                .get("model_id")
                .filter(|m| state.model_is_hosted(m) || state.registry.resolve(m).is_some())
        })
        .map(|m| state.registry.resolve(m).unwrap_or_else(|| m.clone()));
    let names = model.map_or_else(|| state.all_hosted_models(), |name| vec![name]);
    names
        .into_iter()
        .filter_map(move |name| speech_spec(state, &name).map(|spec| (name, spec)))
}

async fn voices(
    State(state): State<Arc<AppState>>,
    Query(params): Query<HashMap<String, String>>,
) -> Json<Value> {
    let mut cards = Vec::new();
    for (model, spec) in catalog(&state, &params) {
        for id in &spec.voices {
            let mut card = spec.presets.get(id).map(|p| p.card.clone()).unwrap_or_else(|| {
                json!({"voice_id":id,"name":id,"category":"synthetic","labels":{"gender":"","languages":spec.languages.join(",")}})
            });
            card["model"] = json!(model);
            cards.push(card);
        }
    }
    Json(json!({"voices":cards}))
}

#[derive(Clone, Copy)]
struct Format {
    rate: u32,
    ulaw: bool,
}

impl Format {
    fn parse(params: &HashMap<String, String>) -> Result<Self, String> {
        let format = params
            .get("output_format")
            .map_or("pcm_16000", String::as_str);
        let rate = match format {
            "ulaw_8000" | "pcm_8000" => 8000,
            "pcm_16000" => 16000,
            "pcm_22050" => 22050,
            "pcm_24000" => 24000,
            "pcm_44100" => 44100,
            "pcm_48000" => 48000,
            _ => return Err("unsupported output_format".into()),
        };
        Ok(Self {
            rate,
            ulaw: format == "ulaw_8000",
        })
    }

    fn encode(self, pcm: Bytes) -> Bytes {
        if !self.ulaw {
            return pcm;
        }
        pcm.chunks_exact(2)
            .map(|p| plow_voice::g711::encode_ulaw(i16::from_le_bytes([p[0], p[1]])))
            .collect::<Vec<u8>>()
            .into()
    }
}

#[derive(Deserialize, Default)]
struct Settings {
    speed: Option<f32>,
    stability: Option<f32>,
    style: Option<f32>,
    similarity_boost: Option<f32>,
    #[serde(rename = "use_speaker_boost")]
    _boost: Option<bool>,
}

impl Settings {
    fn validate(&self) -> Result<(), String> {
        if self.speed.is_some_and(|v| !(0.7..=1.2).contains(&v))
            || [self.stability, self.style, self.similarity_boost]
                .into_iter()
                .flatten()
                .any(|v| !(0.0..=1.0).contains(&v))
        {
            return Err("voice_settings out of range".into());
        }
        Ok(())
    }
}

#[derive(Deserialize)]
struct Input {
    text: Option<String>,
    context_id: Option<String>,
    voice_settings: Option<Settings>,
    #[serde(default)]
    flush: bool,
    #[serde(default)]
    close_context: bool,
    #[serde(default)]
    close_socket: bool,
}

impl Input {
    fn validate(&self, multi: bool) -> Result<(), String> {
        if let Some(id) = &self.context_id {
            if !multi
                || id.is_empty()
                || id.len() > 128
                || !id
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b"._:-".contains(&b))
            {
                return Err("invalid context_id".into());
            }
        }
        if self.text.as_ref().is_some_and(|s| s.chars().count() > 5000) {
            return Err("text exceeds 5000 characters".into());
        }
        if let Some(settings) = &self.voice_settings {
            settings.validate()?;
        }
        if self.close_socket {
            return Ok(());
        }
        if self.close_context {
            return self
                .context_id
                .as_ref()
                .map(|_| ())
                .ok_or_else(|| "close_context needs a context_id".into());
        }
        if multi
            && self.context_id.is_none()
            && (self.flush || self.text.as_ref().is_some_and(|s| !s.is_empty()))
        {
            return Err("text and flush need a context_id".into());
        }
        if self.text.is_none() && !self.flush {
            return Err("message has nothing to do".into());
        }
        Ok(())
    }
}

#[derive(Clone)]
struct Target {
    model: String,
    voice: String,
    language: Option<String>,
    format: Format,
}

impl Target {
    fn resolve(
        models: impl Iterator<Item = (String, SpeechSpec)>,
        voice: String,
        query: &HashMap<String, String>,
    ) -> Result<Self, String> {
        let mut matches = models.filter(|(_, spec)| spec.voices.contains(&voice));
        let (model, spec) = matches
            .next()
            .ok_or_else(|| format!("unknown voice {voice:?}"))?;
        if matches.next().is_some() {
            return Err("ambiguous voice, select a model with ?model=".into());
        }
        Ok(Self {
            model,
            voice,
            language: query
                .get("language_code")
                .filter(|_| !spec.languages.is_empty())
                .cloned(),
            format: Format::parse(query)?,
        })
    }

    fn request(&self, text: String, speed: Option<f32>, stream: bool) -> SpeechRequest {
        SpeechRequest {
            model: self.model.clone(),
            voice: self.voice.clone(),
            language: self.language.clone(),
            input: text,
            response_format: Some("pcm".into()),
            sample_rate: Some(self.format.rate),
            speed,
            stream,
            ..Default::default()
        }
    }
}

async fn http(
    state: State<Arc<AppState>>,
    Path(voice): Path<String>,
    Query(params): Query<HashMap<String, String>>,
    OriginalUri(uri): OriginalUri,
    headers: HeaderMap,
    Json(input): Json<Input>,
) -> Response {
    let bad = |msg: String| {
        (
            StatusCode::UNPROCESSABLE_ENTITY,
            Json(json!({"detail":msg})),
        )
            .into_response()
    };
    let target = match Target::resolve(catalog(&state, &params), voice, &params) {
        Ok(t) => t,
        Err(e) => return bad(e),
    };
    if let Err(e) = input.validate(false) {
        return bad(e);
    }
    let Some(text) = input.text else {
        return bad("text required".into());
    };
    let req = target.request(
        text,
        input.voice_settings.and_then(|s| s.speed),
        uri.path().ends_with("/stream"),
    );
    let response = speech(state, headers, Ok(Json(req))).await;
    if !target.format.ulaw || !response.status().is_success() {
        return response;
    }
    let (mut parts, body) = response.into_parts();
    parts.headers.remove(header::CONTENT_LENGTH);
    parts.headers.insert(
        header::CONTENT_TYPE,
        header::HeaderValue::from_static("audio/basic"),
    );
    Response::from_parts(
        parts,
        Body::from_stream(
            body.into_data_stream()
                .map(move |item| item.map(|b| target.format.encode(b))),
        ),
    )
}

fn connection(query: &HashMap<String, String>) -> Result<(bool, Duration), String> {
    let mode = query
        .get("auto_mode")
        .is_some_and(|s| s.eq_ignore_ascii_case("true"));
    let seconds = query
        .get("inactivity_timeout")
        .map_or(Ok(20), |s| s.parse::<u64>())
        .map_err(|_| "inactivity_timeout must be an integer")?;
    if !(5..=180).contains(&seconds) {
        return Err("inactivity_timeout must be 5..180 seconds".into());
    }
    Ok((mode, Duration::from_secs(seconds)))
}

async fn ws(
    State(state): State<Arc<AppState>>,
    Path(voice): Path<String>,
    Query(query): Query<HashMap<String, String>>,
    OriginalUri(uri): OriginalUri,
    upgrade: WebSocketUpgrade,
) -> Response {
    let multi = uri.path().ends_with("/multi-stream-input");
    upgrade
        .max_message_size(1024 * 1024)
        .max_frame_size(1024 * 1024)
        .on_upgrade(move |mut socket| async move {
            let (target, (auto, idle)) = match (
                Target::resolve(catalog(&state, &query), voice, &query),
                connection(&query),
            ) {
                (Ok(t), Ok(opts)) => (t, opts),
                (Err(e), _) | (_, Err(e)) => {
                    close(&mut socket, 1008, e).await;
                    return;
                }
            };
            let (code, reason) = session(&mut socket, state, target, multi, auto, idle).await;
            close(&mut socket, code, reason).await;
        })
}

async fn close(socket: &mut WebSocket, code: u16, mut reason: String) {
    while reason.len() > 120 {
        reason.pop();
    }
    let _ = timeout(
        Duration::from_secs(2),
        socket.send(Message::Close(Some(CloseFrame {
            code,
            reason: reason.into(),
        }))),
    )
    .await;
}

// Leher reports estimated word boundaries. Hold incomplete words and account for
// the whole elapsed span on the next boundary, including the trailing space.
struct Alignment {
    chars: Vec<char>,
    sent: usize,
    elapsed: f64,
    covered: u64,
}

impl Alignment {
    fn new(text: &str) -> Self {
        Self {
            chars: text.trim().chars().chain([' ']).collect(),
            sent: 0,
            elapsed: 0.0,
            covered: 0,
        }
    }
    fn take(&mut self, ms: f64, last: bool) -> Value {
        self.elapsed += ms;
        let mut end = self.chars.len();
        if !last {
            let mut budget = self.elapsed * 0.012;
            end = 0;
            for (i, c) in self.chars.iter().enumerate() {
                budget -= if c.is_numeric() {
                    5.0
                } else if *c == '₹' {
                    7.0
                } else {
                    1.0
                };
                if budget < 0.0 || i + 1 == self.chars.len() {
                    break;
                }
                if *c == ' ' {
                    end = i + 1
                }
            }
        }
        if end <= self.sent {
            return Value::Null;
        }
        let chars = &self.chars[self.sent..end];
        let n = chars.len() as u64;
        let span = (self.elapsed.round() as u64).saturating_sub(self.covered);
        let at = |i: u64| (span * i + n / 2) / n;
        let starts = (0..n).map(at).collect::<Vec<_>>();
        let durations = (0..n).map(|i| at(i + 1) - at(i)).collect::<Vec<_>>();
        self.covered += span;
        self.sent = end;
        json!({"chars":chars,"charStartTimesMs":starts,"charDurationsMs":durations})
    }
}

struct Output {
    generation: u64,
    data: Result<Option<Value>, u16>,
}

async fn generate(
    state: Arc<AppState>,
    target: Target,
    speed: Option<f32>,
    mut segments: mpsc::Receiver<String>,
    tx: mpsc::Sender<Output>,
    generation: u64,
) {
    while let Some(text) = segments.recv().await {
        let mut alignment = Alignment::new(&text);
        let req = target.request(text, speed, true);
        let r = speech(State(state.clone()), HeaderMap::new(), Ok(Json(req))).await;
        if !r.status().is_success() {
            let code = match r.status() {
                StatusCode::TOO_MANY_REQUESTS | StatusCode::SERVICE_UNAVAILABLE => 1013,
                s if s.is_client_error() => 1008,
                _ => 1011,
            };
            let _ = tx
                .send(Output {
                    generation,
                    data: Err(code),
                })
                .await;
            return;
        }
        let stream = r.into_body().into_data_stream().peekable();
        tokio::pin!(stream);
        loop {
            let (bytes, last) = match stream.next().await {
                Some(Ok(bytes)) => (
                    bytes,
                    matches!(stream.as_mut().peek().now_or_never(), Some(None)),
                ),
                Some(Err(_)) => {
                    let _ = tx
                        .send(Output {
                            generation,
                            data: Err(1011),
                        })
                        .await;
                    return;
                }
                None => (Bytes::new(), true),
            };
            let ms = 500.0 * bytes.len() as f64 / f64::from(target.format.rate);
            let marks = alignment.take(ms, last);
            if !bytes.is_empty() || !marks.is_null() {
                let audio = STANDARD.encode(target.format.encode(bytes));
                let msg = json!({"audio":audio,"isFinal":null,"alignment":marks,"normalizedAlignment":marks});
                if tx
                    .send(Output {
                        generation,
                        data: Ok(Some(msg)),
                    })
                    .await
                    .is_err()
                {
                    return;
                }
            }
            if last {
                break;
            }
        }
        if tx
            .send(Output {
                generation,
                data: Ok(None),
            })
            .await
            .is_err()
        {
            return;
        }
    }
}

const MAX_QUEUED_SEGMENTS: usize = 256;

struct Context {
    generation: u64,
    buffer: String,
    queued: std::collections::VecDeque<String>,
    pending: usize,
    started: Option<Instant>,
    first: bool,
    ending: bool,
    queue: mpsc::Sender<String>,
    task: tokio::task::JoinHandle<()>,
}

impl Drop for Context {
    fn drop(&mut self) {
        self.task.abort();
    }
}

fn sentence_end(text: &str) -> Option<usize> {
    for (i, c) in text.char_indices() {
        let end = i + c.len_utf8();
        if "?!।॥".contains(c) {
            return Some(end);
        }
        if c == '.' && text[end..].starts_with(char::is_whitespace) {
            let word = text[..i].split_whitespace().next_back().unwrap_or_default();
            if ![
                "rs", "mr", "mrs", "ms", "dr", "no", "st", "vs", "etc", "sr", "jr", "approx",
            ]
            .iter()
            .any(|s| word.eq_ignore_ascii_case(s))
            {
                return Some(end);
            }
        }
    }
    None
}

impl Context {
    fn pump(&mut self) -> Result<(), String> {
        while let Some(seg) = self.queued.front() {
            match self.queue.try_send(seg.clone()) {
                Ok(()) => {
                    self.queued.pop_front();
                }
                Err(mpsc::error::TrySendError::Full(_)) => break,
                Err(mpsc::error::TrySendError::Closed(_)) => {
                    return Err("speech worker closed".into());
                }
            }
        }
        Ok(())
    }

    fn push(&mut self, text: &str, flush: bool) -> Result<(), String> {
        if !text.trim().is_empty() {
            self.started.get_or_insert_with(Instant::now);
            self.buffer.push_str(text);
        }
        if self.buffer.chars().count() > 5000 {
            return Err("too much text without a sentence end".into());
        }
        while !self.buffer.is_empty() {
            let end = if flush {
                self.buffer.len()
            } else if let Some(i) = sentence_end(&self.buffer) {
                i
            } else if let Some((at, _)) = self.buffer.char_indices().nth(200) {
                self.buffer[..at]
                    .rfind(char::is_whitespace)
                    .filter(|i| *i > 0)
                    .unwrap_or(at)
            } else {
                break;
            };
            let text = self.buffer[..end].trim();
            if !text.is_empty() {
                for segment in super::segments(text, 200) {
                    if self.queued.len() >= MAX_QUEUED_SEGMENTS {
                        return Err("too many queued segments".into());
                    }
                    self.queued.push_back(segment.to_owned());
                    self.pending += 1;
                }
            }
            self.buffer.drain(..end);
        }
        self.pump()
    }
}

async fn send(socket: &mut WebSocket, mut msg: Value, id: &str, multi: bool) -> bool {
    if multi {
        msg["contextId"] = json!(id);
    }
    matches!(
        timeout(
            Duration::from_secs(2),
            socket.send(Message::Text(msg.to_string()))
        )
        .await,
        Ok(Ok(()))
    )
}

async fn session(
    socket: &mut WebSocket,
    state: Arc<AppState>,
    target: Target,
    multi: bool,
    auto: bool,
    idle: Duration,
) -> (u16, String) {
    let (tx, mut rx) = mpsc::channel::<Output>(32);
    let mut contexts = HashMap::<String, Context>::new();
    let mut generation = 0;
    let mut seen = Instant::now();
    let normal = || (1000, String::new());
    let policy = |s: &str| (1008, s.to_string());
    loop {
        let busy = contexts.values().any(|c| c.pending > 0);
        let incoming = tokio::select! {
            _ = tokio::time::sleep_until(seen + idle), if !busy => return policy("input_timeout_exceeded"),
            Some(out) = rx.recv() => Err(out),
            received = socket.recv() => Ok(received),
        };
        match incoming {
            Err(out) => {
                // An interrupted context may already have queued output. Its id can be reused.
                let Some((id, ctx)) = contexts
                    .iter_mut()
                    .find(|(_, c)| c.generation == out.generation)
                else {
                    continue;
                };
                match out.data {
                    Err(code) => return (code, "speech generation failed".into()),
                    Ok(Some(mut msg)) => {
                        if !ctx.first {
                            ctx.first = true;
                            msg["serverTtfaMs"] =
                                json!(ctx.started.map_or(0, |t| t.elapsed().as_millis()));
                        }
                        if !send(socket, msg, id, multi).await {
                            return policy("client too slow");
                        }
                    }
                    Ok(None) => {
                        ctx.pending -= 1;
                        if let Err(e) = ctx.pump() {
                            return policy(&e);
                        }
                        if ctx.ending && ctx.pending == 0 {
                            send(socket, json!({"isFinal":true}), id, multi).await;
                            return normal();
                        }
                    }
                }
            }
            Ok(received) => {
                let raw = match received {
                    Some(Ok(Message::Text(raw))) => raw,
                    Some(Ok(Message::Binary(_))) => {
                        return policy("binary messages are not supported")
                    }
                    Some(Ok(Message::Ping(_) | Message::Pong(_))) => continue,
                    _ => return normal(),
                };
                let Ok(msg) = serde_json::from_str::<Input>(&raw) else {
                    return policy("bad message");
                };
                if let Err(e) = msg.validate(multi) {
                    return policy(&e);
                }
                seen = Instant::now();
                if msg.close_socket {
                    return normal();
                }
                let id = msg.context_id.unwrap_or_default();
                if msg.close_context {
                    if contexts.remove(&id).is_some()
                        && !send(socket, json!({"isFinal":true}), &id, true).await
                    {
                        return policy("client too slow");
                    }
                    continue;
                }
                let end = !multi && msg.text.as_deref() == Some("");
                let text = msg.text.as_deref().unwrap_or("");
                if !text.is_empty() && !contexts.contains_key(&id) {
                    if contexts.len() >= 8 {
                        return policy("more than 8 open contexts");
                    }
                    generation += 1;
                    let (queue, segments) = mpsc::channel(32);
                    let speed = msg.voice_settings.and_then(|s| s.speed);
                    let task = tokio::spawn(generate(
                        state.clone(),
                        target.clone(),
                        speed,
                        segments,
                        tx.clone(),
                        generation,
                    ));
                    contexts.insert(
                        id.clone(),
                        Context {
                            generation,
                            buffer: String::new(),
                            queued: std::collections::VecDeque::new(),
                            pending: 0,
                            started: None,
                            first: false,
                            ending: false,
                            queue,
                            task,
                        },
                    );
                }
                if let Some(ctx) = contexts.get_mut(&id) {
                    if ctx.ending {
                        return policy("input already ended");
                    }
                    if let Err(e) = ctx.push(text, auto || msg.flush || end) {
                        return policy(&e);
                    }
                    if end {
                        ctx.ending = true;
                        if ctx.pending == 0 {
                            send(socket, json!({"isFinal":true}), &id, false).await;
                            return normal();
                        }
                    }
                } else if end {
                    return normal();
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::text::tokenizer::ByteTokenizer;
    use crate::tts::serving::{host_packet_model, PacketSpeech, SpeechChunks};
    use crate::tts::{tests as fixtures, SpeechContract};
    use axum::http::Request;
    use tower::ServiceExt;

    fn valid(input: Value, multi: bool) -> bool {
        serde_json::from_value::<Input>(input).is_ok_and(|msg| msg.validate(multi).is_ok())
    }

    #[test]
    fn client_operations_and_limits() {
        assert!(valid(json!({"text":"", "xi_api_key":"ignored"}), true));
        assert!(valid(json!({"text":""}), false));
        assert!(valid(json!({"close_socket":true}), true));
        assert!(valid(json!({"context_id":"a-1:z.3","flush":true}), true));
        assert!(valid(json!({"context_id":"a","close_context":true}), true));
        assert!(valid(
            json!({"context_id":"a","text":" ","voice_settings":{"speed":1.2,"stability":0.3}}),
            true
        ));
        assert!(!valid(json!({"text":"hello"}), true));
        assert!(!valid(json!({"flush":true}), true));
        assert!(!valid(json!({"close_context":true}), false));
        assert!(!valid(json!({"context_id":"a","text":"hello"}), false));
        assert!(!valid(json!({"context_id":"bad id","text":"hello"}), true));
        assert!(!valid(json!({"text":"a".repeat(5001)}), false));
        assert!(!valid(
            json!({"text":"hello","voice_settings":{"speed":1.3}}),
            false
        ));
        assert!(!valid(
            json!({"text":"hello","voice_settings":{"style":-1.0}}),
            false
        ));
    }

    #[test]
    fn wire_formats_and_canonical_speech_request() {
        let mut params = HashMap::new();
        assert_eq!(
            connection(&params).unwrap(),
            (false, Duration::from_secs(20))
        );
        assert_eq!(Format::parse(&params).unwrap().rate, 16000);
        for rate in [8000, 16000, 22050, 24000, 44100, 48000] {
            params.insert("output_format".into(), format!("pcm_{rate}"));
            let fmt = Format::parse(&params).unwrap();
            assert_eq!(fmt.rate, rate);
            assert!(!fmt.ulaw);
        }
        params.insert("output_format".into(), "ulaw_8000".into());
        let format = Format::parse(&params).unwrap();
        assert_eq!(
            &format.encode(Bytes::from_static(&[0, 0, 255, 255]))[..],
            &[255, 126]
        );
        let target = Target {
            model: "voxcpm2".into(),
            voice: "demo".into(),
            language: None,
            format,
        };
        let req = target.request("hello".into(), Some(0.9), true);
        assert_eq!(req.model, "voxcpm2");
        assert_eq!(req.input, "hello");
        assert_eq!(req.voice, "demo");
        assert_eq!(req.sample_rate, Some(8000));
        assert_eq!(req.speed, Some(0.9));
        assert_eq!(req.response_format.as_deref(), Some("pcm"));
        assert!(req.stream);
        params.insert("output_format".into(), "pcm_1".into());
        assert!(Format::parse(&params).is_err());
        for timeout in ["0", "4", "181", "nan"] {
            params.insert("inactivity_timeout".into(), timeout.into());
            assert!(connection(&params).is_err());
        }
    }

    #[test]
    fn alignment_conserves_words_and_playback_duration() {
        let mut pacer = Alignment::new("Hello दुनिया!");
        assert!(pacer.take(150.0, false).is_null());
        let a = pacer.take(390.0, false);
        let b = pacer.take(111.5, true);
        for (part, expected, duration) in [(a, "Hello ", 540), (b, "दुनिया! ", 112)] {
            let chars = part["chars"].as_array().unwrap();
            assert_eq!(
                chars
                    .iter()
                    .map(|v| v.as_str().unwrap())
                    .collect::<String>(),
                expected
            );
            let starts = part["charStartTimesMs"].as_array().unwrap();
            let durations = part["charDurationsMs"].as_array().unwrap();
            assert_eq!(starts.len(), chars.len());
            assert_eq!(durations.len(), chars.len());
            assert_eq!(starts[0], 0);
            assert_eq!(
                durations.iter().map(|n| n.as_u64().unwrap()).sum::<u64>(),
                duration
            );
        }
        assert!(pacer.take(0.0, true).is_null());
    }

    #[tokio::test]
    async fn buffered_input_flushes_in_order_and_context_drop_cancels() {
        let (queue, mut rx) = mpsc::channel(8);
        let task = tokio::spawn(std::future::pending());
        let handle = task.abort_handle();
        let mut ctx = Context {
            generation: 1,
            buffer: String::new(),
            queued: std::collections::VecDeque::new(),
            pending: 0,
            started: None,
            first: false,
            ending: false,
            queue,
            task,
        };
        ctx.push(" ", false).unwrap();
        assert!(ctx.started.is_none());
        ctx.push("Dr. A", false).unwrap();
        assert!(rx.try_recv().is_err());
        ctx.push(" is here. Next", false).unwrap();
        assert_eq!(rx.try_recv().unwrap(), "Dr. A is here.");
        ctx.push("", true).unwrap();
        assert_eq!(rx.try_recv().unwrap(), "Next");
        ctx.push(&format!("हाँ!{}", " ".repeat(250)), false).unwrap();
        assert_eq!(rx.try_recv().unwrap(), "हाँ!");
        ctx.push(&"界".repeat(201), false).unwrap();
        ctx.push("", true).unwrap();
        assert_eq!(
            rx.try_recv().unwrap() + &rx.try_recv().unwrap(),
            "界".repeat(201)
        );
        assert_eq!(ctx.pending, 5);
        drop(ctx);
        tokio::task::yield_now().await;
        assert!(handle.is_finished());
    }

    struct Fixture(SpeechSpec, f32);

    impl PacketSpeech for Fixture {
        fn spec(&self) -> &SpeechSpec {
            &self.0
        }
        fn is_dead(&self) -> bool {
            false
        }
        fn clone_input(&self) -> Option<(u32, usize)> {
            self.0.voice_cloning.then_some((16000, 16000))
        }
        fn segment_chars(&self) -> usize {
            128
        }
        fn synthesize(
            &self,
            _: String,
            checked: &crate::tts::api::Checked,
            reference: Option<&[f32]>,
            _: u64,
        ) -> Result<SpeechChunks, String> {
            let (tx, rx) = mpsc::unbounded_channel();
            assert_eq!(reference.is_some(), self.0.voice_cloning);
            if let Some(samples) = reference {
                assert_eq!(samples.len(), 1600);
            } else {
                assert_eq!(checked.language.as_deref(), Some("fr"));
            }
            tx.send(Ok(vec![self.1; 2400])).unwrap();
            Ok(rx)
        }
    }

    fn state() -> Arc<AppState> {
        Arc::new(AppState::new(
            crate::orch::Registry::new(),
            Arc::new(
                crate::exec::ExecutorSet::bringup(Arc::new(crate::device::cpu::CpuBackend::new(1)))
                    .unwrap(),
            ),
        ))
    }

    fn native() -> SpeechSpec {
        let mut packet = fixtures::pipeline();
        packet
            .strings
            .insert("prompt.voices".into(), "shared\nsolo".into());
        packet
            .strings
            .insert("prompt.languages".into(), "en\nfr".into());
        SpeechContract::from_pipeline(&packet)
            .unwrap()
            .spec(&ByteTokenizer)
    }

    async fn call(router: &Router, path: &str, data: Option<Value>, status: StatusCode) -> Bytes {
        let req = match data {
            Some(data) => Request::post(path)
                .header("content-type", "application/json")
                .body(Body::from(data.to_string()))
                .unwrap(),
            None => Request::get(path).body(Body::empty()).unwrap(),
        };
        let r = router.clone().oneshot(req).await.unwrap();
        let code = r.status();
        let body = axum::body::to_bytes(r.into_body(), 1 << 20).await.unwrap();
        assert_eq!(code, status, "{path}: {:?}", &body[..body.len().min(140)]);
        body
    }

    async fn get_json(router: &Router, path: &str) -> Value {
        serde_json::from_slice(&call(router, path, None, StatusCode::OK).await).unwrap()
    }

    #[tokio::test]
    async fn speech_routes_follow_the_registry_and_ignore_non_speech_models() {
        let dir =
            std::env::temp_dir().join(format!("plow-speech-discovery-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let state = state();
        let app = crate::serve::app(state.clone());
        assert_eq!(get_json(&app, "/v1/voices").await, json!({"voices":[]}));
        std::fs::write(
            dir.join("weights.json"),
            r#"{"network":"test","gpu":"cpu","num_gpus":1,"parallel":"none","weight_shared":false,"buckets":[]}"#,
        ).unwrap();
        state.registry.load(&dir, Some("chat".into())).unwrap();
        let mut packet = fixtures::pipeline();
        packet
            .strings
            .insert("prompt.voices".into(), "river\tspeaker_0".into());
        fixtures::write_packet(&dir.join("model.pkt"), packet);
        state.registry.load(&dir, Some("speech".into())).unwrap();
        state.registry.add_alias("alias".into(), "speech").unwrap();
        let voices = get_json(&app, "/v1/voices").await;
        assert_eq!(voices["voices"].as_array().unwrap().len(), 1);
        assert_eq!(voices["voices"][0]["voice_id"], "river");
        assert_eq!(voices["voices"][0]["model"], "speech");
        assert_eq!(get_json(&app, "/v1/voices?model=alias").await, voices);
        assert_eq!(
            get_json(&app, "/v1/voices?model=chat").await,
            json!({"voices":[]})
        );
        assert_eq!(
            get_json(&app, "/v1/models/speech").await["x_plow_speech"]["voices"],
            json!(["river"])
        );
        assert_eq!(get_json(&app, "/healthz").await, json!({"ok":true}));
        state.registry.unload("speech").unwrap();
        assert_eq!(get_json(&app, "/v1/voices").await, json!({"voices":[]}));
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[tokio::test]
    async fn native_packet_http_and_websocket_share_voice_and_model_selection() {
        use futures::SinkExt;
        use tokio_tungstenite::{connect_async, tungstenite::Message as Frame};
        let host = state();
        let app = crate::serve::app(host.clone());
        let isolated = crate::serve::app(state());
        host_packet_model(&host, "one".into(), Arc::new(Fixture(native(), 0.25))).unwrap();
        let mut second = native();
        second.narrow_voices(&["shared".into()]);
        host_packet_model(&host, "two".into(), Arc::new(Fixture(second, -0.25))).unwrap();
        assert!(host_packet_model(&host, "two".into(), Arc::new(Fixture(native(), 0.5))).is_err());
        assert_eq!(
            get_json(&isolated, "/v1/voices").await,
            json!({"voices":[]})
        );
        assert_eq!(
            get_json(&app, "/v1/voices").await["voices"]
                .as_array()
                .unwrap()
                .len(),
            3
        );
        assert_eq!(
            get_json(&app, "/v1/voices?model=two").await["voices"]
                .as_array()
                .unwrap()
                .len(),
            1
        );
        for url in [
            "/v1/text-to-speech/shared",
            "/v1/text-to-speech/solo?model=two",
            "/v1/text-to-speech/solo?model=missing",
        ] {
            call(
                &app,
                url,
                Some(json!({"text":"hello"})),
                StatusCode::UNPROCESSABLE_ENTITY,
            )
            .await;
        }
        let openai = json!({
            "model":"one","input":"hello","language":"fr","voice":"shared","response_format":"pcm"
        });
        let bytes = call(&app, "/v1/audio/speech", Some(openai), StatusCode::OK).await;
        assert_eq!(bytes.len(), 4800);
        let alt = call(
            &app,
            "/v1/text-to-speech/shared/stream?model=one&language_code=fr&output_format=pcm_24000",
            Some(json!({"text":"hello"})),
            StatusCode::OK,
        )
        .await;
        assert_eq!(bytes, alt);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let url=format!("ws://{addr}/v1/text-to-speech/shared/stream-input?model_id=two&language_code=fr&output_format=pcm_24000");
        let (mut socket, _) = connect_async(url).await.unwrap();
        for text in ["hello", ""] {
            socket
                .send(Frame::Text(json!({"text":text}).to_string()))
                .await
                .unwrap();
        }
        let mut audio = Vec::new();
        loop {
            let frame = timeout(Duration::from_secs(3), socket.next())
                .await
                .unwrap()
                .unwrap()
                .unwrap();
            let msg: Value = serde_json::from_str(frame.to_text().unwrap()).unwrap();
            if msg["isFinal"] == true {
                break;
            }
            audio.extend(STANDARD.decode(msg["audio"].as_str().unwrap()).unwrap());
        }
        assert_eq!(audio.len(), bytes.len());
        assert_eq!(i16::from_le_bytes([audio[0], audio[1]]), -8192);
        server.abort();
    }

    #[tokio::test]
    async fn conditioned_packet_uses_its_encoder_and_presets_on_both_routes() {
        let root =
            std::env::temp_dir().join(format!("plow-conditioned-voices-{}", std::process::id()));
        let dir = root.join("voices");
        std::fs::create_dir_all(&dir).unwrap();
        let mut catalog = json!([{
            "voice_id":"guest","name":"Guest","category":"test","gender":"","languages":["en"],"gain_db":6.0
        }]);
        std::fs::write(dir.join("catalog.json"), catalog.to_string()).unwrap();
        let mut wav = crate::tts::wav_header(24000, 4800);
        crate::tts::pcm16(&[0.25; 2400], &mut wav);
        std::fs::write(dir.join("guest.wav"), wav).unwrap();
        assert!(native().bind_voices(&root, None).is_err());
        let mut spec = SpeechContract::from_pipeline(&fixtures::conditioned_pipeline())
            .unwrap()
            .spec(&ByteTokenizer);
        assert!(spec.bind_voices(&root, Some((16000, 100))).is_err());
        spec.bind_voices(&root, Some((16000, 16000))).unwrap();
        let state = state();
        host_packet_model(&state, "conditioned".into(), Arc::new(Fixture(spec, 0.25))).unwrap();
        let app = crate::serve::app(state);
        let openai =
            json!({"model":"conditioned","voice":"guest","input":"hello","response_format":"pcm"});
        let bytes = call(
            &app,
            "/v1/audio/speech",
            Some(openai.clone()),
            StatusCode::OK,
        )
        .await;
        assert_eq!(
            get_json(&app, "/v1/voices").await["voices"][0]["name"],
            "Guest"
        );
        assert!(i16::from_le_bytes([bytes[0], bytes[1]]) > 16000);
        let alt = call(
            &app,
            "/v1/text-to-speech/guest?output_format=pcm_24000",
            Some(json!({"text":"hello"})),
            StatusCode::OK,
        )
        .await;
        assert_eq!(bytes, alt);
        let mut both = openai;
        both["ref_audio"] = json!("AAAA");
        call(
            &app,
            "/v1/audio/speech",
            Some(both),
            StatusCode::BAD_REQUEST,
        )
        .await;
        let mut paired = native();
        paired.voice_cloning = true;
        paired.clone_transcript = true;
        paired.clone_audio_only = false;
        assert!(paired.bind_voices(&root, Some((16000, 16000))).is_err());
        catalog[0]["ref_text"] = json!("reference transcript");
        std::fs::write(dir.join("catalog.json"), catalog.to_string()).unwrap();
        paired.bind_voices(&root, Some((16000, 16000))).unwrap();
        let checked = paired
            .check(&SpeechRequest {
                input: "hello".into(),
                voice: "guest".into(),
                ..Default::default()
            })
            .unwrap();
        assert_eq!(checked.ref_text.as_deref(), Some("reference transcript"));
        let mut unsupported = native();
        unsupported.voice_cloning = true;
        unsupported.clone_transcript = false;
        assert!(unsupported
            .bind_voices(&root, Some((16000, 16000)))
            .is_err());
        std::fs::remove_dir_all(root).unwrap();
    }
}
