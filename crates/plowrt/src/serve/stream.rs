//! §G SSE helpers + the mux→handler streaming chunk.
//!
//! `StreamChunk` is the wire between the muxer (a token producer) and the
//! HTTP handler (an OpenAI-shape formatter). The mux emits one `Token` per
//! produced token (with an incremental detokenized `text` delta) and a final
//! `Done` on stop; the handler decides whether to buffer them into one JSON
//! reply (non-streaming) or forward each as a `chat.completion.chunk` frame
//! (SSE). Errors ride the same channel so a mid-generation failure closes the
//! stream deterministically.
//!
//! Cancellation is implicit: the handler drops the `mpsc::Receiver` when the
//! client disconnects; the mux's `send()` returns Err on the next token and
//! the slot is freed.

use axum::body::Bytes;
use tokio::sync::mpsc;

use crate::RuntimeError;

/// The OpenAI stream terminator.
pub const DONE: &str = "[DONE]";

/// The id of a text-only [`StreamChunk::Token`]: no token was produced, so it is not a completion
/// token id.
pub const TEXT_ONLY: u32 = u32::MAX;

#[derive(Debug)]
pub enum SpeechFrame {
    Codes {
        codes: Box<[u32]>,
        device: Option<crate::exec::packet_runtime::PacketBuffer>,
    },
    Pcm(SpeechPcm),
}

impl SpeechFrame {
    pub(crate) fn pcm(&self) -> Option<&SpeechPcm> {
        match self {
            Self::Pcm(pcm) => Some(pcm),
            Self::Codes { .. } => None,
        }
    }

    pub(crate) fn pcm_mut(&mut self) -> Option<&mut SpeechPcm> {
        match self {
            Self::Pcm(pcm) => Some(pcm),
            Self::Codes { .. } => None,
        }
    }

    pub(crate) fn take_pcm(frame: &mut Option<Self>) -> Option<SpeechPcm> {
        if !matches!(frame, Some(Self::Pcm(_))) {
            return None;
        }
        match frame.take() {
            Some(Self::Pcm(pcm)) => Some(pcm),
            _ => unreachable!(),
        }
    }
}

#[derive(Clone, Debug)]
pub struct SpeechPcm {
    buffer: crate::exec::packet_runtime::PacketBuffer,
    bytes: std::ops::Range<usize>,
}

impl SpeechPcm {
    pub(crate) fn from_buffer(
        buffer: crate::exec::packet_runtime::PacketBuffer,
        bytes: std::ops::Range<usize>,
    ) -> crate::Result<Self> {
        let reject = || crate::RuntimeError::Rejected("invalid completed PCM slab range".into());
        let data = buffer.host_slice().ok_or_else(reject)?;
        if cfg!(target_endian = "big")
            || bytes.start > bytes.end
            || bytes.end > data.len()
            || (bytes.end - bytes.start) % 2 != 0
            || (data.as_ptr() as usize + bytes.start) % std::mem::align_of::<i16>() != 0
        {
            return Err(reject());
        }
        Ok(Self { buffer, bytes })
    }

    pub(crate) fn detach(
        &mut self,
        copies: &mut std::collections::BTreeMap<
            (usize, usize, usize),
            crate::exec::packet_runtime::PacketBuffer,
        >,
    ) -> crate::Result<()> {
        if !self.buffer.pinned_host() {
            return Ok(());
        }
        let copy = copies
            .entry(self.buffer.host_identity())
            .or_insert_with(|| {
                self.buffer
                    .host_slice()
                    .expect("completed host PCM")
                    .to_vec()
                    .into()
            })
            .clone();
        *self = Self::from_buffer(copy, self.bytes.clone())?;
        Ok(())
    }
}

impl std::ops::Deref for SpeechPcm {
    type Target = [i16];
    fn deref(&self) -> &[i16] {
        let data = &self.buffer.host_slice().expect("completed host PCM")[self.bytes.clone()];
        // SAFETY: construction checked alignment, endian, bounds and whole samples; storage is immutable.
        unsafe { std::slice::from_raw_parts(data.as_ptr().cast(), data.len() / 2) }
    }
}

impl From<Box<[u32]>> for SpeechFrame {
    fn from(codes: Box<[u32]>) -> Self {
        Self::Codes {
            codes,
            device: None,
        }
    }
}

impl std::ops::Deref for SpeechFrame {
    type Target = [u32];
    fn deref(&self) -> &[u32] {
        match self {
            Self::Codes { codes, .. } => codes,
            Self::Pcm(_) => &[],
        }
    }
}

/// One event from the muxer to the request handler.
#[derive(Debug)]
pub enum StreamChunk {
    /// One newly-produced token, plus the incremental decoded string delta
    /// (may be empty when the tokenizer's decode of the running id vec did
    /// not yield a new visible segment, e.g. a partial UTF-8 sequence).
    /// `logprobs` is set when the request asked for them (OpenAI `logprobs`).
    /// `id` is [`TEXT_ONLY`] for a chunk that only releases held bytes at a stop token.
    Token {
        id: u32,
        text: String,
        logprobs: Option<Box<crate::text::logprobs::TokenLogprobs>>,
        /// A speech packet's code frame or completed PCM for this token.
        frame: Option<SpeechFrame>,
    },
    /// Terminal event: stop condition met. `executed` is the aggregate packet
    /// count for the whole request (feeds observability, not the wire).
    Done {
        executed: usize,
        reason: FinishReason,
        usage: TokenUsage,
    },
    /// Terminal event: generation failed. The handler maps this to an HTTP
    /// status when the request is still buffering, or closes the SSE stream
    /// otherwise.
    Err(RuntimeError),
}

/// Final token accounting for one request, carried on `Done` and rendered
/// as OpenAI `usage` (with `prompt_tokens_details.cached_tokens` when the
/// prefix cache served part of the prompt).
#[derive(Debug, Clone, Copy, Default)]
pub struct TokenUsage {
    pub prompt_tokens: usize,
    /// Prompt tokens attached from the prefix cache (KV not recomputed).
    pub cached_tokens: usize,
    pub completion_tokens: usize,
    /// Set when the request ran under thinking control.
    pub think: Option<crate::serve::think::ThinkReport>,
}

/// OpenAI-compatible finish reason.
#[derive(Debug, Clone, Copy)]
pub enum FinishReason {
    Stop,
    Length,
    /// The serve manager reclaimed the engine mid-generation (S1 switch with
    /// preemptive drain) — the stream carries everything generated so far and
    /// the client should retry for the remainder.
    Preempted,
    /// The request's `max_reply_tokens` ended the reply after its trace.
    ReplyCap,
}

impl FinishReason {
    /// The internal name, for logs and metrics. NOT for the wire.
    pub fn as_str(self) -> &'static str {
        match self {
            FinishReason::Stop => "stop",
            FinishReason::Length => "length",
            FinishReason::Preempted => "preempted",
            FinishReason::ReplyCap => "reply_cap",
        }
    }

    /// The value that goes on the wire. `Preempted` is NOT an OpenAI
    /// `finish_reason`, and a client typed against
    /// `Literal["stop","length","tool_calls","content_filter","function_call"]`
    /// rejects the whole response when it sees one. It maps to `"length"` —
    /// which is honest, the answer really was cut short — and the true cause
    /// stays visible in `x_plow_finish_reason` and in the server log.
    pub fn as_openai(self) -> &'static str {
        match self {
            FinishReason::Stop => "stop",
            FinishReason::Length | FinishReason::Preempted | FinishReason::ReplyCap => "length",
        }
    }

    /// Whether the wire value hides a plow-specific cause worth reporting.
    pub fn is_vendor_specific(self) -> bool {
        matches!(self, FinishReason::Preempted | FinishReason::ReplyCap)
    }
}

/// Sender/receiver pair for one request's stream.
pub type ChunkSender = mpsc::Sender<StreamChunk>;
pub type ChunkReceiver = mpsc::Receiver<StreamChunk>;

pub fn channel() -> (ChunkSender, ChunkReceiver) {
    // Up to 32 queued tokens plus a reserved terminal event.
    mpsc::channel(33)
}

/// Serialize a chunk to its SSE `data:` payload.
pub fn chunk_data(chunk: &impl serde::Serialize) -> String {
    serde_json::to_string(chunk).unwrap_or_default()
}

/// The bytes `axum::response::sse::Event::default().data(data)` puts on the wire: one
/// `data: <line>` field per `\n`-separated line, then the blank line. Panics on `\r`, as it does.
pub fn sse_data(data: &str) -> Bytes {
    let mut buf = Vec::with_capacity(data.len() + 8);
    for line in data.as_bytes().split(|&b| b == b'\n') {
        sse_field(&mut buf, b"data", line);
    }
    buf.push(b'\n');
    Bytes::from(buf)
}

/// The bytes of `axum::response::sse::Event::default().comment(text)`.
pub fn sse_comment(text: &str) -> Bytes {
    let mut buf = Vec::with_capacity(text.len() + 4);
    sse_field(&mut buf, b"", text.as_bytes());
    buf.push(b'\n');
    Bytes::from(buf)
}

fn sse_field(buf: &mut Vec<u8>, name: &[u8], value: &[u8]) {
    assert!(
        !value.iter().any(|&b| b == b'\r' || b == b'\n'),
        "SSE field value cannot contain newlines or carriage returns"
    );
    buf.extend_from_slice(name);
    buf.extend_from_slice(b": ");
    buf.extend_from_slice(value);
    buf.push(b'\n');
}

// Pass the first two events and ordinary decode cadence straight through. During
// bursts, amortize socket writes without changing any SSE event boundaries.
fn sse_chunks(frames: impl futures::Stream<Item = Bytes>) -> impl futures::Stream<Item = Bytes> {
    use futures::StreamExt;
    use tokio::time::{timeout, Duration, Instant};

    const BURST_GAP: Duration = Duration::from_micros(500);
    const FLUSH_AFTER: Duration = Duration::from_millis(1);
    const MAX_EVENTS: usize = 4;
    const TARGET_BYTES: usize = 8192;

    let state = (Box::pin(frames.fuse()), None, true);
    futures::stream::unfold(state, |(mut frames, last, first)| async move {
        let head = frames.next().await?;
        let now = Instant::now();
        if head.len() >= TARGET_BYTES || last.is_none_or(|t| now - t >= BURST_GAP) {
            return Some((head, (frames, (!first).then_some(now), false)));
        }

        // One timer covers the whole batch. The pinned stream retains a pending
        // receive across timeout, and dropping the body still cancels the producer.
        let mut buf = Vec::new();
        let mut received = now;
        let result = timeout(FLUSH_AFTER, async {
            for _ in 1..MAX_EVENTS {
                let Some(next) = frames.next().await else {
                    break;
                };
                received = Instant::now();
                if buf.is_empty() {
                    buf.reserve(
                        (head.len() + next.len()).max((head.len() * MAX_EVENTS).min(TARGET_BYTES)),
                    );
                    buf.extend_from_slice(&head);
                }
                buf.extend_from_slice(&next);
                if buf.len() >= TARGET_BYTES {
                    break;
                }
            }
        })
        .await;
        let chunk = if buf.is_empty() {
            head
        } else {
            Bytes::from(buf)
        };
        Some((chunk, (frames, result.ok().map(|_| received), false)))
    })
}

/// An SSE response over pre-framed events: the headers and framing of `axum::response::sse::Sse`
/// (no keep-alive), without an `Event` buffer per frame.
pub fn sse_response<S>(frames: S) -> axum::response::Response
where
    S: futures::Stream<Item = Bytes> + Send + 'static,
{
    use axum::response::IntoResponse;
    use futures::StreamExt;
    (
        [
            (axum::http::header::CONTENT_TYPE, "text/event-stream"),
            (axum::http::header::CACHE_CONTROL, "no-cache"),
        ],
        axum::body::Body::from_stream(sse_chunks(frames).map(Ok::<_, std::convert::Infallible>)),
    )
        .into_response()
}

/// The fixed head of every chunk of one stream, `{"id":..,"object":..,"created":..,"model":..,
/// "choices":[`, serialized once. [`Self::frame`] appends one choice and closes the object: byte
/// for byte the serde output of the whole chunk with that single choice and no `usage`.
pub struct FrameHead(Vec<u8>);

impl FrameHead {
    pub fn new(id: &str, object: &str, created: u64, model: &str) -> Self {
        let mut head = b"data: {\"id\":".to_vec();
        let _ = serde_json::to_writer(&mut head, id);
        head.extend_from_slice(b",\"object\":");
        let _ = serde_json::to_writer(&mut head, object);
        head.extend_from_slice(b",\"created\":");
        head.extend_from_slice(created.to_string().as_bytes());
        head.extend_from_slice(b",\"model\":");
        let _ = serde_json::to_writer(&mut head, model);
        head.extend_from_slice(b",\"system_fingerprint\":");
        let _ = serde_json::to_writer(&mut head, crate::serve::openai::SYSTEM_FINGERPRINT);
        head.extend_from_slice(b",\"choices\":[");
        FrameHead(head)
    }

    /// One SSE event carrying the chunk with `choice` as its only choice. Built in a reused buffer
    /// and copied out at its exact length: `Bytes::from` a `Vec` with spare capacity allocates a
    /// second, shared header.
    pub fn frame(&self, choice: &impl serde::Serialize) -> Bytes {
        thread_local! {
            static BUF: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
        }
        BUF.with_borrow_mut(|buf| {
            buf.clear();
            buf.extend_from_slice(&self.0);
            let _ = serde_json::to_writer(&mut *buf, choice);
            buf.extend_from_slice(b"]}\n\n");
            Bytes::copy_from_slice(buf)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn speech_frame_payload_keeps_code_frames_compact() {
        type Legacy = (
            Box<[u32]>,
            Option<crate::exec::packet_runtime::PacketBuffer>,
        );
        let word = std::mem::size_of::<usize>();
        let legacy = std::mem::size_of::<Legacy>();
        let frame = std::mem::size_of::<SpeechFrame>();
        let optional = std::mem::size_of::<Option<SpeechFrame>>();
        println!("SPEECH_FRAME_LAYOUT legacy={legacy} current={frame} optional={optional}");
        assert!(frame <= legacy + word);
        assert!(optional <= std::mem::size_of::<Option<Legacy>>() + word);
        let mut codes = Some(SpeechFrame::from(vec![3, 4].into_boxed_slice()));
        assert!(SpeechFrame::take_pcm(&mut codes).is_none());
        assert_eq!(&**codes.as_ref().unwrap(), &[3, 4]);
    }

    #[test]
    fn pcm_slab_checks_alignment_and_survives_delivery_detach_and_pool_reuse() {
        use crate::exec::packet_runtime::PacketHostBufferPool;
        let mut pool = PacketHostBufferPool::host(8, 1);
        assert!(pool.begin(8));
        pool.writable().copy_from_slice(&[1, 0, 2, 0, 3, 0, 4, 0]);
        let buffer = unsafe { pool.complete() };
        assert!(SpeechPcm::from_buffer(buffer.clone(), 1..3).is_err());
        assert!(SpeechPcm::from_buffer(buffer.clone(), 0..3).is_err());
        assert!(SpeechPcm::from_buffer(buffer.clone(), 6..10).is_err());
        let mut first = SpeechPcm::from_buffer(buffer.clone(), 0..4).unwrap();
        let mut last = SpeechPcm::from_buffer(buffer.clone(), 4..8).unwrap();
        drop(buffer);
        assert!(!pool.begin(8));
        let mut copies = std::collections::BTreeMap::new();
        first.detach(&mut copies).unwrap();
        assert!(!pool.begin(8));
        last.detach(&mut copies).unwrap();
        assert_eq!(copies.len(), 1);
        assert!(pool.begin(8));
        pool.writable().fill(0xff);
        let reused = unsafe { pool.complete() };
        assert_eq!(&*first, [1, 2]);
        assert_eq!(&*last, [3, 4]);
        assert_eq!(reused.host_slice().unwrap(), [0xff; 8]);
    }
    use axum::response::sse::{Event, Sse};
    use axum::response::IntoResponse;
    use http_body_util::BodyExt;

    async fn collect(r: axum::response::Response) -> (String, axum::http::HeaderMap) {
        let headers = r.headers().clone();
        let body = r.into_body().collect().await.unwrap().to_bytes();
        (String::from_utf8(body.to_vec()).unwrap(), headers)
    }

    fn texts() -> Vec<String> {
        let mut v: Vec<String> = [
            "",
            " the",
            "a\nb",
            "\n",
            "\"q\"\\",
            "tab\t",
            "\u{1}\u{1f}",
            "é日本\u{FFFD}",
            "</s>",
        ]
        .map(String::from)
        .to_vec();
        v.push(
            (0..300u32)
                .map(|i| char::from_u32(32 + (i * 37) % 900).unwrap_or('x'))
                .collect(),
        );
        v
    }

    #[tokio::test(start_paused = true)]
    async fn sse_bursts_keep_event_order_and_flush_the_tail() {
        use futures::StreamExt;
        let events = ["a", "b", "c", "d", "e", "f", "usage", DONE].map(sse_data);
        let mut chunks = Box::pin(sse_chunks(futures::stream::iter(events.clone())));
        for range in [0..1, 1..2, 2..6, 6..8] {
            assert_eq!(chunks.next().await.unwrap(), events[range].concat());
        }
        assert!(chunks.next().await.is_none());

        let error = sse_data(r#"{"error":"failed"}"#);
        let frames = [sse_data("a"), sse_data("b"), sse_data("c"), error];
        let (body, _) = collect(sse_response(futures::stream::iter(frames.clone()))).await;
        assert_eq!(body.as_bytes(), frames.concat());
    }

    #[tokio::test(start_paused = true)]
    async fn sse_flushes_on_pause_and_resumes_without_losing_events() {
        use futures::{FutureExt, StreamExt};
        use tokio::time::{advance, Duration, Instant};

        let (tx, rx) = mpsc::channel(8);
        let frames = futures::stream::unfold(rx, |mut rx| async move {
            rx.recv().await.map(|frame| (frame, rx))
        });
        let mut chunks = Box::pin(sse_chunks(frames));
        for text in ["a", "b"] {
            tx.try_send(sse_data(text)).unwrap();
            assert_eq!(chunks.next().now_or_never(), Some(Some(sse_data(text))));
        }
        let start = Instant::now();
        tx.try_send(sse_data("c")).unwrap();
        assert!(chunks.next().now_or_never().is_none());
        assert_eq!(chunks.next().await, Some(sse_data("c")));
        assert_eq!(start.elapsed(), Duration::from_millis(1));
        for text in ["d", "e"] {
            advance(Duration::from_millis(10)).await;
            tx.try_send(sse_data(text)).unwrap();
            assert_eq!(chunks.next().now_or_never(), Some(Some(sse_data(text))));
        }
        tx.try_send(sse_data("f")).unwrap();
        assert!(chunks.next().now_or_never().is_none());
        drop(chunks);
        assert!(tx.is_closed());
    }

    #[tokio::test]
    async fn frames_match_axum_events_byte_for_byte() {
        use crate::serve::openai::{
            ChatChunk, ChunkChoice, CompletionChoice, CompletionResponse, Delta,
        };
        let head = FrameHead::new("cmpl-\"1\"", "text_completion", 1_789_920_673, "gemma\n4");
        let chat_head = FrameHead::new("chatcmpl-9", "chat.completion.chunk", 7, "m");
        let (mut want, mut got) = (Vec::new(), Vec::new());
        for text in texts() {
            let choice = CompletionChoice {
                index: 0,
                text: text.clone(),
                logprobs: None,
                finish_reason: None,
                x_plow_finish_reason: None,
            };
            let full = CompletionResponse {
                id: "cmpl-\"1\"".into(),
                object: "text_completion",
                created: 1_789_920_673,
                model: "gemma\n4".into(),
                system_fingerprint: crate::serve::openai::SYSTEM_FINGERPRINT,
                choices: vec![choice.clone()],
                usage: None,
                token_ids: None,
            };
            want.push(Event::default().data(chunk_data(&full)));
            got.push(head.frame(&choice));
            let c = ChunkChoice {
                index: 0,
                delta: Delta {
                    role: Some("assistant"),
                    content: Some(text.clone()),
                    reasoning_content: crate::serve::openai::Reasoning(None),
                    tool_calls: None,
                },
                logprobs: None,
                finish_reason: None,
                x_plow_finish_reason: None,
                x_plow_thinking: None,
            };
            let full = ChatChunk {
                id: "chatcmpl-9".into(),
                object: "chat.completion.chunk",
                created: 7,
                model: "m".into(),
                system_fingerprint: crate::serve::openai::SYSTEM_FINGERPRINT,
                choices: vec![c.clone()],
                usage: None,
            };
            want.push(Event::default().data(chunk_data(&full)));
            got.push(chat_head.frame(&c));
            want.push(Event::default().data(&text));
            got.push(sse_data(&text));
        }
        want.push(Event::default().comment("server-timing ttft;dur=1.5"));
        got.push(sse_comment("server-timing ttft;dur=1.5"));
        want.push(Event::default().data(DONE));
        got.push(sse_data(DONE));
        let axum = collect(
            Sse::new(futures::stream::iter(
                want.into_iter().map(Ok::<_, std::convert::Infallible>),
            ))
            .into_response(),
        )
        .await;
        assert_eq!(
            collect(sse_response(futures::stream::iter(got))).await,
            axum
        );
    }
}
