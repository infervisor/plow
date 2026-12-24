//! `rnnt.greedy.v1` packets as a [`Transcriber`]: frontend, greedy decode, detokenizer and
//! language all from the packet (ASR contract, `plow_asset::speech_contract`).

use std::collections::VecDeque;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

use plow_asset::speech_contract::{self, TokenOutput};

use crate::asr::frontend::{LogMelFeatures, PacketLogMelFrontend};
use crate::asr::rnnt::{detokenize, PacketRnnt, RnntStream, StreamWindows};
use crate::asr::{StreamPush, Transcriber, Transcript};
use crate::{Result, RuntimeError};

pub struct PacketRnntTranscriber {
    frontend: Arc<PacketLogMelFrontend>,
    execution: PacketRnnt,
    output: TokenOutput,
    streams: std::collections::HashMap<u64, TranscriberStream>,
    next_stream: u64,
    window_pool: Vec<Vec<f32>>,
}

/// One open encoder stream: the recording so far, the steps taken, the tokens decoded and the
/// windows from `steps` on that a push cut for its later rounds (`cut_finish`: through the final).
struct TranscriberStream {
    rnnt: RnntStream,
    samples: Vec<f32>,
    /// Global sample index of `samples[0]` after compacting consumed audio on long turns (>30 s).
    sample_offset: usize,
    /// Total samples pushed so far (maintained even when PCM copy is skipped on mel cache hits).
    pushed_samples: usize,
    steps: usize,
    tokens: Vec<u32>,
    cut: VecDeque<(Vec<f32>, usize)>,
    cut_finish: bool,
    precomputed_mel: Option<LogMelFeatures>,
}

impl TranscriberStream {
    fn total_samples(&self) -> usize {
        self.pushed_samples
            .max(self.sample_offset + self.samples.len())
    }

    /// Whether `push` steps on through the windows already cut: it brings no audio and finishes
    /// exactly when they run through the final (a superseded partial's stop short of it).
    fn continues(&self, push: &StreamPush<'_>) -> bool {
        push.samples.is_empty() && !self.cut.is_empty() && self.cut_finish == push.finish
    }

    /// Drop consumed leading PCM once a live stream exceeds the offline bucket length so
    /// arbitrarily long unbroken turns stay in O(1) host RAM.
    fn compact_consumed(&mut self, w: &StreamWindows, hop: usize, max_offline_samples: usize) {
        if self.rnnt.is_upload() || self.steps == 0 || self.total_samples() <= max_offline_samples {
            return;
        }
        // Keep 4 extra frames of margin before `window_start(steps)` for `MARGIN = 2` preemphasis.
        let safe_frame = window_start(w, self.steps).saturating_sub(4);
        let safe_offset = safe_frame.saturating_mul(hop);
        let drop_samples = safe_offset.saturating_sub(self.sample_offset);
        if drop_samples >= hop * 100 && drop_samples <= self.samples.len() {
            self.samples.drain(..drop_samples);
            self.sample_offset += drop_samples;
        }
    }
}

impl PacketRnntTranscriber {
    pub fn load(packet: &Path, backend: &str) -> Result<Self> {
        let execution = PacketRnnt::load(packet, backend)?;
        speech_contract::check_contract(
            execution.parameter(speech_contract::CONTRACT).ok(),
            speech_contract::ASR_CONTRACT,
            "rnnt.greedy.v1",
        )
        .map_err(rejected)?;
        let output = execution
            .output()
            .cloned()
            .ok_or_else(|| rejected("packet declares no output contract"))?;
        let frontend = Arc::new(execution.log_mel_frontend()?);
        Ok(Self {
            frontend,
            execution,
            output,
            streams: Default::default(),
            next_stream: 0,
            window_pool: Vec::with_capacity(512),
        })
    }

    pub fn backend(&self) -> &'static str {
        self.execution.backend()
    }

    fn insert(&mut self, rnnt: RnntStream) -> u64 {
        self.insert_with_mel(rnnt, None)
    }

    fn insert_with_mel(
        &mut self,
        rnnt: RnntStream,
        precomputed_mel: Option<LogMelFeatures>,
    ) -> u64 {
        let id = self.next_stream;
        self.next_stream += 1;
        self.streams.insert(
            id,
            TranscriberStream {
                rnnt,
                samples: Vec::new(),
                sample_offset: 0,
                pushed_samples: 0,
                steps: 0,
                tokens: Vec::new(),
                cut: VecDeque::new(),
                cut_finish: false,
                precomputed_mel,
            },
        );
        id
    }

    /// The windows `stream` steps: an upload stream's, or the live streams'.
    fn geometry(&self, stream: &TranscriberStream) -> Result<StreamWindows> {
        if stream.rnnt.is_upload() {
            self.execution.upload_windows()
        } else {
            self.execution.stream_windows()
        }
        .ok_or_else(|| rejected("packet has no encoder stream"))
    }

    /// The mel windows `stream`'s audio completes past its steps (see [`Self::windows`]).
    fn pending_windows(
        &self,
        stream: &TranscriberStream,
        finish: bool,
    ) -> Result<Option<Vec<(Vec<f32>, usize)>>> {
        let w = self.geometry(stream)?;
        let frames = self.frontend.extract_partial_at(
            &stream.samples,
            stream.sample_offset,
            window_start(&w, stream.steps),
        )?;
        let mut empty = Vec::new();
        self.windows(&mut empty, &w, stream.steps, frames, finish, 0)
    }

    /// The windows past `steps`, each with the encoder rows to decode, cut from `frames`: the mel
    /// frames from window `steps` on and how many leading frames (counted from 0) are final.
    /// `finish`: the recording ended, so the windows run to the last row its offline transcription
    /// decodes, zeros past its mel frames (partial streaming stepped complete windows, so they
    /// start inside the recording; they equal the whole recording's); `None` when the stream's
    /// steps cannot reproduce that transcription.
    fn windows(
        &self,
        pool: &mut Vec<Vec<f32>>,
        w: &StreamWindows,
        steps: usize,
        (features, complete): (LogMelFeatures, usize),
        finish: bool,
        trailing_silence_ms: u32,
    ) -> Result<Option<Vec<(Vec<f32>, usize)>>> {
        self.windows_slice(
            pool,
            w,
            steps,
            &features.values,
            features.frames,
            complete,
            finish,
            trailing_silence_ms,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn windows_slice(
        &self,
        pool: &mut Vec<Vec<f32>>,
        w: &StreamWindows,
        mut steps: usize,
        values: &[f32],
        frames: usize,
        complete: usize,
        finish: bool,
        trailing_silence_ms: u32,
    ) -> Result<Option<Vec<(Vec<f32>, usize)>>> {
        let first = window_start(w, steps);
        if finish {
            return Ok(self
                .execution
                .final_rows_with_silence(first + frames, trailing_silence_ms)?
                .map(|rows| final_windows_pooled(pool, values, *w, steps, rows)));
        }
        let mut windows = Vec::new();
        while complete >= window_end(w, steps) {
            let src = values
                .get(
                    (window_start(w, steps) - first) * w.bins
                        ..(window_end(w, steps) - first) * w.bins,
                )
                .ok_or_else(|| rejected("stream window is outside the computed mel frames"))?;
            let mut buf = pool.pop().unwrap_or_default();
            buf.clear();
            buf.extend_from_slice(src);
            windows.push((buf, w.rows));
            steps += 1;
        }
        Ok(Some(windows))
    }

    /// Each stream's mel frames from its next window on (`extract_partial`), the streams spread
    /// over the rayon pool.
    fn next_frames<'a>(
        &self,
        streams: impl Iterator<Item = &'a TranscriberStream>,
    ) -> Vec<Result<(LogMelFeatures, usize)>> {
        let inputs: Vec<Result<(&[f32], usize, usize)>> = streams
            .map(|stream| {
                let w = self.geometry(stream)?;
                Ok((
                    stream.samples.as_slice(),
                    stream.sample_offset,
                    window_start(&w, stream.steps),
                ))
            })
            .collect();
        let frontend = &self.frontend;
        let extract = |input: &Result<(&[f32], usize, usize)>| {
            let &(samples, sample_offset, from) = input
                .as_ref()
                .map_err(|error| rejected(error.to_string()))?;
            frontend.extract_partial_at(samples, sample_offset, from)
        };
        #[cfg(feature = "hf-tokenizer")]
        {
            use rayon::prelude::*;
            inputs.par_iter().map(extract).collect()
        }
        #[cfg(not(feature = "hf-tokenizer"))]
        {
            inputs.iter().map(extract).collect()
        }
    }
}

/// A finished stream's windows past its first `steps`, up to encoder row `rows`: cut from its mel
/// frames `values` (from window `steps` on), zeros past them.
fn final_windows(
    values: &[f32],
    w: StreamWindows,
    steps: usize,
    rows: usize,
) -> Vec<(Vec<f32>, usize)> {
    let mut empty = Vec::new();
    final_windows_pooled(&mut empty, values, w, steps, rows)
}

fn final_windows_pooled(
    pool: &mut Vec<Vec<f32>>,
    values: &[f32],
    w: StreamWindows,
    mut steps: usize,
    rows: usize,
) -> Vec<(Vec<f32>, usize)> {
    let first = window_start(&w, steps);
    let mut windows = Vec::new();
    while steps * w.rows < rows {
        let (from, to) = (
            (window_start(&w, steps) - first) * w.bins,
            (window_end(&w, steps) - first) * w.bins,
        );
        let need = to - from;
        let mut window = pool.pop().unwrap_or_default();
        window.clear();
        let len = values.len();
        let have = &values[from.min(len)..to.min(len)];
        window.extend_from_slice(have);
        if window.len() < need {
            window.resize(need, 0.0);
        }
        windows.push((window, w.rows.min(rows - steps * w.rows)));
        steps += 1;
    }
    windows
}

/// The mel frames `window_start(steps)..window_end(steps)` a stream's window `steps` reads.
fn window_end(w: &StreamWindows, steps: usize) -> usize {
    w.first + steps * (w.step - w.history)
}

fn window_start(w: &StreamWindows, steps: usize) -> usize {
    if steps == 0 {
        0
    } else {
        window_end(w, steps) - w.step
    }
}

impl Transcriber for PacketRnntTranscriber {
    fn observe_buckets(&mut self, buckets: &std::sync::Arc<crate::obs::bucket::BucketDemand>) {
        self.execution.observe_buckets(buckets)
    }

    fn stream_open(&mut self) -> Result<Option<u64>> {
        if self.execution.stream_windows().is_none() {
            return Ok(None);
        }
        match self.execution.stream_open() {
            Ok(rnnt) => Ok(Some(self.insert(rnnt))),
            Err(RuntimeError::Overloaded(_)) => Ok(None),
            Err(error) => Err(error),
        }
    }

    /// An upload stream; `None` without upload streams or with every cache slot open.
    fn upload_open(&mut self) -> Result<Option<u64>> {
        if self.execution.upload_windows().is_none() {
            return Ok(None);
        }
        match self.execution.upload_open() {
            Ok(rnnt) => Ok(Some(self.insert(rnnt))),
            Err(RuntimeError::Overloaded(_)) => Ok(None),
            Err(error) => Err(error),
        }
    }

    fn mel_frontend(&self) -> Option<Arc<PacketLogMelFrontend>> {
        Some(self.frontend.clone())
    }

    fn upload_open_with_mel(&mut self, mel: &mut Option<LogMelFeatures>) -> Result<Option<u64>> {
        if self.execution.upload_windows().is_none() {
            return Ok(None);
        }
        match self.execution.upload_open() {
            Ok(rnnt) => Ok(Some(self.insert_with_mel(rnnt, mel.take()))),
            Err(RuntimeError::Overloaded(_)) => Ok(None),
            Err(error) => Err(error),
        }
    }

    fn upload_batch(&self) -> usize {
        self.execution.upload_batch()
    }

    /// Runs one encoder step per whole window of final mel frames the new audio completes.
    fn stream_push(
        &mut self,
        id: u64,
        samples: &[f32],
        on_text: &mut dyn FnMut(&str),
    ) -> Result<String> {
        let stream = self
            .streams
            .get_mut(&id)
            .ok_or_else(|| rejected("unknown ASR stream"))?;
        stream.samples.extend_from_slice(samples);
        let windows = self
            .pending_windows(&self.streams[&id], false)?
            .unwrap_or_default();
        let stream = self.streams.get_mut(&id).expect("present");
        stream.cut.clear();
        for (window, _) in windows {
            let (output, before) = (&self.output, &stream.tokens);
            let tokens = self
                .execution
                .stream_step(&mut stream.rnnt, &window, &mut |emitted| {
                    let all: Vec<u32> = before.iter().chain(emitted).copied().collect();
                    on_text(&detokenize(output, &all));
                })?;
            stream.tokens.extend(tokens);
            stream.steps += 1;
        }
        Ok(detokenize(&self.output, &stream.tokens))
    }

    fn accepts_context(&self) -> bool {
        false
    }

    fn stream_finals(&self) -> bool {
        self.execution.stream_slots().is_some()
    }

    fn stream_slots(&self) -> Option<usize> {
        self.execution.stream_slots()
    }

    fn stream_stride(&self) -> Option<(usize, usize)> {
        let w = self.execution.stream_windows()?;
        let hop = self.frontend.hop();
        Some((
            (w.first + self.frontend.reach_frames()) * hop,
            w.step.saturating_sub(w.history) * hop,
        ))
    }

    /// One window of every pushed stream with one left, up to one launch of
    /// `PacketRnnt::stream_batch` live streams and one of `PacketRnnt::upload_batch` upload
    /// streams. A push cuts its windows the round it joins; its later rounds step them.
    fn stream_push_round(&mut self, pushes: &[StreamPush<'_>]) -> Vec<Result<Option<String>>> {
        if self.stream_slots().is_none() {
            return crate::asr::push_alone(self, pushes);
        }
        let started = Instant::now();
        let mut results: Vec<Option<Result<Option<String>>>> =
            pushes.iter().map(|_| None).collect();
        // (push, stream): out of the map while they step.
        let mut active = Vec::with_capacity(pushes.len());
        for (index, push) in pushes.iter().enumerate() {
            match self.streams.remove(&push.id) {
                Some(stream) => active.push((index, stream)),
                None => results[index] = Some(Err(rejected("unknown ASR stream"))),
            }
        }
        let recut: Vec<bool> = active
            .iter()
            .map(|(index, stream)| !stream.continues(&pushes[*index]))
            .collect();
        let precomputed_stream_mel: Vec<Option<(&[f32], usize, usize)>> = active
            .iter()
            .zip(&recut)
            .map(|((index, stream), &rc)| {
                if !rc {
                    return None;
                }
                let push = &pushes[*index];
                let expected_total = stream.total_samples() + push.samples.len();
                let m = push.mel?;
                if m.samples_len != expected_total {
                    return None;
                }
                let w = self.geometry(stream).ok()?;
                if m.bins != w.bins {
                    return None;
                }
                let first = window_start(&w, stream.steps);
                if m.from_frame > first || m.from_frame + m.frames < first {
                    return None;
                }
                let offset = (first - m.from_frame) * w.bins;
                let tail = m.values.get(offset..)?;
                let frames = m.from_frame + m.frames - first;
                if tail.len() != frames * w.bins {
                    return None;
                }
                Some((tail, frames, m.complete))
            })
            .collect();
        for (((index, stream), &rc), pre_stream) in active
            .iter_mut()
            .zip(&recut)
            .zip(&precomputed_stream_mel)
        {
            let push = &pushes[*index];
            let new_total = stream.total_samples() + push.samples.len();
            if push.full_samples.is_some() && (!rc || pre_stream.is_some()) {
                // Fast path: mel was precomputed on caller thread, skip redundant PCM copy.
                stream.pushed_samples = new_total;
            } else if let Some((full, off)) = push.full_samples {
                if stream.samples.is_empty() && stream.pushed_samples > 0 {
                    stream.samples.extend_from_slice(full);
                    stream.sample_offset = off;
                } else {
                    stream.samples.extend_from_slice(push.samples);
                }
                stream.pushed_samples = new_total;
            } else {
                stream.samples.extend_from_slice(push.samples);
                stream.pushed_samples = stream.sample_offset + stream.samples.len();
            }
        }
        let needs_extract: Vec<bool> = active
            .iter()
            .zip(&recut)
            .zip(&precomputed_stream_mel)
            .map(|(((index, stream), &rc), pre_stream)| {
                rc && pre_stream.is_none()
                    && !(pushes[*index].finish
                        && stream.steps == 0
                        && stream.precomputed_mel.is_some())
            })
            .collect();
        let extracted_count = needs_extract.iter().filter(|&&ex| ex).count();
        let cutting = active.iter().zip(&needs_extract).filter(|(_, ex)| **ex);
        let mut frames = self
            .next_frames(cutting.map(|((_, stream), _)| stream))
            .into_iter();
        let packed_limits = self.execution.packed_upload_limits();
        // (push, stream, its next window and rows, whether it is the last)
        let mut stepping = Vec::with_capacity(active.len());
        // Packed variable-length offline uploads ready to run in one single wave:
        // (push_index, stream, features, decode_rows, was_deferred).
        let mut packed_ready: Vec<(usize, TranscriberStream, LogMelFeatures, usize, bool)> =
            Vec::new();
        let mut done = Vec::new();
        let mut pool = std::mem::take(&mut self.window_pool);
        for ((((index, mut stream), recut), extracted), pre_stream) in active
            .into_iter()
            .zip(recut)
            .zip(needs_extract)
            .zip(precomputed_stream_mel)
        {
            if recut {
                let finish = pushes[index].finish;
                let was_deferred = !extracted;
                let is_packed_candidate = packed_limits.is_some()
                    && stream.rnnt.is_upload()
                    && finish
                    && stream.steps == 0;
                if is_packed_candidate {
                    let (max_rows, _, max_mel) = packed_limits.expect("checked");
                    let frame_res = if extracted {
                        frames.next().expect("frames per cut")
                    } else if let Some((tail, n_frames, complete)) = pre_stream {
                        Ok((
                            LogMelFeatures {
                                bins: self.geometry(&stream).map_or(0, |w| w.bins),
                                frames: n_frames,
                                values: tail.to_vec(),
                            },
                            complete,
                        ))
                    } else {
                        let features = stream.precomputed_mel.take().expect("checked");
                        let complete = features.frames;
                        Ok((features, complete))
                    };
                    match frame_res {
                        Ok((features, complete)) => {
                            match self.execution.final_rows(features.frames) {
                                Ok(Some(decode_rows))
                                    if decode_rows.next_multiple_of(4) <= max_rows
                                        && (decode_rows.next_multiple_of(4) * 8)
                                            .max(features.frames)
                                            <= max_mel =>
                                {
                                    packed_ready.push((
                                        index,
                                        stream,
                                        features,
                                        decode_rows,
                                        was_deferred,
                                    ));
                                    continue;
                                }
                                Ok(other) => {
                                    let windows = match other {
                                        Some(rows) => self.geometry(&stream).map(|w| {
                                            Some(final_windows_pooled(
                                                &mut pool,
                                                &features.values,
                                                w,
                                                0,
                                                rows,
                                            ))
                                        }),
                                        None => Ok(None),
                                    };
                                    let _ = complete;
                                    match windows {
                                        Ok(Some(windows)) => {
                                            (stream.cut, stream.cut_finish) =
                                                (windows.into(), finish)
                                        }
                                        Ok(None) => {
                                            self.execution.stream_close(stream.rnnt);
                                            let cancel = AtomicBool::new(false);
                                            results[index] = Some(
                                                self.transcribe(&stream.samples, None, "", &cancel)
                                                    .map(|transcript| Some(transcript.text)),
                                            );
                                            continue;
                                        }
                                        Err(error) => {
                                            stream.cut.clear();
                                            results[index] = Some(Err(error));
                                            done.push((index, stream));
                                            continue;
                                        }
                                    }
                                }
                                Err(error) => {
                                    stream.cut.clear();
                                    results[index] = Some(Err(error));
                                    done.push((index, stream));
                                    continue;
                                }
                            }
                        }
                        Err(error) => {
                            stream.cut.clear();
                            results[index] = Some(Err(error));
                            done.push((index, stream));
                            continue;
                        }
                    }
                } else {
                    let trailing_silence_ms = pushes[index].trailing_silence_ms;
                    let windows = if extracted {
                        frames.next().expect("frames per cut").and_then(|f| {
                            self.windows(
                                &mut pool,
                                &self.geometry(&stream)?,
                                stream.steps,
                                f,
                                finish,
                                trailing_silence_ms,
                            )
                        })
                    } else if let Some((tail, n_frames, complete)) = pre_stream {
                        self.geometry(&stream).and_then(|w| {
                            self.windows_slice(
                                &mut pool,
                                &w,
                                stream.steps,
                                tail,
                                n_frames,
                                complete,
                                finish,
                                trailing_silence_ms,
                            )
                        })
                    } else {
                        let features = stream.precomputed_mel.take().expect("checked");
                        let complete = features.frames;
                        self.geometry(&stream).and_then(|w| {
                            self.windows(
                                &mut pool,
                                &w,
                                stream.steps,
                                (features, complete),
                                finish,
                                trailing_silence_ms,
                            )
                        })
                    };
                    match windows {
                        Ok(Some(windows)) => {
                            (stream.cut, stream.cut_finish) = (windows.into(), finish)
                        }
                        Ok(None) => {
                            self.execution.stream_close(stream.rnnt);
                            let cancel = AtomicBool::new(false);
                            results[index] = Some(
                                self.transcribe(&stream.samples, None, "", &cancel)
                                    .map(|transcript| Some(transcript.text)),
                            );
                            continue;
                        }
                        Err(error) => {
                            stream.cut.clear();
                            results[index] = Some(Err(error));
                            done.push((index, stream));
                            continue;
                        }
                    }
                }
            }
            match stream.cut.pop_front() {
                Some(next) => {
                    let last = stream.cut.is_empty();
                    stepping.push((index, stream, next, last));
                }
                None => done.push((index, stream)),
            }
        }
        let mel_us = started.elapsed().as_micros() as u64;
        // One launch a round per geometry, live streams first and finals first: a second launch
        // would hold every final in the round for both. The rest step next round, in push order.
        stepping
            .sort_by_key(|(index, stream, ..)| (stream.rnnt.is_upload(), !pushes[*index].finish));
        let live = stepping
            .iter()
            .take_while(|(_, stream, ..)| !stream.rnnt.is_upload())
            .count();
        let live_finishes = stepping[..live]
            .iter()
            .take_while(|(index, ..)| pushes[*index].finish)
            .count();
        let max_live = self.execution.stream_batch();
        // Keep per-round latency smooth near the GPU efficiency knee (128 streams) so finals
        // do not wait behind oversized background partial waves, while ramping smoothly up to
        // `max_live` whenever queued work exceeds 2x the knee (zero artificial throughput cap).
        const LIVE_WAVE_KNEE: usize = 160;
        let live_take = if max_live > LIVE_WAVE_KNEE && live > LIVE_WAVE_KNEE {
            LIVE_WAVE_KNEE
                .max(live_finishes)
                .max(live.saturating_sub(LIVE_WAVE_KNEE))
                .min(max_live)
                .min(live)
        } else {
            live.min(max_live)
        };
        let mut uploads = stepping.split_off(live);
        let deferred: Vec<_> = stepping
            .split_off(live_take)
            .into_iter()
            .chain(uploads.split_off(uploads.len().min(self.execution.upload_batch())))
            .collect();
        let deferred_count = deferred.len();
        for (index, mut stream, window, _) in deferred {
            stream.cut.push_front(window);
            self.streams.insert(pushes[index].id, stream);
            results[index] = Some(Ok(None));
        }
        let mut launches = 0;
        for launch in [&mut stepping[..], &mut uploads[..]] {
            if launch.is_empty() {
                continue;
            }
            launches += 1;
            let mut steps: Vec<_> = launch
                .iter_mut()
                .map(|(_, stream, (window, rows), _)| (&mut stream.rnnt, window.as_slice(), *rows))
                .collect();
            let stepped = self.execution.stream_step_batch(&mut steps);
            drop(steps);
            match stepped {
                Ok(tokens) => {
                    for ((_, stream, _, _), tokens) in launch.iter_mut().zip(tokens) {
                        stream.tokens.extend(tokens);
                        stream.steps += 1;
                    }
                }
                Err(error) => {
                    let message = error.to_string();
                    let mut error = Some(error);
                    for (index, stream, ..) in launch.iter_mut() {
                        stream.cut.clear();
                        let error = error
                            .take()
                            .unwrap_or_else(|| RuntimeError::Msg(message.clone()));
                        results[*index] = Some(Err(error));
                    }
                }
            }
        }
        if !packed_ready.is_empty() {
            if let Some((max_rows, max_items, _)) = packed_limits {
                // Keep live WS streams responsive when both run in the same round: cap packed
                // wave rows beside active live streams, otherwise fill the full 4096-row wave!
                let row_budget = if stepping.is_empty() {
                    max_rows
                } else {
                    max_rows.min(2048)
                };
                // Starvation-free length-clustered LJF wave packing:
                // deferred clips run first (zero starvation), and within each tier clips are
                // ordered longest-first so long clips cluster together into tight subsampling
                // t_buckets and finish RNNT decode together without straggler tails.
                packed_ready.sort_by(|a, b| b.4.cmp(&a.4).then_with(|| b.3.cmp(&a.3)));
                let mut wave = Vec::with_capacity(packed_ready.len());
                let mut rows_used = 0usize;
                let mut deferred_packed = Vec::new();
                for item in packed_ready {
                    let rows = item.3.next_multiple_of(4);
                    if wave.is_empty() || (wave.len() < max_items && rows_used + rows <= row_budget)
                    {
                        rows_used += rows;
                        wave.push(item);
                    } else {
                        deferred_packed.push(item);
                    }
                }
                for (index, mut stream, features, _, _) in deferred_packed {
                    stream.precomputed_mel = Some(features);
                    self.streams.insert(pushes[index].id, stream);
                    results[index] = Some(Ok(None));
                }
                launches += 1;
                let clips: Vec<(&[f32], usize, usize)> = wave
                    .iter()
                    .map(|(_, _, features, decode_rows, _)| {
                        (features.values.as_slice(), features.frames, *decode_rows)
                    })
                    .collect();
                let packed_res = self.execution.transcribe_packed_uploads(&clips);
                drop(clips);
                match packed_res {
                    Ok(token_lists) => {
                        for ((index, stream, _, _, _), tokens) in wave.into_iter().zip(token_lists)
                        {
                            self.execution.stream_close(stream.rnnt);
                            results[index] = Some(Ok(Some(detokenize(&self.output, &tokens))));
                        }
                    }
                    Err(error) => {
                        let message = error.to_string();
                        let mut error = Some(error);
                        for (index, stream, _, _, _) in wave {
                            self.execution.stream_close(stream.rnnt);
                            let err = error
                                .take()
                                .unwrap_or_else(|| RuntimeError::Msg(message.clone()));
                            results[index] = Some(Err(err));
                        }
                    }
                }
            }
        }
        tracing::debug!(
            pushes = pushes.len(),
            finishes = pushes.iter().filter(|push| push.finish).count(),
            extracted = extracted_count,
            stepped = stepping.len(),
            uploads = uploads.len(),
            deferred = deferred_count,
            launches,
            mel_us,
            total_us = started.elapsed().as_micros() as u64,
            "rnnt stream push round"
        );
        let mut stepped = Vec::with_capacity(stepping.len() + uploads.len());
        for (index, stream, (win_buf, _), last) in stepping.into_iter().chain(uploads) {
            if pool.len() < 512 {
                pool.push(win_buf);
            }
            stepped.push((index, stream, last));
        }
        self.window_pool = pool;
        for (index, mut stream, last) in stepped
            .into_iter()
            .chain(done.into_iter().map(|(i, s)| (i, s, true)))
        {
            let result = results[index]
                .take()
                .unwrap_or_else(|| Ok(last.then(|| detokenize(&self.output, &stream.tokens))));
            // A failed launch may have advanced the stream's caches and predictor slot: retire it.
            if result.is_err() || (pushes[index].finish && last) {
                self.execution.stream_close(stream.rnnt);
            } else {
                if let Ok(w) = self.geometry(&stream) {
                    stream.compact_consumed(&w, self.frontend.hop(), self.frontend.max_samples());
                }
                self.streams.insert(pushes[index].id, stream);
            }
            results[index] = Some(result);
        }
        results
            .into_iter()
            .map(|result| result.expect("every push is answered"))
            .collect()
    }

    fn stream_close(&mut self, id: u64) {
        if let Some(stream) = self.streams.remove(&id) {
            self.execution.stream_close(stream.rnnt);
        }
    }

    fn stream_fork(&mut self, id: u64) -> Result<Option<u64>> {
        let Some(source) = self.streams.get(&id) else {
            return Ok(None);
        };
        let Some(rnnt) = self.execution.stream_fork(&source.rnnt)? else {
            return Ok(None);
        };
        // The windows a push cut are its own: the copy's first push cuts afresh.
        let copy = TranscriberStream {
            rnnt,
            samples: source.samples.clone(),
            sample_offset: source.sample_offset,
            pushed_samples: source.pushed_samples,
            steps: source.steps,
            tokens: source.tokens.clone(),
            cut: VecDeque::new(),
            cut_finish: false,
            precomputed_mel: None,
        };
        let fork = self.next_stream;
        self.next_stream += 1;
        self.streams.insert(fork, copy);
        Ok(Some(fork))
    }

    fn trim_idle(&mut self) {
        self.execution.trim_idle();
    }

    /// A packet declaring a `language` answers in it only (or a declared alias of it); one
    /// without detects the language itself, so a requested language is accepted but not applied.
    fn language(&self, requested: Option<&str>) -> Result<Option<String>> {
        let Some(compiled) = &self.output.language else {
            return Ok(None);
        };
        let Some(requested) = requested else {
            return Ok(Some(compiled.clone()));
        };
        let compatible = requested.eq_ignore_ascii_case(compiled)
            || self
                .output
                .language_aliases
                .iter()
                .any(|(alias, l)| alias.eq_ignore_ascii_case(requested) && l == compiled);
        compatible.then(|| Some(compiled.clone())).ok_or_else(|| {
            rejected(format!(
                "packet was compiled for {compiled}, not {requested}"
            ))
        })
    }

    fn transcribe_with_mel(
        &mut self,
        samples: &[f32],
        mel: Option<LogMelFeatures>,
        language: Option<&str>,
        context: &str,
        cancel: &AtomicBool,
    ) -> Result<Transcript> {
        if !context.is_empty() {
            return Err(rejected(super::CONTEXT_UNSUPPORTED));
        }
        if cancel.load(Ordering::Relaxed) {
            return Err(rejected("ASR cancelled"));
        }
        let language = self.language(language)?;
        let features = match mel {
            Some(features) => features,
            None => self.frontend.extract(samples)?,
        };
        let valid_frames = features.frames;
        let expected = self.execution.input_elements();
        if features.values.len() > expected {
            return Err(rejected(format!(
                "audio produces {} feature values; packet capacity is {expected}",
                features.values.len()
            )));
        }
        let tokens = self.execution.transcribe_input_frames_with(
            &features.values,
            valid_frames,
            &mut |_| {},
        )?;
        if cancel.load(Ordering::Relaxed) {
            return Err(rejected("ASR cancelled"));
        }
        Ok(Transcript {
            text: detokenize(&self.output, &tokens),
            language,
        })
    }

    fn transcribe(
        &mut self,
        samples: &[f32],
        language: Option<&str>,
        context: &str,
        cancel: &AtomicBool,
    ) -> Result<Transcript> {
        self.transcribe_streaming(samples, language, context, cancel, &mut |_| {})
    }

    /// Text grows as the greedy RNNT loop emits tokens (after the whole encoder pass).
    fn transcribe_streaming(
        &mut self,
        samples: &[f32],
        language: Option<&str>,
        context: &str,
        cancel: &AtomicBool,
        on_text: &mut dyn FnMut(&str),
    ) -> Result<Transcript> {
        if !context.is_empty() {
            return Err(rejected(super::CONTEXT_UNSUPPORTED));
        }
        if cancel.load(Ordering::Relaxed) {
            return Err(rejected("ASR cancelled"));
        }
        let language = self.language(language)?;
        let features = self.frontend.extract(samples)?;
        let valid_frames = features.frames;
        let expected = self.execution.input_elements();
        if features.values.len() > expected {
            return Err(rejected(format!(
                "audio produces {} feature values; packet capacity is {expected}",
                features.values.len()
            )));
        }
        let mut input = features.values;
        input.resize(expected, 0.0);
        let output = &self.output;
        let tokens =
            self.execution
                .transcribe_input_frames_with(&input, valid_frames, &mut |emitted| {
                    on_text(&detokenize(output, emitted))
                })?;
        if cancel.load(Ordering::Relaxed) {
            return Err(rejected("ASR cancelled"));
        }
        Ok(Transcript {
            text: detokenize(&self.output, &tokens),
            language,
        })
    }
}

fn rejected(message: impl Into<String>) -> RuntimeError {
    RuntimeError::Rejected(format!("invalid packet RNNT: {}", message.into()))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Nemotron's stream: 4 rows from 32 new mel frames, 16 repeated.
    const W: StreamWindows = StreamWindows {
        first: 32,
        step: 48,
        history: 16,
        bins: 2,
        rows: 4,
    };

    #[test]
    fn final_windows_past_the_mel_frames_are_zeros() {
        let values: Vec<f32> = (1..=20).map(|v| v as f32).collect();
        let windows = final_windows(&values, W, 0, 10);
        let rows: Vec<_> = windows.iter().map(|w| w.1).collect();
        assert_eq!(rows, [4, 4, 2]);
        assert_eq!(windows[0].0[..20], values[..]);
        assert!(windows[0].0[20..].iter().all(|&v| v == 0.0));
        // The later windows start past the 10 frames.
        for (window, _) in &windows[1..] {
            assert_eq!(window.len(), W.step * W.bins);
            assert!(window.iter().all(|&v| v == 0.0));
        }
        assert_eq!(final_windows(&values, W, 3, 12), []);
    }
}
