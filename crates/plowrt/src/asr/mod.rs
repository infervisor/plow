pub mod audio_lm;
pub mod conformer;
pub mod encdec;
pub mod frontend;
#[cfg(feature = "gguf")]
pub mod nemotron;
pub mod numerals;
mod packet;
pub mod rnnt;
pub mod serving;
pub mod subsampling;
pub mod vad;

pub use plow_voice::{audio_frontend, endpoint};

use std::path::{Path, PathBuf};

use crate::exec::packet_runtime::PacketAsset;

#[derive(Clone, Debug, serde::Serialize)]
pub struct Transcript {
    pub text: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub language: Option<String>,
}

#[derive(Clone, Copy)]
pub struct TranscriptionInput<'a> {
    pub samples: &'a [f32],
    pub language: Option<&'a str>,
    pub context: &'a str,
    pub cancel: &'a std::sync::atomic::AtomicBool,
}

#[derive(Clone, Copy, Debug)]
pub struct FinalizationPolicy {
    pub final_padding_samples: usize,
    pub final_padding_amplitude: f32,
}

impl Default for FinalizationPolicy {
    fn default() -> Self {
        Self {
            final_padding_samples: 0,
            final_padding_amplitude: 0.0,
        }
    }
}

/// Precomputed streaming log-mel tail (`from_frame..from_frame + frames`) extracted on caller
/// worker threads in parallel with GPU execution.
#[derive(Clone, Copy)]
pub struct StreamMel<'a> {
    pub from_frame: usize,
    pub frames: usize,
    pub bins: usize,
    pub complete: usize,
    pub samples_len: usize,
    pub values: &'a [f32],
}

/// Audio for one stream of [`Transcriber::stream_push_round`].
#[derive(Clone, Copy)]
pub struct StreamPush<'a> {
    pub id: u64,
    pub samples: &'a [f32],
    /// The recording ends here: the text is its final transcript (what [`Transcriber::transcribe`]
    /// answers for the whole recording) and the stream closes.
    pub finish: bool,
    /// Optional precomputed log-mel frames covering the pending window(s) for this push.
    pub mel: Option<StreamMel<'a>>,
    /// Trailing silence (ms) already present at the end of `samples` on a `finish` push;
    /// lets the engine skip redundant zero-padding rows beyond what the audio already supplies.
    pub trailing_silence_ms: u32,
    /// Optional full turn buffer `(samples, sample_offset)` owned by the caller so the engine can
    /// skip redundant per-round PCM copies when precomputed streaming mel hits.
    pub full_samples: Option<(&'a [f32], usize)>,
}

/// The refusal of a non-empty prompt by an engine that cannot condition on one.
pub const CONTEXT_UNSUPPORTED: &str = "speech context is not implemented";

pub trait Transcriber: Send {
    fn language(&self, requested: Option<&str>) -> crate::Result<Option<String>>;
    /// Whether a request's prompt (`context`) conditions the transcript. An engine that cannot
    /// refuses a non-empty one ([`CONTEXT_UNSUPPORTED`]) on every path, streamed or offline.
    fn accepts_context(&self) -> bool {
        true
    }
    fn finalization_policy(&self) -> FinalizationPolicy {
        FinalizationPolicy::default()
    }
    fn batch_capacity(&self) -> usize {
        1
    }
    /// Count the engine's launches against its packet's capacities into `buckets`
    /// (`obs::bucket`).
    fn observe_buckets(&mut self, _buckets: &std::sync::Arc<crate::obs::bucket::BucketDemand>) {}
    fn transcribe(
        &mut self,
        samples: &[f32],
        language: Option<&str>,
        context: &str,
        cancel: &std::sync::atomic::AtomicBool,
    ) -> crate::Result<Transcript>;

    /// `transcribe`, reporting the transcript so far each time it grows (streamed deltas). An
    /// engine that decodes in one step reports the final text once.
    fn transcribe_streaming(
        &mut self,
        samples: &[f32],
        language: Option<&str>,
        context: &str,
        cancel: &std::sync::atomic::AtomicBool,
        on_text: &mut dyn FnMut(&str),
    ) -> crate::Result<Transcript> {
        let transcript = self.transcribe(samples, language, context, cancel)?;
        on_text(&transcript.text);
        Ok(transcript)
    }

    /// Open an incremental (cache-aware) stream, or `None` when the engine has none: then partial
    /// transcripts re-run [`Transcriber::transcribe`] on the audio so far.
    fn stream_open(&mut self) -> crate::Result<Option<u64>> {
        Ok(None)
    }

    /// Append audio to stream `id`; returns the transcript of the audio decoded so far (it trails
    /// the audio by the encoder's lookahead), reporting each growth through `on_text`.
    fn stream_push(
        &mut self,
        id: u64,
        samples: &[f32],
        on_text: &mut dyn FnMut(&str),
    ) -> crate::Result<String> {
        let _ = (id, samples, on_text);
        Err(crate::RuntimeError::Rejected(
            "this ASR engine has no incremental stream".into(),
        ))
    }

    fn stream_close(&mut self, id: u64) {
        let _ = id;
    }

    /// Open a copy of stream `id` that steps on independently, so a speculative final can end the
    /// copy while the recording may still grow. `None`: no copies, or too few stream slots left.
    fn stream_fork(&mut self, id: u64) -> crate::Result<Option<u64>> {
        let _ = id;
        Ok(None)
    }

    /// Reclaim idle demand-backed stream resources after traffic drops to zero.
    fn trim_idle(&mut self) {}

    /// Whether [`Transcriber::stream_push_round`] answers finals (`finish`).
    fn stream_finals(&self) -> bool {
        false
    }

    /// Streams that can be open at once; `None`: no fixed limit.
    fn stream_slots(&self) -> Option<usize> {
        None
    }

    /// `(first_samples, step_samples)` of 16 kHz audio for an incremental stream's first window
    /// and each subsequent step, from the packet's streaming window geometry.
    fn stream_stride(&self) -> Option<(usize, usize)> {
        None
    }

    /// Open a stream for a whole recording (an upload): one push brings all its audio with
    /// `finish`, and [`Transcriber::stream_push_round`] steps it in launches of upload streams
    /// apart from the live ones. `None`: no upload streams, or every stream slot is open.
    fn upload_open(&mut self) -> crate::Result<Option<u64>> {
        Ok(None)
    }

    /// Thread-safe log-mel frontend when the engine supports precomputing upload features on
    /// request threads in parallel with GPU execution.
    fn mel_frontend(&self) -> Option<std::sync::Arc<frontend::PacketLogMelFrontend>> {
        None
    }

    /// Like [`Self::upload_open`], taking precomputed whole-recording log-mel features when
    /// available so `stream_push_round` does not stall the GPU thread on CPU FFTs.
    fn upload_open_with_mel(
        &mut self,
        mel: &mut Option<frontend::LogMelFeatures>,
    ) -> crate::Result<Option<u64>> {
        let _ = mel;
        self.upload_open()
    }

    /// Like [`Self::upload_open_with_mel`], carrying the request's optional language code for
    /// multilingual engines that select per-request prompt tokens.
    fn upload_open_with_mel_and_language(
        &mut self,
        mel: &mut Option<frontend::LogMelFeatures>,
        language: Option<&str>,
    ) -> crate::Result<Option<u64>> {
        self.language(language)?;
        self.upload_open_with_mel(mel)
    }

    /// Like [`Self::transcribe`], reusing precomputed log-mel features when provided.
    fn transcribe_with_mel(
        &mut self,
        samples: &[f32],
        mel: Option<frontend::LogMelFeatures>,
        language: Option<&str>,
        context: &str,
        cancel: &std::sync::atomic::AtomicBool,
    ) -> crate::Result<Transcript> {
        let _ = mel;
        self.transcribe(samples, language, context, cancel)
    }

    /// Upload streams one round steps at most; 0 without upload streams.
    fn upload_batch(&self) -> usize {
        0
    }

    /// Whether even a single queued non-streaming upload should step via `open_uploads`/
    /// `step_uploads` rather than blocking in `transcribe_with_mel`, preventing `c=2` and
    /// low-rate Poisson arrivals from phase-locking into serial execution.
    fn continuous_batch_uploads(&self) -> bool {
        false
    }

    /// Appends each push's audio to its stream (one push per id) and steps the next window of
    /// each, their steps sharing launches (an engine may defer some to the next round). A push
    /// answers its stream's text once the stream has no window left (a finished stream then
    /// closes); `None`: push it again, with no more audio, to step the next.
    fn stream_push_round(
        &mut self,
        pushes: &[StreamPush<'_>],
    ) -> Vec<crate::Result<Option<String>>> {
        push_alone(self, pushes)
    }

    /// [`Transcriber::stream_push`] for several streams at once (one per id), in rounds of
    /// [`Transcriber::stream_push_round`]. Returns each stream's text in order.
    fn stream_push_batch(&mut self, pushes: &[StreamPush<'_>]) -> Vec<crate::Result<String>> {
        let mut answers: Vec<Option<crate::Result<String>>> = pushes.iter().map(|_| None).collect();
        let mut round: Vec<(usize, StreamPush<'_>)> = pushes.iter().copied().enumerate().collect();
        while !round.is_empty() {
            let current: Vec<StreamPush<'_>> = round.iter().map(|(_, push)| *push).collect();
            let results = self.stream_push_round(&current);
            let mut next = Vec::with_capacity(round.len());
            for ((index, push), result) in round.into_iter().zip(results) {
                match result {
                    Ok(None) => next.push((
                        index,
                        StreamPush {
                            samples: &[],
                            mel: None,
                            ..push
                        },
                    )),
                    Ok(Some(text)) => answers[index] = Some(Ok(text)),
                    Err(error) => answers[index] = Some(Err(error)),
                }
            }
            round = next;
        }
        answers
            .into_iter()
            .map(|answer| answer.expect("every push is answered"))
            .collect()
    }

    fn transcribe_batch(
        &mut self,
        requests: &[TranscriptionInput<'_>],
    ) -> crate::Result<Vec<crate::Result<Transcript>>> {
        if requests.is_empty() || requests.len() > self.batch_capacity() {
            return Err(crate::RuntimeError::Rejected(format!(
                "ASR batch needs 1..={} recordings",
                self.batch_capacity()
            )));
        }
        Ok(requests
            .iter()
            .map(|request| {
                self.transcribe(
                    request.samples,
                    request.language,
                    request.context,
                    request.cancel,
                )
            })
            .collect())
    }
}

/// Each push through [`Transcriber::stream_push`], all its windows at once (no finals).
fn push_alone<T: Transcriber + ?Sized>(
    engine: &mut T,
    pushes: &[StreamPush<'_>],
) -> Vec<crate::Result<Option<String>>> {
    pushes
        .iter()
        .map(|push| {
            if push.finish {
                engine.stream_close(push.id);
                return Err(crate::RuntimeError::Rejected(
                    "this ASR engine answers no finals from its stream".into(),
                ));
            }
            engine
                .stream_push(push.id, push.samples, &mut |_| {})
                .map(Some)
        })
        .collect()
}

impl<T: Transcriber + ?Sized> Transcriber for Box<T> {
    fn language(&self, requested: Option<&str>) -> crate::Result<Option<String>> {
        (**self).language(requested)
    }

    fn accepts_context(&self) -> bool {
        (**self).accepts_context()
    }

    fn batch_capacity(&self) -> usize {
        (**self).batch_capacity()
    }

    fn observe_buckets(&mut self, buckets: &std::sync::Arc<crate::obs::bucket::BucketDemand>) {
        (**self).observe_buckets(buckets)
    }

    fn finalization_policy(&self) -> FinalizationPolicy {
        (**self).finalization_policy()
    }

    fn transcribe(
        &mut self,
        samples: &[f32],
        language: Option<&str>,
        context: &str,
        cancel: &std::sync::atomic::AtomicBool,
    ) -> crate::Result<Transcript> {
        (**self).transcribe(samples, language, context, cancel)
    }

    fn transcribe_streaming(
        &mut self,
        samples: &[f32],
        language: Option<&str>,
        context: &str,
        cancel: &std::sync::atomic::AtomicBool,
        on_text: &mut dyn FnMut(&str),
    ) -> crate::Result<Transcript> {
        (**self).transcribe_streaming(samples, language, context, cancel, on_text)
    }

    fn stream_open(&mut self) -> crate::Result<Option<u64>> {
        (**self).stream_open()
    }

    fn stream_push(
        &mut self,
        id: u64,
        samples: &[f32],
        on_text: &mut dyn FnMut(&str),
    ) -> crate::Result<String> {
        (**self).stream_push(id, samples, on_text)
    }

    fn stream_close(&mut self, id: u64) {
        (**self).stream_close(id)
    }

    fn trim_idle(&mut self) {
        (**self).trim_idle()
    }

    fn stream_finals(&self) -> bool {
        (**self).stream_finals()
    }

    fn stream_slots(&self) -> Option<usize> {
        (**self).stream_slots()
    }

    fn stream_stride(&self) -> Option<(usize, usize)> {
        (**self).stream_stride()
    }

    fn upload_open(&mut self) -> crate::Result<Option<u64>> {
        (**self).upload_open()
    }

    fn mel_frontend(&self) -> Option<std::sync::Arc<frontend::PacketLogMelFrontend>> {
        (**self).mel_frontend()
    }

    fn upload_open_with_mel(
        &mut self,
        mel: &mut Option<frontend::LogMelFeatures>,
    ) -> crate::Result<Option<u64>> {
        (**self).upload_open_with_mel(mel)
    }

    fn upload_open_with_mel_and_language(
        &mut self,
        mel: &mut Option<frontend::LogMelFeatures>,
        language: Option<&str>,
    ) -> crate::Result<Option<u64>> {
        (**self).upload_open_with_mel_and_language(mel, language)
    }

    fn transcribe_with_mel(
        &mut self,
        samples: &[f32],
        mel: Option<frontend::LogMelFeatures>,
        language: Option<&str>,
        context: &str,
        cancel: &std::sync::atomic::AtomicBool,
    ) -> crate::Result<Transcript> {
        (**self).transcribe_with_mel(samples, mel, language, context, cancel)
    }

    fn upload_batch(&self) -> usize {
        (**self).upload_batch()
    }

    fn continuous_batch_uploads(&self) -> bool {
        (**self).continuous_batch_uploads()
    }

    fn stream_push_round(
        &mut self,
        pushes: &[StreamPush<'_>],
    ) -> Vec<crate::Result<Option<String>>> {
        (**self).stream_push_round(pushes)
    }

    fn stream_push_batch(&mut self, pushes: &[StreamPush<'_>]) -> Vec<crate::Result<String>> {
        (**self).stream_push_batch(pushes)
    }

    fn transcribe_batch(
        &mut self,
        requests: &[TranscriptionInput<'_>],
    ) -> crate::Result<Vec<crate::Result<Transcript>>> {
        (**self).transcribe_batch(requests)
    }
}

pub struct LoadedPacketTranscriber {
    pub pipeline: String,
    pub driver: String,
    pub backend: &'static str,
    pub engine: Box<dyn Transcriber>,
}

#[derive(Debug, Clone)]
pub struct DetectedPacketAsr {
    pub name: String,
    pub packet: PathBuf,
    pub tokenizer: PathBuf,
    pub driver: String,
}

pub fn is_supported_packet_driver(driver: &str) -> bool {
    matches!(driver, "rnnt.greedy.v1" | "causal.v1" | "encdec.greedy.v1")
}

/// Detect a standalone packet-ASR bundle directory passed via `--assets <dir>` (no `weights.json`,
/// single `.pkt` declaring a supported ASR pipeline driver).
pub fn detect_packet_dir(dir: &Path) -> crate::Result<Option<DetectedPacketAsr>> {
    if dir.join("weights.json").is_file() {
        return Ok(None);
    }
    let Some(packet) = crate::asset::devblob::DevBlob::find_in_dir(dir)? else {
        return Ok(None);
    };
    let Some(asset) = PacketAsset::load_if_present(&packet)? else {
        return Ok(None);
    };
    let mut supported = asset
        .pipelines()
        .iter()
        .filter(|pipeline| is_supported_packet_driver(pipeline.driver.as_str()));
    let Some(pipeline) = supported.next() else {
        return Ok(None);
    };
    if supported.next().is_some() {
        return Err(crate::RuntimeError::Rejected(format!(
            "{}: packet has multiple ASR pipelines; selection is ambiguous",
            packet.display()
        )));
    }
    let bundle_name = std::fs::read(dir.join("bundle.json"))
        .ok()
        .and_then(|raw| serde_json::from_slice::<serde_json::Value>(&raw).ok())
        .and_then(|v| v.get("name")?.as_str().map(str::trim).map(str::to_string))
        .filter(|s| !s.is_empty());
    let pipe_string_name = ["served_name", "model_name"]
        .into_iter()
        .find_map(|k| pipeline.strings.get(k))
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let pipe_name = (!pipeline.name.trim().is_empty() && pipeline.name != "transcribe")
        .then(|| pipeline.name.trim().to_string());
    let stem_name = packet
        .file_stem()
        .and_then(|s| s.to_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    let dir_name = dir
        .file_name()
        .and_then(|s| s.to_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    let name = bundle_name
        .or(pipe_string_name)
        .or(pipe_name)
        .or(stem_name)
        .or(dir_name)
        .unwrap_or_else(|| "asr".into());
    let tk_file = dir.join("tokenizer.json");
    let (checkpoint, source) = crate::asset::serve::checkpoint_source(dir);
    let tokenizer =
        if source == crate::asset::serve::CheckpointSource::Explicit || !tk_file.is_file() {
            checkpoint
        } else if pipeline.driver == "causal.v1" {
            dir.to_owned()
        } else {
            tk_file
        };
    Ok(Some(DetectedPacketAsr {
        name,
        packet,
        tokenizer,
        driver: pipeline.driver.clone(),
    }))
}

pub fn load_packet_transcriber(
    packet: &Path,
    tokenizer: &Path,
    backend: &str,
) -> crate::Result<LoadedPacketTranscriber> {
    load_packet_transcriber_on(packet, tokenizer, backend, 0)
}

pub fn load_packet_transcriber_on(
    packet: &Path,
    tokenizer: &Path,
    backend: &str,
    device: u8,
) -> crate::Result<LoadedPacketTranscriber> {
    let asset = PacketAsset::load(packet)?;
    let mut supported = asset
        .pipelines()
        .iter()
        .filter(|pipeline| is_supported_packet_driver(pipeline.driver.as_str()));
    let pipeline = supported.next().ok_or_else(|| {
        crate::RuntimeError::Rejected("packet has no supported ASR pipeline".into())
    })?;
    if supported.next().is_some() {
        return Err(crate::RuntimeError::Rejected(
            "packet has multiple ASR pipelines; selection is ambiguous".into(),
        ));
    }
    let pipeline_name = pipeline.name.clone();
    let driver = pipeline.driver.clone();
    let (engine, loaded_backend) = match driver.as_str() {
        "rnnt.greedy.v1" => {
            let engine = packet::PacketRnntTranscriber::load(packet, backend, device)?;
            let loaded_backend = engine.backend();
            (Box::new(engine) as Box<dyn Transcriber>, loaded_backend)
        }
        "causal.v1" => load_causal_transcriber(packet, tokenizer, backend, device)?,
        "encdec.greedy.v1" => {
            let engine =
                encdec::PacketEncDecTranscriber::load_on(packet, tokenizer, backend, device)?;
            let loaded_backend = engine.backend();
            (Box::new(engine) as Box<dyn Transcriber>, loaded_backend)
        }
        _ => unreachable!(),
    };
    Ok(LoadedPacketTranscriber {
        pipeline: pipeline_name,
        driver,
        backend: loaded_backend,
        engine,
    })
}

fn load_causal_transcriber(
    packet: &Path,
    tokenizer: &Path,
    backend: &str,
    device: u8,
) -> crate::Result<(Box<dyn Transcriber>, &'static str)> {
    let (engine, loaded_backend) =
        audio_lm::AudioLmAsr::load_on(packet, tokenizer, backend, device)?;
    Ok((Box::new(engine), loaded_backend))
}

#[cfg(test)]
mod abi_guard_tests {
    use std::collections::BTreeMap;

    use packet::dev::DevOp;
    use packet::devbuild::{Builder, Model, SectionData, SECT_METADATA};
    use plow_asset::packet_pipeline::{
        PacketPipeline, PacketPipelines, PipelineDType, PipelineTensor, SECTION, VERSION,
    };

    fn write_test_packet(path: &std::path::Path, driver: &str, pipe_name: &str) {
        let mut builder = Builder::new(1);
        let values = builder.tensor("in.values", 16);
        builder.emit(DevOp::SiluF32, builder.all(), &[], |inst| {
            inst.t[..2].copy_from_slice(&[values, values]);
            inst.i[0] = 4;
        });
        let tensors = builder.tensors();
        let program = builder.finish();
        let model = Model {
            n_cu: 1,
            target: 0,
            tensors,
            progs: vec![program],
            prog_t: vec![1],
            kv_row_insts: vec![],
            gen: vec![],
        };
        let metadata = PacketPipelines {
            version: VERSION,
            pipelines: vec![PacketPipeline {
                name: pipe_name.into(),
                driver: driver.into(),
                programs: BTreeMap::from([("run".into(), 0)]),
                tensors: BTreeMap::from([(
                    "input".into(),
                    PipelineTensor {
                        name: "in.values".into(),
                        dtype: PipelineDType::F32,
                        shape: vec![4],
                    },
                )]),
                parameters: BTreeMap::new(),
                strings: BTreeMap::new(),
            }],
        };
        let image = model.to_blob_v6(&[SectionData {
            kind: SECT_METADATA,
            name: SECTION.into(),
            data: serde_json::to_vec(&metadata).unwrap(),
        }]);
        std::fs::write(path, image).unwrap();
    }

    #[test]
    fn detect_packet_dir_identifies_standalone_asr_and_skips_registry_or_non_asr() {
        let root = std::env::temp_dir().join(format!("plow-asr-detect-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();

        let pkt = root.join("speech_asr.pkt");
        write_test_packet(&pkt, "rnnt.greedy.v1", "transcribe");
        std::fs::write(root.join("tokenizer.json"), "{}").unwrap();

        let det = super::detect_packet_dir(&root).unwrap().expect("detected");
        assert_eq!(det.name, "speech_asr");
        assert_eq!(det.driver, "rnnt.greedy.v1");
        assert_eq!(det.packet, pkt);
        assert_eq!(det.tokenizer, root.join("tokenizer.json"));

        // `bundle.json` name takes precedence over packet stem.
        std::fs::write(root.join("bundle.json"), r#"{"name":"custom-asr-slug"}"#).unwrap();
        let det = super::detect_packet_dir(&root).unwrap().expect("detected");
        assert_eq!(det.name, "custom-asr-slug");

        write_test_packet(&pkt, "causal.v1", "transcribe");
        let detected = || super::detect_packet_dir(&root).unwrap().unwrap().tokenizer;
        assert_eq!(detected(), root);
        let explicit = root.join("external");
        std::fs::create_dir(&explicit).unwrap();
        crate::asset::serve::set_checkpoint(&root, &explicit).unwrap();
        assert_eq!(detected(), explicit);
        crate::asset::serve::clear_checkpoint(&root);
        std::fs::remove_file(root.join("tokenizer.json")).unwrap();
        std::fs::create_dir(root.join("checkpoint")).unwrap();
        assert_eq!(detected(), root.join("checkpoint"));

        // Standard registry bundles (`weights.json`) are left to `Registry::load`.
        std::fs::write(root.join("weights.json"), "{}").unwrap();
        assert!(super::detect_packet_dir(&root).unwrap().is_none());
        std::fs::remove_file(root.join("weights.json")).unwrap();

        // Non-ASR packet drivers (e.g. TTS) are ignored by ASR detection.
        write_test_packet(&pkt, "tts.voxcpm.v1", "voxcpm2");
        assert!(super::detect_packet_dir(&root).unwrap().is_none());

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn packet_asr_drivers_contain_no_model_specific_names() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/asr");
        for file in ["encdec.rs", "rnnt.rs", "packet.rs"] {
            let text = std::fs::read_to_string(dir.join(file))
                .unwrap_or_else(|e| panic!("failed to read {file}: {e}"));
            let lower = text.to_ascii_lowercase();
            for forbidden in ["cohere", "qwen3", "parakeet"] {
                assert!(
                    !lower.contains(forbidden),
                    "model-specific token {forbidden:?} found in packet driver {file}"
                );
            }
        }
    }
}
