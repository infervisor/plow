//! The `--asr-vad-packet` VAD: reads a `vad.frame.v1` packet (`plow_asset::speech_contract`) and
//! hands it to the host executor in [`plow_voice::vad`], which this module re-exports.

use std::path::Path;
use std::sync::{Arc, OnceLock};

use plow_asset::speech_contract::{self as contract, VadContract};
pub use plow_voice::vad::*;

use crate::asset::devblob::DevBlob;
use crate::exec::packet_runtime::PacketAsset;
use crate::{Result, RuntimeError};

fn reject(message: impl Into<String>) -> RuntimeError {
    RuntimeError::Rejected(message.into())
}

/// The `--asr-vad-packet` VAD, loaded once; `Err` when it is configured but does not load.
pub fn configured() -> Result<Option<Arc<Vad>>> {
    static VAD: OnceLock<std::result::Result<Option<Arc<Vad>>, String>> = OnceLock::new();
    VAD.get_or_init(
        || match &crate::config::RuntimeConfig::get().asr_vad_packet {
            None => Ok(None),
            Some(path) => load(path)
                .map(|vad| Some(Arc::new(vad)))
                .map_err(|e| format!("{}: {e}", path.display())),
        },
    )
    .clone()
    .map_err(RuntimeError::Rejected)
}

/// The executor of the VAD packet at `path`.
pub fn load(path: &Path) -> Result<Vad> {
    let raw = std::fs::read(path).map_err(|source| RuntimeError::Io {
        path: path.to_owned(),
        source,
    })?;
    let blob = DevBlob::parse(&raw)?;
    let asset = PacketAsset::load(path)?;
    if asset
        .pipelines()
        .iter()
        .any(|p| p.driver == contract::VAD_DRIVER_V0)
    {
        return Err(reject(format!(
            "{} is a contract-0 VAD packet; re-emit it (plowc --emit devblob) or upgrade it (asr_packet_upgrade vad)",
            contract::VAD_DRIVER_V0
        )));
    }
    let pipeline = asset
        .pipelines()
        .iter()
        .find(|p| p.driver == DRIVER)
        .ok_or_else(|| reject(format!("packet pipeline driver {DRIVER:?} is missing")))?;
    let parameter = |name: &str| {
        pipeline
            .parameters
            .get(name)
            .copied()
            .ok_or_else(|| reject(format!("VAD parameter {name} is missing")))
    };
    let version = parameter(contract::CONTRACT)?;
    if version > contract::VAD_CONTRACT {
        return Err(reject(format!(
            "VAD packet contract {version}; this plowrt implements {}",
            contract::VAD_CONTRACT
        )));
    }
    if parameter("executor")? != contract::EXECUTOR_HOST {
        return Err(reject(
            "VAD packet does not declare the host executor; this plowrt runs VAD on the host only",
        ));
    }
    let banks = parameter("state_banks")?;
    if !(1..=16).contains(&banks) {
        return Err(reject("VAD state bank count is invalid"));
    }
    let programs = (0..banks)
        .map(|bank| {
            let role = format!("step.{bank}");
            let index = *pipeline
                .programs
                .get(&role)
                .ok_or_else(|| reject(format!("VAD program {role} is missing")))?;
            Ok(blob
                .progs
                .get(index as usize)
                .ok_or_else(|| reject("VAD program index is invalid"))?
                .insts
                .clone())
        })
        .collect::<Result<Vec<_>>>()?;
    let (sample_rate, frame, context) = (
        parameter("sample_rate")? as u32,
        parameter("frame_samples")? as usize,
        parameter("context_samples")? as usize,
    );
    // Serving decodes and resamples every input to the canonical rate before the VAD sees it.
    if sample_rate != crate::asr::frontend::SAMPLE_RATE || frame == 0 || context > frame {
        return Err(reject(format!(
            "VAD packet frames {frame} + {context} samples at {sample_rate} Hz; plowrt feeds {} Hz frames",
            crate::asr::frontend::SAMPLE_RATE
        )));
    }
    let contract = VadContract::from_parameters(|name| pipeline.parameters.get(name).copied())
        .map_err(reject)?;

    let tensors = blob
        .tensors
        .iter()
        .map(|tensor| {
            if tensor.bytes % 4 != 0 {
                return Err(reject(format!("VAD tensor {} is not FP32", tensor.name)));
            }
            Ok(VadTensor {
                name: tensor.name.to_string(),
                elements: tensor.bytes as usize / 4,
                init: tensor.init.clone().map(|range| {
                    blob.init[range]
                        .chunks_exact(4)
                        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
                        .collect()
                }),
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let role = |name: &str| -> Result<usize> {
        let tensor = pipeline
            .tensors
            .get(name)
            .ok_or_else(|| reject(format!("VAD tensor {name} is missing")))?;
        blob.tensors
            .iter()
            .position(|t| t.name == tensor.name)
            .ok_or_else(|| reject("VAD tensor is undeclared"))
    };
    Vad::new(VadPacket {
        programs,
        tensors,
        input: role("input")?,
        probability: role("probability")?,
        sample_rate,
        frame,
        context,
        contract,
    })
    .map_err(reject)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ops::Range;

    /// `scripts/asr/silero_export.py` output compiled by `plowc --emit devblob`; skipped when absent.
    const MODEL: &str = "/home/ssm-user/models/silero-vad-v5";

    #[test]
    fn packet_matches_the_reference_probabilities() {
        let dir = Path::new(MODEL);
        let Ok(vad) = load(&dir.join("silero_vad.pkt")) else {
            return;
        };
        let reference: serde_json::Value =
            serde_json::from_slice(&std::fs::read(dir.join("reference.json")).unwrap()).unwrap();
        let values = |key: &str| -> Vec<f32> {
            reference[key]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_f64().unwrap() as f32)
                .collect()
        };
        let (signal, expected) = (values("signal"), values("probabilities"));
        let frames = signal.len() / vad.frame;
        let actual = vad.probabilities(&signal[..frames * vad.frame]);
        assert_eq!(actual.len(), expected.len());
        let worst = actual
            .iter()
            .zip(&expected)
            .map(|(a, e)| (a - e).abs())
            .fold(0.0f32, f32::max);
        assert!(worst < 1e-4, "max |p - p_torch| = {worst}");
        assert!(expected.iter().any(|&p| p > 0.5) && expected.iter().any(|&p| p < 0.1));
    }

    #[test]
    fn segments_join_short_pauses_drop_short_speech_and_pad() {
        let p = |speech: &[Range<usize>]| -> Vec<f32> {
            (0..100)
                .map(|f| {
                    if speech.iter().any(|r| r.contains(&f)) {
                        0.9
                    } else {
                        0.05
                    }
                })
                .collect()
        };
        let segment = |speech: &[Range<usize>], options| {
            speech_segments(&p(speech), 512, 16_000, 100 * 512, options)
        };
        // A 64 ms pause (< 100 ms) joins; 128 ms of speech (< 250 ms) is dropped; 30 ms pads.
        assert_eq!(
            segment(
                &[10..40, 42..60, 80..84],
                SegmentOptions::from_policy(&devgen::vad::POLICY.policy)
            ),
            vec![10 * 512 - 480..60 * 512 + 480]
        );
        // A pause shorter than both pads is split down the middle.
        let wide = SegmentOptions {
            speech_pad_ms: 100,
            ..SegmentOptions::from_policy(&devgen::vad::POLICY.policy)
        };
        let split = segment(&[10..40, 45..60], wide);
        assert_eq!(
            split,
            vec![
                10 * 512 - 1600..40 * 512 + 1280,
                40 * 512 + 1280..60 * 512 + 1600
            ]
        );
    }

    use crate::asr::endpoint::{EndpointConfig, Endpointer, Segment, CONTEXT};

    const CONFIG: EndpointConfig = EndpointConfig {
        min_silence_ms: 600,
        max_segment_ms: 25_000,
    };

    fn silence(seconds: f32) -> Vec<f32> {
        vec![0.0; (seconds * 16_000.0) as usize]
    }

    fn feed(e: &mut Endpointer, audio: &[f32], chunk: usize) -> Vec<Segment> {
        let mut out: Vec<_> = audio.chunks(chunk).flat_map(|c| e.push(c)).collect();
        out.extend(e.finish());
        out
    }

    #[test]
    fn silero_segments_follow_its_speech_frames() {
        let dir = std::path::Path::new("/home/ssm-user/models/silero-vad-v5");
        let Ok(vad) = load(&dir.join("silero_vad.pkt")) else {
            return;
        };
        let vad = Arc::new(vad);
        let reference: serde_json::Value =
            serde_json::from_slice(&std::fs::read(dir.join("reference.json")).unwrap()).unwrap();
        let signal: Vec<f32> = reference["signal"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap() as f32)
            .collect();
        let speech: Vec<usize> = vad
            .probabilities(&signal)
            .iter()
            .enumerate()
            .filter(|(_, &p)| p >= 0.5)
            .map(|(f, _)| f * 512)
            .collect();
        let segments = feed(
            &mut Endpointer::with_vad(CONFIG, vad.clone(), None),
            &signal,
            1_000,
        );
        assert_eq!(segments.len(), 1);
        let (first, last) = (speech[0] as u64, *speech.last().unwrap() as u64 + 512);
        assert_eq!(segments[0].start, first - CONTEXT as u64);
        assert!(segments[0].end >= last && segments[0].end <= last + CONTEXT as u64 + 512);
        assert!(feed(
            &mut Endpointer::with_vad(CONFIG, vad, None),
            &silence(5.0),
            4_000
        )
        .is_empty());
    }

    #[test]
    fn silero_turns_close_on_the_voice_not_on_its_decaying_probability() {
        let dir = std::path::Path::new("/home/ssm-user/models/silero-vad-v5");
        let Ok(vad) = load(&dir.join("silero_vad.pkt")) else {
            return;
        };
        let reference: serde_json::Value =
            serde_json::from_slice(&std::fs::read(dir.join("reference.json")).unwrap()).unwrap();
        let audio: Vec<f32> = reference["signal"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap() as f32)
            .collect();
        let closed = |mut e: Endpointer| {
            let mut fed = 0u64;
            audio.chunks(160).find_map(|c| {
                fed += c.len() as u64;
                e.push(c).into_iter().next().map(|_| fed)
            })
        };
        let energy = closed(Endpointer::new(CONFIG)).expect("energy closes the burst");
        let silero = closed(Endpointer::with_vad(CONFIG, Arc::new(vad), None))
            .expect("Silero closes the burst");
        // Both time the end by the voice's energy; Silero decides only in 32 ms frames.
        assert!(
            silero.abs_diff(energy) <= 512 + 160,
            "energy closed at {energy}, Silero at {silero}"
        );
    }

    /// Host cost of the VAD packet's step per second of audio (release, `--ignored --nocapture`,
    /// with `PLOW_ASR_VAD_PACKET` set).
    #[test]
    #[ignore = "microbench; run with --ignored"]
    fn vad_microbench() {
        let Ok(Some(vad)) = configured() else {
            return;
        };
        let seconds = 120usize;
        let call: Vec<f32> = (0..seconds * 16_000)
            .map(crate::asr::endpoint::speechlike)
            .collect();
        let mut stream = vad.open();
        let t = std::time::Instant::now();
        for frame in call.chunks_exact(vad.frame) {
            std::hint::black_box(vad.step(&mut stream, frame));
        }
        println!(
            "AUDIO VAD packet step         {:8.1} us per second of audio",
            t.elapsed().as_secs_f64() * 1e6 / seconds as f64
        );
    }
}
