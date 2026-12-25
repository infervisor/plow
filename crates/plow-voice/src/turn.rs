//! Turn tracking for a live call: from 16 kHz audio, whether the caller is speaking, how long the
//! silence since has lasted, and whether the turn has ended. The VAD packet decides speech when
//! one is loaded; an adaptive energy rule does otherwise. The tracker only observes: it never
//! changes or trims the audio.

use std::collections::VecDeque;
use std::sync::Arc;

use crate::resample::SAMPLE_RATE;

/// Trailing silence after speech before launching a speculative final flush on the live stream.
/// 440 ms avoids short mid-sentence pause forks while still completing ~200+ ms before typical
/// 650-700 ms endpointing `Finalize` messages.
pub const SPEC_SILENCE_MS: u32 = 440;
/// Minimum speech duration before silence can trigger a speculative final.
pub const MIN_SPEC_SPEECH_MS: u32 = 120;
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

/// Read-only silence tracker: observes 16 kHz audio to trigger speculative finalization during
/// trailing silence without ever modifying or trimming the turn's audio buffer.
enum SilenceDetector {
    Vad {
        vad: Arc<crate::vad::Vad>,
        stream: crate::vad::VadStream,
        threshold: f32,
        release: f32,
        speaking: bool,
    },
    Energy {
        levels: VecDeque<f32>,
    },
}

pub struct SilenceTracker {
    detector: SilenceDetector,
    frame: usize,
    frame_ms: u32,
    pending: Vec<f32>,
    speech_ms: u32,
    /// Silence since the last speech frame (ms); 0 before any speech and while speaking.
    pub quiet_ms: u32,
    /// Counts up on every frame of speech: a change means the caller spoke again.
    pub speech_generation: u64,
    /// Consecutive speech frames seen while currently quiet (2-frame debounce blocks 32 ms clicks).
    onset_streak: u8,
    turns: TurnRule,
    /// Speech flag of each frame since the turn's first speech, newest last; kept only while a
    /// share of silent frames (not a run of them) ends turns.
    recent: VecDeque<bool>,
}

/// How `/v1/listen` decides that a caller spoke and then stopped.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TurnRule {
    /// Speech probability that opens speech, in place of the VAD packet's own.
    pub vad_threshold: Option<f32>,
    /// Least speech (ms) a turn needs before the server may end it.
    pub min_speech_ms: u32,
    /// Share (percent) of the frames in the endpointing window that must be silent. 100 is the
    /// plain rule: that much unbroken silence.
    pub silent_pct: u32,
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
    fn thresholds(&self, mut policy: crate::vad::SegmentOptions) -> (f32, f32) {
        if let Some(threshold) = self.vad_threshold {
            policy.threshold = threshold;
        }
        (policy.threshold, policy.release_threshold())
    }
}

/// Longest endpointing window a connection may ask for (ms).
pub const MAX_ENDPOINTING_MS: u32 = 10_000;

impl SilenceTracker {
    pub fn new(vad: Option<Arc<crate::vad::Vad>>, turns: TurnRule) -> Self {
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

    pub fn push(&mut self, samples: &[f32]) {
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

    pub fn is_neural_vad(&self) -> bool {
        matches!(self.detector, SilenceDetector::Vad { .. })
    }

    pub fn effective_trailing_silence_ms(&self, quiet_ms: u32) -> u32 {
        if self.is_neural_vad() {
            quiet_ms
        } else {
            quiet_ms.saturating_sub(80)
        }
    }

    pub fn speech_seen(&self) -> bool {
        self.speech_ms > 0
    }

    pub fn should_speculate(&self, last_spec_gen: Option<u64>) -> bool {
        self.speech_ms >= MIN_SPEC_SPEECH_MS
            && self.quiet_ms >= SPEC_SILENCE_MS
            && last_spec_gen != Some(self.speech_generation)
    }

    /// The caller stopped: speech, then `silence_ms` without any. With a silent share under 100
    /// percent, that share of the last `silence_ms` since the turn's first speech is enough, so a
    /// click or a breath in the pause does not hold the turn open.
    pub fn turn_ended(&self, silence_ms: u32) -> bool {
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

    pub fn reset_turn(&mut self) {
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
pub fn tail_low_energy_ms(samples: &[f32]) -> u32 {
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

#[cfg(test)]
mod tests {
    use super::*;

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

    #[test]
    fn a_vad_threshold_keeps_the_packets_hysteresis() {
        let policy = crate::vad::SegmentOptions {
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
}
