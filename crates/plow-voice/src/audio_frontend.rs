//! Per-call audio conditioning for streaming sessions (`/v1/listen`), on the CPU, at 16 kHz.
//!
//! A session keeps two views of the caller's audio. Turn detection (VAD, endpointing) reads the
//! audio as it arrived, so gain can never turn line hiss into speech. The model reads what
//! [`AudioFrontend`] returns: optionally high-passed, optionally levelled by an automatic gain
//! control with a peak limiter. Both views hold the same samples at the same positions.
//!
//! Work is done in whole 20 ms frames. With nothing enabled the audio passes through untouched,
//! bit for bit, without delay and without a copy, and the frames are only measured
//! ([`TurnAudio`]). With a stage enabled the output trails the input by under one frame until
//! [`AudioFrontend::flush`]. A part-frame left at a flush is conditioned with the gain as it
//! stands: a few samples say nothing reliable about level, so they move neither the noise floor
//! nor the gain. A frame holding a sample that is not a number is passed on untouched and is not
//! measured.
//!
//! The gain control only multiplies samples. Per frame it tracks a noise floor (drops at once,
//! rises slowly), calls a frame speech when it stands clear of that floor, smooths the level of
//! speech frames, and turns the gain towards `target - speech level`: quickly down, slowly up,
//! quickly up during the call's first half second of speech so a short first reply is lifted.
//! Silence holds the gain. Its state lasts the call, not the turn.

use std::borrow::Cow;

use crate::resample::SAMPLE_RATE;

/// 20 ms analysis frame.
pub const FRAME: usize = SAMPLE_RATE as usize / 50;
const FRAME_S: f64 = 0.02;
/// A frame this far over the noise floor, and louder than the absolute minimum, is speech.
const SPEECH_ABOVE_FLOOR_DB: f64 = 9.0;
const SPEECH_MIN_DB: f64 = -60.0;
/// The floor follows a quieter frame at once and rises this slowly.
const FLOOR_RISE_DB_S: f64 = 0.5;
/// Smoothing of the speech level: a time constant of 0.4 s, as the share of the way one frame
/// moves it (`1 - exp(-0.02 / 0.4)`).
const LEVEL_ALPHA: f64 = 0.048_770_575_499_285_984;
#[cfg(test)]
const LEVEL_TAU_S: f64 = 0.4;
/// Gain slew: fast down (a loud caller must not clip), slow up (no pumping).
const DOWN_DB_S: f64 = 30.0;
const UP_DB_S: f64 = 6.0;
/// Until the call's first `FIRST_SPEECH_S` of speech the gain may rise this fast.
const FIRST_UP_DB_S: f64 = 60.0;
const FIRST_SPEECH_S: f64 = 0.5;
/// The limiter's ceiling (-1 dBFS).
const PEAK_CEILING: f32 = 0.89;
/// A sample at or above this is counted as clipped; G.711 saturates at 0.98 of full scale.
const CLIP_LEVEL: f32 = 0.975;
/// Floors below this are digital silence, not line noise.
const DIGITAL_SILENCE_DB: f64 = -100.0;

fn db(x: f64) -> f64 {
    20.0 * x.max(1e-10).log10()
}

/// Gain control settings, in dB (levels in dBFS).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AgcParams {
    /// Speech level the model should hear.
    pub target_db: f64,
    /// Most boost and most cut.
    pub max_db: f64,
    pub min_db: f64,
    /// When set, the boost never lifts the noise floor above this level, so a noisy line gets
    /// less gain than a quiet one.
    pub noise_ceiling_db: Option<f64>,
}

impl Default for AgcParams {
    fn default() -> Self {
        Self {
            target_db: -26.0,
            max_db: 20.0,
            min_db: -10.0,
            noise_ceiling_db: None,
        }
    }
}

/// What a session's front end does to the model's audio. The default does nothing.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FrontendConfig {
    pub agc: Option<AgcParams>,
    /// Corner of a second-order high-pass (Hz) that removes DC and rumble.
    pub highpass_hz: Option<f64>,
}

impl FrontendConfig {
    fn conditions(&self) -> bool {
        self.agc.is_some() || self.highpass_hz.is_some()
    }
}

/// Measurements of one turn's audio as it arrived, with the gain it left at.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct TurnAudio {
    pub frames: u32,
    pub speech_frames: u32,
    /// Mean level of the speech frames (dBFS).
    pub speech_db: Option<f64>,
    /// Noise floor at the end of the turn (dBFS); `None` on digital silence.
    pub noise_db: Option<f64>,
    pub peak: f32,
    pub samples: u64,
    pub clipped: u64,
    /// Gain at the end of the turn; `None` when the gain control is off.
    pub gain_db: Option<f64>,
}

impl TurnAudio {
    /// The turn's numbers for a final or a log line. No audio, no text.
    pub fn json(&self) -> serde_json::Value {
        let round = |v: f64| (v * 10.0).round() / 10.0;
        let snr = match (self.speech_db, self.noise_db) {
            (Some(s), Some(n)) => Some(round(s - n)),
            _ => None,
        };
        serde_json::json!({
            "speech_ms": self.speech_frames * 20,
            "speech_dbfs": self.speech_db.map(round),
            "noise_dbfs": self.noise_db.map(round),
            "snr_db": snr,
            "peak_dbfs": (self.samples > 0).then(|| round(db(f64::from(self.peak)))),
            "clipped_pct": (self.samples > 0)
                .then(|| (self.clipped as f64 * 1e4 / self.samples as f64).round() / 100.0),
            "gain_db": self.gain_db.map(round),
        })
    }
}

/// Noise floor, speech decision and smoothed speech level, one frame at a time.
#[derive(Clone, Debug, Default)]
struct Level {
    floor_db: Option<f64>,
    speech_db: Option<f64>,
    speech_frames: u64,
}

impl Level {
    /// Takes one frame's level (dBFS) and says whether the frame is speech.
    fn step(&mut self, level: f64) -> bool {
        let floor = match self.floor_db {
            Some(floor) if level >= floor => level.min(floor + FLOOR_RISE_DB_S * FRAME_S),
            _ => level,
        };
        self.floor_db = Some(floor);
        let speech = level > floor + SPEECH_ABOVE_FLOOR_DB && level > SPEECH_MIN_DB;
        if speech {
            self.speech_frames += 1;
            self.speech_db = Some(match self.speech_db {
                None => level,
                Some(s) => s + LEVEL_ALPHA * (level - s),
            });
        }
        speech
    }
}

#[derive(Clone, Debug)]
struct Agc {
    params: AgcParams,
    gain_db: f64,
    /// Linear gain at the end of the last frame.
    applied: f32,
}

impl Agc {
    fn new(params: AgcParams) -> Self {
        Self {
            params,
            gain_db: 0.0,
            applied: 1.0,
        }
    }

    /// Moves the gain one frame towards what the speech level asks for.
    fn step(&mut self, level: &Level) {
        let Some(speech_db) = level.speech_db else {
            return;
        };
        let p = &self.params;
        let mut most = p.max_db;
        if let (Some(ceiling), Some(floor)) = (p.noise_ceiling_db, level.floor_db) {
            most = most.min((ceiling - floor).max(0.0));
        }
        let wanted_db = most.min(p.min_db.max(p.target_db - speech_db));
        let first = level.speech_frames as f64 * FRAME_S <= FIRST_SPEECH_S;
        let up = if first { FIRST_UP_DB_S } else { UP_DB_S } * FRAME_S;
        let down = DOWN_DB_S * FRAME_S;
        self.gain_db += (wanted_db - self.gain_db).clamp(-down, up);
    }

    /// Applies the gain to one frame in place, ramped from the last frame's gain and held under
    /// the limiter's ceiling.
    fn apply(&mut self, frame: &mut [f32], peak: f32) {
        let limit = PEAK_CEILING / peak.max(1e-10);
        let wanted = 10f64.powf(self.gain_db / 20.0) as f32;
        let end = if wanted.is_finite() {
            wanted.min(limit)
        } else {
            1.0
        };
        let start = self.applied.min(limit);
        let step = (end - start) / frame.len() as f32;
        for (i, x) in frame.iter_mut().enumerate() {
            let gain = start + step * (i as f32 + 1.0);
            *x = (*x * gain).clamp(-1.0, 1.0 - 1.0 / 32768.0);
        }
        self.applied = end;
    }
}

/// Second-order Butterworth high-pass, transposed direct form II.
#[derive(Clone, Debug)]
struct Highpass {
    b: [f64; 3],
    a: [f64; 2],
    z: [f64; 2],
}

impl Highpass {
    fn new(corner_hz: f64) -> Self {
        let w = 2.0 * std::f64::consts::PI * corner_hz / f64::from(SAMPLE_RATE);
        let alpha = w.sin() / std::f64::consts::SQRT_2;
        let cos = w.cos();
        let a0 = 1.0 + alpha;
        Self {
            b: [
                (1.0 + cos) / 2.0 / a0,
                -(1.0 + cos) / a0,
                (1.0 + cos) / 2.0 / a0,
            ],
            a: [-2.0 * cos / a0, (1.0 - alpha) / a0],
            z: [0.0; 2],
        }
    }

    fn run(&mut self, frame: &mut [f32]) {
        for x in frame {
            let input = f64::from(*x);
            let out = self.b[0] * input + self.z[0];
            self.z[0] = self.b[1] * input - self.a[0] * out + self.z[1];
            self.z[1] = self.b[2] * input - self.a[1] * out;
            *x = out as f32;
        }
    }
}

/// What one pass over a frame finds.
struct Seen {
    peak: f32,
    clipped: u32,
    /// Mean square; not finite when the frame holds a sample that is not a number.
    power: f64,
}

/// Peak, clipped samples and power of `frame` in one pass. Eight independent lanes, so the loop
/// vectorizes; a frame's 40 squares per lane keep single precision to about a millionth of a dB.
fn scan(frame: &[f32]) -> Seen {
    const LANES: usize = 8;
    let (mut peak, mut power, mut clipped) = ([0f32; LANES], [0f32; LANES], [0u32; LANES]);
    let mut chunks = frame.chunks_exact(LANES);
    for chunk in &mut chunks {
        for lane in 0..LANES {
            let a = chunk[lane].abs();
            peak[lane] = if a > peak[lane] { a } else { peak[lane] };
            power[lane] += chunk[lane] * chunk[lane];
            clipped[lane] += u32::from(a >= CLIP_LEVEL);
        }
    }
    let mut seen = Seen {
        peak: peak.iter().fold(0f32, |m, p| m.max(*p)),
        clipped: clipped.iter().sum(),
        power: power.iter().map(|p| f64::from(*p)).sum(),
    };
    for x in chunks.remainder() {
        let a = x.abs();
        seen.peak = seen.peak.max(a);
        seen.clipped += u32::from(a >= CLIP_LEVEL);
        seen.power += f64::from(x * x);
    }
    seen.power /= frame.len().max(1) as f64;
    seen
}

/// One call's front end. Feed it the call's 16 kHz audio in order.
#[derive(Clone, Debug)]
pub struct AudioFrontend {
    highpass: Option<Highpass>,
    agc: Option<Agc>,
    conditions: bool,
    level: Level,
    /// AGC follows the filtered signal while turn statistics always describe the input.
    filtered_level: Level,
    /// Input not yet a whole frame.
    held: Vec<f32>,
    turn: TurnAudio,
    turn_speech_power: f64,
}

impl AudioFrontend {
    pub fn new(config: &FrontendConfig) -> Self {
        Self {
            highpass: config.highpass_hz.map(Highpass::new),
            agc: config.agc.map(Agc::new),
            conditions: config.conditions(),
            level: Level::default(),
            filtered_level: Level::default(),
            held: Vec::with_capacity(FRAME),
            turn: TurnAudio::default(),
            turn_speech_power: 0.0,
        }
    }

    /// The model's audio for `pcm`: `pcm` itself when no stage is enabled; otherwise every whole
    /// frame that `pcm` completes.
    pub fn push<'a>(&mut self, pcm: &'a [f32]) -> Cow<'a, [f32]> {
        if !self.conditions {
            self.measure(pcm);
            return Cow::Borrowed(pcm);
        }
        let mut out = Vec::with_capacity(self.held.len() + pcm.len());
        out.extend_from_slice(&self.held);
        out.extend_from_slice(pcm);
        let whole = out.len() / FRAME * FRAME;
        self.held.clear();
        self.held.extend_from_slice(&out[whole..]);
        out.truncate(whole);
        for frame in out.chunks_exact_mut(FRAME) {
            self.condition(frame, true);
        }
        Cow::Owned(out)
    }

    /// The rest of the audio pushed so far, as one short frame: call it where a turn ends, so the
    /// turn's audio is complete before its padding. Empty when no stage is enabled.
    pub fn flush(&mut self) -> Vec<f32> {
        let mut tail = Vec::new();
        if self.held.is_empty() {
            return tail;
        }
        if self.conditions {
            tail.extend_from_slice(&self.held);
            self.condition(&mut tail, false);
        } else {
            let seen = scan(&self.held);
            self.tally(&seen, self.held.len());
        }
        self.held.clear();
        tail
    }

    /// What [`flush`](Self::flush) would return now, without ending anything: for a copy of the
    /// turn's audio taken mid-turn (a speculative final), so the copy holds every sample so far.
    pub fn pending(&self) -> Vec<f32> {
        if !self.conditions || self.held.is_empty() {
            return Vec::new();
        }
        self.clone().flush()
    }

    /// The turn's measurements; the next turn starts counting afresh. Noise floor, speech level
    /// and gain carry on.
    pub fn end_turn(&mut self) -> TurnAudio {
        let mut turn = std::mem::take(&mut self.turn);
        if turn.speech_frames > 0 {
            turn.speech_db = Some(db(
                (self.turn_speech_power / f64::from(turn.speech_frames)).sqrt()
            ));
        }
        turn.noise_db = self.level.floor_db.filter(|f| *f > DIGITAL_SILENCE_DB);
        turn.gain_db = self.agc.as_ref().map(|a| a.gain_db);
        self.turn_speech_power = 0.0;
        turn
    }

    /// Measures the whole frames `pcm` completes, copying only a part-frame.
    fn measure(&mut self, mut pcm: &[f32]) {
        if !self.held.is_empty() {
            let take = (FRAME - self.held.len()).min(pcm.len());
            self.held.extend_from_slice(&pcm[..take]);
            pcm = &pcm[take..];
            if self.held.len() < FRAME {
                return;
            }
            let seen = scan(&self.held);
            self.held.clear();
            self.tally(&seen, FRAME);
            self.hear(seen.power);
        }
        let mut frames = pcm.chunks_exact(FRAME);
        for frame in &mut frames {
            let seen = scan(frame);
            self.tally(&seen, FRAME);
            self.hear(seen.power);
        }
        self.held.extend_from_slice(frames.remainder());
    }

    /// Counts a frame's samples, peak and clipping towards the turn.
    fn tally(&mut self, seen: &Seen, samples: usize) {
        if seen.power.is_finite() {
            self.turn.peak = self.turn.peak.max(seen.peak);
        }
        self.turn.samples += samples as u64;
        self.turn.clipped += u64::from(seen.clipped);
    }

    /// Gives a whole frame's power to the level tracker; whether the frame is speech, or `None`
    /// when the power is not a number.
    fn hear(&mut self, power: f64) -> Option<bool> {
        if !power.is_finite() {
            return None;
        }
        self.turn.frames += 1;
        let speech = self.level.step(db(power.sqrt()));
        if speech {
            self.turn.speech_frames += 1;
            self.turn_speech_power += power;
        }
        Some(speech)
    }

    /// Measures one frame and conditions it in place. A `whole` frame moves the level tracker and
    /// the gain; a part-frame takes the gain as it stands.
    fn condition(&mut self, frame: &mut [f32], whole: bool) {
        let mut seen = scan(frame);
        self.tally(&seen, frame.len());
        if !seen.power.is_finite() {
            return;
        }
        let speech = whole && self.hear(seen.power) == Some(true);
        if let Some(highpass) = &mut self.highpass {
            highpass.run(frame);
            if self.agc.is_none() {
                return;
            }
            seen = scan(frame);
        }
        if let Some(agc) = &mut self.agc {
            if self.highpass.is_some() {
                if whole
                    && seen.power.is_finite()
                    && self.filtered_level.step(db(seen.power.sqrt()))
                {
                    agc.step(&self.filtered_level);
                }
            } else if speech {
                agc.step(&self.level);
            }
            agc.apply(frame, seen.peak);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Uniform noise in `[-amp, amp)` from a 32-bit LCG: the same samples in any language.
    struct Noise(u32);

    impl Noise {
        fn frame(&mut self, amp: f32, n: usize) -> Vec<f32> {
            (0..n)
                .map(|_| {
                    self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    ((self.0 >> 16) as f32 / 32768.0 - 1.0) * amp
                })
                .collect()
        }

        /// `(frames, amplitude)` runs, one after the other.
        fn signal(&mut self, plan: &[(usize, f32)]) -> Vec<f32> {
            let mut out = Vec::new();
            for &(frames, amp) in plan {
                for _ in 0..frames {
                    out.extend(self.frame(amp, FRAME));
                }
            }
            out
        }
    }

    fn agc(config: AgcParams) -> AudioFrontend {
        AudioFrontend::new(&FrontendConfig {
            agc: Some(config),
            highpass_hz: None,
        })
    }

    fn gain(front: &AudioFrontend) -> f64 {
        front.agc.as_ref().expect("agc on").gain_db
    }

    fn rms_db(x: &[f32]) -> f64 {
        db((x.iter().map(|v| f64::from(*v) * f64::from(*v)).sum::<f64>() / x.len() as f64).sqrt())
    }

    #[test]
    fn off_is_the_input_bit_for_bit_without_delay() {
        let audio = Noise(1).signal(&[(10, 0.001), (40, 0.05)]);
        let mut front = AudioFrontend::new(&FrontendConfig::default());
        let mut out = Vec::new();
        for piece in audio.chunks(137) {
            let got = front.push(piece);
            assert_eq!(got.len(), piece.len());
            out.extend_from_slice(&got);
        }
        assert!(front.flush().is_empty());
        assert_eq!(out, audio);
        let turn = front.end_turn();
        assert_eq!(turn.samples, audio.len() as u64);
        assert_eq!(turn.gain_db, None);
        assert!(turn.speech_frames >= 35, "{turn:?}");
    }

    #[test]
    fn output_does_not_depend_on_how_the_audio_is_cut() {
        let audio = Noise(2).signal(&[(15, 0.001), (30, 0.01), (20, 0.001), (40, 0.2)]);
        let run = |piece: usize| {
            let mut front = AudioFrontend::new(&FrontendConfig {
                agc: Some(AgcParams::default()),
                highpass_hz: Some(80.0),
            });
            let mut out = Vec::new();
            for chunk in audio[..audio.len() - 100].chunks(piece) {
                out.extend_from_slice(&front.push(chunk));
                assert!(front.held.len() < FRAME);
            }
            out.extend(front.flush());
            (out, front.end_turn())
        };
        let (whole, stats) = run(audio.len());
        assert_eq!(whole.len(), audio.len() - 100);
        for piece in [1, 160, 320, 333, 4096] {
            let (out, s) = run(piece);
            assert_eq!(out, whole, "pieces of {piece}");
            assert_eq!(s, stats);
        }
    }

    #[test]
    fn quiet_speech_is_lifted_to_the_target_and_silence_holds_the_gain() {
        let mut noise = Noise(3);
        let mut front = agc(AgcParams::default());
        front.push(&noise.signal(&[(25, 0.0005)]));
        assert_eq!(gain(&front), 0.0, "noise alone must not move the gain");
        // Uniform noise of amplitude 0.01 is -44.8 dBFS: 18.8 dB under the target.
        front.push(&noise.signal(&[(200, 0.01)]));
        assert!((gain(&front) - 18.8).abs() < 0.3, "{}", gain(&front));
        let lifted = front.push(&noise.signal(&[(50, 0.01)])).into_owned();
        assert!((rms_db(&lifted) + 26.0).abs() < 0.5, "{}", rms_db(&lifted));
        let held = gain(&front);
        front.push(&noise.signal(&[(150, 0.0005)]));
        assert_eq!(gain(&front), held, "silence must hold the gain");
        let turn = front.end_turn();
        assert!((turn.gain_db.unwrap() - held).abs() < 1e-9);
        // The next turn starts from the same gain.
        front.push(&noise.signal(&[(5, 0.01)]));
        assert!((gain(&front) - held).abs() < 0.5);
    }

    #[test]
    fn a_short_first_reply_is_lifted_within_it() {
        let mut noise = Noise(4);
        let mut front = agc(AgcParams::default());
        front.push(&noise.signal(&[(25, 0.0005)]));
        // 300 ms at -44.8 dBFS: the first half second of speech may rise 60 dB/s.
        front.push(&noise.signal(&[(15, 0.01)]));
        assert!(gain(&front) > 15.0, "{}", gain(&front));
    }

    #[test]
    fn silence_during_attack_holds_gain_across_turns() {
        let mut front = agc(AgcParams::default());
        front.push(&Noise(42).signal(&[(10, 0.0001), (10, 0.005)]));
        let before = front.end_turn().gain_db.unwrap();
        assert!((before - 12.0).abs() < 1e-6);
        front.push(&[0.0; 50 * FRAME]);
        assert_eq!(front.end_turn().gain_db, Some(before));
    }

    #[test]
    fn highpass_keeps_input_statistics() {
        let audio: Vec<_> = (0..100 * FRAME)
            .map(|i| {
                let amplitude = if i < 50 * FRAME { 0.001 } else { 0.05 };
                amplitude * (std::f32::consts::TAU * 100.0 * i as f32 / 16000.0).sin()
            })
            .collect();
        let measure = |highpass_hz, agc| {
            let mut front = AudioFrontend::new(&FrontendConfig { highpass_hz, agc });
            front.push(&audio);
            TurnAudio {
                gain_db: None,
                ..front.end_turn()
            }
        };
        let input = measure(None, None);
        assert_eq!(measure(Some(400.0), None), input);
        assert_eq!(measure(Some(400.0), Some(AgcParams::default())), input);
    }

    #[test]
    fn loud_speech_is_cut_and_never_clips() {
        let mut noise = Noise(5);
        let mut front = agc(AgcParams::default());
        let mut out = front
            .push(&noise.signal(&[(25, 0.0005), (100, 1.0)]))
            .into_owned();
        out.extend(front.flush());
        assert!(gain(&front) < -9.0, "{}", gain(&front));
        let late = &out[75 * FRAME..];
        assert!(late.iter().all(|x| x.abs() <= PEAK_CEILING + 1e-6));
        assert!(out.iter().all(|x| (-1.0..1.0).contains(x)));
        assert!(
            front.end_turn().clipped > 0,
            "the input was near full scale"
        );
    }

    #[test]
    fn boost_is_bounded_and_the_noise_ceiling_lowers_it() {
        // Speech at -52.7 dBFS asks for 26.7 dB.
        let mut plain = agc(AgcParams::default());
        plain.push(&Noise(6).signal(&[(50, 0.0001), (200, 0.004)]));
        assert!((gain(&plain) - 20.0).abs() < 1e-6, "most boost is max_db");
        // Noise at -52.7 dBFS under speech at -38.8: 12.8 dB is wanted, and a -48 dBFS ceiling
        // leaves under 4.7 dB of it (less as the floor settles upwards).
        let plan = [(50, 0.004f32), (200, 0.02)];
        let mut capped = agc(AgcParams {
            noise_ceiling_db: Some(-48.0),
            ..AgcParams::default()
        });
        let mut free = agc(AgcParams::default());
        capped.push(&Noise(7).signal(&plan));
        free.push(&Noise(7).signal(&plan));
        assert!(gain(&free) > 11.0, "{}", gain(&free));
        assert!(
            gain(&capped) < 5.0 && gain(&capped) > 1.5,
            "{}",
            gain(&capped)
        );
    }

    #[test]
    fn highpass_removes_an_offset_and_keeps_speech() {
        let mut front = AudioFrontend::new(&FrontendConfig {
            agc: None,
            highpass_hz: Some(80.0),
        });
        let tone = |i: usize| (2.0 * std::f32::consts::PI * 1000.0 * i as f32 / 16000.0).sin();
        let audio: Vec<f32> = (0..16000).map(|i| 0.2 + 0.1 * tone(i)).collect();
        let out = front.push(&audio);
        let late = &out[8000..];
        let mean = late.iter().sum::<f32>() / late.len() as f32;
        assert!(mean.abs() < 1e-3, "{mean}");
        assert!((rms_db(late) - db(0.1 / std::f64::consts::SQRT_2)).abs() < 0.1);
    }

    #[test]
    fn turn_measurements_describe_the_arriving_audio() {
        let mut noise = Noise(8);
        let mut front = agc(AgcParams::default());
        front.push(&noise.signal(&[(100, 0.002), (50, 0.05)]));
        let turn = front.end_turn();
        assert_eq!((turn.frames, turn.speech_frames), (150, 50));
        // Uniform noise of amplitude a has an RMS of a / sqrt(3).
        assert!((turn.speech_db.unwrap() - db(0.05 / 3f64.sqrt())).abs() < 0.2);
        assert!((turn.noise_db.unwrap() - db(0.002 / 3f64.sqrt())).abs() < 1.5);
        let json = turn.json();
        assert_eq!(json["speech_ms"], 1000);
        assert_eq!(json["clipped_pct"], 0.0);
        assert!(json["snr_db"].as_f64().unwrap() > 25.0);
        assert_eq!(front.end_turn().frames, 0);
        assert_eq!(
            AudioFrontend::new(&FrontendConfig::default())
                .end_turn()
                .json()["noise_dbfs"],
            serde_json::Value::Null
        );
    }

    #[test]
    fn a_part_frame_at_a_flush_moves_neither_floor_nor_gain() {
        let mut noise = Noise(12);
        let mut front = agc(AgcParams::default());
        front.push(&noise.signal(&[(50, 0.004), (100, 0.02)]));
        let (floor, speech, before) = (front.level.floor_db, front.level.speech_db, gain(&front));
        // Five near-silent samples would read as a -100 dBFS frame and drag the floor down.
        assert!(front.push(&[1e-5; 5]).is_empty());
        assert_eq!(front.pending().len(), 5);
        assert_eq!(front.held.len(), 5, "pending ends nothing");
        let tail = front.flush();
        assert_eq!(tail.len(), 5);
        let applied = 10f64.powf(before / 20.0) as f32;
        assert!(
            tail.iter().all(|x| (x / 1e-5 - applied).abs() < 1e-3),
            "{tail:?}"
        );
        assert_eq!(
            (front.level.floor_db, front.level.speech_db),
            (floor, speech)
        );
        assert_eq!(gain(&front), before);
        let turn = front.end_turn();
        assert_eq!((turn.frames, turn.samples), (150, 150 * FRAME as u64 + 5));
        assert!(front.flush().is_empty() && front.pending().is_empty());
    }

    #[test]
    fn a_sample_that_is_not_a_number_poisons_nothing() {
        for config in [
            FrontendConfig::default(),
            FrontendConfig {
                agc: Some(AgcParams::default()),
                highpass_hz: Some(80.0),
            },
        ] {
            let mut noise = Noise(13);
            let mut front = AudioFrontend::new(&config);
            front.push(&noise.signal(&[(25, 0.001), (50, 0.02)]));
            let mut bad = noise.signal(&[(1, 0.02)]);
            bad[7] = f32::NAN;
            bad[90] = f32::INFINITY;
            let out = front.push(&bad).into_owned();
            assert_eq!(out.len(), FRAME);
            assert!(out[7].is_nan() && out[8] == bad[8], "passed on untouched");
            let after = front.push(&noise.signal(&[(50, 0.02)])).into_owned();
            assert!(after.iter().all(|x| x.is_finite() && x.abs() < 1.0));
            assert!(front.level.floor_db.unwrap().is_finite());
            assert!(front.level.speech_db.unwrap().is_finite());
            let turn = front.end_turn();
            assert_eq!(turn.frames, 125, "the bad frame is not measured");
            assert!(turn.peak.is_finite() && turn.json()["peak_dbfs"].is_number());
            assert!(turn.gain_db.is_none_or(f64::is_finite));
        }
    }

    #[test]
    fn random_calls_keep_every_invariant() {
        let amps = [0.0f32, 1e-5, 3e-4, 0.003, 0.02, 0.1, 0.5, 1.0];
        let mut pick = Noise(14);
        let mut next = |n: usize| {
            pick.0 = pick.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (pick.0 >> 16) as usize % n
        };
        for seed in 0..40u32 {
            let plan: Vec<(usize, f32)> = (0..2 + next(8))
                .map(|_| (1 + next(60), amps[next(amps.len())]))
                .collect();
            let mut audio = Noise(100 + seed).signal(&plan);
            audio.truncate(audio.len() - next(FRAME));
            let params = AgcParams {
                target_db: -40.0 + next(34) as f64,
                max_db: next(41) as f64,
                min_db: -(next(41) as f64),
                noise_ceiling_db: (next(2) == 0).then(|| -80.0 + next(60) as f64),
            };
            let config = FrontendConfig {
                agc: Some(params),
                highpass_hz: (next(2) == 0).then(|| 20.0 + next(380) as f64),
            };
            let run = |pieces: &[usize]| {
                let mut front = AudioFrontend::new(&config);
                let (mut out, mut at, mut i) = (Vec::new(), 0, 0);
                while at < audio.len() {
                    let end = (at + pieces[i % pieces.len()]).min(audio.len());
                    out.extend_from_slice(&front.push(&audio[at..end]));
                    assert!(front.held.len() < FRAME);
                    let g = gain(&front);
                    assert!(
                        (params.min_db..=params.max_db).contains(&g),
                        "seed {seed}: {g}"
                    );
                    (at, i) = (end, i + 1);
                }
                out.extend(front.flush());
                (out, front.end_turn())
            };
            let (whole, stats) = run(&[audio.len()]);
            assert_eq!(whole.len(), audio.len(), "seed {seed}");
            assert!(whole
                .iter()
                .all(|x| x.is_finite() && (-1.0..1.0).contains(x)));
            assert!(
                whole.iter().all(|x| x.abs() <= PEAK_CEILING + 1e-6),
                "seed {seed}"
            );
            assert_eq!(stats.samples, audio.len() as u64);
            let pieces = [1 + next(700), 1 + next(50), 160, 1 + next(5000)];
            let (cut, cut_stats) = run(&pieces);
            assert_eq!(cut, whole, "seed {seed}, pieces {pieces:?}");
            assert_eq!(cut_stats, stats);
        }
    }

    #[test]
    fn a_bound_of_zero_turns_off_boost_or_cut() {
        let mut quiet = agc(AgcParams {
            max_db: 0.0,
            ..AgcParams::default()
        });
        quiet.push(&Noise(15).signal(&[(25, 0.0005), (100, 0.01)]));
        assert_eq!(gain(&quiet), 0.0);
        let mut loud = agc(AgcParams {
            min_db: 0.0,
            ..AgcParams::default()
        });
        let out = loud
            .push(&Noise(15).signal(&[(25, 0.0005), (100, 1.0)]))
            .into_owned();
        assert_eq!(gain(&loud), 0.0);
        assert!(
            out.iter().all(|x| x.abs() <= 1.0),
            "the limiter still holds the ceiling"
        );
        assert!(out[50 * FRAME..]
            .iter()
            .all(|x| x.abs() <= PEAK_CEILING + 1e-6));
    }

    #[test]
    fn telephone_saturation_counts_as_clipping() {
        // G.711 mu-law tops out at 32124 of 32768.
        let top = 32_124.0 / 32_768.0;
        let mut front = AudioFrontend::new(&FrontendConfig::default());
        let frame: Vec<f32> = (0..FRAME)
            .map(|i| if i % 4 == 0 { top } else { -0.3 })
            .collect();
        front.push(&frame);
        let turn = front.end_turn();
        assert_eq!(turn.clipped, FRAME as u64 / 4);
        assert_eq!(turn.json()["clipped_pct"], 25.0);
        assert!((f64::from(turn.peak) - f64::from(top)).abs() < 1e-7);
    }

    #[test]
    fn scan_matches_a_plain_pass_at_any_length() {
        let audio = Noise(16).signal(&[(2, 0.99)]);
        for n in [0usize, 1, 7, 8, 9, 63, 320, 333] {
            let frame = &audio[..n];
            let seen = scan(frame);
            let peak = frame.iter().fold(0f32, |m, x| m.max(x.abs()));
            let clipped = frame.iter().filter(|x| x.abs() >= CLIP_LEVEL).count() as u32;
            let power = frame.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>() / n.max(1) as f64;
            assert_eq!((seen.peak, seen.clipped), (peak, clipped), "{n}");
            assert!((seen.power - power).abs() <= power * 1e-6, "{n}");
        }
        assert_eq!(LEVEL_ALPHA, 1.0 - (-FRAME_S / LEVEL_TAU_S).exp());
    }

    /// Gains after every 10th frame, and the last frame's samples, from an independent Python
    /// implementation of the same control (float64 state, float32 samples) on `Noise(9)` with the
    /// plan below. Regenerate with `scripts/asr/agc_reference.py --golden`.
    #[test]
    fn matches_the_reference_implementation() {
        let plan = [
            (25, 0.001f32),
            (15, 0.02),
            (20, 0.001),
            (75, 0.03),
            (25, 0.001),
            (50, 0.5),
            (25, 0.001),
        ];
        let audio = Noise(9).signal(&plan);
        let mut front = agc(AgcParams::default());
        let mut gains = Vec::new();
        let mut out = Vec::new();
        for (i, frame) in audio.chunks(FRAME).enumerate() {
            out.extend_from_slice(&front.push(frame));
            if i % 10 == 9 {
                gains.push(gain(&front));
            }
        }
        assert_eq!(gains.len(), GOLDEN_GAINS.len());
        for (i, (got, want)) in gains.iter().zip(GOLDEN_GAINS).enumerate() {
            assert!(
                (got - want).abs() < 0.01,
                "frame {}: {got} vs {want}",
                i * 10 + 9
            );
        }
        let tail = &out[out.len() - GOLDEN_TAIL.len()..];
        for (got, want) in tail.iter().zip(GOLDEN_TAIL) {
            assert!((got - want).abs() < 2e-6, "{got} vs {want}");
        }
    }

    const GOLDEN_GAINS: &[f64] = &[
        0.0, 0.0, 6.0, 12.799209, 12.799209, 12.799209, 11.398095, 10.562977, 10.054505, 9.722378,
        9.55454, 9.460002, 9.45081, 9.39231, 9.39231, 9.39231, 3.39231, -2.60769, -8.60769, -10.0,
        -10.0, -10.0, -10.0,
    ];
    const GOLDEN_TAIL: &[f32] = &[
        -1.885033271e-4,
        3.003623278e-4,
        -2.256384760e-4,
        1.744425390e-4,
        -2.038186722e-5,
        2.590195618e-5,
        1.787466754e-4,
        6.334592035e-5,
    ];

    /// Host cost of one call's audio path per second of 8 kHz telephone audio in 20 ms packets
    /// (release, `--ignored --nocapture`). The VAD packet's step is timed by plowrt's `vad_microbench`.
    #[test]
    #[ignore = "microbench; run with --ignored"]
    fn audio_frontend_microbench() {
        use crate::resample::Resampler;
        let seconds = 120usize;
        let mut noise = Noise(11);
        let mut call = Vec::new();
        for _ in 0..seconds / 4 {
            call.extend(noise.signal(&[(60, 0.002), (140, 0.08)]));
        }
        let us_per_s = |t: std::time::Instant| t.elapsed().as_secs_f64() * 1e6 / seconds as f64;
        let phone: Vec<f32> = call.iter().step_by(2).copied().collect();
        let t = std::time::Instant::now();
        let mut resampler = Resampler::new(8000).unwrap();
        for packet in phone.chunks(160) {
            std::hint::black_box(resampler.push(packet).len());
        }
        println!(
            "AUDIO resample 8k->16k        {:8.1} us per second of audio",
            us_per_s(t)
        );
        for (name, config) in [
            ("measure only (all off)", FrontendConfig::default()),
            (
                "gain control",
                FrontendConfig {
                    agc: Some(AgcParams::default()),
                    highpass_hz: None,
                },
            ),
            (
                "gain control + high-pass",
                FrontendConfig {
                    agc: Some(AgcParams::default()),
                    highpass_hz: Some(80.0),
                },
            ),
        ] {
            let mut best = f64::MAX;
            for _ in 0..5 {
                let mut front = AudioFrontend::new(&config);
                let t = std::time::Instant::now();
                for packet in call.chunks(FRAME) {
                    std::hint::black_box(front.push(packet).len());
                }
                best = best.min(us_per_s(t));
            }
            println!("AUDIO front end, {name:24} {best:8.1} us per second of audio");
        }
    }
}
