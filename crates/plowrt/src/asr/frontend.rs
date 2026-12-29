use std::io::Cursor;
use std::sync::Arc;

use rustfft::{
    num_complex::{Complex32, Complex64},
    Fft, FftPlanner,
};

use crate::exec::packet_runtime::{BoundPacketPipeline, PacketRuntime};
use crate::{Result, RuntimeError};

pub const SAMPLE_RATE: u32 = 16_000;
pub const MEL_BINS: usize = 128;
#[cfg(any(test, all(feature = "metal", target_os = "macos")))]
const FFT: usize = 400;
#[cfg(any(test, all(feature = "metal", target_os = "macos")))]
const HOP: usize = 160;
#[cfg(any(test, all(feature = "metal", target_os = "macos")))]
const BINS: usize = FFT / 2 + 1;
pub const MAX_SAMPLES: usize = 30 * SAMPLE_RATE as usize;

fn invalid(message: impl Into<String>) -> RuntimeError {
    RuntimeError::Rejected(message.into())
}

/// `f32::log10` links `log10f@GLIBC_2.43` when built on glibc >= 2.43, the only symbol that keeps
/// the release binary off glibc 2.34-2.42 hosts (Ubuntu 22.04/24.04, RHEL 9). The f64 route links
/// `log10@GLIBC_2.2.5`; rounded to f32 it is the correctly rounded value 2.43's `log10f` returns,
/// short of a double-rounding tie.
fn log10_f32(x: f32) -> f32 {
    (x as f64).log10() as f32
}

#[derive(Debug, thiserror::Error)]
pub enum AudioError {
    #[error("{0}")]
    Invalid(String),
    #[error("{0}")]
    Unsupported(String),
    #[error("audio exceeds {0} seconds")]
    TooLong(usize),
}

/// Input sample rates accepted (WAV and the WebSocket stream); audio is resampled to 16 kHz.
pub const MIN_INPUT_RATE: u32 = 8_000;
pub const MAX_INPUT_RATE: u32 = 48_000;

pub fn decode_wav(bytes: &[u8]) -> std::result::Result<Vec<f32>, AudioError> {
    decode_wav_within(bytes, MAX_SAMPLES)
}

/// [`decode_wav`] of audio up to `max_samples` (16 kHz) long.
pub fn decode_wav_within(
    bytes: &[u8],
    max_samples: usize,
) -> std::result::Result<Vec<f32>, AudioError> {
    let (samples, rate) = read_wav(bytes, max_samples)?;
    let samples = if rate == SAMPLE_RATE {
        samples
    } else {
        let mut resampler = Resampler::new(rate).map_err(AudioError::Unsupported)?;
        let mut out = resampler.push(&samples);
        out.extend(resampler.finish());
        out
    };
    if samples.is_empty() {
        return Err(AudioError::Invalid("audio is empty".into()));
    }
    // Shorter clips (a recording's tail) are padded with silence to the models' minimum.
    let mut samples = samples;
    samples.resize(samples.len().max(SAMPLE_RATE as usize / 2), 0.0);
    Ok(samples)
}

/// [`decode_wav`] for a piece of a longer recording: any length up to 30 seconds, 16 kHz only
/// (resampling each piece on its own would put seams at the piece boundaries).
pub fn decode_wav_chunk(bytes: &[u8]) -> std::result::Result<Vec<f32>, AudioError> {
    let (samples, rate) = read_wav(bytes, MAX_SAMPLES)?;
    if rate != SAMPLE_RATE {
        return Err(AudioError::Unsupported(
            "appended recording pieces must be 16 kHz WAV; the WebSocket stream resamples".into(),
        ));
    }
    Ok(samples)
}

/// Mono samples (stereo averaged) and their rate, at most `max_samples` at 16 kHz.
/// Uses a fast bulk little-endian slice decoder for standard PCM16 / IEEE-F32 WAVs, falling back
/// to `hound` for 8/24/32-bit int or exotic container layouts.
fn read_wav(bytes: &[u8], max_samples: usize) -> std::result::Result<(Vec<f32>, u32), AudioError> {
    if let Some(fast) = read_wav_fast(bytes, max_samples) {
        return fast;
    }
    let invalid = |message| AudioError::Invalid(message);
    let mut reader = hound::WavReader::new(Cursor::new(bytes))
        .map_err(|e| invalid(format!("invalid WAV: {e}")))?;
    let spec = reader.spec();
    if !(MIN_INPUT_RATE..=MAX_INPUT_RATE).contains(&spec.sample_rate)
        || !(1..=2).contains(&spec.channels)
    {
        return Err(AudioError::Unsupported(
            "ASR requires 8-48 kHz mono/stereo WAV".into(),
        ));
    }
    if reader.duration() as u64 * u64::from(SAMPLE_RATE)
        > max_samples as u64 * u64::from(spec.sample_rate)
    {
        return Err(AudioError::TooLong(max_samples / SAMPLE_RATE as usize));
    }
    let samples: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Float if spec.bits_per_sample == 32 => reader
            .samples::<f32>()
            .collect::<std::result::Result<_, _>>()
            .map_err(|e| invalid(format!("invalid WAV samples: {e}")))?,
        hound::SampleFormat::Int if matches!(spec.bits_per_sample, 8 | 16 | 24 | 32) => {
            let inv_scale = 1.0f32 / 2f32.powi(spec.bits_per_sample as i32 - 1);
            reader
                .samples::<i32>()
                .map(|s| s.map(|v| v as f32 * inv_scale))
                .collect::<std::result::Result<_, _>>()
                .map_err(|e| invalid(format!("invalid WAV samples: {e}")))?
        }
        _ => {
            return Err(AudioError::Unsupported(
                "unsupported WAV sample format".into(),
            ))
        }
    };
    if samples.iter().any(|v| !v.is_finite()) || samples.len() % spec.channels as usize != 0 {
        return Err(invalid("invalid PCM samples".into()));
    }
    if spec.channels == 1 {
        return Ok((samples, spec.sample_rate));
    }
    Ok((
        samples
            .chunks_exact(2)
            .map(|s| s[0] * 0.5 + s[1] * 0.5)
            .collect(),
        spec.sample_rate,
    ))
}

/// Bulk zero-iterator WAV decoder for standard RIFF/WAVE PCM16 and IEEE-F32 mono/stereo files.
/// Returns `None` for non-standard formats so callers fall back to `hound`.
fn read_wav_fast(
    bytes: &[u8],
    max_samples: usize,
) -> Option<std::result::Result<(Vec<f32>, u32), AudioError>> {
    if bytes.len() < 44 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return None;
    }
    let mut off = 12usize;
    let mut fmt_tag = 0u16;
    let mut channels = 0u16;
    let mut sample_rate = 0u32;
    let mut bits_per_sample = 0u16;
    let mut has_fmt = false;
    let mut data_slice: Option<&[u8]> = None;

    while off + 8 <= bytes.len() {
        let id = &bytes[off..off + 4];
        let sz = u32::from_le_bytes(bytes[off + 4..off + 8].try_into().ok()?) as usize;
        let body_start = off + 8;
        let body_end = body_start.checked_add(sz)?;
        if body_end > bytes.len() {
            return None;
        }
        if id == b"fmt " && sz >= 16 {
            fmt_tag = u16::from_le_bytes(bytes[body_start..body_start + 2].try_into().ok()?);
            channels = u16::from_le_bytes(bytes[body_start + 2..body_start + 4].try_into().ok()?);
            sample_rate =
                u32::from_le_bytes(bytes[body_start + 4..body_start + 8].try_into().ok()?);
            bits_per_sample =
                u16::from_le_bytes(bytes[body_start + 14..body_start + 16].try_into().ok()?);
            // WAVE_FORMAT_EXTENSIBLE (0xFFFE): subformat tag sits at bytes 24..26 (e.g. hound IEEE-F32).
            if fmt_tag == 0xFFFE {
                if sz < 40 {
                    return None;
                }
                fmt_tag =
                    u16::from_le_bytes(bytes[body_start + 24..body_start + 26].try_into().ok()?);
            }
            has_fmt = true;
        } else if id == b"data" {
            data_slice = Some(&bytes[body_start..body_end]);
            break;
        }
        off = body_end + (sz & 1);
    }

    if !has_fmt {
        return None;
    }
    let data = data_slice?;
    // Fast path: standard PCM16 (tag 1, 16-bit) or IEEE float32 (tag 3, 32-bit).
    let is_pcm16 = fmt_tag == 1 && bits_per_sample == 16;
    let is_f32 = fmt_tag == 3 && bits_per_sample == 32;
    if !is_pcm16 && !is_f32 {
        return None;
    }
    if !(MIN_INPUT_RATE..=MAX_INPUT_RATE).contains(&sample_rate) || !(1..=2).contains(&channels) {
        return Some(Err(AudioError::Unsupported(
            "ASR requires 8-48 kHz mono/stereo WAV".into(),
        )));
    }
    let bytes_per_sample = usize::from(bits_per_sample / 8);
    let frame_bytes = bytes_per_sample * usize::from(channels);
    if data.len() % frame_bytes != 0 {
        return Some(Err(AudioError::Invalid("invalid PCM samples".into())));
    }
    let num_frames = data.len() / frame_bytes;
    if num_frames as u64 * u64::from(SAMPLE_RATE) > max_samples as u64 * u64::from(sample_rate) {
        return Some(Err(AudioError::TooLong(max_samples / SAMPLE_RATE as usize)));
    }
    let mut out = Vec::with_capacity(num_frames);
    if is_pcm16 {
        const INV_I16: f32 = 1.0 / 32768.0;
        if channels == 1 {
            out.extend(
                data.chunks_exact(2)
                    .map(|c| f32::from(i16::from_le_bytes([c[0], c[1]])) * INV_I16),
            );
        } else {
            const HALF_INV_I16: f32 = 0.5 / 32768.0;
            out.extend(data.chunks_exact(4).map(|c| {
                let l = f32::from(i16::from_le_bytes([c[0], c[1]]));
                let r = f32::from(i16::from_le_bytes([c[2], c[3]]));
                (l + r) * HALF_INV_I16
            }));
        }
        return Some(Ok((out, sample_rate)));
    }
    // IEEE F32
    if channels == 1 {
        for c in data.chunks_exact(4) {
            let v = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            if !v.is_finite() {
                return Some(Err(AudioError::Invalid("invalid PCM samples".into())));
            }
            out.push(v);
        }
    } else {
        for c in data.chunks_exact(8) {
            let l = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            let r = f32::from_le_bytes([c[4], c[5], c[6], c[7]]);
            if !l.is_finite() || !r.is_finite() {
                return Some(Err(AudioError::Invalid("invalid PCM samples".into())));
            }
            out.push(l * 0.5 + r * 0.5);
        }
    }
    Some(Ok((out, sample_rate)))
}

/// Windowed-sinc resampling to 16 kHz, fed in pieces. Polyphase over the exact rational ratio
/// `L/M`: output `n` sits at input position `n M / L` and sums the `2K` inputs around it, so an
/// output depends only on its inputs and is the same whatever the piece boundaries. Inputs before
/// the start and after [`finish`](Self::finish) are zeros. 16 kHz input passes through untouched.
pub struct Resampler {
    up: u64,
    down: u64,
    half: usize,
    /// `[phase][tap]`, taps for input offsets `-half+1 ..= half`.
    taps: Vec<f32>,
    /// Inputs from absolute index `base` on.
    input: Vec<f32>,
    base: u64,
    received: u64,
    produced: u64,
}

impl Resampler {
    /// Zero crossings each side at the narrower of the two Nyquist bands.
    const ZEROS: f64 = 16.0;
    /// Cutoff as a share of that Nyquist band (the transition band below it).
    const ROLLOFF: f64 = 0.94;

    pub fn new(rate: u32) -> std::result::Result<Self, String> {
        Self::to(rate, SAMPLE_RATE)
    }

    /// From `rate` to `out`, for a path whose target is not [`SAMPLE_RATE`]: speech output is
    /// resampled from the model's rate to the reply's.
    pub fn to(rate: u32, out: u32) -> std::result::Result<Self, String> {
        for r in [rate, out] {
            if !(MIN_INPUT_RATE..=MAX_INPUT_RATE).contains(&r) {
                return Err(format!(
                    "sample rate {r} is outside {MIN_INPUT_RATE}..={MAX_INPUT_RATE} Hz"
                ));
            }
        }
        let gcd = |mut a: u64, mut b: u64| {
            while b != 0 {
                (a, b) = (b, a % b);
            }
            a
        };
        let g = gcd(u64::from(rate), u64::from(out));
        let (up, down) = (u64::from(out) / g, u64::from(rate) / g);
        if up == down {
            return Ok(Self {
                up,
                down,
                half: 0,
                taps: Vec::new(),
                input: Vec::new(),
                base: 0,
                received: 0,
                produced: 0,
            });
        }
        // Cutoff in cycles per input sample (Nyquist = 0.5), below both rates' Nyquist.
        let cutoff = 0.5 * (up as f64 / down as f64).min(1.0) * Self::ROLLOFF;
        let half = (Self::ZEROS / (2.0 * cutoff)).ceil() as usize;
        let mut taps = Vec::with_capacity(up as usize * 2 * half);
        for phase in 0..up {
            let frac = phase as f64 / up as f64;
            let row: Vec<f64> = (0..2 * half)
                .map(|i| {
                    let t = (i as f64 - half as f64 + 1.0) - frac;
                    let x = 2.0 * cutoff * t;
                    let sinc = if x == 0.0 {
                        1.0
                    } else {
                        (std::f64::consts::PI * x).sin() / (std::f64::consts::PI * x)
                    };
                    let u = t / half as f64;
                    let window = if u.abs() >= 1.0 {
                        0.0
                    } else {
                        0.42 + 0.5 * (std::f64::consts::PI * u).cos()
                            + 0.08 * (2.0 * std::f64::consts::PI * u).cos()
                    };
                    sinc * window
                })
                .collect();
            // Unit DC gain on every phase.
            let sum: f64 = row.iter().sum();
            taps.extend(row.iter().map(|v| (v / sum) as f32));
        }
        Ok(Self {
            up,
            down,
            half,
            taps,
            input: Vec::new(),
            base: 0,
            received: 0,
            produced: 0,
        })
    }

    /// Outputs `samples` completes: every one whose right context has arrived.
    pub fn push(&mut self, samples: &[f32]) -> Vec<f32> {
        if self.half == 0 {
            return samples.to_vec();
        }
        self.input.extend_from_slice(samples);
        self.received += samples.len() as u64;
        self.drain(false)
    }

    /// The remaining outputs, the input end padded with zeros.
    pub fn finish(&mut self) -> Vec<f32> {
        if self.half == 0 {
            return Vec::new();
        }
        self.drain(true)
    }

    fn drain(&mut self, flush: bool) -> Vec<f32> {
        // Outputs n with n M / L < received; without flush, also all `half` right taps present.
        let total = (self.received * self.up).div_ceil(self.down);
        let mut out = Vec::with_capacity(total.saturating_sub(self.produced) as usize);
        let width = 2 * self.half;
        // (center input index, tap phase) of output `n`.
        let at = |n: u64| {
            let pos = n * self.down;
            (pos / self.up, (pos % self.up) as usize)
        };
        while self.produced < total {
            // LANES outputs whose windows all lie inside the buffered input run together: each
            // keeps its own accumulator and adds its taps in order, so every sum is the one the
            // single-output loop forms, while the LANES dependency chains overlap.
            const LANES: usize = 8;
            let last = self.produced + LANES as u64 - 1;
            if last < total {
                let (c0, cl) = (at(self.produced).0, at(last).0);
                let ready = flush || cl + (self.half as u64) < self.received;
                if ready
                    && c0 + 1 >= self.half as u64 + self.base
                    && cl + 1 + self.half as u64 <= self.received
                {
                    let mut acc = [0f32; LANES];
                    let lanes: [(&[f32], &[f32]); LANES] = std::array::from_fn(|j| {
                        let (center, phase) = at(self.produced + j as u64);
                        let start = (center + 1 - self.half as u64 - self.base) as usize;
                        (
                            &self.taps[phase * width..][..width],
                            &self.input[start..][..width],
                        )
                    });
                    for i in 0..width {
                        for (a, (taps, x)) in acc.iter_mut().zip(&lanes) {
                            // SAFETY: both slices were cut to exactly `width` elements above.
                            *a += unsafe { taps.get_unchecked(i) * x.get_unchecked(i) };
                        }
                    }
                    out.extend_from_slice(&acc);
                    self.produced += LANES as u64;
                    continue;
                }
            }
            let (center, phase) = at(self.produced);
            if !flush && center + self.half as u64 >= self.received {
                break;
            }
            let taps = &self.taps[phase * width..(phase + 1) * width];
            let first = center as i64 - self.half as i64 + 1;
            let mut acc = 0f32;
            for (i, &w) in taps.iter().enumerate() {
                let index = first + i as i64;
                if index >= self.base as i64 && (index as u64) < self.received {
                    acc += w * self.input[(index as u64 - self.base) as usize];
                }
            }
            out.push(acc);
            self.produced += 1;
        }
        // Keep the inputs the next output can still reach.
        let next = (self.produced * self.down / self.up).saturating_sub(self.half as u64);
        if next > self.base {
            let drop = ((next - self.base) as usize).min(self.input.len());
            self.input.drain(..drop);
            self.base += drop as u64;
        }
        out
    }
}

pub struct MelFeatures {
    pub values: Vec<f32>,
    pub frames: usize,
}

#[derive(Clone, Copy)]
pub struct LogMelConfig {
    pub sample_rate: usize,
    pub fft: usize,
    pub window: usize,
    pub hop: usize,
    pub bins: usize,
    pub preemphasis: f32,
    pub center_window: bool,
    pub periodic_hann: bool,
    pub normalize_per_feature: bool,
    pub mask_invalid_frames: bool,
    pub log_guard: f32,
    pub shaping: LogMelShaping,
}

/// Framing and log-compression variants beyond the defaults (zero-padded centred frames,
/// `samples / hop + 1` of them, `ln(energy + guard)`).
#[derive(Clone, Copy, Debug)]
pub struct LogMelShaping {
    /// Explicit symmetric padding and complete FFT windows; `None` keeps legacy framing.
    pub frame_padding: Option<usize>,
    /// Use `sqrt(power + guard)` before the filterbank instead of power.
    pub magnitude_guard: Option<f32>,
    pub pad_reflect: bool,
    pub drop_last_frame: bool,
    pub log10: bool,
    /// `log(max(energy, guard))` instead of `log(energy + guard)`.
    pub log_floor: bool,
    /// When positive, clamp every value to at least `max - dynamic_range` over the utterance.
    pub dynamic_range: f32,
    pub scale: f32,
    pub shift: f32,
}

impl Default for LogMelShaping {
    fn default() -> Self {
        Self {
            frame_padding: None,
            magnitude_guard: None,
            pad_reflect: false,
            drop_last_frame: false,
            log10: false,
            log_floor: false,
            dynamic_range: 0.0,
            scale: 1.0,
            shift: 0.0,
        }
    }
}

pub struct LogMelFeatures {
    pub values: Vec<f32>,
    pub frames: usize,
    pub bins: usize,
}

/// Reusable half-size (`N/2`) packed real-to-complex FFT plan built on `rustfft` (`f64` precision).
/// Cuts STFT length in half for any even FFT size (400, 512, 1024, ...) while keeping `~1e-7`
/// float32 power-spectrum accuracy (zero FP8 greedy WER drift).
pub struct RealFftPlan {
    n: usize,
    half_fft: Arc<dyn Fft<f64>>,
    twiddles: Vec<Complex64>,
}

impl RealFftPlan {
    pub fn new(n: usize) -> Option<Self> {
        if n < 4 || n % 2 != 0 {
            return None;
        }
        let half = n / 2;
        let half_fft = FftPlanner::<f64>::new().plan_fft_forward(half);
        let twiddles = (0..half)
            .map(|k| {
                let angle = -2.0 * std::f64::consts::PI * (k as f64) / (n as f64);
                Complex64::new(angle.cos(), angle.sin())
            })
            .collect();
        Some(Self {
            n,
            half_fft,
            twiddles,
        })
    }

    pub fn scratch_len(&self) -> usize {
        self.half_fft.get_inplace_scratch_len()
    }

    /// Compute positive-frequency power spectrum (`|X[k]|^2` for `k = 0..=N/2`) from real input
    /// packed as `half_buf[k] = Complex(x[2k], x[2k+1])` (length `N/2`), in-place.
    #[inline]
    pub fn process_power(
        &self,
        half_buf: &mut [Complex64],
        scratch: &mut [Complex64],
        power: &mut [f32],
    ) {
        let m = self.n / 2;
        self.half_fft.process_with_scratch(half_buf, scratch);
        let z0 = half_buf[0];
        let x0 = z0.re + z0.im;
        let xm = z0.re - z0.im;
        power[0] = (x0 * x0) as f32;
        power[m] = (xm * xm) as f32;
        // Pair k and (m - k) symmetrically so we touch each complex bin once.
        let mid = m / 2;
        for k in 1..mid {
            let mk = m - k;
            let zk = half_buf[k];
            let zmk = half_buf[mk];
            let er = 0.5 * (zk.re + zmk.re);
            let ei = 0.5 * (zk.im - zmk.im);
            let or = 0.5 * (zk.im + zmk.im);
            let oi = 0.5 * (zmk.re - zk.re);
            let tw = self.twiddles[k];
            let tr = tw.re * or - tw.im * oi;
            let ti = tw.re * oi + tw.im * or;
            let xk_r = er + tr;
            let xk_i = ei + ti;
            let xmk_r = er - tr;
            let xmk_i = -ei + ti;
            power[k] = (xk_r * xk_r + xk_i * xk_i) as f32;
            power[mk] = (xmk_r * xmk_r + xmk_i * xmk_i) as f32;
        }
        if m % 2 == 0 {
            let z = half_buf[mid];
            // For k = m/2: tw = -i, even = z.re, odd = z.im -> X[m/2] = z.re - i*z.im.
            power[mid] = (z.re * z.re + z.im * z.im) as f32;
        } else {
            let k = mid;
            if k > 0 {
                let mk = m - k;
                let zk = half_buf[k];
                let zmk = half_buf[mk];
                let er = 0.5 * (zk.re + zmk.re);
                let ei = 0.5 * (zk.im - zmk.im);
                let or = 0.5 * (zk.im + zmk.im);
                let oi = 0.5 * (zmk.re - zk.re);
                let tw = self.twiddles[k];
                let tr = tw.re * or - tw.im * oi;
                let ti = tw.re * oi + tw.im * or;
                let xk_r = er + tr;
                let xk_i = ei + ti;
                let xmk_r = er - tr;
                let xmk_i = -ei + ti;
                power[k] = (xk_r * xk_r + xk_i * xk_i) as f32;
                power[mk] = (xmk_r * xmk_r + xmk_i * xmk_i) as f32;
            }
        }
    }
}

/// 4-way unrolled dot product for sparse mel filterbank rows (enables AVX2 FMA pipelining).
#[inline]
fn dot_f32_unrolled(a: &[f32], b: &[f32]) -> f32 {
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let ac = a.chunks_exact(4);
    let bc = b.chunks_exact(4);
    let ar = ac.remainder();
    let br = bc.remainder();
    for (x, y) in ac.zip(bc) {
        s0 += x[0] * y[0];
        s1 += x[1] * y[1];
        s2 += x[2] * y[2];
        s3 += x[3] * y[3];
    }
    if !ar.is_empty() {
        s0 += ar[0] * br[0];
    }
    if ar.len() >= 2 {
        s1 += ar[1] * br[1];
    }
    if ar.len() >= 3 {
        s2 += ar[2] * br[2];
    }
    (s0 + s1) + (s2 + s3)
}

pub struct LogMelFrontend {
    config: LogMelConfig,
    fft: Arc<dyn Fft<f32>>,
    rfft: Option<RealFftPlan>,
    window: Vec<f32>,
    filters: Vec<f32>,
    filter_ranges: Vec<std::ops::Range<usize>>,
}

pub struct PacketLogMelFrontend {
    inner: LogMelFrontend,
    sample_rate: usize,
    min_samples: usize,
    max_samples: usize,
}

impl PacketLogMelFrontend {
    pub fn bind(pipeline: &BoundPacketPipeline, runtime: &dyn PacketRuntime) -> Result<Self> {
        let tensor = pipeline.tensor("audio.frontend.filterbank")?;
        let mut bytes = vec![0; tensor.bytes];
        runtime.read_tensor(tensor, &mut bytes)?;
        let window = if pipeline.optional_parameter("audio.frontend.kind") == Some(2) {
            let tensor = pipeline.tensor("audio.frontend.window_values")?;
            let mut bytes = vec![0; tensor.bytes];
            runtime.read_tensor(tensor, &mut bytes)?;
            Some(bytes)
        } else {
            None
        };
        Self::from_parts(
            |name| pipeline.optional_parameter(name),
            &bytes,
            window.as_deref(),
        )
    }

    /// From packet parameters and the raw FP32 filterbank bytes.
    pub fn from_parameters(
        parameter: impl Fn(&str) -> Option<u64>,
        filterbank: &[u8],
    ) -> Result<Self> {
        Self::from_parts(parameter, filterbank, None)
    }

    fn from_parts(
        parameter: impl Fn(&str) -> Option<u64>,
        filterbank: &[u8],
        window: Option<&[u8]>,
    ) -> Result<Self> {
        let required = |name: &str| {
            parameter(name).ok_or_else(|| invalid(format!("packet parameter {name:?} is missing")))
        };
        let kind = required("audio.frontend.kind")?;
        if !matches!(kind, 1 | 2) {
            return Err(invalid("packet audio frontend kind is unsupported"));
        }
        if kind == 2 && window.is_none() {
            return Err(invalid("packet explicit frontend window is missing"));
        }
        let usize_param = |name| {
            usize::try_from(required(name)?)
                .map_err(|_| invalid(format!("packet parameter {name:?} overflows")))
        };
        let bool_param = |name| match required(name)? {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err(invalid(format!("packet parameter {name:?} is not boolean"))),
        };
        let f32_param = |name| {
            let bits = u32::try_from(required(name)?)
                .map_err(|_| invalid(format!("packet parameter {name:?} is not f32")))?;
            let value = f32::from_bits(bits);
            value
                .is_finite()
                .then_some(value)
                .ok_or_else(|| invalid(format!("packet parameter {name:?} is not finite")))
        };
        let config = LogMelConfig {
            sample_rate: usize_param("audio.sample_rate")?,
            fft: usize_param("audio.frontend.fft")?,
            window: usize_param("audio.frontend.window")?,
            hop: usize_param("audio.frontend.hop")?,
            bins: usize_param("audio.frontend.bins")?,
            preemphasis: f32_param("audio.frontend.preemphasis_f32")?,
            center_window: bool_param("audio.frontend.center_window")?,
            periodic_hann: bool_param("audio.frontend.periodic_hann")?,
            normalize_per_feature: bool_param("audio.frontend.normalize_per_feature")?,
            mask_invalid_frames: bool_param("audio.frontend.mask_invalid_frames")?,
            log_guard: f32_param("audio.frontend.log_guard_f32")?,
            shaping: {
                let flag = |name| {
                    if kind == 2 {
                        bool_param(name)
                    } else {
                        Ok(parameter(name).unwrap_or(0) == 1)
                    }
                };
                let float = |name, default: f32| {
                    if kind == 2 {
                        f32_param(name)
                    } else {
                        parameter(name).map_or(Ok(default), |_| f32_param(name))
                    }
                };
                LogMelShaping {
                    frame_padding: (kind == 2)
                        .then(|| usize_param("audio.frontend.pad_samples"))
                        .transpose()?,
                    magnitude_guard: (kind == 2)
                        .then(|| f32_param("audio.frontend.magnitude_guard_f32"))
                        .transpose()?,
                    pad_reflect: flag("audio.frontend.pad_reflect")?,
                    drop_last_frame: flag("audio.frontend.drop_last_frame")?,
                    log10: flag("audio.frontend.log10")?,
                    log_floor: flag("audio.frontend.log_floor")?,
                    dynamic_range: float("audio.frontend.dynamic_range_f32", 0.0)?,
                    scale: float("audio.frontend.scale_f32", 1.0)?,
                    shift: float("audio.frontend.shift_f32", 0.0)?,
                }
            },
        };
        if !filterbank.len().is_multiple_of(std::mem::size_of::<f32>()) {
            return Err(invalid("packet log-mel filterbank is not FP32"));
        }
        let filters = filterbank
            .chunks_exact(4)
            .map(|chunk| f32::from_le_bytes(chunk.try_into().unwrap()))
            .collect();
        let min_samples = usize_param("audio.min_samples")?;
        let max_samples = usize_param("audio.max_samples")?;
        if min_samples == 0 || min_samples > max_samples {
            return Err(invalid("packet audio sample limits are invalid"));
        }
        let window = window
            .map(|bytes| {
                if !bytes.len().is_multiple_of(4) {
                    return Err(invalid("packet log-mel window is not FP32"));
                }
                Ok(bytes
                    .chunks_exact(4)
                    .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
                    .collect())
            })
            .transpose()?;
        Ok(Self {
            inner: LogMelFrontend::new_with_window(config, filters, window)?,
            sample_rate: config.sample_rate,
            min_samples,
            max_samples,
        })
    }

    pub fn sample_rate(&self) -> usize {
        self.sample_rate
    }

    pub fn hop(&self) -> usize {
        self.inner.config.hop
    }

    /// Microseconds of audio per feature frame (the packet's hop).
    pub fn frame_us(&self) -> u32 {
        (self.inner.config.hop as u64 * 1_000_000 / self.sample_rate as u64) as u32
    }

    /// Frames past a frame its analysis window reaches (centred, `fft / 2` samples), plus two of
    /// slack: earlier frames no longer change as audio arrives.
    pub fn reach_frames(&self) -> usize {
        let config = self.inner.config;
        let reach = config
            .shaping
            .frame_padding
            .map_or(config.fft / 2, |pad| config.fft - pad);
        reach.div_ceil(config.hop) + 2
    }

    pub fn extract(&self, samples: &[f32]) -> Result<LogMelFeatures> {
        if samples.len() < self.min_samples || samples.len() > self.max_samples {
            return Err(invalid(format!(
                "audio has {} samples; packet accepts {}..={}",
                samples.len(),
                self.min_samples,
                self.max_samples
            )));
        }
        self.inner.extract(samples, true)
    }

    pub fn max_samples(&self) -> usize {
        self.max_samples
    }

    /// Whether this frontend supports incremental partial extraction (no per-utterance
    /// normalization or whole-utterance dynamic-range clamping).
    pub fn supports_streaming_partial(&self) -> bool {
        const MARGIN: usize = 2;
        let config = self.inner.config;
        let window_offset = if config.center_window {
            (config.fft - config.window) / 2
        } else {
            0
        };
        let pad = config.shaping.frame_padding.unwrap_or(config.fft / 2);
        !config.normalize_per_feature
            && config.shaping.dynamic_range <= 0.0
            && pad <= MARGIN * config.hop + window_offset
    }

    /// Mel frames `from_frame..` of a growing recording and how many leading frames (counted from
    /// 0) are final: their analysis window has arrived, so later audio cannot change them (no
    /// per-utterance normalization). Frames are computed from a slice starting `MARGIN` frames
    /// earlier, whose edge (padding, pre-emphasis) only the dropped frames see.
    pub fn extract_partial(
        &self,
        samples: &[f32],
        from_frame: usize,
    ) -> Result<(LogMelFeatures, usize)> {
        self.extract_partial_at(samples, 0, from_frame)
    }

    /// Like [`Self::extract_partial`], when `samples` starts at global sample index
    /// `sample_offset` (a multiple of `hop`) so unbounded streaming turns can drop consumed audio
    /// and stay in O(1) memory past `audio.max_samples`.
    pub fn extract_partial_at(
        &self,
        samples: &[f32],
        sample_offset: usize,
        from_frame: usize,
    ) -> Result<(LogMelFeatures, usize)> {
        const MARGIN: usize = 2;
        let config = self.inner.config;
        let window_offset = if config.center_window {
            (config.fft - config.window) / 2
        } else {
            0
        };
        let reach = window_offset + config.window;
        let pad = config.shaping.frame_padding.unwrap_or(config.fft / 2);
        if config.normalize_per_feature
            || pad > MARGIN * config.hop + window_offset
            || sample_offset % config.hop != 0
        {
            return Err(invalid("audio cannot be streamed through this frontend"));
        }
        let total_samples = sample_offset
            .checked_add(samples.len())
            .ok_or_else(|| invalid("stream sample count overflows"))?;
        let complete = (total_samples + pad)
            .checked_sub(reach)
            .map_or(0, |span| span / config.hop + 1);
        let skip = from_frame.saturating_sub(MARGIN);
        let skip_samples = skip
            .checked_mul(config.hop)
            .ok_or_else(|| invalid("stream frame index overflows"))?;
        let rel_start = skip_samples
            .checked_sub(sample_offset)
            .ok_or_else(|| invalid("requested stream frame was already compacted"))?;
        let tail = samples
            .get(rel_start..)
            .filter(|t| !t.is_empty())
            .ok_or_else(|| invalid("no audio past the requested frame"))?;
        let mut features = self.inner.extract(tail, true)?;
        let drop = from_frame - skip;
        features
            .values
            .drain(..(drop * features.bins).min(features.values.len()));
        features.frames = features.frames.saturating_sub(drop);
        Ok((features, complete))
    }
}

impl LogMelFrontend {
    pub fn new(config: LogMelConfig, filters: Vec<f32>) -> Result<Self> {
        Self::new_with_window(config, filters, None)
    }

    fn new_with_window(
        config: LogMelConfig,
        filters: Vec<f32>,
        window: Option<Vec<f32>>,
    ) -> Result<Self> {
        if config.sample_rate == 0
            || config.fft < 2
            || config.window < 2
            || config.window > config.fft
            || config.hop == 0
            || config.bins == 0
            || !config.preemphasis.is_finite()
            || !config.log_guard.is_finite()
            || config.log_guard <= 0.0
            || config
                .shaping
                .frame_padding
                .is_some_and(|pad| pad > config.fft)
            || config
                .shaping
                .magnitude_guard
                .is_some_and(|eps| !eps.is_finite() || eps < 0.0)
        {
            return Err(invalid("invalid log-mel configuration"));
        }
        let spectrum_bins = config.fft / 2 + 1;
        if filters.len() != config.bins * spectrum_bins
            || filters
                .iter()
                .any(|value| !value.is_finite() || *value < 0.0)
        {
            return Err(invalid("invalid log-mel filterbank"));
        }
        let denominator = if config.periodic_hann {
            config.window
        } else {
            config.window - 1
        } as f64;
        let window = match window {
            Some(window)
                if window.len() == config.window && window.iter().all(|v| v.is_finite()) =>
            {
                window
            }
            Some(_) => return Err(invalid("invalid log-mel window")),
            None => (0..config.window)
                .map(|index| {
                    (0.5 * (1.0 - (2.0 * std::f64::consts::PI * index as f64 / denominator).cos()))
                        as f32
                })
                .collect(),
        };
        let filter_ranges = filters
            .chunks_exact(spectrum_bins)
            .map(|filter| {
                let start = filter.iter().position(|&value| value != 0.0).unwrap_or(0) & !3;
                let end = filter
                    .iter()
                    .rposition(|&value| value != 0.0)
                    .map_or(0, |index| index + 1);
                start..end
            })
            .collect();
        Ok(Self {
            config,
            fft: FftPlanner::new().plan_fft_forward(config.fft),
            rfft: RealFftPlan::new(config.fft),
            window,
            filters,
            filter_ranges,
        })
    }

    pub fn extract(&self, samples: &[f32], normalize: bool) -> Result<LogMelFeatures> {
        if samples.is_empty() || samples.iter().any(|value| !value.is_finite()) {
            return Err(invalid("audio must contain finite PCM"));
        }
        let config = self.config;
        let shaping = config.shaping;
        let center_pad = shaping.frame_padding.unwrap_or(config.fft / 2);
        let frames = if shaping.frame_padding.is_some() {
            if shaping.pad_reflect && samples.len() <= center_pad {
                return Err(invalid("audio is shorter than its reflection padding"));
            }
            center_pad
                .checked_mul(2)
                .and_then(|pad| samples.len().checked_add(pad))
                .and_then(|n| n.checked_sub(config.fft))
                .map(|n| n / config.hop + 1)
                .and_then(|n| n.checked_sub(usize::from(shaping.drop_last_frame)))
                .filter(|&n| n > 0)
                .ok_or_else(|| invalid("audio has no complete FFT window"))?
        } else {
            samples.len() / config.hop + usize::from(!shaping.drop_last_frame)
        };
        let window_offset = if config.center_window {
            (config.fft - config.window) / 2
        } else {
            0
        };
        let valid_frames = if shaping.frame_padding.is_some() {
            samples
                .len()
                .checked_add(center_pad)
                .and_then(|n| n.checked_sub(window_offset + config.window))
                .map_or(0, |n| n / config.hop + 1)
                .min(frames)
        } else {
            (samples.len() / config.hop).min(frames)
        };
        let spectrum_bins = config.fft / 2 + 1;
        let mut preemphasized = samples.to_vec();
        if config.preemphasis != 0.0 {
            for index in (1..preemphasized.len()).rev() {
                preemphasized[index] -= config.preemphasis * preemphasized[index - 1];
            }
        }
        let mut values = vec![0.0; frames * config.bins];
        let half_n = config.fft / 2;
        let rfft_scratch_len = self.rfft.as_ref().map_or(0, RealFftPlan::scratch_len);
        let fft_scratch_len = if self.rfft.is_some() {
            0
        } else {
            self.fft.get_inplace_scratch_len()
        };
        let buffers = || {
            (
                vec![Complex64::default(); if self.rfft.is_some() { half_n } else { 0 }],
                vec![Complex64::default(); rfft_scratch_len],
                vec![Complex32::default(); if self.rfft.is_some() { 0 } else { config.fft }],
                vec![Complex32::default(); fft_scratch_len],
                vec![0.0f32; spectrum_bins],
                vec![0.0f32; config.fft],
            )
        };
        let n_samples = preemphasized.len();
        let frame_values =
            |(rfft_buf, rfft_scratch, spectrum, scratch, power, real_frame): &mut (
                Vec<Complex64>,
                Vec<Complex64>,
                Vec<Complex32>,
                Vec<Complex32>,
                Vec<f32>,
                Vec<f32>,
            ),
             frame: usize,
             out: &mut [f32]| {
                let base_padded = frame * config.hop + window_offset;
                let interior = base_padded >= center_pad
                    && (base_padded - center_pad) + config.window <= n_samples;
                if let Some(ref rfft) = self.rfft {
                    real_frame[..window_offset].fill(0.0);
                    real_frame[window_offset + config.window..].fill(0.0);
                    if interior {
                        let start = base_padded - center_pad;
                        let src = &preemphasized[start..start + config.window];
                        let dst = &mut real_frame[window_offset..window_offset + config.window];
                        for ((d, &s), &w) in dst.iter_mut().zip(src).zip(&self.window) {
                            *d = s * w;
                        }
                    } else {
                        for index in 0..config.window {
                            let padded_index = base_padded + index;
                            let sample = if shaping.pad_reflect {
                                let n = n_samples as isize;
                                let mut i = padded_index as isize - center_pad as isize;
                                if i < 0 {
                                    i = -i;
                                }
                                if i >= n {
                                    i = 2 * n - 2 - i;
                                }
                                preemphasized.get(i as usize).copied().unwrap_or(0.0)
                            } else {
                                padded_index
                                    .checked_sub(center_pad)
                                    .and_then(|idx| preemphasized.get(idx))
                                    .copied()
                                    .unwrap_or(0.0)
                            };
                            real_frame[window_offset + index] = sample * self.window[index];
                        }
                    }
                    for (z, pair) in rfft_buf.iter_mut().zip(real_frame.chunks_exact(2)) {
                        *z = Complex64::new(f64::from(pair[0]), f64::from(pair[1]));
                    }
                    rfft.process_power(rfft_buf, rfft_scratch, power);
                    if let Some(guard) = shaping.magnitude_guard {
                        for p in power.iter_mut() {
                            *p = (*p + guard).sqrt();
                        }
                    }
                } else {
                    spectrum.fill(Complex32::default());
                    for index in 0..config.window {
                        let padded_index = base_padded + index;
                        let sample = if shaping.pad_reflect {
                            let n = n_samples as isize;
                            let mut i = padded_index as isize - center_pad as isize;
                            if i < 0 {
                                i = -i;
                            }
                            if i >= n {
                                i = 2 * n - 2 - i;
                            }
                            preemphasized.get(i as usize).copied().unwrap_or(0.0)
                        } else {
                            padded_index
                                .checked_sub(center_pad)
                                .and_then(|idx| preemphasized.get(idx))
                                .copied()
                                .unwrap_or(0.0)
                        };
                        spectrum[window_offset + index].re = sample * self.window[index];
                    }
                    self.fft.process_with_scratch(spectrum, scratch);
                    if let Some(guard) = shaping.magnitude_guard {
                        for (power, value) in power.iter_mut().zip(spectrum.iter()) {
                            *power = (value.norm_sqr() + guard).sqrt();
                        }
                    } else {
                        for (power, value) in power.iter_mut().zip(spectrum.iter()) {
                            *power = value.norm_sqr();
                        }
                    }
                }
                for (bin, out) in out.iter_mut().enumerate() {
                    let range = self.filter_ranges[bin].clone();
                    let energy = dot_f32_unrolled(
                        &self.filters
                            [bin * spectrum_bins + range.start..bin * spectrum_bins + range.end],
                        &power[range],
                    );
                    let energy = if shaping.log_floor {
                        energy.max(config.log_guard)
                    } else {
                        energy + config.log_guard
                    };
                    *out = if shaping.log10 {
                        log10_f32(energy)
                    } else {
                        energy.ln()
                    };
                }
            };
        // Spread long offline recordings over rayon; keep short streaming chunks inline to avoid
        // nested work-stealing overhead when callers already parallelize across streams.
        #[cfg(feature = "hf-tokenizer")]
        {
            if frames >= 256 {
                use rayon::prelude::*;
                const FRAMES_PER_TASK: usize = 64;
                values
                    .par_chunks_mut(config.bins * FRAMES_PER_TASK)
                    .enumerate()
                    .for_each_init(buffers, |b, (task, out)| {
                        for (i, out) in out.chunks_exact_mut(config.bins).enumerate() {
                            frame_values(b, task * FRAMES_PER_TASK + i, out);
                        }
                    });
            } else {
                let mut b = buffers();
                for (frame, out) in values.chunks_exact_mut(config.bins).enumerate() {
                    frame_values(&mut b, frame, out);
                }
            }
        }
        #[cfg(not(feature = "hf-tokenizer"))]
        {
            let mut b = buffers();
            for (frame, out) in values.chunks_exact_mut(config.bins).enumerate() {
                frame_values(&mut b, frame, out);
            }
        }
        if shaping.dynamic_range > 0.0 {
            let maximum = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            for value in &mut values {
                *value = value.max(maximum - shaping.dynamic_range);
            }
        }
        if shaping.scale != 1.0 || shaping.shift != 0.0 {
            for value in &mut values {
                *value = (*value + shaping.shift) * shaping.scale;
            }
        }
        if config.mask_invalid_frames {
            values[valid_frames * config.bins..].fill(0.0);
        }
        if normalize && config.normalize_per_feature && valid_frames > 0 {
            // Row-major L1-streaming passes over `[valid_frames, bins]` (avoids stride-512B cache thrash).
            let bins = config.bins;
            let mut mean = vec![0.0f64; bins];
            for row in values[..valid_frames * bins].chunks_exact(bins) {
                for (m, &v) in mean.iter_mut().zip(row) {
                    *m += f64::from(v);
                }
            }
            let inv_n = 1.0 / valid_frames as f64;
            for m in &mut mean {
                *m *= inv_n;
            }
            let mut inv_std = vec![1.0 / 1e-5f64; bins];
            if valid_frames > 1 {
                let mut var = vec![0.0f64; bins];
                for row in values[..valid_frames * bins].chunks_exact(bins) {
                    for ((va, &v), &m) in var.iter_mut().zip(row).zip(&mean) {
                        let d = f64::from(v) - m;
                        *va += d * d;
                    }
                }
                let inv_nm1 = 1.0 / (valid_frames - 1) as f64;
                for (istd, &va) in inv_std.iter_mut().zip(&var) {
                    *istd = 1.0 / ((va * inv_nm1).sqrt() + 1e-5);
                }
            }
            for row in values[..valid_frames * bins].chunks_exact_mut(bins) {
                for ((v, &m), &istd) in row.iter_mut().zip(&mean).zip(&inv_std) {
                    *v = ((f64::from(*v) - m) * istd) as f32;
                }
            }
        }
        if values.iter().any(|value| !value.is_finite()) {
            return Err(invalid("PCM amplitude exceeds log-mel range"));
        }
        Ok(LogMelFeatures {
            values,
            frames,
            bins: config.bins,
        })
    }
}

/// Qwen3-ASR's Whisper log-mel, hand-written: the Metal reference path and the oracle the
/// packet-driven [`LogMelFrontend`] is tested against. Serving uses the packet's frontend.
#[cfg(any(test, all(feature = "metal", target_os = "macos")))]
pub struct QwenFrontend {
    rfft: RealFftPlan,
    window: [f32; FFT],
    filters: Vec<f32>,
    filter_ranges: [std::ops::Range<usize>; MEL_BINS],
}

#[cfg(any(test, all(feature = "metal", target_os = "macos")))]
impl Default for QwenFrontend {
    fn default() -> Self {
        let hz_to_mel = |hz: f64| {
            if hz < 1000.0 {
                hz * 3.0 / 200.0
            } else {
                15.0 + (hz / 1000.0).ln() * 27.0 / 6.4f64.ln()
            }
        };
        let mel_to_hz = |mel: f64| {
            if mel < 15.0 {
                mel * 200.0 / 3.0
            } else {
                1000.0 * ((mel - 15.0) * 6.4f64.ln() / 27.0).exp()
            }
        };
        let points: Vec<_> = (0..MEL_BINS + 2)
            .map(|i| mel_to_hz(hz_to_mel(8000.0) * i as f64 / (MEL_BINS + 1) as f64))
            .collect();
        let mut filters = vec![0.0; MEL_BINS * BINS];
        for m in 0..MEL_BINS {
            for k in 0..BINS {
                let hz = k as f64 * SAMPLE_RATE as f64 / FFT as f64;
                let rise = (hz - points[m]) / (points[m + 1] - points[m]);
                let fall = (points[m + 2] - hz) / (points[m + 2] - points[m + 1]);
                filters[m * BINS + k] =
                    (rise.min(fall).max(0.0) * 2.0 / (points[m + 2] - points[m])) as f32;
            }
        }
        let filter_ranges = std::array::from_fn(|m| {
            let row = &filters[m * BINS..(m + 1) * BINS];
            let start = row.iter().position(|&v| v != 0.0).unwrap_or(0) & !3;
            let end = row.iter().rposition(|&v| v != 0.0).map_or(0, |k| k + 1);
            start..end
        });
        Self {
            rfft: RealFftPlan::new(FFT).expect("Whisper FFT size is even"),
            window: std::array::from_fn(|i| {
                (0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / FFT as f64).cos()) as f32
            }),
            filters,
            filter_ranges,
        }
    }
}

#[cfg(any(test, all(feature = "metal", target_os = "macos")))]
impl QwenFrontend {
    pub fn extract(&self, samples: &[f32]) -> Result<MelFeatures> {
        if samples.len() < SAMPLE_RATE as usize / 2
            || samples.len() > MAX_SAMPLES
            || samples.iter().any(|v| !v.is_finite())
        {
            return Err(invalid(
                "audio must be finite PCM between 0.5 and 30 seconds",
            ));
        }
        let frames = samples.len() / HOP;
        let mut values = vec![0.0; MEL_BINS * frames];
        let mut half_buf = vec![Complex64::default(); FFT / 2];
        let mut scratch = vec![Complex64::default(); self.rfft.scratch_len()];
        let mut real_frame = [0.0f32; FFT];
        let mut power = [0.0; BINS];
        let mut maximum = f32::NEG_INFINITY;
        for frame in 0..frames {
            for (i, slot) in real_frame.iter_mut().enumerate() {
                let pos = frame as isize * HOP as isize + i as isize - (FFT / 2) as isize;
                let pos = if pos < 0 {
                    -pos
                } else if pos >= samples.len() as isize {
                    2 * samples.len() as isize - 2 - pos
                } else {
                    pos
                } as usize;
                *slot = samples[pos] * self.window[i];
            }
            for (z, pair) in half_buf.iter_mut().zip(real_frame.chunks_exact(2)) {
                *z = Complex64::new(f64::from(pair[0]), f64::from(pair[1]));
            }
            self.rfft
                .process_power(&mut half_buf, &mut scratch, &mut power);
            let finite_power = power.iter().all(|v| v.is_finite());
            for m in 0..MEL_BINS {
                // Preserve 0 * non-finite behavior outside the normal PCM range.
                let range = if finite_power {
                    self.filter_ranges[m].clone()
                } else {
                    0..BINS
                };
                let energy = dot_f32_unrolled(
                    &self.filters[m * BINS + range.start..m * BINS + range.end],
                    &power[range],
                );
                let value = log10_f32(energy.max(1e-10));
                values[m * frames + frame] = value;
                maximum = maximum.max(value);
            }
        }
        for value in &mut values {
            *value = (value.max(maximum - 8.0) + 4.0) / 4.0;
        }
        if values.iter().any(|v| !v.is_finite()) {
            return Err(invalid("PCM amplitude exceeds frontend range"));
        }
        Ok(MelFeatures { values, frames })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn explicit_frontend_parameters() -> std::collections::BTreeMap<&'static str, u64> {
        std::collections::BTreeMap::from([
            ("audio.frontend.kind", 2),
            ("audio.sample_rate", 24_000),
            ("audio.frontend.fft", 8),
            ("audio.frontend.window", 8),
            ("audio.frontend.hop", 2),
            ("audio.frontend.bins", 2),
            ("audio.frontend.preemphasis_f32", 0),
            ("audio.frontend.center_window", 0),
            ("audio.frontend.periodic_hann", 1),
            ("audio.frontend.normalize_per_feature", 0),
            ("audio.frontend.mask_invalid_frames", 0),
            ("audio.frontend.log_guard_f32", 0.125f32.to_bits().into()),
            ("audio.frontend.pad_reflect", 1),
            ("audio.frontend.drop_last_frame", 0),
            ("audio.frontend.log10", 0),
            ("audio.frontend.log_floor", 1),
            ("audio.frontend.dynamic_range_f32", 0),
            ("audio.frontend.scale_f32", 1f32.to_bits().into()),
            ("audio.frontend.shift_f32", 0),
            ("audio.frontend.pad_samples", 3),
            (
                "audio.frontend.magnitude_guard_f32",
                0.25f32.to_bits().into(),
            ),
            ("audio.min_samples", 4),
            ("audio.max_samples", 100),
        ])
    }

    #[test]
    fn explicit_frontend_matches_scalar_dft_and_partial_frames() {
        let params = explicit_frontend_parameters();
        let filters = [0f32, 0.5, 1., 0., 0., 1., 0., 0., 0., 0.25];
        let window = [0.25f32, 0.5, 0.75, 1., 0.75, 0.5, 0.25, 0.];
        let frontend = PacketLogMelFrontend::from_parts(
            |name| params.get(name).copied(),
            bytemuck::cast_slice(&filters),
            Some(bytemuck::cast_slice(&window)),
        )
        .unwrap();
        let samples: Vec<f32> = (0..81).map(|i| ((i * 17 % 23) as f32 - 11.) / 8.).collect();
        let got = frontend.extract(&samples).unwrap();
        assert_eq!(got.frames, 40);
        for frame in 0..got.frames {
            let spectrum: Vec<f64> = (0..5)
                .map(|k| {
                    let mut real = 0.;
                    let mut imag = 0.;
                    for (j, &w) in window.iter().enumerate() {
                        let mut i = (frame * 2 + j) as isize - 3;
                        if i < 0 {
                            i = -i;
                        }
                        if i >= samples.len() as isize {
                            i = 2 * samples.len() as isize - 2 - i;
                        }
                        let x = f64::from(samples[i as usize] * w);
                        let phase = -2. * std::f64::consts::PI * (j * k) as f64 / 8.;
                        real += x * phase.cos();
                        imag += x * phase.sin();
                    }
                    (real * real + imag * imag + 0.25).sqrt()
                })
                .collect();
            for bin in 0..2 {
                let expected = spectrum
                    .iter()
                    .zip(&filters[bin * 5..bin * 5 + 5])
                    .map(|(v, &w)| v * f64::from(w))
                    .sum::<f64>()
                    .max(0.125)
                    .ln();
                assert!((f64::from(got.values[frame * 2 + bin]) - expected).abs() < 2e-6);
            }
        }
        assert_eq!(frontend.reach_frames(), 5);
        for from in [0, 1, 2, 10, 38] {
            let (partial, complete) = frontend.extract_partial(&samples, from).unwrap();
            assert_eq!(complete, 39);
            assert_eq!(partial.values, got.values[from * 2..]);
            assert_eq!(partial.frames, got.frames - from);
        }
        // Compacted streaming tail (`sample_offset > 0`) matches full extraction bit-for-bit,
        // including audio beyond `audio.max_samples` (unbounded streaming turns).
        let (compacted, comp_complete) =
            frontend.extract_partial_at(&samples[16..], 16, 10).unwrap();
        assert_eq!(comp_complete, 39);
        assert_eq!(compacted.values, got.values[10 * 2..]);
        let long_samples: Vec<f32> = (0..160).map(|i| ((i as f32) * 0.13).sin()).collect();
        let (long_full, long_c1) = frontend.extract_partial(&long_samples, 50).unwrap();
        let (long_comp, long_c2) = frontend
            .extract_partial_at(&long_samples[96..], 96, 50)
            .unwrap();
        assert_eq!(long_c1, long_c2);
        assert_eq!(long_full.values, long_comp.values);
        let short = frontend.extract(&samples[..21]).unwrap();
        let (_, complete) = frontend.extract_partial(&samples[..21], 0).unwrap();
        assert_eq!(short.frames, 10);
        assert_eq!(complete, 9);
        assert_eq!(&short.values[..complete * 2], &got.values[..complete * 2]);
        assert!(frontend.extract(&samples[..3]).is_err());
        assert!(frontend.inner.extract(&samples[..3], true).is_err());
        assert!(frontend.inner.extract(&[f32::NAN; 8], true).is_err());

        let zero_window = [0f32; 8];
        let zero = PacketLogMelFrontend::from_parts(
            |name| params.get(name).copied(),
            bytemuck::cast_slice(&filters),
            Some(bytemuck::cast_slice(&zero_window)),
        )
        .unwrap()
        .extract(&samples)
        .unwrap();
        for row in zero.values.chunks_exact(2) {
            assert_eq!(row, &[0.75f32.ln(), 0.625f32.ln()]);
        }
    }

    #[test]
    fn explicit_frontend_refuses_missing_or_invalid_contract() {
        let params = explicit_frontend_parameters();
        let filters = [1f32; 10];
        let window = [1f32; 8];
        let parse = |p: &std::collections::BTreeMap<&str, u64>, w: Option<&[u8]>| {
            PacketLogMelFrontend::from_parts(
                |name| p.get(name).copied(),
                bytemuck::cast_slice(&filters),
                w,
            )
        };
        let bytes = Some(bytemuck::cast_slice(&window));
        assert!(parse(&params, bytes).is_ok());
        assert!(parse(&params, None).is_err());
        assert!(parse(&params, Some(&[0; 3])).is_err());
        assert!(parse(&params, Some(bytemuck::cast_slice(&window[..7]))).is_err());
        assert!(parse(&params, Some(bytemuck::cast_slice(&[f32::NAN; 8]))).is_err());
        for name in params.keys() {
            let mut p = params.clone();
            p.remove(name);
            assert!(parse(&p, bytes).is_err(), "missing {name}");
        }
        for (name, value) in [
            ("audio.frontend.kind", 3),
            ("audio.frontend.pad_samples", 9),
            ("audio.frontend.pad_reflect", 2),
            (
                "audio.frontend.magnitude_guard_f32",
                u64::from((-1f32).to_bits()),
            ),
            (
                "audio.frontend.magnitude_guard_f32",
                u64::from(f32::NAN.to_bits()),
            ),
            (
                "audio.frontend.scale_f32",
                u64::from(f32::INFINITY.to_bits()),
            ),
        ] {
            let mut p = params.clone();
            p.insert(name, value);
            assert!(parse(&p, bytes).is_err(), "invalid {name}");
        }
        let mut legacy = params.clone();
        legacy.insert("audio.frontend.kind", 1);
        legacy.remove("audio.frontend.pad_samples");
        legacy.remove("audio.frontend.magnitude_guard_f32");
        legacy.remove("audio.frontend.pad_reflect");
        assert!(parse(&legacy, None).is_ok());
    }

    fn resample(rate: u32, input: &[f32]) -> Vec<f32> {
        let mut r = Resampler::new(rate).unwrap();
        let mut out = r.push(input);
        out.extend(r.finish());
        out
    }

    #[test]
    fn resampler_keeps_dc_tone_and_length() {
        for rate in [8_000, 22_050, 24_000, 32_000, 44_100, 48_000] {
            let out = resample(rate, &vec![0.5; rate as usize]);
            assert_eq!(out.len(), 16_000, "{rate}");
            assert!(
                out[2_000..14_000].iter().all(|v| (v - 0.5).abs() < 1e-4),
                "{rate}: DC"
            );
            let tone: Vec<f32> = (0..rate)
                .map(|i| {
                    (2.0 * std::f64::consts::PI * 1_000.0 * i as f64 / rate as f64).sin() as f32
                })
                .collect();
            let out = resample(rate, &tone);
            let rms = (out[2_000..14_000].iter().map(|v| v * v).sum::<f32>() / 12_000.0).sqrt();
            assert!(
                (rms - std::f32::consts::FRAC_1_SQRT_2).abs() < 5e-3,
                "{rate}: 1 kHz rms {rms}"
            );
            let expected: Vec<f32> = (0..16_000)
                .map(|n| (2.0 * std::f64::consts::PI * 1_000.0 * n as f64 / 16_000.0).sin() as f32)
                .collect();
            let err = out[2_000..14_000]
                .iter()
                .zip(&expected[2_000..14_000])
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            assert!(err < 5e-3, "{rate}: phase-aligned error {err}");
        }
    }

    #[test]
    fn resampler_pieces_match_one_buffer() {
        let input: Vec<f32> = (0..30_011u32)
            .map(|i| ((i * 7919) % 2001) as f32 / 1000.0 - 1.0)
            .collect();
        for rate in [8_000, 22_050, 44_100, 48_000] {
            let whole = resample(rate, &input);
            let mut r = Resampler::new(rate).unwrap();
            let mut pieces = Vec::new();
            let mut at = 0;
            for size in [1usize, 317, 4_000, 29, 16_000].iter().cycle() {
                if at >= input.len() {
                    break;
                }
                let end = (at + size).min(input.len());
                pieces.extend(r.push(&input[at..end]));
                at = end;
            }
            pieces.extend(r.finish());
            assert_eq!(pieces, whole, "{rate}");
        }
        assert_eq!(resample(16_000, &input), input);
        assert!(Resampler::new(7_999).is_err() && Resampler::new(48_001).is_err());
    }

    /// The resampler's sums as first written: every tap bounds-checked, over the whole input.
    fn resample_per_tap(rate: u32, input: &[f32]) -> Vec<f32> {
        let r = Resampler::new(rate).unwrap();
        let total = (input.len() as u64 * r.up).div_ceil(r.down);
        (0..total)
            .map(|n| {
                let pos = n * r.down;
                let (center, phase) = (pos / r.up, (pos % r.up) as usize);
                let taps = &r.taps[phase * 2 * r.half..(phase + 1) * 2 * r.half];
                let first = center as i64 - r.half as i64 + 1;
                let mut acc = 0f32;
                for (i, &w) in taps.iter().enumerate() {
                    let index = first + i as i64;
                    if index >= 0 && (index as usize) < input.len() {
                        acc += w * input[index as usize];
                    }
                }
                acc
            })
            .collect()
    }

    #[test]
    fn resampler_matches_the_per_tap_reference() {
        let input: Vec<f32> = (0..50_021u32)
            .map(|i| ((i * 7919) % 2003) as f32 / 1001.0 - 1.0)
            .collect();
        for rate in [8_000, 11_025, 22_050, 24_000, 44_100, 48_000] {
            let (got, want) = (resample(rate, &input), resample_per_tap(rate, &input));
            assert!(
                got.len() == want.len()
                    && got
                        .iter()
                        .zip(&want)
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                "{rate}"
            );
        }
    }

    /// Host cost of the ASR request frontend (release, `--ignored --nocapture`).
    #[test]
    #[ignore = "microbench; run with --ignored"]
    fn frontend_microbench() {
        let seconds = 5;
        for rate in [24_000u32, 44_100, 48_000] {
            let input: Vec<f32> = (0..rate * seconds)
                .map(|i| ((i * 7919) % 2003) as f32 / 1001.0 - 1.0)
                .collect();
            let t = std::time::Instant::now();
            for _ in 0..10 {
                std::hint::black_box(resample(rate, &input));
            }
            let fast = t.elapsed().as_secs_f64() * 1e3 / 10.0;
            let t = std::time::Instant::now();
            for _ in 0..10 {
                std::hint::black_box(resample_per_tap(rate, &input));
            }
            let per_tap = t.elapsed().as_secs_f64() * 1e3 / 10.0;
            println!("FRONTEND resample {rate}->16k {seconds}s: {fast:.3} ms (per-tap bounds checks {per_tap:.3})");
        }
        let samples: Vec<f32> = (0..SAMPLE_RATE * seconds)
            .map(|i| ((i * 17 % 101) as i32 - 50) as f32 / 500.0)
            .collect();
        let qwen = QwenFrontend::default();
        let t = std::time::Instant::now();
        for _ in 0..10 {
            std::hint::black_box(qwen.extract(&samples).unwrap());
        }
        println!(
            "FRONTEND qwen log-mel {seconds}s: {:.3} ms",
            t.elapsed().as_secs_f64() * 1e3 / 10.0
        );
    }

    #[test]
    fn sparse_filters_match_dense_projection() {
        let sparse = QwenFrontend::default();
        let mut dense = QwenFrontend::default();
        dense.filter_ranges = std::array::from_fn(|_| 0..BINS);
        for n in [8000, 8001, 15999, MAX_SAMPLES] {
            for amplitude in [0.0, 1.0, 1000.0, f32::MAX] {
                let samples: Vec<_> = (0..n)
                    .map(|i| ((i * 17 % 101) as i32 - 50) as f32 / 50.0 * amplitude)
                    .collect();
                match (sparse.extract(&samples), dense.extract(&samples)) {
                    (Ok(a), Ok(b)) => {
                        assert_eq!(a.frames, b.frames);
                        assert_eq!(a.values, b.values, "samples={n} amplitude={amplitude}");
                    }
                    (Err(_), Err(_)) => {}
                    _ => panic!("sparse/dense result mismatch"),
                }
            }
        }
    }

    /// The configurable frontend with Whisper shaping reproduces the Whisper feature extractor.
    #[test]
    fn configurable_log_mel_matches_whisper_shaping() {
        let reference = QwenFrontend::default();
        let config = LogMelConfig {
            sample_rate: 16_000,
            fft: FFT,
            window: FFT,
            hop: HOP,
            bins: MEL_BINS,
            preemphasis: 0.0,
            center_window: false,
            periodic_hann: true,
            normalize_per_feature: false,
            mask_invalid_frames: false,
            log_guard: 1e-10,
            shaping: LogMelShaping {
                pad_reflect: true,
                drop_last_frame: true,
                log10: true,
                log_floor: true,
                dynamic_range: 8.0,
                scale: 0.25,
                shift: 4.0,
                ..Default::default()
            },
        };
        let generic = LogMelFrontend::new(config, reference.filters.clone()).unwrap();
        let samples: Vec<f32> = (0..16_000 * 3 + 123)
            .map(|i| ((i as f32 * 0.013).sin() * 0.3 + (i as f32 * 0.0007).cos() * 0.1))
            .collect();
        let want = reference.extract(&samples).unwrap();
        let got = generic.extract(&samples, false).unwrap();
        assert_eq!(got.frames, want.frames);
        let mut worst = 0f32;
        for frame in 0..want.frames {
            for bin in 0..MEL_BINS {
                worst = worst.max(
                    (got.values[frame * MEL_BINS + bin] - want.values[bin * want.frames + frame])
                        .abs(),
                );
            }
        }
        assert!(worst <= 1e-6, "max abs diff {worst}");
    }

    #[test]
    fn configurable_log_mel_masks_centered_tail() {
        let config = LogMelConfig {
            sample_rate: 16_000,
            fft: 8,
            window: 6,
            hop: 4,
            bins: 2,
            preemphasis: 0.97,
            center_window: true,
            periodic_hann: false,
            normalize_per_feature: true,
            mask_invalid_frames: true,
            log_guard: 0.25,
            shaping: LogMelShaping::default(),
        };
        let frontend = LogMelFrontend::new(config, vec![1.0; 10]).unwrap();
        let raw = frontend.extract(&[0.0; 8], false).unwrap();
        assert_eq!(raw.frames, 3);
        assert_eq!(raw.bins, 2);
        assert_eq!(&raw.values[..4], &[0.25f32.ln(); 4]);
        assert_eq!(&raw.values[4..], &[0.0; 2]);
        let normalized = frontend.extract(&[0.0; 8], true).unwrap();
        assert_eq!(normalized.values, vec![0.0; 6]);
    }

    #[test]
    fn silence_and_invalid_samples() {
        let frontend = QwenFrontend::default();
        let features = frontend.extract(&vec![0.0; 8000]).unwrap();
        assert_eq!(features.frames, 50);
        assert!(features.values.iter().all(|&v| v == -1.5));
        assert!(frontend.extract(&[0.0; 100]).is_err());
        assert!(frontend.extract(&vec![f32::NAN; 8000]).is_err());
    }

    #[test]
    fn matches_transformers_frontend_boundaries() {
        let fixtures: serde_json::Value =
            serde_json::from_str(include_str!("../../tests/fixtures/qwen-asr-mel.json")).unwrap();
        let frontend = QwenFrontend::default();
        for case in fixtures["cases"].as_array().unwrap() {
            let n = case["samples"].as_u64().unwrap() as usize;
            let samples: Vec<_> = (0..n)
                .map(|i| ((i * 17 % 101) as i32 - 50) as f32 / 50.0)
                .collect();
            let mel = frontend.extract(&samples).unwrap();
            assert_eq!(mel.frames, case["frames"].as_u64().unwrap() as usize);
            for point in case["points"].as_array().unwrap() {
                let bin = point[0].as_u64().unwrap() as usize;
                let frame = point[1].as_u64().unwrap() as usize;
                let expected = point[2].as_f64().unwrap() as f32;
                let actual = mel.values[bin * mel.frames + frame];
                assert!(
                    (expected - actual).abs() < 2e-5,
                    "samples={n} bin={bin} frame={frame}: {actual} vs {expected}"
                );
            }
        }
    }

    #[test]
    fn wav_downmix_and_truncation() {
        let mut bytes = Cursor::new(Vec::new());
        {
            let mut writer = hound::WavWriter::new(
                &mut bytes,
                hound::WavSpec {
                    channels: 2,
                    sample_rate: SAMPLE_RATE,
                    bits_per_sample: 16,
                    sample_format: hound::SampleFormat::Int,
                },
            )
            .unwrap();
            for _ in 0..8000 {
                writer.write_sample(8192i16).unwrap();
                writer.write_sample(-8192i16).unwrap();
            }
            writer.finalize().unwrap();
        }
        assert_eq!(decode_wav(bytes.get_ref()).unwrap(), vec![0.0; 8000]);
        bytes.get_mut().truncate(50);
        assert!(decode_wav(bytes.get_ref()).is_err());
    }

    #[test]
    fn real_fft_plan_matches_complex_fft() {
        for n in [10usize, 14, 16, 400, 512, 1024] {
            let plan = RealFftPlan::new(n).expect("even n");
            let mut planner = FftPlanner::<f64>::new();
            let full = planner.plan_fft_forward(n);
            let input: Vec<f32> = (0..n)
                .map(|i| ((i as f32 * 0.137).sin() * 0.7 - (i as f32 * 0.041).cos() * 0.3))
                .collect();
            let mut full_buf: Vec<Complex64> = input
                .iter()
                .map(|&x| Complex64::new(f64::from(x), 0.0))
                .collect();
            let mut full_scratch = vec![Complex64::ZERO; full.get_inplace_scratch_len()];
            full.process_with_scratch(&mut full_buf, &mut full_scratch);
            let mut half_buf: Vec<Complex64> = input
                .chunks_exact(2)
                .map(|p| Complex64::new(f64::from(p[0]), f64::from(p[1])))
                .collect();
            let mut rfft_scratch = vec![Complex64::ZERO; plan.scratch_len()];
            let mut power = vec![0.0f32; n / 2 + 1];
            plan.process_power(&mut half_buf, &mut rfft_scratch, &mut power);
            for k in 0..=n / 2 {
                let want = full_buf[k].norm_sqr();
                let diff = (f64::from(power[k]) - want).abs();
                assert!(
                    diff <= f64::from(f32::EPSILON) * want.max(1.0),
                    "n={n} bin={k}: {} vs {want}",
                    power[k]
                );
            }
        }
    }

    #[test]
    fn read_wav_fast_matches_hound_pcm16_and_f32() {
        for (channels, is_f32) in [(1u16, false), (2, false), (1, true), (2, true)] {
            let mut bytes = Cursor::new(Vec::new());
            {
                let mut writer = hound::WavWriter::new(
                    &mut bytes,
                    hound::WavSpec {
                        channels,
                        sample_rate: SAMPLE_RATE,
                        bits_per_sample: if is_f32 { 32 } else { 16 },
                        sample_format: if is_f32 {
                            hound::SampleFormat::Float
                        } else {
                            hound::SampleFormat::Int
                        },
                    },
                )
                .unwrap();
                for i in 0..1024usize {
                    for ch in 0..channels {
                        let s =
                            ((i as f32 * 0.07 + ch as f32 * 0.9).sin() * 0.5).clamp(-0.99, 0.99);
                        if is_f32 {
                            writer.write_sample(s).unwrap();
                        } else {
                            writer.write_sample((s * 32767.0) as i16).unwrap();
                        }
                    }
                }
                writer.finalize().unwrap();
            }
            let buf = bytes.into_inner();
            let (fast, rate) = read_wav_fast(&buf, 16_000 * 60)
                .expect("fast path should match standard wav")
                .expect("valid wav");
            assert_eq!(rate, SAMPLE_RATE);
            assert_eq!(fast.len(), 1024);
            let mut reader = hound::WavReader::new(Cursor::new(&buf)).unwrap();
            let raw: Vec<f32> = if is_f32 {
                reader.samples::<f32>().map(|s| s.unwrap()).collect()
            } else {
                reader
                    .samples::<i32>()
                    .map(|s| s.unwrap() as f32 / 32768.0)
                    .collect()
            };
            let want: Vec<f32> = if channels == 1 {
                raw
            } else {
                raw.chunks_exact(2)
                    .map(|c| c[0] * 0.5 + c[1] * 0.5)
                    .collect()
            };
            assert_eq!(fast.len(), want.len());
            for (a, b) in fast.iter().zip(&want) {
                assert!((a - b).abs() <= 1e-6, "{a} vs {b}");
            }
        }
    }

    #[test]
    fn log_mel_rfft_matches_full_complex_fft_nemotron_config() {
        let bins = 128;
        let fft = 512;
        let spec_bins = fft / 2 + 1;
        let mut filters = vec![0.0f32; bins * spec_bins];
        for m in 0..bins {
            let c = 1 + (m * (spec_bins - 2)) / bins;
            filters[m * spec_bins + c] = 0.5;
            if c > 0 {
                filters[m * spec_bins + c - 1] = 0.25;
            }
            if c + 1 < spec_bins {
                filters[m * spec_bins + c + 1] = 0.25;
            }
        }
        let config = LogMelConfig {
            sample_rate: 16_000,
            fft,
            window: 400,
            hop: 160,
            bins,
            preemphasis: 0.97,
            center_window: true,
            periodic_hann: false,
            normalize_per_feature: true,
            mask_invalid_frames: true,
            log_guard: 2.0f32.powi(-24),
            shaping: LogMelShaping::default(),
        };
        let mut with_rfft = LogMelFrontend::new(config, filters.clone()).unwrap();
        let mut no_rfft = LogMelFrontend::new(config, filters).unwrap();
        no_rfft.rfft = None;
        let samples: Vec<f32> = (0..16_000 * 4 + 321)
            .map(|i| {
                let t = i as f32 / 16_000.0;
                (t * 440.0 * 6.28318).sin() * 0.2 + (t * 1730.0 * 6.28318).cos() * 0.05
            })
            .collect();
        let a = with_rfft.extract(&samples, true).unwrap();
        let b = no_rfft.extract(&samples, true).unwrap();
        assert_eq!(a.frames, b.frames);
        let mut worst = 0.0f32;
        let mut worst_idx = 0usize;
        for (idx, (&va, &vb)) in a.values.iter().zip(&b.values).enumerate() {
            let d = (va - vb).abs();
            if d > worst {
                worst = d;
                worst_idx = idx;
            }
        }
        eprintln!(
            "nemotron rfft vs complex fft: frames={} max_abs_diff={worst} at frame={} bin={} ({} vs {})",
            a.frames,
            worst_idx / bins,
            worst_idx % bins,
            a.values[worst_idx],
            b.values[worst_idx]
        );
        assert!(worst < 1e-3, "max abs diff {worst}");
        // Also compare on all 73 LibriSpeech speech WAVs if present on disk.
        let mut max_all = 0.0f32;
        let mut worst_clip = String::new();
        for i in 0..73 {
            let p = format!("/tmp/plow-nemotron/audio/ls{i:02}.wav");
            if let Ok(bytes) = std::fs::read(&p) {
                let (fast, rate) = read_wav_fast(&bytes, MAX_SAMPLES).unwrap().unwrap();
                let mut reader = hound::WavReader::new(Cursor::new(&bytes)).unwrap();
                let hound_s: Vec<f32> = reader
                    .samples::<i32>()
                    .map(|s| s.unwrap() as f32 / 32768.0)
                    .collect();
                assert_eq!(rate, 16_000);
                assert_eq!(fast, hound_s, "read_wav_fast != hound on {p}");
                let a = with_rfft.extract(&fast, true).unwrap();
                let b = no_rfft.extract(&fast, true).unwrap();
                let max_d = a
                    .values
                    .iter()
                    .zip(&b.values)
                    .map(|(x, y)| (x - y).abs())
                    .fold(0.0f32, f32::max);
                if max_d > max_all {
                    max_all = max_d;
                    worst_clip = p;
                }
            }
        }
        eprintln!("73 wavs rfft(f64) vs complex(f32) max_abs_diff={max_all} ({worst_clip})");
        assert!(max_all < 5e-4, "73 wavs max_abs_diff={max_all}");
    }
}
