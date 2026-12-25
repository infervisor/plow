//! Sample rates of the audio path and the streaming resampler that brings a call to 16 kHz.

/// The rate every model, the VAD and the front end work at.
pub const SAMPLE_RATE: u32 = 16_000;
/// Input sample rates accepted (WAV and the WebSocket stream); audio is resampled to 16 kHz.
pub const MIN_INPUT_RATE: u32 = 8_000;
pub const MAX_INPUT_RATE: u32 = 48_000;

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

#[cfg(test)]
mod tests {
    use super::*;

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

    /// Host cost of resampling (release, `--ignored --nocapture`).
    #[test]
    #[ignore = "microbench; run with --ignored"]
    fn resampler_microbench() {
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
    }
}
