//! Flow-matching Euler sampling for packed latents and a zero-timestep reference image.
use super::packet_runtime::{ForwardPacket, PacketBuffer, PacketData, PacketWrite};
use crate::{Result, RuntimeError};

fn bad(s: &str) -> RuntimeError {
    RuntimeError::Rejected(s.into())
}

use std::{
    cell::RefCell,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
    time::{Duration, Instant},
};

struct ImageProgress {
    device: u8,
    cancel: Arc<AtomicBool>,
    stage: &'static str,
    start: Instant,
    samples: Vec<(&'static str, Duration)>,
}

thread_local! {
    static PROGRESS: RefCell<Option<ImageProgress>> = const { RefCell::new(None) };
}

pub(crate) fn image_device() -> u8 {
    PROGRESS.with(|p| p.borrow().as_ref().map_or(0, |p| p.device))
}

pub(crate) fn observe_image<T>(
    device: u8,
    cancel: Arc<AtomicBool>,
    run: impl FnOnce() -> T,
) -> (T, Vec<(&'static str, Duration)>) {
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            PROGRESS.with(|p| p.borrow_mut().take());
        }
    }
    let _reset = Reset;
    PROGRESS.with(|p| {
        *p.borrow_mut() = Some(ImageProgress {
            device,
            cancel,
            stage: "load",
            start: Instant::now(),
            samples: Vec::new(),
        })
    });
    let output = run();
    let mut p = PROGRESS.with(|p| p.borrow_mut().take().unwrap());
    p.samples.push((p.stage, p.start.elapsed()));
    (output, p.samples)
}

pub(crate) fn image_stage(stage: &'static str) -> Result<()> {
    PROGRESS.with(|p| {
        let mut p = p.borrow_mut();
        if let Some(p) = p.as_mut() {
            if p.cancel.load(Ordering::Relaxed) {
                return Err(RuntimeError::ImageCancelled);
            }
            if p.stage != stage {
                let now = Instant::now();
                p.samples.push((p.stage, now.duration_since(p.start)));
                p.stage = stage;
                p.start = now;
            }
        }
        Ok(())
    })
}

#[derive(serde::Deserialize)]
pub struct ExponentialShift {
    pub base_image_seq_len: u32,
    pub max_image_seq_len: u32,
    pub base_shift: f64,
    pub max_shift: f64,
    pub shift_terminal: Option<f64>,
}

impl ExponentialShift {
    pub fn sigmas(&self, steps: usize, target_rows: usize) -> Result<Vec<f32>> {
        if steps == 0
            || target_rows == 0
            || self.max_image_seq_len <= self.base_image_seq_len
            || !self.base_shift.is_finite()
            || !self.max_shift.is_finite()
            || self
                .shift_terminal
                .is_some_and(|x| !(0.0..1.0).contains(&x))
        {
            return Err(bad("invalid exponential flow schedule"));
        }
        let slope = (self.max_shift - self.base_shift)
            / f64::from(self.max_image_seq_len - self.base_image_seq_len);
        let shift = (self.base_shift
            + slope * (target_rows as f64 - f64::from(self.base_image_seq_len)))
        .exp();
        if !shift.is_finite() || shift == 0.0 {
            return Err(bad("flow schedule shift exceeds numerical range"));
        }
        let shifted = |step: usize| shift / (shift + step as f64 / (steps - step) as f64);
        let stretch = match self.shift_terminal {
            Some(end) if steps > 1 => (1.0 - end) / (1.0 - shifted(steps - 1)),
            _ => 1.0,
        };
        let mut sigmas: Vec<_> = (0..steps)
            .map(|i| (1.0 - (1.0 - shifted(i)) * stretch) as f32)
            .collect();
        sigmas.push(0.0);
        Ok(sigmas)
    }
}

fn bf16(v: f32) -> f32 {
    let bits = v.to_bits();
    f32::from_bits(bits.wrapping_add(0x7fff + ((bits >> 16) & 1)) & 0xffff0000)
}

pub(crate) fn euler_step(latent: &mut [f32], prediction: &[f32], delta: f32) {
    // Diffusers multiplies the BF16 prediction by the BF16-cast scalar before the FP32 latent sum.
    let dt = bf16(delta);
    for (x, &v) in latent.iter_mut().zip(prediction) {
        *x = bf16(*x + bf16(dt * v));
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EditRotaryFrequencies {
    Default,
    QwenEagerV1,
}

impl EditRotaryFrequencies {
    pub fn from_pipeline(pipeline: &super::packet_runtime::BoundPacketPipeline) -> Result<Self> {
        use plow_asset::packet_pipeline::{EDIT_ROTARY_FREQUENCIES, QWEN_EDIT_EAGER_ROTARY_V1};
        match pipeline.optional_string(EDIT_ROTARY_FREQUENCIES) {
            None => Ok(Self::Default),
            Some(QWEN_EDIT_EAGER_ROTARY_V1) => Ok(Self::QwenEagerV1),
            Some(_) => Err(bad("unknown image rotary frequency policy")),
        }
    }

    pub fn tables(
        self,
        grids: &[[u32; 2]],
        text_rows: u32,
        axes: [u32; 3],
        theta: f32,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let text_start = grids.iter().map(|&[h, w]| h.max(w) / 2).max().unwrap_or(0);
        if self == Self::QwenEagerV1 && (axes != [16, 56, 56] || theta != 10000.) {
            return Err(bad(
                "Qwen eager rotary requires axes [16,56,56] and theta 10000",
            ));
        }
        packed_rotary_with_frequencies(grids, text_rows, axes, theta, 0, text_start, self)
    }
}

/// Centered height/width coordinates per image, with text positions starting beyond the largest grid.
pub fn packed_image_rotary(
    grids: &[[u32; 2]],
    text_rows: u32,
    axes: [u32; 3],
    theta: f32,
) -> Result<(Vec<f32>, Vec<f32>)> {
    EditRotaryFrequencies::Default.tables(grids, text_rows, axes, theta)
}

/// Centered spatial positions, with independently specified starting positions for image frames and text.
pub(crate) fn packed_rotary(
    grids: &[[u32; 2]],
    text_rows: u32,
    axes: [u32; 3],
    theta: f32,
    frame_start: u32,
    text_start: u32,
) -> Result<(Vec<f32>, Vec<f32>)> {
    packed_rotary_with_frequencies(
        grids,
        text_rows,
        axes,
        theta,
        frame_start,
        text_start,
        EditRotaryFrequencies::Default,
    )
}

fn packed_rotary_with_frequencies(
    grids: &[[u32; 2]],
    text_rows: u32,
    axes: [u32; 3],
    theta: f32,
    frame_start: u32,
    text_start: u32,
    policy: EditRotaryFrequencies,
) -> Result<(Vec<f32>, Vec<f32>)> {
    if grids.is_empty()
        || text_rows == 0
        || !theta.is_finite()
        || theta <= 0.0
        || axes.iter().any(|d| *d == 0 || d % 2 != 0)
    {
        return Err(bad("invalid packed image rotary geometry"));
    }
    let width = axes
        .iter()
        .try_fold(0usize, |sum, &d| sum.checked_add(d as usize))
        .ok_or_else(|| bad("rotary width overflow"))?;
    let rows = grids
        .iter()
        .try_fold(0usize, |n, &[h, w]| {
            if h == 0 || w == 0 {
                return None;
            }
            n.checked_add((h as usize).checked_mul(w as usize)?)
        })
        .ok_or_else(|| bad("invalid rotary image grid"))?;
    let allocate = |n: usize| -> Result<Vec<f32>> {
        let mut v = Vec::new();
        v.try_reserve_exact(
            n.checked_mul(width)
                .ok_or_else(|| bad("rotary table size overflow"))?,
        )
        .map_err(|_| bad("rotary table exceeds available storage"))?;
        Ok(v)
    };
    let mut image = allocate(rows)?;
    let mut text = allocate(text_rows as usize)?;
    // Reciprocal of the publisher's FP32 vector power. Scalar powf differs at width 56, index 11.
    const FRAME: [u32; 8] = [
        0x3f800000, 0x3ea1e89b, 0x3dcccccd, 0x3d0186e3, 0x3c23d70a, 0x3b4f3e38, 0x3a83126f,
        0x39a5cb60,
    ];
    const SPATIAL: [u32; 28] = [
        0x3f800000, 0x3f383d52, 0x3f049834, 0x3ebeda51, 0x3e895aa1, 0x3e45b415, 0x3e0e48ca,
        0x3dcccccd, 0x3d936440, 0x3d5426bb, 0x3d18aea7, 0x3cdbc437, 0x3c9e29aa, 0x3c63a7ac,
        0x3c23d70a, 0x3bebd39f, 0x3ba9b892, 0x3b744aa4, 0x3b2fd02c, 0x3afd0f7c, 0x3ab61fb9,
        0x3a83126f, 0x3a3ca94c, 0x3a07c6db, 0x39c36ee9, 0x398ca689, 0x394a72c8, 0x3911b2fb,
    ];
    let inv = axes.map(|d| match policy {
        EditRotaryFrequencies::QwenEagerV1 => {
            let bits: &[u32] = if d == 16 { &FRAME } else { &SPATIAL };
            bits.iter().copied().map(f32::from_bits).collect()
        }
        EditRotaryFrequencies::Default => (0..d / 2)
            .map(|i| theta.powf(-2.0 * i as f32 / d as f32))
            .collect::<Vec<_>>(),
    });
    let append_axis = |out: &mut Vec<f32>, frequencies: &[f32], pos: i64| {
        for &freq in frequencies {
            let (sin, cos) = (pos as f32 * freq).sin_cos();
            out.extend([cos, sin]);
        }
    };
    let mut row_prefix = Vec::with_capacity(axes[0] as usize + axes[1] as usize);
    for (index, &[h, w]) in grids.iter().enumerate() {
        let first_row = image.len();
        row_prefix.clear();
        append_axis(
            &mut row_prefix,
            &inv[0],
            i64::from(frame_start) + index as i64,
        );
        for r in 0..h {
            row_prefix.truncate(axes[0] as usize);
            append_axis(
                &mut row_prefix,
                &inv[1],
                i64::from(r) - i64::from(h.div_ceil(2)),
            );
            for c in 0..w {
                image.extend_from_slice(&row_prefix);
                if r == 0 {
                    append_axis(&mut image, &inv[2], i64::from(c) - i64::from(w.div_ceil(2)));
                } else {
                    let end = first_row + (c as usize + 1) * width;
                    image.extend_from_within(end - axes[2] as usize..end);
                }
            }
        }
    }
    for r in 0..text_rows {
        for axis in &inv {
            append_axis(&mut text, axis, i64::from(text_start) + i64::from(r));
        }
    }
    Ok((image, text))
}

fn time_features(sigma: f32, features: &mut [f32]) {
    let width = features.len() / 2;
    let half = width / 2;
    let time = bf16(bf16(sigma * 1000.0) / 1000.0);
    for i in 0..half {
        let frequency = (-10000.0_f32.ln() * i as f32 / half as f32).exp();
        let (sin, cos) = (1000.0 * (time * frequency)).sin_cos();
        features[i] = bf16(cos);
        features[i + half] = bf16(sin);
        features[width + i] = 1.0;
        features[width + half + i] = 0.0;
    }
}

// Each packed patch contains four spatial positions of 16 channels each.
const PATCH_WIDTH: usize = 64;

fn guided_euler_step(
    target: &mut [f32],
    positive: &[f32],
    negative: &[f32],
    scale: f32,
    delta: f32,
) {
    let dt = bf16(delta);
    let (target, _) = target.as_chunks_mut::<PATCH_WIDTH>();
    let (positive, _) = positive.as_chunks::<PATCH_WIDTH>();
    let (negative, _) = negative.as_chunks::<PATCH_WIDTH>();
    for ((latent, pos), neg) in target.iter_mut().zip(positive).zip(negative) {
        let mut guided = [0.0; PATCH_WIDTH];
        for i in 0..PATCH_WIDTH {
            guided[i] = bf16(neg[i] + bf16(scale * bf16(pos[i] - neg[i])));
        }
        let mut pos_sum = 0.0;
        let mut guided_sum = 0.0;
        for i in 0..PATCH_WIDTH {
            pos_sum += pos[i] * pos[i];
            guided_sum += guided[i] * guided[i];
        }
        let norm = bf16(guided_sum.sqrt());
        let ratio = if norm == 0.0 {
            0.0
        } else {
            bf16(bf16(pos_sum.sqrt()) / norm)
        };
        for i in 0..PATCH_WIDTH {
            latent[i] = bf16(latent[i] + bf16(dt * bf16(guided[i] * ratio)));
        }
    }
}

pub struct Conditioning<'a> {
    pub embeddings: &'a [f32],
    pub rotary: &'a [f32],
}

/// Runs one batch-one trajectory. The reference rows and their rotations stay on the device.
pub fn sample(
    packet: &mut ForwardPacket,
    target: &mut [f32],
    reference: &[f32],
    image_rotary: &[f32],
    positive: &Conditioning<'_>,
    negative: Option<&Conditioning<'_>>,
    guidance: f32,
    sigmas: &[f32],
) -> Result<()> {
    let negative = negative.filter(|_| guidance > 1.0);
    let plan = packet.pipeline();
    let programs = plan.program_sequence("forward")?;
    let hidden = plan.tensor("hidden_states")?;
    let sample = plan.tensor("sample")?;
    let text = plan.tensor("encoder_hidden_states")?;
    let text_rotary = plan.tensor("text_rotary_emb")?;
    let spatial = plan.tensor("image_rotary_emb")?;
    let time = plan.tensor("timestep_proj")?;
    if target.is_empty()
        || !target.len().is_multiple_of(PATCH_WIDTH)
        || !reference.len().is_multiple_of(PATCH_WIDTH)
        || target
            .len()
            .checked_add(reference.len())
            .and_then(|n| n.checked_mul(4))
            != Some(hidden.bytes)
        || sample.bytes != hidden.bytes
        || std::mem::size_of_val(image_rotary) != spatial.bytes
        || time.bytes != 2 * 256 * 4
        || !guidance.is_finite()
        || sigmas.len() < 2
        || sigmas.last() != Some(&0.0)
        || sigmas
            .windows(2)
            .any(|w| !w[0].is_finite() || !(0.0..=1.0).contains(&w[0]) || w[0] <= w[1])
    {
        return Err(bad(
            "trajectory inputs do not match the flow packet or its schedule",
        ));
    }
    let image_rows = hidden.bytes / (PATCH_WIDTH * 4);
    let rotary_stride = spatial
        .bytes
        .checked_div(image_rows)
        .filter(|&n| n > 0 && n % 4 == 0 && n * image_rows == spatial.bytes)
        .ok_or_else(|| bad("invalid image rotary stride"))?;
    let capacity = text_rotary.bytes / rotary_stride;
    if capacity == 0
        || capacity * rotary_stride != text_rotary.bytes
        || text.bytes % capacity != 0
        || text.bytes / capacity == 0
    {
        return Err(bad("invalid conditioning bucket"));
    }
    let embedding_stride = text.bytes / capacity;
    let joint_rows = u32::try_from(image_rows + capacity)
        .map_err(|_| bad("joint attention length exceeds u32"))?;
    for condition in std::iter::once(positive).chain(negative) {
        let n = std::mem::size_of_val(condition.embeddings);
        if n == 0
            || n > text.bytes
            || n % embedding_stride != 0
            || std::mem::size_of_val(condition.rotary) != text_rotary.bytes
        {
            return Err(bad(
                "prompt and rotary lengths exceed the denoiser bucket or split a row",
            ));
        }
    }
    let mut positive_noise = vec![0.0; target.len()];
    let mut negative_noise = negative.map(|_| vec![0.0; target.len()]);
    let mut time_input = vec![0.0; time.bytes / 4];
    let rt = packet.runtime_mut();
    rt.begin_execution()?;
    let result = (|| {
        rt.write_tensor(spatial, bytemuck::cast_slice(image_rotary))?;
        if !reference.is_empty() {
            rt.write_tensor_at(
                hidden,
                std::mem::size_of_val(target),
                bytemuck::cast_slice(reference),
            )?;
        }
        let n_passes = if negative.is_some() { 2 } else { 1 };
        let mut current = None;
        let mut cached: [Option<[PacketBuffer; 2]>; 2] = [None, None];
        for (step, pair) in sigmas.windows(2).enumerate() {
            image_stage("denoise")?;
            time_features(pair[0], &mut time_input);
            rt.write_tensors(&[
                PacketWrite {
                    tensor: time,
                    offset: 0,
                    data: PacketData::Host(bytemuck::cast_slice(&time_input)),
                },
                PacketWrite {
                    tensor: hidden,
                    offset: 0,
                    data: PacketData::Host(bytemuck::cast_slice(target)),
                },
            ])?;
            // The two predictions depend only on the current latent. Reversing their order
            // on alternate steps lets the next step reuse the conditioning already in place.
            for pass in 0..n_passes {
                let polarity = (step + pass) % n_passes;
                let (condition, noise) = if polarity == 0 {
                    (positive, positive_noise.as_mut_slice())
                } else {
                    (negative.unwrap(), negative_noise.as_deref_mut().unwrap())
                };
                if current != Some(polarity) {
                    let active = std::mem::size_of_val(condition.embeddings) / embedding_stride;
                    let skip = capacity - active;
                    rt.set_attention_prefix_padding(&programs, joint_rows, skip as u32)?;
                    let (embeddings, rotary) = match &cached[polarity] {
                        Some([embeddings, rotary]) => {
                            (PacketData::Buffer(embeddings), PacketData::Buffer(rotary))
                        }
                        None => (
                            PacketData::Host(bytemuck::cast_slice(condition.embeddings)),
                            PacketData::Host(bytemuck::cast_slice(
                                &condition.rotary[..active * (rotary_stride / 4)],
                            )),
                        ),
                    };
                    let text_offset = skip * embedding_stride;
                    let rotary_offset = skip * rotary_stride;
                    rt.write_tensors(&[
                        PacketWrite {
                            tensor: text,
                            offset: text_offset,
                            data: embeddings,
                        },
                        PacketWrite {
                            tensor: text_rotary,
                            offset: rotary_offset,
                            data: rotary,
                        },
                    ])?;
                    // Snapshot only when a later step reinstalls this polarity.
                    if step == 0 && n_passes == 2 && sigmas.len() > 2 + polarity {
                        cached[polarity] = Some([
                            rt.snapshot_tensor(text, text_offset, embeddings.len())?,
                            rt.snapshot_tensor(text_rotary, rotary_offset, rotary.len())?,
                        ]);
                    }
                    current = Some(polarity);
                }
                rt.run_sequence(&programs)?;
                rt.read_tensor_at(sample, 0, bytemuck::cast_slice_mut(noise))?;
            }
            let delta = pair[1] - pair[0];
            if let Some(noise) = &negative_noise {
                guided_euler_step(target, &positive_noise, noise, guidance, delta);
            } else {
                euler_step(target, &positive_noise, delta);
            }
        }
        Ok(())
    })();
    let ended = rt.end_execution();
    result.and(ended)
}

/// Convert normalized, packed 2×2 latent patches to the VAE's channel-major tensor.
pub fn vae_decoder_input(
    packed: &[f32],
    [h, w]: [u32; 2],
    mean: &[f32],
    std: &[f32],
) -> Result<Vec<f32>> {
    let h = h as usize;
    let w = w as usize;
    let channels = mean.len();
    if h == 0
        || w == 0
        || channels == 0
        || std.len() != channels
        || mean.iter().any(|x| !x.is_finite())
        || std.iter().any(|x| !x.is_finite() || *x <= 0.0)
        || h.checked_mul(w)
            .and_then(|n| n.checked_mul(channels))
            .and_then(|n| n.checked_mul(4))
            != Some(packed.len())
    {
        return Err(bad(
            "VAE geometry or normalization does not match the packed latent",
        ));
    }
    let mut raw = vec![0.; packed.len()];
    for c in 0..channels {
        let inv_std = bf16(1.0 / bf16(std[c]));
        let mean = bf16(mean[c]);
        for y in 0..h * 2 {
            for x in 0..w * 2 {
                let patch = (y / 2 * w + x / 2) * channels + c;
                raw[(c * h * 2 + y) * w * 2 + x] =
                    bf16(bf16(packed[4 * patch + (y % 2) * 2 + x % 2] / inv_std) + mean);
            }
        }
    }
    Ok(raw)
}

/// Normalize the VAE posterior mean and pack each 2×2 neighborhood into a reference row.
pub fn pack_reference_moments(
    moments: &[f32],
    [h, w]: [u32; 2],
    mean: &[f32],
    std: &[f32],
) -> Result<Vec<f32>> {
    let (h, w) = (h as usize, w as usize);
    let channels = mean.len();
    if h == 0
        || w == 0
        || channels == 0
        || std.len() != channels
        || mean.iter().any(|x| !x.is_finite())
        || std.iter().any(|x| !x.is_finite() || *x <= 0.)
        || h.checked_mul(w)
            .and_then(|x| x.checked_mul(channels))
            .and_then(|x| x.checked_mul(8))
            != Some(moments.len())
    {
        return Err(bad(
            "VAE posterior shape or normalization does not match the reference grid",
        ));
    }
    let mut packed = vec![0.; moments.len() / 2];
    for c in 0..channels {
        for y in 0..2 * h {
            for x in 0..2 * w {
                let value = moments[(c * 2 * h + y) * 2 * w + x];
                let offset = ((y / 2 * w + x / 2) * channels + c) * 4 + (y % 2) * 2 + x % 2;
                packed[offset] = bf16(bf16(value - bf16(mean[c])) / bf16(std[c]));
            }
        }
    }
    Ok(packed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn image_steps_observe_disconnect_and_restore_the_worker_context() {
        let cancelled = Arc::new(AtomicBool::new(false));
        let (result, timing) = observe_image(3, cancelled.clone(), || {
            assert_eq!(image_device(), 3);
            image_stage("condition").unwrap();
            image_stage("denoise").unwrap();
            cancelled.store(true, Ordering::Relaxed);
            image_stage("denoise")
        });
        assert!(matches!(result, Err(RuntimeError::ImageCancelled)));
        assert_eq!(image_device(), 0);
        assert!(image_stage("decode").is_ok());
        assert_eq!(
            timing.iter().map(|e| e.0).collect::<Vec<_>>(),
            ["load", "condition", "denoise"]
        );
    }

    #[test]
    fn shifted_schedule_matches_the_publisher_scheduler() {
        let config = ExponentialShift {
            base_image_seq_len: 256,
            max_image_seq_len: 8192,
            base_shift: 0.5,
            max_shift: 0.9,
            shift_terminal: Some(0.02),
        };
        let actual = config.sigmas(4, 4096).unwrap();
        let expected = [1.0, 0.7667093, 0.45561373, 0.01999998, 0.0];
        assert_eq!(actual.len(), expected.len());
        for (x, y) in actual.iter().zip(expected) {
            assert!((x - y).abs() < 1e-6);
        }
        assert!(config.sigmas(0, 4096).is_err());
    }

    #[test]
    fn guidance_rescales_each_row_and_zero_timestep_keeps_reference_features() {
        let mut pos = [0.0; PATCH_WIDTH * 2];
        let mut neg = [0.0; PATCH_WIDTH * 2];
        pos[0] = 1.0;
        neg[1] = 1.0;
        let mut latent = [0.5; PATCH_WIDTH * 2];
        guided_euler_step(&mut latent, &pos, &neg, 4.0, -0.125);
        assert_eq!(latent[0], bf16(0.5 - bf16(0.125 * bf16(0.8))));
        assert_eq!(latent[1], bf16(0.5 + bf16(0.125 * bf16(0.6))));
        assert!(latent[2..].iter().all(|&v| v == 0.5));
        let mut features = [f32::NAN; 512];
        time_features(0.5, &mut features);
        assert_eq!(features[0], bf16(500.0_f32.cos()));
        assert!(features[256..384].iter().all(|&v| v == 1.0));
        assert!(features[384..].iter().all(|&v| v == 0.0));
    }

    #[test]
    fn guidance_preserves_sequential_fp32_norm_at_bf16_midpoint() {
        let mut pos = [0.0; PATCH_WIDTH];
        pos[0] = 1.0;
        pos[1..3].fill(1.0 / 16.0);
        pos[3] = 1.0 / 256.0;
        pos[4..10].fill(1.0 / 4096.0);
        let mut neg = pos.map(|x| 2.0 * x);
        neg[0] = 1.0;
        let mut latent = [0.0; PATCH_WIDTH];
        guided_euler_step(&mut latent, &pos, &neg, 2.0, 1.0);
        assert_eq!(latent[0], 1.0);
        assert!(latent[1..].iter().all(|&v| v == 0.0));
    }

    #[test]
    fn qwen_eager_rotary_matches_publisher_on_ordered_references() {
        use sha2::{Digest, Sha256};
        let grids = [[56, 74], [64, 64], [56, 74]];
        let policy = EditRotaryFrequencies::QwenEagerV1;
        let (image, text) = policy.tables(&grids, 448, [16, 56, 56], 10000.).unwrap();
        for (table, digest) in [
            (
                image,
                "00338b5b35ab19cbd4e0e2f795db0b2047d1bfb20e0249ae62c780df4df4091a",
            ),
            (
                text,
                "9b646f4b53873aace1bd1bfe56db50294b5dddc1e07774b136ead45fdc1599d0",
            ),
        ] {
            let mut hash = Sha256::new();
            for value in table {
                hash.update(value.to_le_bytes());
            }
            assert_eq!(format!("{:x}", hash.finalize()), digest);
        }
        assert!(policy.tables(&grids, 448, [16, 56, 56], 1000.).is_err());
        assert!(policy.tables(&grids, 448, [8, 60, 60], 10000.).is_err());
    }

    #[test]
    fn latent_patch_order_and_centered_rotary_positions() {
        let packed: Vec<_> = (0..16).map(|i| i as f32).collect();
        let raw = vae_decoder_input(&packed, [1, 2], &[0.0, 0.0], &[1.0, 1.0]).unwrap();
        assert_eq!(
            raw,
            [0., 1., 8., 9., 2., 3., 10., 11., 4., 5., 12., 13., 6., 7., 14., 15.]
        );
        let (image, text) = packed_image_rotary(&[[3, 1], [1, 1]], 1, [2, 2, 2], 10000.).unwrap();
        assert_eq!(image.len(), 24);
        assert_eq!(text.len(), 6);
        assert_eq!(image[3], (-2.0_f32).sin());
        assert_eq!(image[19], 1.0_f32.sin());
        assert_eq!(text[1], 1.0_f32.sin());
    }
}
