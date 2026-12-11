//! Native edit inference using the image packets declared in an installed bundle.
use super::{
    image_prompt::{ImagePrompt, VisionRows},
    media::{self, MergedPatchProcessor, Rgb},
};
use crate::exec::{
    flow_match::{self, Conditioning, ExponentialShift},
    packet_runtime::ForwardPacket,
};
use crate::text::tokenizer::HfTokenizer;
use crate::{Result, RuntimeError};
use std::path::{Path, PathBuf};

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EditBundle {
    pub schema: u32,
    pub model: String,
    pub tokenizer: PathBuf,
    pub vision: PathBuf,
    pub language: PathBuf,
    pub denoiser: PathBuf,
    pub vae_encoder: PathBuf,
    pub vae_decoder: PathBuf,
    pub prompt: ImagePrompt,
    pub processor: MergedPatchProcessor,
    pub scheduler: ExponentialShift,
    pub target_size: [u32; 2],
    pub reference_size: [u32; 2],
    pub conditioning_size: [u32; 2],
    pub vision_size: [u32; 2],
    pub text_rows: u32,
    pub axes: [u32; 3],
    pub theta: f32,
    pub latents_mean: Vec<f32>,
    pub latents_std: Vec<f32>,
    pub default_steps: usize,
    #[serde(default = "legacy_step_range")]
    pub step_range: [usize; 2],
    pub default_guidance: f32,
    pub default_negative_prompt: String,
}

pub(super) fn legacy_step_range() -> [usize; 2] {
    [1, 150]
}

impl EditBundle {
    pub fn steps(&self, requested: Option<usize>) -> Result<usize> {
        steps_in_range(requested, self.default_steps, self.step_range)
    }
}

pub(super) fn steps_in_range(
    requested: Option<usize>,
    default: usize,
    [min, max]: [usize; 2],
) -> Result<usize> {
    let steps = requested.unwrap_or(default);
    if min == 0 || !(min..=max).contains(&steps) {
        return Err(bad(format!(
            "num_inference_steps must be between {min} and {max}"
        )));
    }
    Ok(steps)
}

pub struct EditModel {
    pub bundle: EditBundle,
    dir: PathBuf,
    tokenizer: HfTokenizer,
    image_rotary: Vec<f32>,
    text_rotary: Vec<f32>,
}

#[derive(Default)]
pub struct EditPackets {
    denoiser_path: PathBuf,
    language_path: PathBuf,
    denoiser: Option<ForwardPacket>,
    language: Option<ForwardPacket>,
}

fn memory_pressure(error: &RuntimeError) -> bool {
    error
        .device_fault()
        .is_some_and(|f| f.code == 2 && !f.fatal)
}

fn without_resident_on_oom<T>(
    resident: &mut Option<ForwardPacket>,
    mut run: impl FnMut() -> Result<T>,
) -> Result<T> {
    match run() {
        Err(e) if resident.is_some() && memory_pressure(&e) => {
            resident.take();
            run()
        }
        result => result,
    }
}

fn bad(message: impl Into<String>) -> RuntimeError {
    RuntimeError::Rejected(message.into())
}

impl EditModel {
    pub fn open(path: &Path) -> Result<Self> {
        let b: EditBundle =
            serde_json::from_reader(std::fs::File::open(path).map_err(|e| bad(e.to_string()))?)
                .map_err(|e| bad(format!("image bundle {}: {e}", path.display())))?;
        if b.schema != 1 {
            return Err(bad(format!("unsupported image bundle schema {}", b.schema)));
        }
        let dir = path.parent().unwrap_or(Path::new("."));
        for file in [
            &b.tokenizer,
            &b.vision,
            &b.language,
            &b.denoiser,
            &b.vae_encoder,
            &b.vae_decoder,
        ] {
            if !dir.join(file).is_file() {
                return Err(bad(format!(
                    "missing image bundle asset {}",
                    file.display()
                )));
            }
        }
        b.steps(None)?;
        if b.model.is_empty()
            || b.text_rows == 0
            || b.latents_mean.len() != 16
            || b.latents_std.len() != 16
            || b.target_size
                .into_iter()
                .chain(b.reference_size)
                .any(|d| d == 0 || d % 16 != 0)
            || b.conditioning_size.contains(&0)
            || b.vision_size.contains(&0)
            || !b.default_guidance.is_finite()
            || b.default_guidance < 0.0
        {
            return Err(bad("invalid packed-edit bundle defaults or geometry"));
        }
        let unit = b
            .processor
            .patch_size
            .checked_mul(b.processor.merge_size)
            .filter(|&u| u > 0)
            .ok_or_else(|| bad("invalid merged patch size"))?;
        if b.vision_size.iter().any(|d| d % unit != 0)
            || [
                b.target_size,
                b.reference_size,
                b.conditioning_size,
                b.vision_size,
            ]
            .iter()
            .any(|&[w, h]| u64::from(w) * u64::from(h) > 32 * 1024 * 1024)
            || !b.latents_std.iter().all(|x| x.is_finite() && *x > 0.)
            || !b.latents_mean.iter().all(|x| x.is_finite())
            || b.prompt.template.matches("{}").count() != 1
        {
            return Err(bad(
                "invalid image bundle geometry, template, or VAE scaling",
            ));
        }
        let tokenizer = HfTokenizer::from_file(&dir.join(&b.tokenizer))?;
        let grids = [b.target_size, b.reference_size].map(|[w, h]| [h / 16, w / 16]);
        let (image_rotary, text_rotary) =
            flow_match::packed_image_rotary(&grids, b.text_rows, b.axes, b.theta)?;
        Ok(Self {
            image_rotary,
            text_rotary,
            bundle: b,
            dir: dir.into(),
            tokenizer,
        })
    }

    pub fn check_prompts(&self, prompt: &str, negative: &str, guidance: f32) -> Result<()> {
        let b = &self.bundle;
        let [w, h] = b.vision_size;
        let unit = b.processor.patch_size * b.processor.merge_size;
        let vision_rows = (w / unit) as usize * (h / unit) as usize;
        for s in std::iter::once(prompt).chain((guidance > 1.0).then_some(negative)) {
            let ids = b.prompt.tokens(&self.tokenizer, s, 1);
            if ids
                .iter()
                .filter(|&&id| id == b.prompt.image_token_id)
                .count()
                != 1
            {
                return Err(bad("unexpected reference placeholder in prompt"));
            }
            let retained = (ids.len() - 1 + vision_rows).saturating_sub(b.prompt.prefix_rows);
            if retained == 0 || retained > b.text_rows as usize {
                return Err(bad(format!(
                    "compiled denoiser accepts up to {} conditioning rows; prompt requires {retained}",
                    b.text_rows
                )));
            }
        }
        Ok(())
    }

    fn load(&self, path: &Path, role: &str) -> Result<ForwardPacket> {
        ForwardPacket::load_streamed_cuda(&self.dir.join(path), role)
    }

    fn forward(&self, path: &Path, role: &str, input: &[f32]) -> Result<Vec<f32>> {
        let mut packet = self.load(path, role)?;
        let mut out = vec![0.; packet.output_bytes() / 4];
        packet.run(
            bytemuck::cast_slice(input),
            bytemuck::cast_slice_mut(&mut out),
        )?;
        Ok(out)
    }

    fn forward_with_scratch(
        &self,
        path: &Path,
        role: &str,
        input: &[f32],
        denoiser: &mut Option<ForwardPacket>,
        language: &mut Option<ForwardPacket>,
    ) -> Result<Vec<f32>> {
        let run = || {
            if let Some(packet) = denoiser.as_mut() {
                if let Some(out) = packet.run_lending_scratch(&self.dir.join(path), role, input)? {
                    return Ok(out);
                }
            }
            self.forward(path, role, input)
        };
        match without_resident_on_oom(language, run) {
            Err(e) if denoiser.is_some() && memory_pressure(&e) => {
                denoiser.take();
                self.forward(path, role, input)
            }
            out => out,
        }
    }

    pub fn edit(
        &self,
        rgb: &Rgb,
        prompt: &str,
        negative: &str,
        steps: usize,
        guidance: f32,
        seed: u64,
    ) -> Result<image::RgbImage> {
        let [w, h] = self.bundle.target_size;
        let mut target =
            super::image_prompt::noise_bf16((h as usize / 16) * (w as usize / 16) * 64, seed);
        self.edit_from_noise(rgb, prompt, negative, steps, guidance, &mut target)
    }

    pub fn edit_resident(
        &self,
        packets: &mut EditPackets,
        rgb: &Rgb,
        prompt: &str,
        negative: &str,
        steps: usize,
        guidance: f32,
        seed: u64,
    ) -> Result<image::RgbImage> {
        let [w, h] = self.bundle.target_size;
        let mut target =
            super::image_prompt::noise_bf16((h as usize / 16) * (w as usize / 16) * 64, seed);
        self.edit_with_packets(
            Some(packets),
            rgb,
            prompt,
            negative,
            steps,
            guidance,
            &mut target,
        )
    }

    pub fn edit_from_noise(
        &self,
        rgb: &Rgb,
        prompt: &str,
        negative: &str,
        steps: usize,
        guidance: f32,
        target: &mut [f32],
    ) -> Result<image::RgbImage> {
        self.edit_with_packets(None, rgb, prompt, negative, steps, guidance, target)
    }

    pub fn edit_with_packets(
        &self,
        mut packets: Option<&mut EditPackets>,
        rgb: &Rgb,
        prompt: &str,
        negative: &str,
        steps: usize,
        guidance: f32,
        target: &mut [f32],
    ) -> Result<image::RgbImage> {
        self.bundle.steps(Some(steps))?;
        if !guidance.is_finite() || guidance < 0. {
            return Err(bad("guidance must be finite and nonnegative"));
        }
        let [w, h] = self.bundle.target_size;
        let count = (h as usize / 16) * (w as usize / 16);
        if target.len() != count * 64 {
            return Err(bad("wrong packed edit latent extent"));
        }
        let b = &self.bundle;
        let (mut resident, mut language) = if let Some(p) = packets.as_deref_mut() {
            let denoiser_path = self.dir.join(&b.denoiser);
            let language_path = self.dir.join(&b.language);
            if p.denoiser_path != denoiser_path || p.language_path != language_path {
                *p = EditPackets {
                    denoiser_path,
                    language_path,
                    ..Default::default()
                };
            }
            (p.denoiser.take(), p.language.take())
        } else {
            (None, None)
        };
        let [vw, vh] = b.vision_size;
        let [cw, ch] = b.conditioning_size;
        let cond = Rgb {
            width: cw,
            height: ch,
            data: media::resize_bicubic(&rgb.data, rgb.width, rgb.height, cw, ch),
        };
        let patches = b.processor.project_input(&cond, vw, vh).map_err(bad)?;
        let vision = self.forward_with_scratch(
            &b.vision,
            "image.vision",
            &patches,
            &mut resident,
            &mut language,
        )?;
        let unit = b.processor.patch_size * b.processor.merge_size;
        let rows = VisionRows {
            grid: [(vh / unit) as usize, (vw / unit) as usize],
            embeddings: &vision,
        };
        let (pos, neg) = without_resident_on_oom(&mut resident, || {
            if language.is_none() {
                language = Some(self.load(&b.language, "image.language")?);
            }
            let packet = language.as_mut().unwrap();
            let mut encode = |s: &str| {
                b.prompt
                    .encode(packet, &self.tokenizer, s, std::slice::from_ref(&rows))
            };
            let pos = encode(prompt)?;
            let neg = if guidance > 1.0 {
                Some(encode(negative)?)
            } else {
                None
            };
            Ok((pos, neg))
        })?;
        if packets.is_none() {
            language.take();
        }
        let [rw, rh] = b.reference_size;
        let grids = [[h / 16, w / 16], [rh / 16, rw / 16]];
        let pixels = media::vae_rgb_input(rgb, rw, rh).map_err(bad)?;
        let moments = self.forward_with_scratch(
            &b.vae_encoder,
            "image.vae.encode",
            &pixels,
            &mut resident,
            &mut language,
        )?;
        let reference = flow_match::pack_reference_moments(
            &moments,
            grids[1],
            &b.latents_mean,
            &b.latents_std,
        )?;
        let sigmas = b.scheduler.sigmas(steps, count)?;
        let sample = |resident: &mut Option<ForwardPacket>, target: &mut [f32]| {
            if resident.is_none() {
                *resident = Some(self.load(&b.denoiser, "image.denoiser")?);
            }
            flow_match::sample(
                resident.as_mut().unwrap(),
                target,
                &reference,
                &self.image_rotary,
                &Conditioning {
                    embeddings: &pos,
                    rotary: &self.text_rotary,
                },
                neg.as_ref()
                    .map(|embeddings| Conditioning {
                        embeddings,
                        rotary: &self.text_rotary,
                    })
                    .as_ref(),
                guidance,
                &sigmas,
            )
        };
        // A new attention bucket can allocate during sampling. Restart from the
        // original noise if dropping the cached conditioner is necessary.
        let original = language.as_ref().map(|_| target.to_vec());
        match sample(&mut resident, target) {
            Err(e) if language.is_some() && memory_pressure(&e) => {
                language.take();
                resident.take();
                target.copy_from_slice(original.as_deref().unwrap());
                sample(&mut resident, target)?;
            }
            result => result?,
        }
        let raw = flow_match::vae_decoder_input(target, grids[0], &b.latents_mean, &b.latents_std)?;
        let out = if let Some(packets) = packets {
            let out = self.forward_with_scratch(
                &b.vae_decoder,
                "image.vae.decode",
                &raw,
                &mut resident,
                &mut language,
            )?;
            packets.denoiser = resident;
            packets.language = language;
            out
        } else {
            drop(resident);
            self.forward(&b.vae_decoder, "image.vae.decode", &raw)?
        };
        media::vae_rgb_output(&out, w, h).map_err(bad)
    }
}
