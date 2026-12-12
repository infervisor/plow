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
use std::borrow::Cow;
use std::path::{Path, PathBuf};

#[derive(Clone, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EditReference {
    pub reference_size: [u32; 2],
    pub conditioning_size: [u32; 2],
    pub vision_size: [u32; 2],
    pub vision: PathBuf,
    pub vae_encoder: PathBuf,
}

fn edit_image_size([width, height]: [u32; 2], side: u32) -> Option<[u32; 2]> {
    if width == 0 || height == 0 {
        return None;
    }
    let ratio = f64::from(width) / f64::from(height);
    let w = (f64::from(side).powi(2) * ratio).sqrt();
    let dims = [w, w / ratio].map(|v| ((v / 32.).round_ties_even() * 32.) as u32);
    (!dims.contains(&0)).then_some(dims)
}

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
    #[serde(default)]
    pub additional_references: Vec<EditReference>,
    #[serde(default)]
    pub reference_resample: media::ReferenceResample,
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
    references: Vec<EditReference>,
    dir: PathBuf,
    tokenizer: HfTokenizer,
    grids: Vec<[u32; 2]>,
    rotary: [std::sync::OnceLock<(Vec<f32>, Vec<f32>)>; 2],
}

pub(crate) struct PreparedEditReference<'a> {
    patches: Vec<f32>,
    vae_rgb: Cow<'a, Rgb>,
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
        let references: Vec<_> = std::iter::once(EditReference {
            reference_size: b.reference_size,
            conditioning_size: b.conditioning_size,
            vision_size: b.vision_size,
            vision: b.vision.clone(),
            vae_encoder: b.vae_encoder.clone(),
        })
        .chain(b.additional_references.iter().cloned())
        .collect();
        for file in [&b.tokenizer, &b.language, &b.denoiser, &b.vae_decoder]
            .into_iter()
            .chain(references.iter().flat_map(|r| [&r.vision, &r.vae_encoder]))
        {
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
        let valid_area =
            |[w, h]: [u32; 2]| w > 0 && h > 0 && u64::from(w) * u64::from(h) <= 32 * 1024 * 1024;
        if !valid_area(b.target_size)
            || references.iter().any(|r| {
                r.vision_size.iter().any(|d| d % unit != 0)
                    || r.reference_size.iter().any(|d| d % 16 != 0)
                    || ![r.reference_size, r.conditioning_size, r.vision_size]
                        .into_iter()
                        .all(valid_area)
            })
            || !b.latents_std.iter().all(|x| x.is_finite() && *x > 0.)
            || !b.latents_mean.iter().all(|x| x.is_finite())
            || b.prompt.template.matches("{}").count() != 1
        {
            return Err(bad(
                "invalid image bundle geometry, template, or VAE scaling",
            ));
        }
        let tokenizer = HfTokenizer::from_file(&dir.join(&b.tokenizer))?;
        let grids: Vec<_> = std::iter::once(b.target_size)
            .chain(references.iter().map(|r| r.reference_size))
            .map(|[w, h]| [h / 16, w / 16])
            .collect();
        if !b.theta.is_finite() || b.theta <= 0. || b.axes.iter().any(|d| *d == 0 || d % 2 != 0) {
            return Err(bad("invalid packed image rotary geometry"));
        }
        Ok(Self {
            grids,
            rotary: Default::default(),
            references,
            bundle: b,
            dir: dir.into(),
            tokenizer,
        })
    }

    fn rotary_tables(&self, packet: &ForwardPacket) -> Result<&(Vec<f32>, Vec<f32>)> {
        use flow_match::EditRotaryFrequencies;
        let policy = EditRotaryFrequencies::from_pipeline(packet.pipeline())?;
        let slot = &self.rotary[usize::from(policy == EditRotaryFrequencies::QwenEagerV1)];
        if let Some(tables) = slot.get() {
            return Ok(tables);
        }
        let b = &self.bundle;
        let tables = policy.tables(&self.grids, b.text_rows, b.axes, b.theta)?;
        Ok(slot.get_or_init(|| tables))
    }

    pub fn reference_count(&self) -> usize {
        self.references.len()
    }

    pub fn permits_legacy_reference_resize(&self) -> bool {
        self.reference_count() == 1
            && self.bundle.reference_resample == media::ReferenceResample::Bicubic
    }

    pub fn matches_references(&self, sizes: &[[u32; 2]]) -> bool {
        sizes.len() == self.reference_count()
            && self.references.iter().zip(sizes).all(|(r, &size)| {
                edit_image_size(size, 1024) == Some(r.reference_size)
                    && edit_image_size(size, 384) == Some(r.conditioning_size)
            })
    }

    pub fn check_prompts(&self, prompt: &str, negative: &str, guidance: f32) -> Result<()> {
        let b = &self.bundle;
        let unit = b.processor.patch_size * b.processor.merge_size;
        let vision_rows: usize = self
            .references
            .iter()
            .map(|r| (r.vision_size[0] / unit) as usize * (r.vision_size[1] / unit) as usize)
            .sum();
        for s in std::iter::once(prompt).chain((guidance > 1.0).then_some(negative)) {
            let ids = b.prompt.tokens(&self.tokenizer, s, self.reference_count());
            if ids
                .iter()
                .filter(|&&id| id == b.prompt.image_token_id)
                .count()
                != self.reference_count()
            {
                return Err(bad("unexpected reference placeholder in prompt"));
            }
            let retained = (ids.len() - self.reference_count() + vision_rows)
                .saturating_sub(b.prompt.prefix_rows);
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
        ForwardPacket::load_streamed_cuda_on(
            &self.dir.join(path),
            role,
            crate::exec::flow_match::image_device(),
        )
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
        self.edit_references_resident(
            packets,
            std::slice::from_ref(rgb),
            prompt,
            negative,
            steps,
            guidance,
            seed,
        )
    }

    pub fn edit_references_resident(
        &self,
        packets: &mut EditPackets,
        images: &[Rgb],
        prompt: &str,
        negative: &str,
        steps: usize,
        guidance: f32,
        seed: u64,
    ) -> Result<image::RgbImage> {
        let [w, h] = self.bundle.target_size;
        let mut target =
            super::image_prompt::noise_bf16((h as usize / 16) * (w as usize / 16) * 64, seed);
        self.edit_references_with_packets(
            Some(packets),
            images,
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
        packets: Option<&mut EditPackets>,
        rgb: &Rgb,
        prompt: &str,
        negative: &str,
        steps: usize,
        guidance: f32,
        target: &mut [f32],
    ) -> Result<image::RgbImage> {
        self.edit_references_with_packets(
            packets,
            std::slice::from_ref(rgb),
            prompt,
            negative,
            steps,
            guidance,
            target,
        )
    }

    pub(crate) fn prepare_references<'a>(
        &self,
        images: impl ExactSizeIterator<Item = Cow<'a, Rgb>>,
    ) -> Result<Vec<PreparedEditReference<'a>>> {
        if images.len() != self.reference_count() {
            return Err(bad("wrong number of ordered image references"));
        }
        let resample = self.bundle.reference_resample;
        images
            .zip(&self.references)
            .map(|(rgb, reference)| {
                rgb.validate().map_err(bad)?;
                let [cw, ch] = reference.conditioning_size;
                let resized;
                let conditioning = if [rgb.width, rgb.height] == reference.conditioning_size {
                    rgb.as_ref()
                } else {
                    resized = Rgb {
                        width: cw,
                        height: ch,
                        data: resample.resize(&rgb, cw, ch),
                    };
                    &resized
                };
                let [vw, vh] = reference.vision_size;
                let patches = self
                    .bundle
                    .processor
                    .project_input(conditioning, vw, vh)
                    .map_err(bad)?;
                let [rw, rh] = reference.reference_size;
                let vae_rgb = if [rgb.width, rgb.height] == reference.reference_size {
                    rgb
                } else {
                    Cow::Owned(Rgb {
                        width: rw,
                        height: rh,
                        data: resample.resize(&rgb, rw, rh),
                    })
                };
                Ok(PreparedEditReference { patches, vae_rgb })
            })
            .collect()
    }

    fn validate_sampling(&self, steps: usize, guidance: f32, target: &[f32]) -> Result<()> {
        self.bundle.steps(Some(steps))?;
        if !guidance.is_finite() || guidance < 0. {
            return Err(bad("guidance must be finite and nonnegative"));
        }
        let [w, h] = self.bundle.target_size;
        if target.len() != (h as usize / 16) * (w as usize / 16) * 64 {
            return Err(bad("wrong packed edit latent extent"));
        }
        Ok(())
    }

    pub fn edit_references_with_packets(
        &self,
        packets: Option<&mut EditPackets>,
        images: &[Rgb],
        prompt: &str,
        negative: &str,
        steps: usize,
        guidance: f32,
        target: &mut [f32],
    ) -> Result<image::RgbImage> {
        self.validate_sampling(steps, guidance, target)?;
        flow_match::image_stage("condition")?;
        let inputs = self.prepare_references(images.iter().map(Cow::Borrowed))?;
        self.edit_prepared(packets, inputs, prompt, negative, steps, guidance, target)
    }

    pub(crate) fn edit_prepared_resident(
        &self,
        packets: &mut EditPackets,
        inputs: Vec<PreparedEditReference<'_>>,
        prompt: &str,
        negative: &str,
        steps: usize,
        guidance: f32,
        seed: u64,
    ) -> Result<image::RgbImage> {
        let [w, h] = self.bundle.target_size;
        let mut target =
            super::image_prompt::noise_bf16((h as usize / 16) * (w as usize / 16) * 64, seed);
        self.validate_sampling(steps, guidance, &target)?;
        flow_match::image_stage("condition")?;
        self.edit_prepared(
            Some(packets),
            inputs,
            prompt,
            negative,
            steps,
            guidance,
            &mut target,
        )
    }

    fn edit_prepared(
        &self,
        mut packets: Option<&mut EditPackets>,
        inputs: Vec<PreparedEditReference<'_>>,
        prompt: &str,
        negative: &str,
        steps: usize,
        guidance: f32,
        target: &mut [f32],
    ) -> Result<image::RgbImage> {
        let b = &self.bundle;
        let [w, h] = b.target_size;
        let count = target.len() / 64;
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
        let unit = b.processor.patch_size * b.processor.merge_size;
        let mut embeddings = Vec::with_capacity(inputs.len());
        for (input, reference) in inputs.iter().zip(&self.references) {
            embeddings.push(self.forward_with_scratch(
                &reference.vision,
                "image.vision",
                &input.patches,
                &mut resident,
                &mut language,
            )?);
        }
        let rows: Vec<_> = self
            .references
            .iter()
            .zip(&embeddings)
            .map(|(r, e)| VisionRows {
                grid: [
                    (r.vision_size[1] / unit) as usize,
                    (r.vision_size[0] / unit) as usize,
                ],
                embeddings: e,
            })
            .collect();
        let (pos, neg) = without_resident_on_oom(&mut resident, || {
            if language.is_none() {
                language = Some(self.load(&b.language, "image.language")?);
            }
            let packet = language.as_mut().unwrap();
            let mut encode = |s: &str| b.prompt.encode(packet, &self.tokenizer, s, &rows);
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
        let mut reference = Vec::new();
        for (input, r) in inputs.into_iter().zip(&self.references) {
            let [rw, rh] = r.reference_size;
            let pixels = media::vae_rgb_input(&input.vae_rgb, rw, rh).map_err(bad)?;
            let moments = self.forward_with_scratch(
                &r.vae_encoder,
                "image.vae.encode",
                &pixels,
                &mut resident,
                &mut language,
            )?;
            reference.extend(flow_match::pack_reference_moments(
                &moments,
                [rh / 16, rw / 16],
                &b.latents_mean,
                &b.latents_std,
            )?);
        }
        let sigmas = b.scheduler.sigmas(steps, count)?;
        let sample = |resident: &mut Option<ForwardPacket>, target: &mut [f32]| {
            if resident.is_none() {
                *resident = Some(self.load(&b.denoiser, "image.denoiser")?);
            }
            let packet = resident.as_mut().unwrap();
            let (image_rotary, text_rotary) = self.rotary_tables(packet)?;
            flow_match::sample(
                packet,
                target,
                &reference,
                image_rotary,
                &Conditioning {
                    embeddings: &pos,
                    rotary: text_rotary,
                },
                neg.as_ref()
                    .map(|embeddings| Conditioning {
                        embeddings,
                        rotary: text_rotary,
                    })
                    .as_ref(),
                guidance,
                &sigmas,
            )
        };
        // A new attention bucket can allocate during sampling. Restart from the
        // original noise if dropping the cached conditioner is necessary.
        let original = language.as_ref().map(|_| target.to_vec());
        let sampled = match sample(&mut resident, target) {
            Err(e) if language.is_some() && memory_pressure(&e) => {
                language.take();
                resident.take();
                target.copy_from_slice(original.as_deref().unwrap());
                sample(&mut resident, target)
            }
            result => result,
        };
        let decode = sampled.and_then(|()| flow_match::image_stage("decode"));
        if matches!(decode, Err(RuntimeError::ImageCancelled)) {
            if let Some(p) = packets.as_deref_mut() {
                p.denoiser = resident;
                p.language = language;
            }
            return Err(RuntimeError::ImageCancelled);
        }
        decode?;
        let raw = flow_match::vae_decoder_input(
            target,
            [h / 16, w / 16],
            &b.latents_mean,
            &b.latents_std,
        )?;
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn publisher_reference_sizes_preserve_individual_aspect_ratios() {
        assert_eq!(edit_image_size([1024, 1024], 1024), Some([1024, 1024]));
        assert_eq!(edit_image_size([584, 438], 1024), Some([1184, 896]));
        assert_eq!(edit_image_size([584, 438], 384), Some([448, 320]));
        assert_eq!(edit_image_size([438, 584], 1024), Some([896, 1184]));
        assert_eq!(edit_image_size([0, 438], 384), None);
        assert_eq!(edit_image_size([1, u32::MAX], 1024), None);
    }
}
