//! Text-conditioned flow matching with current and target timestep embeddings.
use super::{
    encoder::round_bf16,
    image_edit::{legacy_step_range, steps_in_range},
    image_prompt::{noise_bf16, ImagePrompt},
    media,
};
use crate::exec::packet_runtime::{ForwardPacket, PacketData, PacketWrite};
use crate::text::tokenizer::HfTokenizer;
use crate::{Result, RuntimeError};
use std::path::{Path, PathBuf};

fn bad(message: impl Into<String>) -> RuntimeError {
    RuntimeError::Rejected(message.into())
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FlowMapReference {
    pub size: [u32; 2],
    pub vae_encoder: PathBuf,
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PromptUpsampler {
    pub model: String,
    pub system_prompts: PathBuf,
    pub max_new_tokens: u32,
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FlowMapBundle {
    pub schema: u32,
    pub pipeline: String,
    pub model: String,
    pub target_size: [u32; 2],
    pub text_rows: usize,
    pub default_steps: usize,
    #[serde(default = "legacy_step_range")]
    pub step_range: [usize; 2],
    pub tokenizer: PathBuf,
    pub language: PathBuf,
    pub denoiser: PathBuf,
    pub vae_decoder: PathBuf,
    #[serde(default)]
    pub references: Vec<FlowMapReference>,
    pub prompt: ImagePrompt,
    pub prompt_upsampler: Option<PromptUpsampler>,
    pub shift: f32,
    pub axes: [usize; 4],
    pub theta: f64,
    pub image_rope_scale: f64,
    pub latents_mean: Vec<f32>,
    pub latents_std: Vec<f32>,
}

#[derive(serde::Deserialize)]
pub(crate) struct TextPromptPolicies {
    pub t2i: String,
    pub t2i_bbox: Option<String>,
}

pub struct FlowMapModel {
    pub bundle: FlowMapBundle,
    pub(crate) upsampler_policy: Option<TextPromptPolicies>,
    dir: PathBuf,
    tokenizer: HfTokenizer,
    image_rotary: Vec<f32>,
    text_rotary: Vec<f32>,
    reference_rotary: Vec<f32>,
}

pub struct FlowMapPackets {
    language: ForwardPacket,
    denoiser: ForwardPacket,
    decoder: ForwardPacket,
    encoders: Vec<ForwardPacket>,
    reference_encoders: Vec<usize>,
}

fn phases(
    rows: usize,
    axes: [usize; 4],
    theta: f64,
    position: impl Fn(usize) -> [f64; 4],
) -> Vec<f32> {
    let mut table = Vec::with_capacity(rows * axes.iter().sum::<usize>());
    let frequencies = axes.map(|width| {
        (0..width / 2)
            .map(|i| theta.powf(-2. * i as f64 / width as f64))
            .collect::<Vec<_>>()
    });
    for row in 0..rows {
        for (pos, freq) in position(row).into_iter().zip(&frequencies) {
            for &f in freq {
                let (sin, cos) = (f * pos).sin_cos();
                table.extend([cos as f32, sin as f32]);
            }
        }
    }
    table
}

fn time_input(sigma: f32, output: &mut [f32]) {
    let half = output.len() / 2;
    let time = round_bf16(round_bf16(sigma) * 1000.);
    for i in 0..half {
        let freq = (-10000.0_f32.ln() * i as f32 / half as f32).exp();
        let (sin, cos) = (time * freq).sin_cos();
        output[i] = round_bf16(cos);
        output[i + half] = round_bf16(sin);
    }
}

fn pack_reference(
    moments: &[f32],
    rows: usize,
    cols: usize,
    mean: &[f32],
    std: &[f32],
    out: &mut Vec<f32>,
) {
    out.reserve(rows * cols * 128);
    for y in 0..rows {
        for x in 0..cols {
            for j in 0..128 {
                let at = ((j / 4 * 2 * rows + 2 * y + j % 4 / 2) * 2 * cols) + 2 * x + j % 2;
                out.push(round_bf16(round_bf16(moments[at] - mean[j]) / std[j]));
            }
        }
    }
}

impl FlowMapModel {
    pub fn open(path: &Path) -> Result<Self> {
        let b: FlowMapBundle =
            serde_json::from_reader(std::fs::File::open(path).map_err(|e| bad(e.to_string()))?)
                .map_err(|e| bad(format!("flow-map bundle: {e}")))?;
        let [w, h] = b.target_size;
        let pixels = u64::from(w) * u64::from(h);
        if b.schema != 1
            || b.pipeline != "flow_map"
            || b.model.is_empty()
            || w == 0
            || h == 0
            || w % 16 != 0
            || h % 16 != 0
            || pixels > 32 * 1024 * 1024
            || !b.shift.is_finite()
            || b.shift <= 0.
            || !b.theta.is_finite()
            || b.theta <= 0.
            || !b.image_rope_scale.is_finite()
            || b.image_rope_scale <= 0.
            || b.axes.iter().any(|&d| d == 0 || d % 2 != 0 || d > 256)
            || b.text_rows == 0
            || b.text_rows > 8192
            || b.latents_mean.len() != 128
            || b.latents_std.len() != 128
            || b.latents_mean.iter().any(|x| !x.is_finite())
            || b.latents_std.iter().any(|x| !x.is_finite() || *x <= 0.)
            || b.prompt.prefix_rows != 0
            || !b.prompt.reference_template.is_empty()
            || b.prompt.template.matches("{}").count() != 1
            || b.prompt
                .padding
                .as_ref()
                .is_none_or(|p| p.multiple == 0 || b.text_rows % p.multiple != 0)
        {
            return Err(bad("invalid packed flow-map bundle"));
        }
        steps_in_range(None, b.default_steps, b.step_range)?;
        let dir = path.parent().unwrap_or(Path::new("."));
        for asset in [&b.language, &b.tokenizer, &b.denoiser, &b.vae_decoder] {
            if !dir.join(asset).is_file() {
                return Err(bad(format!("missing flow-map asset {}", asset.display())));
            }
        }
        let upsampler_policy = b
            .prompt_upsampler
            .as_ref()
            .map(|spec| {
                if spec.model.trim().is_empty()
                    || spec.max_new_tokens == 0
                    || !b.references.is_empty()
                {
                    return Err(bad("invalid text-to-image prompt upsampler binding"));
                }
                let file = std::fs::File::open(dir.join(&spec.system_prompts))
                    .map_err(|e| bad(e.to_string()))?;
                let policies: TextPromptPolicies =
                    serde_json::from_reader(file).map_err(|e| bad(e.to_string()))?;
                if policies.t2i.trim().is_empty()
                    || policies
                        .t2i_bbox
                        .as_ref()
                        .is_some_and(|p| p.trim().is_empty())
                {
                    return Err(bad("empty prompt upsampling policy"));
                }
                Ok(policies)
            })
            .transpose()?;
        let mut reference_rotary = Vec::new();
        let mut reference_pixels = 0u64;
        for (index, reference) in b.references.iter().enumerate() {
            let [w, h] = reference.size;
            reference_pixels = reference_pixels.saturating_add(u64::from(w) * u64::from(h));
            if w < 64
                || h < 64
                || w % 16 != 0
                || h % 16 != 0
                || reference_pixels > 32 * 1024 * 1024
                || !dir.join(&reference.vae_encoder).is_file()
            {
                return Err(bad("invalid flow-map reference encoder or grid"));
            }
            let cols = w as usize / 16;
            reference_rotary.extend(phases(cols * (h as usize / 16), b.axes, b.theta, |row| {
                [
                    0.,
                    (row / cols) as f64 * b.image_rope_scale,
                    (row % cols) as f64 * b.image_rope_scale,
                    -((index + 1) as f64),
                ]
            }));
        }
        let gw = w as usize / 16;
        let n = gw * (h as usize / 16);
        let image_rotary = phases(n, b.axes, b.theta, |i| {
            [
                0.,
                (i / gw) as f64 * b.image_rope_scale,
                (i % gw) as f64 * b.image_rope_scale,
                0.,
            ]
        });
        let text_rotary = phases(b.text_rows, b.axes, b.theta, |i| [0., 0., 0., i as f64]);
        let tokenizer = HfTokenizer::from_file(&dir.join(&b.tokenizer))?;
        Ok(Self {
            bundle: b,
            dir: dir.into(),
            tokenizer,
            image_rotary,
            text_rotary,
            reference_rotary,
            upsampler_policy,
        })
    }

    pub fn steps(&self, requested: Option<usize>) -> Result<usize> {
        steps_in_range(requested, self.bundle.default_steps, self.bundle.step_range)
    }

    pub fn check_prompt(&self, prompt: &str) -> Result<()> {
        let ids = self.bundle.prompt.tokens(&self.tokenizer, prompt, 0);
        let multiple = self.bundle.prompt.padding.as_ref().unwrap().multiple;
        if ids.contains(&self.bundle.prompt.image_token_id)
            || ids.len().div_ceil(multiple) * multiple != self.bundle.text_rows
        {
            return Err(bad(
                "prompt length does not fit the installed flow-map text bucket",
            ));
        }
        Ok(())
    }

    pub fn load_packets(&self) -> Result<FlowMapPackets> {
        let load = |path, role| {
            ForwardPacket::load_streamed_cuda_on(
                &self.dir.join(path),
                role,
                crate::exec::flow_match::image_device(),
            )
        };
        let mut paths = Vec::new();
        let mut encoders = Vec::new();
        let mut reference_encoders = Vec::new();
        for reference in &self.bundle.references {
            let index = match paths
                .iter()
                .position(|&path| path == &reference.vae_encoder)
            {
                Some(i) => i,
                None => {
                    paths.push(&reference.vae_encoder);
                    encoders.push(load(&reference.vae_encoder, "image.vae.encode")?);
                    encoders.len() - 1
                }
            };
            reference_encoders.push(index);
        }
        Ok(FlowMapPackets {
            encoders,
            reference_encoders,
            language: load(&self.bundle.language, "image.language")?,
            denoiser: load(&self.bundle.denoiser, "image.denoiser")?,
            decoder: load(&self.bundle.vae_decoder, "image.vae.decode")?,
        })
    }

    pub fn generate(
        &self,
        packets: &mut FlowMapPackets,
        prompt: &str,
        steps: usize,
        seed: u64,
    ) -> Result<image::RgbImage> {
        self.generate_with_references(packets, prompt, steps, seed, &[])
    }

    pub fn generate_with_references(
        &self,
        packets: &mut FlowMapPackets,
        prompt: &str,
        steps: usize,
        seed: u64,
        references: &[media::Rgb],
    ) -> Result<image::RgbImage> {
        let [w, h] = self.bundle.target_size;
        let mut latent = noise_bf16(w as usize / 16 * (h as usize / 16) * 128, seed);
        self.generate_from_noise_with_references(packets, prompt, steps, &mut latent, references)
    }

    pub fn generate_from_noise(
        &self,
        packets: &mut FlowMapPackets,
        prompt: &str,
        steps: usize,
        latent: &mut [f32],
    ) -> Result<image::RgbImage> {
        self.generate_from_noise_with_references(packets, prompt, steps, latent, &[])
    }

    pub fn generate_from_noise_with_references(
        &self,
        packets: &mut FlowMapPackets,
        prompt: &str,
        steps: usize,
        latent: &mut [f32],
        references: &[media::Rgb],
    ) -> Result<image::RgbImage> {
        self.check_prompt(prompt)?;
        self.steps(Some(steps))?;
        if self.bundle.references.len() != references.len()
            || references
                .iter()
                .zip(&self.bundle.references)
                .any(|(image, profile)| [image.width, image.height] != profile.size)
        {
            return Err(bad(
                "reference count or dimensions do not fit the installed flow-map profile",
            ));
        }
        let b = &self.bundle;
        let [w, h] = b.target_size;
        let (gw, gh) = (w as usize / 16, h as usize / 16);
        if latent.len() != gw * gh * 128 {
            return Err(bad("incorrect packed latent dimensions"));
        }
        crate::exec::flow_match::image_stage("condition")?;
        let mut conditioning = Vec::new();
        for (i, image) in references.iter().enumerate() {
            let [w, h] = b.references[i].size;
            let encoder = &mut packets.encoders[packets.reference_encoders[i]];
            let input = media::vae_rgb_input(image, w, h).map_err(bad)?;
            let cols = w as usize / 16;
            let rows = h as usize / 16;
            if encoder.output_bytes() != rows * cols * 128 * 2 * 4 {
                return Err(bad(
                    "flow-map reference posterior dimensions disagree with the installed encoder",
                ));
            }
            let mut moments = vec![0f32; encoder.output_bytes() / 4];
            encoder.run(
                bytemuck::cast_slice(&input),
                bytemuck::cast_slice_mut(&mut moments),
            )?;
            pack_reference(
                &moments,
                rows,
                cols,
                &b.latents_mean,
                &b.latents_std,
                &mut conditioning,
            );
        }
        let embeds = b
            .prompt
            .encode(&mut packets.language, &self.tokenizer, prompt, &[])?;
        {
            let dit = &mut packets.denoiser;
            let plan = dit.pipeline();
            let xt = plan.tensor("hidden_states")?;
            let t = plan.tensor("timestep_proj")?;
            let goal = plan.tensor("target_timestep_proj")?;
            let out = plan.tensor("sample")?;
            let fixed = [
                ("encoder_hidden_states", embeds.as_slice()),
                ("image_rotary_emb", &self.image_rotary),
                ("txt_rotary_emb", &self.text_rotary),
            ];
            let mut writes = Vec::new();
            let reference_inputs = [
                ("image_cond_hidden_states", conditioning.as_slice()),
                ("image_cond_rotary_emb", self.reference_rotary.as_slice()),
            ];
            for (role, data) in fixed.into_iter().chain(
                reference_inputs
                    .into_iter()
                    .filter(|_| !references.is_empty()),
            ) {
                let tensor = plan.tensor(role)?;
                if tensor.bytes != std::mem::size_of_val(data) {
                    return Err(bad(format!("incompatible flow-map {role} geometry")));
                }
                writes.push(PacketWrite {
                    tensor,
                    offset: 0,
                    data: PacketData::Host(bytemuck::cast_slice(data)),
                });
            }
            let programs = plan.program_sequence("forward")?;
            if xt.bytes != std::mem::size_of_val(latent)
                || out.bytes != xt.bytes
                || t.bytes != 2 * goal.bytes
                || goal.bytes == 0
                || goal.bytes % 8 != 0
            {
                return Err(bad("incompatible flow-map timestep or latent geometry"));
            }
            let mut time = vec![0.; t.bytes / 4];
            let mut target_time = vec![0.; goal.bytes / 4];
            let mid = target_time.len();
            time_input(0., &mut time[mid..]);
            let mut pred = Vec::new();
            let mut resident = false;
            let rt = dit.runtime_mut();
            rt.begin_execution()?;
            let result = (|| {
                rt.write_tensors(&writes)?;
                let shifted = |i: usize| {
                    let s = ((steps - i) as f64 / steps as f64) as f32;
                    b.shift * s / (1. + (b.shift - 1.) * s)
                };
                for i in 0..steps {
                    crate::exec::flow_match::image_stage("denoise")?;
                    let (sigma, next) = (shifted(i), shifted(i + 1));
                    time_input(sigma, &mut time[..mid]);
                    time_input(next, &mut target_time);
                    let inputs = [
                        PacketWrite {
                            tensor: xt,
                            offset: 0,
                            data: PacketData::Host(bytemuck::cast_slice(latent)),
                        },
                        PacketWrite {
                            tensor: t,
                            offset: 0,
                            data: PacketData::Host(bytemuck::cast_slice(&time)),
                        },
                        PacketWrite {
                            tensor: goal,
                            offset: 0,
                            data: PacketData::Host(bytemuck::cast_slice(&target_time)),
                        },
                    ];
                    rt.write_tensors(&inputs[usize::from(resident)..])?;
                    rt.run_sequence(&programs)?;
                    let updated = match rt.cuda_packet() {
                        Some(cuda) => cuda.flow_euler_step(xt, out, next - sigma)?,
                        None => false,
                    };
                    if !updated {
                        if resident {
                            rt.read_tensor(xt, bytemuck::cast_slice_mut(latent))?;
                        }
                        pred.resize(latent.len(), 0.);
                        rt.read_tensor(out, bytemuck::cast_slice_mut(&mut pred))?;
                        crate::exec::flow_match::euler_step(latent, &pred, next - sigma);
                    }
                    resident = updated;
                }
                if resident {
                    rt.read_tensor(xt, bytemuck::cast_slice_mut(latent))?;
                }
                Ok(())
            })();
            result.and(rt.end_execution())?;
        }
        crate::exec::flow_match::image_stage("decode")?;
        let mut raw = vec![0.; latent.len()];
        for (token, row) in latent.chunks_exact(128).enumerate() {
            let (y, x) = (token / gw, token % gw);
            for (j, &value) in row.iter().enumerate() {
                let dest = ((j / 4 * 2 * gh + 2 * y + j % 4 / 2) * 2 * gw) + 2 * x + j % 2;
                raw[dest] = round_bf16(round_bf16(value * b.latents_std[j]) + b.latents_mean[j]);
            }
        }
        let decoder = &mut packets.decoder;
        let mut pixels = vec![0.; decoder.output_bytes() / 4];
        decoder.run(
            bytemuck::cast_slice(&raw),
            bytemuck::cast_slice_mut(&mut pixels),
        )?;
        media::vae_rgb_output(&pixels, w, h).map_err(bad)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reference_patches_normalize_each_packed_channel_and_preserve_image_order() {
        let mut posterior: Vec<f32> = (0..256).map(|j| j as f32).collect();
        posterior.extend_from_slice(&[f32::NAN; 256]);
        let mean: Vec<f32> = (0..128).map(|j| j as f32).collect();
        let mut output = vec![17.];
        pack_reference(&posterior, 1, 2, &mean, &[2.; 128], &mut output);
        assert_eq!(output[0], 17.);
        for (x, row) in output[1..].chunks_exact(128).enumerate() {
            for (j, &value) in row.iter().enumerate() {
                let input = j / 4 * 8 + j % 4 / 2 * 4 + x * 2 + j % 2;
                assert_eq!(value, (input as f32 - j as f32) / 2.);
            }
        }
    }
}
