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
    pub prompt: ImagePrompt,
    pub shift: f32,
    pub axes: [usize; 4],
    pub theta: f64,
    pub image_rope_scale: f64,
    pub latents_mean: Vec<f32>,
    pub latents_std: Vec<f32>,
}

pub struct FlowMapModel {
    pub bundle: FlowMapBundle,
    dir: PathBuf,
    tokenizer: HfTokenizer,
    image_rotary: Vec<f32>,
    text_rotary: Vec<f32>,
}

pub struct FlowMapPackets {
    language: ForwardPacket,
    denoiser: ForwardPacket,
    decoder: ForwardPacket,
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
        let load = |path, role| ForwardPacket::load_streamed_cuda(&self.dir.join(path), role);
        Ok(FlowMapPackets {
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
        let [w, h] = self.bundle.target_size;
        let mut latent = noise_bf16(w as usize / 16 * (h as usize / 16) * 128, seed);
        self.generate_from_noise(packets, prompt, steps, &mut latent)
    }

    pub fn generate_from_noise(
        &self,
        packets: &mut FlowMapPackets,
        prompt: &str,
        steps: usize,
        latent: &mut [f32],
    ) -> Result<image::RgbImage> {
        self.check_prompt(prompt)?;
        self.steps(Some(steps))?;
        let b = &self.bundle;
        let [w, h] = b.target_size;
        let (gw, gh) = (w as usize / 16, h as usize / 16);
        if latent.len() != gw * gh * 128 {
            return Err(bad("incorrect packed latent dimensions"));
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
            for (role, data) in fixed {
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
