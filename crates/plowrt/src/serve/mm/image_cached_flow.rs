//! Text-to-image Euler sampling with one prefix-KV extraction per prompt.
#[path = "image_cached_reference.rs"]
mod reference;
pub use reference::ReferenceProfile;

use super::{
    encoder::round_bf16,
    image_edit::{legacy_step_range, steps_in_range},
    image_prompt::{noise_bf16, ImagePrompt},
    media,
};
use crate::exec::{
    flow_match::{euler_step, packed_rotary},
    packet_runtime::{
        ForwardPacket, ImagePrefixStage, PacketBuffer, PacketData, PacketTensor, PacketWrite,
        ScopedForwardPacket,
    },
};
use crate::text::tokenizer::HfTokenizer;
use crate::{Result, RuntimeError};
use std::path::{Path, PathBuf};

fn bad(message: impl Into<String>) -> RuntimeError {
    RuntimeError::Rejected(message.into())
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CachedFlowBundle {
    pub schema: u32,
    pub pipeline: String,
    pub model: String,
    pub target_size: [u32; 2],
    pub text_rows: usize,
    pub default_steps: usize,
    #[serde(default = "legacy_step_range")]
    pub step_range: [usize; 2],
    pub sample_sigmas: Vec<f32>,
    pub axes: [u32; 3],
    pub theta: f32,
    pub tokenizer: PathBuf,
    pub language: PathBuf,
    pub denoiser: PathBuf,
    pub cached_denoiser: PathBuf,
    pub vae_decoder: PathBuf,
    #[serde(default)]
    pub reference: Option<ReferenceProfile>,
    pub prompt: ImagePrompt,
    pub latents_mean: Vec<f32>,
    pub latents_std: Vec<f32>,
}

pub struct CachedFlowModel {
    pub bundle: CachedFlowBundle,
    tokenizer: HfTokenizer,
    dir: PathBuf,
}

#[derive(Clone, Copy)]
struct DeferredMask {
    tensor: PacketTensor,
    target_rows: usize,
    text_capacity: usize,
}

struct Denoiser {
    packet: ForwardPacket,
    latent: PacketTensor,
    time: PacketTensor,
    sample: PacketTensor,
    prefix: Vec<PacketTensor>,
    forward: Vec<usize>,
    full_prefix: Option<(usize, Vec<usize>)>,
    compact_prefix: Option<ImagePrefixStage>,
    positioned_rows: Option<(usize, Vec<usize>)>,
    latent_offset: usize,
    implicit_mask_rows: Option<usize>,
    deferred_mask: Option<DeferredMask>,
}

fn write<T: bytemuck::Pod>(tensor: PacketTensor, values: &[T]) -> PacketWrite<'_> {
    PacketWrite {
        tensor,
        offset: 0,
        data: PacketData::Host(bytemuck::cast_slice(values)),
    }
}

fn tensor(packet: &ForwardPacket, name: &str, elements: usize) -> Result<PacketTensor> {
    let t = packet.pipeline().tensor(name)?;
    if t.bytes != elements * 4 {
        return Err(bad(format!(
            "invalid Turbo {name} extent, expected {elements} elements"
        )));
    }
    Ok(t)
}

impl Denoiser {
    fn bind(packet: ForwardPacket, mode: &str, n: usize, text: usize, refs: usize) -> Result<Self> {
        if packet.pipeline().string("prefix_mode")? != mode {
            return Err(bad(format!("expected {mode} denoiser")));
        }
        let rows = if mode == "extract" {
            n + text + refs
        } else {
            n
        };
        tensor(&packet, "joint_row_indices", rows)?;
        tensor(&packet, "rotary_emb", rows * 128)?;
        let prefix = packet.pipeline().tensor_sequence("prefix_kv")?;
        if prefix.len() != 32
            || prefix
                .iter()
                .any(|t| t.bytes != (text + refs) * 2 * 4096 * 4)
        {
            return Err(bad("invalid Turbo prefix KV geometry"));
        }
        if mode == "extract" {
            tensor(&packet, "block_attention_bias", rows * rows)?;
            tensor(&packet, "encoder_hidden_states", text * 4096)?;
        }
        let latent_offset = if mode == "extract" { refs * 64 * 4 } else { 0 };
        let latent = tensor(&packet, "hidden_states", n * 64 + latent_offset / 4)?;
        let sample = tensor(&packet, "sample", n * 64)?;
        let time = tensor(&packet, "timestep_proj", 512)?;
        let forward = packet.pipeline().program_sequence("forward")?;
        let full_role = match mode {
            "reuse"
                if packet.optional_parameter("full_prefix_rows") == Some((text + refs) as u64) =>
            {
                Some("forward_full_prefix")
            }
            "extract"
                if packet.optional_parameter("block_causal_text_rows") == Some(text as u64)
                    && packet.optional_parameter("block_causal_reference_rows") == Some(0) =>
            {
                Some("forward_text_ref_target")
            }
            _ => None,
        };
        let full_prefix = full_role
            .map(|role| packet.pipeline().program_sequence(role).map(|p| (text, p)))
            .transpose()?;
        let implicit_mask_rows = (full_role == Some("forward_text_ref_target")
            && packet.optional_parameter("block_causal_implicit_mask") == Some(1))
        .then_some(text);
        let compact_prefix = full_role
            .filter(|_| refs == 0)
            .and_then(|role| packet.pipeline().image_prefix_stage(role))
            .filter(|&(_, capacity)| capacity as usize == text)
            .map(|(stage, _)| stage);
        let mut result = Self {
            packet,
            latent,
            sample,
            time,
            forward,
            full_prefix,
            compact_prefix,
            positioned_rows: None,
            latent_offset,
            implicit_mask_rows,
            deferred_mask: None,
            prefix,
        };
        let order: Vec<u32> = (0..rows as u32).collect();
        result
            .packet
            .write("joint_row_indices", bytemuck::cast_slice(&order))?;
        Ok(result)
    }

    fn predict(
        &mut self,
        active: usize,
        latent: &mut [f32],
        time: &[f32],
        out: &mut [f32],
        update: Option<(bool, f32)>,
    ) -> Result<bool> {
        let rt = self.packet.runtime_mut();
        let resident = update.is_some_and(|(resident, _)| resident);
        let mut inputs = [write(self.latent, latent), write(self.time, time)];
        inputs[0].offset = self.latent_offset;
        rt.write_tensors(&inputs[usize::from(resident)..])?;
        let mut dispatched = false;
        if let Some((capacity, sequence)) = &self.full_prefix {
            if active == *capacity {
                rt.run_sequence(sequence)?;
                dispatched = true;
            } else if let Some(stage) = self.compact_prefix {
                dispatched =
                    rt.try_run_image_prefix(sequence, stage, *capacity as u32, active as u32)?;
            }
        }
        if !dispatched {
            if let Some(mask) = self.deferred_mask {
                let bias = prefix_bias(mask.target_rows, mask.text_capacity, active);
                rt.write_tensor(mask.tensor, bytemuck::cast_slice(&bias))?;
                self.deferred_mask = None;
            }
            rt.run_sequence(&self.forward)?;
        }
        if let Some((_, delta)) = update {
            if let Some(cuda) = rt.cuda_packet() {
                if cuda.flow_euler_step(self.latent, self.sample, delta)? {
                    return Ok(true);
                }
            }
            if resident {
                rt.read_tensor(self.latent, bytemuck::cast_slice_mut(latent))?;
            }
        }
        rt.read_tensor(self.sample, bytemuck::cast_slice_mut(out))?;
        Ok(false)
    }

    fn capture_prefix(&mut self) -> Result<Vec<PacketBuffer>> {
        self.packet.runtime_mut().snapshot_tensors(&self.prefix)
    }

    fn install_prefix(&mut self, prefix: &[PacketBuffer]) -> Result<()> {
        let writes: Vec<_> = self
            .prefix
            .iter()
            .copied()
            .zip(prefix)
            .map(|(tensor, buffer)| PacketWrite {
                tensor,
                offset: 0,
                data: PacketData::Buffer(buffer),
            })
            .collect();
        self.packet.runtime_mut().write_tensors(&writes)
    }
}

pub struct CachedFlowPackets {
    language: ForwardPacket,
    extract: Denoiser,
    reuse: Denoiser,
    decoder: ScopedForwardPacket,
    reference: Option<reference::ReferencePackets>,
}

struct Condition {
    embeddings: Vec<f32>,
    active: usize,
    prefix: Vec<PacketBuffer>,
    prediction: Vec<f32>,
    rotary: Option<(Vec<f32>, Vec<f32>)>,
    bias: Option<Vec<f32>>,
    slots: Vec<usize>,
    joint_indices: Option<Vec<u32>>,
}

impl Condition {
    fn position(&mut self, stage: &mut Denoiser, b: &CachedFlowBundle, cached: bool) -> Result<()> {
        if stage
            .positioned_rows
            .as_ref()
            .is_some_and(|(active, slots)| *active == self.active && *slots == self.slots)
        {
            return Ok(());
        }
        stage.positioned_rows = None;
        let [w, h] = b.target_size;
        let n = (w / 16) as usize * (h / 16) as usize;
        if self.rotary.is_none() && !self.slots.is_empty() {
            let joint = reference::layout(
                b,
                b.reference
                    .as_ref()
                    .ok_or_else(|| bad("missing Turbo reference profile"))?,
                self.active,
                &self.slots,
            )?;
            self.rotary = Some((joint.image, joint.joint));
            self.bias = Some(joint.bias);
            self.joint_indices = Some(joint.indices);
        }
        if self.rotary.is_none() {
            let (image, mut joint) = packed_rotary(
                &[[h / 16, w / 16]],
                b.text_rows as u32,
                b.axes,
                b.theta,
                self.active as u32,
                0,
            )?;
            joint.extend_from_slice(&image);
            self.rotary = Some((image, joint));
        }
        let (image, joint) = self.rotary.as_ref().unwrap();
        let plan = stage.packet.pipeline();
        let rope = plan.tensor("rotary_emb")?;
        let count =
            [(self.active + b.reference.as_ref().map_or(0, ReferenceProfile::total_rows)) as u32];
        let mut writes = Vec::with_capacity(2);
        let mut deferred_mask = None;
        if cached {
            writes.push(write(rope, image));
            if let Some(t) = plan.optional_tensor("prefix_rows") {
                writes.push(write(t, &count));
            }
        } else {
            writes.push(write(rope, joint));
            if let Some(order) = &self.joint_indices {
                writes.push(write(plan.tensor("joint_row_indices")?, order));
            }
            if stage.implicit_mask_rows != Some(self.active) {
                let tensor = plan.tensor("block_attention_bias")?;
                if stage.compact_prefix == Some(ImagePrefixStage::Extract) {
                    deferred_mask = Some(DeferredMask {
                        tensor,
                        target_rows: n,
                        text_capacity: b.text_rows,
                    });
                } else {
                    let bias = self
                        .bias
                        .get_or_insert_with(|| prefix_bias(n, b.text_rows, self.active));
                    writes.push(write(tensor, bias));
                }
            }
        }
        stage.packet.runtime_mut().write_tensors(&writes)?;
        stage.deferred_mask = deferred_mask;
        stage.positioned_rows = Some((self.active, self.slots.clone()));
        Ok(())
    }
}

fn sigmas(steps: usize, publisher: &[f32]) -> Vec<f32> {
    let mut s = if steps == publisher.len() {
        publisher.to_vec()
    } else {
        (0..steps)
            .map(|i| ((steps - i) as f64 / steps as f64) as f32)
            .collect()
    };
    s.push(0.);
    s
}

fn time_input(sigma: f32, frequencies: &[f32; 128], out: &mut [f32; 512]) {
    let time = 1000. * round_bf16(round_bf16(sigma * 1000.) / 1000.);
    for (i, f) in frequencies.iter().enumerate() {
        let (sin, cos) = (time * f).sin_cos();
        out[i] = round_bf16(cos);
        out[i + 128] = round_bf16(sin);
    }
}

fn apply_guidance(positive: &mut [f32], negative: &[f32], scale: f32) {
    for (p, &n) in positive.iter_mut().zip(negative) {
        *p = round_bf16(n + round_bf16(scale * round_bf16(*p - n)));
    }
}

fn prefix_bias(n: usize, text: usize, active: usize) -> Vec<f32> {
    let total = text + n;
    let mut bias = vec![0.; total * total];
    for (i, row) in bias.chunks_exact_mut(total).enumerate() {
        if i < text {
            row[(i + 1).min(active)..].fill(f32::NEG_INFINITY);
        } else {
            row[active..text].fill(f32::NEG_INFINITY);
        }
    }
    bias
}

impl CachedFlowModel {
    pub fn open(path: &Path) -> Result<Self> {
        let mut b: CachedFlowBundle =
            serde_json::from_reader(std::fs::File::open(path).map_err(|e| bad(e.to_string()))?)
                .map_err(|e| bad(format!("cached-flow bundle: {e}")))?;
        let [w, h] = b.target_size;
        let total = (u64::from(w / 16) * u64::from(h / 16)).saturating_add(b.text_rows as u64);
        if b.schema != 1
            || b.pipeline != "cached_flow"
            || b.model.is_empty()
            || w == 0
            || h == 0
            || w % 32 != 0
            || h % 32 != 0
            || total > 65535
            || b.text_rows == 0
            || b.text_rows >= 8192
            || b.axes != [16, 56, 56]
            || !b.theta.is_finite()
            || b.theta <= 0.
            || b.sample_sigmas.first() != Some(&1.)
            || b.sample_sigmas.iter().any(|s| !s.is_finite() || *s <= 0.)
            || b.sample_sigmas.windows(2).any(|s| s[0] <= s[1])
            || b.prompt.padding.is_some()
            || b.prompt.template.matches("{}").count() != 1
            || b.prompt.reference_template.is_empty() == b.reference.is_some()
            || b.latents_mean.len() != 64
            || b.latents_std.len() != 64
            || b.latents_mean.iter().any(|v| !v.is_finite())
            || b.latents_std.iter().any(|v| !v.is_finite() || *v <= 0.)
        {
            return Err(bad("invalid Turbo cached-flow bundle"));
        }
        steps_in_range(None, b.default_steps, b.step_range)?;
        for x in b.latents_std.iter_mut().chain(&mut b.latents_mean) {
            *x = round_bf16(*x);
        }
        let dir = path.parent().unwrap_or(Path::new("."));
        for p in [
            &b.tokenizer,
            &b.language,
            &b.denoiser,
            &b.cached_denoiser,
            &b.vae_decoder,
        ] {
            if !dir.join(p).is_file() {
                return Err(bad(format!("missing Turbo asset {}", p.display())));
            }
        }
        if let Some(reference) = &b.reference {
            reference.validate(dir)?;
            if total + reference.total_rows() as u64 > 65535 {
                return Err(bad("Turbo reference sequence is too large"));
            }
        }
        let tokenizer = HfTokenizer::from_file(&dir.join(&b.tokenizer))?;
        Ok(Self {
            bundle: b,
            tokenizer,
            dir: dir.into(),
        })
    }

    pub fn reference_count(&self) -> usize {
        self.bundle.reference.as_ref().map_or(0, |r| r.count)
    }

    pub fn reference_sizes(&self) -> impl Iterator<Item = [u32; 2]> + '_ {
        self.bundle
            .reference
            .iter()
            .flat_map(|r| std::iter::repeat_n(r.reference_size, r.count))
    }

    pub fn steps(&self, requested: Option<usize>) -> Result<usize> {
        steps_in_range(requested, self.bundle.default_steps, self.bundle.step_range)
    }

    pub fn check_prompt(&self, prompt: &str) -> Result<()> {
        let b = &self.bundle;
        let images = self.reference_count();
        let ids = b.prompt.tokens(&self.tokenizer, prompt, images);
        if ids
            .iter()
            .filter(|&&id| id == b.prompt.image_token_id)
            .count()
            != images
            || ids
                .len()
                .checked_sub(b.prompt.prefix_rows + images)
                .is_none_or(|n| n == 0 || n > b.text_rows)
        {
            return Err(bad(
                "prompt exceeds the Turbo text bucket or contains an image slot",
            ));
        }
        Ok(())
    }

    pub fn load_packets(&self) -> Result<CachedFlowPackets> {
        let b = &self.bundle;
        let n = (b.target_size[0] / 16) as usize * (b.target_size[1] / 16) as usize;
        let language = ForwardPacket::load_streamed_cuda_on(
            &self.dir.join(&b.language),
            "image.language",
            crate::exec::flow_match::image_device(),
        )?;
        let refs = b.reference.as_ref().map_or(0, ReferenceProfile::total_rows);
        let paths = [
            self.dir.join(&b.denoiser),
            self.dir.join(&b.cached_denoiser),
        ];
        let device = crate::exec::flow_match::image_device();
        #[cfg(feature = "cuda")]
        let [extract, reuse] =
            crate::exec::gpu::packet_exec::CudaPacketRuntime::load_image_denoiser_pair(
                paths.each_ref().map(PathBuf::as_path),
                device,
            )?;
        #[cfg(not(feature = "cuda"))]
        let [extract, reuse] = {
            let load =
                |path: &Path| ForwardPacket::load_streamed_cuda_on(path, "image.denoiser", device);
            [load(&paths[0])?, load(&paths[1])?]
        };
        let extract = Denoiser::bind(extract, "extract", n, b.text_rows, refs)?;
        let reuse = Denoiser::bind(reuse, "reuse", n, b.text_rows, refs)?;
        let decoder = ScopedForwardPacket::load_cuda(
            &self.dir.join(&b.vae_decoder),
            "image.vae.decode",
            crate::exec::flow_match::image_device(),
        )?;
        if decoder.input_bytes() != n * 64 * 4 || decoder.output_bytes() != n * 256 * 4 * 4 {
            return Err(bad("invalid Turbo VAE decoder geometry"));
        }
        Ok(CachedFlowPackets {
            language,
            extract,
            reuse,
            decoder,
            reference: b
                .reference
                .as_ref()
                .map(|r| reference::ReferencePackets::load(&self.dir, r))
                .transpose()?,
        })
    }

    pub fn generate(
        &self,
        packets: &mut CachedFlowPackets,
        prompt: &str,
        steps: usize,
        seed: u64,
    ) -> Result<image::RgbaImage> {
        self.generate_guided(packets, prompt, None, steps, 1.0, seed)
    }

    pub fn generate_guided(
        &self,
        packets: &mut CachedFlowPackets,
        prompt: &str,
        negative: Option<&str>,
        steps: usize,
        guidance: f32,
        seed: u64,
    ) -> Result<image::RgbaImage> {
        let [w, h] = self.bundle.target_size;
        let mut latent = noise_bf16((w / 16) as usize * (h / 16) as usize * 64, seed);
        self.generate_guided_from_noise(packets, prompt, negative, steps, guidance, &mut latent)
    }

    pub fn generate_from_noise(
        &self,
        packets: &mut CachedFlowPackets,
        prompt: &str,
        steps: usize,
        latent: &mut [f32],
    ) -> Result<image::RgbaImage> {
        self.generate_guided_from_noise(packets, prompt, None, steps, 1.0, latent)
    }

    pub fn generate_guided_from_noise(
        &self,
        packets: &mut CachedFlowPackets,
        prompt: &str,
        negative: Option<&str>,
        steps: usize,
        guidance: f32,
        latent: &mut [f32],
    ) -> Result<image::RgbaImage> {
        self.generate_reference_from_noise(packets, None, prompt, negative, steps, guidance, latent)
    }

    pub fn generate_reference_guided(
        &self,
        packets: &mut CachedFlowPackets,
        image: &image::RgbaImage,
        prompt: &str,
        negative: Option<&str>,
        steps: usize,
        guidance: f32,
        seed: u64,
    ) -> Result<image::RgbaImage> {
        self.generate_references_guided(
            packets,
            std::slice::from_ref(image),
            prompt,
            negative,
            steps,
            guidance,
            seed,
        )
    }

    pub fn generate_references_guided(
        &self,
        packets: &mut CachedFlowPackets,
        images: &[image::RgbaImage],
        prompt: &str,
        negative: Option<&str>,
        steps: usize,
        guidance: f32,
        seed: u64,
    ) -> Result<image::RgbaImage> {
        let [w, h] = self.bundle.target_size;
        let mut latent = noise_bf16((w / 16) as usize * (h / 16) as usize * 64, seed);
        self.generate_references_from_noise(
            packets,
            images,
            prompt,
            negative,
            steps,
            guidance,
            &mut latent,
        )
    }

    pub fn generate_reference_from_noise(
        &self,
        packets: &mut CachedFlowPackets,
        image: Option<&image::RgbaImage>,
        prompt: &str,
        negative: Option<&str>,
        steps: usize,
        guidance: f32,
        latent: &mut [f32],
    ) -> Result<image::RgbaImage> {
        self.generate_references_from_noise(
            packets,
            image.map_or(&[][..], std::slice::from_ref),
            prompt,
            negative,
            steps,
            guidance,
            latent,
        )
    }

    pub fn generate_references_from_noise(
        &self,
        packets: &mut CachedFlowPackets,
        images: &[image::RgbaImage],
        prompt: &str,
        negative: Option<&str>,
        steps: usize,
        guidance: f32,
        latent: &mut [f32],
    ) -> Result<image::RgbaImage> {
        self.steps(Some(steps))?;
        if !guidance.is_finite() {
            return Err(bad("Turbo true CFG scale must be finite"));
        }
        let negative = negative.filter(|_| guidance > 1.0);
        let b = &self.bundle;
        let [w, h] = b.target_size;
        let n = (w / 16) as usize * (h / 16) as usize;
        if latent.len() != n * 64 {
            return Err(bad("wrong Turbo latent extent"));
        }
        crate::exec::flow_match::image_stage("condition")?;
        if images.len() != self.reference_count()
            || packets.reference.is_some() != b.reference.is_some()
        {
            return Err(bad(
                "reference count does not match the installed Turbo profile",
            ));
        }
        let mut encoded = Vec::with_capacity(images.len());
        if let (Some(p), Some(profile)) = (&mut packets.reference, &b.reference) {
            let mut offset = 0;
            for image in images {
                let item = p.encode(profile, image, b)?;
                let stage = &mut packets.extract;
                let bytes = bytemuck::cast_slice(&item.latents);
                stage
                    .packet
                    .runtime_mut()
                    .write_tensor_at(stage.latent, offset, bytes)?;
                offset += bytes.len();
                encoded.push(item);
            }
        }
        let mut passes = Vec::with_capacity(2);
        for text in std::iter::once(prompt).chain(negative) {
            self.check_prompt(text)?;
            let (embeddings, slots) = if encoded.is_empty() {
                (
                    b.prompt
                        .encode(&mut packets.language, &self.tokenizer, text, &[])?,
                    Vec::new(),
                )
            } else {
                let ids = b.prompt.tokens(&self.tokenizer, text, encoded.len());
                let slots = ids
                    .iter()
                    .enumerate()
                    .filter(|(_, id)| **id == b.prompt.image_token_id)
                    .enumerate()
                    .map(|(earlier, (index, _))| {
                        index
                            .checked_sub(b.prompt.prefix_rows + earlier)
                            .ok_or_else(|| bad("image placeholder precedes the Turbo prefix"))
                    })
                    .collect::<Result<Vec<_>>>()?;
                let visual = encoded.iter().map(|r| r.vision()).collect::<Vec<_>>();
                let deep = std::array::from_fn::<_, 3, _>(|i| {
                    encoded.iter().map(|r| r.deepstack[i].as_slice()).collect()
                });
                let mut rows = b.prompt.encode_with_deepstack(
                    &mut packets.language,
                    &self.tokenizer,
                    text,
                    &visual,
                    &deep,
                )?;
                let mut read = 0;
                let mut write = 0;
                for (&slot, item) in slots.iter().zip(&encoded) {
                    let stop = slot * 4096;
                    let next = read + stop - write;
                    if next + item.rows.len() > rows.len() {
                        return Err(bad("Turbo visual slots exceed language rows"));
                    }
                    rows.copy_within(read..next, write);
                    read = next + item.rows.len();
                    write = stop;
                }
                let retained = write + rows.len() - read;
                rows.copy_within(read.., write);
                rows.truncate(retained);
                (rows, slots)
            };
            let active = embeddings.len() / 4096;
            if active == 0 || active > b.text_rows || embeddings.len() % 4096 != 0 {
                return Err(bad("invalid Turbo text embedding extent"));
            }
            passes.push(Condition {
                embeddings,
                active,
                prefix: Vec::new(),
                prediction: vec![0.; latent.len()],
                rotary: None,
                bias: None,
                slots,
                joint_indices: None,
            });
        }
        let text = packets
            .extract
            .packet
            .pipeline()
            .tensor("encoder_hidden_states")?;
        let variable_prefix = packets
            .reuse
            .packet
            .pipeline()
            .optional_tensor("prefix_rows")
            .is_some();
        let schedule = sigmas(steps, &b.sample_sigmas);
        let frequencies = std::array::from_fn(|i| (-10000.0_f32.ln() * i as f32 / 128.).exp());
        let mut time = [0.; 512];
        time[256..384].fill(1.);
        let mut installed_text = None;
        let mut installed_cache = None;
        let mut resident = false;
        let count = passes.len();
        for (step, pair) in schedule.windows(2).enumerate() {
            crate::exec::flow_match::image_stage(if step == 0 { "extract" } else { "denoise" })?;
            time_input(pair[0], &frequencies, &mut time);
            // Alternating polarity lets the first pass reuse the previous step's installed prefix.
            for k in 0..count {
                let polarity = (step + k) % count;
                let pass = &mut passes[polarity];
                let cached = pass.active == b.text_rows || variable_prefix;
                if step == 0 || !cached {
                    pass.position(&mut packets.extract, b, false)?;
                    if installed_text != Some(polarity) {
                        packets.extract.packet.runtime_mut().write_tensor_at(
                            text,
                            0,
                            bytemuck::cast_slice(&pass.embeddings),
                        )?;
                        installed_text = Some(polarity);
                    }
                    packets.extract.predict(
                        pass.active,
                        latent,
                        &time,
                        &mut pass.prediction,
                        None,
                    )?;
                    if step == 0 && steps > 1 && cached {
                        if count == 1 {
                            pass.position(&mut packets.reuse, b, true)?;
                            packets.extract.packet.copy_tensors_to(
                                &packets.extract.prefix,
                                &mut packets.reuse.packet,
                                &packets.reuse.prefix,
                            )?;
                            installed_cache = Some(polarity);
                        } else {
                            pass.prefix = packets.extract.capture_prefix()?;
                        }
                    }
                } else {
                    if installed_cache != Some(polarity) {
                        pass.position(&mut packets.reuse, b, true)?;
                        packets.reuse.install_prefix(&pass.prefix)?;
                        installed_cache = Some(polarity);
                    }
                    resident = packets.reuse.predict(
                        pass.active,
                        latent,
                        &time,
                        &mut pass.prediction,
                        (count == 1).then_some((resident, pair[1] - pair[0])),
                    )?;
                }
            }
            if resident {
                continue;
            }
            let (pos, neg) = passes.split_first_mut().unwrap();
            if let Some(other) = neg.first() {
                apply_guidance(&mut pos.prediction, &other.prediction, guidance);
            }
            euler_step(latent, &pos.prediction, pair[1] - pair[0]);
        }
        if resident {
            let stage = &mut packets.reuse;
            stage
                .packet
                .runtime_mut()
                .read_tensor(stage.latent, bytemuck::cast_slice_mut(latent))?;
        }
        crate::exec::flow_match::image_stage("decode")?;
        let mut chw = vec![0.; latent.len()];
        for (row, values) in latent.chunks_exact(64).enumerate() {
            for (c, &v) in values.iter().enumerate() {
                chw[c * n + row] = round_bf16(round_bf16(v * b.latents_std[c]) + b.latents_mean[c]);
            }
        }
        let mut pixels = vec![0.; packets.decoder.output_bytes() / 4];
        packets.decoder.run(
            bytemuck::cast_slice(&chw),
            bytemuck::cast_slice_mut(&mut pixels),
        )?;
        media::vae_rgba_output(&pixels, w, h).map_err(bad)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn publisher_schedule_override_and_timestep_projection() {
        let publisher = [
            1., 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568,
        ];
        assert_eq!(&sigmas(8, &publisher)[..8], &publisher);
        assert_eq!(sigmas(1, &publisher), [1., 0.]);
        assert_eq!(sigmas(4, &publisher), [1., 0.75, 0.5, 0.25, 0.]);
        let frequency = std::array::from_fn(|i| (-10000.0_f32.ln() * i as f32 / 128.).exp());
        let mut values = [0.; 512];
        time_input(0.5, &frequency, &mut values);
        // BF16 outputs of the publisher's timestep embedding at t=500.
        assert_eq!(
            [values[0], values[47], values[128], values[175]],
            [-0.8828125, -0.283203125, -0.466796875, -0.95703125]
        );
    }

    #[test]
    fn short_prompt_masks_padding_and_keeps_target_bidirectional() {
        let bias = prefix_bias(2, 3, 2);
        let neg = f32::NEG_INFINITY;
        assert_eq!(&bias[0..5], &[0., neg, neg, neg, neg]);
        assert_eq!(&bias[5..10], &[0., 0., neg, neg, neg]);
        assert_eq!(&bias[15..20], &[0., 0., neg, 0., 0.]);
        assert_eq!(&bias[20..25], &[0., 0., neg, 0., 0.]);
        let (image, text) = packed_rotary(&[[2, 2]], 3, [2, 2, 2], 10000., 2, 0).unwrap();
        let (s, c) = 2.0f32.sin_cos();
        assert_eq!(&image[..2], &[c, s]);
        assert_eq!(&text[..6], &[1., 0., 1., 0., 1., 0.]);
        assert_eq!(&text[12..14], &image[..2]);
    }

    #[test]
    fn guidance_and_euler_observe_publisher_bf16_boundaries() {
        let mut positive = [0.10009765625];
        apply_guidance(&mut positive, &[0.259765625], 2.);
        assert_eq!(positive, [-0.060546875]);
        let mut latent = [0.1484375];
        euler_step(&mut latent, &[0.69921875], 0.978453 - 1.);
        assert_eq!(latent, [0.1328125]);
    }

    #[test]
    fn decoder_preserves_planar_alpha() {
        let pixels = media::vae_rgba_output(&[-1., 1., 1., -1., 0., 0., 0., 1.], 2, 1).unwrap();
        assert_eq!(pixels.into_raw(), [0, 255, 128, 128, 255, 0, 128, 255]);
    }
}
