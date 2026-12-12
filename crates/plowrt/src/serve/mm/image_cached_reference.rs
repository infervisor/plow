use super::{
    bad, media, packed_rotary, round_bf16, CachedFlowBundle, ForwardPacket, Result,
    ScopedForwardPacket,
};
use crate::serve::mm::image_prompt::VisionRows;
use std::path::{Path, PathBuf};

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReferenceProfile {
    pub reference_size: [u32; 2],
    pub vision_size: [u32; 2],
    pub vision: PathBuf,
    pub vae_encoder: PathBuf,
    pub processor: media::MergedPatchProcessor,
}

impl ReferenceProfile {
    pub(super) fn validate(&self, dir: &Path) -> Result<()> {
        let s = self
            .processor
            .patch_size
            .checked_mul(self.processor.merge_size)
            .filter(|&s| s != 0)
            .ok_or_else(|| bad("invalid Turbo vision patch geometry"))?;
        if self.reference_size.iter().any(|&v| v == 0 || v % 32 != 0)
            || self.vision_size.iter().any(|&v| v == 0 || v % s != 0)
            || !dir.join(&self.vision).is_file()
            || !dir.join(&self.vae_encoder).is_file()
        {
            return Err(bad("invalid Turbo reference profile geometry or packet"));
        }
        let [w, h] = self.vision_size;
        if (u64::from(w / s) * u64::from(h / s)).checked_mul(4) != Some(self.rows() as u64) {
            return Err(bad(
                "Turbo reference latent grid must contain four rows per visual slot",
            ));
        }
        Ok(())
    }

    pub(super) fn rows(&self) -> usize {
        self.reference_size
            .iter()
            .map(|v| (v / 16) as usize)
            .product()
    }
}

pub(super) struct ReferencePackets {
    vision: ForwardPacket,
    vae: ScopedForwardPacket,
}

pub(super) struct EncodedReference {
    pub rows: Vec<f32>,
    pub grid: [usize; 2],
    pub deepstack: [Vec<f32>; 3],
    pub latents: Vec<f32>,
}

impl EncodedReference {
    pub fn vision(&self) -> VisionRows<'_> {
        VisionRows {
            grid: self.grid,
            embeddings: &self.rows,
        }
    }
}

impl ReferencePackets {
    pub(super) fn load(dir: &Path, r: &ReferenceProfile) -> Result<Self> {
        let d = crate::exec::flow_match::image_device();
        let vision = ForwardPacket::load_streamed_cuda_on(&dir.join(&r.vision), "image.vision", d)?;
        let vae = ScopedForwardPacket::load_cuda(&dir.join(&r.vae_encoder), "image.vae.encode", d)?;
        for role in ["image_embeds", "deepstack.0", "deepstack.1", "deepstack.2"] {
            if vision.pipeline().tensor(role)?.bytes != r.rows() / 4 * 4096 * 4 {
                return Err(bad("invalid Turbo vision merger dimensions"));
            }
        }
        if vae.input_bytes() != r.rows() * 256 * 4 * 4 || vae.output_bytes() != r.rows() * 128 * 4 {
            return Err(bad("invalid Turbo RGBA VAE encoder dimensions"));
        }
        Ok(Self { vision, vae })
    }

    pub(super) fn encode(
        &mut self,
        profile: &ReferenceProfile,
        image: &image::RgbaImage,
        b: &CachedFlowBundle,
    ) -> Result<EncodedReference> {
        let [rw, rh] = profile.reference_size;
        if image.dimensions() != (rw, rh) {
            return Err(bad(
                "source image does not match the installed Turbo reference geometry",
            ));
        }
        let mut rgb = media::Rgb {
            width: rw,
            height: rh,
            data: Vec::with_capacity((rw as usize) * (rh as usize) * 3),
        };
        let plane = (rw as usize) * (rh as usize);
        let mut chw = vec![0.; 4 * plane];
        for (i, pixel) in image.pixels().enumerate() {
            let alpha = u32::from(pixel[3]);
            for c in 0..3 {
                rgb.data
                    .push(((u32::from(pixel[c]) * alpha + 255 * (255 - alpha) + 127) / 255) as u8);
            }
            for c in 0..4 {
                chw[c * plane + i] = round_bf16(f32::from(pixel[c]) / 255. * 2. - 1.);
            }
        }
        let [vw, vh] = profile.vision_size;
        let patches = profile.processor.project_input(&rgb, vw, vh).map_err(bad)?;
        self.vision
            .write("pixel_values", bytemuck::cast_slice(&patches))?;
        let seq = self.vision.pipeline().program_sequence("forward")?;
        self.vision.runtime_mut().run_sequence(&seq)?;
        let read = |name: &str| -> Result<Vec<f32>> {
            let tensor = self.vision.pipeline().tensor(name)?;
            let mut out = vec![0.; tensor.bytes / 4];
            self.vision
                .runtime()
                .read_tensor(tensor, bytemuck::cast_slice_mut(&mut out))?;
            Ok(out)
        };
        let rows = read("image_embeds")?;
        let deepstack = [
            read("deepstack.0")?,
            read("deepstack.1")?,
            read("deepstack.2")?,
        ];
        let n = profile.rows();
        let mut moments = vec![0.; n * 128];
        self.vae.run(
            bytemuck::cast_slice(&chw),
            bytemuck::cast_slice_mut(&mut moments),
        )?;
        let mut latents = vec![0.; n * 64];
        for (i, row) in latents.chunks_exact_mut(64).enumerate() {
            for (c, x) in row.iter_mut().enumerate() {
                *x = round_bf16(
                    round_bf16(moments[c * n + i] - b.latents_mean[c]) / b.latents_std[c],
                );
            }
        }
        let unit = profile.processor.merge_size * profile.processor.patch_size;
        Ok(EncodedReference {
            rows,
            grid: [(vh / unit) as usize, (vw / unit) as usize],
            deepstack,
            latents,
        })
    }
}

pub(super) struct JointLayout {
    pub image: Vec<f32>,
    pub joint: Vec<f32>,
    pub indices: Vec<u32>,
    pub bias: Vec<f32>,
}

pub(super) fn layout(
    b: &CachedFlowBundle,
    r: &ReferenceProfile,
    active: usize,
    slot: usize,
) -> Result<JointLayout> {
    let [w, h] = b.target_size.map(|v| v / 16);
    let [rw, rh] = r.reference_size.map(|v| v / 16);
    if slot > active || active > b.text_rows {
        return Err(bad("invalid Turbo reference placement"));
    }
    let n = (w * h) as usize;
    let refs = r.rows();
    let end = slot + refs;
    let prefix = b.text_rows + refs;
    let total = prefix + n;
    let after = slot as u32 + rw.max(rh);
    let (reference, before_text) = packed_rotary(
        &[[rh, rw]],
        slot.max(1) as u32,
        b.axes,
        b.theta,
        slot as u32,
        0,
    )?;
    let (image, suffix) = packed_rotary(
        &[[h, w]],
        (b.text_rows - slot).max(1) as u32,
        b.axes,
        b.theta,
        after + (active - slot) as u32,
        after,
    )?;
    let mut joint = Vec::with_capacity(total * 128);
    joint.extend_from_slice(&before_text[..slot * 128]);
    joint.extend_from_slice(&reference);
    joint.extend_from_slice(&suffix[..(b.text_rows - slot) * 128]);
    joint.extend_from_slice(&image);
    let indices = (0..slot)
        .chain(b.text_rows..prefix)
        .chain(slot..b.text_rows)
        .chain(prefix..total)
        .map(|i| i as u32)
        .collect();
    let mut bias = vec![0.; total * total];
    for (row, weights) in bias.chunks_exact_mut(total).enumerate() {
        let limit = if row < slot {
            row + 1
        } else if row < end {
            end
        } else if row < prefix {
            row + 1
        } else {
            total
        };
        weights[limit..].fill(f32::NEG_INFINITY);
        weights[refs + active..prefix].fill(f32::NEG_INFINITY);
    }
    Ok(JointLayout {
        image,
        joint,
        indices,
        bias,
    })
}
