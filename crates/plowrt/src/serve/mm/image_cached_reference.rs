use super::{
    bad, media, packed_rotary, round_bf16, CachedFlowBundle, ForwardPacket, Result,
    ScopedForwardPacket,
};
use crate::serve::mm::image_prompt::VisionRows;
use std::path::{Path, PathBuf};

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReferenceProfile {
    #[serde(default = "one_source")]
    pub count: usize,
    pub reference_size: [u32; 2],
    pub vision_size: [u32; 2],
    pub vision: PathBuf,
    pub vae_encoder: PathBuf,
    pub processor: media::MergedPatchProcessor,
}

const fn one_source() -> usize {
    1
}

impl ReferenceProfile {
    pub(super) fn total_rows(&self) -> usize {
        self.rows() * self.count
    }
    pub(super) fn validate(&self, dir: &Path) -> Result<()> {
        let s = self
            .processor
            .patch_size
            .checked_mul(self.processor.merge_size)
            .filter(|&s| s != 0)
            .ok_or_else(|| bad("invalid Turbo vision patch geometry"))?;
        if !(1..=4).contains(&self.count)
            || self.reference_size.iter().any(|&v| v == 0 || v % 32 != 0)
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
    slots: &[usize],
) -> Result<JointLayout> {
    let [w, h] = b.target_size.map(|v| v / 16);
    let [rw, rh] = r.reference_size.map(|v| v / 16);
    if active > b.text_rows
        || slots.len() != r.count
        || !slots.is_sorted()
        || slots.last().is_some_and(|&s| s > active)
    {
        return Err(bad("invalid Turbo reference placement"));
    }
    let n = (w * h) as usize;
    let prefix = b.text_rows + r.total_rows();
    let total = prefix + n;
    let mut joint = Vec::with_capacity(total * 128);
    let mut indices = Vec::with_capacity(total);
    let mut image_ranges = Vec::with_capacity(slots.len());
    let mut text = 0;
    let mut position = 0;
    for (i, &stop) in slots.iter().enumerate() {
        let len = stop - text;
        let frame = position + len as u32;
        let (ref_rope, text_rope) = packed_rotary(
            &[[rh, rw]],
            len.max(1) as u32,
            b.axes,
            b.theta,
            frame,
            position,
        )?;
        joint.extend_from_slice(&text_rope[..len * 128]);
        indices.extend(text as u32..stop as u32);
        let start = indices.len();
        let base = b.text_rows + i * r.rows();
        indices.extend(base as u32..(base + r.rows()) as u32);
        image_ranges.push(start..indices.len());
        joint.extend_from_slice(&ref_rope);
        text = stop;
        position = frame + rw.max(rh);
    }
    let (image, suffix) = packed_rotary(
        &[[h, w]],
        (b.text_rows - text).max(1) as u32,
        b.axes,
        b.theta,
        position + (active - text) as u32,
        position,
    )?;
    joint.extend_from_slice(&suffix[..(b.text_rows - text) * 128]);
    joint.extend_from_slice(&image);
    indices.extend(text as u32..b.text_rows as u32);
    indices.extend(prefix as u32..total as u32);
    let mut bias = vec![0.; total * total];
    for (row, weights) in bias.chunks_exact_mut(total).enumerate() {
        let limit = if row >= prefix {
            total
        } else {
            image_ranges
                .iter()
                .find(|range| range.contains(&row))
                .map_or(row + 1, |range| range.end)
        };
        weights[limit..].fill(f32::NEG_INFINITY);
        weights[r.total_rows() + active..prefix].fill(f32::NEG_INFINITY);
    }
    Ok(JointLayout {
        image,
        joint,
        indices,
        bias,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn two_sources_keep_their_causal_boundaries_and_mask_text_padding() {
        let b:CachedFlowBundle=serde_json::from_value(json!({
            "schema":1,"model":"test","pipeline":"cached_flow","target_size":[32,32],
            "text_rows":6,"default_steps":1,"sample_sigmas":[1.0],"axes":[16,56,56],"theta":10000,
            "tokenizer":"t","language":"l","denoiser":"x","cached_denoiser":"c","vae_decoder":"d",
            "latents_mean":[],"latents_std":[],
            "prompt":{"template":"{}","reference_template":"{}","reference_separator":" ",
                "image_token_id":1,"prefix_rows":0,"rope_theta":10000,"mrope_section":[1,1,1],
                "spatial_positions":true,"padding":null},
            "reference":{"count":2,"reference_size":[32,32],"vision_size":[32,32],"vision":"v",
                 "vae_encoder":"e","processor":{"patch_size":16,"temporal_patch_size":2,"merge_size":2,
                    "image_mean":[0.5,0.5,0.5],"image_std":[0.5,0.5,0.5],"rescale_factor":0.00392}}
        })).unwrap();
        let joint = layout(&b, b.reference.as_ref().unwrap(), 4, &[1, 3]).unwrap();
        assert_eq!(
            joint.indices,
            [0, 6, 7, 8, 9, 1, 2, 10, 11, 12, 13, 3, 4, 5, 14, 15, 16, 17]
        );
        let allowed = |q: usize| {
            joint.bias[q * 18..(q + 1) * 18]
                .iter()
                .enumerate()
                .filter_map(|(k, v)| v.is_finite().then_some(k))
                .collect::<Vec<_>>()
        };
        assert_eq!(allowed(2), (0..5).collect::<Vec<_>>());
        assert_eq!(allowed(8), (0..11).collect::<Vec<_>>());
        assert_eq!(allowed(11), (0..12).collect::<Vec<_>>());
        assert_eq!(allowed(14), (0..12).chain(14..18).collect::<Vec<_>>());
        let (s, c) = 8f32.sin_cos();
        assert_eq!(&joint.image[..2], &[c, s]);
    }
}
