//! Tokenize a templated edit instruction and overlay merged vision rows before causal encoding.
use crate::exec::packet_runtime::ForwardPacket;
use crate::text::tokenizer::Tokenize;
use crate::{Result, RuntimeError};

#[derive(serde::Deserialize)]
pub struct ImagePrompt {
    pub template: String,
    pub reference_template: String,
    #[serde(default)]
    pub reference_separator: String,
    pub image_token_id: u32,
    pub prefix_rows: usize,
    pub rope_theta: f32,
    #[serde(default)]
    pub reciprocal_rope: bool,
    pub mrope_section: [usize; 3],
    pub spatial_positions: bool,
    #[serde(default)]
    pub interleaved_rotary: bool,
    pub padding: Option<PromptPadding>,
}

#[derive(serde::Deserialize)]
pub struct PromptPadding {
    pub multiple: usize,
    pub token_id: u32,
    pub position: usize,
}

pub struct VisionRows<'a> {
    pub grid: [usize; 2],
    pub embeddings: &'a [f32],
}

impl ImagePrompt {
    fn rotary_frequency(&self, index: usize, half: usize) -> f32 {
        let exponent = index as f32 / half as f32;
        if self.reciprocal_rope {
            self.rope_theta.powf(exponent).recip()
        } else {
            self.rope_theta.powf(-exponent)
        }
    }

    pub fn tokens(&self, tokenizer: &dyn Tokenize, instruction: &str, images: usize) -> Vec<u32> {
        let mut body = String::new();
        for index in 1..=images {
            if index > 1 {
                body.push_str(&self.reference_separator);
            }
            body.push_str(
                &self
                    .reference_template
                    .replacen("{}", &index.to_string(), 1),
            );
        }
        body.push_str(instruction);
        tokenizer.encode_with_special_tokens(&self.template.replacen("{}", &body, 1), false)
    }

    pub fn encode(
        &self,
        packet: &mut ForwardPacket,
        tokenizer: &dyn Tokenize,
        instruction: &str,
        images: &[VisionRows<'_>],
    ) -> Result<Vec<f32>> {
        self.encode_with_deepstack(packet, tokenizer, instruction, images, &[])
    }

    pub fn encode_with_deepstack(
        &self,
        packet: &mut ForwardPacket,
        tokenizer: &dyn Tokenize,
        instruction: &str,
        images: &[VisionRows<'_>],
        deepstack: &[Vec<&[f32]>],
    ) -> Result<Vec<f32>> {
        let bad = |msg: &str| RuntimeError::Rejected(msg.into());
        let plan = packet.pipeline();
        let ids_tensor = plan.tensor("input_ids")?;
        let merged = plan.tensor("inputs_embeds")?;
        let phases = plan.tensor("language_phases")?;
        let output = plan.tensor("last_hidden_state")?;
        let attention_bias = plan.optional_tensor("attention_bias");
        let embed = plan.program_sequence("embed")?;
        let forward = plan.program_sequence("forward")?;
        let rows = ids_tensor.bytes / 4;
        if rows == 0
            || ids_tensor.bytes % 4 != 0
            || output.bytes == 0
            || output.bytes % ids_tensor.bytes != 0
            || merged.bytes % ids_tensor.bytes != 0
        {
            return Err(bad("invalid prompt packet geometry"));
        }
        let width = merged.bytes / ids_tensor.bytes;
        let output_width = output.bytes / ids_tensor.bytes;
        let half = self
            .mrope_section
            .iter()
            .try_fold(0usize, |n, &s| n.checked_add(s))
            .ok_or_else(|| bad("rotary section width overflows"))?;
        if half == 0
            || rows.checked_mul(half).and_then(|n| n.checked_mul(8)) != Some(phases.bytes)
            || !self.rope_theta.is_finite()
            || self.rope_theta <= 0.0
            || self.template.matches("{}").count() != 1
        {
            return Err(bad("invalid image prompt template or rotary layout"));
        }
        let tokens = self.tokens(tokenizer, instruction, images.len());
        let mut ids = Vec::with_capacity(rows);
        let mut positions = Vec::with_capacity(rows);
        let mut overlays = Vec::with_capacity(images.len());
        let mut at = 0usize;
        for id in tokens {
            if id == self.image_token_id {
                let image = images
                    .get(overlays.len())
                    .ok_or_else(|| bad("unexpected image placeholder in the edit prompt"))?;
                let [h, w] = image.grid;
                let n = h
                    .checked_mul(w)
                    .filter(|&n| n > 0)
                    .ok_or_else(|| bad("invalid image embedding grid"))?;
                if n.checked_mul(width) != Some(image.embeddings.len()) || n > rows - ids.len() {
                    return Err(bad(
                        "vision rows exceed the prompt bucket or have incorrect width",
                    ));
                }
                overlays.push((ids.len(), image.embeddings));
                ids.resize(ids.len() + n, id);
                for i in 0..n {
                    positions.push(if self.spatial_positions {
                        [at, at + i / w, at + i % w]
                    } else {
                        [at + i; 3]
                    });
                }
                at += if self.spatial_positions { h.max(w) } else { n };
            } else {
                if ids.len() == rows {
                    return Err(bad("instruction exceeds the prompt bucket"));
                }
                ids.push(id);
                positions.push([at; 3]);
                at += 1;
            }
        }
        let valid = ids.len();
        if valid <= self.prefix_rows || overlays.len() != images.len() {
            return Err(bad("template does not yield the requested editing rows"));
        }
        // Trailing rows cannot influence the valid prefix under causal attention.
        let visual_layers = if plan.optional_tensor("deepstack.0").is_some() {
            plan.tensor_sequence("deepstack")?
        } else {
            Vec::new()
        };
        if (!images.is_empty() || !deepstack.is_empty()) && visual_layers.len() != deepstack.len() {
            return Err(bad("incorrect number of DeepStack language inputs"));
        }
        if visual_layers.iter().any(|t| t.bytes != merged.bytes)
            || deepstack.iter().any(|layer| {
                layer.len() != images.len()
                    || layer
                        .iter()
                        .zip(images)
                        .any(|(features, image)| features.len() != image.embeddings.len())
            })
        {
            return Err(bad(
                "DeepStack features disagree with the visual token grid",
            ));
        }
        let retained_end = if let Some(p) = &self.padding {
            if p.multiple == 0 || attention_bias.is_none() {
                return Err(bad(
                    "padded language output requires a key mask and positive multiple",
                ));
            }
            valid
                .checked_next_multiple_of(p.multiple)
                .filter(|&n| n <= rows)
                .ok_or_else(|| bad("rounded language length exceeds the packet bucket"))?
        } else {
            valid
        };
        ids.resize(rows, self.padding.as_ref().map_or(0, |p| p.token_id));
        positions.resize(rows, [self.padding.as_ref().map_or(0, |p| p.position); 3]);
        let mut rotations = Vec::with_capacity(phases.bytes / 4);
        let mut frequencies = Vec::with_capacity(half);
        for (axis, &n) in self.mrope_section.iter().enumerate() {
            for _ in 0..n {
                let freq = self.rotary_frequency(frequencies.len(), half);
                let axis = if self.interleaved_rotary {
                    let i = frequencies.len();
                    let dim = i % 3;
                    if dim != 0 && i / 3 < self.mrope_section[dim] {
                        dim
                    } else {
                        0
                    }
                } else {
                    axis
                };
                frequencies.push((axis, freq));
            }
        }
        for pos in positions {
            for &(axis, freq) in &frequencies {
                let (sin, cos) = (pos[axis] as f32 * freq).sin_cos();
                rotations.extend([
                    super::encoder::round_bf16(cos),
                    super::encoder::round_bf16(sin),
                ]);
            }
        }
        let mut retained = vec![0f32; (retained_end - self.prefix_rows) * output_width];
        let rt = packet.runtime_mut();
        rt.begin_execution()?;
        let result = (|| {
            rt.write_tensor(ids_tensor, bytemuck::cast_slice(&ids))?;
            rt.run_sequence(&embed)?;
            for &(offset, values) in &overlays {
                rt.write_tensor_at(merged, offset * width * 4, bytemuck::cast_slice(values))?;
            }
            if !visual_layers.is_empty() {
                let mut dense = vec![0f32; merged.bytes / 4];
                for (i, &tensor) in visual_layers.iter().enumerate() {
                    if let Some(layer) = deepstack.get(i) {
                        for (&features, &(offset, _)) in layer.iter().zip(&overlays) {
                            let start = offset * width;
                            dense[start..start + features.len()].copy_from_slice(features);
                        }
                    }
                    rt.write_tensor(tensor, bytemuck::cast_slice(&dense))?;
                }
            }
            rt.write_tensor(phases, bytemuck::cast_slice(&rotations))?;
            if let Some(mask) = attention_bias {
                if rows.checked_mul(rows).and_then(|n| n.checked_mul(4)) != Some(mask.bytes) {
                    return Err(bad("invalid causal language mask shape"));
                }
                let mut bias = vec![f32::NEG_INFINITY; mask.bytes / 4];
                for (q, row) in bias.chunks_exact_mut(rows).enumerate() {
                    row[..valid.min(q + 1)].fill(0.);
                }
                rt.write_tensor(mask, bytemuck::cast_slice(&bias))?;
            }
            rt.run_sequence(&forward)?;
            rt.read_tensor_at(
                output,
                self.prefix_rows * output_width * 4,
                bytemuck::cast_slice_mut(&mut retained),
            )
        })();
        let ended = rt.end_execution();
        result.and(ended)?;
        Ok(retained)
    }
}

pub(super) fn noise_bf16(elements: usize, seed: u64) -> Vec<f32> {
    use rand::{Rng, SeedableRng};
    let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
    let mut out = Vec::with_capacity(elements);
    for _ in 0..elements.div_ceil(2) {
        let radius = (-2. * (1. - rng.random::<f32>()).ln()).sqrt();
        let (s, c) = (std::f32::consts::TAU * rng.random::<f32>()).sin_cos();
        out.push(super::encoder::round_bf16(radius * c));
        if out.len() < elements {
            out.push(super::encoder::round_bf16(radius * s));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn publisher_rotary_and_legacy_phases() {
        let mut prompt: ImagePrompt = serde_json::from_value(serde_json::json!({
            "template": "{}", "reference_template": "{}", "image_token_id": 151655,
            "prefix_rows": 64, "rope_theta": 1000000.0, "mrope_section": [16, 24, 24],
            "spatial_positions": false
        }))
        .unwrap();
        let phase = |prompt: &ImagePrompt| {
            let (_, cos) = (64.0 * prompt.rotary_frequency(7, 64)).sin_cos();
            super::super::encoder::round_bf16(cos).to_bits()
        };
        assert_eq!(phase(&prompt), 0x3c66_0000);
        prompt.reciprocal_rope = true;
        assert_eq!(phase(&prompt), 0x3c67_0000);
    }
}
