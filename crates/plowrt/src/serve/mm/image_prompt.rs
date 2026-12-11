//! Tokenize a templated edit instruction and overlay merged vision rows before causal encoding.
use crate::exec::packet_runtime::ForwardPacket;
use crate::text::tokenizer::Tokenize;
use crate::{Result, RuntimeError};

#[derive(serde::Deserialize)]
pub struct ImagePrompt {
    pub template: String,
    pub reference_template: String,
    pub image_token_id: u32,
    pub prefix_rows: usize,
    pub rope_theta: f32,
    pub mrope_section: [usize; 3],
    pub spatial_positions: bool,
}

pub struct VisionRows<'a> {
    pub grid: [usize; 2],
    pub embeddings: &'a [f32],
}

impl ImagePrompt {
    pub fn tokens(&self, tokenizer: &dyn Tokenize, instruction: &str, images: usize) -> Vec<u32> {
        let mut body = String::new();
        for index in 1..=images {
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
        let bad = |msg: &str| RuntimeError::Rejected(msg.into());
        let plan = packet.pipeline();
        let ids_tensor = plan.tensor("input_ids")?;
        let merged = plan.tensor("inputs_embeds")?;
        let phases = plan.tensor("language_phases")?;
        let output = plan.tensor("last_hidden_state")?;
        let embed = plan.program_sequence("embed")?;
        let forward = plan.program_sequence("forward")?;
        let rows = ids_tensor.bytes / 4;
        if rows == 0
            || ids_tensor.bytes % 4 != 0
            || merged.bytes != output.bytes
            || merged.bytes % ids_tensor.bytes != 0
        {
            return Err(bad("invalid prompt packet geometry"));
        }
        let width = merged.bytes / ids_tensor.bytes;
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
        ids.resize(rows, 0);
        positions.resize(rows, [0; 3]);
        let mut rotations = Vec::with_capacity(phases.bytes / 4);
        let mut frequencies = Vec::with_capacity(half);
        for (axis, &n) in self.mrope_section.iter().enumerate() {
            for _ in 0..n {
                let freq = self
                    .rope_theta
                    .powf(-(frequencies.len() as f32) / half as f32);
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
        let mut retained = vec![0f32; (valid - self.prefix_rows) * width];
        let rt = packet.runtime_mut();
        rt.begin_execution()?;
        let result = (|| {
            rt.write_tensor(ids_tensor, bytemuck::cast_slice(&ids))?;
            rt.run_sequence(&embed)?;
            for (offset, values) in overlays {
                rt.write_tensor_at(merged, offset * width * 4, bytemuck::cast_slice(values))?;
            }
            rt.write_tensor(phases, bytemuck::cast_slice(&rotations))?;
            rt.run_sequence(&forward)?;
            rt.read_tensor_at(
                output,
                self.prefix_rows * width * 4,
                bytemuck::cast_slice_mut(&mut retained),
            )
        })();
        let ended = rt.end_execution();
        result.and(ended)?;
        Ok(retained)
    }
}
