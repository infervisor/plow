use std::path::Path;
use std::sync::Arc;

use crate::device::cuda::CudaBackend;
use crate::exec::gpu::{GpuEngine, PrefillStep};
use crate::{Result, RuntimeError};

use super::{
    AudioLmDecode, AudioLmExecution, AudioLmPrefill, AudioLmPrefilled, PacketAudioEncoder,
};

/// Qwen3-ASR on CUDA: the audio encoder is `encoder.pkt` on the CUDA packet runtime, the decoder
/// `model.pkt` on `GpuEngine`, whose prefill splices the encoder rows over the audio
/// placeholders (`EmbedOverlayBf16`, `in.encoder_overlay` / `in.encoder_overlay_index`).
struct CudaAudioLmExecution {
    encoder: PacketAudioEncoder,
    decoder: GpuEngine,
    overlay_rows: usize,
    feeds: Vec<(usize, u32)>,
    out: Vec<u32>,
}

impl CudaAudioLmExecution {
    fn load(blob: &Path, checkpoint: &Path, hidden: usize, device: u8) -> Result<Self> {
        let be = Arc::new(CudaBackend::new(device)?);
        let assets = blob.parent().unwrap_or(Path::new("."));
        let decoder = GpuEngine::load(be, assets, checkpoint)?;
        let encoder = PacketAudioEncoder::load_on(
            &crate::exec::packet_runtime::stage_packet(blob, "encoder.packet", "encoder.pkt")?,
            "cuda",
            device,
        )?;
        if encoder.output_width() != hidden {
            return Err(RuntimeError::Rejected(
                "audio packet output width does not match the decoder".into(),
            ));
        }
        let overlay_rows = decoder
            .tensor_bytes("in.encoder_overlay")
            .map(|b| b as usize / (hidden * 4))
            .ok_or_else(|| {
                RuntimeError::Rejected("decoder packet has no in.encoder_overlay".into())
            })?;
        Ok(Self {
            encoder,
            decoder,
            overlay_rows,
            feeds: Vec::new(),
            out: Vec::new(),
        })
    }
}

impl AudioLmExecution for CudaAudioLmExecution {
    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }

    fn batch_capacity(&self) -> usize {
        self.decoder.batch()
    }

    fn max_context(&self) -> usize {
        self.decoder.max_ctx()
    }

    fn observe_buckets(&mut self, buckets: &Arc<crate::obs::bucket::BucketDemand>) {
        self.encoder.observe_buckets(buckets);
        self.decoder.observe_buckets(Arc::clone(buckets));
    }

    fn prefill(&mut self, slot: usize, input: AudioLmPrefill<'_>) -> Result<AudioLmPrefilled> {
        let started = std::time::Instant::now();
        let audio = self.encoder.encode(input.features)?;
        let encoder_ms = started.elapsed().as_secs_f64() * 1000.0;
        let rows = audio.len() / input.hidden;
        let n = input.token_ids.len();
        if rows != input.audio_positions.len() || rows > self.overlay_rows {
            return Err(RuntimeError::Rejected(format!(
                "{rows} audio rows for {} placeholders (overlay capacity {})",
                input.audio_positions.len(),
                self.overlay_rows
            )));
        }
        let prefill_started = std::time::Instant::now();
        self.decoder.begin_slot(slot, self.decoder.max_ctx())?;
        self.decoder
            .write_tensor("in.encoder_overlay", 0, bytemuck::cast_slice(&audio))?;
        let mut absolute = vec![u32::MAX; n];
        for (row, &pos) in input.audio_positions.iter().enumerate() {
            absolute[pos] = row as u32;
        }
        // EmbedOverlayBf16 reads the index by chunk row, like `in.ids`: rewrite it per chunk.
        let index_rows = self
            .decoder
            .tensor_bytes("in.encoder_overlay_index")
            .unwrap_or(0) as usize
            / 4;
        let mut index = vec![u32::MAX; index_rows];
        let mut c0 = 0usize;
        let token = loop {
            for (j, slot) in index.iter_mut().enumerate() {
                *slot = absolute.get(c0 + j).copied().unwrap_or(u32::MAX);
            }
            self.decoder.write_tensor(
                "in.encoder_overlay_index",
                0,
                bytemuck::cast_slice(&index),
            )?;
            match self.decoder.prefill_chunk(slot, input.token_ids, n)? {
                PrefillStep::Done(token) => break token,
                PrefillStep::Progress(end) => c0 = end,
            }
        };
        Ok(AudioLmPrefilled {
            token,
            encoder_ms,
            prefill_ms: prefill_started.elapsed().as_secs_f64() * 1000.0,
        })
    }

    fn decode(
        &mut self,
        positions: &[u32],
        kv_lengths: &[u32],
        token_ids: &[u32],
        occupied_rows: usize,
    ) -> Result<AudioLmDecode> {
        if positions.len() != kv_lengths.len()
            || positions.len() != token_ids.len()
            || occupied_rows == 0
            || occupied_rows > positions.len()
            || positions.len() > self.batch_capacity()
        {
            return Err(RuntimeError::Rejected("invalid ASR decode cohort".into()));
        }
        // Finished rows inside the occupied prefix carry kv_length 1; the engine tracks positions.
        self.feeds.clear();
        self.feeds.extend(
            (0..occupied_rows)
                .filter(|&i| kv_lengths[i] > 1)
                .map(|i| (i, token_ids[i])),
        );
        let mut tokens = vec![0u32; positions.len()];
        if !self.feeds.is_empty() {
            self.decoder.step_slots(&self.feeds, &mut self.out)?;
            for (&(slot, _), &t) in self.feeds.iter().zip(&self.out) {
                tokens[slot] = t;
            }
        }
        Ok(AudioLmDecode {
            tokens,
            launched_rows: self.feeds.len(),
        })
    }
}

pub(super) fn load_execution(
    packet: &Path,
    checkpoint: &Path,
    hidden: usize,
    device: u8,
) -> Result<Box<dyn AudioLmExecution>> {
    Ok(Box::new(CudaAudioLmExecution::load(
        packet, checkpoint, hidden, device,
    )?))
}
