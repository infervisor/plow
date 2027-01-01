use std::collections::BTreeMap;
use std::path::Path;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

use packet::typed_abi::{SpeechEncDecDecMeta, SpeechEncDecRowMeta, SpeechPackedRowBounds};

use crate::asr::frontend::{LogMelFeatures, PacketLogMelFrontend};
use crate::asr::{StreamPush, Transcriber, Transcript};
use crate::exec::packet_runtime::{
    load_packet_runtime_on, BoundPacketPipeline, PacketAsset, PacketData, PacketRuntime,
    PacketTensor, PacketWrite,
};
use crate::{Result, RuntimeError};

fn record_decoded_token(
    slot: &mut SlotState,
    pos: usize,
    prompt_len: usize,
    max_dec_per_slot: usize,
    eos_id: u32,
    tok: u32,
) -> bool {
    slot.pos = pos + 1;
    if slot.pos >= prompt_len {
        if tok == eos_id {
            slot.done = true;
            return true;
        }
        slot.generated.push(tok);
        slot.last_token = tok;
        if slot.pos >= max_dec_per_slot {
            slot.done = true;
            return true;
        }
    }
    false
}

fn sub_out_len(mel_frames: usize, halvings: usize) -> usize {
    let mut t = mel_frames;
    for _ in 0..halvings {
        t = (t + 1) / 2;
    }
    t
}

struct SlotState {
    stream_id: u64,
    mel: Option<LogMelFeatures>,
    encoded: bool,
    enc_len: usize,
    pos: usize,
    last_token: u32,
    prompt_override: Option<Vec<u32>>,
    generated: Vec<u32>,
    done: bool,
}

pub struct PacketEncDecTranscriber {
    runtime: Box<dyn PacketRuntime>,
    backend: &'static str,
    frontend: Arc<PacketLogMelFrontend>,
    #[cfg(feature = "hf-tokenizer")]
    tokenizer: tokenizers::Tokenizer,

    // Rung tables: sorted ascending
    sub1_rungs: Vec<(usize, usize)>,  // (T_mel, prog_id)
    sub4_rungs: Vec<(usize, usize)>,  // (T_mel, prog_id)
    sub16_rungs: Vec<(usize, usize)>, // (T_mel, prog_id)
    enc_rungs: Vec<(usize, usize)>,   // (rows, prog_id)
    dec_rungs: Vec<(usize, usize)>,   // (batch, prog_id)

    // Bound packet tensors
    t_sub_in: PacketTensor,
    t_sub_len1: PacketTensor,
    t_sub_len2: PacketTensor,
    t_sub_len3: PacketTensor,
    t_sub_proj: PacketTensor,
    t_enc_x: PacketTensor,
    t_enc_row_bounds: PacketTensor,
    t_enc_row_meta: PacketTensor,
    t_dec_tokens_in: PacketTensor,
    t_dec_meta: PacketTensor,
    t_dec_tokens_out: PacketTensor,

    // Model geometry (all from packet pipeline contract)
    encoder_width: usize,
    mel_bins: usize,
    sub_halvings: usize,
    max_slots: usize,
    max_enc_per_slot: usize,
    max_dec_per_slot: usize,
    max_enc_rows: usize,
    eos_id: u32,
    prompt_ids: Vec<u32>,
    lang_src_idx: Option<usize>,
    lang_tgt_idx: Option<usize>,
    lang_itn_idx: Option<usize>,
    lang_rom_idx: Option<usize>,

    // Slot pool
    slots: Vec<Option<SlotState>>,
    stream_to_slot: BTreeMap<u64, usize>,
    next_stream_id: u64,
    /// Soft VMM ceiling after an OOM failure while active slots hold VRAM: skips repeated
    /// failing `ensure_slot_mapped` calls (and rollback syncs) for `slot >= cap` until
    /// cooldown elapses or all slots drain, while still admitting lower already-mapped slots.
    vmm_oom_cap: Option<(usize, std::time::Instant)>,

    // Reusable strongly-typed host staging buffers (zero-copy #[repr(C)], zero per-step allocations)
    sub_in_buf: Vec<u8>,
    enc_bounds_buf: Vec<SpeechPackedRowBounds>,
    enc_meta_buf: Vec<SpeechEncDecRowMeta>,
    dec_tok_in_buf: Vec<u32>,
    dec_meta_buf: Vec<SpeechEncDecDecMeta>,
    dec_tok_out_buf: Vec<u8>,
}

impl PacketEncDecTranscriber {
    pub fn load(packet: &Path, tokenizer_path: &Path, backend: &str) -> Result<Self> {
        Self::load_on(packet, tokenizer_path, backend, 0)
    }

    pub(super) fn load_on(
        packet: &Path,
        tokenizer_path: &Path,
        backend: &str,
        device: u8,
    ) -> Result<Self> {
        let asset = PacketAsset::load(packet)?;
        let loaded = load_packet_runtime_on(packet, backend, device)?;
        let bound: BoundPacketPipeline = asset.bind("transcribe", loaded.runtime.as_ref())?;
        if bound.driver() != "encdec.greedy.v1" {
            return Err(RuntimeError::Rejected(format!(
                "expected encdec.greedy.v1 driver, got {}",
                bound.driver()
            )));
        }
        let frontend = Arc::new(PacketLogMelFrontend::bind(&bound, loaded.runtime.as_ref())?);

        #[cfg(feature = "hf-tokenizer")]
        let tokenizer = {
            let tk_path = if tokenizer_path.is_dir() {
                tokenizer_path.join("tokenizer.json")
            } else {
                tokenizer_path.to_path_buf()
            };
            tokenizers::Tokenizer::from_file(&tk_path).map_err(|e| {
                RuntimeError::Rejected(format!(
                    "failed to load encdec tokenizer {}: {e}",
                    tk_path.display()
                ))
            })?
        };
        #[cfg(not(feature = "hf-tokenizer"))]
        {
            let _ = tokenizer_path;
            return Err(RuntimeError::Rejected(
                "encdec.greedy.v1 requires hf-tokenizer feature".into(),
            ));
        }

        let mut sub1_rungs = Vec::new();
        let mut sub4_rungs = Vec::new();
        let mut sub16_rungs = Vec::new();
        let mut enc_rungs = Vec::new();
        let mut dec_rungs = Vec::new();
        for (name, pid) in bound.programs() {
            if let Some(rest) = name.strip_prefix("sub.1.") {
                if let Ok(t) = rest.parse::<usize>() {
                    sub1_rungs.push((t, pid));
                }
            } else if let Some(rest) = name.strip_prefix("sub.4.") {
                if let Ok(t) = rest.parse::<usize>() {
                    sub4_rungs.push((t, pid));
                }
            } else if let Some(rest) = name.strip_prefix("sub.16.") {
                if let Ok(t) = rest.parse::<usize>() {
                    sub16_rungs.push((t, pid));
                }
            } else if let Some(rest) = name.strip_prefix("enc.") {
                if let Ok(r) = rest.parse::<usize>() {
                    enc_rungs.push((r, pid));
                }
            } else if let Some(rest) = name.strip_prefix("dec.") {
                if let Ok(b) = rest.parse::<usize>() {
                    dec_rungs.push((b, pid));
                }
            }
        }
        sub1_rungs.sort_unstable();
        sub4_rungs.sort_unstable();
        sub16_rungs.sort_unstable();
        enc_rungs.sort_unstable();
        dec_rungs.sort_unstable();
        if sub1_rungs.is_empty() || enc_rungs.is_empty() || dec_rungs.is_empty() {
            return Err(RuntimeError::Rejected(
                "encdec.greedy.v1 packet is missing sub/enc/dec rungs".into(),
            ));
        }

        let param = |k: &str| -> Result<usize> {
            bound
                .optional_parameter(k)
                .map(|v| v as usize)
                .ok_or_else(|| RuntimeError::Rejected(format!("missing packet parameter {k}")))
        };
        let encoder_width = param("encdec.encoder_width")?;
        let mel_bins = param("audio.frontend.bins")?;
        let sub_halvings = bound
            .optional_parameter("encdec.sub_halvings")
            .map_or(3, |v| v as usize);
        let max_slots = param("encdec.max_slots")?;
        let max_enc_per_slot = param("encdec.max_enc_per_slot")?;
        let max_dec_per_slot = param("encdec.max_dec_per_slot")?;
        let max_enc_rows = param("encdec.max_enc_rows")?;
        let eos_id = param("encdec.eos_id")? as u32;
        let prompt_len = param("encdec.prompt_len")?;
        let mut prompt_ids = Vec::with_capacity(prompt_len);
        for i in 0..prompt_len {
            prompt_ids.push(param(&format!("encdec.prompt.{i}"))? as u32);
        }

        let t_sub_in = bound.tensor("sub.in")?;
        let t_sub_len1 = bound.tensor("sub.len1")?;
        let t_sub_len2 = bound.tensor("sub.len2")?;
        let t_sub_len3 = bound.tensor("sub.len3")?;
        let t_sub_proj = bound.tensor("sub.proj")?;
        let t_enc_x = bound.tensor("enc.x")?;
        let t_enc_row_bounds = bound.tensor("enc.row_bounds")?;
        let t_enc_row_meta = bound.tensor("enc.row_meta")?;
        let t_dec_tokens_in = bound.tensor("dec.tokens_in")?;
        let t_dec_meta = bound.tensor("dec.meta")?;
        let t_dec_tokens_out = bound.tensor("dec.tokens_out")?;

        let mut runtime = loaded.runtime;
        let _ = runtime.prepare_writes(&[
            t_sub_in,
            t_sub_len1,
            t_sub_len2,
            t_sub_len3,
            t_enc_row_bounds,
            t_enc_row_meta,
            t_dec_tokens_in,
            t_dec_meta,
        ]);
        // Configure VMM striped slot caches BEFORE running `init` so `init` (which only touches
        // encoder positional keys) does not trigger fallback full-tensor mapping of KV caches.
        // Only packets that explicitly declare KV tensor handles + `encdec.kv_stripes` opt in;
        // legacy packets fall back cleanly to full upfront mapping and are never partially trimmed.
        if let Some(stripes) = bound
            .optional_parameter("encdec.kv_stripes")
            .and_then(|v| u32::try_from(v).ok())
            .filter(|&s| s >= 1)
        {
            let mut kv_specs = Vec::with_capacity(2);
            if let Some(t) = bound.optional_tensor("dec.self_kv") {
                kv_specs.push((t, stripes));
            }
            if let Some(t) = bound.optional_tensor("dec.cross_kv") {
                kv_specs.push((t, stripes));
            }
            if !kv_specs.is_empty() {
                runtime.configure_striped_slot_caches(max_slots as u32, None, &kv_specs, 32)?;
            }
        }
        if let Some((_, init_prog)) = bound.programs().find(|&(name, _)| name == "init") {
            runtime.step_programs(&[], &[init_prog], None)?;
        }
        let lang_src_idx = bound
            .optional_parameter("encdec.lang_prompt_src_idx")
            .map(|v| v as usize);
        let lang_tgt_idx = bound
            .optional_parameter("encdec.lang_prompt_tgt_idx")
            .map(|v| v as usize);
        let lang_itn_idx = bound
            .optional_parameter("encdec.lang_prompt_itn_idx")
            .map(|v| v as usize);
        let lang_rom_idx = bound
            .optional_parameter("encdec.lang_prompt_rom_idx")
            .map(|v| v as usize);

        let mut slots = Vec::with_capacity(max_slots);
        slots.resize_with(max_slots, || None);

        Ok(Self {
            runtime,
            backend: loaded.backend,
            frontend,
            #[cfg(feature = "hf-tokenizer")]
            tokenizer,
            sub1_rungs,
            sub4_rungs,
            sub16_rungs,
            enc_rungs,
            dec_rungs,
            t_sub_in,
            t_sub_len1,
            t_sub_len2,
            t_sub_len3,
            t_sub_proj,
            t_enc_x,
            t_enc_row_bounds,
            t_enc_row_meta,
            t_dec_tokens_in,
            t_dec_meta,
            t_dec_tokens_out,
            encoder_width,
            mel_bins,
            sub_halvings,
            max_slots,
            max_enc_per_slot,
            max_dec_per_slot,
            max_enc_rows,
            eos_id,
            prompt_ids,
            lang_src_idx,
            lang_tgt_idx,
            lang_itn_idx,
            lang_rom_idx,
            slots,
            stream_to_slot: BTreeMap::new(),
            next_stream_id: 1,
            vmm_oom_cap: None,
            sub_in_buf: vec![0u8; t_sub_in.bytes],
            enc_bounds_buf: vec![SpeechPackedRowBounds::default(); max_enc_rows],
            enc_meta_buf: vec![SpeechEncDecRowMeta::default(); max_enc_rows],
            dec_tok_in_buf: vec![0u32; max_slots],
            dec_meta_buf: vec![SpeechEncDecDecMeta::default(); max_slots],
            dec_tok_out_buf: vec![0u8; max_slots * 4],
        })
    }

    pub fn backend(&self) -> &'static str {
        self.backend
    }

    fn alloc_slot(&mut self, mel: &mut Option<LogMelFeatures>) -> Result<Option<u64>> {
        let Some(slot_idx) = self.slots.iter().position(Option::is_none) else {
            return Ok(None);
        };
        if let Some((cap, since)) = self.vmm_oom_cap {
            if since.elapsed() >= std::time::Duration::from_secs(5) {
                self.vmm_oom_cap = None;
            } else if slot_idx >= cap {
                if self.stream_to_slot.is_empty() {
                    self.vmm_oom_cap = None;
                } else {
                    return Ok(None);
                }
            }
        }
        if let Err(e) = self
            .runtime
            .ensure_slot_mapped(slot_idx as u32, self.max_slots as u32)
        {
            if self.stream_to_slot.is_empty() {
                return Err(e);
            }
            if self.vmm_oom_cap.map(|(c, _)| c) != Some(slot_idx) {
                tracing::warn!(
                    slot = slot_idx,
                    live = self.stream_to_slot.len(),
                    error = %e,
                    "encdec VMM slot allocation failed; capping growth at live slots until VRAM frees"
                );
            }
            self.vmm_oom_cap = Some((slot_idx, std::time::Instant::now()));
            return Ok(None);
        }
        if self.vmm_oom_cap.is_some_and(|(cap, _)| slot_idx >= cap) {
            self.vmm_oom_cap = None;
        }
        let id = self.next_stream_id;
        self.next_stream_id = self.next_stream_id.wrapping_add(1).max(1);
        self.slots[slot_idx] = Some(SlotState {
            stream_id: id,
            mel: mel.take(),
            encoded: false,
            enc_len: 0,
            pos: 0,
            last_token: 0,
            prompt_override: None,
            generated: Vec::with_capacity(64),
            done: false,
        });
        self.stream_to_slot.insert(id, slot_idx);
        Ok(Some(id))
    }

    fn free_slot(&mut self, id: u64) {
        if let Some(idx) = self.stream_to_slot.remove(&id) {
            self.slots[idx] = None;
            if self.stream_to_slot.is_empty() {
                self.vmm_oom_cap = None;
                self.trim_idle();
            }
        }
    }

    fn pick_rung(rungs: &[(usize, usize)], needed: usize) -> Result<(usize, usize)> {
        rungs
            .iter()
            .copied()
            .find(|&(cap, _)| cap >= needed)
            .ok_or_else(|| RuntimeError::Rejected(format!("no encdec rung fits size {needed}")))
    }

    fn run_subsampler_group(
        &mut self,
        group: &[(usize, usize, usize)], // (slot_idx, valid_mel, dst_enc_row)
        bs: usize,
        t_cap: usize,
        prog: usize,
    ) -> Result<()> {
        let t1_cap = (t_cap + 1) / 2;
        let t2_cap = (t1_cap + 1) / 2;
        let t3_cap = (t2_cap + 1) / 2;
        let mel_bytes = bs * t_cap * self.mel_bins * 4;
        let slot_stride = t_cap * self.mel_bins * 4;

        let mut len1 = [0u32; 16];
        let mut len2 = [0u32; 16];
        let mut len3 = [0u32; 16];
        for (i, &(slot_idx, valid_mel, _)) in group.iter().enumerate() {
            let slot = self.slots[slot_idx].as_ref().unwrap();
            let mel = slot.mel.as_ref().unwrap();
            let copy_frames = valid_mel.min(t_cap).min(mel.frames);
            let src_floats = &mel.values[..copy_frames * self.mel_bins];
            let dst_off = i * slot_stride;
            let src_bytes: &[u8] = unsafe {
                std::slice::from_raw_parts(src_floats.as_ptr() as *const u8, src_floats.len() * 4)
            };
            self.sub_in_buf[dst_off..dst_off + src_bytes.len()].copy_from_slice(src_bytes);
            if src_bytes.len() < slot_stride {
                self.sub_in_buf[dst_off + src_bytes.len()..dst_off + slot_stride].fill(0);
            }
            let l1 = (copy_frames + 1) / 2;
            let l2 = (l1 + 1) / 2;
            let l3 = (l2 + 1) / 2;
            len1[i] = l1 as u32;
            len2[i] = l2 as u32;
            len3[i] = l3 as u32;
        }
        let used_bytes = group.len() * slot_stride;
        if used_bytes < mel_bytes {
            self.sub_in_buf[used_bytes..mel_bytes].fill(0);
        }

        let len_bytes = (bs * 4).min(self.t_sub_len1.bytes);
        let l1_b: &[u8] =
            unsafe { std::slice::from_raw_parts(len1.as_ptr() as *const u8, len_bytes) };
        let l2_b: &[u8] =
            unsafe { std::slice::from_raw_parts(len2.as_ptr() as *const u8, len_bytes) };
        let l3_b: &[u8] =
            unsafe { std::slice::from_raw_parts(len3.as_ptr() as *const u8, len_bytes) };
        let writes = [
            PacketWrite {
                tensor: self.t_sub_in,
                offset: 0,
                data: PacketData::Host(&self.sub_in_buf[..mel_bytes]),
            },
            PacketWrite {
                tensor: self.t_sub_len1,
                offset: 0,
                data: PacketData::Host(l1_b),
            },
            PacketWrite {
                tensor: self.t_sub_len2,
                offset: 0,
                data: PacketData::Host(l2_b),
            },
            PacketWrite {
                tensor: self.t_sub_len3,
                offset: 0,
                data: PacketData::Host(l3_b),
            },
        ];
        self.runtime.step_programs(&writes, &[prog], None)?;

        // Copy each clip's valid projected frames [enc_len, encoder_width] directly on GPU to enc.x
        let row_bytes = self.encoder_width * 4;
        for (i, &(slot_idx, _, dst_row)) in group.iter().enumerate() {
            let enc_len = self.slots[slot_idx].as_ref().unwrap().enc_len;
            let src_off = i * t3_cap * row_bytes;
            let dst_off = dst_row * row_bytes;
            self.runtime.copy_tensor(
                self.t_sub_proj,
                src_off,
                self.t_enc_x,
                dst_off,
                enc_len * row_bytes,
            )?;
        }
        Ok(())
    }

    fn encode_wave(&mut self, wave_slots: &[usize]) -> Result<()> {
        if wave_slots.is_empty() {
            return Ok(());
        }
        // Sort by valid mel length so batched sub.4.<T> groups have minimal padding
        let mut items: Vec<(usize, usize, usize)> = Vec::with_capacity(wave_slots.len());
        let mut total_rows = 0usize;
        for &slot_idx in wave_slots {
            let slot = self.slots[slot_idx].as_mut().unwrap();
            let valid_mel = slot
                .mel
                .as_ref()
                .map(|m| m.frames.saturating_sub(1).max(1))
                .unwrap_or(1);
            let enc_len = sub_out_len(valid_mel, self.sub_halvings).min(self.max_enc_per_slot);
            slot.enc_len = enc_len;
            items.push((slot_idx, valid_mel, 0));
            total_rows += enc_len;
        }
        items.sort_unstable_by_key(|&(_, valid_mel, _)| valid_mel);

        // Assign contiguous destination row offsets in enc.x
        let mut cursor = 0usize;
        for item in &mut items {
            let enc_len = self.slots[item.0].as_ref().unwrap().enc_len;
            item.2 = cursor;
            cursor += enc_len;
        }
        debug_assert_eq!(cursor, total_rows);

        // Run subsampler in groups of 16, 4, or 1 (preferring largest matching batch rung)
        let max_sub16_t = self.sub16_rungs.last().map(|&(t, _)| t).unwrap_or(0);
        let max_sub4_t = self.sub4_rungs.last().map(|&(t, _)| t).unwrap_or(0);
        let mut idx = 0usize;
        while idx < items.len() {
            let rem = items.len() - idx;
            let can_b16 =
                rem >= 8 && max_sub16_t > 0 && items[idx + rem.min(16) - 1].1 <= max_sub16_t;
            let can_b4 = rem >= 2 && items[idx + rem.min(4) - 1].1 <= max_sub4_t;
            if can_b16 {
                let take = rem.min(16);
                let max_t = items[idx + take - 1].1;
                let (t_cap, prog) = Self::pick_rung(&self.sub16_rungs, max_t)?;
                let group: Vec<_> = items[idx..idx + take].to_vec();
                self.run_subsampler_group(&group, 16, t_cap, prog)?;
                idx += take;
            } else if can_b4 {
                let take = rem.min(4);
                let max_t = items[idx + take - 1].1;
                let (t_cap, prog) = Self::pick_rung(&self.sub4_rungs, max_t)?;
                let group: Vec<_> = items[idx..idx + take].to_vec();
                self.run_subsampler_group(&group, 4, t_cap, prog)?;
                idx += take;
            } else {
                let (t_cap, prog) = Self::pick_rung(&self.sub1_rungs, items[idx].1)?;
                let group = [items[idx]];
                self.run_subsampler_group(&group, 1, t_cap, prog)?;
                idx += 1;
            }
        }

        // Build typed enc.row_bounds [rows_cap] and enc.row_meta [rows_cap]
        let (rows_cap, enc_prog) = Self::pick_rung(&self.enc_rungs, total_rows)?;
        for &(slot_idx, _, start) in &items {
            let enc_len = self.slots[slot_idx].as_ref().unwrap().enc_len;
            let end = start + enc_len;
            for f in 0..enc_len {
                let r = start + f;
                self.enc_bounds_buf[r] = SpeechPackedRowBounds {
                    start: start as u32,
                    end: end as u32,
                };
                self.enc_meta_buf[r] = SpeechEncDecRowMeta {
                    slot: slot_idx as u32,
                    frame: f as u32,
                };
            }
        }
        // Pad rows: empty range [0, 0] and slot = u32::MAX
        self.enc_bounds_buf[total_rows..rows_cap].fill(SpeechPackedRowBounds { start: 0, end: 0 });
        self.enc_meta_buf[total_rows..rows_cap].fill(SpeechEncDecRowMeta {
            slot: u32::MAX,
            frame: 0,
        });

        let writes = [
            PacketWrite {
                tensor: self.t_enc_row_bounds,
                offset: 0,
                data: PacketData::Host(SpeechPackedRowBounds::slice_as_bytes(
                    &self.enc_bounds_buf[..rows_cap],
                )),
            },
            PacketWrite {
                tensor: self.t_enc_row_meta,
                offset: 0,
                data: PacketData::Host(SpeechEncDecRowMeta::slice_as_bytes(
                    &self.enc_meta_buf[..rows_cap],
                )),
            },
        ];
        self.runtime.step_programs(&writes, &[enc_prog], None)?;

        for &(slot_idx, _, _) in &items {
            if let Some(slot) = self.slots[slot_idx].as_mut() {
                slot.encoded = true;
                slot.mel = None; // release CPU mel buffer immediately
                slot.pos = 0;
            }
        }
        Ok(())
    }

    /// Unified LLM-style ragged token batching across requests: packs active 1-token decode rows
    /// together with contiguous multi-token prompt prefill runs `[slot.pos .. prompt_len)` into a
    /// single `dec.B` launch up to `max_dec_batch` tokens.
    fn decode_step(&mut self, active_slots: &[usize]) -> Result<bool> {
        if active_slots.is_empty() {
            return Ok(false);
        }
        let max_dec_batch = self
            .dec_rungs
            .last()
            .map(|&(b, _)| b)
            .unwrap_or(1)
            .min(self.max_slots);

        // (slot_idx, tok_id, pos, is_last_for_slot)
        let mut entries: Vec<(usize, u32, usize, bool)> = Vec::with_capacity(max_dec_batch);

        // 1. Always schedule already-decoding slots first (1 token/slot) so active streams never stall.
        for &slot_idx in active_slots {
            if entries.len() >= max_dec_batch {
                break;
            }
            let slot = self.slots[slot_idx].as_ref().unwrap();
            let prompt_len = slot
                .prompt_override
                .as_ref()
                .map_or(self.prompt_ids.len(), Vec::len);
            if slot.pos >= prompt_len {
                entries.push((slot_idx, slot.last_token, slot.pos, true));
            }
        }

        // 2. Pack contiguous prompt-prefill token runs from newly encoded slots into remaining capacity.
        for &slot_idx in active_slots {
            let budget = max_dec_batch.saturating_sub(entries.len());
            if budget == 0 {
                break;
            }
            let slot = self.slots[slot_idx].as_ref().unwrap();
            let prompt = slot.prompt_override.as_deref().unwrap_or(&self.prompt_ids);
            if slot.pos >= prompt.len() {
                continue;
            }
            let rem = prompt.len() - slot.pos;
            let take = rem.min(budget);
            for k in 0..take {
                let p = slot.pos + k;
                entries.push((slot_idx, prompt[p], p, k + 1 == take));
            }
        }

        let count = entries.len();
        if count == 0 {
            return Ok(false);
        }
        let (b_cap, dec_prog) = Self::pick_rung(&self.dec_rungs, count)?;

        for (i, &(slot_idx, tok, pos, _)) in entries.iter().enumerate() {
            let slot = self.slots[slot_idx].as_ref().unwrap();
            self.dec_tok_in_buf[i] = tok;
            self.dec_meta_buf[i] = SpeechEncDecDecMeta {
                slot: slot_idx as u32,
                pos: pos as u32,
                enc_len: slot.enc_len as u32,
                active: 1,
            };
        }
        self.dec_tok_in_buf[count..b_cap].fill(0);
        self.dec_meta_buf[count..b_cap].fill(SpeechEncDecDecMeta::default());

        let tok_bytes: &[u8] = unsafe {
            std::slice::from_raw_parts(self.dec_tok_in_buf.as_ptr().cast::<u8>(), b_cap * 4)
        };
        let writes = [
            PacketWrite {
                tensor: self.t_dec_tokens_in,
                offset: 0,
                data: PacketData::Host(tok_bytes),
            },
            PacketWrite {
                tensor: self.t_dec_meta,
                offset: 0,
                data: PacketData::Host(SpeechEncDecDecMeta::slice_as_bytes(
                    &self.dec_meta_buf[..b_cap],
                )),
            },
        ];
        self.runtime.step_programs(
            &writes,
            &[dec_prog],
            Some((
                self.t_dec_tokens_out,
                0,
                &mut self.dec_tok_out_buf[..count * 4],
            )),
        )?;

        let out_u32: &[u32] = unsafe {
            std::slice::from_raw_parts(self.dec_tok_out_buf.as_ptr() as *const u32, count)
        };
        let mut any_finished = false;
        for (i, &(slot_idx, _, pos, is_last)) in entries.iter().enumerate() {
            if !is_last {
                continue;
            }
            let slot = self.slots[slot_idx].as_mut().unwrap();
            let prompt_len = slot
                .prompt_override
                .as_ref()
                .map_or(self.prompt_ids.len(), Vec::len);
            if record_decoded_token(
                slot,
                pos,
                prompt_len,
                self.max_dec_per_slot,
                self.eos_id,
                out_u32[i],
            ) {
                any_finished = true;
            }
        }
        Ok(any_finished)
    }

    fn decode_tokens(&self, tokens: &[u32]) -> Result<String> {
        #[cfg(feature = "hf-tokenizer")]
        {
            let text = self.tokenizer.decode(tokens, true).map_err(|e| {
                RuntimeError::Device(format!("encdec tokenizer decode failed: {e}"))
            })?;
            Ok(text.trim().to_string())
        }
        #[cfg(not(feature = "hf-tokenizer"))]
        {
            let _ = tokens;
            Err(RuntimeError::Rejected(
                "hf-tokenizer feature disabled".into(),
            ))
        }
    }
}

impl Transcriber for PacketEncDecTranscriber {
    fn language(&self, requested: Option<&str>) -> Result<Option<String>> {
        match requested {
            None | Some("en") | Some("EN") => Ok(Some("en".into())),
            Some(other) => {
                #[cfg(feature = "hf-tokenizer")]
                if self.lang_src_idx.is_some() && self.lang_tgt_idx.is_some() {
                    let norm = other.trim().to_ascii_lowercase();
                    let (base_lang, mode) = match norm.split_once('-') {
                        Some((l, m)) => (l, Some(m)),
                        None => (norm.as_str(), None),
                    };
                    let mode_ok = match mode {
                        None | Some("native") => true,
                        Some("mixed" | "itn") => {
                            self.lang_itn_idx.is_some()
                                && self.tokenizer.token_to_id("<|itn|>").is_some()
                        }
                        Some("romanized" | "romanised") => {
                            self.lang_rom_idx.is_some()
                                && self.tokenizer.token_to_id("<|romanized|>").is_some()
                        }
                        Some(_) => false,
                    };
                    if mode_ok
                        && self
                            .tokenizer
                            .token_to_id(&format!("<|{base_lang}|>"))
                            .is_some()
                    {
                        return Ok(Some(norm));
                    }
                }
                Err(RuntimeError::Rejected(format!(
                    "encdec.greedy.v1 packet does not support language {other}"
                )))
            }
        }
    }

    fn accepts_context(&self) -> bool {
        false
    }

    fn stream_finals(&self) -> bool {
        true
    }

    fn stream_slots(&self) -> Option<usize> {
        Some(self.max_slots)
    }

    fn upload_batch(&self) -> usize {
        self.max_slots
    }

    fn continuous_batch_uploads(&self) -> bool {
        true
    }

    fn mel_frontend(&self) -> Option<Arc<PacketLogMelFrontend>> {
        Some(Arc::clone(&self.frontend))
    }

    fn upload_open(&mut self) -> Result<Option<u64>> {
        let mut none = None;
        self.alloc_slot(&mut none)
    }

    fn upload_open_with_mel(&mut self, mel: &mut Option<LogMelFeatures>) -> Result<Option<u64>> {
        self.alloc_slot(mel)
    }

    fn upload_open_with_mel_and_language(
        &mut self,
        mel: &mut Option<LogMelFeatures>,
        language: Option<&str>,
    ) -> Result<Option<u64>> {
        let lang = self.language(language)?;
        let Some(id) = self.upload_open_with_mel(mel)? else {
            return Ok(None);
        };
        #[cfg(feature = "hf-tokenizer")]
        if let (Some(ref lang_spec), Some(src_i), Some(tgt_i)) =
            (&lang, self.lang_src_idx, self.lang_tgt_idx)
        {
            let (base_lang, mode) = match lang_spec.split_once('-') {
                Some((l, m)) => (l, Some(m)),
                None => (lang_spec.as_str(), None),
            };
            if let Some(tok_id) = self.tokenizer.token_to_id(&format!("<|{base_lang}|>")) {
                if let Some(&slot_idx) = self.stream_to_slot.get(&id) {
                    if let Some(slot) = self.slots[slot_idx].as_mut() {
                        let mut p = self.prompt_ids.clone();
                        if src_i < p.len() {
                            p[src_i] = tok_id;
                        }
                        if tgt_i < p.len() {
                            p[tgt_i] = tok_id;
                        }
                        match mode {
                            Some("mixed" | "itn") => {
                                if let (Some(idx), Some(itn_id)) =
                                    (self.lang_itn_idx, self.tokenizer.token_to_id("<|itn|>"))
                                {
                                    if idx < p.len() {
                                        p[idx] = itn_id;
                                    }
                                }
                            }
                            Some("romanized" | "romanised") => {
                                if let (Some(idx), Some(rom_id)) = (
                                    self.lang_rom_idx,
                                    self.tokenizer.token_to_id("<|romanized|>"),
                                ) {
                                    if idx < p.len() {
                                        p[idx] = rom_id;
                                    }
                                }
                            }
                            _ => {}
                        }
                        slot.prompt_override = Some(p);
                    }
                }
            }
        }
        Ok(Some(id))
    }

    fn stream_close(&mut self, id: u64) {
        self.free_slot(id);
    }

    fn trim_idle(&mut self) {
        let max_live = self
            .slots
            .iter()
            .rposition(Option::is_some)
            .map(|i| i as u32);
        self.runtime
            .trim_slots_above(max_live, self.max_slots as u32);
    }

    fn transcribe(
        &mut self,
        samples: &[f32],
        language: Option<&str>,
        context: &str,
        cancel: &AtomicBool,
    ) -> Result<Transcript> {
        self.transcribe_with_mel(samples, None, language, context, cancel)
    }

    fn transcribe_with_mel(
        &mut self,
        samples: &[f32],
        mut mel: Option<LogMelFeatures>,
        language: Option<&str>,
        context: &str,
        _cancel: &AtomicBool,
    ) -> Result<Transcript> {
        if !context.is_empty() {
            return Err(RuntimeError::Rejected(
                crate::asr::CONTEXT_UNSUPPORTED.into(),
            ));
        }
        let lang = self.language(language)?;
        let id = self
            .upload_open_with_mel_and_language(&mut mel, language)?
            .ok_or_else(|| RuntimeError::Rejected("no free encdec slots".into()))?;
        let push = StreamPush {
            id,
            samples,
            finish: true,
            mel: None,
            trailing_silence_ms: 0,
            full_samples: None,
        };
        let mut results = self.stream_push_batch(&[push]);
        let text = results.pop().unwrap()?;
        Ok(Transcript {
            text,
            language: lang,
        })
    }

    fn stream_push_round(&mut self, pushes: &[StreamPush<'_>]) -> Vec<Result<Option<String>>> {
        let mut slot_errors: BTreeMap<usize, RuntimeError> = BTreeMap::new();
        let mut to_encode: Vec<usize> = Vec::new();
        let mut active_slots: Vec<usize> = Vec::new();

        // 1. Ensure mel features are ready for newly arrived pushes
        for (i, push) in pushes.iter().enumerate() {
            let Some(&slot_idx) = self.stream_to_slot.get(&push.id) else {
                slot_errors.insert(
                    i,
                    RuntimeError::Rejected(format!("unknown encdec stream {}", push.id)),
                );
                continue;
            };
            let need_mel = {
                let s = self.slots[slot_idx].as_ref().unwrap();
                !s.encoded && s.mel.is_none()
            };
            if need_mel {
                match self.frontend.extract(push.samples) {
                    Ok(mel) => {
                        self.slots[slot_idx].as_mut().unwrap().mel = Some(mel);
                    }
                    Err(e) => {
                        slot_errors.insert(i, e);
                        continue;
                    }
                }
            }
            let s = self.slots[slot_idx].as_ref().unwrap();
            if !s.encoded {
                to_encode.push(slot_idx);
            } else if !s.done {
                active_slots.push(slot_idx);
            }
        }

        // 2. Encode at most ONE packed <= max_enc_rows wave per round.
        //    At low concurrency (`active_slots < 4`), admit newly arrived clips immediately so
        //    `c=2..4` and low-rate Poisson arrivals join the decode batch instead of waiting for
        //    active decodes to finish; at mid concurrency (`< 8`), admit pairs so `c=5..7` do
        //    not stall waiting for 4 completions; at higher concurrency, coalesce into packed waves.
        let mut enc_err: Option<RuntimeError> = None;
        let encode_now = !to_encode.is_empty()
            && (active_slots.len() < 4
                || to_encode.len() >= 16
                || (active_slots.len() < 8 && to_encode.len() >= 2)
                || (active_slots.len() < 16 && to_encode.len() >= 4));
        let mut remaining_to_encode = to_encode.len();
        if encode_now {
            let mut wave = Vec::new();
            let mut wave_rows = 0usize;
            // First-fit bin-packing into <= max_enc_rows so shorter clips fill tail rows instead
            // of leaving 200..380 padding rows empty in enc.4096.
            for slot_idx in to_encode {
                let valid_mel = self.slots[slot_idx]
                    .as_ref()
                    .and_then(|s| s.mel.as_ref())
                    .map(|m| m.frames.saturating_sub(1).max(1))
                    .unwrap_or(1);
                let enc_len = sub_out_len(valid_mel, self.sub_halvings).min(self.max_enc_per_slot);
                if !wave.is_empty() && wave_rows + enc_len > self.max_enc_rows {
                    continue;
                }
                wave.push(slot_idx);
                wave_rows += enc_len;
                if wave_rows + 16 > self.max_enc_rows {
                    break;
                }
            }
            remaining_to_encode = remaining_to_encode.saturating_sub(wave.len());
            if !wave.is_empty() {
                if let Err(e) = self.encode_wave(&wave) {
                    enc_err = Some(e);
                } else {
                    active_slots.extend_from_slice(&wave);
                }
            }
        }

        // 3. Run batched autoregressive decode steps. When a full next encode wave is already
        //    queued (`remaining_to_encode >= 16`), compact finished slots in-place so an early
        //    EOS does not stall the rest of the current wave behind the next encode pass; when
        //    no full wave is waiting, return immediately on EOS to keep closed-loop concurrency
        //    saturated.
        let mut dec_err = enc_err;
        if dec_err.is_none() && !active_slots.is_empty() {
            let steps_per_round = if active_slots.len() <= 4 {
                4
            } else if active_slots.len() <= 8 {
                8
            } else {
                16
            };
            for _ in 0..steps_per_round {
                if active_slots.is_empty() {
                    break;
                }
                match self.decode_step(&active_slots) {
                    Ok(true) => {
                        if remaining_to_encode < 16 {
                            break;
                        }
                        active_slots.retain(|&s| !self.slots[s].as_ref().is_some_and(|st| st.done));
                        if active_slots.is_empty() {
                            break;
                        }
                    }
                    Ok(false) => {}
                    Err(e) => {
                        dec_err = Some(e);
                        break;
                    }
                }
            }
        }

        // 4. Collect per-push results and release completed slots
        let mut out = Vec::with_capacity(pushes.len());
        for (i, push) in pushes.iter().enumerate() {
            if let Some(err) = slot_errors.remove(&i) {
                self.free_slot(push.id);
                out.push(Err(err));
                continue;
            }
            if let Some(ref err) = dec_err {
                self.free_slot(push.id);
                out.push(Err(RuntimeError::Device(err.to_string())));
                continue;
            }
            let Some(&slot_idx) = self.stream_to_slot.get(&push.id) else {
                out.push(Err(RuntimeError::Rejected("slot missing".into())));
                continue;
            };
            let is_done = self.slots[slot_idx].as_ref().is_some_and(|s| s.done);
            if is_done {
                let tokens = self.slots[slot_idx]
                    .as_ref()
                    .map(|s| s.generated.clone())
                    .unwrap_or_default();
                self.free_slot(push.id);
                out.push(self.decode_tokens(&tokens).map(Some));
            } else {
                out.push(Ok(None));
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_budget_supports_full_512_plus_output_tokens_without_prompt() {
        // Real MAX_DEC_PER_SLOT (576) across 6/9/10-token prompts, plus tight lower bound
        // (prompt=10, max_dec=521 -> exact 512 output tokens).
        for (prompt_len, max_dec) in [(6usize, 576usize), (9, 576), (10, 576), (10, 521)] {
            let mut slot = SlotState {
                stream_id: 1,
                mel: None,
                encoded: true,
                enc_len: 64,
                pos: 0,
                last_token: 0,
                prompt_override: None,
                generated: Vec::new(),
                done: false,
            };
            // Simulate batched prompt prefill (last prompt token at pos = prompt_len - 1 produces 1st output token)
            let finished =
                record_decoded_token(&mut slot, prompt_len - 1, prompt_len, max_dec, 3, 100);
            assert!(!finished);
            assert_eq!(slot.generated.len(), 1);
            assert_eq!(slot.pos, prompt_len);

            while !slot.done {
                let p = slot.pos;
                record_decoded_token(&mut slot, p, prompt_len, max_dec, 3, 100 + p as u32);
            }
            assert_eq!(slot.pos, max_dec);
            // Exact `max_dec - prompt_len + 1` generated tokens (pos = prompt_len-1 ..= max_dec-1),
            // never dropping the final valid token at `pos = max_dec - 1`.
            assert_eq!(slot.generated.len(), max_dec - prompt_len + 1);
            assert!(
                slot.generated.len() >= 512,
                "prompt_len={prompt_len} max_dec={max_dec} produced only {} tokens",
                slot.generated.len()
            );
        }
    }
}
