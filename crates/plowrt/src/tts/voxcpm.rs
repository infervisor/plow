//! Native continuous-batching VoxCPM2 TTS engine (`tts.voxcpm.v1` + `voxcpm.audiovae.v1`).
//!
//! Loads `voxcpm2.pkt` (BF16 `base_lm` + `residual_lm` + `LocEnc` + 9-step Euler CFM `LocDiT`)
//! and sibling `audiovae.pkt` (FP32 48 kHz causal streaming AudioVAE V2) on the packet runtime.
//! One dedicated GPU worker thread prefills arriving requests and continuously batches all active
//! utterances into a single `step.b{B}` + `audiovae step.b{B}.f4` launch per 160 ms audio patch,
//! streaming 48 kHz PCM chunks immediately as each patch finishes.

use std::collections::{BTreeMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc};

use plow_asset::packet_pipeline::PacketPipeline;

use super::api::SpeechSpec;
use crate::exec::packet_runtime::{
    load_packet_runtime_on, PacketAsset, PacketData, PacketRuntime, PacketTensor, PacketWrite,
};
use crate::{Result, RuntimeError};

pub const PACKET: &str = "voxcpm2.pkt";
pub const VAE_PACKET: &str = "audiovae.pkt";
pub const DRIVER: &str = "tts.voxcpm.v1";
pub const VAE_DRIVER: &str = "forward.v1";

/// Request submitted to [`VoxCpmEngine::submit`].
pub struct VoxCpmRequest {
    pub text: String,
    pub cfg_value: f32,
    pub seed: u64,
    pub min_len: usize,
    pub max_len: usize,
}

/// Handle to a running VoxCPM2 continuous-batching engine on one CUDA device.
pub struct VoxCpmEngine {
    pub spec: SpeechSpec,
    pub name: String,
    dir: PathBuf,
    tx: mpsc::Sender<Job>,
    dead: Arc<AtomicBool>,
    #[cfg(feature = "hf-tokenizer")]
    tokenizer: Arc<tokenizers::Tokenizer>,
    audio_start_token: u32,
    max_prefill_tokens: usize,
    max_ctx: usize,
    default_cfg: f32,
}

struct Job {
    tokens: Vec<u32>,
    cfg_value: f32,
    seed: u64,
    min_len: usize,
    max_len: usize,
    out: tokio::sync::mpsc::UnboundedSender<std::result::Result<Vec<f32>, String>>,
}

struct LmHandles {
    pf_ids: PacketTensor,
    pf_tmask: PacketTensor,
    pf_slot: PacketTensor,
    pf_seq_len: PacketTensor,
    pf_out_lm: PacketTensor,
    pf_out_res: PacketTensor,
    pf_packed: Option<PackedPrefillHandles>,
    st_lm_in: PacketTensor,
    st_res_in: PacketTensor,
    st_cond_in: PacketTensor,
    st_z_in: PacketTensor,
    st_slots: PacketTensor,
    st_pos: PacketTensor,
    st_cfg: PacketTensor,
    st_out_latent: PacketTensor,
    st_out_stop: PacketTensor,
    st_out_lm: PacketTensor,
    st_out_res: PacketTensor,
    st_out_cond: PacketTensor,
    prefill_text: Vec<(usize, usize)>, // (cap, prog_idx) sorted asc
    prefill_packed: Vec<(usize, usize)>, // (cap, prog_idx) sorted asc
    steps: Vec<(usize, usize)>,        // (batch, prog_idx) sorted asc
    max_slots: usize,
    max_ctx: usize,
    hidden_size: usize,
    patch_size: usize,
    feat_dim: usize,
}

struct PackedPrefillHandles {
    tok_slot: PacketTensor,
    tok_pos: PacketTensor,
    req_last: PacketTensor,
    n_reqs: PacketTensor,
    out_lm: PacketTensor,
    out_res: PacketTensor,
}

struct VaeHandles {
    latent: PacketTensor,
    pcm: PacketTensor,
    slot: PacketTensor,
    pos: PacketTensor,
    n_tensors: Vec<(PacketTensor, u32)>, // (tensor, rows_per_frame)
    steps: Vec<(usize, usize)>,          // (batch, prog_idx) sorted asc
    frame_samples: usize,
    patch_size: usize,
}

struct ActiveSlot {
    slot_id: u32,
    pos: u32,
    step_idx: usize,
    min_len: usize,
    max_len: usize,
    cfg_value: f32,
    rng: u64,
    lm_hidden: Vec<u8>,  // [hidden_size * 2] BF16 bytes
    res_hidden: Vec<u8>, // [hidden_size * 2] BF16 bytes
    cond: Vec<u8>,       // [patch_size * feat_dim * 2] BF16 bytes
    out: tokio::sync::mpsc::UnboundedSender<std::result::Result<Vec<f32>, String>>,
}

/// Resolve sibling AudioVAE packet (`codec/audiovae.pkt` preferred, or `audiovae.pkt`).
pub fn resolve_vae_packet(dir: &Path) -> Option<PathBuf> {
    let nested = dir.join("codec").join(VAE_PACKET);
    if nested.is_file() {
        return Some(nested);
    }
    let flat = dir.join(VAE_PACKET);
    if flat.is_file() {
        return Some(flat);
    }
    None
}

/// Returns true if `dir` holds a `tts.voxcpm.v1` packet (`voxcpm2.pkt`) and sibling `audiovae.pkt`.
pub fn detect(dir: &Path) -> Result<Option<PacketPipeline>> {
    let pkt = dir.join(PACKET);
    if !pkt.exists() || resolve_vae_packet(dir).is_none() {
        return Ok(None);
    }
    let Some(asset) = PacketAsset::load_if_present(&pkt)? else {
        return Ok(None);
    };
    Ok(asset
        .pipelines()
        .iter()
        .find(|p| p.driver == DRIVER)
        .cloned())
}

fn require_tensor(
    rt: &dyn PacketRuntime,
    pipe: &PacketPipeline,
    key: &str,
) -> Result<PacketTensor> {
    let meta = pipe
        .tensors
        .get(key)
        .ok_or_else(|| RuntimeError::Msg(format!("voxcpm packet lacks tensor role '{key}'")))?;
    rt.tensor(&meta.name).ok_or_else(|| {
        RuntimeError::Msg(format!(
            "voxcpm packet runtime lacks tensor '{}' (role '{key}')",
            meta.name
        ))
    })
}

fn require_param(pipe: &PacketPipeline, key: &str) -> Result<u64> {
    pipe.parameters
        .get(key)
        .copied()
        .ok_or_else(|| RuntimeError::Msg(format!("voxcpm packet lacks parameter '{key}'")))
}

fn parse_rungs(programs: &BTreeMap<String, u32>, prefix: &str, suffix: &str) -> Vec<(usize, usize)> {
    let mut out: Vec<(usize, usize)> = programs
        .iter()
        .filter_map(|(k, &idx)| {
            let mid = k.strip_prefix(prefix)?.strip_suffix(suffix)?;
            let cap: usize = mid.parse().ok()?;
            Some((cap, idx as usize))
        })
        .collect();
    out.sort_unstable_by_key(|&(cap, _)| cap);
    out
}

/// Split multi-character pure-CJK tokens into single characters (VoxCPM2 `mask_multichar_chinese_tokens`).
pub fn split_multichar_cjk_token(token: &str) -> Option<Vec<char>> {
    let chars: Vec<char> = token.chars().collect();
    if chars.len() >= 2 && chars.iter().all(|&c| ('\u{4e00}'..='\u{9fff}').contains(&c)) {
        Some(chars)
    } else {
        None
    }
}

fn f32_to_bf16_le(v: f32) -> [u8; 2] {
    let bits = v.to_bits();
    let round = bits.wrapping_add(0x7FFF + ((bits >> 16) & 1));
    ((round >> 16) as u16).to_le_bytes()
}

/// Deterministic xorshift64* -> Box-Muller standard normal BF16 noise vector.
fn fill_gaussian_bf16(rng: &mut u64, out_bytes: &mut [u8]) {
    let mut next_u64 = || -> u64 {
        let mut x = *rng;
        if x == 0 {
            x = 0x9E37_79B9_7F4A_7C15;
        }
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        *rng = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    };
    let mut next_f32 = || -> f32 {
        // Uniform in (0, 1]
        let u = (next_u64() >> 40) as f32 * (1.0 / 16_777_216.0);
        u.max(1e-7)
    };
    let elems = out_bytes.len() / 2;
    let mut i = 0;
    while i < elems {
        let u1 = next_f32();
        let u2 = next_f32();
        let r = (-2.0f32 * u1.ln()).sqrt();
        let theta = std::f32::consts::TAU * u2;
        let z0 = f32_to_bf16_le(r * theta.cos());
        out_bytes[i * 2..i * 2 + 2].copy_from_slice(&z0);
        if i + 1 < elems {
            let z1 = f32_to_bf16_le(r * theta.sin());
            out_bytes[(i + 1) * 2..(i + 1) * 2 + 2].copy_from_slice(&z1);
        }
        i += 2;
    }
}

impl VoxCpmEngine {
    /// Load `voxcpm2.pkt`, `codec/audiovae.pkt` (or `audiovae.pkt`), and `tokenizer.json` from `dir` on CUDA `device`.
    pub fn start(dir: &Path, name: String, device: u8) -> Result<Self> {
        let vae_path = resolve_vae_packet(dir).ok_or_else(|| {
            RuntimeError::Msg(format!("{}: missing codec/{VAE_PACKET} or {VAE_PACKET}", dir.display()))
        })?;
        let Some(lm_pipe) = detect(dir)? else {
            return Err(RuntimeError::Msg(format!(
                "{}: not a {DRIVER} packet directory",
                dir.display()
            )));
        };
        let vae_asset = PacketAsset::load_if_present(&vae_path)?.ok_or_else(|| {
            RuntimeError::Msg(format!("{}: missing {VAE_PACKET}", dir.display()))
        })?;
        let vae_pipe = vae_asset
            .pipelines()
            .iter()
            .find(|p| p.name == "voxcpm.audiovae.v1")
            .cloned()
            .ok_or_else(|| {
                RuntimeError::Msg(format!("{}: lacks voxcpm.audiovae.v1 pipeline", vae_path.display()))
            })?;

        let sample_rate = require_param(&lm_pipe, "audio.sample_rate")? as u32;
        let max_slots = require_param(&lm_pipe, "voxcpm.max_slots")? as usize;
        let max_ctx = require_param(&lm_pipe, "voxcpm.max_ctx")? as usize;
        let hidden_size = require_param(&lm_pipe, "voxcpm.hidden_size")? as usize;
        let patch_size = require_param(&lm_pipe, "voxcpm.patch_size")? as usize;
        let feat_dim = require_param(&lm_pipe, "voxcpm.feat_dim")? as usize;
        let audio_start_token = require_param(&lm_pipe, "voxcpm.audio_start_token")? as u32;
        let default_cfg = (require_param(&lm_pipe, "voxcpm.cfg_milli")? as f32) / 1000.0;

        let prefill_text = parse_rungs(&lm_pipe.programs, "prefill_text.t", "");
        let prefill_packed = parse_rungs(&lm_pipe.programs, "prefill_text.packed.t", "");
        let lm_steps = parse_rungs(&lm_pipe.programs, "step.b", "");
        let vae_steps = parse_rungs(&vae_pipe.programs, "step.b", &format!(".f{patch_size}"));
        if prefill_text.is_empty() || lm_steps.is_empty() || vae_steps.is_empty() {
            return Err(RuntimeError::Msg(
                "voxcpm2 packets missing prefill/step programs".into(),
            ));
        }
        let max_prefill_tokens = prefill_text.last().map(|&(c, _)| c).unwrap_or(512);

        #[cfg(feature = "hf-tokenizer")]
        let tokenizer = {
            let tok_path = dir.join("tokenizer.json");
            let tok = tokenizers::Tokenizer::from_file(&tok_path).map_err(|e| {
                RuntimeError::Msg(format!("{}: tokenizer load failed: {e}", tok_path.display()))
            })?;
            Arc::new(tok)
        };
        #[cfg(not(feature = "hf-tokenizer"))]
        {
            return Err(RuntimeError::Msg(
                "voxcpm2 requires plowrt built with --features hf-tokenizer".into(),
            ));
        }

        let (tx, rx) = mpsc::channel::<Job>();
        let (ready_tx, ready_rx) = mpsc::sync_channel::<Result<()>>(1);
        let dead = Arc::new(AtomicBool::new(false));
        let dead_w = Arc::clone(&dead);
        let dir_w = dir.to_path_buf();
        let vae_path_w = vae_path.clone();

        std::thread::Builder::new()
            .name(format!("voxcpm-gpu{device}"))
            .spawn(move || {
                let init = (|| -> Result<(Box<dyn PacketRuntime>, LmHandles, Box<dyn PacketRuntime>, VaeHandles)> {
                    let lm_rt = load_packet_runtime_on(&dir_w.join(PACKET), "cuda", device)?.runtime;
                    let pf_packed = if !prefill_packed.is_empty() {
                        Some(PackedPrefillHandles {
                            tok_slot: require_tensor(lm_rt.as_ref(), &lm_pipe, "pf.tok_slot")?,
                            tok_pos: require_tensor(lm_rt.as_ref(), &lm_pipe, "pf.tok_pos")?,
                            req_last: require_tensor(lm_rt.as_ref(), &lm_pipe, "pf.req_last")?,
                            n_reqs: require_tensor(lm_rt.as_ref(), &lm_pipe, "pf.n_reqs")?,
                            out_lm: require_tensor(lm_rt.as_ref(), &lm_pipe, "pf.packed_out_lm")?,
                            out_res: require_tensor(lm_rt.as_ref(), &lm_pipe, "pf.packed_out_res")?,
                        })
                    } else {
                        None
                    };
                    let lm_h = LmHandles {
                        pf_ids: require_tensor(lm_rt.as_ref(), &lm_pipe, "pf.ids")?,
                        pf_tmask: require_tensor(lm_rt.as_ref(), &lm_pipe, "pf.tmask")?,
                        pf_slot: require_tensor(lm_rt.as_ref(), &lm_pipe, "pf.slot")?,
                        pf_seq_len: require_tensor(lm_rt.as_ref(), &lm_pipe, "pf.seq_len")?,
                        pf_out_lm: require_tensor(lm_rt.as_ref(), &lm_pipe, "pf.out_lm")?,
                        pf_out_res: require_tensor(lm_rt.as_ref(), &lm_pipe, "pf.out_res")?,
                        pf_packed,
                        st_lm_in: require_tensor(lm_rt.as_ref(), &lm_pipe, "step.lm_in")?,
                        st_res_in: require_tensor(lm_rt.as_ref(), &lm_pipe, "step.res_in")?,
                        st_cond_in: require_tensor(lm_rt.as_ref(), &lm_pipe, "step.cond_in")?,
                        st_z_in: require_tensor(lm_rt.as_ref(), &lm_pipe, "step.z_in")?,
                        st_slots: require_tensor(lm_rt.as_ref(), &lm_pipe, "step.slots")?,
                        st_pos: require_tensor(lm_rt.as_ref(), &lm_pipe, "step.pos")?,
                        st_cfg: require_tensor(lm_rt.as_ref(), &lm_pipe, "step.cfg")?,
                        st_out_latent: require_tensor(lm_rt.as_ref(), &lm_pipe, "step.out_latent")?,
                        st_out_stop: require_tensor(lm_rt.as_ref(), &lm_pipe, "step.out_stop")?,
                        st_out_lm: require_tensor(lm_rt.as_ref(), &lm_pipe, "step.out_lm")?,
                        st_out_res: require_tensor(lm_rt.as_ref(), &lm_pipe, "step.out_res")?,
                        st_out_cond: require_tensor(lm_rt.as_ref(), &lm_pipe, "step.out_cond")?,
                        prefill_text,
                        prefill_packed,
                        steps: lm_steps,
                        max_slots,
                        max_ctx,
                        hidden_size,
                        patch_size,
                        feat_dim,
                    };

                    let vae_rt = load_packet_runtime_on(&vae_path_w, "cuda", device)?.runtime;
                    let scales = require_param(&vae_pipe, "stream.scales")? as usize;
                    let mut n_tensors = Vec::with_capacity(scales);
                    for k in 0..scales {
                        let t = require_tensor(vae_rt.as_ref(), &vae_pipe, &format!("n.{k}"))?;
                        let rpf = require_param(&vae_pipe, &format!("n.{k}.rows_per_frame"))? as u32;
                        n_tensors.push((t, rpf));
                    }
                    let vae_h = VaeHandles {
                        latent: require_tensor(vae_rt.as_ref(), &vae_pipe, "latent")?,
                        pcm: require_tensor(vae_rt.as_ref(), &vae_pipe, "pcm")?,
                        slot: require_tensor(vae_rt.as_ref(), &vae_pipe, "slot")?,
                        pos: require_tensor(vae_rt.as_ref(), &vae_pipe, "pos")?,
                        n_tensors,
                        steps: vae_steps,
                        frame_samples: require_param(&vae_pipe, "audio.frame_samples")? as usize,
                        patch_size,
                    };
                    Ok((lm_rt, lm_h, vae_rt, vae_h))
                })();

                let (mut lm_rt, lm_h, mut vae_rt, vae_h) = match init {
                    Ok(v) => {
                        let _ = ready_tx.send(Ok(()));
                        v
                    }
                    Err(e) => {
                        dead_w.store(true, Ordering::Relaxed);
                        let _ = ready_tx.send(Err(e));
                        return;
                    }
                };

                worker_loop(lm_rt.as_mut(), &lm_h, vae_rt.as_mut(), &vae_h, rx, &dead_w);
            })
            .map_err(|e| RuntimeError::Msg(format!("voxcpm worker spawn failed: {e}")))?;

        ready_rx
            .recv()
            .map_err(|_| RuntimeError::Msg("voxcpm worker exited during init".into()))??;

        let spec = SpeechSpec {
            tags: None,
            voices: vec!["default".into()],
            languages: Vec::new(),
            default_language: None,
            sample_rate,
            temperature: 1.0,
            top_p: 1.0,
            repetition_penalty: None,
            max_tokens: max_ctx.min(2000),
            top_k: None,
            top_k_max: None,
            cfg_weight: Some(default_cfg),
            instructions: false,
            voice_cloning: false,
            clone_transcript: false,
            clone_audio_only: false,
            text_normalization: false,
        };

        Ok(Self {
            spec,
            name,
            dir: dir.to_path_buf(),
            tx,
            dead,
            #[cfg(feature = "hf-tokenizer")]
            tokenizer,
            audio_start_token,
            max_prefill_tokens,
            max_ctx,
            default_cfg,
        })
    }

    pub fn is_dead(&self) -> bool {
        self.dead.load(Ordering::Relaxed)
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    pub fn tokenize(&self, text: &str) -> Result<Vec<u32>> {
        #[cfg(feature = "hf-tokenizer")]
        {
            let enc = self
                .tokenizer
                .encode(text, false)
                .map_err(|e| RuntimeError::Msg(format!("voxcpm tokenize: {e}")))?;
            let mut ids = Vec::with_capacity(enc.len() + 1);
            for (tok, &id) in enc.get_tokens().iter().zip(enc.get_ids().iter()) {
                if let Some(chars) = split_multichar_cjk_token(tok) {
                    let mut all_ok = true;
                    let mut sub = Vec::with_capacity(chars.len());
                    for c in chars {
                        let mut buf = [0u8; 4];
                        let s = c.encode_utf8(&mut buf);
                        if let Some(cid) = self.tokenizer.token_to_id(s) {
                            sub.push(cid);
                        } else {
                            all_ok = false;
                            break;
                        }
                    }
                    if all_ok {
                        ids.extend_from_slice(&sub);
                        continue;
                    }
                }
                ids.push(id);
            }
            ids.push(self.audio_start_token);
            Ok(ids)
        }
        #[cfg(not(feature = "hf-tokenizer"))]
        {
            let _ = text;
            Err(RuntimeError::Msg("hf-tokenizer feature disabled".into()))
        }
    }

    /// Submit one text utterance and receive a stream of 48 kHz mono f32 PCM chunks (7,680 samples = 160 ms each).
    pub fn submit(
        &self,
        req: VoxCpmRequest,
    ) -> std::result::Result<
        tokio::sync::mpsc::UnboundedReceiver<std::result::Result<Vec<f32>, String>>,
        String,
    > {
        if self.is_dead() {
            return Err("voxcpm2 engine stopped".into());
        }
        let tokens = self.tokenize(&req.text).map_err(|e| e.to_string())?;
        if tokens.len() > self.max_prefill_tokens {
            return Err(format!(
                "input has {} tokens, exceeding max prefill capacity {}",
                tokens.len(),
                self.max_prefill_tokens
            ));
        }
        let target_text_len = tokens.len().saturating_sub(1).max(1);
        let max_len = req
            .max_len
            .min(target_text_len * 6 + 10)
            .min(self.max_ctx.saturating_sub(tokens.len() + 1))
            .max(req.min_len + 1);
        let cfg_value = if req.cfg_value > 0.0 {
            req.cfg_value
        } else {
            self.default_cfg
        };
        let (out_tx, out_rx) = tokio::sync::mpsc::unbounded_channel();
        self.tx
            .send(Job {
                tokens,
                cfg_value,
                seed: req.seed,
                min_len: req.min_len,
                max_len,
                out: out_tx,
            })
            .map_err(|_| "voxcpm2 worker channel closed".to_string())?;
        Ok(out_rx)
    }
}

fn worker_loop(
    lm_rt: &mut dyn PacketRuntime,
    lm: &LmHandles,
    vae_rt: &mut dyn PacketRuntime,
    vae: &VaeHandles,
    rx: mpsc::Receiver<Job>,
    dead: &Arc<AtomicBool>,
) {
    let mut free_slots: VecDeque<u32> = (0..lm.max_slots as u32).collect();
    let mut pending: VecDeque<Job> = VecDeque::new();
    let mut active: Vec<ActiveSlot> = Vec::with_capacity(lm.max_slots);

    let lm_bytes = lm.hidden_size * 2;
    let patch_elems = lm.patch_size * lm.feat_dim;
    let patch_bf16_bytes = patch_elems * 2;
    let chunk_samples = vae.patch_size * vae.frame_samples;

    // Reusable host staging buffers
    let max_b = lm.max_slots;
    let mut st_lm_buf = vec![0u8; max_b * lm_bytes];
    let mut st_res_buf = vec![0u8; max_b * lm_bytes];
    let mut st_cond_buf = vec![0u8; max_b * patch_bf16_bytes];
    let mut st_z_buf = vec![0u8; max_b * patch_bf16_bytes];
    let mut st_slots_buf = vec![0u32; max_b];
    let mut st_pos_buf = vec![0u32; max_b];
    let mut st_cfg_buf = vec![0f32; max_b];
    let mut st_stop_buf = vec![0f32; max_b * 2];
    let mut st_latent_buf = vec![0u8; max_b * patch_elems * 4];
    let mut vae_pos_buf = vec![0u32; max_b];
    let mut vae_pcm_buf = vec![0f32; max_b * chunk_samples];

    // AudioVAE per-scale row counts are constant across all steps (patch_size * rows_per_frame);
    // upload once for all slots instead of repeating 7 synchronous H2D copies on every step.
    for &(n_t, rpf) in &vae.n_tensors {
        let rows = (vae.patch_size as u32) * rpf;
        let vae_n_init = vec![rows; max_b];
        if let Err(e) = vae_rt.write_tensor_at(n_t, 0, as_bytes(&vae_n_init)) {
            tracing::error!("voxcpm2 vae n_tensor init failed: {e}");
            dead.store(true, Ordering::Relaxed);
            return;
        }
    }

    loop {
        // Block when completely idle; drain non-blocking when active so continuous batching never stalls.
        if active.is_empty() && pending.is_empty() {
            match rx.recv() {
                Ok(job) => pending.push_back(job),
                Err(_) => break,
            }
        }
        while let Ok(job) = rx.try_recv() {
            pending.push_back(job);
        }

        // Admit pending jobs into free slots (packed multi-request prefill when >=2 jobs queued)
        while !free_slots.is_empty() && !pending.is_empty() {
            // Drop closed clients up front
            while pending.front().is_some_and(|j| j.out.is_closed()) {
                pending.pop_front();
            }
            if pending.is_empty() {
                break;
            }
            if let (Some(pk), Some(&(max_pk_cap, _))) =
                (lm.pf_packed.as_ref(), lm.prefill_packed.last())
            {
                if pending.len() >= 2 && free_slots.len() >= 2 && pending[0].tokens.len() <= max_pk_cap {
                    let mut batch_jobs: Vec<(u32, Job)> = Vec::new();
                    let mut tot_toks = 0usize;
                    while !free_slots.is_empty() && !pending.is_empty() {
                        if pending[0].out.is_closed() {
                            pending.pop_front();
                            continue;
                        }
                        let tlen = pending[0].tokens.len();
                        if !batch_jobs.is_empty() && tot_toks + tlen > max_pk_cap {
                            break;
                        }
                        if tlen > max_pk_cap {
                            break;
                        }
                        let slot_id = free_slots.pop_front().unwrap();
                        let job = pending.pop_front().unwrap();
                        tot_toks += tlen;
                        batch_jobs.push((slot_id, job));
                    }
                    if batch_jobs.len() >= 2 {
                        match run_prefill_packed(lm_rt, lm, pk, &batch_jobs, tot_toks) {
                            Ok(slots) => active.extend(slots),
                            Err(e) => {
                                let msg = e.to_string();
                                for (slot_id, job) in batch_jobs {
                                    let _ = job.out.send(Err(msg.clone()));
                                    free_slots.push_back(slot_id);
                                }
                            }
                        }
                        continue;
                    } else if let Some((slot_id, job)) = batch_jobs.pop() {
                        match run_prefill(lm_rt, lm, slot_id, &job) {
                            Ok(slot) => active.push(slot),
                            Err(e) => {
                                let _ = job.out.send(Err(e.to_string()));
                                free_slots.push_back(slot_id);
                            }
                        }
                        continue;
                    }
                }
            }
            let job = pending.pop_front().unwrap();
            let slot_id = free_slots.pop_front().unwrap();
            match run_prefill(lm_rt, lm, slot_id, &job) {
                Ok(slot) => active.push(slot),
                Err(e) => {
                    let _ = job.out.send(Err(e.to_string()));
                    free_slots.push_back(slot_id);
                }
            }
        }

        if active.is_empty() {
            continue;
        }

        // Drop any slots whose HTTP client already disconnected before spending GPU time
        let mut i = 0;
        while i < active.len() {
            if active[i].out.is_closed() {
                let dropped = active.swap_remove(i);
                free_slots.push_back(dropped.slot_id);
            } else {
                i += 1;
            }
        }
        if active.is_empty() {
            continue;
        }

        let k = active.len();
        let Some(&(b_cap, lm_prog)) = lm.steps.iter().find(|&&(cap, _)| cap >= k) else {
            tracing::error!(k, "voxcpm: no step rung covers active batch");
            dead.store(true, Ordering::Relaxed);
            break;
        };
        let Some(&(_, vae_prog)) = vae.steps.iter().find(|&&(cap, _)| cap == b_cap) else {
            tracing::error!(b_cap, "voxcpm: no audiovae rung matches batch {b_cap}");
            dead.store(true, Ordering::Relaxed);
            break;
        };

        // Pack active lanes 0..k
        for (idx, s) in active.iter_mut().enumerate() {
            st_lm_buf[idx * lm_bytes..(idx + 1) * lm_bytes].copy_from_slice(&s.lm_hidden);
            st_res_buf[idx * lm_bytes..(idx + 1) * lm_bytes].copy_from_slice(&s.res_hidden);
            st_cond_buf[idx * patch_bf16_bytes..(idx + 1) * patch_bf16_bytes]
                .copy_from_slice(&s.cond);
            fill_gaussian_bf16(
                &mut s.rng,
                &mut st_z_buf[idx * patch_bf16_bytes..(idx + 1) * patch_bf16_bytes],
            );
            st_slots_buf[idx] = s.slot_id;
            st_pos_buf[idx] = s.pos;
            st_cfg_buf[idx] = s.cfg_value;
            vae_pos_buf[idx] = s.step_idx as u32;
        }
        // Pad unused lanes k..b_cap onto free slots (pos=0) so active KV/VAE states are never overwritten.
        let mut pad_iter = free_slots.iter().copied();
        for idx in k..b_cap {
            let pad_slot = pad_iter.next().unwrap_or(0);
            st_slots_buf[idx] = pad_slot;
            st_pos_buf[idx] = 0;
            st_cfg_buf[idx] = 2.0;
            vae_pos_buf[idx] = 0;
        }

        // Run LM + LocDiT + LocEnc step.b{b_cap}
        let step_res = (|| -> Result<()> {
            lm_rt.write_tensors(&[
                PacketWrite {
                    tensor: lm.st_lm_in,
                    offset: 0,
                    data: PacketData::Host(&st_lm_buf[..b_cap * lm_bytes]),
                },
                PacketWrite {
                    tensor: lm.st_res_in,
                    offset: 0,
                    data: PacketData::Host(&st_res_buf[..b_cap * lm_bytes]),
                },
                PacketWrite {
                    tensor: lm.st_cond_in,
                    offset: 0,
                    data: PacketData::Host(&st_cond_buf[..b_cap * patch_bf16_bytes]),
                },
                PacketWrite {
                    tensor: lm.st_z_in,
                    offset: 0,
                    data: PacketData::Host(&st_z_buf[..b_cap * patch_bf16_bytes]),
                },
                PacketWrite {
                    tensor: lm.st_slots,
                    offset: 0,
                    data: PacketData::Host(as_bytes(&st_slots_buf[..b_cap])),
                },
                PacketWrite {
                    tensor: lm.st_pos,
                    offset: 0,
                    data: PacketData::Host(as_bytes(&st_pos_buf[..b_cap])),
                },
                PacketWrite {
                    tensor: lm.st_cfg,
                    offset: 0,
                    data: PacketData::Host(as_bytes(&st_cfg_buf[..b_cap])),
                },
            ])?;
            lm_rt.run(lm_prog)?;

            // Read 32 KB latents + per-step states into reusable host buffers (avoids per-step cuMemAlloc/cuMemFree in snapshot_tensor).
            lm_rt.read_tensor_at(lm.st_out_latent, 0, &mut st_latent_buf[..b_cap * patch_elems * 4])?;
            lm_rt.read_tensor_at(lm.st_out_stop, 0, as_bytes_mut(&mut st_stop_buf[..k * 2]))?;
            lm_rt.read_tensor_at(lm.st_out_lm, 0, &mut st_lm_buf[..k * lm_bytes])?;
            lm_rt.read_tensor_at(lm.st_out_res, 0, &mut st_res_buf[..k * lm_bytes])?;
            lm_rt.read_tensor_at(lm.st_out_cond, 0, &mut st_cond_buf[..k * patch_bf16_bytes])?;

            vae_rt.write_tensors(&[
                PacketWrite {
                    tensor: vae.latent,
                    offset: 0,
                    data: PacketData::Host(&st_latent_buf[..b_cap * patch_elems * 4]),
                },
                PacketWrite {
                    tensor: vae.slot,
                    offset: 0,
                    data: PacketData::Host(as_bytes(&st_slots_buf[..b_cap])),
                },
                PacketWrite {
                    tensor: vae.pos,
                    offset: 0,
                    data: PacketData::Host(as_bytes(&vae_pos_buf[..b_cap])),
                },
            ])?;
            vae_rt.run(vae_prog)?;
            vae_rt.read_tensor_at(
                vae.pcm,
                0,
                as_bytes_mut(&mut vae_pcm_buf[..k * chunk_samples]),
            )?;
            Ok(())
        })();

        if let Err(e) = step_res {
            let msg = format!("voxcpm2 step failed: {e}");
            tracing::error!("{msg}");
            for s in active.drain(..) {
                let _ = s.out.send(Err(msg.clone()));
                free_slots.push_back(s.slot_id);
            }
            continue;
        }

        // Dispatch PCM chunks, advance states, and retire finished utterances
        let mut next_active = Vec::with_capacity(active.len());
        for (idx, mut s) in active.drain(..).enumerate() {
            let pcm = vae_pcm_buf[idx * chunk_samples..(idx + 1) * chunk_samples].to_vec();
            let stop_flag = st_stop_buf[idx * 2 + 1] > st_stop_buf[idx * 2];
            let send_ok = s.out.send(Ok(pcm)).is_ok();
            let finished = !send_ok
                || (s.step_idx > s.min_len && stop_flag)
                || s.step_idx + 1 >= s.max_len
                || (s.pos as usize) + 1 >= lm.max_ctx;
            if finished {
                free_slots.push_back(s.slot_id);
            } else {
                s.lm_hidden
                    .copy_from_slice(&st_lm_buf[idx * lm_bytes..(idx + 1) * lm_bytes]);
                s.res_hidden
                    .copy_from_slice(&st_res_buf[idx * lm_bytes..(idx + 1) * lm_bytes]);
                s.cond.copy_from_slice(
                    &st_cond_buf[idx * patch_bf16_bytes..(idx + 1) * patch_bf16_bytes],
                );
                s.pos += 1;
                s.step_idx += 1;
                next_active.push(s);
            }
        }
        active = next_active;
    }
}

fn run_prefill(
    lm_rt: &mut dyn PacketRuntime,
    lm: &LmHandles,
    slot_id: u32,
    job: &Job,
) -> Result<ActiveSlot> {
    let seq_len = job.tokens.len();
    let &(t_cap, prog) = lm
        .prefill_text
        .iter()
        .find(|&&(cap, _)| cap >= seq_len)
        .ok_or_else(|| {
            RuntimeError::Msg(format!(
                "voxcpm prefill: seq_len {seq_len} exceeds max capacity"
            ))
        })?;

    let mut ids = vec![0u32; t_cap];
    let mut tmask = vec![0f32; t_cap];
    ids[..seq_len].copy_from_slice(&job.tokens);
    tmask[..seq_len].fill(1.0);
    let slot_arr = [slot_id];
    let len_arr = [seq_len as u32];

    lm_rt.write_tensors(&[
        PacketWrite {
            tensor: lm.pf_ids,
            offset: 0,
            data: PacketData::Host(as_bytes(&ids)),
        },
        PacketWrite {
            tensor: lm.pf_tmask,
            offset: 0,
            data: PacketData::Host(as_bytes(&tmask)),
        },
        PacketWrite {
            tensor: lm.pf_slot,
            offset: 0,
            data: PacketData::Host(as_bytes(&slot_arr)),
        },
        PacketWrite {
            tensor: lm.pf_seq_len,
            offset: 0,
            data: PacketData::Host(as_bytes(&len_arr)),
        },
    ])?;
    lm_rt.run(prog)?;

    let lm_bytes = lm.hidden_size * 2;
    let mut lm_hidden = vec![0u8; lm_bytes];
    let mut res_hidden = vec![0u8; lm_bytes];
    lm_rt.read_tensor_at(lm.pf_out_lm, 0, &mut lm_hidden)?;
    lm_rt.read_tensor_at(lm.pf_out_res, 0, &mut res_hidden)?;

    Ok(ActiveSlot {
        slot_id,
        pos: seq_len as u32,
        step_idx: 0,
        min_len: job.min_len,
        max_len: job.max_len,
        cfg_value: job.cfg_value,
        rng: job.seed ^ 0x517C_C1B7_2722_0A95,
        lm_hidden,
        res_hidden,
        cond: vec![0u8; lm.patch_size * lm.feat_dim * 2],
        out: job.out.clone(),
    })
}

fn run_prefill_packed(
    lm_rt: &mut dyn PacketRuntime,
    lm: &LmHandles,
    pk: &PackedPrefillHandles,
    batch: &[(u32, Job)],
    tot_toks: usize,
) -> Result<Vec<ActiveSlot>> {
    let &(t_cap, prog) = lm
        .prefill_packed
        .iter()
        .find(|&&(cap, _)| cap >= tot_toks)
        .ok_or_else(|| {
            RuntimeError::Msg(format!(
                "voxcpm packed prefill: {tot_toks} tokens exceeds max capacity"
            ))
        })?;
    let n_reqs = batch.len();
    let mut ids = vec![0u32; t_cap];
    let mut tmask = vec![0f32; t_cap];
    let mut tok_slot = vec![0u32; t_cap];
    let mut tok_pos = vec![0u32; t_cap];
    let mut req_last = vec![0u32; n_reqs];
    let mut off = 0usize;
    for (r, (slot_id, job)) in batch.iter().enumerate() {
        let len = job.tokens.len();
        ids[off..off + len].copy_from_slice(&job.tokens);
        tmask[off..off + len].fill(1.0);
        tok_slot[off..off + len].fill(*slot_id);
        for p in 0..len {
            tok_pos[off + p] = p as u32;
        }
        req_last[r] = (off + len - 1) as u32;
        off += len;
    }
    let n_tok_arr = [tot_toks as u32];
    let n_reqs_arr = [n_reqs as u32];

    lm_rt.write_tensors(&[
        PacketWrite {
            tensor: lm.pf_ids,
            offset: 0,
            data: PacketData::Host(as_bytes(&ids)),
        },
        PacketWrite {
            tensor: lm.pf_tmask,
            offset: 0,
            data: PacketData::Host(as_bytes(&tmask)),
        },
        PacketWrite {
            tensor: lm.pf_seq_len,
            offset: 0,
            data: PacketData::Host(as_bytes(&n_tok_arr)),
        },
        PacketWrite {
            tensor: pk.tok_slot,
            offset: 0,
            data: PacketData::Host(as_bytes(&tok_slot)),
        },
        PacketWrite {
            tensor: pk.tok_pos,
            offset: 0,
            data: PacketData::Host(as_bytes(&tok_pos)),
        },
        PacketWrite {
            tensor: pk.req_last,
            offset: 0,
            data: PacketData::Host(as_bytes(&req_last)),
        },
        PacketWrite {
            tensor: pk.n_reqs,
            offset: 0,
            data: PacketData::Host(as_bytes(&n_reqs_arr)),
        },
    ])?;
    lm_rt.run(prog)?;

    let lm_bytes = lm.hidden_size * 2;
    let mut all_lm = vec![0u8; n_reqs * lm_bytes];
    let mut all_res = vec![0u8; n_reqs * lm_bytes];
    lm_rt.read_tensor_at(pk.out_lm, 0, &mut all_lm)?;
    lm_rt.read_tensor_at(pk.out_res, 0, &mut all_res)?;

    let mut out = Vec::with_capacity(n_reqs);
    for (r, &(slot_id, ref job)) in batch.iter().enumerate() {
        out.push(ActiveSlot {
            slot_id,
            pos: job.tokens.len() as u32,
            step_idx: 0,
            min_len: job.min_len,
            max_len: job.max_len,
            cfg_value: job.cfg_value,
            rng: job.seed ^ 0x517C_C1B7_2722_0A95,
            lm_hidden: all_lm[r * lm_bytes..(r + 1) * lm_bytes].to_vec(),
            res_hidden: all_res[r * lm_bytes..(r + 1) * lm_bytes].to_vec(),
            cond: vec![0u8; lm.patch_size * lm.feat_dim * 2],
            out: job.out.clone(),
        });
    }
    Ok(out)
}

fn as_bytes<T>(s: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, std::mem::size_of_val(s)) }
}

fn as_bytes_mut<T>(s: &mut [T]) -> &mut [u8] {
    unsafe { std::slice::from_raw_parts_mut(s.as_mut_ptr() as *mut u8, std::mem::size_of_val(s)) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cjk_multichar_splitting_matches_voxcpm_contract() {
        assert_eq!(split_multichar_cjk_token("你好"), Some(vec!['你', '好']));
        assert_eq!(split_multichar_cjk_token("世界和平"), Some(vec!['世', '界', '和', '平']));
        assert_eq!(split_multichar_cjk_token("你"), None);
        assert_eq!(split_multichar_cjk_token("hello"), None);
        assert_eq!(split_multichar_cjk_token("你好!"), None);
    }

    #[test]
    fn gaussian_bf16_is_deterministic_and_unit_normal() {
        let mut r1 = 42u64;
        let mut r2 = 42u64;
        let mut b1 = vec![0u8; 4096 * 2];
        let mut b2 = vec![0u8; 4096 * 2];
        fill_gaussian_bf16(&mut r1, &mut b1);
        fill_gaussian_bf16(&mut r2, &mut b2);
        assert_eq!(b1, b2);
        let vals: Vec<f32> = b1
            .chunks_exact(2)
            .map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16))
            .collect();
        let mean = vals.iter().sum::<f32>() / vals.len() as f32;
        let var = vals.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / vals.len() as f32;
        assert!(mean.abs() < 0.08, "mean={mean}");
        assert!((var - 1.0).abs() < 0.12, "var={var}");
    }
}
