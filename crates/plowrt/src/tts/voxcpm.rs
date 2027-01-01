//! Native continuous-batching VoxCPM2 TTS engine (`tts.voxcpm.v1` + `voxcpm.audiovae.v1`).
//!
//! Loads `voxcpm2.pkt` (BF16 `base_lm` + `residual_lm` + `LocEnc` + 9-step Euler CFM `LocDiT`)
//! and sibling `audiovae.pkt` (FP32 48 kHz causal streaming AudioVAE V2) on the packet runtime.
//! One dedicated GPU worker thread prefills arriving requests and continuously batches all active
//! utterances into a single `step.b{B}` + `audiovae step.b{B}.f4` launch per 160 ms audio patch,
//! streaming 48 kHz PCM chunks immediately as each patch finishes.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, OnceLock};
use std::time::{Duration, Instant};

use plow_asset::packet_pipeline::PacketPipeline;

use super::api::SpeechSpec;
use super::voice_prefix::{Clip, VoicePrefixes};
use crate::exec::packet_runtime::{
    load_packet_runtime_on, PacketAsset, PacketData, PacketRuntime, PacketTensor, PacketWrite,
};
use crate::obs::{bucket::Family, Metrics};
use crate::sched::playback::{gathers_burst, PlaybackLoad, StepPacer};
use crate::sched::rungs::{admit, DecodeRungs, RungPolicy};
use crate::{Result, RuntimeError};

pub const PACKET: &str = "voxcpm2.pkt";
pub const VAE_PACKET: &str = "audiovae.pkt";
pub const DRIVER: &str = "tts.voxcpm.v1";
pub const VAE_DRIVER: &str = "forward.v1";

/// Request submitted to [`VoxCpmEngine::submit`].
pub struct VoxCpmRequest {
    pub text: String,
    /// Optional free-text voice/style description (VoxCPM2 Voice Design `(instructions)text`).
    pub instructions: Option<String>,
    /// Optional reference audio mono f32 PCM at [`VoxCpmEngine::clone_input`]'s sample rate (16 kHz).
    pub ref_pcm: Option<Vec<f32>>,
    /// Optional reference transcript (omitted: controllable cloning; set: continuation cloning).
    pub ref_text: Option<String>,
    pub cfg_value: f32,
    pub inference_timesteps: usize,
    pub seed: u64,
    pub min_len: usize,
    pub max_len: usize,
}

/// Handle to a running VoxCPM2 continuous-batching engine on one CUDA device.
pub struct VoxCpmEngine {
    pub spec: SpeechSpec,
    dir: PathBuf,
    tx: mpsc::Sender<Job>,
    queued: Arc<AtomicUsize>,
    max_queued: usize,
    dead: Arc<AtomicBool>,
    /// Where the worker counts, once the engine serves a model.
    metrics: Arc<OnceLock<Arc<Metrics>>>,
    #[cfg(feature = "hf-tokenizer")]
    tokenizer: Arc<tokenizers::Tokenizer>,
    audio_start_token: u32,
    max_prefill_tokens: usize,
    max_prefill_full_tokens: usize,
    max_ctx: usize,
    default_cfg: f32,
    default_steps: usize,
    clone_rate: Option<u32>,
    enc_frame_samples: usize,
    patch_size: usize,
}

struct Job {
    tokens: Vec<u32>,
    clip: Option<Clip>,
    /// The clip's latents, once [`Clips`] has them.
    latents: Option<Arc<Vec<u8>>>,
    /// True when `ref_text` was provided (continuation cloning); false for controllable cloning.
    continuation: bool,
    cfg_value: f32,
    inference_timesteps: usize,
    seed: u64,
    min_len: usize,
    max_len: usize,
    submitted: Instant,
    _ticket: QueueTicket,
    out: tokio::sync::mpsc::UnboundedSender<std::result::Result<Vec<f32>, String>>,
}

impl Job {
    /// The reference clip whose prompt rows other requests can reuse: with a transcript the text
    /// comes first, and nothing before the audio depends on the voice alone.
    fn voice(&self) -> Option<&Clip> {
        self.clip.as_ref().filter(|_| !self.continuation)
    }

    /// Whether it can join a packed text prefill.
    fn packable(&self, voices: &VoicePrefixes) -> bool {
        self.clip.is_none() || self.voice().is_some_and(|v| voices.contains(v))
    }
}

/// Reference clips on their way into prompts. The encoder streams in one slot, so one clip at a
/// time, and between steps, a few patches at once: a clip takes the GPU for 6 % of its length on an
/// L4, and in one go every playing stream would wait for it.
#[derive(Default)]
struct Clips {
    waiting: VecDeque<Job>,
    /// The first waiting job's latents so far; the encoder's state belongs to them.
    partial: Vec<u8>,
    /// The latents of recent clips, most recently used last.
    recent: Vec<([u8; 32], Arc<Vec<u8>>)>,
}

impl Clips {
    const RECENT: usize = 8;

    fn recall(&mut self, clip: &Clip) -> Option<Arc<Vec<u8>>> {
        let i = self.recent.iter().position(|(key, _)| *key == clip.key)?;
        let hit = self.recent.remove(i);
        let latents = Arc::clone(&hit.1);
        self.recent.push(hit);
        Some(latents)
    }

    fn keep(&mut self, clip: [u8; 32], latents: Vec<u8>) -> Arc<Vec<u8>> {
        if self.recent.len() >= Self::RECENT {
            self.recent.remove(0);
        }
        let latents = Arc::new(latents);
        self.recent.push((clip, Arc::clone(&latents)));
        latents
    }

    /// Takes the requests whose clip has yet to be encoded out of `pending`.
    fn take(&mut self, pending: &mut VecDeque<Job>, voices: &VoicePrefixes) {
        let mut i = 0;
        while i < pending.len() {
            let job = &mut pending[i];
            if let (None, Some(clip)) = (&job.latents, &job.clip) {
                let held = job.voice().is_some_and(|v| voices.contains(v));
                if !held {
                    let Some(latents) = self.recall(clip) else {
                        self.waiting.extend(pending.remove(i));
                        continue;
                    };
                    job.latents = Some(latents);
                }
            }
            i += 1;
        }
    }

    /// The latents of a request that left [`Self::take`] with its voice held, and lost it since.
    fn encode_whole(
        &mut self,
        vae_rt: &mut dyn PacketRuntime,
        vae: &VaeHandles,
        clip: &Clip,
        feat_dim: usize,
    ) -> Result<Arc<Vec<u8>>> {
        if let Some(latents) = self.recall(clip) {
            return Ok(latents);
        }
        // The waiting clip starts over: this one takes the encoder's state.
        self.partial.clear();
        let mut latents = Vec::new();
        while !encode_patch(vae_rt, vae, &clip.pcm, feat_dim, &mut latents)? {}
        Ok(self.keep(clip.key, latents))
    }

    /// Encodes for about `budget`, one patch at least, and gives the requests whose clip is done
    /// back to the head of `pending`.
    fn run(
        &mut self,
        vae_rt: &mut dyn PacketRuntime,
        vae: &VaeHandles,
        feat_dim: usize,
        budget: Duration,
        pending: &mut VecDeque<Job>,
    ) {
        let start = Instant::now();
        while let Some(job) = self.waiting.front() {
            if job.out.is_closed() {
                self.waiting.pop_front();
                self.partial.clear();
                continue;
            }
            let clip = job.clip.as_ref().expect("only jobs with a clip wait");
            match encode_patch(vae_rt, vae, &clip.pcm, feat_dim, &mut self.partial) {
                Ok(false) => {}
                Ok(true) => {
                    let key = clip.key;
                    let latents = std::mem::take(&mut self.partial);
                    let latents = self.keep(key, latents);
                    // Others may have asked for the same clip meanwhile.
                    for at in (0..self.waiting.len()).rev() {
                        if self.waiting[at].clip.as_ref().is_some_and(|c| c.key == key) {
                            if let Some(mut job) = self.waiting.remove(at) {
                                job.latents = Some(Arc::clone(&latents));
                                pending.push_front(job);
                            }
                        }
                    }
                }
                Err(e) => {
                    let _ = job.out.send(Err(e.to_string()));
                    self.waiting.pop_front();
                    self.partial.clear();
                }
            }
            if start.elapsed() >= budget {
                break;
            }
        }
    }
}

/// Requests that may wait per stream of the widest step, unless `PLOW_MAX_QUEUED_REQUESTS` says.
const QUEUED_PER_STREAM: usize = 4;

/// A place in the queue, given back when its request's prefill is done (or it is dropped).
struct QueueTicket(Arc<AtomicUsize>);

impl QueueTicket {
    fn take(queued: &Arc<AtomicUsize>, limit: usize) -> Option<Self> {
        let ticket = Self(Arc::clone(queued));
        (queued.fetch_add(1, Ordering::Relaxed) < limit).then_some(ticket)
    }
}

impl Drop for QueueTicket {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Relaxed);
    }
}

struct DynStepHandles {
    st_t_emb: PacketTensor,
    st_dt: PacketTensor,
    heads: Vec<(usize, usize)>,
    dit_steps: Vec<(usize, usize)>,
    tails: Vec<(usize, usize)>,
    time_mlp: TimeMlp,
}

struct TimeMlp {
    dim: usize,
    t_w1: Vec<f32>,
    t_b1: Vec<f32>,
    t_w2: Vec<f32>,
    t_b2: Vec<f32>,
    dt_w1: Vec<f32>,
    dt_b1: Vec<f32>,
    dt_w2: Vec<f32>,
    dt_b2: Vec<f32>,
}

impl TimeMlp {
    fn load(dir: &Path) -> Option<Self> {
        let candidates = [
            dir.join("time_mlp.safetensors"),
            dir.join("prep/lm/time_mlp.safetensors"),
            dir.join("lm/time_mlp.safetensors"),
        ];
        let path = candidates.into_iter().find(|p| p.is_file())?;
        let bytes = std::fs::read(&path).ok()?;
        let st = safetensors::SafeTensors::deserialize(&bytes).ok()?;
        let read_f32 = |name: &str| -> Option<Vec<f32>> {
            let t = st.tensor(name).ok()?;
            if t.dtype() != safetensors::Dtype::F32 {
                return None;
            }
            Some(
                t.data()
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect(),
            )
        };
        let t_b2 = read_f32("time_mlp.linear_2.bias")?;
        let dim = t_b2.len();
        Some(Self {
            dim,
            t_w1: read_f32("time_mlp.linear_1.weight")?,
            t_b1: read_f32("time_mlp.linear_1.bias")?,
            t_w2: read_f32("time_mlp.linear_2.weight")?,
            t_b2,
            dt_w1: read_f32("delta_time_mlp.linear_1.weight")?,
            dt_b1: read_f32("delta_time_mlp.linear_1.bias")?,
            dt_w2: read_f32("delta_time_mlp.linear_2.weight")?,
            dt_b2: read_f32("delta_time_mlp.linear_2.bias")?,
        })
    }

    fn run_mlp(x: &[f32], w1: &[f32], b1: &[f32], w2: &[f32], b2: &[f32]) -> Vec<f32> {
        let d_in = x.len();
        let d_hid = b1.len();
        let d_out = b2.len();
        let mut h = vec![0.0f32; d_hid];
        for r in 0..d_hid {
            let row = &w1[r * d_in..(r + 1) * d_in];
            let mut acc = b1[r];
            for c in 0..d_in {
                acc += x[c] * row[c];
            }
            h[r] = acc / (1.0 + (-acc).exp());
        }
        let mut out = vec![0.0f32; d_out];
        for r in 0..d_out {
            let row = &w2[r * d_hid..(r + 1) * d_hid];
            let mut acc = b2[r];
            for c in 0..d_hid {
                acc += h[c] * row[c];
            }
            out[r] = acc;
        }
        out
    }

    fn sinusoidal(&self, t: f32) -> Vec<f32> {
        let half = self.dim / 2;
        let step = 10000.0f32.ln() / (half - 1) as f32;
        let mut out = vec![0.0f32; self.dim];
        for i in 0..half {
            let ang = 1000.0 * t * (-(i as f32) * step).exp();
            out[i] = ang.sin();
            out[half + i] = ang.cos();
        }
        out
    }

    /// Exact VoxCPM2 sway-sampled Euler schedule `(t_emb_bf16, dt)` for `n_steps` (starting at `zero_init_steps`).
    fn schedule(&self, n_steps: usize, zero_init_steps: usize) -> Vec<(Vec<u8>, f32)> {
        let n_steps = n_steps.max(1);
        let sway_coef = 1.0f32;
        let t_span: Vec<f32> = (0..=n_steps)
            .map(|i| {
                let lin = 1.0 - (i as f32) / (n_steps as f32);
                lin + sway_coef * ((std::f32::consts::FRAC_PI_2 * lin).cos() - 1.0 + lin)
            })
            .collect();
        let dt_zero = Self::run_mlp(
            &self.sinusoidal(0.0),
            &self.dt_w1,
            &self.dt_b1,
            &self.dt_w2,
            &self.dt_b2,
        );
        let mut t = t_span[0];
        let mut dt = t_span[0] - t_span[1];
        let mut out = Vec::with_capacity(n_steps);
        let skip = if n_steps > zero_init_steps {
            zero_init_steps
        } else {
            0
        };
        for step in 1..t_span.len() {
            if step - 1 >= skip {
                let te = Self::run_mlp(
                    &self.sinusoidal(t),
                    &self.t_w1,
                    &self.t_b1,
                    &self.t_w2,
                    &self.t_b2,
                );
                let mut bf = Vec::with_capacity(self.dim * 2);
                for i in 0..self.dim {
                    bf.extend_from_slice(&f32_to_bf16_le(te[i] + dt_zero[i]));
                }
                out.push((bf, dt));
            }
            t -= dt;
            if step < t_span.len() - 1 {
                dt = t - t_span[step + 1];
            }
        }
        out
    }
}

struct AudioPrefillHandles {
    pf_amask: PacketTensor,
    pf_feat: PacketTensor,
    prefill_full: Vec<(usize, usize)>,
}

struct VaeEncHandles {
    pcm: PacketTensor,
    latent: PacketTensor,
    slot: PacketTensor,
    pos: PacketTensor,
    n_tensors: Vec<(PacketTensor, u32)>,
    prog: usize,
    frame_samples: usize,
}

struct LmHandles {
    pf_ids: PacketTensor,
    pf_tmask: PacketTensor,
    pf_slot: PacketTensor,
    pf_seq_len: PacketTensor,
    pf_out_lm: PacketTensor,
    pf_out_res: PacketTensor,
    pf_packed: Option<PackedPrefillHandles>,
    pf_audio: Option<AudioPrefillHandles>,
    dyn_step: Option<DynStepHandles>,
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
    /// `(batch, step_audio, step_tail)`: the fused step in two launches, audio first.
    split_steps: Vec<(usize, usize, usize)>,
    /// `(batch, rows, program)` sorted: the step tail with a packed text prefill in the same pass.
    ride_tails: Vec<(usize, usize, usize)>,
    max_slots: usize,
    scratch_slot: Option<u32>,
    max_step_batch: usize,
    max_ctx: usize,
    sample_rate: u32,
    hidden_size: usize,
    patch_size: usize,
    feat_dim: usize,
    ref_audio_start_token: u32,
    ref_audio_end_token: u32,
    default_steps: usize,
    zero_init_steps: usize,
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
    enc: Option<VaeEncHandles>,
    max_slots: usize,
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
    inference_timesteps: usize,
    rng: u64,
    submitted: Instant,
    /// When its prefill started and ended.
    prefill: (Instant, Instant),
    first_chunk_at: Option<Instant>,
    chunks_emitted: u32,
    lm_hidden: Vec<u8>,  // [hidden_size * 2] BF16 bytes
    res_hidden: Vec<u8>, // [hidden_size * 2] BF16 bytes
    cond: Vec<u8>,       // [patch_size * feat_dim * 2] BF16 bytes
    out: tokio::sync::mpsc::UnboundedSender<std::result::Result<Vec<f32>, String>>,
}

/// Streams per AudioVAE decode. On an L4 a decode of 16 takes 7.4 ms and one of 32 16.9 ms: past 16
/// its 48 kHz activations leave the 48 MiB L2. A group's audio also leaves before the next one runs.
const VAE_MAX_BATCH: usize = 16;

impl ActiveSlot {
    /// Audio sent beyond what has played since the first chunk; `None` before it.
    fn runway_ms(&self, now: Instant, chunk_ms: f64) -> Option<f64> {
        let elapsed = now.duration_since(self.first_chunk_at?).as_secs_f64() * 1000.0;
        Some(self.chunks_emitted as f64 * chunk_ms - elapsed)
    }
}

struct PrefillStage {
    ids: Vec<u32>,
    tmask: Vec<f32>,
    amask: Vec<f32>,
    feat: Vec<u8>,
    tok_slot: Vec<u32>,
    tok_pos: Vec<u32>,
    req_last: Vec<u32>,
    all_lm: Vec<u8>,
    all_res: Vec<u8>,
}

impl PrefillStage {
    fn new(max_tokens: usize, max_reqs: usize, lm_bytes: usize, patch_bf16_bytes: usize) -> Self {
        Self {
            ids: vec![0u32; max_tokens],
            tmask: vec![0f32; max_tokens],
            amask: vec![0f32; max_tokens],
            feat: vec![0u8; max_tokens * patch_bf16_bytes],
            tok_slot: vec![0u32; max_tokens],
            tok_pos: vec![0u32; max_tokens],
            req_last: vec![0u32; max_reqs],
            all_lm: vec![0u8; max_reqs * lm_bytes],
            all_res: vec![0u8; max_reqs * lm_bytes],
        }
    }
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

fn parse_rungs(
    programs: &BTreeMap<String, u32>,
    prefix: &str,
    suffix: &str,
) -> Vec<(usize, usize)> {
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
    if chars.len() >= 2
        && chars
            .iter()
            .all(|&c| ('\u{4e00}'..='\u{9fff}').contains(&c))
    {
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

fn patch_limit(text_len: usize, min_len: usize, max_len: usize, available: usize) -> usize {
    (text_len * 6 + 10).max(min_len).min(max_len).min(available)
}

struct Prompt {
    tokens: Vec<u32>,
    target_text_len: usize,
    /// Speaks on from the clip, whose transcript leads `tokens`.
    continuation: bool,
    /// KV rows, the clip's included.
    rows: usize,
}

impl super::serving::PacketSpeech for VoxCpmEngine {
    fn spec(&self) -> &SpeechSpec {
        &self.spec
    }

    fn is_dead(&self) -> bool {
        self.is_dead()
    }

    fn clone_input(&self) -> Option<(u32, usize)> {
        self.clone_input()
    }

    fn segment_chars(&self) -> usize {
        400
    }

    fn fits(&self, text: &str, checked: &super::api::Checked, reference: Option<&[f32]>) -> bool {
        self.prompt(
            text,
            checked.instructions.as_deref(),
            reference.map(<[f32]>::len),
            checked.ref_text.as_deref(),
        )
        .is_ok()
    }

    fn synthesize(
        &self,
        text: String,
        checked: &super::api::Checked,
        reference: Option<&[f32]>,
        seed: u64,
    ) -> std::result::Result<super::serving::SpeechChunks, String> {
        let sampling = checked.sampling;
        self.submit(VoxCpmRequest {
            text,
            instructions: checked.instructions.clone(),
            ref_pcm: reference.map(<[f32]>::to_vec),
            ref_text: checked.ref_text.clone(),
            cfg_value: sampling.cfg_weight.unwrap_or(self.default_cfg),
            inference_timesteps: sampling.inference_timesteps.unwrap_or(self.default_steps),
            seed,
            min_len: sampling.min_tokens.unwrap_or_default(),
            max_len: sampling.max_tokens.unwrap_or(self.spec.max_tokens),
        })
    }

    fn observe(&self, metrics: &Arc<Metrics>) {
        let _ = self.metrics.set(Arc::clone(metrics));
    }
}

impl VoxCpmEngine {
    pub(super) fn start(packet: &Path, lm_pipe: PacketPipeline, device: u8) -> Result<Self> {
        let dir = packet
            .parent()
            .ok_or_else(|| RuntimeError::Rejected("missing speech asset directory".into()))?;
        let vae_path = resolve_vae_packet(dir).ok_or_else(|| {
            RuntimeError::Msg(format!(
                "{}: missing codec/{VAE_PACKET} or {VAE_PACKET}",
                dir.display()
            ))
        })?;
        let vae_asset = PacketAsset::load_if_present(&vae_path)?
            .ok_or_else(|| RuntimeError::Msg(format!("{}: missing {VAE_PACKET}", dir.display())))?;
        let vae_pipe = vae_asset
            .pipelines()
            .iter()
            .find(|p| p.name == "voxcpm.audiovae.v1")
            .cloned()
            .ok_or_else(|| {
                RuntimeError::Msg(format!(
                    "{}: lacks voxcpm.audiovae.v1 pipeline",
                    vae_path.display()
                ))
            })?;

        let sample_rate = require_param(&lm_pipe, "audio.sample_rate")? as u32;
        let max_slots = require_param(&lm_pipe, "voxcpm.max_slots")? as usize;
        let max_ctx = require_param(&lm_pipe, "voxcpm.max_ctx")? as usize;
        let hidden_size = require_param(&lm_pipe, "voxcpm.hidden_size")? as usize;
        let patch_size = require_param(&lm_pipe, "voxcpm.patch_size")? as usize;
        let feat_dim = require_param(&lm_pipe, "voxcpm.feat_dim")? as usize;
        let audio_start_token = require_param(&lm_pipe, "voxcpm.audio_start_token")? as u32;
        let ref_audio_start_token = lm_pipe
            .parameters
            .get("voxcpm.ref_audio_start_token")
            .copied()
            .unwrap_or(103) as u32;
        let ref_audio_end_token = lm_pipe
            .parameters
            .get("voxcpm.ref_audio_end_token")
            .copied()
            .unwrap_or(104) as u32;
        let default_cfg = (require_param(&lm_pipe, "voxcpm.cfg_milli")? as f32) / 1000.0;
        let default_steps = lm_pipe
            .parameters
            .get("voxcpm.inference_timesteps")
            .copied()
            .unwrap_or(10) as usize;
        let zero_init_steps = lm_pipe
            .parameters
            .get("voxcpm.zero_init_steps")
            .copied()
            .unwrap_or(1) as usize;

        let prefill_text = parse_rungs(&lm_pipe.programs, "prefill_text.t", "");
        let prefill_packed = parse_rungs(&lm_pipe.programs, "prefill_text.packed.t", "");
        let prefill_full = parse_rungs(&lm_pipe.programs, "prefill.t", "");
        let lm_steps = parse_rungs(&lm_pipe.programs, "step.b", "");
        let widest_step = lm_steps.last().map_or(1, |&(cap, _)| cap);
        let lm_heads = parse_rungs(&lm_pipe.programs, "step_head.b", "");
        let lm_dit_steps = parse_rungs(&lm_pipe.programs, "dit_step.b", "");
        let lm_tails = parse_rungs(&lm_pipe.programs, "step_tail.b", "");
        let mut ride_tails: Vec<(usize, usize, usize)> = lm_pipe
            .programs
            .iter()
            .filter_map(|(name, &program)| {
                let (batch, rows) = name.strip_prefix("step_tail_ride.b")?.split_once(".r")?;
                Some((batch.parse().ok()?, rows.parse().ok()?, program as usize))
            })
            .collect();
        ride_tails.sort_unstable();
        let split_steps: Vec<_> = parse_rungs(&lm_pipe.programs, "step_audio.b", "")
            .into_iter()
            .filter_map(|(cap, audio)| {
                let &(_, tail) = lm_tails.iter().find(|&&(c, _)| c == cap)?;
                Some((cap, audio, tail))
            })
            .collect();
        let vae_steps = parse_rungs(&vae_pipe.programs, "step.b", &format!(".f{patch_size}"));
        let enc_prog = vae_pipe
            .programs
            .get(&format!("enc.f{patch_size}"))
            .map(|&idx| idx as usize);
        let enc_sample_rate = vae_pipe
            .parameters
            .get("enc.sample_rate")
            .copied()
            .map(|v| v as u32);
        let enc_frame_samples = vae_pipe
            .parameters
            .get("enc.frame_samples")
            .copied()
            .unwrap_or(640) as usize;
        let clone_rate = enc_sample_rate
            .filter(|&rate| rate > 0 && !prefill_full.is_empty() && enc_prog.is_some());
        let time_mlp = TimeMlp::load(dir);
        let has_dyn_steps = !lm_heads.is_empty()
            && !lm_dit_steps.is_empty()
            && !lm_tails.is_empty()
            && time_mlp.is_some();
        if prefill_text.is_empty() || lm_steps.is_empty() || vae_steps.is_empty() {
            return Err(RuntimeError::Msg(
                "voxcpm2 packets missing prefill/step programs".into(),
            ));
        }
        let max_step_batch = lm_pipe
            .parameters
            .get("voxcpm.max_step_batch")
            .copied()
            .map(|v| v as usize)
            .unwrap_or_else(|| lm_steps.last().map(|&(c, _)| c).unwrap_or(max_slots))
            .min(lm_steps.last().map(|&(c, _)| c).unwrap_or(max_slots))
            .min(vae_steps.last().map(|&(c, _)| c).unwrap_or(max_slots));
        let scratch_slot = lm_pipe
            .parameters
            .get("voxcpm.scratch_slot")
            .copied()
            .map(|v| v as u32)
            .or_else(|| {
                (max_slots > max_step_batch && max_slots >= 2).then_some((max_slots - 1) as u32)
            });
        let vae_slots = vae_pipe
            .parameters
            .get("stream.slots")
            .copied()
            .map(|v| v as usize)
            .unwrap_or(max_slots);
        let max_prefill_tokens = prefill_text.last().map(|&(c, _)| c).unwrap_or(512);
        let max_prefill_full_tokens = prefill_full.last().map(|&(c, _)| c).unwrap_or(0);

        #[cfg(feature = "hf-tokenizer")]
        let tokenizer = {
            let tok_path = dir.join("tokenizer.json");
            let tok = tokenizers::Tokenizer::from_file(&tok_path).map_err(|e| {
                RuntimeError::Msg(format!(
                    "{}: tokenizer load failed: {e}",
                    tok_path.display()
                ))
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
        let metrics = Arc::<OnceLock<Arc<Metrics>>>::default();
        let metrics_w = Arc::clone(&metrics);
        let packet = packet.to_path_buf();
        let vae_path_w = vae_path.clone();

        std::thread::Builder::new()
            .name(format!("voxcpm-gpu{device}"))
            .spawn(move || {
                let init = (|| -> Result<(Box<dyn PacketRuntime>, LmHandles, Box<dyn PacketRuntime>, VaeHandles, Vec<(usize, f64)>)> {
                    let mut lm_rt = load_packet_runtime_on(&packet, "cuda", device)?.runtime;
                    if let Some(scratch) = scratch_slot {
                        lm_rt.configure_slot_caches(max_slots as u32, scratch)?;
                    }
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
                    let pf_audio = if !prefill_full.is_empty() {
                        Some(AudioPrefillHandles {
                            pf_amask: require_tensor(lm_rt.as_ref(), &lm_pipe, "pf.amask")?,
                            pf_feat: require_tensor(lm_rt.as_ref(), &lm_pipe, "pf.feat")?,
                            prefill_full,
                        })
                    } else {
                        None
                    };
                    let dyn_step = if let Some(time_mlp) = time_mlp {
                        if !lm_heads.is_empty() && !lm_dit_steps.is_empty() && !lm_tails.is_empty() {
                            Some(DynStepHandles {
                                st_t_emb: require_tensor(lm_rt.as_ref(), &lm_pipe, "step.t_emb")?,
                                st_dt: require_tensor(lm_rt.as_ref(), &lm_pipe, "step.dt")?,
                                heads: lm_heads,
                                dit_steps: lm_dit_steps,
                                tails: lm_tails,
                                time_mlp,
                            })
                        } else {
                            None
                        }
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
                        pf_audio,
                        dyn_step,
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
                        split_steps,
                        ride_tails,
                        max_slots,
                        scratch_slot,
                        max_step_batch,
                        max_ctx,
                        sample_rate,
                        hidden_size,
                        patch_size,
                        feat_dim,
                        ref_audio_start_token,
                        ref_audio_end_token,
                        default_steps,
                        zero_init_steps,
                    };

                    let mut vae_rt = load_packet_runtime_on(&vae_path_w, "cuda", device)?.runtime;
                    if let Some(scratch) = scratch_slot {
                        vae_rt.configure_slot_caches(vae_slots as u32, scratch)?;
                    }
                    let scales = require_param(&vae_pipe, "stream.scales")? as usize;
                    let mut n_tensors = Vec::with_capacity(scales);
                    for k in 0..scales {
                        let t = require_tensor(vae_rt.as_ref(), &vae_pipe, &format!("n.{k}"))?;
                        let rpf = require_param(&vae_pipe, &format!("n.{k}.rows_per_frame"))? as u32;
                        n_tensors.push((t, rpf));
                    }
                    let enc = if let Some(prog) = enc_prog {
                        let enc_scales = require_param(&vae_pipe, "enc.scales")? as usize;
                        let mut enc_n = Vec::with_capacity(enc_scales);
                        for k in 0..enc_scales {
                            let t = require_tensor(vae_rt.as_ref(), &vae_pipe, &format!("enc.n.{k}"))?;
                            let rpf =
                                require_param(&vae_pipe, &format!("enc.n.{k}.rows_per_frame"))? as u32;
                            enc_n.push((t, rpf));
                        }
                        Some(VaeEncHandles {
                            pcm: require_tensor(vae_rt.as_ref(), &vae_pipe, "enc.pcm")?,
                            latent: require_tensor(vae_rt.as_ref(), &vae_pipe, "enc.latent")?,
                            slot: require_tensor(vae_rt.as_ref(), &vae_pipe, "enc.slot")?,
                            pos: require_tensor(vae_rt.as_ref(), &vae_pipe, "enc.pos")?,
                            n_tensors: enc_n,
                            prog,
                            frame_samples: enc_frame_samples,
                        })
                    } else {
                        None
                    };
                    let vae_h = VaeHandles {
                        latent: require_tensor(vae_rt.as_ref(), &vae_pipe, "latent")?,
                        pcm: require_tensor(vae_rt.as_ref(), &vae_pipe, "pcm")?,
                        slot: require_tensor(vae_rt.as_ref(), &vae_pipe, "slot")?,
                        pos: require_tensor(vae_rt.as_ref(), &vae_pipe, "pos")?,
                        n_tensors,
                        steps: vae_steps,
                        enc,
                        max_slots: vae_slots,
                        frame_samples: require_param(&vae_pipe, "audio.frame_samples")? as usize,
                        patch_size,
                    };
                    // Every rung's launch graph now, not under the first request that needs it: a
                    // step rung of the library route holds ~800 launches.
                    let t_graphs = Instant::now();
                    let split = lm_h.split_steps.iter().flat_map(|&(_, a, t)| [a, t]);
                    let fused = lm_h.steps.iter().map(|&(_, p)| p);
                    let steps: Vec<usize> = if lm_h.split_steps.is_empty() {
                        fused.collect()
                    } else {
                        split.collect()
                    };
                    let prefill = lm_h.prefill_text.iter().chain(&lm_h.prefill_packed);
                    let rides = lm_h.ride_tails.iter().map(|&(.., p)| p);
                    for program in steps
                        .into_iter()
                        .chain(prefill.map(|&(_, p)| p))
                        .chain(rides)
                    {
                        lm_rt.prepare(program)?;
                    }
                    for &(_, program) in vae_h.steps.iter().filter(|s| s.0 <= VAE_MAX_BATCH) {
                        vae_rt.prepare(program)?;
                    }
                    tracing::info!(ms = t_graphs.elapsed().as_millis() as u64, "voxcpm launch graphs captured");
                    let t_rungs = Instant::now();
                    let rung_ms = measure_rungs(lm_rt.as_mut(), &lm_h, vae_rt.as_mut(), &vae_h)?;
                    tracing::info!(ms = t_rungs.elapsed().as_millis() as u64, ?rung_ms, "voxcpm step rungs measured");
                    Ok((lm_rt, lm_h, vae_rt, vae_h, rung_ms))
                })();

                let (mut lm_rt, lm_h, mut vae_rt, vae_h, rung_ms) = match init {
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

                worker_loop(
                    lm_rt.as_mut(),
                    &lm_h,
                    vae_rt.as_mut(),
                    &vae_h,
                    rx,
                    &dead_w,
                    &rung_ms,
                    &metrics_w,
                );
            })
            .map_err(|e| RuntimeError::Msg(format!("voxcpm worker spawn failed: {e}")))?;

        ready_rx
            .recv()
            .map_err(|_| RuntimeError::Msg("voxcpm worker exited during init".into()))??;

        let spec = SpeechSpec {
            presets: Default::default(),
            tags: None,
            voices: vec!["default".into()],
            languages: Vec::new(),
            default_language: None,
            sample_rate,
            temperature: None,
            top_p: None,
            repetition_penalty: None,
            presence_penalty: None,
            max_tokens: max_ctx.min(2000),
            min_tokens: Some(2),
            top_k: None,
            top_k_max: None,
            cfg_weight: Some(default_cfg),
            inference_timesteps: Some((
                default_steps,
                if has_dyn_steps { 1 } else { default_steps },
                if has_dyn_steps { 50 } else { default_steps },
            )),
            exaggeration: None,
            instructions: true,
            voice_cloning: clone_rate.is_some(),
            clone_transcript: true,
            clone_audio_only: true,
            text_normalization: false,
        };

        let mut engine = Self {
            spec,
            dir: dir.to_path_buf(),
            tx,
            queued: Default::default(),
            max_queued: crate::config::RuntimeConfig::get()
                .serve_max_queued_requests
                .filter(|&n| n > 0)
                .unwrap_or(QUEUED_PER_STREAM * widest_step),
            dead,
            metrics,
            #[cfg(feature = "hf-tokenizer")]
            tokenizer,
            audio_start_token,
            max_prefill_tokens,
            max_prefill_full_tokens,
            max_ctx,
            default_cfg,
            default_steps,
            clone_rate,
            enc_frame_samples,
            patch_size,
        };
        engine
            .spec
            .bind_voices(dir, engine.clone_input())
            .map_err(RuntimeError::Msg)?;
        engine.warm_voices();
        Ok(engine)
    }

    /// Speaks one patch in every preset voice, which leaves its prompt state in the voice cache:
    /// encoding a reference clip takes the worker ~10 ms per 160 ms of it, too long to spend under
    /// a caller (or beside live streams). A voice with a transcript has no cacheable prefix.
    fn warm_voices(&self) {
        let start = Instant::now();
        let mut warmed = 0usize;
        for (id, preset) in &self.spec.presets {
            if preset.transcript.is_some() || !self.spec.voices.contains(id) {
                continue;
            }
            let spoken = self
                .submit(VoxCpmRequest {
                    text: "Hello.".into(),
                    instructions: None,
                    ref_pcm: Some(preset.pcm.clone()),
                    ref_text: None,
                    cfg_value: self.default_cfg,
                    inference_timesteps: self.default_steps,
                    seed: 0,
                    min_len: 0,
                    max_len: 1,
                })
                .and_then(|mut chunks| loop {
                    use tokio::sync::mpsc::error::TryRecvError;
                    // Polled: the caller may be inside an async context, where blocking panics.
                    match chunks.try_recv() {
                        Ok(chunk) => drop(chunk?),
                        Err(TryRecvError::Disconnected) => break Ok(()),
                        Err(TryRecvError::Empty) => std::thread::sleep(Duration::from_millis(1)),
                    }
                });
            match spoken {
                Ok(()) => warmed += 1,
                Err(error) => tracing::warn!(voice = %id, %error, "voxcpm2 voice not prepared"),
            }
        }
        if warmed > 0 {
            let ms = start.elapsed().as_millis() as u64;
            tracing::info!(voices = warmed, ms, "voxcpm2 preset voices prepared");
        }
    }

    /// Reference clip sample rate and maximum sample count (30 s @ 16 kHz) when voice cloning is available.
    pub fn clone_input(&self) -> Option<(u32, usize)> {
        self.clone_rate.map(|sr| (sr, sr as usize * 30))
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

    /// The prompt of one utterance, or why it does not fit the packet's prefill programs.
    fn prompt(
        &self,
        text: &str,
        instructions: Option<&str>,
        clip_samples: Option<usize>,
        ref_text: Option<&str>,
    ) -> std::result::Result<Prompt, String> {
        // Official VoxCPM2 Voice Design format: "(style description)target text".
        let target_text = match instructions.map(str::trim) {
            Some(inst) if !inst.is_empty() => format!("({inst}){text}"),
            _ => text.to_owned(),
        };
        let target_tokens = self.tokenize(&target_text).map_err(|e| e.to_string())?;
        let target_text_len = target_tokens.len().saturating_sub(1).max(1);
        let continuation = clip_samples.is_some() && ref_text.is_some_and(|t| !t.trim().is_empty());
        let tokens = if continuation {
            let full = format!("{}{target_text}", ref_text.unwrap_or(""));
            self.tokenize(&full).map_err(|e| e.to_string())?
        } else {
            target_tokens
        };
        let rows = if let Some(samples) = clip_samples {
            let patch_samples = self.patch_size * self.enc_frame_samples;
            let n_patches = samples.div_ceil(patch_samples).max(1);
            let total_pf = tokens.len() + n_patches + if continuation { 0 } else { 2 };
            if total_pf > self.max_prefill_full_tokens {
                return Err(format!(
                    "reference audio ({n_patches} patches) + text ({} tokens) = {total_pf} exceeds max cloning prefill capacity {}",
                    tokens.len(),
                    self.max_prefill_full_tokens
                ));
            }
            total_pf
        } else if tokens.len() > self.max_prefill_tokens {
            return Err(format!(
                "input has {} tokens, exceeding max prefill capacity {}",
                tokens.len(),
                self.max_prefill_tokens
            ));
        } else {
            tokens.len()
        };
        Ok(Prompt {
            tokens,
            target_text_len,
            continuation,
            rows,
        })
    }

    /// Submit one text utterance (with optional Voice Design `instructions` and/or Voice Cloning
    /// `ref_pcm` + optional `ref_text`) and receive 48 kHz mono f32 PCM chunks (160 ms each).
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
        let Prompt {
            tokens,
            target_text_len,
            continuation,
            rows: prefill,
        } = self.prompt(
            &req.text,
            req.instructions.as_deref(),
            req.ref_pcm.as_ref().map(Vec::len),
            req.ref_text.as_deref(),
        )?;
        let max_len = patch_limit(
            target_text_len,
            req.min_len,
            req.max_len,
            self.max_ctx.saturating_sub(prefill),
        );
        if max_len == 0 {
            return Err(
                "no room for an audio patch within the requested length and context".into(),
            );
        }
        let cfg_value = if req.cfg_value >= 0.0 {
            req.cfg_value
        } else {
            self.default_cfg
        };
        let inference_timesteps = if req.inference_timesteps > 0 {
            req.inference_timesteps
        } else {
            self.default_steps
        };
        // A queue the engine cannot work off only makes every caller late: refuse (HTTP 429, with
        // when to retry) instead.
        let Some(ticket) = QueueTicket::take(&self.queued, self.max_queued) else {
            return Err(super::guided_speech::QUEUE_FULL.into());
        };
        let (out_tx, out_rx) = tokio::sync::mpsc::unbounded_channel();
        self.tx
            .send(Job {
                tokens,
                clip: req.ref_pcm.map(Clip::new),
                latents: None,
                continuation,
                cfg_value,
                inference_timesteps,
                seed: req.seed,
                min_len: req.min_len,
                max_len,
                _ticket: ticket,
                submitted: Instant::now(),
                out: out_tx,
            })
            .map_err(|_| "voxcpm2 worker channel closed".to_string())?;
        Ok(out_rx)
    }
}

/// The live streams' rows of a token-batched step tail (`step_tail_ride`): slot and position of
/// every row of the step rung (padding rows included), and where their hidden states go.
struct LiveRows<'a> {
    slots: &'a [u32],
    pos: &'a [u32],
    out_lm: &'a mut [u8],
    out_res: &'a mut [u8],
}

/// The narrowest token-batched tail of step rung `batch` that holds `rows`.
fn ride_rung(tails: &[(usize, usize, usize)], batch: usize, rows: usize) -> Option<(usize, usize)> {
    tails
        .iter()
        .find(|&&(b, cap, _)| b == batch && cap >= rows)
        .map(|&(_, cap, program)| (cap, program))
}

fn packed_slot_target(
    pending: &VecDeque<Job>,
    free_slots: &BTreeSet<u32>,
    cap: usize,
    mut budget: usize,
    packable: impl Fn(&Job) -> bool,
) -> Option<u32> {
    let mut slots = pending
        .iter()
        .filter(|job| !job.out.is_closed())
        .take_while(|job| {
            if !packable(job) || job.tokens.len() > budget {
                return false;
            }
            budget -= job.tokens.len();
            true
        })
        .zip(free_slots)
        .take(cap)
        .map(|(_, &slot)| slot);
    slots.next()?;
    slots.last()
}

/// The time of one audio step at every step rung, on the scratch slot: the pacer admits a rung only
/// once it knows its cost, so without this a fresh server's first burst climbs the ladder one rung
/// per step while callers wait. Runs before the server reports ready.
fn measure_rungs(
    lm_rt: &mut dyn PacketRuntime,
    lm: &LmHandles,
    vae_rt: &mut dyn PacketRuntime,
    vae: &VaeHandles,
) -> Result<Vec<(usize, f64)>> {
    let Some(scratch) = lm.scratch_slot else {
        return Ok(Vec::new());
    };
    let max_b = lm.max_step_batch;
    let slots = vec![scratch; max_b];
    lm_rt.write_tensor_at(lm.st_slots, 0, as_bytes(&slots))?;
    lm_rt.write_tensor_at(lm.st_pos, 0, as_bytes(&vec![0u32; max_b]))?;
    lm_rt.write_tensor_at(lm.st_cfg, 0, as_bytes(&vec![2.0f32; max_b]))?;
    vae_rt.write_tensor_at(vae.slot, 0, as_bytes(&slots))?;
    vae_rt.write_tensor_at(vae.pos, 0, as_bytes(&vec![0u32; max_b]))?;
    for &(n_t, rpf) in &vae.n_tensors {
        let rows = vec![vae.patch_size as u32 * rpf; max_b];
        vae_rt.write_tensor_at(n_t, 0, as_bytes(&rows))?;
    }
    let mut out = Vec::new();
    for &(batch, audio, tail) in lm.split_steps.iter().filter(|s| s.0 <= max_b) {
        let mut ms = 0.0;
        // The first run of a rung also uploads its launch graph; the second is its cost.
        for _ in 0..2 {
            let start = Instant::now();
            lm_rt.run(audio)?;
            let mut at = 0;
            while at < batch {
                let n = (batch - at).min(VAE_MAX_BATCH);
                let program = vae.steps.iter().find(|s| s.0 >= n).map(|s| s.1);
                vae_rt
                    .run(program.ok_or_else(|| {
                        RuntimeError::Msg(format!("missing audiovae step.b{n}"))
                    })?)?;
                at += n;
            }
            lm_rt.run(tail)?;
            ms = start.elapsed().as_secs_f64() * 1000.0;
        }
        out.push((batch, ms));
    }
    Ok(out)
}

fn worker_loop(
    lm_rt: &mut dyn PacketRuntime,
    lm: &LmHandles,
    vae_rt: &mut dyn PacketRuntime,
    vae: &VaeHandles,
    rx: mpsc::Receiver<Job>,
    dead: &Arc<AtomicBool>,
    rung_ms: &[(usize, f64)],
    served: &OnceLock<Arc<Metrics>>,
) {
    let user_slots = lm.scratch_slot.map_or(lm.max_slots as u32, |s| s);
    let mut free_slots: BTreeSet<u32> = (0..user_slots).collect();
    let mut live_slots: BTreeSet<u32> = BTreeSet::new();
    let mut pending: VecDeque<Job> = VecDeque::new();
    let mut active: Vec<ActiveSlot> = Vec::with_capacity(lm.max_step_batch);

    let lm_bytes = lm.hidden_size * 2;
    let patch_elems = lm.patch_size * lm.feat_dim;
    let patch_bf16_bytes = patch_elems * 2;
    let chunk_samples = vae.patch_size * vae.frame_samples;
    let chunk_ms = 1000.0 * (chunk_samples as f64) / (lm.sample_rate as f64);

    // Reusable host staging buffers sized for the largest step/prefill rung (not total VMM slots).
    let max_b = lm.max_step_batch;
    let max_pf_toks = lm
        .prefill_text
        .last()
        .map(|&(c, _)| c)
        .unwrap_or(512)
        .max(lm.prefill_packed.last().map(|&(c, _)| c).unwrap_or(0));
    let max_pk_reqs = lm
        .pf_packed
        .as_ref()
        .map(|pk| (pk.req_last.bytes / 4).min(max_b))
        .unwrap_or(0);
    let mut pf_stage =
        PrefillStage::new(max_pf_toks, max_pk_reqs.max(1), lm_bytes, patch_bf16_bytes);
    let mut sched_cache: BTreeMap<usize, Vec<(Vec<u8>, f32)>> = BTreeMap::new();
    let mut clips = Clips::default();
    let mut kv = Vec::new();
    if lm.pf_packed.is_some() && lm.pf_audio.is_some() {
        for stem in ["kv.base", "kv.res"] {
            kv.extend((0..).map_while(|l| lm_rt.tensor(&format!("{stem}.{l}"))));
        }
    }
    let mut voices = VoicePrefixes::new(kv, lm.max_slots, lm.max_ctx);
    if let Some(enc) = vae.enc.as_ref() {
        for &(n_t, rpf) in &enc.n_tensors {
            let val = [vae.patch_size as u32 * rpf];
            if let Err(e) = vae_rt.write_tensor(n_t, as_bytes(&val)) {
                tracing::error!(error = %e, "voxcpm: failed to initialize audiovae encoder row counts");
                dead.store(true, Ordering::Relaxed);
                return;
            }
        }
    }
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

    let realtime = crate::config::RuntimeConfig::get().tts_realtime;
    let step_rungs: Vec<u32> = lm
        .steps
        .iter()
        .map(|&(c, _)| c as u32)
        .filter(|&c| c as usize <= max_b)
        .collect();
    let ladder = match DecodeRungs::new(&step_rungs, max_b) {
        Ok(ladder) => ladder,
        Err(error) => {
            tracing::error!(?error, ?step_rungs, max_b, "voxcpm: bad step ladder");
            dead.store(true, Ordering::Relaxed);
            return;
        }
    };
    let mut pacer = StepPacer::new(
        chunk_ms,
        realtime,
        ladder,
        lm.prefill_packed.iter().map(|&(c, _)| c).collect(),
    );
    // Warm-up speech runs before the engine serves a model: nobody reads its counts.
    let mut metrics = Arc::new(Metrics::default());
    let mut counted = false;
    let mut ceiling = 0;
    for &(batch, ms) in rung_ms {
        for _ in 0..StepPacer::MIN_RUNG_SAMPLES {
            pacer.record_step(batch, ms);
        }
    }
    let mut vmm_dirty = false;
    let mut idle_since: Option<Instant> = None;
    let mut last_oom_warn: Option<Instant> = None;

    // AudioVAE per-scale row counts are constant across all steps (patch_size * rows_per_frame);
    // upload once for all step lanes instead of repeating 7 synchronous H2D copies on every step.
    for &(n_t, rpf) in &vae.n_tensors {
        let rows = (vae.patch_size as u32) * rpf;
        let vae_n_init = vec![rows; max_b];
        if let Err(e) = vae_rt.write_tensor_at(n_t, 0, as_bytes(&vae_n_init)) {
            tracing::error!("voxcpm2 vae n_tensor init failed: {e}");
            dead.store(true, Ordering::Relaxed);
            return;
        }
    }

    let alloc_slot = |lm_rt: &mut dyn PacketRuntime,
                      vae_rt: &mut dyn PacketRuntime,
                      free_slots: &mut BTreeSet<u32>,
                      live_slots: &mut BTreeSet<u32>,
                      vmm_dirty: &mut bool,
                      last_oom_warn: &mut Option<Instant>|
     -> Option<u32> {
        let slot_id = free_slots.pop_first()?;
        if lm.scratch_slot.is_some() {
            if let Err(e) = lm_rt
                .ensure_slot_mapped(slot_id, lm.max_slots as u32)
                .and_then(|()| vae_rt.ensure_slot_mapped(slot_id, vae.max_slots as u32))
            {
                free_slots.insert(slot_id);
                let should_log =
                    last_oom_warn.is_none_or(|t| t.elapsed() >= Duration::from_secs(5));
                if should_log {
                    tracing::warn!(
                        slot_id,
                        live = live_slots.len(),
                        error = %e,
                        "voxcpm2 physical VRAM full; holding new arrivals until live slots retire"
                    );
                    *last_oom_warn = Some(Instant::now());
                }
                return None;
            }
            *vmm_dirty = true;
        }
        live_slots.insert(slot_id);
        Some(slot_id)
    };

    let mut t_loop = Instant::now();
    loop {
        // Block when completely idle; use a 1 s timeout while VMM pages are still mapped so idle
        // cooldown reclamation returns physical VRAM back to the GPU without needing a new request.
        if active.is_empty() && pending.is_empty() && clips.waiting.is_empty() {
            if lm.scratch_slot.is_some() && vmm_dirty {
                let since = *idle_since.get_or_insert_with(Instant::now);
                match rx.recv_timeout(Duration::from_secs(1)) {
                    Ok(job) => {
                        idle_since = None;
                        pending.push_back(job);
                    }
                    Err(mpsc::RecvTimeoutError::Timeout) => {
                        lm_rt.trim_slots_above(None, lm.max_slots as u32);
                        vae_rt.trim_slots_above(None, vae.max_slots as u32);
                        if since.elapsed() >= Duration::from_secs(6) {
                            vmm_dirty = false;
                            idle_since = None;
                        }
                        continue;
                    }
                    Err(mpsc::RecvTimeoutError::Disconnected) => break,
                }
            } else {
                match rx.recv() {
                    Ok(job) => {
                        idle_since = None;
                        pending.push_back(job);
                    }
                    Err(_) => break,
                }
            }
        }
        while let Ok(job) = rx.try_recv() {
            pending.push_back(job);
        }

        // Drop disconnected pending clients before sizing admission waves.
        while pending.front().is_some_and(|j| j.out.is_closed()) {
            pending.pop_front();
        }

        // Drop any active slots whose HTTP/WS client disconnected before spending GPU time.
        let mut i = 0;
        let mut released_any = false;
        while i < active.len() {
            if active[i].out.is_closed() {
                let dropped = active.swap_remove(i);
                live_slots.remove(&dropped.slot_id);
                free_slots.insert(dropped.slot_id);
                released_any = true;
            } else {
                i += 1;
            }
        }

        if let (false, Some(m)) = (counted, served.get()) {
            counted = true;
            metrics = Arc::clone(m);
            let caps = |rungs: &[(usize, usize)]| rungs.iter().map(|r| r.0).collect::<Vec<_>>();
            let b = &metrics.buckets;
            b.declare(Family::Decode, caps(&lm.steps));
            b.declare(Family::Prefill, caps(&lm.prefill_packed));
            let groups = vae.steps.iter().filter(|s| s.0 <= VAE_MAX_BATCH);
            b.declare(Family::Codec, groups.map(|s| s.0));
        }

        clips.take(&mut pending, &voices);
        if !clips.waiting.is_empty() {
            let now = Instant::now();
            let runway_ms = active
                .iter()
                .filter_map(|s| s.runway_ms(now, chunk_ms))
                .reduce(f64::min);
            let budget = pacer.aside_ms(active.len(), runway_ms);
            clips.run(
                vae_rt,
                vae,
                lm.feat_dim,
                Duration::from_secs_f64(budget / 1000.0),
                &mut pending,
            );
        }

        let settled = active.len();
        // Admit at most ONE prefill wave per decode step, paced by live playback runway so
        // incoming bursts never stall currently playing audio streams.
        if !pending.is_empty() && !free_slots.is_empty() {
            let now = Instant::now();
            let min_runway_ms = active
                .iter()
                .filter_map(|s| s.runway_ms(now, chunk_ms))
                .reduce(f64::min);
            let has_packed = lm.pf_packed.is_some()
                && pending[0].packable(&voices)
                && (pending[0].clip.is_some()
                    || (pending.len() >= 2
                        && pending[1].packable(&voices)
                        && free_slots.len() >= 2));
            let load = PlaybackLoad {
                active: active.len(),
                runway_ms: min_runway_ms,
            };
            (ceiling, _) = admit(&mut pacer, load, ceiling, &metrics);
            let (max_admit, tok_budget) = pacer.plan_admission(
                active.len(),
                min_runway_ms,
                ceiling,
                free_slots.len().min(pending.len()),
                pending[0].tokens.len(),
                has_packed,
            );
            if max_admit > 0 {
                if let Some(pk) = lm.pf_packed.as_ref() {
                    let cap_reqs = max_admit.min(max_pk_reqs);
                    let cached_voice = pending[0].clip.is_some();
                    if (cached_voice || (cap_reqs >= 2 && pending.len() >= 2))
                        && cap_reqs >= 1
                        && pending[0].packable(&voices)
                        && pending[0].tokens.len() <= tok_budget
                    {
                        // CUDA backs slots through the requested index. Map a packed wave once,
                        // keeping the per-slot checks below for cancellations and partial OOM.
                        if lm.scratch_slot.is_some() {
                            if let Some(hi) = packed_slot_target(
                                &pending,
                                &free_slots,
                                cap_reqs,
                                tok_budget,
                                |job| job.packable(&voices),
                            ) {
                                vmm_dirty = true;
                                let _ = vae_rt
                                    .ensure_slot_mapped(hi, vae.max_slots as u32)
                                    .and_then(|()| {
                                        lm_rt.ensure_slot_mapped(hi, lm.max_slots as u32)
                                    });
                            }
                        }
                        let mut batch_jobs: Vec<(u32, Job)> = Vec::with_capacity(cap_reqs);
                        let mut tot_toks = 0usize;
                        while batch_jobs.len() < cap_reqs && !pending.is_empty() {
                            if pending[0].out.is_closed() {
                                pending.pop_front();
                                continue;
                            }
                            if !pending[0].packable(&voices) {
                                break;
                            }
                            let tlen = pending[0].tokens.len();
                            if !batch_jobs.is_empty() && tot_toks + tlen > tok_budget {
                                break;
                            }
                            if tlen > tok_budget {
                                break;
                            }
                            let Some(slot_id) = alloc_slot(
                                lm_rt,
                                vae_rt,
                                &mut free_slots,
                                &mut live_slots,
                                &mut vmm_dirty,
                                &mut last_oom_warn,
                            ) else {
                                break;
                            };
                            let job = pending.pop_front().unwrap();
                            tot_toks += tlen;
                            batch_jobs.push((slot_id, job));
                        }
                        if batch_jobs.len() >= 2 || (cached_voice && !batch_jobs.is_empty()) {
                            let t_pf = Instant::now();
                            match run_prefill_packed(
                                lm_rt,
                                lm,
                                pk,
                                &mut voices,
                                &mut pf_stage,
                                &batch_jobs,
                                tot_toks,
                                None,
                            ) {
                                Ok((t_cap, slots)) => {
                                    let ms = t_pf.elapsed().as_secs_f64() * 1000.0;
                                    pacer.record_packed_prefill(t_cap, ms);
                                    let us = Some((ms * 1000.0) as u64);
                                    metrics.buckets.record(Family::Prefill, tot_toks, t_cap, us);
                                    active.extend(slots);
                                }
                                Err(e) => {
                                    let msg = e.to_string();
                                    for (slot_id, job) in batch_jobs {
                                        let _ = job.out.send(Err(msg.clone()));
                                        live_slots.remove(&slot_id);
                                        free_slots.insert(slot_id);
                                        released_any = true;
                                    }
                                }
                            }
                        } else if let Some((slot_id, job)) = batch_jobs.pop() {
                            let t_pf = Instant::now();
                            match run_prefill_job(
                                lm_rt,
                                lm,
                                vae_rt,
                                vae,
                                &mut pf_stage,
                                &mut clips,
                                &mut voices,
                                slot_id,
                                &job,
                            ) {
                                Ok(slot) => {
                                    pacer.record_single_prefill(
                                        t_pf.elapsed().as_secs_f64() * 1000.0,
                                    );
                                    active.push(slot);
                                }
                                Err(e) => {
                                    let _ = job.out.send(Err(e.to_string()));
                                    live_slots.remove(&slot_id);
                                    free_slots.insert(slot_id);
                                    released_any = true;
                                }
                            }
                        }
                    } else if let Some(slot_id) = alloc_slot(
                        lm_rt,
                        vae_rt,
                        &mut free_slots,
                        &mut live_slots,
                        &mut vmm_dirty,
                        &mut last_oom_warn,
                    ) {
                        let job = pending.pop_front().unwrap();
                        let t_pf = Instant::now();
                        match run_prefill_job(
                            lm_rt,
                            lm,
                            vae_rt,
                            vae,
                            &mut pf_stage,
                            &mut clips,
                            &mut voices,
                            slot_id,
                            &job,
                        ) {
                            Ok(slot) => {
                                pacer.record_single_prefill(t_pf.elapsed().as_secs_f64() * 1000.0);
                                active.push(slot);
                            }
                            Err(e) => {
                                let _ = job.out.send(Err(e.to_string()));
                                live_slots.remove(&slot_id);
                                free_slots.insert(slot_id);
                                released_any = true;
                            }
                        }
                    }
                } else if let Some(slot_id) = alloc_slot(
                    lm_rt,
                    vae_rt,
                    &mut free_slots,
                    &mut live_slots,
                    &mut vmm_dirty,
                    &mut last_oom_warn,
                ) {
                    let job = pending.pop_front().unwrap();
                    let t_pf = Instant::now();
                    match run_prefill_job(
                        lm_rt,
                        lm,
                        vae_rt,
                        vae,
                        &mut pf_stage,
                        &mut clips,
                        &mut voices,
                        slot_id,
                        &job,
                    ) {
                        Ok(slot) => {
                            pacer.record_single_prefill(t_pf.elapsed().as_secs_f64() * 1000.0);
                            active.push(slot);
                        }
                        Err(e) => {
                            let _ = job.out.send(Err(e.to_string()));
                            live_slots.remove(&slot_id);
                            free_slots.insert(slot_id);
                            released_any = true;
                        }
                    }
                }
            }
        }

        if released_any && lm.scratch_slot.is_some() {
            let max_live = live_slots.last().copied();
            lm_rt.trim_slots_above(max_live, lm.max_slots as u32);
            vae_rt.trim_slots_above(max_live, vae.max_slots as u32);
        }

        if active.is_empty() {
            continue;
        }
        let admitted = active.len().saturating_sub(settled);
        if admitted > 0 {
            // New streams decode in the first group: they are the ones still waiting for audio.
            active.rotate_right(admitted);
            while let Ok(job) = rx.try_recv() {
                pending.push_back(job);
            }
            let playing = active.iter().any(|s| s.first_chunk_at.is_some());
            if !free_slots.is_empty() && gathers_burst(active.len(), playing, pending.len(), max_b)
            {
                continue;
            }
        }

        // Group active slots by `inference_timesteps`: default (10) takes the 1-launch fused
        // `step.b{B}` fast path; custom step counts take `step_head` + N*`dit_step` + `step_tail`.
        let mut by_steps: BTreeMap<usize, Vec<ActiveSlot>> = BTreeMap::new();
        for s in active.drain(..) {
            by_steps.entry(s.inference_timesteps).or_default().push(s);
        }
        let mut next_active = Vec::with_capacity(lm.max_step_batch);
        let mut retired = false;
        let lone_group = by_steps.len() == 1;

        for (n_steps, mut grp) in by_steps {
            let k = grp.len();
            let (b_cap, lm_prog) = lm.steps[pacer.rungs().covering(k)];
            if b_cap < k {
                tracing::error!(k, "voxcpm: no step rung covers active batch");
                dead.store(true, Ordering::Relaxed);
                return;
            }

            for (idx, s) in grp.iter_mut().enumerate() {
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
            let mut pad_iter = free_slots.iter().copied();
            for idx in k..b_cap {
                let pad_slot = lm
                    .scratch_slot
                    .unwrap_or_else(|| pad_iter.next().unwrap_or(0));
                st_slots_buf[idx] = pad_slot;
                st_pos_buf[idx] = 0;
                st_cfg_buf[idx] = 2.0;
                vae_pos_buf[idx] = 0;
            }

            let t_step = Instant::now();
            // Device time of this step's launches; the rest of its wall time is the host's.
            let mut gpu_us = 0.0;
            let use_fused = n_steps == lm.default_steps || lm.dyn_step.is_none();
            let split = lm
                .split_steps
                .iter()
                .find(|&&(cap, ..)| use_fused && cap == b_cap)
                .map(|&(_, audio, tail)| (audio, tail));
            let mut done = Vec::with_capacity(k);
            let step_res = (|| -> Result<()> {
                let writes = [
                    PacketWrite {
                        tensor: lm.st_lm_in,
                        offset: 0,
                        data: PacketData::Host(&st_lm_buf[..k * lm_bytes]),
                    },
                    PacketWrite {
                        tensor: lm.st_res_in,
                        offset: 0,
                        data: PacketData::Host(&st_res_buf[..k * lm_bytes]),
                    },
                    PacketWrite {
                        tensor: lm.st_cond_in,
                        offset: 0,
                        data: PacketData::Host(&st_cond_buf[..k * patch_bf16_bytes]),
                    },
                    PacketWrite {
                        tensor: lm.st_z_in,
                        offset: 0,
                        data: PacketData::Host(&st_z_buf[..k * patch_bf16_bytes]),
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
                ];
                if use_fused {
                    lm_rt.step_programs(
                        &writes,
                        &[split.map_or(lm_prog, |(audio, _)| audio)],
                        Some((
                            lm.st_out_latent,
                            0,
                            &mut st_latent_buf[..k * patch_elems * 4],
                        )),
                    )?;
                } else {
                    let dyn_h = lm.dyn_step.as_ref().unwrap();
                    let head_prog = dyn_h
                        .heads
                        .iter()
                        .find(|&&(c, _)| c == b_cap)
                        .map(|&(_, p)| p)
                        .ok_or_else(|| RuntimeError::Msg(format!("missing step_head.b{b_cap}")))?;
                    let dit_prog = dyn_h
                        .dit_steps
                        .iter()
                        .find(|&&(c, _)| c == b_cap)
                        .map(|&(_, p)| p)
                        .ok_or_else(|| RuntimeError::Msg(format!("missing dit_step.b{b_cap}")))?;
                    let tail_prog = dyn_h
                        .tails
                        .iter()
                        .find(|&&(c, _)| c == b_cap)
                        .map(|&(_, p)| p)
                        .ok_or_else(|| RuntimeError::Msg(format!("missing step_tail.b{b_cap}")))?;
                    let sched = sched_cache
                        .entry(n_steps)
                        .or_insert_with(|| dyn_h.time_mlp.schedule(n_steps, lm.zero_init_steps));
                    lm_rt.step_programs(&writes, &[head_prog], None)?;
                    for (t_emb_bf, dt) in sched.iter() {
                        let dt_arr = [*dt];
                        lm_rt.step_programs(
                            &[
                                PacketWrite {
                                    tensor: dyn_h.st_t_emb,
                                    offset: 0,
                                    data: PacketData::Host(t_emb_bf),
                                },
                                PacketWrite {
                                    tensor: dyn_h.st_dt,
                                    offset: 0,
                                    data: PacketData::Host(as_bytes(&dt_arr)),
                                },
                            ],
                            &[dit_prog],
                            None,
                        )?;
                    }
                    lm_rt.step_programs(
                        &[],
                        &[tail_prog],
                        Some((
                            lm.st_out_latent,
                            0,
                            &mut st_latent_buf[..k * patch_elems * 4],
                        )),
                    )?;
                }
                gpu_us += lm_rt.last_run_us();
                lm_rt.read_tensor_at(lm.st_out_stop, 0, as_bytes_mut(&mut st_stop_buf[..k * 2]))?;
                lm_rt.read_tensor_at(
                    lm.st_out_cond,
                    0,
                    &mut st_cond_buf[..k * patch_bf16_bytes],
                )?;

                let mut at = 0;
                while at < k {
                    let n = (k - at).min(VAE_MAX_BATCH);
                    let &(cap, vae_prog) = vae
                        .steps
                        .iter()
                        .find(|&&(cap, _)| cap >= n)
                        .ok_or_else(|| RuntimeError::Msg(format!("missing audiovae step.b{n}")))?;
                    // The step rung's own padding rows pad the last group.
                    vae_rt.step_programs(
                        &[
                            PacketWrite {
                                tensor: vae.latent,
                                offset: 0,
                                data: PacketData::Host(
                                    &st_latent_buf
                                        [at * patch_elems * 4..(at + n) * patch_elems * 4],
                                ),
                            },
                            PacketWrite {
                                tensor: vae.slot,
                                offset: 0,
                                data: PacketData::Host(as_bytes(&st_slots_buf[at..at + cap])),
                            },
                            PacketWrite {
                                tensor: vae.pos,
                                offset: 0,
                                data: PacketData::Host(as_bytes(&vae_pos_buf[at..at + cap])),
                            },
                        ],
                        &[vae_prog],
                        Some((
                            vae.pcm,
                            0,
                            as_bytes_mut(&mut vae_pcm_buf[..n * chunk_samples]),
                        )),
                    )?;
                    let vae_us = vae_rt.last_run_us();
                    gpu_us += vae_us;
                    metrics
                        .buckets
                        .record(Family::Codec, n, cap, Some(vae_us as u64));
                    let now_emit = Instant::now();
                    for (idx, s) in grp[at..at + n].iter_mut().enumerate() {
                        let pcm =
                            vae_pcm_buf[idx * chunk_samples..(idx + 1) * chunk_samples].to_vec();
                        let stop = &st_stop_buf[(at + idx) * 2..(at + idx) * 2 + 2];
                        let send_ok = s.out.send(Ok(pcm)).is_ok();
                        if send_ok {
                            if s.first_chunk_at.is_none() {
                                s.first_chunk_at = Some(now_emit);
                                let ms = |from: Instant, to: Instant| {
                                    to.duration_since(from).as_secs_f64() * 1000.0
                                };
                                let (start, end) = s.prefill;
                                tracing::debug!(
                                    queued_ms = ms(s.submitted, start),
                                    prefill_ms = ms(start, end),
                                    audio_ms = ms(end, now_emit),
                                    prompt_rows = s.pos,
                                    streams = k,
                                    "voxcpm2 first audio"
                                );
                            }
                            s.chunks_emitted = s.chunks_emitted.saturating_add(1);
                        }
                        done.push(
                            !send_ok
                                || (s.step_idx > s.min_len && stop[1] > stop[0])
                                || s.step_idx + 1 >= s.max_len
                                || (s.pos as usize) + 1 >= lm.max_ctx,
                        );
                    }
                    at += n;
                }
                Ok(())
            })();

            if let Err(e) = step_res {
                let msg = format!("voxcpm2 step failed: {e}");
                tracing::error!("{msg}");
                for s in grp.drain(..) {
                    let _ = s.out.send(Err(msg.clone()));
                    live_slots.remove(&s.slot_id);
                    free_slots.insert(s.slot_id);
                    retired = true;
                }
                continue;
            }
            let now_emit = Instant::now();
            // A finished stream ends here, not after the language models: its caller's next request
            // can then join the pass after them.
            for (s, _) in grp.iter_mut().zip(&done).filter(|(_, finished)| **finished) {
                s.out = tokio::sync::mpsc::unbounded_channel().0;
            }

            // Requests that arrived while the audio was made join this step's tail: their text
            // prefill reads the same weights, so it rides instead of taking a pass of its own.
            let mut riders: Vec<(u32, Job)> = Vec::new();
            let mut ride_toks = 0usize;
            let staying = done.iter().filter(|d| !**d).count();
            let ride_cap = lm
                .ride_tails
                .iter()
                .filter(|&&(b, ..)| b == b_cap && split.is_some() && lone_group && staying > 0)
                .map(|&(_, rows, _)| rows - b_cap)
                .max()
                .unwrap_or(0);
            if ride_cap > 0 {
                while let Ok(job) = rx.try_recv() {
                    pending.push_back(job);
                }
                pending.retain(|j| !j.out.is_closed());
                clips.take(&mut pending, &voices);
            }
            if ride_cap > 0 && !pending.is_empty() {
                let min_runway_ms = grp
                    .iter()
                    .zip(&done)
                    .filter(|(_, finished)| !**finished)
                    .filter_map(|(s, _)| s.runway_ms(now_emit, chunk_ms))
                    .reduce(f64::min);
                let load = PlaybackLoad {
                    active: staying,
                    runway_ms: min_runway_ms,
                };
                (ceiling, _) = admit(&mut pacer, load, ceiling, &metrics);
                let (max_admit, max_rows) = pacer.plan_ride(
                    staying,
                    min_runway_ms,
                    ceiling,
                    free_slots.len().min(pending.len()),
                );
                let ride_cap = ride_cap.min(max_rows.saturating_sub(b_cap));
                while riders.len() < max_admit.min(max_pk_reqs) {
                    let Some(job) = pending.front() else { break };
                    if !job.packable(&voices) || ride_toks + job.tokens.len() > ride_cap {
                        break;
                    }
                    let Some(slot_id) = alloc_slot(
                        lm_rt,
                        vae_rt,
                        &mut free_slots,
                        &mut live_slots,
                        &mut vmm_dirty,
                        &mut last_oom_warn,
                    ) else {
                        break;
                    };
                    let job = pending.pop_front().expect("checked above");
                    ride_toks += job.tokens.len();
                    riders.push((slot_id, job));
                }
            }

            let joined = riders.len();
            // The hidden states of the next patch; nobody needs them when every stream ended.
            if staying > 0 {
                let advanced = (|| -> Result<()> {
                    if let (Some(pk), false) = (&lm.pf_packed, riders.is_empty()) {
                        let live = LiveRows {
                            slots: &st_slots_buf[..b_cap],
                            pos: &st_pos_buf[..b_cap],
                            out_lm: &mut st_lm_buf[..k * lm_bytes],
                            out_res: &mut st_res_buf[..k * lm_bytes],
                        };
                        let (rows, joined) = run_prefill_packed(
                            lm_rt,
                            lm,
                            pk,
                            &mut voices,
                            &mut pf_stage,
                            &riders,
                            ride_toks,
                            Some(live),
                        )?;
                        metrics
                            .buckets
                            .record(Family::Prefill, b_cap + ride_toks, rows, None);
                        next_active.extend(joined);
                        return Ok(());
                    }
                    if let Some((_, tail)) = split {
                        lm_rt.step_programs(
                            &[],
                            &[tail],
                            Some((lm.st_out_lm, 0, &mut st_lm_buf[..k * lm_bytes])),
                        )?;
                    } else {
                        lm_rt.read_tensor_at(lm.st_out_lm, 0, &mut st_lm_buf[..k * lm_bytes])?;
                    }
                    lm_rt.read_tensor_at(lm.st_out_res, 0, &mut st_res_buf[..k * lm_bytes])
                })();
                if let Err(e) = advanced {
                    let msg = format!("voxcpm2 step failed: {e}");
                    tracing::error!("{msg}");
                    for (slot_id, job) in riders {
                        let _ = job.out.send(Err(msg.clone()));
                        live_slots.remove(&slot_id);
                        free_slots.insert(slot_id);
                        retired = true;
                    }
                    for (s, finished) in grp.iter().zip(done.iter_mut()) {
                        if !*finished {
                            let _ = s.out.send(Err(msg.clone()));
                            *finished = true;
                        }
                    }
                }
                gpu_us += lm_rt.last_run_us();
                let ms = t_step.elapsed().as_secs_f64() * 1000.0;
                if use_fused {
                    pacer.record_step(b_cap, ms);
                }
                metrics
                    .buckets
                    .record(Family::Decode, k, b_cap, Some((ms * 1000.0) as u64));
            }

            tracing::debug!(
                streams = k,
                joined,
                gpu_ms = gpu_us / 1000.0,
                step_ms = t_step.elapsed().as_secs_f64() * 1000.0,
                loop_ms = t_loop.elapsed().as_secs_f64() * 1000.0,
                "voxcpm2 step"
            );
            t_loop = Instant::now();
            for ((idx, mut s), finished) in grp.drain(..).enumerate().zip(done) {
                if finished {
                    live_slots.remove(&s.slot_id);
                    free_slots.insert(s.slot_id);
                    retired = true;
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
        }
        active = next_active;
        if retired && lm.scratch_slot.is_some() {
            let max_live = live_slots.last().copied();
            lm_rt.trim_slots_above(max_live, lm.max_slots as u32);
            vae_rt.trim_slots_above(max_live, vae.max_slots as u32);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_prefill_job(
    lm_rt: &mut dyn PacketRuntime,
    lm: &LmHandles,
    vae_rt: &mut dyn PacketRuntime,
    vae: &VaeHandles,
    stage: &mut PrefillStage,
    clips: &mut Clips,
    voices: &mut VoicePrefixes,
    slot_id: u32,
    job: &Job,
) -> Result<ActiveSlot> {
    if let Some(clip) = &job.clip {
        let slot =
            run_prefill_with_audio(lm_rt, lm, vae_rt, vae, stage, clips, slot_id, job, clip)?;
        if let Some(voice) = job.voice() {
            let rows = (slot.pos as usize).saturating_sub(job.tokens.len());
            voices.store(lm_rt, voice, slot_id, rows);
        }
        Ok(slot)
    } else {
        run_prefill(lm_rt, lm, stage, slot_id, job)
    }
}

/// Encode the next patch of a 16 kHz mono reference clip via AudioVAE V2 `enc.f4`, after those in
/// `out`, as BF16 `[4, 64]`; whether it was the last.
fn encode_patch(
    vae_rt: &mut dyn PacketRuntime,
    vae: &VaeHandles,
    pcm: &[f32],
    feat_dim: usize,
    out: &mut Vec<u8>,
) -> Result<bool> {
    let enc = vae.enc.as_ref().ok_or_else(|| {
        RuntimeError::Msg("voxcpm audiovae packet lacks 16 kHz enc.f4 encoder".into())
    })?;
    let patch_samples = vae.patch_size * enc.frame_samples;
    let patch_elems = vae.patch_size * feat_dim;
    let patch = out.len() / (patch_elems * 2);
    let start = (patch * patch_samples).min(pcm.len());
    let end = (start + patch_samples).min(pcm.len());
    let mut pcm_chunk = vec![0.0f32; patch_samples];
    pcm_chunk[..end - start].copy_from_slice(&pcm[start..end]);
    let mut latent = vec![0.0f32; patch_elems];
    vae_rt.step_programs(
        &[
            PacketWrite {
                tensor: enc.pcm,
                offset: 0,
                data: PacketData::Host(as_bytes(&pcm_chunk)),
            },
            PacketWrite {
                tensor: enc.slot,
                offset: 0,
                data: PacketData::Host(as_bytes(&[0u32])),
            },
            PacketWrite {
                tensor: enc.pos,
                offset: 0,
                data: PacketData::Host(as_bytes(&[patch as u32])),
            },
        ],
        &[enc.prog],
        Some((enc.latent, 0, as_bytes_mut(&mut latent))),
    )?;
    out.extend(latent.iter().flat_map(|&v| f32_to_bf16_le(v)));
    Ok(end == pcm.len())
}

#[allow(clippy::too_many_arguments)]
fn run_prefill_with_audio(
    lm_rt: &mut dyn PacketRuntime,
    lm: &LmHandles,
    vae_rt: &mut dyn PacketRuntime,
    vae: &VaeHandles,
    stage: &mut PrefillStage,
    clips: &mut Clips,
    slot_id: u32,
    job: &Job,
    clip: &Clip,
) -> Result<ActiveSlot> {
    let t_prefill = Instant::now();
    let pf_audio = lm.pf_audio.as_ref().ok_or_else(|| {
        RuntimeError::Msg("voxcpm2 packet lacks multimodal prefill.t{T} programs".into())
    })?;
    let patch_bf16_bytes = lm.patch_size * lm.feat_dim * 2;
    let ref_bf16 = match &job.latents {
        Some(latents) => Arc::clone(latents),
        None => clips.encode_whole(vae_rt, vae, clip, lm.feat_dim)?,
    };
    let n_patches = ref_bf16.len() / patch_bf16_bytes;
    let seq_len = if job.continuation {
        job.tokens.len() + n_patches
    } else {
        1 + n_patches + 1 + job.tokens.len()
    };
    let &(t_cap, prog) = pf_audio
        .prefill_full
        .iter()
        .find(|&&(cap, _)| cap >= seq_len)
        .ok_or_else(|| {
            RuntimeError::Msg(format!(
                "voxcpm audio prefill: seq_len {seq_len} exceeds max capacity"
            ))
        })?;

    stage.ids[..t_cap].fill(0);
    stage.tmask[..t_cap].fill(0.0);
    stage.amask[..t_cap].fill(0.0);
    stage.feat[..t_cap * patch_bf16_bytes].fill(0);

    let init_cond = if job.continuation {
        // Ultimate / continuation cloning: [tok(ref_text + text), audio_start, ref_audio_patches...]
        let tlen = job.tokens.len();
        stage.ids[..tlen].copy_from_slice(&job.tokens);
        stage.tmask[..tlen].fill(1.0);
        stage.amask[tlen..tlen + n_patches].fill(1.0);
        stage.feat[tlen * patch_bf16_bytes..(tlen + n_patches) * patch_bf16_bytes]
            .copy_from_slice(&ref_bf16);
        ref_bf16[(n_patches - 1) * patch_bf16_bytes..n_patches * patch_bf16_bytes].to_vec()
    } else {
        // Controllable cloning: [ref_audio_start(103), ref_audio_patches..., ref_audio_end(104), text..., audio_start(101)]
        stage.ids[0] = lm.ref_audio_start_token;
        stage.tmask[0] = 1.0;
        stage.amask[1..1 + n_patches].fill(1.0);
        stage.feat[patch_bf16_bytes..(1 + n_patches) * patch_bf16_bytes].copy_from_slice(&ref_bf16);
        let end_pos = 1 + n_patches;
        stage.ids[end_pos] = lm.ref_audio_end_token;
        stage.tmask[end_pos] = 1.0;
        let text_start = end_pos + 1;
        stage.ids[text_start..text_start + job.tokens.len()].copy_from_slice(&job.tokens);
        stage.tmask[text_start..text_start + job.tokens.len()].fill(1.0);
        vec![0u8; patch_bf16_bytes]
    };

    let slot_arr = [slot_id];
    let len_arr = [seq_len as u32];
    let lm_bytes = lm.hidden_size * 2;
    let mut lm_hidden = vec![0u8; lm_bytes];
    let mut res_hidden = vec![0u8; lm_bytes];
    lm_rt.step_programs(
        &[
            PacketWrite {
                tensor: lm.pf_ids,
                offset: 0,
                data: PacketData::Host(as_bytes(&stage.ids[..t_cap])),
            },
            PacketWrite {
                tensor: lm.pf_tmask,
                offset: 0,
                data: PacketData::Host(as_bytes(&stage.tmask[..t_cap])),
            },
            PacketWrite {
                tensor: pf_audio.pf_amask,
                offset: 0,
                data: PacketData::Host(as_bytes(&stage.amask[..t_cap])),
            },
            PacketWrite {
                tensor: pf_audio.pf_feat,
                offset: 0,
                data: PacketData::Host(&stage.feat[..t_cap * patch_bf16_bytes]),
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
        ],
        &[prog],
        Some((lm.pf_out_lm, 0, &mut lm_hidden)),
    )?;
    lm_rt.read_tensor_at(lm.pf_out_res, 0, &mut res_hidden)?;

    Ok(ActiveSlot {
        slot_id,
        pos: seq_len as u32,
        step_idx: 0,
        min_len: job.min_len,
        max_len: job.max_len,
        cfg_value: job.cfg_value,
        inference_timesteps: job.inference_timesteps,
        rng: job.seed ^ 0x517C_C1B7_2722_0A95,
        submitted: job.submitted,
        prefill: (t_prefill, Instant::now()),
        first_chunk_at: None,
        chunks_emitted: 0,
        lm_hidden,
        res_hidden,
        cond: init_cond,
        out: job.out.clone(),
    })
}

fn run_prefill(
    lm_rt: &mut dyn PacketRuntime,
    lm: &LmHandles,
    stage: &mut PrefillStage,
    slot_id: u32,
    job: &Job,
) -> Result<ActiveSlot> {
    let t_prefill = Instant::now();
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

    stage.ids[..seq_len].copy_from_slice(&job.tokens);
    stage.ids[seq_len..t_cap].fill(0);
    stage.tmask[..seq_len].fill(1.0);
    stage.tmask[seq_len..t_cap].fill(0.0);
    let slot_arr = [slot_id];
    let len_arr = [seq_len as u32];

    let lm_bytes = lm.hidden_size * 2;
    let mut lm_hidden = vec![0u8; lm_bytes];
    let mut res_hidden = vec![0u8; lm_bytes];
    lm_rt.step_programs(
        &[
            PacketWrite {
                tensor: lm.pf_ids,
                offset: 0,
                data: PacketData::Host(as_bytes(&stage.ids[..t_cap])),
            },
            PacketWrite {
                tensor: lm.pf_tmask,
                offset: 0,
                data: PacketData::Host(as_bytes(&stage.tmask[..t_cap])),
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
        ],
        &[prog],
        Some((lm.pf_out_lm, 0, &mut lm_hidden)),
    )?;
    lm_rt.read_tensor_at(lm.pf_out_res, 0, &mut res_hidden)?;

    Ok(ActiveSlot {
        slot_id,
        pos: seq_len as u32,
        step_idx: 0,
        min_len: job.min_len,
        max_len: job.max_len,
        cfg_value: job.cfg_value,
        inference_timesteps: job.inference_timesteps,
        rng: job.seed ^ 0x517C_C1B7_2722_0A95,
        submitted: job.submitted,
        prefill: (t_prefill, Instant::now()),
        first_chunk_at: None,
        chunks_emitted: 0,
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
    voices: &mut VoicePrefixes,
    stage: &mut PrefillStage,
    batch: &[(u32, Job)],
    tot_toks: usize,
    live: Option<LiveRows<'_>>,
) -> Result<(usize, Vec<ActiveSlot>)> {
    let t_prefill = Instant::now();
    // The live streams' rows of a token-batched step tail lead; their padding rows count.
    let lead = live.as_ref().map_or(0, |l| l.slots.len());
    let tot_toks = lead + tot_toks;
    let rung = match &live {
        Some(_) => ride_rung(&lm.ride_tails, lead, tot_toks),
        None => lm
            .prefill_packed
            .iter()
            .copied()
            .find(|&(cap, _)| cap >= tot_toks),
    };
    let (t_cap, prog) = rung.ok_or_else(|| {
        RuntimeError::Msg(format!(
            "voxcpm packed prefill: {tot_toks} rows exceed max capacity"
        ))
    })?;
    let n_reqs = batch.len();
    let mut off = lead;
    if let Some(l) = &live {
        stage.ids[..lead].fill(0);
        stage.tmask[..lead].fill(0.0);
        stage.tok_slot[..lead].copy_from_slice(l.slots);
        stage.tok_pos[..lead].copy_from_slice(l.pos);
        stage.amask[..lead].fill(1.0);
        stage.amask[lead..t_cap].fill(0.0);
        let amask = lm.pf_audio.as_ref().map(|a| a.pf_amask).ok_or_else(|| {
            RuntimeError::Msg("voxcpm token batch: the packet has no audio mask".into())
        })?;
        lm_rt.write_tensor_at(amask, 0, as_bytes(&stage.amask[..t_cap]))?;
    }
    let mut first = Vec::with_capacity(n_reqs);
    for (r, (slot_id, job)) in batch.iter().enumerate() {
        let len = job.tokens.len();
        let base = match job.voice() {
            Some(voice) => voices.restore(lm_rt, voice, *slot_id)?.unwrap_or(0),
            None => 0,
        };
        first.push(base);
        stage.ids[off..off + len].copy_from_slice(&job.tokens);
        stage.tmask[off..off + len].fill(1.0);
        stage.tok_slot[off..off + len].fill(*slot_id);
        for p in 0..len {
            stage.tok_pos[off + p] = base + p as u32;
        }
        stage.req_last[r] = (off + len - 1) as u32;
        off += len;
    }
    stage.ids[off..t_cap].fill(0);
    stage.tmask[off..t_cap].fill(0.0);
    stage.tok_slot[off..t_cap].fill(0);
    stage.tok_pos[off..t_cap].fill(0);
    let n_tok_arr = [tot_toks as u32];
    let n_reqs_arr = [n_reqs as u32];

    let lm_bytes = lm.hidden_size * 2;
    lm_rt.step_programs(
        &[
            PacketWrite {
                tensor: lm.pf_ids,
                offset: 0,
                data: PacketData::Host(as_bytes(&stage.ids[..t_cap])),
            },
            PacketWrite {
                tensor: lm.pf_tmask,
                offset: 0,
                data: PacketData::Host(as_bytes(&stage.tmask[..t_cap])),
            },
            PacketWrite {
                tensor: lm.pf_seq_len,
                offset: 0,
                data: PacketData::Host(as_bytes(&n_tok_arr)),
            },
            PacketWrite {
                tensor: pk.tok_slot,
                offset: 0,
                data: PacketData::Host(as_bytes(&stage.tok_slot[..t_cap])),
            },
            PacketWrite {
                tensor: pk.tok_pos,
                offset: 0,
                data: PacketData::Host(as_bytes(&stage.tok_pos[..t_cap])),
            },
            PacketWrite {
                tensor: pk.req_last,
                offset: 0,
                data: PacketData::Host(as_bytes(&stage.req_last[..n_reqs])),
            },
            PacketWrite {
                tensor: pk.n_reqs,
                offset: 0,
                data: PacketData::Host(as_bytes(&n_reqs_arr)),
            },
        ],
        &[prog],
        Some((pk.out_lm, 0, &mut stage.all_lm[..n_reqs * lm_bytes])),
    )?;
    lm_rt.read_tensor_at(pk.out_res, 0, &mut stage.all_res[..n_reqs * lm_bytes])?;
    if let Some(l) = live {
        lm_rt.read_tensor_at(lm.st_out_lm, 0, l.out_lm)?;
        lm_rt.read_tensor_at(lm.st_out_res, 0, l.out_res)?;
    }

    let mut out = Vec::with_capacity(n_reqs);
    for (r, &(slot_id, ref job)) in batch.iter().enumerate() {
        out.push(ActiveSlot {
            slot_id,
            pos: first[r] + job.tokens.len() as u32,
            step_idx: 0,
            min_len: job.min_len,
            max_len: job.max_len,
            cfg_value: job.cfg_value,
            inference_timesteps: job.inference_timesteps,
            rng: job.seed ^ 0x517C_C1B7_2722_0A95,
            submitted: job.submitted,
            prefill: (t_prefill, Instant::now()),
            first_chunk_at: None,
            chunks_emitted: 0,
            lm_hidden: stage.all_lm[r * lm_bytes..(r + 1) * lm_bytes].to_vec(),
            res_hidden: stage.all_res[r * lm_bytes..(r + 1) * lm_bytes].to_vec(),
            cond: vec![0u8; lm.patch_size * lm.feat_dim * 2],
            out: job.out.clone(),
        });
    }
    Ok((t_cap, out))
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

    fn test_job(tokens: usize) -> Job {
        // A dropped receiver is a caller who left.
        let (out, rx) = tokio::sync::mpsc::unbounded_channel();
        std::mem::forget(rx);
        Job {
            tokens: vec![0; tokens],
            clip: None,
            latents: None,
            continuation: false,
            cfg_value: 2.0,
            inference_timesteps: 10,
            seed: 0,
            min_len: 1,
            max_len: 10,
            _ticket: QueueTicket(Default::default()),
            submitted: Instant::now(),
            out,
        }
    }

    #[test]
    fn a_full_queue_refuses_until_a_request_leaves_it() {
        let queued = Arc::new(AtomicUsize::new(0));
        let first = QueueTicket::take(&queued, 2);
        let second = QueueTicket::take(&queued, 2);
        assert!(first.is_some() && second.is_some());
        assert!(QueueTicket::take(&queued, 2).is_none());
        assert_eq!(queued.load(Ordering::Relaxed), 2);
        drop(first);
        assert!(QueueTicket::take(&queued, 2).is_some());
    }

    #[test]
    fn a_ride_takes_the_narrowest_tail_of_its_step_rung() {
        let tails = [(8, 128, 1), (8, 256, 2), (16, 128, 3), (16, 256, 4)];
        assert_eq!(ride_rung(&tails, 8, 128), Some((128, 1)));
        assert_eq!(ride_rung(&tails, 16, 129), Some((256, 4)));
        assert_eq!(ride_rung(&tails, 16, 257), None);
        assert_eq!(ride_rung(&tails, 12, 64), None);
    }

    #[test]
    fn packed_mapping_stops_at_the_last_eligible_slot() {
        let mut jobs = VecDeque::from([2, 3, 4, 1].map(test_job));
        let free = BTreeSet::from([0, 3, 7]);
        let target = |jobs: &VecDeque<Job>, cap, budget| {
            packed_slot_target(jobs, &free, cap, budget, |j| j.clip.is_none())
        };
        assert_eq!(target(&jobs, 4, 4), None);
        assert_eq!(target(&jobs, 4, 5), Some(3));
        assert_eq!(target(&jobs, 2, 10), Some(3));
        assert_eq!(target(&jobs, 4, 10), Some(7));
        jobs[2].clip = Some(Clip::new(vec![0.0]));
        assert_eq!(target(&jobs, 4, 10), Some(3));
        // A cached voice joins the wave.
        assert_eq!(packed_slot_target(&jobs, &free, 4, 10, |_| true), Some(7));
        jobs[1].out = tokio::sync::mpsc::unbounded_channel().0;
        assert_eq!(target(&jobs, 4, 10), None);
    }

    #[test]
    fn patch_limit_never_exceeds_request_or_remaining_context() {
        assert_eq!(patch_limit(10, 4, 4, 2048), 4);
        assert_eq!(patch_limit(10, 2, 1, 2048), 1);
        assert_eq!(patch_limit(10, 8, 20, 3), 3);
        assert_eq!(patch_limit(10, 2, 20, 0), 0);
        assert_eq!(patch_limit(1, 20, 50, 2048), 20);
        assert_eq!(patch_limit(1, 2, 50, 2048), 16);
    }

    #[test]
    fn cjk_multichar_splitting_matches_voxcpm_contract() {
        assert_eq!(split_multichar_cjk_token("你好"), Some(vec!['你', '好']));
        assert_eq!(
            split_multichar_cjk_token("世界和平"),
            Some(vec!['世', '界', '和', '平'])
        );
        assert_eq!(split_multichar_cjk_token("你"), None);
        assert_eq!(split_multichar_cjk_token("hello"), None);
        assert_eq!(split_multichar_cjk_token("你好!"), None);
    }

    #[test]
    fn a_new_clip_waits_and_a_known_one_does_not() {
        let job = |pcm: Option<f32>| {
            let mut j = test_job(4);
            j.clip = pcm.map(|v| Clip::new(vec![v; 8]));
            j
        };
        let voices = VoicePrefixes::new(Vec::new(), 1, 1);
        let mut clips = Clips::default();
        let known = Clip::new(vec![0.5; 8]);
        clips.keep(known.key, vec![7]);
        let mut pending: VecDeque<Job> =
            [job(None), job(Some(0.1)), job(Some(0.5)), job(Some(0.2))].into();
        clips.take(&mut pending, &voices);
        assert_eq!((pending.len(), clips.waiting.len()), (2, 2));
        assert_eq!(pending[1].latents.as_deref(), Some(&vec![7]));
        // Encoded since, and pushed out of the recent clips: the request still has its own.
        for v in 0..Clips::RECENT {
            clips.keep(Clip::new(vec![v as f32]).key, Vec::new());
        }
        clips.take(&mut pending, &voices);
        assert_eq!((pending.len(), clips.waiting.len()), (2, 2));
        assert!(clips.recall(&known).is_none());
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
