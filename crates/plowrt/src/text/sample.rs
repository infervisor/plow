//! §H/§L Sampler — greedy / temperature / top-k / top-p / min-p, with hooks for
//! repetition penalty and logit bias. Reads a logits row; returns a token id.
//!
//! Default decode samples on-device (only the token id comes back). This host
//! sampler is the fallback path used when logprobs / guided / beam need the full
//! logits row (§M per-token output).

use std::cell::RefCell;

use rustc_hash::FxHashMap;

/// Sampling parameters from the request.
#[derive(Clone, Debug)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub min_p: f32,
    pub repetition_penalty: f32,
    /// OpenAI `presence_penalty`: a flat subtraction applied once to any token
    /// that has already been produced. DISTINCT from `repetition_penalty`,
    /// which is multiplicative and sign-dependent — a client setting one does
    /// not get the other.
    pub presence_penalty: f32,
    /// OpenAI `frequency_penalty`: subtracted once per prior occurrence, so it
    /// scales with how often the token has been used.
    pub frequency_penalty: f32,
    /// (token, bias) additive logit adjustments.
    pub logit_bias: Vec<(u32, f32)>,
    /// OpenAI `logprobs`: report each generated token's (and its alternatives') log-probability.
    pub logprobs: Option<crate::text::logprobs::LogprobRequest>,
    /// A grammar masks each step's row (`response_format`); the mask lives with the request.
    pub guided: bool,
}

impl SamplingParams {
    /// Whether sampling is effectively greedy (deterministic argmax).
    #[inline]
    pub fn is_greedy(&self) -> bool {
        self.temperature <= f32::EPSILON || self.top_k == 1
    }

    /// Whether the request depends on its sampling parameters being applied: not greedy, or
    /// anything [`Self::needs_host_logits`] covers.
    pub fn samples(&self) -> bool {
        !self.is_greedy() || self.needs_host_logits()
    }

    /// Whether this row must be sampled on the HOST.
    ///
    /// The device sampler covers temperature/top_k/top_p/min_p but owns no
    /// per-row token history, so anything derived from what the row has already
    /// emitted — the three penalties — and any logit bias needs the full logits
    /// row downloaded. One predicate so the eligibility checks in `serve::mux`
    /// cannot drift apart from the set of knobs this struct carries.
    pub fn needs_host_logits(&self) -> bool {
        self.repetition_penalty != 1.0 || self.needs_host_logits_except_repetition()
    }

    /// [`Self::needs_host_logits`] for a sampler that applies `repetition_penalty` itself (the
    /// device sampler with its per-slot history).
    pub fn needs_host_logits_except_repetition(&self) -> bool {
        self.presence_penalty != 0.0
            || self.frequency_penalty != 0.0
            || !self.logit_bias.is_empty()
            || self.logprobs.is_some()
            || self.guided
    }
}

impl Default for SamplingParams {
    fn default() -> Self {
        SamplingParams {
            temperature: 1.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            repetition_penalty: 1.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            logit_bias: Vec::new(),
            logprobs: None,
            guided: false,
        }
    }
}

/// Reusable workspace for stochastic sampling.
///
/// Keeping this buffer across calls avoids allocating and freeing a vocab-sized
/// vector for every generated token. Callers with per-executor state can use
/// sample_with_scratch directly; sample uses one workspace per worker thread.
#[derive(Debug, Default)]
pub struct SamplerScratch {
    probs: Vec<(usize, f32)>,
}

impl SamplerScratch {
    pub fn new(vocab: usize) -> Self {
        Self {
            probs: Vec::with_capacity(vocab),
        }
    }
}

thread_local! {
    static SAMPLER_SCRATCH: RefCell<SamplerScratch> =
        RefCell::new(SamplerScratch::default());
}

/// Greedy argmax — the cheapest path (temperature 0 / top_k 1).
pub fn argmax(logits: &[f32]) -> u32 {
    let mut best = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best = i;
        }
    }
    best as u32
}

thread_local! {
    /// Token -> occurrences in `prior`, reused across calls so the presence /
    /// frequency pass allocates nothing after the first row it runs on.
    static PENALTY_COUNTS: RefCell<FxHashMap<u32, u32>> = RefCell::new(FxHashMap::default());
}

/// Apply the three penalties and logit bias in place (pre-softmax).
///
/// `prior` is the row's own generated history, which is what OpenAI's
/// presence/frequency penalties are defined over.
pub fn apply_penalties(logits: &mut [f32], prior: &[u32], params: &SamplingParams) {
    if params.repetition_penalty != 1.0 {
        thread_local! {
            static REPETITION_SEEN: RefCell<Vec<u64>> = RefCell::new(Vec::new());
        }
        REPETITION_SEEN.with(|seen| {
            let mut seen = seen.borrow_mut();
            let words = logits.len().div_ceil(64);
            if seen.len() < words {
                seen.resize(words, 0);
            }
            seen[..words].fill(0);
            for &t in prior {
                let (w, bit) = (t as usize / 64, 1u64 << (t % 64));
                if let (Some(l), Some(s)) = (logits.get_mut(t as usize), seen.get_mut(w)) {
                    if *s & bit == 0 {
                        *s |= bit;
                        *l = if *l > 0.0 {
                            *l / params.repetition_penalty
                        } else {
                            *l * params.repetition_penalty
                        };
                    }
                }
            }
        });
    }
    if params.presence_penalty != 0.0 || params.frequency_penalty != 0.0 {
        PENALTY_COUNTS.with(|c| {
            let mut counts = c.borrow_mut();
            counts.clear();
            for &t in prior {
                *counts.entry(t).or_insert(0) += 1;
            }
            for (&t, &n) in counts.iter() {
                if let Some(l) = logits.get_mut(t as usize) {
                    *l -= params.presence_penalty + params.frequency_penalty * n as f32;
                }
            }
        });
    }
    for &(t, b) in &params.logit_bias {
        if let Some(l) = logits.get_mut(t as usize) {
            *l += b;
        }
    }
}

/// One row's draw for a sampler in a device program. All FP32, as the program takes them.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Draw {
    /// 1 / temperature. 0: the most likely token.
    pub inv_temperature: f32,
    /// In `[0, 1)`.
    pub uniform: f32,
    pub top_p: f32,
    pub top_k: f32,
}

impl Draw {
    pub const GREEDY: Draw = Draw {
        inv_temperature: 0.0,
        uniform: 0.0,
        top_p: 1.0,
        top_k: f32::MAX,
    };

    pub fn new(params: &SamplingParams, uniform: f32) -> Self {
        if params.is_greedy() {
            return Draw::GREEDY;
        }
        Draw {
            inv_temperature: 1.0 / params.temperature,
            uniform,
            top_p: params.top_p,
            top_k: match params.top_k {
                0 => f32::MAX,
                k => k as f32,
            },
        }
    }

    pub fn to_le_bytes(self) -> [u8; 16] {
        let all = [self.inv_temperature, self.uniform, self.top_p, self.top_k];
        let mut out = [0; 16];
        for (to, v) in out.chunks_exact_mut(4).zip(all) {
            to.copy_from_slice(&v.to_le_bytes());
        }
        out
    }
}

/// The sampler of a backend that refuses what it cannot do.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SamplingLimit {
    /// Only the most likely token.
    Argmax,
    /// Temperature, top_p, and top_k up to this, on the device.
    TopK(u32),
}

impl SamplingLimit {
    /// Why it cannot serve `params`, and the request field to blame.
    pub(crate) fn refuses(self, params: &SamplingParams) -> Option<(String, Option<&'static str>)> {
        if params.needs_host_logits() {
            let what =
                "this model samples on the device and cannot apply penalties, `logit_bias`, \
                        `logprobs` or a grammar";
            return Some((what.into(), None));
        }
        if params.is_greedy() {
            return None;
        }
        match self {
            SamplingLimit::Argmax => Some((
                format!(
                    "this model returns only the most likely token and cannot apply `temperature` \
                     {}; send `temperature` 0",
                    params.temperature
                ),
                Some("temperature"),
            )),
            SamplingLimit::TopK(_) if params.min_p > 0.0 => {
                Some(("this model cannot apply `min_p`".into(), Some("min_p")))
            }
            SamplingLimit::TopK(most) if params.top_k > most as usize => Some((
                format!(
                    "this model keeps at most {most} tokens: `top_k` must be 1 to {most}, or 0"
                ),
                Some("top_k"),
            )),
            SamplingLimit::TopK(_) => None,
        }
    }
}

/// Sample a token from `logits` under `params`, using `rng01` in `[0, 1)` for the
/// stochastic draw. Deterministic given `rng01` (tests pass a fixed value).
pub fn sample(logits: &[f32], params: &SamplingParams, mask: Option<&[bool]>, rng01: f32) -> u32 {
    SAMPLER_SCRATCH
        .with(|scratch| sample_with_scratch(logits, params, mask, rng01, &mut scratch.borrow_mut()))
}

/// Sample using caller-owned reusable workspace.
pub fn sample_with_scratch(
    logits: &[f32],
    params: &SamplingParams,
    mask: Option<&[bool]>,
    rng01: f32,
    scratch: &mut SamplerScratch,
) -> u32 {
    // Structured-decoding mask: forbid disallowed tokens (§L guided).
    let allowed = |i: usize| mask.map_or(true, |m| m.get(i).copied().unwrap_or(false));

    if params.is_greedy() {
        if mask.is_none() {
            return argmax(logits);
        }
        // Greedy over the allowed set.
        let mut best = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if allowed(i) && v > best_v {
                best_v = v;
                best = i;
            }
        }
        return best as u32;
    }

    // Temperature-scaled softmax over the allowed set, then top-k/top-p/min-p
    // truncation, then inverse-CDF draw with `rng01`.
    let inv_t = 1.0 / params.temperature;
    let probs = &mut scratch.probs;
    probs.clear();
    probs.extend(
        logits
            .iter()
            .enumerate()
            .filter(|(i, _)| allowed(*i))
            .map(|(i, &v)| (i, v * inv_t)),
    );
    if probs.is_empty() {
        return 0;
    }
    let maxl = probs
        .iter()
        .map(|(_, v)| *v)
        .fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0;
    for (_, v) in probs.iter_mut() {
        *v = (*v - maxl).exp();
        sum += *v;
    }
    for (_, v) in probs.iter_mut() {
        *v /= sum;
    }
    let desc = |a: &(usize, f32), b: &(usize, f32)| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.0.cmp(&b.0))
    };
    // Top-k first selects, then sorts only the k survivors: a full sort of a 262k vocabulary
    // costs milliseconds per row.
    if params.top_k > 0 && probs.len() > params.top_k {
        probs.select_nth_unstable_by(params.top_k - 1, desc);
        probs.truncate(params.top_k);
    }
    probs.sort_unstable_by(desc);
    if params.min_p > 0.0 {
        let thresh = probs[0].1 * params.min_p;
        probs.retain(|(_, p)| *p >= thresh);
    }
    // top-p nucleus
    if params.top_p < 1.0 {
        let mut acc = 0.0;
        let mut cut = probs.len();
        for (i, (_, p)) in probs.iter().enumerate() {
            acc += *p;
            if acc >= params.top_p {
                cut = i + 1;
                break;
            }
        }
        probs.truncate(cut);
    }
    let total: f32 = probs.iter().map(|(_, p)| *p).sum();
    let mut target = rng01 * total;
    for (i, p) in probs.iter() {
        target -= *p;
        if target <= 0.0 {
            return *i as u32;
        }
    }
    probs.last().map(|(i, _)| *i as u32).unwrap_or(0)
}

/// Classifier-free guidance over a (conditional, unconditional) logits pair, then the reference
/// sampling chain: repetition penalty, temperature, min_p, top_p.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CfgParams {
    pub cfg_weight: f32,
    pub temperature: f32,
    pub min_p: f32,
    pub top_p: f32,
    pub repetition_penalty: f32,
}

/// Deterministic per-request draws (splitmix64).
#[derive(Clone, Debug)]
pub struct SplitMix(u64);

impl SplitMix {
    pub fn new(seed: u64) -> Self {
        SplitMix(seed ^ 0x9E37_79B9_7F4A_7C15)
    }

    pub fn unit(&mut self) -> f32 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 40) as f32 / (1u64 << 24) as f32
    }
}

/// cond + w(cond - uncond), the repetition penalty once per distinct `history` token (as HF's
/// `RepetitionPenaltyLogitsProcessor`: gather / scatter), temperature, min_p, top_p, then a draw at
/// `u` in [0,1); `None` = greedy (argmax of the guided logits).
pub fn sample_cfg(
    p: &CfgParams,
    cond: &[f32],
    uncond: &[f32],
    history: impl IntoIterator<Item = u32>,
    u: Option<f32>,
    scratch: &mut Vec<f32>,
) -> u32 {
    scratch.clear();
    scratch.extend(
        cond.iter()
            .zip(uncond)
            .map(|(a, b)| a + p.cfg_weight * (a - b)),
    );
    sample_guided(p, history, u, scratch)
}

/// [`sample_cfg`] straight from the step's little-endian bf16 logits rows: the conversion fuses
/// into the guidance pass instead of filling two f32 rows first. Same token.
pub fn sample_cfg_bf16(
    p: &CfgParams,
    cond: &[u8],
    uncond: &[u8],
    history: impl IntoIterator<Item = u32>,
    u: Option<f32>,
    scratch: &mut Vec<f32>,
) -> u32 {
    let f = |b: &[u8]| f32::from_bits(u32::from(u16::from_le_bytes([b[0], b[1]])) << 16);
    scratch.clear();
    scratch.extend(
        cond.chunks_exact(2)
            .zip(uncond.chunks_exact(2))
            .map(|(a, b)| {
                let (a, b) = (f(a), f(b));
                a + p.cfg_weight * (a - b)
            }),
    );
    sample_guided(p, history, u, scratch)
}

/// The draw over guided logits already in `scratch`.
fn sample_guided(
    p: &CfgParams,
    history: impl IntoIterator<Item = u32>,
    u: Option<f32>,
    scratch: &mut Vec<f32>,
) -> u32 {
    let Some(u) = u else {
        return argmax(scratch);
    };
    if p.repetition_penalty != 1.0 {
        thread_local! {
            static SEEN: std::cell::RefCell<Vec<u64>> = const { std::cell::RefCell::new(Vec::new()) };
        }
        SEEN.with(|seen| {
            let mut seen = seen.borrow_mut();
            seen.clear();
            seen.resize(scratch.len().div_ceil(64), 0);
            for t in history {
                let (w, bit) = (t as usize / 64, 1u64 << (t % 64));
                if let (Some(x), Some(s)) = (scratch.get_mut(t as usize), seen.get_mut(w)) {
                    if *s & bit == 0 {
                        *s |= bit;
                        *x = if *x < 0.0 {
                            *x * p.repetition_penalty
                        } else {
                            *x / p.repetition_penalty
                        };
                    }
                }
            }
        });
    }
    if p.temperature <= f32::EPSILON {
        return argmax(scratch);
    }
    let inv_t = 1.0 / p.temperature;
    let m = scratch.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    for x in scratch.iter_mut() {
        *x = ((*x - m) * inv_t).exp();
    }
    // min_p over probabilities == min_p over unnormalised weights (the max weight is 1).
    let mut kept = 0.0f32;
    for x in scratch.iter_mut() {
        if *x < p.min_p {
            *x = 0.0;
        } else {
            kept += *x;
        }
    }
    if p.top_p < 1.0 {
        let mut order: Vec<usize> = (0..scratch.len()).filter(|&i| scratch[i] > 0.0).collect();
        order.sort_by(|&a, &b| scratch[b].total_cmp(&scratch[a]).then_with(|| a.cmp(&b)));
        let (mut acc, mut cut) = (0.0f32, order.len());
        for (k, &i) in order.iter().enumerate() {
            acc += scratch[i];
            if acc >= p.top_p * kept {
                cut = k + 1;
                break;
            }
        }
        for &i in &order[cut..] {
            kept -= scratch[i];
            scratch[i] = 0.0;
        }
    }
    let target = u * kept;
    let mut acc = 0.0f32;
    for (i, &x) in scratch.iter().enumerate() {
        acc += x;
        if x > 0.0 && acc > target {
            return i as u32;
        }
    }
    argmax(scratch)
}

#[cfg(test)]
mod tests {

    #[test]
    fn sample_cfg_bf16_matches_f32_rows() {
        let p = CfgParams {
            cfg_weight: 0.5,
            temperature: 0.8,
            min_p: 0.05,
            top_p: 0.9,
            repetition_penalty: 1.2,
        };
        let bf = |x: f32| (x.to_bits() >> 16) as u16;
        let cond: Vec<f32> = (0..97)
            .map(|i| f32::from_bits(u32::from(bf(((i * 37) % 97) as f32 * 0.1 - 3.0)) << 16))
            .collect();
        let uncond: Vec<f32> = (0..97)
            .map(|i| f32::from_bits(u32::from(bf(((i * 11) % 97) as f32 * 0.07 - 2.0)) << 16))
            .collect();
        let raw = |v: &[f32]| {
            v.iter()
                .flat_map(|x| bf(*x).to_le_bytes())
                .collect::<Vec<u8>>()
        };
        let (rc, ru) = (raw(&cond), raw(&uncond));
        let (mut s1, mut s2) = (Vec::new(), Vec::new());
        for i in 0..50 {
            let u = Some(i as f32 / 50.0);
            let a = sample_cfg(&p, &cond, &uncond, [3, 5, 5], u, &mut s1);
            let b = sample_cfg_bf16(&p, &rc, &ru, [3, 5, 5], u, &mut s2);
            assert_eq!(a, b);
        }
    }
    use super::*;

    #[test]
    fn caller_scratch_reuses_capacity_after_warmup() {
        let logits = vec![0.0; 1024];
        let params = SamplingParams::default();
        let mut scratch = SamplerScratch::new(logits.len());

        let _ = sample_with_scratch(&logits, &params, None, 0.5, &mut scratch);
        let capacity = scratch.probs.capacity();
        let allocation = scratch.probs.as_ptr();

        for draw in [0.0, 0.1, 0.5, 0.9] {
            let _ = sample_with_scratch(&logits, &params, None, draw, &mut scratch);
            assert_eq!(scratch.probs.capacity(), capacity);
            assert_eq!(scratch.probs.as_ptr(), allocation);
        }
    }

    #[test]
    fn reusable_scratch_preserves_mask_and_sampling_filters() {
        let logits = [0.0, 4.0, 3.0, 2.0];
        let mask = [true, false, true, true];
        let params = SamplingParams {
            temperature: 0.7,
            top_k: 2,
            top_p: 0.9,
            min_p: 0.1,
            ..SamplingParams::default()
        };
        let mut scratch = SamplerScratch::new(logits.len());

        let token = sample_with_scratch(&logits, &params, Some(&mask), 0.0, &mut scratch);

        assert_eq!(token, 2);
    }

    #[test]
    fn apply_penalties_deduplicates_repetition_penalty() {
        let mut logits1 = vec![2.0, -2.0, 1.0];
        let mut logits2 = vec![2.0, -2.0, 1.0];
        let params = SamplingParams {
            repetition_penalty: 1.2,
            ..SamplingParams::default()
        };
        // prior with token 0 once, token 1 once
        apply_penalties(&mut logits1, &[0, 1], &params);
        // prior with repeated occurrences: token 0 five times, token 1 three times
        apply_penalties(&mut logits2, &[0, 0, 0, 0, 0, 1, 1, 1], &params);
        assert_eq!(logits1, logits2);
        assert!((logits1[0] - (2.0 / 1.2)).abs() < 1e-6);
        assert!((logits1[1] - (-2.0 * 1.2)).abs() < 1e-6);
    }

    #[test]
    fn repetition_penalty_alone_is_device_eligible() {
        let rep = SamplingParams {
            repetition_penalty: 1.1,
            ..SamplingParams::default()
        };
        assert!(rep.needs_host_logits());
        assert!(!rep.needs_host_logits_except_repetition());
        for other in [
            SamplingParams {
                presence_penalty: 0.5,
                ..rep.clone()
            },
            SamplingParams {
                frequency_penalty: 0.5,
                ..rep.clone()
            },
            SamplingParams {
                logit_bias: vec![(3, 1.0)],
                ..rep.clone()
            },
        ] {
            assert!(other.needs_host_logits_except_repetition());
        }
        assert!(!SamplingParams::default().needs_host_logits());
    }

    #[test]
    fn top_k_1_is_greedy_and_matches_argmax() {
        let logits = [1.0, 5.0, 3.0, 2.0];
        let params = SamplingParams {
            temperature: 0.7,
            top_k: 1,
            ..SamplingParams::default()
        };
        assert!(params.is_greedy());
        assert_eq!(sample(&logits, &params, None, 0.99), 1);
    }

    #[test]
    fn tie_breaking_selects_lowest_index() {
        let logits = [2.0, 2.0, 1.0, 0.5];
        let params = SamplingParams {
            temperature: 1.0,
            top_k: 2,
            top_p: 1.0,
            ..SamplingParams::default()
        };
        // Both tokens 0 and 1 have identical logits (2.0). Ties must break by lowest index.
        assert_eq!(sample(&logits, &params, None, 0.0), 0);
    }

    #[test]
    fn sample_guided_zero_temperature_does_not_nan() {
        let p = CfgParams {
            cfg_weight: 0.5,
            temperature: 0.0,
            min_p: 0.0,
            top_p: 1.0,
            repetition_penalty: 1.2,
        };
        let cond = [1.0, 3.0, 2.0];
        let uncond = [1.0, 1.0, 0.0];
        let mut s = Vec::new();
        // Even if u is Some, zero temperature must return argmax without NaN.
        let tok = sample_cfg(&p, &cond, &uncond, [1], Some(0.5), &mut s);
        assert_eq!(tok, 1);
        // ...and still applies the repetition penalty before the argmax.
        let p = CfgParams {
            cfg_weight: 0.0,
            repetition_penalty: 3.0,
            ..p
        };
        let tok = sample_cfg(&p, &[2.0, 1.5], &[2.0, 1.5], [0], Some(0.5), &mut s);
        assert_eq!(tok, 1);
    }
}
