//! Admission against playback: which waiting streams join a stepped speech model's batch, and when.
//!
//! A language model's schedule protects the gap between tokens. A speech stream has a buffer
//! instead: every step yields one chunk of audio, and what was sent beyond what has played (its
//! runway) is how long the stream can wait. The pacer spends that runway on prefills and on wider
//! steps, from the measured time of each step and prefill rung.

/// Auto-measured real-time burst pacer for the continuous batching of a stepped speech model.
///
/// Tracks per-rung step latency and packed-prefill latency online so admission adapts to any GPU
/// without hardcoded hardware limits:
/// - Scales smoothly up the step ladder while `step_ms <= chunk_ms` (faster than real time).
/// - Interleaves at most one packed prefill wave per decode step, sized to active playback runway
///   so incoming bursts do not stall playing callers.
/// - Absorbs short burst peaks above the real-time rung when playing streams have banked playback
///   buffer, then cools back down the ladder automatically as active streams retire.
pub struct StepPacer {
    chunk_ms: f64,
    realtime: bool,
    step_rungs: Vec<usize>,
    step_ema_ms: Vec<Option<f64>>,
    step_samples: Vec<u32>,
    pf_rungs: Vec<usize>,
    pf_ema_ms: Vec<Option<f64>>,
    single_pf_ema_ms: Option<f64>,
    defer_steps: u32,
}

impl StepPacer {
    const EMA_ALPHA: f64 = 0.25;
    pub const MIN_RUNG_SAMPLES: u32 = 2;
    const PREFILL_GUARD_MS: f64 = 0.0;
    /// What the widest token-batched tail adds to a step (512 rows on an L4: 17 ms), rounded up.
    const RIDE_GUARD_MS: f64 = 25.0;
    const PEAK_RUNWAY_GUARD_MS: f64 = 140.0;
    const PEAK_DEFICIT_HORIZON: f64 = 6.0;

    pub fn new(
        chunk_ms: f64,
        realtime: bool,
        step_rungs: Vec<usize>,
        pf_rungs: Vec<usize>,
    ) -> Self {
        let ns = step_rungs.len();
        let np = pf_rungs.len();
        Self {
            chunk_ms,
            realtime,
            step_rungs,
            step_ema_ms: vec![None; ns],
            step_samples: vec![0; ns],
            pf_rungs,
            pf_ema_ms: vec![None; np],
            single_pf_ema_ms: None,
            defer_steps: 0,
        }
    }

    pub fn record_step(&mut self, b_cap: usize, ms: f64) {
        if let Some(i) = self.step_rungs.iter().position(|&c| c == b_cap) {
            self.step_ema_ms[i] = Some(match self.step_ema_ms[i] {
                Some(prev) => (1.0 - Self::EMA_ALPHA) * prev + Self::EMA_ALPHA * ms,
                None => ms,
            });
            self.step_samples[i] = self.step_samples[i].saturating_add(1);
        }
    }

    pub fn record_packed_prefill(&mut self, t_cap: usize, ms: f64) {
        if let Some(i) = self.pf_rungs.iter().position(|&c| c == t_cap) {
            self.pf_ema_ms[i] = Some(match self.pf_ema_ms[i] {
                Some(prev) => (1.0 - Self::EMA_ALPHA) * prev + Self::EMA_ALPHA * ms,
                None => ms,
            });
        }
    }

    pub fn record_single_prefill(&mut self, ms: f64) {
        self.single_pf_ema_ms = Some(match self.single_pf_ema_ms {
            Some(prev) => (1.0 - Self::EMA_ALPHA) * prev + Self::EMA_ALPHA * ms,
            None => ms,
        });
    }

    fn rung_index(&self, batch: usize) -> Option<usize> {
        self.step_rungs.iter().position(|&c| c >= batch)
    }

    fn predict_step_ms(&self, batch: usize) -> Option<f64> {
        let idx = self.rung_index(batch)?;
        if let Some(ms) = self.step_ema_ms[idx] {
            if self.step_samples[idx] >= Self::MIN_RUNG_SAMPLES {
                return Some(ms);
            }
        }
        // Extrapolate conservatively from the two widest measured rungs below `idx`, or return
        // `None` if not enough rungs are measured yet so the engine explores smoothly upward.
        let mut measured: Vec<(f64, f64)> = self
            .step_rungs
            .iter()
            .zip(self.step_ema_ms.iter())
            .zip(self.step_samples.iter())
            .filter_map(|((&cap, &ema), &n)| {
                (n >= Self::MIN_RUNG_SAMPLES)
                    .then(|| ema.map(|m| (cap as f64, m)))
                    .flatten()
            })
            .collect();
        if measured.len() < 2 {
            return measured.last().map(|&(_, m)| m);
        }
        let (x2, y2) = measured.pop().unwrap();
        let (x1, y1) = measured.pop().unwrap();
        let slope = if x2 > x1 {
            ((y2 - y1) / (x2 - x1)).max(0.0)
        } else {
            0.0
        };
        let cap = self.step_rungs[idx] as f64;
        Some((y2 + slope * (cap - x2)).max(y2))
    }

    fn est_packed_pf_ms(&self, t_cap: usize) -> f64 {
        if let Some(i) = self.pf_rungs.iter().position(|&c| c == t_cap) {
            if let Some(ms) = self.pf_ema_ms[i] {
                return ms;
            }
        }
        // Calibrated BF16 Ada prior (12 ms fixed + 0.08 ms/token: t64=17ms, t256=32ms, t512=53ms, t1024=94ms).
        12.0 + (t_cap as f64) * 0.08
    }

    fn est_single_pf_ms(&self, tokens: usize) -> f64 {
        self.single_pf_ema_ms
            .unwrap_or_else(|| (tokens.max(32) as f64 * 0.25).min(60.0))
    }

    /// The longest step that still banks playback.
    fn realtime_ms(&self) -> f64 {
        self.chunk_ms * 0.95
    }

    /// The largest batch whose measured step keeps real time (or spends banked runway well).
    fn target_batch(
        &self,
        active_len: usize,
        min_runway_ms: Option<f64>,
        max_step_batch: usize,
    ) -> usize {
        // Compute target batch ceiling from measured step latency vs real-time budget.
        // Require a small positive runway margin (5% of chunk_ms = 8 ms for 160 ms patches) so
        // real-time rungs actively bank playback buffer rather than drifting into stalls under TDP.
        let rt_ceil_ms = self.realtime_ms();
        let widest_measured_idx = self
            .step_samples
            .iter()
            .rposition(|&n| n >= Self::MIN_RUNG_SAMPLES);
        let mut best = self
            .rung_index(active_len)
            .map(|i| self.step_rungs[i])
            .unwrap_or(active_len)
            .min(max_step_batch);
        for (idx, &cap) in self.step_rungs.iter().enumerate() {
            if cap > max_step_batch {
                break;
            }
            if cap <= best {
                continue;
            }
            // Allow stepping at most one rung past the widest measured rung for smooth exploration.
            let is_next_explore = widest_measured_idx.is_none_or(|w| idx <= w + 1);
            let best_tput = self
                .predict_step_ms(best)
                .filter(|&m| m > 0.0)
                .map(|m| best as f64 / m);
            let worth_deficit = |ms: f64| -> bool {
                let deficit = ms - self.chunk_ms;
                let runway_ok = min_runway_ms.is_some_and(|r| {
                    r >= Self::PEAK_RUNWAY_GUARD_MS + deficit * Self::PEAK_DEFICIT_HORIZON
                });
                // Only spend banked playback runway on a deficit rung if it materially beats
                // the real-time rung's aggregate throughput (avoids wave-quantization dips).
                let tput_ok = best_tput.is_none_or(|bt| (cap as f64 / ms) >= bt * 1.05);
                runway_ok && tput_ok
            };
            match self.step_ema_ms[idx].filter(|_| self.step_samples[idx] >= Self::MIN_RUNG_SAMPLES)
            {
                Some(ms) if ms <= rt_ceil_ms => best = cap,
                Some(ms) => {
                    if worth_deficit(ms) {
                        best = cap;
                    }
                }
                None if is_next_explore => {
                    let pred = self.predict_step_ms(cap).unwrap_or(0.0);
                    if pred <= rt_ceil_ms {
                        best = cap;
                    } else if worth_deficit(pred) {
                        best = cap;
                    } else {
                        break;
                    }
                }
                None => break,
            }
        }
        best
    }

    /// `(requests, rows)` that may join the live streams' own step tail. Their text adds little to
    /// a pass that runs anyway, so only the batch ceiling and, when a stream's playback is about
    /// to catch up, the narrowest tail limit it: never the budget of a prefill pass.
    pub fn plan_ride(
        &self,
        active_len: usize,
        min_runway_ms: Option<f64>,
        max_step_batch: usize,
        free_slots: usize,
    ) -> (usize, usize) {
        let target = if self.realtime {
            self.target_batch(active_len, min_runway_ms, max_step_batch)
        } else {
            max_step_batch
        };
        let room = target.saturating_sub(active_len).min(free_slots);
        let next = self
            .predict_step_ms(active_len + room)
            .unwrap_or(self.chunk_ms * 0.5);
        let tight =
            self.realtime && min_runway_ms.is_some_and(|ms| ms < next + Self::RIDE_GUARD_MS);
        (room, if tight { 128 } else { usize::MAX })
    }

    /// Decide `(max_admit_reqs, max_packed_toks)` for this tick before the next decode step.
    /// Returns `(0, 0)` when active streams need a decode step first to protect playback runway.
    pub fn plan_admission(
        &mut self,
        active_len: usize,
        min_runway_ms: Option<f64>,
        max_step_batch: usize,
        free_slots: usize,
        head_tokens: usize,
        has_packed: bool,
    ) -> (usize, usize) {
        if free_slots == 0 || active_len >= max_step_batch {
            self.defer_steps = 0;
            return (0, 0);
        }
        let max_pk_cap = self.pf_rungs.last().copied().unwrap_or(512);
        // Cold start / completely idle: admit immediately with zero extra latency.
        // Cap first burst wave to 512 tokens so wave 1 gets its first audio chunk promptly.
        if active_len == 0 {
            self.defer_steps = 0;
            let init_tok_cap = self
                .pf_rungs
                .iter()
                .copied()
                .filter(|&c| c <= 512)
                .last()
                .unwrap_or(max_pk_cap);
            return (free_slots.min(max_step_batch), init_tok_cap);
        }

        // Non-realtime (max-throughput) mode: fill up to `max_step_batch` without playback-runway
        // deferral, using the largest packed prefill rung to amortize prefill overhead.
        if !self.realtime {
            self.defer_steps = 0;
            let room = max_step_batch.saturating_sub(active_len).min(free_slots);
            return (room, max_pk_cap);
        }

        let target_b = self.target_batch(active_len, min_runway_ms, max_step_batch);
        let room = target_b.saturating_sub(active_len).min(free_slots);
        if room == 0 {
            self.defer_steps = 0;
            return (0, 0);
        }

        // If no active stream has emitted audio yet, admit one wave up to 512 tokens.
        let Some(runway_ms) = min_runway_ms else {
            self.defer_steps = 0;
            let cap = self
                .pf_rungs
                .iter()
                .copied()
                .filter(|&c| c <= 512)
                .last()
                .unwrap_or(max_pk_cap);
            return (room, cap);
        };

        // The step that follows this wave, not the widest one allowed.
        let next_step_ms = self
            .predict_step_ms(active_len + room)
            .unwrap_or(self.chunk_ms * 0.5);
        let pf_budget_ms = runway_ms - next_step_ms - Self::PREFILL_GUARD_MS;

        if has_packed {
            if let Some(cap) = self
                .pf_rungs
                .iter()
                .copied()
                .filter(|&c| c >= head_tokens && self.est_packed_pf_ms(c) <= pf_budget_ms)
                .last()
            {
                self.defer_steps = 0;
                return (room, cap);
            }
        } else if self.est_single_pf_ms(head_tokens) <= pf_budget_ms {
            self.defer_steps = 0;
            return (1, head_tokens);
        }

        // Playing streams have tight runway right now: run a decode step first to bank more
        // audio, unless admission has already deferred 2 steps while still within real-time.
        self.defer_steps = self.defer_steps.saturating_add(1);
        if self.defer_steps >= 2 && next_step_ms <= self.realtime_ms() {
            self.defer_steps = 0;
            let fallback_cap = self
                .pf_rungs
                .iter()
                .copied()
                .filter(|&c| c <= 512)
                .last()
                .unwrap_or(max_pk_cap)
                .max(head_tokens);
            return (room, fallback_cap);
        }
        (0, 0)
    }
}

/// Whether an engine that has just admitted a wave takes another before its first step. A burst
/// reaches an idle engine one request ahead of the rest; stepping for that one alone starts all the
/// others a whole cycle later. While no stream plays, waiting is right when more requests gain a
/// cycle than the admitted ones lose a prefill.
pub(crate) fn gathers_burst(
    active: usize,
    playing: bool,
    waiting: usize,
    max_batch: usize,
) -> bool {
    !playing && active < max_batch && waiting > active
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_burst_starts_together_and_never_holds_a_playing_stream() {
        assert!(gathers_burst(1, false, 15, 64));
        // As many already admitted as waiting: they start now.
        assert!(!gathers_burst(1, false, 1, 64));
        assert!(!gathers_burst(8, false, 7, 64));
        assert!(!gathers_burst(1, true, 15, 64));
        assert!(!gathers_burst(64, false, 100, 64));
        assert!(!gathers_burst(1, false, 0, 64));
    }

    #[test]
    fn a_ride_is_limited_by_the_batch_ceiling_not_by_a_prefill_budget() {
        let mut p = StepPacer::new(160.0, true, vec![8, 16, 32, 48], vec![64, 128, 256, 512]);
        for (batch, ms) in [(8, 45.0), (16, 61.0), (32, 104.0), (48, 170.0)] {
            p.record_step(batch, ms);
            p.record_step(batch, ms);
        }
        // 48 streams would miss real time without banked audio.
        assert_eq!(p.plan_ride(16, Some(135.0), 48, 100), (16, usize::MAX));
        // A stream about to run dry: a separate prefill waits, the narrowest tail still takes text.
        assert_eq!(p.plan_ride(16, Some(110.0), 48, 100), (16, 128));
        assert_eq!(p.plan_admission(16, Some(110.0), 48, 100, 90, true), (0, 0));
        // The step to come is the one these three join (16 wide), not the widest allowed.
        assert_eq!(p.plan_ride(8, Some(110.0), 48, 3), (3, usize::MAX));
        assert_eq!(p.plan_admission(1, Some(155.0), 48, 9, 90, true), (9, 512));
    }

    #[test]
    fn step_pacer_protects_runway_and_absorbs_burst_peaks() {
        let rungs = vec![1, 2, 4, 8, 16, 24, 32, 40, 48, 64];
        let pf = vec![64, 128, 256, 512, 1024];
        let mut p = StepPacer::new(160.0, true, rungs, pf);

        // Cold idle admits immediately without delay.
        assert_eq!(p.plan_admission(0, None, 64, 512, 80, true), (64, 512));

        // Calibrate measured rungs up to b=64 (where b=40 is <160ms, b=48 is a wave dip, b=64 is 200ms).
        for &(b, ms) in &[
            (16, 88.0),
            (32, 127.0),
            (40, 146.0),
            (48, 180.0),
            (64, 200.0),
        ] {
            p.record_step(b, ms);
            p.record_step(b, ms);
        }
        p.record_packed_prefill(256, 28.0);
        p.record_packed_prefill(512, 52.0);
        p.record_packed_prefill(1024, 96.0);

        // At active=32 with tight runway (160 ms), t512 (52 ms) + b40 (146 ms) = 198 > 160 -> defer!
        assert_eq!(p.plan_admission(32, Some(160.0), 64, 480, 80, true), (0, 0));

        // Once active=32 banks 185 ms runway, b40 (146 ms <= 152 ms) fits t256 (185-146=39ms >= 28ms).
        assert_eq!(
            p.plan_admission(32, Some(185.0), 64, 480, 80, true),
            (8, 256)
        );

        // At active=40 with 260 ms runway, b=48 is skipped (48/180 < 40/146) and b=64 needs 380 ms -> hold!
        assert_eq!(p.plan_admission(40, Some(260.0), 64, 472, 80, true), (0, 0));

        // With 400 ms banked runway (>= 140 + 6*40 = 380) and +17% higher throughput at b=64, absorb peak burst!
        let (admit, tok_cap) = p.plan_admission(40, Some(400.0), 64, 472, 80, true);
        assert_eq!(admit, 24);
        assert!(tok_cap >= 1024, "tok_cap={tok_cap}");

        // Non-realtime mode fills up to max_step_batch immediately without runway deferral.
        let mut p_tput = StepPacer::new(
            160.0,
            false,
            vec![1, 16, 32, 40, 64],
            vec![64, 256, 512, 1024],
        );
        assert_eq!(
            p_tput.plan_admission(32, Some(50.0), 64, 480, 80, true),
            (32, 1024)
        );
    }
}
