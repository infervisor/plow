//! Admission against playback: which waiting streams join a stepped speech model's batch, and when.
//!
//! A language model's schedule protects the gap between tokens. A speech stream has a buffer
//! instead: every step yields one chunk of audio, and what was sent beyond what has played (its
//! runway) is how long the stream can wait. The pacer spends that runway on prefills and on wider
//! steps, from the measured time of each step and prefill rung.

use std::num::NonZeroUsize;

use super::admission::Ewma;
use super::rungs::{DecodeRungs, MeasuredRungs, RungDecision, RungPolicy, RungReason};

/// What [`StepPacer`] decides on.
#[derive(Clone, Copy, Debug)]
pub struct PlaybackLoad {
    /// Streams in the batch.
    pub active: usize,
    /// The least audio any of them has sent beyond what has played; `None` while none plays.
    pub runway_ms: Option<f64>,
}

/// Real-time admission for the continuous batching of a stepped speech model, from the measured
/// time of every step rung, so it adapts to any GPU:
/// - Climbs the step ladder while a step keeps real time.
/// - Takes at most one packed prefill a step, sized to the runway of the streams that play.
/// - Goes past the real-time rung for a burst while playing streams have audio banked, and comes
///   back down as streams end.
pub struct StepPacer {
    chunk_ms: f64,
    realtime: bool,
    steps: MeasuredRungs,
    pf_rungs: Vec<usize>,
    pf_ms: Vec<Ewma>,
    single_pf_ms: Ewma,
    defer_steps: u32,
}

/// The average, once it has a sample.
fn measured(ms: &Ewma) -> Option<f64> {
    (ms.get() > 0.0).then(|| ms.get())
}

impl RungPolicy for StepPacer {
    type Load = PlaybackLoad;

    fn rungs(&self) -> &MeasuredRungs {
        &self.steps
    }

    fn rungs_mut(&mut self) -> &mut MeasuredRungs {
        &mut self.steps
    }

    /// The widest rung whose measured step keeps real time, or spends banked audio well.
    fn decide(&mut self, load: PlaybackLoad) -> RungDecision {
        let steps = &self.steps;
        let actual = steps.covering(load.active);
        let decision = |admission, reason| RungDecision {
            actual,
            admission,
            reason,
        };
        // While nothing plays, nothing can fall behind.
        if !self.realtime || load.active == 0 {
            return decision(steps.len() - 1, RungReason::Backlog);
        }
        let known = |rung: usize| steps.samples(rung) >= Self::MIN_RUNG_SAMPLES;
        let explored = (0..steps.len()).rev().find(|&i| known(i));
        // A rung past real time spends the streams' runway, so it must also decode more a second
        // (a step's cost rises in waves: a wider rung can be the slower one).
        let worth_deficit = |best: usize, rung: usize, ms: f64| {
            let deficit = ms - self.chunk_ms;
            let banked = load.runway_ms.is_some_and(|r| {
                r >= Self::PEAK_RUNWAY_GUARD_MS + deficit * Self::PEAK_DEFICIT_HORIZON
            });
            let rate = |rung: usize, ms: f64| steps.width(rung) as f64 / ms;
            banked
                && steps
                    .step_ms(best)
                    .is_none_or(|b| rate(rung, ms) >= rate(best, b) * 1.05)
        };
        let (mut best, mut reason) = (actual, RungReason::Occupied);
        for rung in actual + 1..steps.len() {
            // At most one rung past the widest measured one.
            if !known(rung) && explored.is_some_and(|w| rung > w + 1) {
                break;
            }
            let ms = steps.step_ms(rung).unwrap_or(0.0);
            if ms <= self.realtime_ms() {
                (best, reason) = (rung, RungReason::Throughput);
            } else if worth_deficit(best, rung, ms) {
                (best, reason) = (rung, RungReason::Playback);
            } else if !known(rung) {
                break;
            }
        }
        decision(best, reason)
    }
}

impl StepPacer {
    const EMA_ALPHA: f64 = 0.25;
    /// The first run of a rung may also upload its launch graph.
    pub const MIN_RUNG_SAMPLES: u64 = 2;
    const PREFILL_GUARD_MS: f64 = 0.0;
    /// What the widest token-batched tail adds to a step (512 rows on an L4: 17 ms), rounded up.
    const RIDE_GUARD_MS: f64 = 25.0;
    const MIN_ASIDE_MS: f64 = 5.0;
    /// A new stream's first audio waits for the work too.
    const MAX_ASIDE_MS: f64 = 40.0;
    const PEAK_RUNWAY_GUARD_MS: f64 = 140.0;
    const PEAK_DEFICIT_HORIZON: f64 = 6.0;

    pub fn new(chunk_ms: f64, realtime: bool, steps: DecodeRungs, pf_rungs: Vec<usize>) -> Self {
        Self {
            chunk_ms,
            realtime,
            steps: MeasuredRungs::new(steps),
            pf_ms: vec![Ewma::new(Self::EMA_ALPHA); pf_rungs.len()],
            pf_rungs,
            single_pf_ms: Ewma::new(Self::EMA_ALPHA),
            defer_steps: 0,
        }
    }

    /// A step of the rung `width` streams wide took `ms`.
    pub fn record_step(&mut self, width: usize, ms: f64) {
        let rung = self.steps.covering(width);
        if self.steps.width(rung) == width {
            self.steps.observe(rung, ms, NonZeroUsize::MIN);
        }
    }

    pub fn record_packed_prefill(&mut self, t_cap: usize, ms: f64) {
        if let Some(i) = self.pf_rungs.iter().position(|&c| c == t_cap) {
            self.pf_ms[i].update(ms);
        }
    }

    pub fn record_single_prefill(&mut self, ms: f64) {
        self.single_pf_ms.update(ms);
    }

    /// The step `batch` streams take.
    fn predict_step_ms(&self, batch: usize) -> Option<f64> {
        self.steps.step_ms(self.steps.covering(batch))
    }

    fn est_packed_pf_ms(&self, t_cap: usize) -> f64 {
        let rung = self.pf_rungs.iter().position(|&c| c == t_cap);
        // Calibrated BF16 Ada prior (12 ms fixed + 0.08 ms/token: t64=17ms, t256=32ms, t512=53ms, t1024=94ms).
        rung.and_then(|i| measured(&self.pf_ms[i]))
            .unwrap_or(12.0 + (t_cap as f64) * 0.08)
    }

    fn est_single_pf_ms(&self, tokens: usize) -> f64 {
        measured(&self.single_pf_ms).unwrap_or_else(|| (tokens.max(32) as f64 * 0.25).min(60.0))
    }

    /// The longest step that still banks playback: 5 % short of a chunk, so real-time rungs bank
    /// audio instead of drifting into stalls under the power cap.
    fn realtime_ms(&self) -> f64 {
        self.chunk_ms * 0.95
    }

    /// How long work no playing stream waits for may hold the GPU before the next step of `batch`
    /// streams: what their runway leaves of it, and never less than [`Self::MIN_ASIDE_MS`], so the
    /// work ends whatever the load.
    pub fn aside_ms(&self, batch: usize, runway_ms: Option<f64>) -> f64 {
        let Some(runway_ms) = runway_ms else {
            return Self::MAX_ASIDE_MS;
        };
        let step_ms = self.predict_step_ms(batch).unwrap_or(self.chunk_ms);
        (runway_ms - step_ms - Self::RIDE_GUARD_MS).clamp(Self::MIN_ASIDE_MS, Self::MAX_ASIDE_MS)
    }

    /// `(requests, rows)` that may join the live streams' own step tail. Their text adds little to
    /// a pass that runs anyway, so only the batch `ceiling` ([`RungPolicy::decide`]) and, when a
    /// stream's playback is about to catch up, the narrowest tail limit it: never the budget of a
    /// prefill pass.
    pub fn plan_ride(
        &self,
        active_len: usize,
        min_runway_ms: Option<f64>,
        ceiling: usize,
        free_slots: usize,
    ) -> (usize, usize) {
        let room = ceiling.saturating_sub(active_len).min(free_slots);
        let next = self
            .predict_step_ms(active_len + room)
            .unwrap_or(self.chunk_ms * 0.5);
        let tight =
            self.realtime && min_runway_ms.is_some_and(|ms| ms < next + Self::RIDE_GUARD_MS);
        (room, if tight { 128 } else { usize::MAX })
    }

    /// Decide `(max_admit_reqs, max_packed_toks)` for this tick before the next decode step, up to
    /// the batch `ceiling` of [`RungPolicy::decide`].
    /// Returns `(0, 0)` when active streams need a decode step first to protect playback runway.
    pub fn plan_admission(
        &mut self,
        active_len: usize,
        min_runway_ms: Option<f64>,
        ceiling: usize,
        free_slots: usize,
        head_tokens: usize,
        has_packed: bool,
    ) -> (usize, usize) {
        if free_slots == 0 || active_len >= ceiling {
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
            return (free_slots.min(ceiling), init_tok_cap);
        }

        // Non-realtime (max-throughput) mode: fill up to the ceiling without playback-runway
        // deferral, using the largest packed prefill rung to amortize prefill overhead.
        let room = ceiling.saturating_sub(active_len).min(free_slots);
        if !self.realtime {
            self.defer_steps = 0;
            return (room, max_pk_cap);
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

    fn pacer(realtime: bool, steps: &[u32], pf: &[usize]) -> StepPacer {
        let widest = *steps.last().unwrap() as usize;
        let steps = DecodeRungs::new(steps, widest).unwrap();
        StepPacer::new(160.0, realtime, steps, pf.to_vec())
    }

    fn ceiling(p: &mut StepPacer, active: usize, runway_ms: Option<f64>) -> usize {
        let rung = p.decide(PlaybackLoad { active, runway_ms }).admission;
        p.rungs().width(rung)
    }

    fn ride(p: &mut StepPacer, active: usize, runway: Option<f64>, free: usize) -> (usize, usize) {
        let ceiling = ceiling(p, active, runway);
        p.plan_ride(active, runway, ceiling, free)
    }

    fn admission(
        p: &mut StepPacer,
        active: usize,
        runway: Option<f64>,
        free: usize,
        head: usize,
    ) -> (usize, usize) {
        let ceiling = ceiling(p, active, runway);
        p.plan_admission(active, runway, ceiling, free, head, true)
    }

    #[test]
    fn work_aside_takes_what_the_runway_leaves() {
        let mut p = pacer(true, &[8, 16], &[]);
        for (batch, ms) in [(8, 45.0), (16, 60.0)] {
            p.record_step(batch, ms);
        }
        assert_eq!(p.aside_ms(8, Some(90.0)), 20.0);
        assert_eq!(p.aside_ms(16, Some(90.0)), 5.0);
        // It neither starves nor holds a stream that has yet to start.
        assert_eq!(p.aside_ms(8, Some(-30.0)), 5.0);
        assert_eq!(p.aside_ms(8, Some(2_000.0)), 40.0);
        assert_eq!(p.aside_ms(8, None), 40.0);
    }

    #[test]
    fn an_unmeasured_rung_is_priced_by_the_measured_one_below_it() {
        let mut p = pacer(true, &[8, 16, 24, 32, 64], &[]);
        for (batch, ms) in [(8, 45.0), (16, 60.0), (64, 400.0)] {
            p.record_step(batch, ms);
            p.record_step(batch, ms);
        }
        // 24 and 32 by the 16-stream step (90 and 120 ms), not by the 64-stream one.
        assert_eq!(ceiling(&mut p, 9, Some(100.0)), 32);
    }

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
        let mut p = pacer(true, &[8, 16, 32, 48], &[64, 128, 256, 512]);
        for (batch, ms) in [(8, 45.0), (16, 61.0), (32, 104.0), (48, 170.0)] {
            p.record_step(batch, ms);
            p.record_step(batch, ms);
        }
        // 48 streams would miss real time without banked audio.
        assert_eq!(ride(&mut p, 16, Some(135.0), 100), (16, usize::MAX));
        // A stream about to run dry: a separate prefill waits, the narrowest tail still takes text.
        assert_eq!(ride(&mut p, 16, Some(110.0), 100), (16, 128));
        assert_eq!(admission(&mut p, 16, Some(110.0), 100, 90), (0, 0));
        // The step to come is the one these three join (16 wide), not the widest allowed.
        assert_eq!(ride(&mut p, 8, Some(110.0), 3), (3, usize::MAX));
        assert_eq!(admission(&mut p, 1, Some(155.0), 9, 90), (9, 512));
    }

    #[test]
    fn step_pacer_protects_runway_and_absorbs_burst_peaks() {
        let rungs = [1, 2, 4, 8, 16, 24, 32, 40, 48, 64];
        let pf = [64, 128, 256, 512, 1024];
        let mut p = pacer(true, &rungs, &pf);

        // Cold idle admits immediately without delay.
        assert_eq!(admission(&mut p, 0, None, 512, 80), (64, 512));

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
        assert_eq!(admission(&mut p, 32, Some(160.0), 480, 80), (0, 0));

        // Once active=32 banks 185 ms runway, b40 (146 ms <= 152 ms) fits t256 (185-146=39ms >= 28ms).
        assert_eq!(admission(&mut p, 32, Some(185.0), 480, 80), (8, 256));

        // At active=40 with 260 ms runway, b=48 is skipped (48/180 < 40/146) and b=64 needs 380 ms -> hold!
        assert_eq!(admission(&mut p, 40, Some(260.0), 472, 80), (0, 0));

        // With 400 ms banked runway (>= 140 + 6*40 = 380) and +17% higher throughput at b=64, absorb peak burst!
        let (admit, tok_cap) = admission(&mut p, 40, Some(400.0), 472, 80);
        assert_eq!(admit, 24);
        assert!(tok_cap >= 1024, "tok_cap={tok_cap}");

        // Non-realtime mode fills up to the widest rung immediately without runway deferral.
        let mut p_tput = pacer(false, &[1, 16, 32, 40, 64], &[64, 256, 512, 1024]);
        assert_eq!(admission(&mut p_tput, 32, Some(50.0), 480, 80), (32, 1024));
    }
}
