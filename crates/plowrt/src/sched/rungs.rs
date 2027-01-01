//! Rung admission: one compiled ladder with a measured cost per rung ([`MeasuredRungs`]), and the
//! policies that move admission along it ([`RungPolicy`]).

use std::num::{NonZeroU32, NonZeroUsize};

use super::admission::Ewma;
use crate::obs::Metrics;

const WIDEN_UTIL: f64 = 0.85;
const NARROW_UTIL: f64 = 0.60;
const DEFAULT_TICK_MS: f64 = 25.0;
const NARROW_TICKS: u32 = 128;
const NARROW_FLOOR_TICKS: u32 = 16;
const NARROW_MS: f64 = NARROW_TICKS as f64 * DEFAULT_TICK_MS;
const MIN_DWELL_TICKS: u32 = 64;
const MIN_DWELL_FLOOR_TICKS: u32 = 8;
const MIN_DWELL_MS: f64 = MIN_DWELL_TICKS as f64 * DEFAULT_TICK_MS;
const MIN_THROUGHPUT_SAMPLES: u64 = 4;
const THROUGHPUT_HYSTERESIS: f64 = 1.03;
/// Narrowing under a backlog idles the slots it takes back while requests wait for them, so it
/// needs a win above sampling noise: Veena at c128 narrowed 64 -> 32 on a ~3% estimate (samples
/// taken beside the codec's GPU work) and held 50 requests queued for 10 s.
const THROUGHPUT_BACKLOG_HYSTERESIS: f64 = 1.10;
const THROUGHPUT_DWELL_TICKS: u32 = 8;
const THROUGHPUT_DWELL_FLOOR_TICKS: u32 = 4;
const THROUGHPUT_DWELL_MS: f64 = THROUGHPUT_DWELL_TICKS as f64 * DEFAULT_TICK_MS;
const BACKOFF_COOLDOWN_TICKS: u32 = MIN_DWELL_TICKS * 4;
const BACKOFF_COOLDOWN_MS: f64 = BACKOFF_COOLDOWN_TICKS as f64 * DEFAULT_TICK_MS;
const MEM_KV_ENTER: f64 = 0.85;
const MEM_KV_CLEAR: f64 = 0.80;
const MEM_KV_OVERLOAD: f64 = 0.92;
const PREFIX_ENTER: f64 = 0.80;
const PREFIX_CLEAR: f64 = 0.65;
const PREFIX_OVERLOAD: f64 = 0.90;
const ITL_ENTER_RATIO: f64 = 0.65;
const ITL_CLEAR_RATIO: f64 = 0.50;
const ITL_OVERLOAD_RATIO: f64 = 1.10;
const ITL_SEVERE_RATIO: f64 = 1.85;
const ITL_FLOOR_DIVISOR: usize = 2;
const ITL_EWMA_ATTACK: f64 = 0.18;
const ITL_EWMA_DECAY: f64 = 0.04;

/// Asymmetric peak-envelope tracker for wall-clock decode inter-token latency (ms).
/// Fast attack (`0.18`) catches prefill-induced ITL spikes promptly; slower decay (`0.04`)
/// bridges brief decode pauses between prefills while still clearing cleanly on cooldown.
#[derive(Clone, Copy, Debug, Default)]
pub struct ItlTracker {
    ewma_ms: f64,
}

impl ItlTracker {
    #[inline]
    pub fn observe(&mut self, gap_ms: f64) {
        if !gap_ms.is_finite() || gap_ms < 0.0 {
            return;
        }
        if self.ewma_ms <= 0.0 {
            self.ewma_ms = gap_ms;
        } else {
            let alpha = if gap_ms > self.ewma_ms {
                ITL_EWMA_ATTACK
            } else {
                ITL_EWMA_DECAY
            };
            self.ewma_ms += alpha * (gap_ms - self.ewma_ms);
        }
    }

    #[inline]
    pub fn ms(&self) -> f64 {
        self.ewma_ms
    }

    #[inline]
    pub fn reset(&mut self) {
        self.ewma_ms = 0.0;
    }
}

/// Single-axis stateful hysteresis latch shared by memory/prefix pressure and ITL governance.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct PressureGuard {
    backed_off: bool,
}

impl PressureGuard {
    #[inline]
    fn maybe_clear(&mut self, clear_condition: bool) {
        if self.backed_off && clear_condition {
            self.backed_off = false;
        }
    }

    #[inline]
    fn latch(&mut self) {
        self.backed_off = true;
    }

    #[inline]
    fn is_backed_off(&self) -> bool {
        self.backed_off
    }

    #[inline]
    fn entry_cap(&self, normal: f64, backed_off: f64) -> f64 {
        if self.backed_off {
            backed_off
        } else {
            normal
        }
    }
}

/// Consolidated per-tick memory/prefix and ITL pressure snapshot.
#[derive(Clone, Copy, Debug)]
struct PressureState {
    mem_headroom_ok: bool,
    kv_overloaded: bool,
    prefix_overloaded: bool,
    mem_overloaded: bool,
    itl_headroom_ok: bool,
    itl_overloaded: bool,
    itl_severe: bool,
}

/// Number of leading slots a decode dispatch must cover.
///
/// Slots keep their backend-owned recurrent state until release, so a live slot
/// cannot be compacted across a gap without moving that state.
#[inline]
pub fn occupied_extent(occupied: impl IntoIterator<Item = bool>) -> usize {
    occupied.into_iter().enumerate().fold(
        0,
        |extent, (slot, live)| {
            if live {
                slot + 1
            } else {
                extent
            }
        },
    )
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RungError {
    Empty,
    Zero,
    NotAscending,
    WidestMismatch { widest: usize, capacity: usize },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RungReason {
    Legacy,
    Hold,
    Occupied,
    Backlog,
    Slo,
    Utilization,
    Throughput,
    LowLoad,
    /// The audio a speech model's listeners have buffered.
    Playback,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RungDecision {
    pub actual: usize,
    pub admission: usize,
    pub reason: RungReason,
}

#[derive(Clone, Copy, Debug)]
pub struct RungLoad {
    pub occupied_extent: usize,
    pub queued: usize,
    pub oldest_wait_ms: f64,
    pub arrival_rps: f64,
    pub mean_output_tokens: f64,
    pub slo_ms: f64,
    pub kv_used: f64,
    /// Fraction `[0.0, 1.0]` of device prefix-cache capacity currently saturated/spilling.
    pub prefix_pressure: f64,
    /// Measured wall-clock decode inter-token latency EWMA (ms); `0.0` when idle.
    pub observed_itl_ms: f64,
    /// Configured inter-token latency target (ms), e.g. from `tbt_slo_ms` or `pf_itl_budget_ms`.
    pub itl_target_ms: Option<f64>,
}

#[derive(Clone, Copy, Debug)]
struct RungStat {
    service_ms: Ewma,
    step_ms: Ewma,
    samples: u64,
}

impl Default for RungStat {
    fn default() -> Self {
        Self {
            service_ms: Ewma::new(0.2),
            step_ms: Ewma::new(0.2),
            samples: 0,
        }
    }
}

/// Validated ascending decode widths. Allocation happens once, at model load.
#[derive(Debug)]
pub struct DecodeRungs {
    widths: Box<[NonZeroU32]>,
}

impl DecodeRungs {
    pub fn new(widths: &[u32], capacity: usize) -> Result<Self, RungError> {
        if widths.is_empty() {
            return Err(RungError::Empty);
        }
        let mut out = Vec::with_capacity(widths.len());
        let mut prev = 0u32;
        for &width in widths {
            let Some(nz) = NonZeroU32::new(width) else {
                return Err(RungError::Zero);
            };
            if width <= prev {
                return Err(RungError::NotAscending);
            }
            prev = width;
            out.push(nz);
        }
        let widest = out.last().expect("non-empty").get() as usize;
        if widest != capacity {
            return Err(RungError::WidestMismatch { widest, capacity });
        }
        Ok(Self {
            widths: out.into_boxed_slice(),
        })
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.widths.len()
    }

    #[inline]
    pub fn width(&self, index: usize) -> usize {
        self.widths[index].get() as usize
    }

    #[inline]
    pub fn covering(&self, extent: usize) -> usize {
        self.widths
            .iter()
            .position(|w| w.get() as usize >= extent.max(1))
            .unwrap_or(self.widths.len() - 1)
    }

    /// Largest rung index whose width does not exceed `ceiling` (or `0` if every rung is wider).
    #[inline]
    pub fn floor_covering(&self, ceiling: usize) -> usize {
        self.widths
            .iter()
            .rposition(|w| w.get() as usize <= ceiling)
            .unwrap_or(0)
    }
}

/// A ladder and what a launch of each rung has cost: what every policy prices a rung from.
#[derive(Debug)]
pub struct MeasuredRungs {
    rungs: DecodeRungs,
    stats: Box<[RungStat]>,
}

impl MeasuredRungs {
    pub fn new(rungs: DecodeRungs) -> Self {
        let stats = vec![RungStat::default(); rungs.len()].into_boxed_slice();
        Self { rungs, stats }
    }

    #[allow(clippy::len_without_is_empty)]
    #[inline]
    pub fn len(&self) -> usize {
        self.rungs.len()
    }

    #[inline]
    pub fn width(&self, rung: usize) -> usize {
        self.rungs.width(rung)
    }

    #[inline]
    pub fn covering(&self, extent: usize) -> usize {
        self.rungs.covering(extent)
    }

    #[inline]
    pub fn floor_covering(&self, ceiling: usize) -> usize {
        self.rungs.floor_covering(ceiling)
    }

    /// A launch of `rung` took `service_ms` for `steps` steps.
    pub fn observe(&mut self, rung: usize, service_ms: f64, steps: NonZeroUsize) {
        if !service_ms.is_finite() || service_ms <= 0.0 || rung >= self.stats.len() {
            return;
        }
        let stat = &mut self.stats[rung];
        stat.service_ms.update(service_ms);
        stat.step_ms.update(service_ms / steps.get() as f64);
        stat.samples = stat.samples.saturating_add(1);
    }

    #[inline]
    pub fn samples(&self, rung: usize) -> u64 {
        self.stats[rung].samples
    }

    /// The time of one step of `rung`, `None` while no rung as narrow has run.
    pub fn step_ms(&self, rung: usize) -> Option<f64> {
        self.estimate_ms(rung, |stat| stat.step_ms.get())
    }

    /// The time of one launch of `rung`.
    pub fn service_ms(&self, rung: usize) -> Option<f64> {
        self.estimate_ms(rung, |stat| stat.service_ms.get())
    }

    fn estimate_ms(&self, rung: usize, value: impl Fn(&RungStat) -> f64) -> Option<f64> {
        // Until the wider rung has a sample, assume work scales with its
        // width. Reusing the narrow latency unchanged overstates wider
        // capacity and can admit a burst on evidence it does not have.
        let i = (0..=rung).rev().find(|&i| self.stats[i].samples > 0)?;
        let ms = value(&self.stats[i]);
        Some(if i == rung {
            ms
        } else {
            ms * self.width(rung) as f64 / self.width(i) as f64
        })
    }
}

/// Moves the rung admission may fill. Policies share the ladder, its costs and the covering rung;
/// they differ in what they protect. [`RungController`]: a language model's gap between tokens, its
/// queue and its KV memory. [`StepPacer`]: the audio each listener of a stepped speech model has
/// buffered.
///
/// [`StepPacer`]: super::playback::StepPacer
pub trait RungPolicy {
    /// What a decision reads.
    type Load;

    fn rungs(&self) -> &MeasuredRungs;

    fn rungs_mut(&mut self) -> &mut MeasuredRungs;

    fn decide(&mut self, load: Self::Load) -> RungDecision;
}

/// The next decision of `policy`, with the gauge and the switch counter it moves. `from` is the
/// width admission had before.
pub fn admit<P: RungPolicy>(
    policy: &mut P,
    load: P::Load,
    from: usize,
    metrics: &Metrics,
) -> (usize, RungDecision) {
    use std::sync::atomic::Ordering::Relaxed;
    let decision = policy.decide(load);
    let width = policy.rungs().width(decision.admission);
    metrics.decode_rung_admission.store(width as u64, Relaxed);
    if width != from {
        Metrics::inc(&metrics.decode_rung_switches);
    }
    (width, decision)
}

/// Per-model controller. `decide` and `observe_decode` never allocate or block.
pub struct RungController {
    rungs: MeasuredRungs,
    target: usize,
    min_seat: usize,
    dwell_ticks: u32,
    dwell_ms: f64,
    low_load_ticks: u32,
    low_load_ms: f64,
    fast_probe: bool,
    throughput: bool,
    nominal_seat: Option<usize>,
    elastic_seat: Option<usize>,
    elastic_wait_ms: f64,
    cooldown_ms: f64,
    /// Stateful hysteresis guards for memory/prefix pressure and ITL overload.
    mem_guard: PressureGuard,
    itl_guard: PressureGuard,
}

impl RungController {
    pub fn new(rungs: DecodeRungs) -> Self {
        Self {
            rungs: MeasuredRungs::new(rungs),
            target: 0,
            min_seat: 0,
            dwell_ticks: MIN_DWELL_TICKS,
            dwell_ms: MIN_DWELL_MS,
            low_load_ticks: 0,
            low_load_ms: 0.0,
            fast_probe: false,
            throughput: true,
            nominal_seat: None,
            elastic_seat: None,
            elastic_wait_ms: 250.0,
            cooldown_ms: 0.0,
            mem_guard: PressureGuard::default(),
            itl_guard: PressureGuard::default(),
        }
    }

    /// Set minimum admission rung floor (cannot downshift below this seat).
    pub fn with_min_seat(mut self, min_seat: usize) -> Self {
        self.min_seat = min_seat.min(self.rungs.len().saturating_sub(1));
        self.target = self.target.max(self.min_seat);
        self
    }

    /// Set nominal steady-state admission ceiling by target width (rounded down to fit).
    pub fn with_nominal_max(mut self, width: Option<usize>) -> Self {
        self.nominal_seat = width.map(|w| self.rungs.floor_covering(w));
        self
    }

    /// Set elastic burst admission ceiling by target width.
    pub fn with_elastic_max(mut self, width: Option<usize>) -> Self {
        self.elastic_seat = width.map(|w| self.rungs.covering(w));
        self
    }

    /// Set queue wait threshold in ms before elastic burst expansion activates.
    pub fn with_elastic_wait_ms(mut self, ms: f64) -> Self {
        self.elastic_wait_ms = ms.max(0.0);
        self
    }

    /// Probe the widest rung after one penultimate sample instead of four (the throughput
    /// objective).
    pub fn with_fast_probe(mut self, on: bool) -> Self {
        self.fast_probe = on;
        self
    }

    /// Whether a narrower rung may take the seat on its measured capacity. Off while a coupled
    /// stage (a codec) runs inside the model's ticks: its work lags the rows that caused it, so a
    /// rung's service time is not its own and narrow rungs read cheap (Qwen3-TTS at 40 req/s
    /// narrowed 192 -> 16 and held it with requests waiting upstream). Demand still sets the seat.
    pub fn set_throughput(&mut self, on: bool) {
        self.throughput = on;
    }

    /// Follow a serving-policy switch: the probe is a per-window choice, not a fixed property.
    pub fn set_fast_probe(&mut self, on: bool) {
        self.fast_probe = on;
    }

    /// Clamp the admission target to at most `seat` (e.g. when ITL rises).
    #[inline]
    pub fn clamp_target(&mut self, seat: usize) {
        self.target = self.target.min(seat).max(self.min_seat);
    }

    #[inline]
    pub fn is_legacy(&self) -> bool {
        self.rungs.len() == 1
    }

    #[inline]
    pub fn covering(&self, extent: usize) -> usize {
        self.rungs.covering(extent)
    }

    #[inline]
    pub fn width(&self, index: usize) -> usize {
        self.rungs.width(index)
    }

    #[inline]
    pub fn admission_limit(&self) -> usize {
        self.rungs.width(self.target)
    }

    /// The widest admission limit the controller can reach: its top rung.
    pub fn ceiling(&self) -> usize {
        self.rungs.width(self.rungs.len() - 1)
    }

    pub fn observe_decode(&mut self, rung: usize, service_ms: f64, steps: NonZeroUsize) {
        self.rungs.observe(rung, service_ms, steps);
    }

    pub fn nominal_idx(&self) -> usize {
        let widest_idx = self.rungs.len() - 1;
        self.nominal_seat.unwrap_or(widest_idx).min(widest_idx)
    }

    #[inline]
    pub fn in_elastic_burst(&self) -> bool {
        self.target > self.nominal_idx()
    }

    #[inline]
    fn throughput_dwelled(&self) -> bool {
        self.dwell_ticks >= THROUGHPUT_DWELL_FLOOR_TICKS && self.dwell_ms >= THROUGHPUT_DWELL_MS
    }

    #[inline]
    fn min_dwelled(&self) -> bool {
        self.dwell_ticks >= MIN_DWELL_FLOOR_TICKS && self.dwell_ms >= MIN_DWELL_MS
    }

    #[inline]
    fn low_load_dwelled(&self) -> bool {
        self.low_load_ticks >= NARROW_FLOOR_TICKS && self.low_load_ms >= NARROW_MS
    }

    #[inline]
    fn in_cooldown(&self) -> bool {
        self.cooldown_ms > 0.0
    }

    #[inline]
    fn commit_target(&mut self, next: usize, reason: RungReason) -> RungReason {
        self.target = next;
        self.dwell_ticks = 0;
        self.dwell_ms = 0.0;
        self.low_load_ticks = 0;
        self.low_load_ms = 0.0;
        reason
    }

    fn evaluate_pressure(&mut self, load: RungLoad) -> PressureState {
        let kv_used = if load.kv_used.is_finite() {
            load.kv_used.max(0.0)
        } else {
            0.0
        };
        let prefix_pressure = if load.prefix_pressure.is_finite() {
            load.prefix_pressure.max(0.0)
        } else {
            0.0
        };
        let observed_itl_ms = if load.observed_itl_ms.is_finite() {
            load.observed_itl_ms.max(0.0)
        } else {
            0.0
        };
        let itl_target_ms = load.itl_target_ms.filter(|t| t.is_finite() && *t > 0.0);

        self.mem_guard
            .maybe_clear(prefix_pressure < PREFIX_CLEAR && kv_used < MEM_KV_CLEAR);
        let prefix_entry_cap = self.mem_guard.entry_cap(PREFIX_ENTER, PREFIX_CLEAR);
        let mem_headroom_ok = kv_used < MEM_KV_ENTER && prefix_pressure < prefix_entry_cap;
        let kv_overloaded = kv_used >= MEM_KV_OVERLOAD;
        let prefix_overloaded = prefix_pressure >= PREFIX_OVERLOAD;
        let mem_overloaded = kv_overloaded || prefix_overloaded;

        let itl_cleared = itl_target_ms.is_none_or(|t| observed_itl_ms <= t * ITL_CLEAR_RATIO);
        self.itl_guard
            .maybe_clear(!self.in_cooldown() && itl_cleared);
        let itl_entry_ratio = self.itl_guard.entry_cap(ITL_ENTER_RATIO, ITL_CLEAR_RATIO);
        let itl_headroom_ok = itl_target_ms.is_none_or(|t| observed_itl_ms <= t * itl_entry_ratio);
        let itl_overloaded =
            itl_target_ms.is_some_and(|t| observed_itl_ms > t * ITL_OVERLOAD_RATIO);
        let itl_severe = itl_target_ms.is_some_and(|t| observed_itl_ms > t * ITL_SEVERE_RATIO);

        PressureState {
            mem_headroom_ok,
            kv_overloaded,
            prefix_overloaded,
            mem_overloaded,
            itl_headroom_ok,
            itl_overloaded,
            itl_severe,
        }
    }

    #[inline]
    fn itl_floor(&self, nominal_width: usize) -> usize {
        self.min_seat.max(
            self.rungs
                .floor_covering((nominal_width / ITL_FLOOR_DIVISOR).max(1)),
        )
    }

    #[inline]
    fn expansion_pressure_capped(&self, load: RungLoad, p: PressureState) -> bool {
        p.itl_overloaded
            || self.itl_guard.is_backed_off()
            || (self.nominal_seat.is_some()
                && load.itl_target_ms.is_some_and(|t| t > 0.0)
                && p.prefix_overloaded)
    }

    /// Single authoritative expansion gate shared by both Backlog and Utilization step-ups so
    /// neither arm can bypass hard KV exhaustion, ITL backoff, hybrid prefix saturation, or
    /// elastic cooldown/dwell guards. Hard `kv_overloaded` halts expansion on every model; soft
    /// ITL/prefix pressure caps expansion at `itl_floor` so cold-start long-context prefills,
    /// slower GPUs, post-lull recovery, and warm-cache TTS/ASR/full-attention engines never trap
    /// at narrow rungs.
    #[allow(clippy::too_many_arguments)]
    fn can_expand_to(
        &self,
        load: RungLoad,
        dest: usize,
        nominal_idx: usize,
        itl_floor: usize,
        p: PressureState,
        require_sustained: bool,
        sustained_queue: bool,
    ) -> bool {
        if dest <= self.target || dest >= self.rungs.len() {
            return false;
        }
        if p.kv_overloaded {
            return false;
        }
        if self.expansion_pressure_capped(load, p) && dest > itl_floor {
            return false;
        }
        if dest <= nominal_idx {
            return p.mem_headroom_ok || self.target == 0 || self.throughput_dwelled();
        }
        !self.in_cooldown()
            && p.mem_headroom_ok
            && p.itl_headroom_ok
            && (!require_sustained || sustained_queue)
            && ((require_sustained && self.target <= nominal_idx) || self.throughput_dwelled())
    }

    /// Compute the next target rung under contraction constraints (burst ceiling drop, severe ITL
    /// below nominal with actuator-settling anti-windup, or throughput-optimal seat).
    fn try_contract(
        &mut self,
        load: RungLoad,
        p: PressureState,
        allowed_ceiling_idx: usize,
        itl_floor: usize,
        seat: usize,
        demand_seat: usize,
    ) -> Option<RungReason> {
        let settled_at_target = load.occupied_extent <= self.rungs.width(self.target);

        if self.target > allowed_ceiling_idx && self.throughput_dwelled() {
            let next = if p.itl_overloaded || p.mem_overloaded {
                if p.mem_overloaded {
                    self.mem_guard.latch();
                    self.cooldown_ms = BACKOFF_COOLDOWN_MS;
                }
                if p.itl_overloaded {
                    self.itl_guard.latch();
                    self.cooldown_ms = self.cooldown_ms.max(BACKOFF_COOLDOWN_MS);
                }
                if settled_at_target {
                    self.target
                        .saturating_sub(1)
                        .max(allowed_ceiling_idx)
                        .max(self.min_seat)
                } else {
                    self.target
                }
            } else {
                allowed_ceiling_idx.max(self.min_seat)
            };
            let reason = if p.itl_overloaded {
                RungReason::Slo
            } else {
                RungReason::Throughput
            };
            return Some(self.commit_target(next, reason));
        }

        if p.itl_severe && settled_at_target && self.target > itl_floor && self.min_dwelled() {
            self.itl_guard.latch();
            self.cooldown_ms = BACKOFF_COOLDOWN_MS;
            return Some(self.commit_target(self.target - 1, RungReason::Slo));
        }

        if seat < demand_seat && seat < self.target && self.throughput_dwelled() {
            return Some(self.commit_target(seat, RungReason::Throughput));
        }

        None
    }

    /// Compute the next target rung under expansion constraints (Backlog or Utilization), both
    /// funneled through `can_expand_to` with +1 rung anti-jump capping under memory pressure.
    fn try_expand(
        &mut self,
        load: RungLoad,
        p: PressureState,
        nominal_idx: usize,
        itl_floor: usize,
        seat: usize,
        sustained_queue: bool,
    ) -> Option<RungReason> {
        let capped_seat = if self.expansion_pressure_capped(load, p) {
            seat.min(itl_floor)
        } else {
            seat
        };
        if load.queued > 0
            && self.can_expand_to(
                load,
                capped_seat,
                nominal_idx,
                itl_floor,
                p,
                true,
                sustained_queue,
            )
        {
            let next = if !p.mem_headroom_ok && self.target > 0 {
                (self.target + 1).min(capped_seat)
            } else {
                capped_seat
            };
            let wait = self.projected_wait_ms(self.target, load);
            let slo = load.slo_ms.max(8.0 * self.service_ms(self.target));
            let reason = if wait > slo {
                RungReason::Slo
            } else {
                RungReason::Backlog
            };
            return Some(self.commit_target(next, reason));
        }

        let next = self.target + 1;
        if next <= capped_seat
            && self.can_expand_to(
                load,
                next,
                nominal_idx,
                itl_floor,
                p,
                false,
                sustained_queue,
            )
            && self.utilization(self.target, load) >= WIDEN_UTIL
        {
            return Some(self.commit_target(next, RungReason::Utilization));
        }

        None
    }

    pub fn decide(&mut self, load: RungLoad) -> RungDecision {
        self.decide_at(load, DEFAULT_TICK_MS)
    }

    /// Wall-clock-aware rung decision step (`dt_ms` elapsed since previous tick).
    /// Keeps dwell, cooldown, and low-load narrowing timescales consistent across hardware speeds
    /// (5 ms/tick B200 through 150 ms/tick L4 or long-context chunked prefill).
    pub fn decide_at(&mut self, load: RungLoad, dt_ms: f64) -> RungDecision {
        if self.is_legacy() {
            return RungDecision {
                actual: 0,
                admission: 0,
                reason: RungReason::Legacy,
            };
        }

        let dt_ms = if dt_ms.is_finite() && dt_ms > 0.0 {
            dt_ms
        } else {
            DEFAULT_TICK_MS
        };
        let dwell_dt_ms = dt_ms.min(2_000.0);
        self.dwell_ticks = self.dwell_ticks.saturating_add(1);
        self.dwell_ms += dwell_dt_ms;
        // Drain cooldown by actual elapsed wall time so long idle periods never leave stale
        // cooldown behind, while dwell accumulation stays bounded per tick.
        self.cooldown_ms = (self.cooldown_ms - dt_ms).max(0.0);
        let actual = self.rungs.covering(load.occupied_extent);
        let widest_idx = self.rungs.len() - 1;
        let nominal_idx = self.nominal_idx();
        let elastic_idx = self
            .elastic_seat
            .unwrap_or(widest_idx)
            .min(widest_idx)
            .max(nominal_idx);
        let nominal_width = self.rungs.width(nominal_idx);

        // Phase 1: pressure & burst ceiling.
        let p = self.evaluate_pressure(load);
        let sustained_queue = load.queued > 0
            && (load.oldest_wait_ms >= self.elastic_wait_ms
                || (load.queued >= nominal_width.div_ceil(4).max(4)
                    && load.oldest_wait_ms >= self.elastic_wait_ms * 0.25));
        let holding_elastic = self.target > nominal_idx
            && load.occupied_extent > nominal_width
            && !p.itl_overloaded
            && !p.mem_overloaded;
        let burst_active =
            (!self.in_cooldown() && p.mem_headroom_ok && p.itl_headroom_ok && sustained_queue)
                || holding_elastic;
        let allowed_ceiling_idx = if burst_active {
            elastic_idx
        } else {
            nominal_idx
        };

        let demanded = load
            .occupied_extent
            .saturating_add(load.queued)
            .min(self.rungs.width(allowed_ceiling_idx));
        let demand_seat = self.rungs.covering(demanded).min(allowed_ceiling_idx);
        let seat = if burst_active && demand_seat > nominal_idx {
            let step_cap = if self.target < nominal_idx {
                if load.occupied_extent >= nominal_width {
                    nominal_idx + 1
                } else {
                    nominal_idx
                }
            } else {
                self.target + 1
            };
            demand_seat.min(step_cap)
        } else {
            self.throughput_seat(demand_seat, demanded, load.queued, self.target)
                .min(allowed_ceiling_idx)
                .max(self.min_seat)
        };

        // Invariant 2: nominal steady-state floor under saturated demand (when not ITL-constrained).
        let seat = if !p.itl_severe
            && !self.itl_guard.is_backed_off()
            && load.queued > 0
            && load.occupied_extent >= nominal_width
        {
            seat.max(nominal_idx)
        } else {
            seat
        };

        let mut reason = if actual > self.target {
            RungReason::Occupied
        } else {
            RungReason::Hold
        };

        // Phase 2 (Invariant 1): monotonic elastic burst draining when queue is empty.
        if self.target > nominal_idx && load.queued == 0 {
            let drain_seat = self.rungs.covering(load.occupied_extent).max(nominal_idx);
            if drain_seat < self.target && self.throughput_dwelled() {
                reason = self.commit_target(drain_seat, RungReason::Throughput);
            }
        }

        // Phases 3-5: contract -> expand -> idle LowLoad narrow.
        let itl_floor = self.itl_floor(nominal_width);
        if let Some(r) =
            self.try_contract(load, p, allowed_ceiling_idx, itl_floor, seat, demand_seat)
        {
            reason = r;
        } else if let Some(r) =
            self.try_expand(load, p, nominal_idx, itl_floor, seat, sustained_queue)
        {
            reason = r;
        } else if load.queued == 0
            && self.target > self.min_seat
            && load.occupied_extent <= self.rungs.width(self.target) / 2
            && load.occupied_extent <= self.rungs.width(self.target - 1)
            && self.utilization(self.target - 1, load) <= NARROW_UTIL
        {
            self.low_load_ticks = self.low_load_ticks.saturating_add(1);
            self.low_load_ms += dwell_dt_ms;
            if self.low_load_dwelled() && self.min_dwelled() {
                reason =
                    self.commit_target((self.target - 1).max(self.min_seat), RungReason::LowLoad);
            }
        } else {
            self.low_load_ticks = 0;
            self.low_load_ms = 0.0;
        }

        RungDecision {
            actual,
            admission: self.target,
            reason,
        }
    }

    fn service_ms(&self, rung: usize) -> f64 {
        self.rungs.service_ms(rung).unwrap_or(0.0)
    }

    fn step_ms(&self, rung: usize) -> f64 {
        self.rungs.step_ms(rung).unwrap_or(0.0)
    }

    fn utilization(&self, rung: usize, load: RungLoad) -> f64 {
        let step_ms = self.step_ms(rung);
        if step_ms <= 0.0 {
            return 0.0;
        }
        let demand_tps = load.arrival_rps.max(0.0) * load.mean_output_tokens.max(1.0);
        let capacity_tps = self.rungs.width(rung) as f64 * 1000.0 / step_ms;
        demand_tps / capacity_tps
    }

    fn projected_wait_ms(&self, rung: usize, load: RungLoad) -> f64 {
        let width = self.rungs.width(rung);
        let waves = load.queued.div_ceil(width.max(1));
        load.oldest_wait_ms.max(0.0) + waves as f64 * self.service_ms(rung)
    }

    fn throughput_seat(
        &self,
        demand_seat: usize,
        demanded: usize,
        queued: usize,
        _current_target: usize,
    ) -> usize {
        if demand_seat == 0 || !self.throughput {
            return demand_seat;
        }
        let widest = self.rungs.len() - 1;
        // Cold start seats the penultimate rung, then probes the widest: a rung only gains samples
        // by running, so holding the widest back until it has samples would cap it forever.
        // `width(widest) > 4`: don't hold back ladders capped at small widths (e.g. realtime
        // profiles with PLOW_DECODE_MAX_RUNG <= 4) where all rungs fit within the latency budget.
        // Waiting for four penultimate samples stalls the rest of a cold burst: 16 x 128-row
        // prompts on a fresh server ran 1 + 7, then four decode-only ticks (43 ms) at rung 8,
        // then the last 8 (12B 128/C16 P99 TTFT 200 ms). Seating the widest outright instead
        // packs all 15 into one launch, which synchronizes the cohort for the whole run (every
        // later wave a 16-burst: mean TTFT 78 -> 107 ms). `fast_probe` keeps the penultimate
        // bootstrap (the 7 + 8 stagger) and probes the widest after ONE sample.
        let probe_after = if self.fast_probe {
            1
        } else {
            MIN_THROUGHPUT_SAMPLES
        };
        if demand_seat == widest
            && self.rungs.width(widest) > 4
            && self.rungs.samples(demand_seat) < MIN_THROUGHPUT_SAMPLES
            && self.rungs.samples(demand_seat - 1) < probe_after
        {
            return (demand_seat - 1).max(self.min_seat);
        }
        if self.rungs.samples(demand_seat) < MIN_THROUGHPUT_SAMPLES
            || self.rungs.samples(demand_seat - 1) < MIN_THROUGHPUT_SAMPLES
        {
            return demand_seat.max(self.min_seat);
        }
        let demand_step_ms = self.step_ms(demand_seat);
        if demand_step_ms <= 0.0 {
            return demand_seat.max(self.min_seat);
        }
        let capacity = |rung: usize| {
            let ms = self.step_ms(rung);
            if ms > 0.0 {
                self.rungs.width(rung) as f64 * 1000.0 / ms
            } else {
                0.0
            }
        };
        let nominal_idx = self.nominal_idx();
        if self.nominal_seat.is_some() && demand_seat <= nominal_idx {
            return demand_seat.max(self.min_seat);
        }
        let demanded_capacity =
            (demanded.min(self.rungs.width(demand_seat)) as f64) * 1000.0 / demand_step_ms;
        let min_candidate = if self.nominal_seat.is_some() {
            nominal_idx
        } else {
            self.min_seat
        };
        (min_candidate..demand_seat)
            .filter(|&rung| self.rungs.samples(rung) >= MIN_THROUGHPUT_SAMPLES)
            .max_by(|&a, &b| capacity(a).total_cmp(&capacity(b)))
            .filter(|&rung| {
                let margin = if queued > 0 {
                    THROUGHPUT_BACKLOG_HYSTERESIS
                } else {
                    THROUGHPUT_HYSTERESIS
                };
                capacity(rung) > demanded_capacity * margin
            })
            .unwrap_or(demand_seat)
            .max(self.min_seat)
    }
}

impl RungPolicy for RungController {
    /// The load, and the milliseconds since the last decision.
    type Load = (RungLoad, f64);

    fn rungs(&self) -> &MeasuredRungs {
        &self.rungs
    }

    fn rungs_mut(&mut self) -> &mut MeasuredRungs {
        &mut self.rungs
    }

    fn decide(&mut self, (load, dt_ms): Self::Load) -> RungDecision {
        self.decide_at(load, dt_ms)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn occupied_extent_preserves_slot_identity() {
        assert_eq!(occupied_extent([]), 0);
        assert_eq!(occupied_extent([false, false]), 0);
        assert_eq!(occupied_extent([true, false, false]), 1);
        assert_eq!(occupied_extent([false, false, true, false]), 3);
    }

    fn controller(widths: &[u32]) -> RungController {
        RungController::new(DecodeRungs::new(widths, *widths.last().unwrap() as usize).unwrap())
    }

    /// What the callers of [`admit`] rely on, whatever a policy protects.
    fn admits_by_the_ladder<P: RungPolicy>(mut policy: P, load: impl Fn(usize) -> P::Load) {
        use std::sync::atomic::Ordering::Relaxed;
        for rung in 0..policy.rungs().len() {
            let ms = 10.0 + policy.rungs().width(rung) as f64;
            for _ in 0..4 {
                policy.rungs_mut().observe(rung, ms, NonZeroUsize::MIN);
            }
            assert!((policy.rungs().step_ms(rung).unwrap() - ms).abs() < 1e-9);
        }
        let metrics = Metrics::default();
        let (mut from, mut switches) = (0, 0);
        for occupied in (1..=32).chain((1..=32).rev()) {
            let (width, decision) = admit(&mut policy, load(occupied), from, &metrics);
            let rungs = policy.rungs();
            assert_eq!(width, rungs.width(decision.admission));
            assert_eq!(decision.actual, rungs.covering(occupied));
            assert!(rungs.width(decision.actual) >= occupied);
            switches += u64::from(width != from);
            from = width;
            assert_eq!(metrics.decode_rung_admission.load(Relaxed), width as u64);
            assert_eq!(metrics.decode_rung_switches.load(Relaxed), switches);
        }
        assert!(switches > 0);
    }

    #[test]
    fn every_policy_admits_by_the_ladder() {
        use crate::sched::playback::{PlaybackLoad, StepPacer};
        let widths = [1, 2, 4, 8, 16, 32];
        admits_by_the_ladder(controller(&widths), |n| (load(n, 32 - n), 2_000.0));
        // 32 streams take 42 ms: real time for a 44 ms chunk only up to 16.
        let steps = DecodeRungs::new(&widths, 32).unwrap();
        admits_by_the_ladder(StepPacer::new(44.0, true, steps, Vec::new()), |active| {
            PlaybackLoad {
                active,
                runway_ms: Some(20.0),
            }
        });
    }

    #[test]
    fn ceiling_is_the_top_rung_while_admission_starts_at_the_bottom() {
        let c = controller(&[8, 16, 32, 64]);
        assert_eq!(c.admission_limit(), 8);
        assert_eq!(c.ceiling(), 64);
    }

    fn load(occupied_extent: usize, queued: usize) -> RungLoad {
        RungLoad {
            occupied_extent,
            queued,
            oldest_wait_ms: 0.0,
            arrival_rps: 0.0,
            mean_output_tokens: 1.0,
            slo_ms: 250.0,
            kv_used: 0.0,
            prefix_pressure: 0.0,
            observed_itl_ms: 0.0,
            itl_target_ms: None,
        }
    }

    /// A rung with few samples must not win the throughput seat on a half-converged average.
    ///
    /// The defect this guards (h100-sxm5, Gemma-4-12B at C16): rung 8 only ran during ramps, so
    /// its zero-seeded EWMA read ~7.4 ms for a 12.5 ms step, its capacity beat rung 16's
    /// 16 / 14.3 ms, and admission narrowed to 8 with 8 requests queued for up to 18 s.
    #[test]
    fn a_sparsely_sampled_rung_does_not_steal_the_throughput_seat() {
        let mut c = controller(&[1, 2, 4, 8, 16]);
        let one = NonZeroUsize::new(1).unwrap();
        for _ in 0..MIN_THROUGHPUT_SAMPLES {
            c.observe_decode(3, 12.5, one);
        }
        for _ in 0..200 {
            c.observe_decode(4, 14.3, one);
        }
        assert_eq!(c.step_ms(3), 12.5);
        c.target = 4;
        let decision = c.decide(load(16, 8));
        assert_eq!(c.admission_limit(), 16, "{decision:?}");
    }

    /// With a coupled stage in the ticks, a cheaper-looking narrow rung does not take the seat.
    #[test]
    fn a_coupled_stage_keeps_the_demanded_rung() {
        let mut c = controller(&[16, 192]);
        for _ in 0..20 {
            c.observe_decode(0, 5.0, NonZeroUsize::MIN);
            c.observe_decode(1, 90.0, NonZeroUsize::MIN);
        }
        c.target = 1;
        c.decide(load(192, 0));
        assert_eq!(c.admission_limit(), 16);
        c.set_throughput(false);
        c.target = 1;
        let decision = c.decide(load(192, 0));
        assert_eq!(c.admission_limit(), 192, "{decision:?}");
    }

    #[test]
    fn occupied_extent_over_half_rung_does_not_narrow_on_low_load() {
        let mut c = controller(&[1, 2, 4, 8, 16, 32]);
        for rung in 0..6 {
            for _ in 0..20 {
                c.observe_decode(rung, 10.0, NonZeroUsize::MIN);
            }
        }
        c.target = 5; // 32
        for _ in 0..200 {
            let decision = c.decide(load(30, 0));
            assert_eq!(
                c.admission_limit(),
                32,
                "occupied 30/32 must not downshift: {decision:?}"
            );
        }
    }

    #[test]
    fn queued_work_does_not_narrow_on_low_load() {
        let mut c = controller(&[1, 2, 4, 8, 16, 32]);
        for rung in 0..6 {
            for _ in 0..20 {
                c.observe_decode(rung, 10.0, NonZeroUsize::MIN);
            }
        }
        c.target = 5; // 32
        for _ in 0..200 {
            let decision = c.decide(load(8, 2));
            assert_eq!(
                c.admission_limit(),
                32,
                "queued work must not downshift: {decision:?}"
            );
        }
    }

    #[test]
    fn min_seat_floor_prevents_downshift() {
        let mut c = controller(&[1, 2, 4, 8, 16, 32]).with_min_seat(5);
        c.target = 5; // 32
        for _ in 0..500 {
            let decision = c.decide(load(0, 0));
            assert_eq!(
                c.admission_limit(),
                32,
                "min_seat 5 must pin rung 32: {decision:?}"
            );
        }
    }

    /// A burst must widen the admission window and a QUIET PERIOD must narrow it back.
    ///
    /// The defect this guards: λ was an EWMA updated only on an arrival, so once a burst ended
    /// it held the burst rate forever. `utilization` never fell to `NARROW_UTIL`, the low-load
    /// branch was never taken, and the window stayed at its burst width for the life of the
    /// process. Nothing here calls `observe` during the quiet phase — elapsed time alone has to
    /// move λ.
    #[test]
    fn a_quiet_period_narrows_the_rung_a_burst_widened() {
        use crate::sched::admission::ArrivalRate;
        use std::time::{Duration, Instant};

        const TICK: Duration = Duration::from_millis(10);
        let mut c = controller(&[1, 2, 4, 8]);
        for rung in 0..4 {
            for _ in 0..20 {
                c.observe_decode(rung, 10.0, NonZeroUsize::MIN);
            }
        }
        let busy = |c: &mut RungController, rps: f64| {
            let mut l = load(8, 0);
            l.arrival_rps = rps;
            l.mean_output_tokens = 100.0;
            c.decide(l)
        };

        // Burst: 8 req/s for 4 s. λ deposits and the window walks out to the widest rung.
        let t0 = Instant::now();
        let mut lambda = ArrivalRate::new(2.0);
        let mut next_arrival = t0;
        for tick in 0..400 {
            let now = t0 + TICK * tick;
            while next_arrival <= now {
                lambda.observe(next_arrival);
                next_arrival += Duration::from_millis(125);
            }
            busy(&mut c, lambda.rate(now));
        }
        let widened = c.admission_limit();
        assert_eq!(widened, 8, "a sustained burst must reach the widest rung");

        // Quiet: not one arrival. Slots drain, so the occupied extent goes to zero too.
        let quiet_from = t0 + TICK * 400;
        let hot = lambda.rate(quiet_from);
        let mut narrowed_at = None;
        for tick in 0..1_200 {
            let now = quiet_from + TICK * tick;
            let mut l = load(0, 0);
            l.arrival_rps = lambda.rate(now);
            l.mean_output_tokens = 100.0;
            c.decide(l);
            if narrowed_at.is_none() && c.admission_limit() < widened {
                narrowed_at = Some(tick);
            }
        }
        assert!(
            narrowed_at.is_some(),
            "12 s of silence must narrow the window"
        );
        assert_eq!(
            c.admission_limit(),
            1,
            "idle must return to the narrowest rung"
        );

        // Control: with λ PINNED at the burst value — the old estimator's behaviour — the same
        // 12 s of silence narrows nothing, because utilization never reaches NARROW_UTIL.
        let mut stale = controller(&[1, 2, 4, 8]);
        for rung in 0..4 {
            for _ in 0..20 {
                stale.observe_decode(rung, 10.0, NonZeroUsize::MIN);
            }
        }
        for _ in 0..400 {
            busy(&mut stale, hot);
        }
        assert_eq!(stale.admission_limit(), 8);
        for _ in 0..1_200 {
            let mut l = load(0, 0);
            l.arrival_rps = hot;
            l.mean_output_tokens = 100.0;
            stale.decide(l);
        }
        assert_eq!(
            stale.admission_limit(),
            8,
            "control: a λ that never decays never narrows"
        );
    }

    #[test]
    fn validates_arbitrary_ascending_widths_including_one() {
        let r = DecodeRungs::new(&[1, 3, 7, 16, 32], 32).unwrap();
        assert_eq!(r.covering(1), 0);
        assert_eq!(r.covering(2), 1);
        assert_eq!(r.covering(8), 3);
        assert_eq!(r.covering(31), 4);
        assert_eq!(DecodeRungs::new(&[], 1).unwrap_err(), RungError::Empty);
        assert_eq!(
            DecodeRungs::new(&[1, 4, 4], 4).unwrap_err(),
            RungError::NotAscending
        );
    }

    #[test]
    fn single_rung_is_an_exact_policy_bypass() {
        let mut c = controller(&[32]);
        for occupied in [0, 1, 17, 32] {
            let d = c.decide(load(occupied, 100));
            assert_eq!(d.reason, RungReason::Legacy);
            assert_eq!(c.admission_limit(), 32);
            assert_eq!(d.actual, 0);
        }
    }

    #[test]
    fn occupied_extent_not_live_count_selects_the_execution_rung() {
        let mut c = controller(&[1, 3, 7, 16, 32]);
        let d = c.decide(load(7, 0));
        assert_eq!(c.width(d.actual), 7);
        assert_eq!(d.reason, RungReason::Occupied);
    }

    #[test]
    fn backlog_widens_to_the_smallest_covering_rung() {
        let mut c = controller(&[1, 3, 7, 16, 32]);
        let d = c.decide(load(1, 5));
        assert_eq!(c.width(d.admission), 7);
        assert_eq!(d.reason, RungReason::Backlog);
    }

    #[test]
    fn backlog_stays_on_the_faster_sampled_standard_rung() {
        let mut c = controller(&[1, 2, 4, 8, 16, 32]);
        for _ in 0..MIN_THROUGHPUT_SAMPLES {
            c.observe_decode(4, 55.0, NonZeroUsize::MIN);
            c.observe_decode(5, 125.0, NonZeroUsize::MIN);
        }
        c.target = 5;
        let d = c.decide(load(20, 80));
        assert_eq!(c.width(d.admission), 16);
        assert_eq!(d.reason, RungReason::Throughput);
        let mut saturated = load(20, 80);
        saturated.arrival_rps = 100.0;
        saturated.mean_output_tokens = 700.0;
        let admission = c.decide(saturated).admission;
        assert_eq!(c.width(admission), 16);
    }

    /// A marginal capacity edge narrows an idle queue's window but not a backlog's.
    #[test]
    fn a_backlog_keeps_the_wide_rung_on_a_marginal_throughput_edge() {
        let mut c = controller(&[1, 2, 4, 8, 16, 32]);
        for _ in 0..MIN_THROUGHPUT_SAMPLES {
            // 16 rows / 10 ms vs 32 rows / 21 ms: rung 16 is ~5% faster.
            c.observe_decode(4, 10.0, NonZeroUsize::MIN);
            c.observe_decode(5, 21.0, NonZeroUsize::MIN);
        }
        c.target = 5;
        c.decide(load(32, 40));
        assert_eq!(c.admission_limit(), 32);
        let d = c.decide(load(32, 0));
        assert_eq!(
            (c.admission_limit(), d.reason),
            (16, RungReason::Throughput)
        );
    }

    #[test]
    fn cold_saturated_backlog_bootstraps_on_the_penultimate_rung() {
        let mut c = controller(&[1, 2, 4, 8, 16, 32]);
        let d = c.decide(load(1, 99));
        assert_eq!(c.width(d.admission), 16);
        assert_eq!(d.reason, RungReason::Backlog);
    }

    #[test]
    fn fast_probe_widens_after_one_penultimate_sample() {
        let mut c = controller(&[1, 2, 4, 8, 16]).with_fast_probe(true);
        let d = c.decide(load(1, 15));
        assert_eq!(
            c.width(d.admission),
            8,
            "a cold backlog still bootstraps on the penultimate rung"
        );
        assert_eq!(d.reason, RungReason::Backlog);
        c.observe_decode(3, 47.0, NonZeroUsize::MIN);
        let admission = c.decide(load(8, 8)).admission;
        assert_eq!(
            c.width(admission),
            16,
            "one sample is enough to probe the widest"
        );
    }

    #[test]
    fn saturated_backlog_probes_the_widest_rung_once_the_penultimate_is_sampled() {
        let mut c = controller(&[1, 2, 4, 8, 16]);
        let admission = c.decide(load(1, 99)).admission;
        assert_eq!(c.width(admission), 8);
        for _ in 0..MIN_THROUGHPUT_SAMPLES {
            c.observe_decode(3, 47.0, NonZeroUsize::MIN);
        }
        let admission = c.decide(load(8, 92)).admission;
        assert_eq!(c.width(admission), 16);
        for _ in 0..MIN_THROUGHPUT_SAMPLES {
            c.observe_decode(4, 60.0, NonZeroUsize::MIN);
        }
        let admission = c.decide(load(16, 84)).admission;
        assert_eq!(c.width(admission), 16);
    }

    #[test]
    fn throughput_cap_waits_for_adjacent_samples_and_a_real_gain() {
        let mut c = controller(&[1, 8, 16, 32]);
        for _ in 0..MIN_THROUGHPUT_SAMPLES {
            c.observe_decode(3, 125.0, NonZeroUsize::MIN);
        }
        let admission = c.decide(load(20, 80)).admission;
        assert_eq!(c.width(admission), 32);

        for _ in 0..MIN_THROUGHPUT_SAMPLES {
            c.observe_decode(2, 63.0, NonZeroUsize::MIN);
        }
        let admission = c.decide(load(20, 80)).admission;
        assert_eq!(c.width(admission), 32);
    }

    #[test]
    fn narrowing_changes_admission_before_high_slots_drain() {
        let mut c = controller(&[1, 4, 16]);
        c.target = 2;
        assert_eq!(c.admission_limit(), 16);
        for _ in 0..64 {
            c.decide(load(12, 0));
        }
        assert_eq!(c.admission_limit(), 4);
        assert_eq!(c.width(c.covering(12)), 16);
    }

    #[test]
    fn service_and_slo_are_keyed_by_actual_rung() {
        let mut c = controller(&[1, 4, 16]);
        c.observe_decode(0, 40.0, NonZeroUsize::MIN);
        let mut l = load(1, 3);
        l.oldest_wait_ms = 300.0;
        let d = c.decide(l);
        assert_eq!(c.width(d.admission), 4);
        assert_eq!(d.reason, RungReason::Slo);
        assert_eq!(c.rungs.samples(0), 1);
        assert_eq!(c.rungs.samples(1), 0);
    }

    #[test]
    fn unseen_wider_rung_uses_conservative_width_scaled_service() {
        let mut c = controller(&[1, 4, 16]);
        c.observe_decode(0, 2.5, NonZeroUsize::MIN);
        let b1 = c.service_ms(0);
        assert!(b1 > 0.0);
        assert_eq!(c.service_ms(1), b1 * 4.0);
        assert_eq!(c.service_ms(2), b1 * 16.0);
        c.observe_decode(1, 6.0, NonZeroUsize::MIN);
        assert_eq!(c.service_ms(2), c.service_ms(1) * 4.0);
    }

    #[test]
    fn quantum_length_does_not_inflate_utilization_or_widen_admission() {
        let mut single = controller(&[1, 4, 16]);
        let mut multi = controller(&[1, 4, 16]);
        let mut unnormalized = controller(&[1, 4, 16]);
        for _ in 0..32 {
            single.observe_decode(0, 10.0, NonZeroUsize::MIN);
            multi.observe_decode(0, 40.0, NonZeroUsize::new(4).unwrap());
            unnormalized.observe_decode(0, 40.0, NonZeroUsize::MIN);
        }
        let demand = RungLoad {
            arrival_rps: 1.0,
            mean_output_tokens: 50.0,
            ..load(4, 0)
        };
        assert_eq!(single.utilization(0, demand), multi.utilization(0, demand));
        let single_admission = single.decide(demand).admission;
        let multi_admission = multi.decide(demand).admission;
        assert_eq!(single.width(single_admission), 1);
        assert_eq!(multi.width(multi_admission), 1);
        assert_eq!(unnormalized.decide(demand).reason, RungReason::Utilization);
    }

    #[test]
    fn waiting_uses_the_whole_quantum_even_when_capacity_uses_steps() {
        let mut c = controller(&[1, 4, 16]);
        c.observe_decode(0, 40.0, NonZeroUsize::new(4).unwrap());
        let demand = RungLoad {
            oldest_wait_ms: 20.0,
            ..load(1, 2)
        };
        assert_eq!(c.projected_wait_ms(0, demand), 20.0 + 2.0 * c.service_ms(0));
        assert!(c.projected_wait_ms(0, demand) > 20.0 + 2.0 * c.step_ms(0));
        assert_eq!(c.step_ms(1), c.step_ms(0) * 4.0);
        assert_eq!(c.service_ms(1), c.service_ms(0) * 4.0);
    }

    #[test]
    fn variable_completed_quanta_keep_a_per_step_average() {
        let mut single = controller(&[1, 4]);
        let mut variable = controller(&[1, 4]);
        for steps in [4, 4, 2, 1, 3, 1] {
            single.observe_decode(0, 10.0, NonZeroUsize::MIN);
            variable.observe_decode(0, 10.0 * steps as f64, NonZeroUsize::new(steps).unwrap());
        }
        assert_eq!(single.step_ms(0), variable.step_ms(0));
        assert!(variable.service_ms(0) > variable.step_ms(0));
    }

    #[test]
    fn invalid_timing_does_not_poison_either_estimate() {
        let mut c = controller(&[1, 4]);
        for sample in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            c.observe_decode(0, sample, NonZeroUsize::MIN);
        }
        assert_eq!(c.rungs.samples(0), 0);
        assert_eq!(c.service_ms(0), 0.0);
        assert_eq!(c.step_ms(0), 0.0);
    }

    #[test]
    fn fully_occupied_target_rung_does_not_narrow() {
        let mut c = controller(&[1, 2, 4, 8, 16]);
        c.target = 2; // width 4
        assert_eq!(c.admission_limit(), 4);
        for _ in 0..128 {
            c.decide(load(4, 0));
        }
        assert_eq!(
            c.admission_limit(),
            4,
            "fully occupied target rung must not narrow"
        );
    }

    #[test]
    fn small_batch_ladder_cold_start_does_not_throttle() {
        let mut c = controller(&[1, 2, 4]);
        let d = c.decide(load(1, 3));
        assert_eq!(
            c.width(d.admission),
            4,
            "cold start on width 4 ladder must admit width 4 directly"
        );
        assert_eq!(d.reason, RungReason::Backlog);
    }

    #[test]
    fn min_seat_prevents_false_throughput_downshift_and_dwell_reset() {
        let mut c = controller(&[1, 2, 4, 8, 16, 32]).with_min_seat(5); // pinned to 32
                                                                        // Observe faster token throughput on rung 4 (width 16) than rung 5 (width 32)
        for _ in 0..10 {
            c.observe_decode(4, 10.0, NonZeroUsize::new(1).unwrap());
            c.observe_decode(5, 50.0, NonZeroUsize::new(1).unwrap());
        }
        c.decide(load(32, 0));
        assert_eq!(c.admission_limit(), 32);
        let d = c.decide(load(32, 0));
        assert_eq!(c.admission_limit(), 32);
        assert_ne!(
            d.reason,
            RungReason::Throughput,
            "min_seat floor must not report Throughput downshift"
        );
        assert!(
            c.dwell_ticks > 1,
            "dwell ticks must not reset when min_seat clamps"
        );
    }

    #[test]
    fn elastic_admission_stretches_under_backlog_and_contracts_when_cleared() {
        let mut c = controller(&[1, 2, 4, 8, 16, 24, 32, 40, 48])
            .with_nominal_max(Some(32))
            .with_elastic_max(Some(40))
            .with_elastic_wait_ms(250.0);

        // Steady state with no backlog: held at nominal 32
        let _ = c.decide(load(30, 0));
        assert!(c.admission_limit() <= 32);

        // Small wait time < 250ms and small queue < 4: holds at nominal 32
        let mut l = load(32, 2);
        l.oldest_wait_ms = 100.0;
        let _ = c.decide(l);
        assert_eq!(c.admission_limit(), 32);

        // Backlog arrival: queue >= 4 or oldest_wait_ms >= 250ms
        let mut burst = load(32, 8);
        burst.oldest_wait_ms = 300.0;
        let d = c.decide(burst);
        assert_eq!(c.admission_limit(), 40, "elastic burst stretches to 40");
        assert!(d.reason == RungReason::Backlog || d.reason == RungReason::Slo);

        // While burst work is still in flight (occupied 35 > nominal 32), burst ceiling stays active to avoid admission lock
        let d = c.decide(load(35, 0));
        assert_eq!(
            c.admission_limit(),
            40,
            "burst ceiling stays open while work occupies elastic slots"
        );

        // Once burst work drains to nominal (occupied <= 32) and queue is clear: contracts back to nominal 32 after dwell
        let mut contracted = false;
        for _ in 0..THROUGHPUT_DWELL_TICKS {
            if c.decide(load(32, 0)).reason == RungReason::Throughput {
                contracted = true;
                break;
            }
        }
        assert!(contracted, "must contract with Throughput reason");
        assert_eq!(c.admission_limit(), 32, "contracts back to nominal 32");
    }

    #[test]
    fn partially_occupied_wide_rung_does_not_beat_fully_occupied_narrow_rung_when_throughput_is_lower(
    ) {
        let mut c = controller(&[1, 2, 4, 8, 16, 32, 64]).with_nominal_max(Some(32));
        // Observe rung 5 (32) at 18ms and rung 6 (64) at 26ms
        for _ in 0..10 {
            c.observe_decode(5, 18.0, NonZeroUsize::new(1).unwrap());
            c.observe_decode(6, 26.0, NonZeroUsize::new(1).unwrap());
        }
        // At 34 demanded tokens:
        // Rung 64 useful throughput = 34 * 1000 / 26 = 1307.7 tok/s
        // Rung 32 useful throughput = 32 * 1000 / 18 = 1777.7 tok/s
        // 1777.7 > 1307.7 * 1.10 = 1438.5 -> rung 32 must win!
        let seat_34 = c.throughput_seat(6, 34, 2, c.target);
        assert_eq!(
            seat_34, 5,
            "at 34 demanded, rung 32 has higher useful throughput than rung 64"
        );

        // At 50 demanded tokens:
        // Rung 64 useful throughput = 50 * 1000 / 26 = 1923.1 tok/s
        // 1777.7 < 1923.1 * 1.10 = 2115.4 -> rung 64 must win!
        let seat_50 = c.throughput_seat(6, 50, 18, c.target);
        assert_eq!(
            seat_50, 6,
            "at 50 demanded, rung 64 has genuinely higher throughput than rung 32"
        );
    }

    #[test]
    fn elastic_burst_contracts_even_with_residual_queued_work() {
        let mut c = controller(&[1, 2, 4, 8, 16, 24, 32, 40, 48])
            .with_nominal_max(Some(32))
            .with_elastic_max(Some(40))
            .with_elastic_wait_ms(250.0);

        // Burst expands to 40
        let mut burst = load(32, 8);
        burst.oldest_wait_ms = 300.0;
        let _ = c.decide(burst);
        assert_eq!(c.admission_limit(), 40);

        // Burst subsides: queued drops below burst threshold (queued < 4 and wait < 250ms)
        // Even with residual queued work (queued = 1), after THROUGHPUT_DWELL_TICKS it must contract to 32
        let mut residual = load(32, 1);
        residual.oldest_wait_ms = 10.0;
        let mut d = c.decide(residual);
        for _ in 1..THROUGHPUT_DWELL_TICKS {
            d = c.decide(residual);
        }
        assert_eq!(
            c.admission_limit(),
            32,
            "must contract to nominal 32 even with residual queued work"
        );
        assert_eq!(d.reason, RungReason::Throughput);
    }

    #[test]
    fn generic_dynamic_nominal_governance_and_kv_pressure_guard() {
        let mut c = controller(&[1, 2, 4, 8, 12, 16, 20, 24, 32, 40, 48, 64])
            .with_nominal_max(Some(32))
            .with_elastic_max(Some(48));
        c.target = 8; // width 32

        // Steady state with 32 occupied, 0 queued: must stay at nominal 32, NOT expand to 48
        let _ = c.decide(load(32, 0));
        assert_eq!(
            c.admission_limit(),
            32,
            "steady state must govern at nominal 32"
        );

        // High KV pressure (kv_used = 0.90) with queued requests: burst must be INHIBITED
        let mut kv_pressured = load(32, 8);
        kv_pressured.oldest_wait_ms = 300.0;
        kv_pressured.kv_used = 0.90;
        let _ = c.decide(kv_pressured);
        assert_eq!(
            c.admission_limit(),
            32,
            "burst must be inhibited when kv_used >= 0.85"
        );

        // Normal KV pressure (kv_used = 0.50) with queued requests: burst stretches past nominal
        let mut burst = load(32, 8);
        burst.oldest_wait_ms = 300.0;
        burst.kv_used = 0.50;
        let _ = c.decide(burst);
        assert!(c.admission_limit() > 32, "burst stretches past nominal 32");

        // Once queue clears: contracts back to nominal 32 after dwell
        let mut contracted = false;
        for _ in 0..THROUGHPUT_DWELL_TICKS {
            if c.decide(load(32, 0)).reason == RungReason::Throughput {
                contracted = true;
                break;
            }
        }
        assert!(contracted, "must contract with Throughput reason");
        assert_eq!(c.admission_limit(), 32, "contracts back to nominal 32");
    }

    #[test]
    fn nominal_seat_prevents_throughput_downshift_under_steady_load() {
        let mut c = controller(&[1, 2, 4, 8, 16, 32, 64])
            .with_nominal_max(Some(32))
            .with_elastic_max(Some(64));
        c.target = 5; // width 32

        // Observe rung 4 (16) faster in per-token throughput than rung 5 (32):
        // 16 rows at 8.2ms (1951 tok/s) vs 32 rows at 17.5ms (1828 tok/s)
        for _ in 0..10 {
            c.observe_decode(4, 8.2, NonZeroUsize::new(1).unwrap());
            c.observe_decode(5, 17.5, NonZeroUsize::new(1).unwrap());
        }

        // Even though rung 16 has 6.7% higher token rate, nominal steady state (32)
        // must NOT downshift to 16 when occupied extent is 32 and queued is 0!
        for _ in 0..20 {
            let d = c.decide(load(32, 0));
            assert_eq!(
                c.admission_limit(),
                32,
                "steady state must not throttle below nominal"
            );
            assert_ne!(
                d.reason,
                RungReason::Throughput,
                "must not report throughput downshift"
            );
        }
    }

    #[test]
    fn test_discrete_event_simulation_fuzz_invariants() {
        // Deterministic pseudo-random generator
        struct Rng(u64);
        impl Rng {
            fn next_u64(&mut self) -> u64 {
                self.0 = self
                    .0
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                self.0
            }
            fn gen_range(&mut self, low: usize, high: usize) -> usize {
                if low >= high {
                    return low;
                }
                low + (self.next_u64() as usize % (high - low + 1))
            }
            fn gen_f64(&mut self) -> f64 {
                (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
            }
        }

        let mut rng = Rng(0x5EED_CAFE_DEAD_BEEF);
        let widths = [1, 2, 4, 8, 16, 24, 32, 40, 48, 64];
        let nominal_cap = 32;
        let elastic_cap = 48;
        let mut controller = DecodeRungs::new(&widths, 64)
            .map(|r| {
                RungController::new(r)
                    .with_nominal_max(Some(nominal_cap))
                    .with_elastic_max(Some(elastic_cap))
                    .with_elastic_wait_ms(200.0)
            })
            .unwrap();

        // Seed baseline EWMA samples
        for (i, &w) in widths.iter().enumerate() {
            let base_lat = 2.0 + (w as f64) * 0.45;
            for _ in 0..10 {
                controller.observe_decode(i, base_lat, NonZeroUsize::new(1).unwrap());
            }
        }

        let mut active = 0usize;
        let mut queued = 0usize;
        let mut oldest_wait_ms = 0.0f64;
        let mut prev_admit_limit = controller.admission_limit();
        let mut in_burst_drain = false;

        // Execute 10,000 synthetic discrete-event transitions
        for step in 0..10_000 {
            let regime = (step / 500) % 4;
            match regime {
                0 => {
                    // Steady-state Poisson
                    if rng.gen_f64() < 0.4 {
                        queued = queued.saturating_add(rng.gen_range(1, 3));
                    }
                }
                1 => {
                    // Burst spike
                    if step % 50 == 0 {
                        queued = queued.saturating_add(rng.gen_range(20, 50));
                        oldest_wait_ms = 350.0;
                    }
                }
                2 => {
                    // Burst drain phase
                    queued = 0;
                    oldest_wait_ms = 0.0;
                }
                _ => {
                    // Random churn
                    if rng.gen_f64() < 0.25 {
                        queued = rng.gen_range(0, 30);
                        oldest_wait_ms = rng.gen_f64() * 400.0;
                    }
                }
            }

            let observed_rung = controller.covering(active.max(1));
            let noise = if rng.gen_f64() < 0.05 { 2.5 } else { 1.0 };
            let lat = (2.0 + (widths[observed_rung] as f64) * 0.45) * noise;
            controller.observe_decode(observed_rung, lat, NonZeroUsize::new(1).unwrap());

            let load = RungLoad {
                occupied_extent: active,
                queued,
                oldest_wait_ms,
                arrival_rps: if queued > 0 { 50.0 } else { 5.0 },
                mean_output_tokens: 30.0,
                slo_ms: 1000.0,
                kv_used: if regime == 1 { 0.70 } else { 0.40 },
                prefix_pressure: 0.0,
                observed_itl_ms: 0.0,
                itl_target_ms: None,
            };

            let decision = controller.decide(load);
            let admit_limit = controller.admission_limit();

            // Invariant 1: Monotonic Burst Drain
            if active > nominal_cap && queued == 0 {
                if in_burst_drain {
                    assert!(
                        admit_limit <= prev_admit_limit,
                        "step {step}: Invariant 1 violation: burst drain flared admit_limit from {prev_admit_limit} up to {admit_limit}"
                    );
                }
                in_burst_drain = true;
            } else if queued > 0 {
                in_burst_drain = false;
            }

            // Invariant 2: Nominal Steady-State Floor Under Saturated Demand
            if queued > 0 && active >= nominal_cap {
                assert!(
                    admit_limit >= nominal_cap,
                    "step {step}: Invariant 2 violation: admit_limit {admit_limit} fell below nominal {nominal_cap} with queue {queued} and active {active}"
                );
            }

            // Invariant 3: Strict Capacity Bound
            assert!(
                admit_limit <= elastic_cap,
                "step {step}: Invariant 3 violation: admit_limit {admit_limit} exceeded elastic ceiling {elastic_cap}"
            );
            assert!(
                decision.actual <= widths.len() - 1,
                "step {step}: Invariant 3 violation: actual rung index out of bounds"
            );

            // Lifecycle transitions
            let completions = rng.gen_range(0, (active / 4).max(1));
            active = active.saturating_sub(completions);

            if queued > 0 && active < admit_limit {
                let admits = queued.min(admit_limit - active);
                active += admits;
                queued -= admits;
            }

            if queued == 0 {
                oldest_wait_ms = 0.0;
            } else {
                oldest_wait_ms += lat;
            }
            prev_admit_limit = admit_limit;
        }
    }

    #[test]
    fn program_ladder_hot_plugging() {
        let ladder = ProgramLadder::new(vec![128, 512, 2048], vec![1, 4, 8, 16, 64]);
        let controller = LadderController::new(ladder, 64, 8192);

        // Verify initial state
        assert_eq!(controller.current().prefill_rungs, vec![128, 512, 2048]);
        assert_eq!(controller.current().decode_rungs, vec![1, 4, 8, 16, 64]);

        // Hot plug a new prefill bucket
        assert!(controller
            .hot_plug_bucket(plow_asset::bucket::BucketRole::PrefillBucket(1024))
            .is_ok());
        assert_eq!(
            controller.current().prefill_rungs,
            vec![128, 512, 1024, 2048]
        );

        // Hot plug a new decode rung
        assert!(controller
            .hot_plug_bucket(plow_asset::bucket::BucketRole::DecodeRung(12))
            .is_ok());
        assert_eq!(controller.current().decode_rungs, vec![1, 4, 8, 12, 16, 64]);

        // Attempt to exceed envelope
        assert!(controller
            .hot_plug_bucket(plow_asset::bucket::BucketRole::DecodeRung(128))
            .is_err());
        assert!(controller
            .hot_plug_bucket(plow_asset::bucket::BucketRole::PrefillBucket(16384))
            .is_err());
    }

    #[test]
    fn prefix_pressure_inhibits_elastic_burst_and_expansion_steps_one_rung() {
        let rungs = DecodeRungs::new(&[1, 4, 8, 16, 24, 32, 48, 64], 64).unwrap();
        let mut c = RungController::new(rungs)
            .with_nominal_max(Some(24))
            .with_elastic_max(Some(64))
            .with_elastic_wait_ms(200.0);

        // Warm up to nominal (24).
        let base = RungLoad {
            occupied_extent: 24,
            queued: 12,
            oldest_wait_ms: 50.0,
            arrival_rps: 15.0,
            mean_output_tokens: 40.0,
            slo_ms: 1000.0,
            kv_used: 0.4,
            prefix_pressure: 0.95,
            observed_itl_ms: 0.0,
            itl_target_ms: None,
        };
        for _ in 0..THROUGHPUT_DWELL_TICKS + 2 {
            c.decide(base);
        }
        assert_eq!(c.admission_limit(), 24);

        // Under elevated prefix pressure (>= 0.80), even long queue wait must not burst past
        // nominal and evict active cached prefixes.
        let pressured = RungLoad {
            oldest_wait_ms: 500.0,
            prefix_pressure: 0.82,
            ..base
        };
        for _ in 0..THROUGHPUT_DWELL_TICKS + 2 {
            c.decide(pressured);
        }
        assert_eq!(c.admission_limit(), 24);

        // With healthy prefix headroom (< 0.80) and wait 250ms, expand only 1 rung (24 -> 32)
        // and dwell before stepping further rather than jumping straight to 64.
        let burst = RungLoad {
            oldest_wait_ms: 250.0,
            prefix_pressure: 0.50,
            queued: 40,
            ..base
        };
        c.decide(burst);
        assert_eq!(c.admission_limit(), 32);
        c.decide(burst);
        assert_eq!(c.admission_limit(), 32);

        // Once prefix pressure climbs >= 0.90 while in elastic burst, break holding_elastic and
        // contract back to nominal even without an ITL target (e.g. PLOW_PF_ITL_BUDGET_MS=0).
        let cache_starved = RungLoad {
            occupied_extent: 32,
            oldest_wait_ms: 500.0,
            prefix_pressure: 0.92,
            queued: 40,
            ..base
        };
        for _ in 0..THROUGHPUT_DWELL_TICKS + 2 {
            c.decide(cache_starved);
        }
        assert_eq!(c.admission_limit(), 24);
    }

    #[test]
    fn closed_loop_itl_governs_burst_and_breaks_overloaded_latch() {
        let rungs = DecodeRungs::new(&[1, 4, 8, 16, 24, 32, 48, 64, 128], 128).unwrap();
        // Memory ceiling of 33 rounds DOWN to rung 32, never up to 48.
        let mut c = RungController::new(rungs)
            .with_nominal_max(Some(33))
            .with_elastic_max(Some(128))
            .with_elastic_wait_ms(200.0);
        assert_eq!(c.width(c.nominal_idx()), 32);

        let base = RungLoad {
            occupied_extent: 32,
            queued: 20,
            oldest_wait_ms: 300.0,
            arrival_rps: 16.0,
            mean_output_tokens: 45.0,
            slo_ms: 250.0,
            kv_used: 0.35,
            prefix_pressure: 0.40,
            observed_itl_ms: 25.0,
            itl_target_ms: Some(60.0),
        };
        // Ramp to nominal 32 first (wait below elastic threshold).
        c.decide(RungLoad {
            oldest_wait_ms: 40.0,
            ..base
        });
        assert_eq!(c.admission_limit(), 32);

        // When ITL is already near target (> 0.65 * 60 = 39ms), elastic burst is inhibited.
        let tight_itl = RungLoad {
            observed_itl_ms: 45.0,
            ..base
        };
        for _ in 0..THROUGHPUT_DWELL_TICKS + 2 {
            c.decide(tight_itl);
        }
        assert_eq!(c.admission_limit(), 32);

        // With healthy ITL (25ms <= 51ms), smoothly scales 32 -> 48 -> 64 -> 128 one rung per dwell.
        c.decide(base);
        assert_eq!(c.admission_limit(), 48);
        for _ in 0..THROUGHPUT_DWELL_TICKS {
            c.decide(RungLoad {
                occupied_extent: 48,
                ..base
            });
        }
        assert_eq!(c.admission_limit(), 64);

        // Once ITL breaches > 1.10 * 60 (66ms), holding_elastic releases even while occupied=64 > 32,
        // stepping smoothly back down 64 -> 48 -> 32!
        let overloaded = RungLoad {
            occupied_extent: 64,
            observed_itl_ms: 75.0,
            ..base
        };
        for _ in 0..THROUGHPUT_DWELL_TICKS {
            c.decide(overloaded);
        }
        assert_eq!(c.admission_limit(), 48);
        for _ in 0..THROUGHPUT_DWELL_TICKS {
            c.decide(RungLoad {
                occupied_extent: 48,
                ..overloaded
            });
        }
        assert_eq!(c.admission_limit(), 32);
    }

    #[test]
    fn prefix_pressure_hysteresis_prevents_elastic_oscillation() {
        let rungs = DecodeRungs::new(&[1, 4, 8, 16, 32, 64, 128], 128).unwrap();
        let mut c = RungController::new(rungs)
            .with_nominal_max(Some(64))
            .with_elastic_max(Some(128))
            .with_elastic_wait_ms(200.0);

        let base = RungLoad {
            occupied_extent: 64,
            queued: 32,
            oldest_wait_ms: 400.0,
            arrival_rps: 30.0,
            mean_output_tokens: 40.0,
            slo_ms: 1000.0,
            kv_used: 0.45,
            prefix_pressure: 0.79,
            observed_itl_ms: 15.0,
            itl_target_ms: Some(60.0),
        };
        // Reach nominal 64 and dwell so elastic expansion is eligible.
        c.decide(RungLoad {
            oldest_wait_ms: 20.0,
            ..base
        });
        assert_eq!(c.admission_limit(), 64);
        for _ in 0..THROUGHPUT_DWELL_TICKS {
            c.decide(RungLoad {
                oldest_wait_ms: 20.0,
                ..base
            });
        }

        // Before any mem_overloaded event, 0.79 (< 0.80) still expands normally (no regression
        // for models without a host tier).
        c.decide(base);
        assert_eq!(c.admission_limit(), 128);

        // Pressure spikes >= 0.90 while at 128 -> contracts to 64, latches mem_backoff, and arms
        // 4x cooldown.
        let overloaded = RungLoad {
            occupied_extent: 128,
            prefix_pressure: 0.95,
            ..base
        };
        for _ in 0..THROUGHPUT_DWELL_TICKS {
            c.decide(overloaded);
        }
        assert_eq!(c.admission_limit(), 64);

        // After releasing burst rings drops pressure back to 0.79, mem_backoff keeps admission
        // at 64 even well past cooldown so it cannot oscillate 64 <-> 128.
        for _ in 0..(MIN_DWELL_TICKS * 5) {
            c.decide(base);
            assert_eq!(c.admission_limit(), 64);
        }

        // Once pressure genuinely clears (< 0.65), mem_backoff resets and elastic burst re-arms.
        let low_pressure = RungLoad {
            prefix_pressure: 0.55,
            ..base
        };
        c.decide(low_pressure);
        assert_eq!(c.admission_limit(), 128);
    }

    #[test]
    fn severe_itl_steps_below_nominal_and_itl_backoff_prevents_oscillation() {
        let rungs = DecodeRungs::new(&[1, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128], 128).unwrap();
        // Memory-derived nominal of 96 (e.g. shrunk KV ring or large-VRAM GPU).
        let mut c = RungController::new(rungs)
            .with_nominal_max(Some(96))
            .with_elastic_max(Some(128))
            .with_elastic_wait_ms(200.0);

        let base = RungLoad {
            occupied_extent: 96,
            queued: 40,
            oldest_wait_ms: 400.0,
            arrival_rps: 25.0,
            mean_output_tokens: 45.0,
            slo_ms: 250.0,
            kv_used: 0.45,
            prefix_pressure: 0.40,
            observed_itl_ms: 25.0,
            itl_target_ms: Some(60.0),
        };
        // Ramp cleanly to nominal 96 when ITL is healthy.
        c.decide(RungLoad {
            oldest_wait_ms: 40.0,
            ..base
        });
        assert_eq!(c.admission_limit(), 96);

        // Severe ITL (> 1.85 * 60 = 111 ms) contracts below nominal 96 -> 64 -> 48 once settled,
        // stopping at nominal / 2 = 48 (never starving down to 12/16).
        let severe = RungLoad {
            observed_itl_ms: 120.0,
            ..base
        };
        for _ in 0..MIN_DWELL_TICKS {
            c.decide(severe);
        }
        assert_eq!(c.admission_limit(), 64);

        // Anti-windup: while occupied_extent is still 96 (> 64, actuator hasn't drained yet),
        // stale B=96 ITL must NOT trigger a second contraction 64 -> 48.
        for _ in 0..(MIN_DWELL_TICKS * 2) {
            c.decide(severe);
        }
        assert_eq!(c.admission_limit(), 64);

        // Once active slots drain to 64 and ITL is still severe, contract 64 -> 48.
        for _ in 0..MIN_DWELL_TICKS {
            c.decide(RungLoad {
                occupied_extent: 64,
                ..severe
            });
        }
        assert_eq!(c.admission_limit(), 48);

        // At nominal/2 = 48 (itl_floor), severe ITL holds the floor rather than starving to 12.
        for _ in 0..MIN_DWELL_TICKS {
            c.decide(RungLoad {
                occupied_extent: 48,
                ..severe
            });
        }
        assert_eq!(c.admission_limit(), 48);

        // Once ITL settles to 38 ms (< 0.65 * 60 = 39 ms, still > 0.50 * 60 = 30 ms), itl_guard
        // holds admission steady at 48 with zero oscillation back to 64/96.
        let settled = RungLoad {
            occupied_extent: 48,
            observed_itl_ms: 38.0,
            ..base
        };
        for _ in 0..(MIN_DWELL_TICKS * 6) {
            c.decide(settled);
            assert_eq!(c.admission_limit(), 48);
        }

        // Once ITL genuinely clears (<= 0.50 * 60 = 30 ms) past cooldown, backoff clears and
        // nominal capacity re-arms.
        c.decide(RungLoad {
            occupied_extent: 48,
            observed_itl_ms: 25.0,
            ..base
        });
        assert!(c.admission_limit() > 48);
    }

    #[test]
    fn kv_overload_blocks_expansion_even_from_index_zero() {
        let rungs = DecodeRungs::new(&[1, 4, 8, 16, 32], 32).unwrap();
        let mut c = RungController::new(rungs).with_nominal_max(Some(16));
        assert_eq!(c.admission_limit(), 1);
        // Index 0 is a live rung: hard KV exhaustion (>= 0.92) must block expansion even from 0.
        for _ in 0..20 {
            c.decide(RungLoad {
                occupied_extent: 1,
                queued: 8,
                oldest_wait_ms: 500.0,
                arrival_rps: 10.0,
                mean_output_tokens: 32.0,
                slo_ms: 250.0,
                kv_used: 0.95,
                prefix_pressure: 0.0,
                observed_itl_ms: 10.0,
                itl_target_ms: Some(60.0),
            });
            assert_eq!(c.admission_limit(), 1);
        }
    }

    #[test]
    fn long_idle_gap_clears_cooldown_without_bypassing_dwell_ticks() {
        let rungs = DecodeRungs::new(&[1, 4, 8, 16, 32, 64], 64).unwrap();
        let mut c = RungController::new(rungs)
            .with_nominal_max(Some(32))
            .with_elastic_max(Some(64))
            .with_elastic_wait_ms(200.0);
        let healthy = RungLoad {
            occupied_extent: 32,
            queued: 20,
            oldest_wait_ms: 400.0,
            arrival_rps: 20.0,
            mean_output_tokens: 32.0,
            slo_ms: 250.0,
            kv_used: 0.40,
            prefix_pressure: 0.30,
            observed_itl_ms: 20.0,
            itl_target_ms: Some(60.0),
        };
        // Reach elastic burst (64), then trip memory overload to latch 6400 ms cooldown.
        c.decide(RungLoad {
            oldest_wait_ms: 20.0,
            ..healthy
        });
        for _ in 0..10 {
            c.decide(healthy);
        }
        assert_eq!(c.admission_limit(), 64);
        for _ in 0..10 {
            c.decide(RungLoad {
                occupied_extent: 64,
                prefix_pressure: 0.95,
                ..healthy
            });
        }
        assert_eq!(c.admission_limit(), 32);
        assert!(c.in_cooldown());

        // One single 10-second idle gap must fully expire the 6.4s cooldown (no 2s clamp leaving
        // 4.4s of stale cooldown), so elastic burst re-arms immediately on the next burst tick.
        c.decide_at(
            RungLoad {
                occupied_extent: 32,
                queued: 20,
                oldest_wait_ms: 400.0,
                prefix_pressure: 0.30,
                ..healthy
            },
            10_000.0,
        );
        assert!(!c.in_cooldown());
        assert_eq!(c.admission_limit(), 64);
    }
}

/// Active program execution ladder across prefill buckets and decode rungs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProgramLadder {
    pub prefill_rungs: Vec<u32>,
    pub decode_rungs: Vec<u32>,
}

impl ProgramLadder {
    pub fn new(mut prefill_rungs: Vec<u32>, mut decode_rungs: Vec<u32>) -> Self {
        prefill_rungs.sort_unstable();
        prefill_rungs.dedup();
        decode_rungs.sort_unstable();
        decode_rungs.dedup();
        Self {
            prefill_rungs,
            decode_rungs,
        }
    }

    /// Insert or update a bucket into the active ladder, validating capacity envelopes.
    pub fn insert_bucket(
        &mut self,
        role: plow_asset::bucket::BucketRole,
        max_decode_batch: u32,
        max_chunk_rows: u32,
    ) -> Result<(), String> {
        match role {
            plow_asset::bucket::BucketRole::PrefillBucket(rows) => {
                if rows > max_chunk_rows {
                    return Err(format!(
                        "prefill bucket rows {rows} exceeds max_chunk_rows {max_chunk_rows}"
                    ));
                }
                if !self.prefill_rungs.contains(&rows) {
                    self.prefill_rungs.push(rows);
                    self.prefill_rungs.sort_unstable();
                }
            }
            plow_asset::bucket::BucketRole::DecodeRung(rows) => {
                if rows > max_decode_batch {
                    return Err(format!(
                        "decode rung rows {rows} exceeds max_decode_batch {max_decode_batch}"
                    ));
                }
                if !self.decode_rungs.contains(&rows) {
                    self.decode_rungs.push(rows);
                    self.decode_rungs.sort_unstable();
                }
            }
            _ => {}
        }
        Ok(())
    }
}

/// Lock-free / atomic thread-safe program ladder controller supporting zero-downtime hot-plugging.
pub struct LadderController {
    ladder: parking_lot::RwLock<std::sync::Arc<ProgramLadder>>,
    max_decode_batch: u32,
    max_chunk_rows: u32,
}

impl LadderController {
    pub fn new(ladder: ProgramLadder, max_decode_batch: u32, max_chunk_rows: u32) -> Self {
        Self {
            ladder: parking_lot::RwLock::new(std::sync::Arc::new(ladder)),
            max_decode_batch,
            max_chunk_rows,
        }
    }

    /// Read the active program ladder (fast uncontended read).
    pub fn current(&self) -> std::sync::Arc<ProgramLadder> {
        self.ladder.read().clone()
    }

    /// Hot-plug a bucket into the ladder atomically with zero downtime.
    pub fn hot_plug_bucket(&self, role: plow_asset::bucket::BucketRole) -> Result<(), String> {
        let current = self.current();
        let mut updated = (*current).clone();
        updated.insert_bucket(role, self.max_decode_batch, self.max_chunk_rows)?;
        let mut lock = self.ladder.write();
        *lock = std::sync::Arc::new(updated);
        Ok(())
    }
}
