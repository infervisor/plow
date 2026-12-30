//! Online per-tick cost model (`TickCost`), latency targets (`Targets`), and prefill ladder
//! mapping (`Ladder`) shared across the scheduler and serving telemetry.
//!
//! Keeps device-agnostic latency/cost estimation cleanly separated from per-tick candidate
//! selection (`sched::step`, `sched::slo`).

/// Latency targets. Both `None` is the throughput schedule.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Targets {
    pub tbt_ms: Option<f64>,
    pub ttft_ms: Option<f64>,
}

impl Targets {
    pub fn active(&self) -> bool {
        self.tbt_ms.is_some() || self.ttft_ms.is_some()
    }
}

/// The compiled prefill rungs as `(rows, sparse)`, ascending, plus the tail-sparse floor.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Ladder {
    pub rungs: Vec<(u32, bool)>,
    pub tail_sparse_ctx: Option<u32>,
    pub tail_sparse_min_pairs: Option<u32>,
}

impl Ladder {
    /// The bucket the engine plans for a chunk of `rows` whose first row sits at `prior`: the
    /// smallest rung that holds it, or the widest sparse rung when that rung is dense and
    /// `prior` reaches the tail-sparse floor (`serve::engine::retarget_dense_tail`).
    pub fn bucket_for(&self, rows: u32, prior: u32) -> Option<u32> {
        let (width, sparse) = *self.rungs.iter().find(|&&(w, _)| w >= rows)?;
        let wider_sparse = self
            .rungs
            .iter()
            .filter(|&&(w, s)| s && w > width)
            .map(|&(w, _)| w)
            .max();
        match (self.tail_sparse_ctx, wider_sparse) {
            (Some(floor), Some(sparse_w))
                if !sparse
                    && prior >= floor
                    && self
                        .tail_sparse_min_pairs
                        .is_none_or(|p| u64::from(prior) * u64::from(rows) >= u64::from(p)) =>
            {
                Some(sparse_w)
            }
            _ => Some(width),
        }
    }

    pub(crate) fn widest(&self) -> u32 {
        self.rungs.last().map_or(0, |r| r.0)
    }

    pub(crate) fn granule(&self) -> u32 {
        self.rungs.first().map_or(1, |r| r.0.max(1))
    }
}

/// What the planner needs to price a tick.
pub trait CostModel {
    /// One isolated prefill launch of `rows` real rows in `bucket`, first row at `prior`;
    /// `fresh` = the request's first launch (its cursor is built in the same call).
    fn launch_ms(&self, bucket: u32, rows: u32, prior: u32, fresh: bool) -> f64;
    /// The decode pass over `rows` slots; `after_prefill` = it follows a prefill launch.
    fn decode_ms(&self, rows: u32, after_prefill: bool) -> f64;
    /// Tick time outside the launches and the decode pass.
    fn host_ms(&self) -> f64;
    /// What a tick of `class` is planned against: an upper quantile of actual / predicted.
    fn margin(&self, _class: TickClass) -> f64 {
        1.0
    }
}

/// A tick by its riskiest launch, for the planning margin. The tail of the model's error is
/// concentrated in ticks that start a request (its cursor build) or complete one (the token read
/// and the prefix publish); ordinary middle chunks are within a few percent.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub enum TickClass {
    #[default]
    Plain,
    Completing,
    Fresh,
}

/// Streaming quantile with multiplicative, scale-free steps: at equilibrium `P(x > q) = 1 - tau`.
#[derive(Clone, Copy, Debug)]
pub struct Quantile {
    q: f64,
    tau: f64,
    eta: f64,
}

impl Quantile {
    pub fn new(q: f64, tau: f64, eta: f64) -> Self {
        Self { q, tau, eta }
    }

    pub fn observe(&mut self, x: f64) {
        if !(x.is_finite() && x > 0.0) {
            return;
        }
        self.q *= if x > self.q {
            (self.eta * self.tau).exp()
        } else {
            (-self.eta * (1.0 - self.tau)).exp()
        };
    }

    pub fn get(&self) -> f64 {
        self.q
    }
}

/// Recursive least squares with exponential forgetting. The prior is `theta`; the covariance
/// is kept within its initial trace so directions the data never excite (every chunk the same
/// width, say) do not wind up and swing on the first sample that does.
#[derive(Clone, Debug)]
struct Rls<const N: usize> {
    theta: [f64; N],
    p: [[f64; N]; N],
    trace0: f64,
    lambda: f64,
    samples: u64,
}

impl<const N: usize> Rls<N> {
    /// `prior_sd` per coefficient and `noise_sd` of one observation, both in ms.
    fn new(theta: [f64; N], prior_sd: [f64; N], noise_sd: f64, lambda: f64) -> Self {
        let mut p = [[0.0; N]; N];
        for i in 0..N {
            p[i][i] = (prior_sd[i] / noise_sd).powi(2);
        }
        let trace0 = (0..N).map(|i| p[i][i]).sum();
        Self {
            theta,
            p,
            trace0,
            lambda,
            samples: 0,
        }
    }

    fn predict(&self, x: &[f64; N]) -> f64 {
        self.theta.iter().zip(x).map(|(t, x)| t * x).sum()
    }

    fn update(&mut self, x: &[f64; N], y: f64) {
        let mut px = [0.0; N];
        for i in 0..N {
            px[i] = (0..N).map(|j| self.p[i][j] * x[j]).sum();
        }
        let denom = self.lambda + x.iter().zip(&px).map(|(a, b)| a * b).sum::<f64>();
        if !(denom.is_finite() && denom > 0.0 && y.is_finite()) {
            return;
        }
        let err = y - self.predict(x);
        let mut trace = 0.0;
        for i in 0..N {
            let k = px[i] / denom;
            self.theta[i] += k * err;
            for j in 0..N {
                self.p[i][j] = (self.p[i][j] - k * px[j]) / self.lambda;
            }
            trace += self.p[i][i];
        }
        if trace > self.trace0 {
            let s = self.trace0 / trace;
            self.p.iter_mut().flatten().for_each(|v| *v *= s);
        }
        self.samples += 1;
    }

    fn scaled(&self, s: f64) -> Self {
        let mut out = self.clone();
        out.theta.iter_mut().for_each(|t| *t *= s);
        out
    }
}

const LAUNCH_DIM: usize = 5;
const DECODE_DIM: usize = 2;

fn launch_x(rows: u32, prior: u32) -> [f64; LAUNCH_DIM] {
    let r = f64::from(rows) / 8192.0;
    let p = f64::from(prior) / 65536.0;
    [1.0, r, p, r * p, if prior == 0 { 1.0 } else { 0.0 }]
}

fn decode_x(rows: u32) -> [f64; DECODE_DIM] {
    [1.0, f64::from(rows) / 20.0]
}

/// Priors, in ms, over `launch_x`. Online updates replace them within a few samples.
fn launch_prior(bucket: u32) -> [f64; LAUNCH_DIM] {
    match bucket {
        128 => [100.0, 100.0, 650.0, 0.0, 0.0],
        512 => [120.0, 200.0, 1700.0, 0.0, 0.0],
        2048 => [356.0, 106.0, 1056.0, 160.0, 0.0],
        8192 => [150.0, 760.0, 40.0, 0.0, 90.0],
        _ => [60.0, 800.0, 400.0, 0.0, 0.0],
    }
}
const LAUNCH_PRIOR_SD: [f64; LAUNCH_DIM] = [200.0, 600.0, 600.0, 600.0, 300.0];
const DECODE_PRIOR: [[f64; DECODE_DIM]; 2] = [[92.8, 7.7], [114.6, 4.3]];
const DECODE_PRIOR_SD: [f64; DECODE_DIM] = [50.0, 50.0];

/// Online per-tick cost predictor: one RLS model per prefill bucket over
/// `[1, rows, prior, rows * prior, first chunk]`, one per decode pass kind (after a prefill
/// launch, or decode-only) over `[1, rows]`, an EWMA of a fresh request's cursor overhead,
/// and a winsorised EWMA of the host remainder.
///
/// A model with no samples yet predicts its prior scaled by how fast this engine's decode-only
/// pass is relative to the prior's (`speed`), so a faster engine or a truncated packet starts
/// near its own scale; its first sample starts from that scaled prior.
#[derive(Clone, Debug)]
pub struct TickCost {
    launches: Vec<(u32, Rls<LAUNCH_DIM>)>,
    decode: [Rls<DECODE_DIM>; 2],
    fresh_ms: f64,
    host_ms: f64,
    /// p90 of actual / predicted tick, per [`TickClass`]; fresh ticks are rare, so step faster.
    margins: [Quantile; 3],
}

impl Default for TickCost {
    fn default() -> Self {
        let decode = |i: usize| Rls::new(DECODE_PRIOR[i], DECODE_PRIOR_SD, 10.0, 0.98);
        let q = |eta| Quantile::new(1.0, 0.9, eta);
        Self {
            launches: Vec::new(),
            decode: [decode(0), decode(1)],
            fresh_ms: 0.0,
            host_ms: 0.0,
            margins: [q(0.1), q(0.1), q(0.3)],
        }
    }
}

impl TickCost {
    /// This engine's decode pass relative to the prior's, from whichever pass kind has samples.
    fn speed(&self) -> f64 {
        let Some(i) = [0, 1].into_iter().find(|&i| self.decode[i].samples > 0) else {
            return 1.0;
        };
        let x = decode_x(20);
        let prior = DECODE_PRIOR[i][0] * x[0] + DECODE_PRIOR[i][1] * x[1];
        (self.decode[i].predict(&x) / prior).clamp(0.01, 100.0)
    }

    fn launch_model(&self, bucket: u32) -> Option<&Rls<LAUNCH_DIM>> {
        self.launches
            .iter()
            .find(|(b, _)| *b == bucket)
            .map(|(_, m)| m)
    }

    pub fn observe_launch(&mut self, bucket: u32, rows: u32, prior: u32, fresh: bool, ms: f64) {
        if fresh {
            let chunk = self.launch_ms(bucket, rows, prior, false);
            let extra = (ms - chunk).max(0.0);
            self.fresh_ms = 0.8 * self.fresh_ms + 0.2 * extra;
            return;
        }
        let speed = self.speed();
        let i = match self.launches.iter().position(|(b, _)| *b == bucket) {
            Some(i) => i,
            None => {
                let prior_model = Rls::new(launch_prior(bucket), LAUNCH_PRIOR_SD, 50.0, 0.99);
                self.launches.push((bucket, prior_model.scaled(speed)));
                self.launches.len() - 1
            }
        };
        self.launches[i].1.update(&launch_x(rows, prior), ms);
    }

    pub fn observe_decode(&mut self, rows: u32, after_prefill: bool, ms: f64) {
        let i = usize::from(after_prefill);
        if after_prefill && self.decode[1].samples == 0 {
            self.decode[1] =
                Rls::new(DECODE_PRIOR[1], DECODE_PRIOR_SD, 10.0, 0.98).scaled(self.speed());
        }
        self.decode[i].update(&decode_x(rows), ms);
    }

    /// One planned tick of `class` ran `ratio` times its (raw) prediction.
    pub fn observe_margin(&mut self, class: TickClass, ratio: f64) {
        self.margins[class as usize].observe(ratio);
    }

    pub fn observe_host(&mut self, ms: f64) {
        let capped = ms.max(0.0).min(3.0 * self.host_ms + 5.0);
        self.host_ms = 0.9 * self.host_ms + 0.1 * capped;
    }
}

impl CostModel for TickCost {
    fn launch_ms(&self, bucket: u32, rows: u32, prior: u32, fresh: bool) -> f64 {
        let x = launch_x(rows, prior);
        let chunk = match self.launch_model(bucket) {
            Some(m) => m.predict(&x),
            None => {
                let p = launch_prior(bucket);
                self.speed() * p.iter().zip(&x).map(|(a, b)| a * b).sum::<f64>()
            }
        };
        chunk.max(0.0) + if fresh { self.fresh_ms } else { 0.0 }
    }

    fn decode_ms(&self, rows: u32, after_prefill: bool) -> f64 {
        let i = usize::from(after_prefill);
        let x = decode_x(rows);
        let m = &self.decode[i];
        if i == 1 && m.samples == 0 {
            return m.predict(&x) * self.speed();
        }
        m.predict(&x).max(0.0)
    }

    fn host_ms(&self) -> f64 {
        self.host_ms
    }

    fn margin(&self, class: TickClass) -> f64 {
        self.margins[class as usize].get().clamp(0.8, 4.0)
    }
}

/// The chunk an isolated launch actually ran: its bucket's rows, first row, real rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ran {
    pub bucket: u32,
    pub c0: u32,
    pub clen: u32,
}

/// Why a tick's prefill looks the way it does (for the tick log).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SloOutcome {
    /// Prefill budget the target left this tick (ms); infinite when no target binds.
    pub budget_ms: f64,
    /// Predicted tick: launches + decode pass + host (ms).
    pub predicted_ms: f64,
    /// The progress rule ran this tick's chunk.
    pub progress: bool,
    /// The progress rule's `K` when it applied this tick.
    pub k: u32,
    /// The tick's class and the margin it was planned against.
    pub class: TickClass,
    pub margin: f64,
}

/// Per-dispatcher SLO state carried across ticks.
#[derive(Clone, Debug, Default)]
pub struct SloState {
    pub cost: TickCost,
    /// Consecutive decode-only ticks the progress rule has spent while prefill waited.
    pub skipped: u32,
    /// The engine's prefill ladder, read once.
    pub ladder: Option<Ladder>,
    /// The last plan's outcome, until its tick is observed.
    pub last: Option<SloOutcome>,
}

/// Whether one request met each target: TTFT, and its mean inter-token time (TPOT) against the
/// TBT target. An unset target is met.
pub fn attained(targets: Targets, ttft_ms: f64, tpot_ms: f64) -> (bool, bool) {
    (
        targets.ttft_ms.is_none_or(|t| ttft_ms <= t),
        targets.tbt_ms.is_none_or(|t| tpot_ms <= t),
    )
}

/// Seconds a per-launch and per-decode-pass saving removes from a recorded run: the yardstick
/// the review log applies by hand. `ticks` = `(prefill launches, decode rows)` per recorded tick.
pub fn seconds_removed(ticks: &[(u32, u32)], per_launch_ms: f64, per_decode_ms: f64) -> f64 {
    ticks
        .iter()
        .map(|&(launches, decode_rows)| {
            f64::from(launches) * per_launch_ms + if decode_rows > 0 { per_decode_ms } else { 0.0 }
        })
        .sum::<f64>()
        / 1e3
}
