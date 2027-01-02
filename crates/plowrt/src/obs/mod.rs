//! §K Profiling & telemetry — per-SM/per-task timing + aggregate metrics.

pub mod bucket;
pub mod dstep;
pub mod host;
pub mod logwriter;
pub mod pfx;
pub mod pfx_trace;
pub mod serving;
pub mod tick;
pub mod trace;
pub mod ttft;

use std::sync::atomic::{AtomicU64, Ordering};

/// Aggregate runtime metrics, exported as Prometheus text on `/metrics`. Cheap
/// atomic counters; always on (per-task tracing in [`trace`] is sampled/toggled).
#[derive(Default)]
pub struct Metrics {
    pub serving: serving::ServingMetrics,
    /// Launch row demand against the packet's capacities; shared with the engine and the codec.
    pub buckets: std::sync::Arc<bucket::BucketDemand>,
    pub requests: AtomicU64,
    pub tokens: AtomicU64,
    /// Requests refused before or during service: capacity (no free slot),
    /// empty prompt, prompt at/over `max_ctx`, position past `max_ctx`.
    ///
    /// DISTINCT from [`Metrics::admit_shed`], which is the admission
    /// controller dropping live slots because predicted wait exceeded the SLO.
    /// Both end as a 429; conflating them hides which pressure caused it.
    pub rejected: AtomicU64,
    /// Requests accepted by the HTTP path but not yet moved into engine slots.
    pub queued_requests: AtomicU64,
    /// Seated requests still waiting for their first token (prefill backlog), at the
    /// dispatcher's last loop top.
    pub prefill_waiting: AtomicU64,
    /// Requests refused with 429 under CoDel overload backpressure.
    pub shed_queue: AtomicU64,
    /// λ and ρ scaled ×1000 (atomics are integer; f64 read back on export).
    /// ρ here is the QUEUEING utilization λ/μ from `sched::admission`, not a
    /// memory or SM occupancy figure — see `LoadEstimator::utilization`.
    pub lambda_milli: AtomicU64,
    pub util_milli: AtomicU64,

    /// §I Bucket muxer: sum-of-batch-sizes and count of batches formed. Their
    /// ratio is the mean batch size actually run (queue-aware, not per-request).
    pub batch_size_sum: AtomicU64,
    pub batch_count: AtomicU64,
    /// Adaptive batch-formation hold: sum-of-hold-ms and count of holds taken.
    pub hold_ms_sum: AtomicU64,
    pub hold_count: AtomicU64,
    /// Requests shed by admission (predicted wait > SLO or memory OOM).
    pub admit_shed: AtomicU64,
    /// Decode-ladder state. Zero means the model has no compiled ladder.
    pub decode_rung_actual: AtomicU64,
    pub decode_rung_admission: AtomicU64,
    pub decode_occupied_extent: AtomicU64,
    pub decode_rung_switches: AtomicU64,
    /// Serving objective class in force under `auto`: 0 latency rules, 1 throughput rules.
    pub serve_mode: AtomicU64,
    pub serve_mode_switches: AtomicU64,
    /// Packed prefill rows per launch while requests decode (0: no packed prefill).
    pub prefill_launch_rows: AtomicU64,
    /// Admissions cache-aware ordering seated ahead of the queue head.
    pub cache_first_admissions: AtomicU64,
    /// A fatal device fault poisoned this model's engine; `/health` answers 503.
    pub engine_dead: std::sync::atomic::AtomicBool,
    /// Occupied engine slots at the dispatcher's last loop top.
    pub slots_active: AtomicU64,
    /// Admissions the KV budget held back (memory, not slots).
    pub kv_budget_denials: AtomicU64,
    /// Prompts prefilled again because a shared run had no room for all their rows, or computed NaN.
    pub prefill_restarts: AtomicU64,
    /// Runs of the widest prefill that had no room for all their rows.
    pub prefill_refused_runs: AtomicU64,
    /// Requests that ended because the model's values for them became NaN.
    pub nan_requests: AtomicU64,
    /// Decode steps that ran again because their batch needed more experts than the program has.
    pub decode_reruns: AtomicU64,
    /// Prompts that went on from a kept beginning.
    pub prefix_store_hits: AtomicU64,
    /// Prompt tokens they did not prefill.
    pub prefix_store_tokens: AtomicU64,
    /// Beginnings kept.
    pub prefix_store_saved: AtomicU64,
    /// Kept beginnings that made room for another.
    pub prefix_store_replaced: AtomicU64,
    /// Engine slots the dispatcher can seat (set once at spawn); the DP router's load divisor.
    pub slots_capacity: AtomicU64,
    /// Admitted sequences' reserved KV rows over the KV budget, ×1000 (0 without a budget).
    pub kv_used_milli: AtomicU64,
    /// The co-tenant KV cap admission applies and what the seated sequences reserve, under one
    /// lock: the manager reads reservations and installs caps between two admissions.
    pub kv_share: parking_lot::Mutex<KvShareCell>,
}

/// See [`Metrics::kv_share`].
#[derive(Default, Debug)]
pub struct KvShareCell {
    /// Admission budget cap while co-resident (`None`: the engine's own budget).
    pub cap: Option<u64>,
    /// KV bytes the seated sequences reserve, as of the last admission or budget refresh.
    pub reserved: u64,
}

impl Metrics {
    pub fn accumulate_counters(&self, other: &Self) {
        self.requests
            .fetch_add(other.requests.load(Ordering::Relaxed), Ordering::Relaxed);
        self.tokens
            .fetch_add(other.tokens.load(Ordering::Relaxed), Ordering::Relaxed);
        self.rejected
            .fetch_add(other.rejected.load(Ordering::Relaxed), Ordering::Relaxed);
        self.batch_size_sum.fetch_add(
            other.batch_size_sum.load(Ordering::Relaxed),
            Ordering::Relaxed,
        );
        self.batch_count
            .fetch_add(other.batch_count.load(Ordering::Relaxed), Ordering::Relaxed);
        self.hold_ms_sum
            .fetch_add(other.hold_ms_sum.load(Ordering::Relaxed), Ordering::Relaxed);
        self.hold_count
            .fetch_add(other.hold_count.load(Ordering::Relaxed), Ordering::Relaxed);
        self.admit_shed
            .fetch_add(other.admit_shed.load(Ordering::Relaxed), Ordering::Relaxed);
        self.decode_rung_switches.fetch_add(
            other.decode_rung_switches.load(Ordering::Relaxed),
            Ordering::Relaxed,
        );
        self.serve_mode_switches.fetch_add(
            other.serve_mode_switches.load(Ordering::Relaxed),
            Ordering::Relaxed,
        );
        self.cache_first_admissions.fetch_add(
            other.cache_first_admissions.load(Ordering::Relaxed),
            Ordering::Relaxed,
        );
        self.kv_budget_denials.fetch_add(
            other.kv_budget_denials.load(Ordering::Relaxed),
            Ordering::Relaxed,
        );
        self.decode_reruns.fetch_add(
            other.decode_reruns.load(Ordering::Relaxed),
            Ordering::Relaxed,
        );
        self.prefix_store_hits.fetch_add(
            other.prefix_store_hits.load(Ordering::Relaxed),
            Ordering::Relaxed,
        );
        self.prefix_store_tokens.fetch_add(
            other.prefix_store_tokens.load(Ordering::Relaxed),
            Ordering::Relaxed,
        );
        self.prefix_store_saved.fetch_add(
            other.prefix_store_saved.load(Ordering::Relaxed),
            Ordering::Relaxed,
        );
        self.prefix_store_replaced.fetch_add(
            other.prefix_store_replaced.load(Ordering::Relaxed),
            Ordering::Relaxed,
        );
        self.prefill_restarts.fetch_add(
            other.prefill_restarts.load(Ordering::Relaxed),
            Ordering::Relaxed,
        );
        self.prefill_refused_runs.fetch_add(
            other.prefill_refused_runs.load(Ordering::Relaxed),
            Ordering::Relaxed,
        );
        self.nan_requests.fetch_add(
            other.nan_requests.load(Ordering::Relaxed),
            Ordering::Relaxed,
        );
        self.shed_queue
            .fetch_add(other.shed_queue.load(Ordering::Relaxed), Ordering::Relaxed);
    }

    pub fn accumulate(&self, other: &Self) {
        self.accumulate_counters(other);
        self.slots_active.fetch_add(
            other.slots_active.load(Ordering::Relaxed),
            Ordering::Relaxed,
        );
        self.slots_capacity.fetch_add(
            other.slots_capacity.load(Ordering::Relaxed),
            Ordering::Relaxed,
        );
        self.kv_used_milli.fetch_max(
            other.kv_used_milli.load(Ordering::Relaxed),
            Ordering::Relaxed,
        );
        self.queued_requests.fetch_add(
            other.queued_requests.load(Ordering::Relaxed),
            Ordering::Relaxed,
        );
        self.prefill_waiting.fetch_add(
            other.prefill_waiting.load(Ordering::Relaxed),
            Ordering::Relaxed,
        );
        self.lambda_milli.fetch_add(
            other.lambda_milli.load(Ordering::Relaxed),
            Ordering::Relaxed,
        );
        self.util_milli
            .fetch_add(other.util_milli.load(Ordering::Relaxed), Ordering::Relaxed);
        self.decode_rung_actual.fetch_max(
            other.decode_rung_actual.load(Ordering::Relaxed),
            Ordering::Relaxed,
        );
        self.decode_rung_admission.fetch_max(
            other.decode_rung_admission.load(Ordering::Relaxed),
            Ordering::Relaxed,
        );
        self.decode_occupied_extent.fetch_max(
            other.decode_occupied_extent.load(Ordering::Relaxed),
            Ordering::Relaxed,
        );
        self.serve_mode
            .fetch_max(other.serve_mode.load(Ordering::Relaxed), Ordering::Relaxed);
        self.prefill_launch_rows.fetch_max(
            other.prefill_launch_rows.load(Ordering::Relaxed),
            Ordering::Relaxed,
        );
    }

    #[inline]
    pub fn inc(counter: &AtomicU64) {
        counter.fetch_add(1, Ordering::Relaxed);
    }

    #[inline]
    pub fn add(counter: &AtomicU64, v: u64) {
        counter.fetch_add(v, Ordering::Relaxed);
    }

    /// Render Prometheus exposition text.
    ///
    /// # The two means are LIFETIME means, and the sums are exported beside them
    ///
    /// `batch_size_mean` and `hold_ms_mean` divide by the count since process
    /// start, so after a few hours of serving they are dominated by history and
    /// stop responding to a behaviour change. They are kept because dashboards
    /// read them, but the `_sum`/`_count` pairs are what a scraper should use:
    /// `rate(plowrt_batch_size_sum[5m]) / rate(plowrt_batch_count_total[5m])`
    /// is a WINDOWED mean and is the number anyone actually wants.
    ///
    /// Exporting the components also removes a second, quieter defect: each
    /// counter is an independent relaxed load, so a numerator read after an
    /// update and a denominator read before one could produce a ratio above the
    /// true maximum batch size. A scraper dividing two counters it sampled
    /// together does not have that problem.
    ///
    /// # HELP/TYPE
    ///
    /// Emitted, because without them every series scrapes as UNTYPED: `rate()`
    /// still works but tooling loses the counter/gauge distinction, and a
    /// `_total` suffix on an untyped series is exactly what exposition linters
    /// flag.
    pub fn to_prometheus(&self) -> String {
        let g = |a: &AtomicU64| a.load(Ordering::Relaxed);
        let mean = |s: u64, n: u64| if n == 0 { 0.0 } else { s as f64 / n as f64 };
        let (bs, bc) = (g(&self.batch_size_sum), g(&self.batch_count));
        let (hs, hc) = (g(&self.hold_ms_sum), g(&self.hold_count));
        format!(
            "# HELP plowrt_requests_total Requests submitted to dispatchers or the direct reference API.\n\
             # TYPE plowrt_requests_total counter\n\
             plowrt_requests_total {}\n\
             # HELP plowrt_tokens_total Tokens generated by model dispatchers.\n\
             # TYPE plowrt_tokens_total counter\n\
             plowrt_tokens_total {}\n\
             # HELP plowrt_rejected_total Requests refused: full queue, capacity, invalid prompt, or max_ctx.\n\
             # TYPE plowrt_rejected_total counter\n\
             plowrt_rejected_total {}\n\
             # HELP plowrt_queued_requests Requests waiting outside engine slots.\n\
             # TYPE plowrt_queued_requests gauge\n\
             plowrt_queued_requests {}\n\
             # HELP plowrt_prefill_waiting Seated requests still waiting for their first token.\n\
             # TYPE plowrt_prefill_waiting gauge\n\
             plowrt_prefill_waiting {}\n\
             # HELP plowrt_shed_queue_total Requests refused with 429 under CoDel overload backpressure.\n\
             # TYPE plowrt_shed_queue_total counter\n\
             plowrt_shed_queue_total {}\n\
             # HELP plowrt_admit_shed_total Live slots dropped by admission (predicted wait over SLO).\n\
             # TYPE plowrt_admit_shed_total counter\n\
             plowrt_admit_shed_total {}\n\
             # HELP plowrt_arrival_rate EWMA arrival rate lambda, requests/s.\n\
             # TYPE plowrt_arrival_rate gauge\n\
             plowrt_arrival_rate {:.3}\n\
             # HELP plowrt_utilization Queueing utilization rho = lambda/mu. NOT memory or SM occupancy.\n\
             # TYPE plowrt_utilization gauge\n\
             plowrt_utilization {:.3}\n\
             # HELP plowrt_batch_size_sum Sum of formed batch sizes; divide by batch_count for a windowed mean.\n\
             # TYPE plowrt_batch_size_sum counter\n\
             plowrt_batch_size_sum {}\n\
             # HELP plowrt_batch_count_total Batches formed.\n\
             # TYPE plowrt_batch_count_total counter\n\
             plowrt_batch_count_total {}\n\
             # HELP plowrt_batch_size_mean Lifetime mean batch size; prefer rate(sum)/rate(count).\n\
             # TYPE plowrt_batch_size_mean gauge\n\
             plowrt_batch_size_mean {:.3}\n\
             # HELP plowrt_hold_ms_sum Sum of batch-formation hold, ms.\n\
             # TYPE plowrt_hold_ms_sum counter\n\
             plowrt_hold_ms_sum {}\n\
             # HELP plowrt_hold_count_total Holds taken.\n\
             # TYPE plowrt_hold_count_total counter\n\
             plowrt_hold_count_total {}\n\
             # HELP plowrt_hold_ms_mean Lifetime mean hold; prefer rate(sum)/rate(count).\n\
             # TYPE plowrt_hold_ms_mean gauge\n\
             plowrt_hold_ms_mean {:.3}\n\
             # HELP plowrt_decode_rung_actual Decode width selected by occupied slot extent; zero means no ladder.\n\
             # TYPE plowrt_decode_rung_actual gauge\n\
             plowrt_decode_rung_actual {}\n\
             # HELP plowrt_decode_rung_admission Maximum slot prefix open to new admissions; zero means no ladder.\n\
             # TYPE plowrt_decode_rung_admission gauge\n\
             plowrt_decode_rung_admission {}\n\
             # HELP plowrt_decode_occupied_extent Highest occupied slot plus one; zero means no ladder.\n\
             # TYPE plowrt_decode_occupied_extent gauge\n\
             plowrt_decode_occupied_extent {}\n\
             # HELP plowrt_decode_rung_switches_total Decode admission-rung changes.\n\
             # TYPE plowrt_decode_rung_switches_total counter\n\
             plowrt_decode_rung_switches_total {}\n\
             # HELP plowrt_serve_mode Serving objective class in force: 0 latency rules, 1 throughput rules.\n\
             # TYPE plowrt_serve_mode gauge\n\
             plowrt_serve_mode {}\n\
             # HELP plowrt_serve_mode_switches_total Serving objective class switches under auto.\n\
             # TYPE plowrt_serve_mode_switches_total counter\n\
             plowrt_serve_mode_switches_total {}\n\
             # HELP plowrt_prefill_launch_rows Packed prefill rows per launch while requests decode; zero means no packed prefill.\n\
             # TYPE plowrt_prefill_launch_rows gauge\n\
             plowrt_prefill_launch_rows {}\n\
             # HELP plowrt_cache_first_admissions_total Admissions seated ahead of the queue head for their cached prefix.\n\
             # TYPE plowrt_cache_first_admissions_total counter\n\
             plowrt_cache_first_admissions_total {}\n\
             # HELP plowrt_slots_active Occupied engine slots at the dispatcher's last loop top.\n\
             # TYPE plowrt_slots_active gauge\n\
             plowrt_slots_active {}\n\
             # HELP plowrt_slots_capacity Engine slots the dispatcher can seat.\n\
             # TYPE plowrt_slots_capacity gauge\n\
             plowrt_slots_capacity {}\n\
             # HELP plowrt_kv_budget_denials_total Admissions held back by the KV budget (memory, not slots).\n\
             # TYPE plowrt_kv_budget_denials_total counter\n\
             plowrt_kv_budget_denials_total {}\n\
             # HELP plowrt_prefill_restarts_total Prompts prefilled again because a shared run had no room for all their rows, or computed NaN.\n\
             # TYPE plowrt_prefill_restarts_total counter\n\
             plowrt_prefill_restarts_total {}\n\
             # HELP plowrt_prefill_refused_runs_total Runs of the widest prefill that had no room for all their rows.\n\
             # TYPE plowrt_prefill_refused_runs_total counter\n\
             plowrt_prefill_refused_runs_total {}\n\
             # HELP plowrt_nan_requests_total Requests that ended because the model's values for them became NaN.\n\
             # TYPE plowrt_nan_requests_total counter\n\
             plowrt_nan_requests_total {}\n\
             # HELP plowrt_decode_reruns_total Decode steps run again because their batch needed more experts than the program has.\n\
             # TYPE plowrt_decode_reruns_total counter\n\
             plowrt_decode_reruns_total {}\n\
             # HELP plowrt_prefix_store_hits_total Prompts that went on from a kept beginning.\n\
             # TYPE plowrt_prefix_store_hits_total counter\n\
             plowrt_prefix_store_hits_total {}\n\
             # HELP plowrt_prefix_store_tokens_total Prompt tokens they did not prefill.\n\
             # TYPE plowrt_prefix_store_tokens_total counter\n\
             plowrt_prefix_store_tokens_total {}\n\
             # HELP plowrt_prefix_store_saved_total Beginnings kept.\n\
             # TYPE plowrt_prefix_store_saved_total counter\n\
             plowrt_prefix_store_saved_total {}\n\
             # HELP plowrt_prefix_store_replaced_total Kept beginnings that made room for another.\n\
             # TYPE plowrt_prefix_store_replaced_total counter\n\
             plowrt_prefix_store_replaced_total {}\n\
             # HELP plowrt_kv_used Admitted sequences' reserved KV rows over the KV budget; zero without a budget.\n\
             # TYPE plowrt_kv_used gauge\n\
             plowrt_kv_used {:.3}\n",
            g(&self.requests),
            g(&self.tokens),
            g(&self.rejected),
            g(&self.queued_requests),
            g(&self.prefill_waiting),
            g(&self.shed_queue),
            g(&self.admit_shed),
            g(&self.lambda_milli) as f64 / 1000.0,
            g(&self.util_milli) as f64 / 1000.0,
            bs,
            bc,
            mean(bs, bc),
            hs,
            hc,
            mean(hs, hc),
            g(&self.decode_rung_actual),
            g(&self.decode_rung_admission),
            g(&self.decode_occupied_extent),
            g(&self.decode_rung_switches),
            g(&self.serve_mode),
            g(&self.serve_mode_switches),
            g(&self.prefill_launch_rows),
            g(&self.cache_first_admissions),
            g(&self.slots_active),
            g(&self.slots_capacity),
            g(&self.kv_budget_denials),
            g(&self.prefill_restarts),
            g(&self.prefill_refused_runs),
            g(&self.nan_requests),
            g(&self.decode_reruns),
            g(&self.prefix_store_hits),
            g(&self.prefix_store_tokens),
            g(&self.prefix_store_saved),
            g(&self.prefix_store_replaced),
            g(&self.kv_used_milli) as f64 / 1000.0,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// EVERY EXPORTED SERIES MUST HAVE A WRITER SOMEWHERE IN THE CRATE.
    ///
    /// This is the check that was missing. Four metrics shipped exported and
    /// never incremented — `plowrt_rejected_total`, `plowrt_deadlocks_total`,
    /// `plowrt_kv_preemptions_total` and `plowrt_arrival_rate` — so they read a
    /// hard zero forever. Three of those describe FAILURE conditions, and a
    /// monitoring system reading zero concludes the failure is not happening;
    /// that is worse than not exporting them, because absence prompts a question
    /// and a confident zero does not.
    ///
    /// `deadlocks` and `kv_preemptions` were DELETED rather than wired: there is
    /// no deadlock detector anywhere in the crate, and `Reclaim::Preempt` is
    /// unreachable from the serving path (`memory/streamer.rs` defines it; no
    /// `serve/` or `exec/` caller reaches it). A metric for a subsystem that
    /// does not exist cannot be fixed by incrementing it somewhere.
    ///
    /// Greps the source rather than exercising the server because the failure
    /// is a MISSING call, and only a whole-crate search can see one.
    #[test]
    fn every_exported_metric_has_a_writer() {
        let text = Metrics::default().to_prometheus();
        let exported: Vec<&str> = text
            .lines()
            .filter(|l| !l.starts_with('#'))
            .filter_map(|l| l.split_whitespace().next())
            .collect();
        assert!(
            exported.len() >= 10,
            "expected the full series set, got {exported:?}"
        );

        // Field name for each series: strip the prefix and the Prometheus
        // `_total` suffix, which the field does not carry.
        let src = {
            let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
            let mut acc = String::new();
            let mut stack = vec![dir];
            while let Some(d) = stack.pop() {
                for e in std::fs::read_dir(&d).expect("read src") {
                    let p = e.expect("entry").path();
                    if p.is_dir() {
                        stack.push(p);
                    } else if p.extension().is_some_and(|x| x == "rs") && !p.ends_with("obs/mod.rs")
                    {
                        acc.push_str(&std::fs::read_to_string(&p).unwrap_or_default());
                    }
                }
            }
            acc
        };

        let mut dead = Vec::new();
        for series in &exported {
            let field = series
                .trim_start_matches("plowrt_")
                .trim_end_matches("_total");
            // The two `_mean` series are DERIVED from a sum and a count; their
            // components are exported beside them and are what gets written.
            if field.ends_with("_mean") {
                continue;
            }
            // `arrival_rate` and `utilization` are stored scaled x1000.
            let candidates = [
                format!("metrics.{field}"),
                format!(".{field},"),
                format!(".{field}\n"),
                match field {
                    "arrival_rate" => "lambda_milli".into(),
                    "utilization" => "util_milli".into(),
                    _ => format!("{field}_milli"),
                },
            ];
            if !candidates.iter().any(|c| src.contains(c.as_str())) {
                dead.push(*series);
            }
        }
        assert!(
            dead.is_empty(),
            "exported but never written — these read a permanent 0 and lie to a scraper: {dead:?}"
        );
    }
}
