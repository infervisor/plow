# Runtime Host Path & Dispatch Loop

Operational summary of the `plowrt` host scheduling and dispatch pipeline. For the complete
design, memory-tier equations, control phases, cross-model/hardware matrix, and formal invariants,
see **[32 — Host Runtime Scheduler](../arch/32-host-scheduler.md)**.

---

## 1. Request Lifecycle & Pipeline Stages

```
Ingress (HTTP/UDS) → CodelQueueGuard → Waiting Queue (FairQueue + cache_first + KvBudget)
                   → per-engine PolicyState + RungController::decide_at
                   → sched::step::plan (decode-first + prefill packing + token-batch riders)
                   → Hardware Queue (CUDA / HSA / CPU) → Token Commit → SSE Streaming
```

1. **Ingress & Overload Guard:** HTTP/UDS server tokenizes the prompt and checks `CodelQueueGuard`
   (open-loop 429 shedding only when `live + queued > capacity` and wait stays above
   `max(24 * slo_ms, 6000 ms)` for 2 s).
2. **Admission & Memory Budgeting:**
   * `GpuMemoryBudget::auto_nominal_slots()` bounds hybrid sliding-ring Tier-1 concurrency to
     `<= 20%` of usable VRAM so `>= 80%` stays hot for the Tier-2 prefix cache regardless of host
     overflow capacity.
   * `KvBudget` checks dynamic row capacity (`kv_used`) before seating a waiting request, with
     `cache_first` prefix-hit prioritization under `HighConcurrency`.
3. **Decode-Rung Control (`RungController::decide_at`):**
   * Selects `admission_limit` from the packet's compiled `DecodeRungs` ladder via five unified
     phases using wall-clock dwell/cooldown timers (`200 ms` / `1600 ms` / `6400 ms`) and
     churn-aware `KvStore::device_pressure()` (`PressureGuard` + `ItlTracker`), monotonic elastic
     drain, contraction with actuator-settling anti-windup (`occupied_extent <= width(target)`),
     unified expansion (`can_expand_to`), and idle `LowLoad` narrowing.
4. **Step Planning & Dispatch (`sched::step::plan`):**
   * Admits live decode rows first, schedules prefill spans shortest-remaining-first with aging
     (`shortest_first_key`), packs into compiled prefill buckets (carrying decode riders on unified
     token-batch backends), and submits directly to CUDA/HSA/CPU queues.
5. **Token Commit & Streaming:** Reads generated tokens, updates `ItlTracker` and `RungStat`
   (excluding prefill ticks from decode service EWMAs), and streams SSE chunks.

---

## 2. Stability Invariants & Verification

* **Monotonic Burst Draining:** When `queued == 0`, `admission_limit` contracts monotonically along
  `max(covering(occupied_extent), nominal)`.
* **Nominal Steady-State Floor:** Saturated demand holds `>= nominal` unless ITL-constrained.
* **Actuator-Settling Anti-Windup & Symmetric ITL Floor:** Severe ITL (`> 1.85x` target) contracts
  only once `occupied_extent <= width(target)` and stops at `itl_floor = max(min_seat, nominal / 2)`,
  which also bounds cold-start expansion under ITL pressure so long-context or slower GPUs never
  starve at width 1–2.
* **Formal & DST checks:** Run CPU DST + Lean verification via
  `cargo test -p plowrt --features cuda,hsa,hf-tokenizer --lib -- sched::rungs sched::sim_tests memory::budget`
  and `scripts/lean_correctness_ci.sh` (`kv_budget.v1`, `mux_sched.v1`).

---

## 3. Telemetry & Profiling

* Enable fine-grained step timing: `PLOW_TICK_LOG=1` or `PLOW_TRACE_RAW=1`.
* Key Prometheus gauges/counters: `plowrt_decode_rung_admission`, `plowrt_decode_rung_switches_total`,
  `plowrt_decode_occupied_extent`, `plowrt_kv_used_milli`, `plowrt_shed_queue_total`.
* Audit scheduling gaps and waterfall breakdown: `scripts/bench/waterfall.py <plow-res> <peer-res>`.
