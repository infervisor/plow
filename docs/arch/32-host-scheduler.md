# 32 — Host Runtime Scheduler

> The compiler ([03 — Scheduler](03-scheduler.md)) statically schedules tiles inside each compiled
> `.pkt` program. The host runtime scheduler in `plowrt` governs execution **across** those
> compiled programs: it partitions device memory into non-overlapping tiers, adapts active decode
> concurrency over compiled rung ladders, arbitrates prefill versus decode every tick, isolates
> per-engine serving objectives, and applies overload backpressure with zero hot-path allocations.

---

## 1. Control Hierarchy and Module Map

The host scheduler decomposes into four timescales, each owned by a dedicated abstraction:

| Timescale | Abstraction | Module | Responsibility |
|---|---|---|---|
| **Load time** | `GpuMemoryBudget` | [`crates/plowrt/src/memory/budget.rs`](../../crates/plowrt/src/memory/budget.rs) | Partitions post-load device memory into static, nominal working-set, prefix-cache, and burst tiers; derives `auto_nominal_slots`. |
| **Seconds** | `RungController`, `PressureGuard`, `ItlTracker` | [`crates/plowrt/src/sched/rungs.rs`](../../crates/plowrt/src/sched/rungs.rs) | Selects `admission_limit` over the compiled `DecodeRungs` ladder under wall-clock dwell/cooldown and memory/ITL pressure. |
| **Seconds** | `PolicyState` | [`crates/plowrt/src/serve/policy.rs`](../../crates/plowrt/src/serve/policy.rs) | Per-engine `Realtime` / `HighConcurrency` objective class and prefill launch-width state machine (no process-global cross-talk). |
| **Seconds** | `BurstPacer`, `CodelQueueGuard` | [`crates/plowrt/src/serve/mux/admission.rs`](../../crates/plowrt/src/serve/mux/admission.rs) | Paced admission, replica overflow and sustained overload protection. |
| **Per tick** | `sched::step::plan`, `sched::slo`, `sched::tick_cost`, `KvBudget`, `FairQueue` | [`crates/plowrt/src/sched/step.rs`](../../crates/plowrt/src/sched/step.rs), [`slo.rs`](../../crates/plowrt/src/sched/slo.rs), [`tick_cost.rs`](../../crates/plowrt/src/sched/tick_cost.rs), [`admission.rs`](../../crates/plowrt/src/sched/admission.rs), [`prefill.rs`](../../crates/plowrt/src/sched/prefill.rs) | Decode-first token budgeting, online tick cost estimation, SRPF prefill packing, span admission, and hard KV budgeting. |
| **Multi-engine** | `DeviceTurn` (`CoSched`), DP router | [`crates/plowrt/src/serve/cosched.rs`](../../crates/plowrt/src/serve/cosched.rs), [`dp.rs`](../../crates/plowrt/src/serve/dp.rs) | Co-resident device turn arbitration (`Free` / `Rr` / `Deadline`) and per-rank load export (`kv_used_milli`, extent). |
| **Verification** | DST + Lean 4 contracts | [`crates/plowrt/src/sched/sim_tests.rs`](../../crates/plowrt/src/sched/sim_tests.rs), [`lean-plow/Plow/MuxSched.lean`](../../lean-plow/Plow/MuxSched.lean), [`lean-plow/Plow/KvBudget.lean`](../../lean-plow/Plow/KvBudget.lean) | Closed-loop chaos simulation and formal contract checks (`kv_budget.v1`, `mux_sched.v1`, `kv_tier_trace.v1`). |

---

## 2. Host Control Loop

Each loaded engine runs an independent multiplexer loop (`crates/plowrt/src/serve/mux.rs`):

```mermaid
flowchart TD
    ING["Ingress (HTTP / UDS)"] --> CODEL{"Rank at ingress limit?"}
    CODEL -->|yes| ROUTE{"Another eligible rank?"}
    ROUTE -->|yes| ING
    ROUTE -->|no| SHED["HTTP 429 + Retry-After: 1"]
    CODEL -->|no| WAIT["Waiting Queue<br/>(FairQueue + cache_first + KvBudget)"]

    WAIT --> OBS["Per-Tick Signals<br/>occupied_extent, queued, oldest_wait_ms,<br/>kv_used, prefix_pressure, ItlTracker"]
    OBS --> POL["Per-Engine PolicyState<br/>Realtime <-> HighConcurrency"]
    OBS --> RC["RungController::decide_with_burst<br/>5-phase admission_limit"]

    POL --> PLAN["sched::step::plan<br/>Decode-first + SRPF prefill packing<br/>+ unified token-batch riders"]
    RC -->|admission_limit| WAIT
    WAIT -->|seat up to admission_limit| PLAN
    PLAN --> EXEC["Device Dispatch (CUDA / HSA / CPU)"]
    EXEC -->|gap_ms, service_ms,<br/>KvStore churn pressure| OBS
```

---

## 3. Memory Tier Budgeting (`GpuMemoryBudget`)

Post-load device memory is partitioned into four non-overlapping tiers (verified by `kv_budget.v1`):

| Tier | Bound | Role |
|---|---|---|
| **Tier 0 — Static & Floor** | Weights, static arenas, plus emergency free floor (`floor_bytes`, `2–4%` of total VRAM) | Hard residency floor and pressure-eviction trigger |
| **Tier 1 — Nominal Working Set** | `<= 20%` of `usable_room_bytes` (`free_bytes - floor_bytes`) for fixed-ring architectures with prefix reuse | Parked fixed-window rings + baseline full-layer KV margin blocks |
| **Tier 2 — Hot Device Prefix Cache** | `>= 80%` of `usable_room_bytes` (backed by optional pinned host-RAM overflow tier) | Content-addressed prefix block store ([26 — KV Block Store](26-kv-block-store.md)) |
| **Tier 3 — Elastic Burst Reserve** | `5%` of total VRAM (`burst_reserve_bytes`) | Transient burst slots above nominal, reclaimed immediately on drain |

### Tier-1 Sizing Invariant

When an architecture allocates a fixed per-slot window ring (`ring_slot_charge > 0`) alongside prefix caching, each active slot competes directly with Tier 2 for `usable_room_bytes`:

```text
per_slot    = max(request_bytes, ring_slot_charge)
tier1_bytes = usable_room_bytes / 5
slots       = clamp(tier1_bytes / per_slot, 1, concurrency_cap)
nominal     = (slots < concurrency_cap) ? Some(slots) : None
```

* **Host-tier independence**: `auto_nominal_slots()` keeps Tier 1 `<= 20%` of usable device memory regardless of host-RAM overflow capacity. Host-to-device transfer bandwidth cannot substitute for hot device-memory prefix hits under sustained burst; expanding Tier 1 shrinks Tier 2, accelerates evictions, increases recomputed prefill tokens, and creates a positive-feedback ITL collapse.
* **Dynamic-only KV architectures (`ring_slot_charge == 0`)**: `auto_nominal_slots()` returns `None`. Without a fixed per-slot ring tax, concurrency is governed directly by dynamic row reservation (`KvBudget`, `kv_used = reserved_rows / max_rows`).

---

## 4. Adaptive Decode-Rung Control (`RungController`)

`RungController` maps live load onto the packet's strictly ascending `DecodeRungs` ladder without allocating or blocking.

### 4.1 Feedback Signals and Primitives

* **`ItlTracker`** — asymmetric peak-envelope EWMA over wall-clock decode inter-token gaps (`ITL_EWMA_ATTACK = 0.18`, `ITL_EWMA_DECAY = 0.04`): fast attack captures prefill-induced ITL spikes promptly; moderate decay bridges decode pauses between prefills while clearing cleanly during cooldown.
* **`PressureGuard`** — single-axis stateful hysteresis latch instantiated once for memory/prefix (`mem_guard`) and once for ITL (`itl_guard`). Each guard latches on overload, tightens its re-entry band while backed off, and clears only once load drops below its clear threshold (and `cooldown_ms == 0` for `itl_guard`).
* **Churn-aware prefix pressure (`ChurnPressure` across `KvStore` and `VmmKv`)** — a healthy LRU cache naturally fills to `90–98%` occupancy and does not empty on cooldown. Above the quiescent ceiling (`0.60 < PREFIX_CLEAR`), `device_pressure()` interpolates toward `used / (used + headroom)` by the wall-clock-decayed rate (`tau = 2.0 s`, hot threshold `2.0 ops/s`) of active spills, evictions, host restores, host reads, and refusals (or reports full occupancy immediately while D2H spills are in flight). Sharing `ChurnPressure` between `KvStore` (block-store backends) and `VmmKv` (standalone VMM / shared-prefix backends) guarantees closed-loop pressure parity across device backends.
* **Zero-reuse bypass (`PrefixReuseGate`)** — tracks rolling prompt-token reuse over a sliding window (`>= 4,096` tokens, resetting every `32,768` tokens). When reuse falls below `5%`, `prefix_pressure` is bypassed so zero-reuse traffic is not throttled to protect an unused cache, while hard `kv_used` stays enforced.

### 4.2 Wall-Clock Hysteresis (`decide_at`)

All dwell, cooldown, and idle-narrowing timers advance on real elapsed wall time (`dt_ms`, clamped to `[1, 2000] ms`) paired with minimum tick floors, keeping control dynamics invariant across fast-tick and slow-tick accelerators and context lengths:

| Gate | Wall-Clock Threshold | Minimum Tick Floor |
|---|---|---|
| `throughput_dwelled()` | `200 ms` | `4 ticks` |
| `min_dwelled()` (severe ITL / `LowLoad`) | `1600 ms` | `8 ticks` |
| `BACKOFF_COOLDOWN_MS` | `6400 ms` | — |
| `low_load_dwelled()` | `3200 ms` | `16 ticks` |

### 4.3 Five-Phase Decision Pipeline

Every call to `decide_at(load, dt_ms)` runs five ordered phases:

```mermaid
flowchart LR
    P1["Phase 1<br/>evaluate_pressure<br/>+ burst ceiling"] --> P2["Phase 2<br/>Monotonic elastic drain<br/>(queued == 0)"]
    P2 --> P3["Phase 3<br/>try_contract<br/>(burst drop / severe ITL<br/>/ throughput)"]
    P3 -->|none| P4["Phase 4<br/>try_expand via<br/>can_expand_to<br/>(Backlog / Utilization)"]
    P4 -->|none| P5["Phase 5<br/>Idle LowLoad narrow"]
```

1. **Phase 1 — Pressure & Burst Ceiling (`evaluate_pressure`)**: computes `PressureState` (`mem_headroom_ok`, `kv_overloaded`, `prefix_overloaded`, `mem_overloaded`, `itl_headroom_ok`, `itl_overloaded`, `itl_severe`). Elastic burst above `nominal_idx` activates only when `!in_cooldown() && mem_headroom_ok && itl_headroom_ok && sustained_queue`, or remains held while `target > nominal_idx && occupied_extent > nominal_width && !itl_overloaded && !mem_overloaded`. Enforces the nominal steady-state floor under saturated demand unless ITL-constrained.
2. **Phase 2 — Monotonic Elastic Drain (Invariant 1)**: when `target > nominal_idx && queued == 0`, contracts monotonically to `max(covering(occupied_extent), nominal_idx)` once `throughput_dwelled()`.
3. **Phase 3 — Contraction (`try_contract`)**:
   * *Elastic drop*: when `target > allowed_ceiling_idx` past `throughput_dwelled()`, latches the triggering guard + `BACKOFF_COOLDOWN_MS` and steps down by 1 rung **only when settled** (`occupied_extent <= width(target)`).
   * *Severe ITL escape*: when `itl_severe` (`> 1.85 * target`), settled, `target > itl_floor`, and `min_dwelled()`, latches `itl_guard` + cooldown and contracts by 1 rung. `itl_floor = max(min_seat, floor_covering(max(nominal_width / 2, 1)))`.
   * *Throughput narrowing*: narrows toward `throughput_seat` if measured throughput beats `demand_seat` beyond hysteresis (disabled when a coupled downstream stage lags decode ticks).
4. **Phase 4 — Unified Expansion (`try_expand` → `can_expand_to`)**: both `Backlog`/`Slo` and `Utilization` (`>= 0.85`) pass through one authoritative gate:
   * *Hard KV exhaustion (`kv_overloaded`)*: `kv_used >= 0.92 && target > 0` blocks every expansion arm unconditionally.
   * *Soft pressure ceiling (`expansion_pressure_capped`)*: when `itl_overloaded`, `itl_guard.is_backed_off()`, or (`nominal_seat.is_some() && itl_target_ms > 0 && prefix_overloaded`), expansion is clamped to `dest <= itl_floor`. Above `itl_floor`, expansion is strictly blocked; below `itl_floor`, cold-start and post-lull recovery up to `itl_floor` remains permitted.
   * *Anti-jump cap*: under elevated memory pressure (`!mem_headroom_ok && target > 0`), expansion steps by at most `+1` rung per dwell interval.
   * *Elastic gate*: destinations `> nominal_idx` require `!in_cooldown()`, `mem_headroom_ok`, `itl_headroom_ok`, and `sustained_queue` (for backlog).
5. **Phase 5 — Idle `LowLoad` Narrowing**: when `queued == 0`, `occupied_extent <= width(target) / 2`, `occupied_extent <= width(target - 1)`, and `utilization(target - 1) <= 0.60` for `low_load_dwelled() && min_dwelled()`, narrows by 1 rung toward `min_seat`.

### 4.4 Core Control Invariants

| Invariant | Enforcement | Guarantee |
|---|---|---|
| **Monotonic Burst Draining** | Phase 2 tracks `max(covering(occupied_extent), nominal_idx)` on empty queue | No burst slot leaks or re-expansion while draining |
| **Nominal Steady-State Floor** | Saturated queue holds `seat >= nominal_idx` unless ITL-constrained | No spurious narrowing from noisy step samples |
| **Actuator-Settling Anti-Windup** | Contraction requires `occupied_extent <= width(target)` | Prevents cascading step-downs on stale ITL from draining wider batches |
| **Single Expansion Gate** | `Backlog`, `Slo`, and `Utilization` all call `can_expand_to()` | No secondary trigger can bypass KV, ITL, prefix, or cooldown guards |
| **Symmetric ITL Floor** | Shared `itl_floor = max(min_seat, floor_covering(nominal / 2))` | Contraction and ITL-capped expansion meet monotonically without crossing or starving at narrow rungs |
| **Hard vs Soft Memory Separation** | `kv_overloaded` blocks all rungs; `prefix_overloaded` caps only ITL-governed hybrid tiers above `itl_floor` | Warm LRU caches never trap dynamic-KV or post-lull engines |

---

## 5. Per-Engine Policy, Step Planning, and Backpressure

### 5.1 Per-Engine Serving Objective (`PolicyState`)

Each engine mux owns a `PolicyState` driven by `--objective auto|latency|throughput` (`PLOW_OBJECTIVE`). Under `auto`, `Realtime -> HighConcurrency` enters immediately on `width >= 8 || queued >= 2 || kv_used >= 0.90` and returns only after `CALM_MS = 5000 ms` continuously at `width <= 4 && queued == 0 && kv_used < 0.75`. A parallel `wide_prefill` hysteresis gate toggles packed prefill between the per-request cap and the full compiled ladder on overflow demand (`overflow_rows >= top_rows || kv_used >= 0.90`).

From `PolicyState`, each engine derives its multistep decode quantum (`decode_k`), adaptive vs full prefill packing (`adaptive_packing`), cache-aware admission (`cache_aware_admission`), widest-rung fast probing (`fast_probe`), and queue TTL (`queue_ttl_ms`).

### 5.2 Configuration Surface Reduction

Host scheduling minimizes operator knobs by deriving secondary thresholds from physical capacity and user-facing contracts:

* **Primary contracts**: `--objective`, `--slo-ms`, `--tbt-slo-ms` / `--ttft-slo-ms`, `--max-queued-requests`, and hard capacity bounds (`PLOW_DECODE_MAX_RUNG`, `PLOW_DECODE_NOMINAL_RUNG`, `PLOW_PF_ITL_BUDGET_MS`).
* **Derived internally**: elastic burst ceiling (`decode_max_rung`), elastic wait threshold (`slo_ms.clamp(100, 500)`), adaptive KV output reservations (`256` normal / `64` soft), and open-loop CoDel shedding (`target_ms = max(24 * slo_ms, 6000 ms)`, `sojourn = 2 s`).
* **Retired knobs (`RETIRED_ENV`)**: `PLOW_DECODE_ELASTIC_RUNG`, `PLOW_DECODE_ELASTIC_WAIT_MS`, `PLOW_SHED_QUEUE_DEPTH`, `PLOW_KV_RESERVE_OUTPUT_TOKENS`, `PLOW_KV_SOFT_RESERVE_OUTPUT_TOKENS`.

### 5.3 Backend-Neutral Step Planner (`sched::step`, `sched::slo`, `sched::tick_cost`)

Each tick budgets one unified row count via shared primitives (`effective_prefill_budget`, `candidate_order_key`, `isolated_launch`):

1. **Decode-first admission**: all live decode rows are admitted first; on unified token-batch backends ([17 — Unified Token Batch](17-unified-token-batch.md)), decode rows ride the prefill launch and share its row budget.
2. **SRPF with starvation aging (`shortest_first_key`)**: requests waiting past the aging bound run oldest-first; younger prompts run shortest-remaining-prefill-first so long prompts do not head-of-line block short prompts.
3. **Cost-aware packing and graduated ITL budget (`queue_pack_rows`, `effective_itl_budget_ms`)**: amortizes fixed launch cost across short prompts while sizing riding prefill launches against a graduated backlog budget (`1.0×` up to `1×` launch cap, `1.5×` up to `2×`, `2.0×` up to `4×`, unbounded past `4×` unless forced), avoiding binary ITL cliffs on micro-bursts while yielding to full throughput under sustained saturation.
4. **Online tick cost model and SLO planning (`sched::tick_cost`, `sched::slo`)**: online RLS launch/decode cost estimation (`TickCost`) and per-class upper-quantile error margins (`Quantile`) are isolated in `sched::tick_cost`, while `sched::slo::plan_tick` applies millisecond TBT/TTFT budgeting and EDF ordering directly over `sched::step`'s budget and candidate primitives.
5. **Decode EWMA hygiene**: ticks that executed prefill are excluded from decode `RungStat::service_ms` (`service_sample`).

### 5.4 Open-loop backpressure

With automatic queue sizing, a hybrid engine running the automatic objective can pace new requests when live plus queued demand exceeds compiled capacity. This requires a memory-derived nominal rung and a nonzero, unforced prefill ITL budget. Explicit latency targets and disaggregated prefill/decode keep their existing controls.

* Every two seconds, `BurstPacer` estimates how many requests can finish during the remaining first-token budget. It reserves at least 600 ms of 1 s for prefill, using p90 prefill time from the latest window if higher. The queue allows one to five waiters plus vacant seats. If p90 TTFT exceeds 1 s, the next window loses at least one waiting place down to the minimum. Recovery adds at most one place per window. Existing requests drain normally. A full rank returns the job to the data-parallel router to try another eligible rank before responding with HTTP 429.
* The controller probes one higher elastic rung after measuring completions, then requires more than 3% improvement to probe again. A drop above 10% requests a retreat. Memory, dwell and cooldown still apply. The decode gap EWMA blocks expansion above 100 ms and permits contraction below nominal above 120 ms. These thresholds guide admission and do not guarantee latency percentiles.
* After two seconds without excess waiters or shedding, the normal limits return. An idle engine resets immediately.

For other automatic queues, `CodelQueueGuard` sheds excess arrivals with `HTTP 429` + `Retry-After: 1` only when `queued >= admission_limit.max(1)`, `live + queued > capacity`, and `oldest_wait_ms >= max(24 * slo_ms, 6000 ms)` continuously for `2 s`. Shedding clears with `0.75×` hysteresis on both wait (`< 0.75 * target_ms`) and in-flight capacity (`live + queued <= 0.75 * capacity`, or `queued < admission_limit`), preventing 1-request boundary flapping while guaranteeing closed-loop workloads (`c <= capacity`) never experience false shedding.

---

## 6. Behavior Across Architectural, Hardware, and Workload Regimes

| Regime | Governing Mechanism | Key Architectural Behavior |
|---|---|---|
| **Hybrid sliding-window + global attention** | `auto_nominal_slots` (`Tier 1 <= 20%`) + churn-aware `device_pressure()` + `ItlTracker` | Preserves `>= 80%` hot device prefix cache under burst; contracts monotonically with anti-windup and re-arms automatically on cooldown. |
| **Dynamic-only KV (full-attention / MLA)** | `KvBudget` (`kv_used`), `kv_overloaded` (`>= 0.92`), optional `--tbt-slo-ms` | `auto_nominal_slots = None`; concurrency is bounded strictly by live sequence rows; warm LRU prefix caches never trap rungs. |
| **Recurrent-state mixers** | `KvBudget` + non-compacting `occupied_extent` | Decode rungs cover the highest live slot index so per-slot recurrent state stays pinned without relocation. |
| **Coupled multi-stage pipelines (e.g. backbone + downstream decoder/vocoder)** | `set_throughput(false)` + `DownstreamCredit` (`full()` / `urgent()`) | Disables throughput-based narrowing so downstream stage lag cannot collapse wide rungs; urgent first-chunk handoffs retain low-load device priority. |
| **Dedicated streaming pipelines (non-mux)** | Stage-local queues and duty-cycle schedulers | Decoupled from `RungController`; unaffected by decode-rung or prefix-cache state. |
| **Encoder-fed multimodal inputs** | `ItlTracker` + `min_dwelled()` (`1600 ms`) + symmetric `itl_floor` | Single-request encoder spikes do not trigger spurious contractions; cold-start ramp to `itl_floor` prevents narrow-rung starvation. |
| **Co-resident multi-engine sharing** | Per-engine `PolicyState` & `RungController` + `CoSched::Deadline` / `Rr` | Engines never cross-contaminate objective class or prefill width; transient co-tenant turns are absorbed by wall-clock dwell and anti-windup. |
| **Memory-tight vs memory-abundant accelerators** | `GpuMemoryBudget` + `decide_at(dt_ms)` wall-clock timers | Tight VRAM auto-scales Tier 1 down proportionally; abundant VRAM leaves `nominal = None` unconstrained; dwell/cooldown stay constant in wall seconds regardless of tick speed. |
| **Tensor / Data Parallelism (`TP > 1`, `DP > 1`)** | Per-rank `GpuMemoryBudget` (`TP`); rank load export (`DP`) | `TP` reduces per-rank ring charge and expands free room, scaling nominal concurrency automatically; `DP` routes arrivals away from KV-hot or queue-saturated ranks. |
| **Prefix-heavy vs zero-reuse vs long-context workloads** | `PrefixReuseGate` + churn-aware `device_pressure()` + `KvBudget` + SRPF aging | Prefix-heavy traffic gets full Tier-2 protection; zero-reuse traffic (`< 5%` hit rate) bypasses prefix throttling; long-context traffic transitions seamlessly to `KvBudget` (`kv_used`) without head-of-line blocking short prompts or tripping false CoDel 429s. |

---

## 7. Verification Architecture

Scheduler invariants are guarded across three layers:

1. **Formal Verification (Lean 4, `scripts/lean_correctness_ci.sh`)**:
   * `kv_budget.v1` (`Plow.KvBudget`): verifies non-overlapping VRAM tiers, host reserve compliance, zero-ring safety, and spill headroom directly against `GpuMemoryBudget` outputs.
   * `mux_sched.v1` (`Plow.MuxSched`): verifies Monotonic Burst Draining, Nominal Steady-State Floor, dwell/hysteresis bounds, and objective ITL preservation directly against `RungController` execution traces.
   * `kv_tier_trace.v1` (`Plow.KvTier`): verifies `reclaimable_slots` accounting and DMA/hold safety across `KvStore` traces.
   * `knobs_end_to_end`: verifies knob registry consistency, recipe compliance, and retired-knob enforcement.
2. **CPU-Only Deterministic Simulation Tests (`crates/plowrt/src/sched/sim_tests.rs`, `memory/kv_store.rs`, `serve/policy.rs`)**:
   * Multi-capacity/topology Tier-1 budget matrix, closed-loop actuator-lag burst tests, multi-seed randomized chaos simulation (Poisson arrivals, bimodal prompt lengths, multi-wave bursts and warm-LRU cooldowns), wall-clock tick-speed invariance, churn-aware pressure decay, per-engine `PolicyState` isolation, and zero-reuse bypass tests.
3. **Live Multi-Wave & Randomized Traffic Validation**:
   * End-to-end replay sweeps covering sustained ramps, multi-wave burst/cooldown cycles, and randomized micro-bursts with zero manual scheduler overrides to confirm bounded ITL, high prefix hit rate, clean cooldown re-arming, and zero oscillation reversals.
