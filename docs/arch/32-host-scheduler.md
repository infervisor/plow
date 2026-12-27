# 32 — Host Runtime Scheduler

> The compiler ([03 — Scheduler](03-scheduler.md)) statically schedules tiles inside each compiled
> `.pkt` program. The host runtime scheduler in `plowrt` sits above those compiled programs: it
> budgets device memory across live slots and prefix cache, selects the active decode rung and
> prefill launch width every tick, arbitrates prefill versus decode under ITL and memory pressure,
> and enforces overload backpressure without allocating on the hot path.

---

## 1. Scope and Module Map

| Component | Module | Responsibility |
|---|---|---|
| VRAM tier budgeting | [`crates/plowrt/src/memory/budget.rs`](../../crates/plowrt/src/memory/budget.rs) | Computes emergency floor, usable room, sliding-ring park cap, and memory-derived `auto_nominal_slots`. |
| Decode-rung controller | [`crates/plowrt/src/sched/rungs.rs`](../../crates/plowrt/src/sched/rungs.rs) | `RungController`, `DecodeRungs`, `PressureGuard`, and `ItlTracker` governing decode concurrency width. |
| Serving objective policy | [`crates/plowrt/src/serve/policy.rs`](../../crates/plowrt/src/serve/policy.rs) | Per-engine `PolicyState` (`Objective::Auto` / `Latency` / `Throughput`) class switching (`Realtime` vs `HighConcurrency`) and prefill width mode without global static cross-talk. |
| Per-tick step planner | [`crates/plowrt/src/sched/step.rs`](../../crates/plowrt/src/sched/step.rs), [`prefill.rs`](../../crates/plowrt/src/sched/prefill.rs) | Backend-neutral decode-first token budgeting, shortest-remaining-prefill-first with aging, and span packing. |
| KV admission & CoDel | [`crates/plowrt/src/sched/admission.rs`](../../crates/plowrt/src/sched/admission.rs), [`serve/mux/admission.rs`](../../crates/plowrt/src/serve/mux/admission.rs) | `KvBudget` row accounting, `FairQueue`, cache-aware admission, and `CodelQueueGuard` 429 shedding. |
| Multiplexer loop | [`crates/plowrt/src/serve/mux.rs`](../../crates/plowrt/src/serve/mux.rs), [`serve/mux/prefill.rs`](../../crates/plowrt/src/serve/mux/prefill.rs) | Wires load telemetry into `policy`, `RungController`, `CodelQueueGuard`, and engine dispatch. |
| Co-tenant & DP routing | [`crates/plowrt/src/serve/cosched.rs`](../../crates/plowrt/src/serve/cosched.rs), [`serve/dp.rs`](../../crates/plowrt/src/serve/dp.rs) | Multi-model device turn arbitration (`Free` / `Rr` / `Deadline`) and DP rank load export (`kv_used_milli`, extent). |
| Verification & DST | [`crates/plowrt/src/sched/sim_tests.rs`](../../crates/plowrt/src/sched/sim_tests.rs), [`lean-plow/Plow/MuxSched.lean`](../../lean-plow/Plow/MuxSched.lean), [`lean-plow/Plow/KvBudget.lean`](../../lean-plow/Plow/KvBudget.lean) | Deterministic closed-loop simulations and Lean 4 contract verification (`kv_budget.v1`, `mux_sched.v1`). |

---

## 2. End-to-End Host Control Loop

Every engine mux loop runs a non-blocking, zero-allocation decision pass on each tick:

```mermaid
flowchart TD
    ING["HTTP / UDS Ingress"] --> CODEL{"CodelQueueGuard<br/>live + queued > capacity<br/>& wait >= target for 2s?"}
    CODEL -->|yes| SHED["HTTP 429 Backpressure"]
    CODEL -->|no| WAIT["Waiting Queue<br/>(FairQueue + cache_first + KvBudget)"]

    WAIT --> OBS["Telemetry Snapshot<br/>occupied_extent, queued, oldest_wait_ms,<br/>kv_used, prefix_pressure, ItlTracker"]
    OBS --> POL["policy::observe / observe_prefill<br/>Realtime <-> HighConcurrency"]
    OBS --> RC["RungController::decide<br/>5-phase admission_limit"]

    POL --> PLAN["sched::step::plan<br/>Decode-first + SRPF prefill packing<br/>+ unified token-batch riders"]
    RC -->|admission_limit| WAIT
    WAIT -->|seat up to admission_limit| PLAN
    PLAN --> EXEC["GPU / AMD / CPU Engine Dispatch"]
    EXEC -->|decode gap_ms, service_ms,<br/>KvStore pressure| OBS
```

### Separation of Responsibilities

1. **Load-time static sizing (`GpuMemoryBudget`)** establishes hard VRAM tier boundaries once weights and static arenas are resident.
2. **Medium-timescale concurrency control (`RungController`)** selects `admission_limit` across the packet's compiled `DecodeRungs` ladder, balancing queue backlog, HBM prefix retention, and inter-token latency (ITL).
3. **Tick-level dispatch (`sched::step::plan` + `policy`)** packs ready decode rows and prefill chunks into compiled packet launches without changing `admission_limit`.
4. **Queue-level overload protection (`CodelQueueGuard`)** rejects excess open-loop ingress with HTTP `429` only when demand strictly exceeds compiled engine capacity and queue wait remains above threshold across the sojourn window.

---

## 3. Memory Tier Budgeting and Nominal Concurrency

`GpuMemoryBudget::compute` partitions post-load device memory into four non-overlapping regions (verified by Lean `kv_budget.v1`):

| Tier | Budget | Owner |
|---|---|---|
| **Tier 0 — Static & Floor** | Model weights, static arena, plus emergency free floor (`floor_bytes`, typically `2–4%` of total VRAM) | Engine loader / pressure eviction trigger |
| **Tier 1 — Nominal Live Working Set** | `<= 20%` of `usable_room_bytes` (`free_bytes - floor_bytes`) for hybrid sliding-window models with prefix reuse | Parked sliding rings + baseline full-layer KV blocks for nominal slots |
| **Tier 2 — Hot GPU Prefix Cache** | `>= 80%` of `usable_room_bytes` (dynamically shared with optional pinned host-RAM overflow tier) | `KvStore` device slabs ([26 — KV Block Store](26-kv-block-store.md)) |
| **Tier 3 — Elastic Burst Headroom** | `5%` of total VRAM (`burst_reserve_bytes`) | Short-lived burst slots above nominal, released immediately on drain |

### Why Tier 1 Stays `<= 20%` Regardless of Host-RAM Overflow

For hybrid sliding-window + global-attention architectures (for example Gemma-4 12B/26B/31B) with prefix caching active, each concurrent live slot claims `per_slot = max(request_bytes, ring_slot_charge)` directly from `usable_room_bytes`, where `request_bytes` includes both the per-slot sliding ring and the admission full-layer VMM margin blocks (`kv_row_charge` in `exec/gpu/role_validation.rs`).

`GpuMemoryBudget::auto_nominal_slots()` computes:

```text
tier1_bytes = usable_room_bytes / 5          (20% of usable VRAM)
slots       = clamp(tier1_bytes / per_slot, 1, concurrency_cap)
nominal     = (slots < concurrency_cap) ? Some(slots) : None
```

Crucially, `auto_nominal_slots()` **does not expand Tier 1 when a host-RAM overflow tier is attached**. Under sustained multi-x bursts, doubling Tier 1 from `20%` to `40%` shrinks hot HBM prefix capacity, increases prefix evictions and PCIe host-tier traffic, and inflates prefill compute per request — creating a self-reinforcing ITL collapse (measured on H100 Gemma-4-26B FP8 2.0x–3.0x replay: ITL p90 jumped from ~65–75 ms to ~200–211 ms). Keeping Tier 1 `<= 20%` preserves `>= 80%` of usable HBM hot for prefix hits while leaving elastic burst open up to `concurrency_cap` when queue wait is sustained and both memory and ITL have headroom.

### Zero-Sliding-Ring Models

When `ring_slot_charge == 0` (pure full-attention GQA, MLA, recurrent-only, or TTS/ASR models) or prefix reuse is disabled, `auto_nominal_slots()` returns `None`. Those models carry no fixed per-slot sliding-ring tax; dynamic KV allocation is bounded directly by `KvBudget` (`kv_used = reserved_rows / max_rows`).

---

## 4. Adaptive Decode-Rung Control (`RungController`)

`RungController` maps live load onto the packet's strictly ascending `DecodeRungs` ladder (for example `[1, 2, 4, 6, 8, 12, 16, 20, 24, 32, 48, 64, 96, 128]`).

### 4.1 Signals and Hysteresis Primitives

Two small, reusable primitives eliminate ad-hoc threshold duplication:

* **`ItlTracker`** — asymmetric peak-envelope EWMA over wall-clock decode inter-token gaps (`gap_ms`):
  * Fast attack (`ITL_EWMA_ATTACK = 0.18`) detects prefill-induced ITL spikes promptly.
  * Moderate decay (`ITL_EWMA_DECAY = 0.04`) bridges brief decode pauses between prefills while clearing cleanly during post-burst cooldown.
* **`PressureGuard`** — single-axis stateful hysteresis latch instantiated twice (`mem_guard` and `itl_guard`):
  * Latches on overload (`kv_used >= 0.92` or churn-gated `prefix_pressure >= 0.90`; `observed_itl_ms > 1.10 * target` or `> 1.85 * target`).
  * Tightens entry headroom while backed off (`PREFIX_ENTER 0.80 -> PREFIX_CLEAR 0.65`, `ITL_ENTER_RATIO 0.65 -> ITL_CLEAR_RATIO 0.50`).
  * Clears only once the axis drops below its clear band (and `cooldown_ms == 0` for `itl_guard`).

`prefix_pressure` is sampled via `KvStore::device_pressure()` only when `PrefixReuseGate` observes `>= 5%` rolling prompt-token reuse (zero-reuse workloads bypass prefix throttling and rely on `kv_used`) and `queued > 0 || controller.in_elastic_burst()` to avoid taking the store lock and `cuMemGetInfo` on steady unqueued decode ticks. Because a healthy warm LRU cache naturally stays `90–98%` full even during quiet cooldowns, `KvStore::device_pressure()` is **churn-aware**: above the quiescent ceiling (`0.60 < PREFIX_CLEAR`), it interpolates toward full occupancy `used / (used + headroom)` by the wall-clock-decayed rate (`tau = 2.0 s`, hot threshold `2.0 ops/s`) of active spills, evictions, host restores, host reads, and growth refusals (or reports full occupancy immediately while D2H spills are in flight). This reacts in `< 50 ms` to burst thrashing while decaying cleanly below `0.65` during cooldown so admission re-arms automatically.

### 4.2 Wall-Clock Dwell and Cooldown (`decide_at`)

`RungController::decide_at(load, dt_ms)` drives all dwell, cooldown, and idle-narrowing timers from real elapsed wall time (`dt_ms`, clamped to `[1, 2000] ms` in `serve/mux.rs`) paired with small minimum tick floors so behavior is invariant across `5 ms/tick` (B200) through `150 ms/tick` (L4 / 64K chunked prefill):

| Gate | Wall-Clock Threshold | Minimum Tick Floor |
|---|---|---|
| `throughput_dwelled()` | `200 ms` | `4 ticks` |
| `min_dwelled()` (severe ITL & `LowLoad`) | `1600 ms` | `8 ticks` |
| `BACKOFF_COOLDOWN_MS` | `6400 ms` | — |
| `low_load_dwelled()` | `3200 ms` | `16 ticks` |

`decide(load)` delegates to `decide_at(load, 25.0)` for deterministic unit tests.

### 4.3 Unified Five-Phase Decision Pipeline

`RungController::decide(load)` executes five ordered phases on every tick:

```mermaid
flowchart LR
    P1["Phase 1<br/>evaluate_pressure<br/>+ burst ceiling"] --> P2["Phase 2<br/>Monotonic elastic drain<br/>(queued == 0)"]
    P2 --> P3["Phase 3<br/>try_contract<br/>(burst drop / severe ITL<br/>/ throughput)"]
    P3 -->|none| P4["Phase 4<br/>try_expand via<br/>can_expand_to<br/>(Backlog / Utilization)"]
    P4 -->|none| P5["Phase 5<br/>Idle LowLoad narrow<br/>(128 ticks)"]
```

1. **Phase 1 — Pressure & Burst Ceiling (`evaluate_pressure`)**:
   * Updates `mem_guard` and `itl_guard`, producing a `PressureState` (`mem_headroom_ok`, `mem_overloaded`, `itl_headroom_ok`, `itl_overloaded`, `itl_severe`).
   * Elastic burst above `nominal_idx` activates only when `elastic_cooldown == 0 && mem_headroom_ok && itl_headroom_ok && sustained_queue`, or stays held while `target > nominal_idx && occupied_extent > nominal_width && !itl_overloaded && !mem_overloaded`.
   * Computes `demand_seat`, `seat` (`throughput_seat` or `+1`-rung burst step cap), and enforces **Invariant 2** (nominal steady-state floor under saturated demand when neither `itl_severe` nor `itl_guard.is_backed_off()`).
2. **Phase 2 — Monotonic Elastic Burst Draining (Invariant 1)**:
   * Whenever `target > nominal_idx && queued == 0`, shrinks `target` monotonically to `max(covering(occupied_extent), nominal_idx)` once `dwell_ticks >= THROUGHPUT_DWELL_TICKS (8)`.
3. **Phase 3 — Contraction (`try_contract`)**:
   * **Elastic ceiling drop**: if `target > allowed_ceiling_idx` past dwell, latches the triggering guard + `BACKOFF_COOLDOWN_TICKS (256)` and steps down by 1 rung **only when settled** (`occupied_extent <= width(target)`).
   * **Severe ITL escape below nominal**: if `itl_severe` (`observed_itl_ms > 1.85 * target`), `settled_at_target`, `target > itl_floor`, and `dwell_ticks >= MIN_DWELL_TICKS (64)`, latches `itl_guard` + cooldown and contracts by 1 rung. Here `itl_floor = max(min_seat, floor_covering(max(nominal_width / 2, 1)))`.
   * **Throughput-optimal narrowing**: if measured `throughput_seat < demand_seat` and `< target` past dwell (disabled when `downstream.coupled()` for coupled speech/codec pipelines).
4. **Phase 4 — Unified Expansion (`try_expand` → `can_expand_to`)**:
   * Both `Backlog`/`Slo` and `Utilization` (`util >= 0.85`) step-ups funnel through the single authoritative gate `can_expand_to()`:
     * **Hard KV overload block (`kv_overloaded`)**: `kv_used >= 0.92 && target > 0` blocks every expansion arm unconditionally across every model and modality.
     * **Soft pressure ceiling (`expansion_pressure_capped`)**: when `itl_overloaded`, `itl_guard.is_backed_off()`, or (`nominal_seat.is_some()` && `itl_target_ms > 0` && `prefix_overloaded`), expansion is clamped to `dest <= itl_floor`. Above `itl_floor`, expansion is strictly blocked (preventing sawtooth oscillation and `Utilization` fallthrough under 90%+ prefix pressure); below `itl_floor`, cold-start and post-lull ramp-up up to `itl_floor` remains allowed so long-context prefills, slower GPUs, or warm-cache recovery never trap at narrow rungs. Models without ITL-governed hybrid tiers (`nominal_seat == None`, including TTS, ASR, and full-attention/MLA LLMs with `PLOW_VMM_PREFIX=1`, or offline batch runs with `itl_target_ms == None`) are never trapped by warm LRU `prefix_pressure` (which naturally sits at `90–98%`), stepping smoothly at `+1` rung per dwell while governed by `kv_used` (with elastic burst above `nominal_idx` still inhibited by `prefix_pressure >= 0.80`).
     * **Anti-jump cap**: under elevated memory pressure (`!mem_headroom_ok && target > 0`), backlog expansion steps by at most `+1` rung per dwell interval.
     * **Elastic gate**: destinations `> nominal_idx` require `elastic_cooldown == 0`, `mem_headroom_ok`, `itl_headroom_ok`, and `sustained_queue` (when invoked by backlog).
5. **Phase 5 — Idle `LowLoad` Narrowing**:
   * When `queued == 0`, `occupied_extent <= width(target) / 2`, `occupied_extent <= width(target - 1)`, and `utilization(target - 1) <= 0.60` for `NARROW_TICKS (128)` consecutive ticks and `dwell_ticks >= MIN_DWELL_TICKS (64)`, narrows by 1 rung toward `min_seat`.

### 4.4 Stability Invariants

| Invariant | Mechanism | Why it matters |
|---|---|---|
| **Monotonic Burst Draining** | Phase 2 tracks `max(covering(occupied_extent), nominal_idx)` on `queued == 0` | Prevents slot leaks and sawtooth re-expansion while draining burst slots. |
| **Nominal Steady-State Floor** | Saturated queue holds `seat >= nominal_idx` unless ITL-constrained | Prevents spurious narrowing under load from noisy step timing. |
| **Actuator-Settling Anti-Windup** | Contraction requires `occupied_extent <= width(target)` | Eliminates control-loop windup where stale ITL from wider active slots triggers cascading step-downs before existing requests drain. |
| **Single Expansion Gate** | Both `Backlog` and `Utilization` call `can_expand_to()` | Guarantees no secondary trigger can bypass `mem_overloaded`, `itl_guard`, or `elastic_cooldown`. |
| **Symmetric ITL Floor** | `itl_floor = max(min_seat, floor_covering(nominal / 2))` shared by `try_contract` and `try_expand` | Contraction stops at `itl_floor`, ITL-capped expansion stops at `itl_floor`: the two arms meet monotonically and cannot cross or starve at width 1–2. |

### 4.5 ITL Target Resolution

In `crates/plowrt/src/serve/mux.rs`:

```text
itl_target_ms = explicit_tbt_slo
             ?? (nominal_rung.is_some() && pf_itl_budget_ms > 0 ? Some(pf_itl_budget_ms) : None)
```

* An explicit `--tbt-slo-ms` (`PLOW_TBT_SLO_MS`) governs **any** model and hardware target.
* When a memory-derived or operator-configured `nominal_rung` governs elastic burst and `PLOW_PF_ITL_BUDGET_MS > 0`, ITL governance remains active under both `auto` and `throughput` objectives so bursts cannot latch into prefix eviction.
* Unconstrained full-attention/MLA/large-VRAM configurations (`nominal_rung = None`) stay unthrottled for pure throughput unless `--tbt-slo-ms` is configured; setting `PLOW_PF_ITL_BUDGET_MS=0` disables inferred ITL gating for offline batch runs.

---

## 5. Per-Tick Step Planning, Objectives, and Backpressure

### 5.1 Per-Engine Serving Objective (`PolicyState` in `policy.rs`)

`PLOW_OBJECTIVE` (`--objective latency|throughput|auto`, default `auto`) derives tick-level policies without per-mechanism flag sprawl. Each engine mux owns its own `PolicyState` instance (zero global atomic cross-talk across co-resident ASR/LLM/TTS engines or DP ranks):

* Under `auto`, `policy.observe()` switches `Realtime -> HighConcurrency` immediately when `width >= 8 || queued >= 2 || kv_used >= 0.90`, and returns to `Realtime` only after `CALM_MS = 5000 ms` continuously at `width <= 4 && queued == 0 && kv_used < 0.75`.
* `policy.observe_prefill()` switches prefill launch width between the per-request cap (`Realtime`) and full compiled ladder (`HighConcurrency`) on overflow demand (`overflow_rows >= top_rows || kv_used >= 0.90`, calming after `5000 ms` with `queued == 0 && kv_used < 0.75`).
* Derived switches on `PolicyState`: `decode_k()` (multistep quantum), `adaptive_packing()` (`queue_pack_rows` in `Realtime`), `cache_aware_admission()` (`cache_first` in `HighConcurrency`), `fast_probe()` (1-sample widest-rung probe in `HighConcurrency`), `queue_ttl_ms()` (disabled in `HighConcurrency`), plus startup-level `co_sched()` (`Deadline` vs `Rr` for co-resident engines).
* Elastic burst ceiling uses `PLOW_DECODE_MAX_RUNG` directly and elastic wait threshold derives from `slo_ms.clamp(100.0, 500.0)` (`PLOW_DECODE_ELASTIC_RUNG` and `PLOW_DECODE_ELASTIC_WAIT_MS` are retired).

### 5.2 Backend-Neutral Step Planner (`sched::step::plan`)

Each tick executes one unified token-budgeted plan:

1. **Decode-first admission**: every live decode row is admitted first (1 row each). On unified token-batch backends (`decode_rows_join_prefill = true`, [17 — Unified Token Batch](17-unified-token-batch.md)), decode rows ride the prefill launch and are deducted from the same row budget.
2. **Prefill ordering**: candidates are prioritized by `shortest_first_key(remaining, waited, aging)` — requests past the aging threshold run oldest-first (starvation-free), while younger prompts run shortest-remaining-prefill-first so a 32K–128K prompt does not head-of-line block short prompts.
3. **Span packing**: `queue_pack_rows` (`j * r < (n - j) * chunk_cost`) packs short prompts when amortizing launch overhead beats delaying earlier prompts, while letting prompts `>= bound` fill a full bucket chunk cleanly.
4. **Decode service EWMA hygiene**: ticks that ran prefill (`did_prefill == true`) are excluded from `RungStat::service_ms` (`service_sample`), preventing chunked-prefill latency from poisoning decode rung throughput estimates.

### 5.3 CoDel Overload Shedding (`CodelQueueGuard`)

When `max_queued_requests == 0` (auto mode), `CodelQueueGuard` protects queue latency under open-loop overload:

* **Arm condition**: `queued >= admission_limit.max(1)` **and** `live + queued > capacity` **and** `oldest_wait_ms >= max(24 * slo_ms, 6000 ms)` sustained for `sojourn = 2 s`.
* **Clear condition**: clears with hysteresis when `oldest_wait_ms < 0.75 * target_ms`, `queued < admission_limit`, or `live + queued <= capacity`.
* Requiring `live + queued > capacity` guarantees that closed-loop benchmarks (`c <= capacity`), even with multi-second 64K–128K prefills, never trip false HTTP `429` responses.

---

## 6. Cross-Model, Cross-Hardware, and Context-Size Impact

| Axis | Configuration | Nominal Ceiling (`auto_nominal_slots`) | Active Governing Constraints | Key Behavior / Caveats |
|---|---|---|---|---|
| **Hybrid sliding + global** (e.g. Gemma-4 E4B / 12B / 26B / 31B) | H100 80 GiB (`ring=1088` or `2048`), prefix cache on | `<= 20%` usable VRAM (`48` at ring=1088, `32` at ring=2048 on 26B; `32` on 31B) | `auto_nominal_slots` + `KvStore::device_pressure()` + `ItlTracker` (`itl_floor = nominal / 2`) | Preserves `>= 80%` HBM prefix cache; contracts cleanly without windup under 2x–3x burst. |
| **Small-VRAM GPUs** (L4 24 GiB, L40S 48 GiB) | Hybrid 12B / E4B | Tight Tier 1 (`~12` on L4 12B, `~24` on L4 E4B) | `auto_nominal_slots` + `itl_floor` cold-start ramp + `KvBudget` | Symmetric `itl_floor` prevents slower hardware from stalling at width 1–2 on cold start while protecting prefix VRAM. |
| **Large-VRAM GPUs** (B200 192 GiB, H200 141 GiB) | Hybrid 26B (`packet_batch = 128`) | `None` when `128 * per_slot <= 20%` usable room (`23.8 GiB / 158 GiB = 15%`) | `KvBudget`, `prefix_pressure`; ITL gating active when `--tbt-slo-ms` or `PLOW_DECODE_NOMINAL_RUNG` is set | Full 128-slot concurrency leaves `> 130 GiB` for prefix cache; zero unintended throttling. |
| **Pure full-attention GQA / MLA** (Llama, Qwen, DeepSeek, GLM, Kimi) | `ring_slot_charge == 0` on NVIDIA or AMD | `None` (unconstrained by ring tier) | `KvBudget` (`kv_used`), `mem_overloaded` (`>= 0.92`), optional `--tbt-slo-ms` | No fixed per-slot ring tax; dynamic VMM/KV reservation bounds concurrency cleanly by actual sequence length. |
| **Recurrent hybrid** (GDN / KDA / Mamba) | Fixed state + full KV | `None` (`ring_slot_charge == 0`) | `KvBudget` + `occupied_extent` (no slot compaction across recurrent state gaps) | `occupied_extent` covers highest live slot index so recurrent state stays pinned per slot. |
| **TTS + codec / vocoder** (e.g. Veena, Orpheus, Chatterbox, Fish-S2, Maya2, Qwen3-TTS) | `serve/mux.rs` + `DownstreamCredit`; most recipes set `PLOW_VMM_PREFIX=1` | `None` (`ring_slot_charge == 0`) | `set_throughput(false)` when `downstream.coupled()`, `DownstreamCredit` (`full()` / `urgent()`), `KvBudget` (`kv_used`) | Warm LRU speaker-prompt cache (`prefix_pressure >= 0.90`) never traps rungs after `LowLoad`; codec lag never falsely narrows `192 -> 16`; first-chunk handoff keeps device priority at `live <= 4`. |
| **ASR — causal & streaming RNNT / VAD** (e.g. Qwen3-ASR, Nemotron-RNNT) | Causal ASR via `serve/mux.rs` (`PLOW_VMM_PREFIX=1`); streaming RNNT/VAD via `asr/serving/{listen,realtime}.rs` | `None` (`ring_slot_charge == 0`) | Causal ASR: `RungController` + `KvBudget`; RNNT/VAD: dedicated `asr_partial_duty` / `asr_encode_hold_ms` queues | Warm LRU prefix cache never traps causal ASR rungs; streaming RNNT and VAD do not share `RungController` and are completely isolated. |
| **Multimodal vision / audio LLMs** (e.g. Gemma-4 E4B / 12B / 26B with encoders) | Encoder runs pre-prefill, emitting soft tokens + overlay rows into `serve/mux.rs` | Same as hybrid backbone (`<= 20%` Tier 1) | `ItlTracker` + `MIN_DWELL_TICKS (64)` + symmetric `itl_floor` + `KvBudget` | Single-request encoder bursts do not trigger false contractions (`1.85x` over 64 ticks); cold-start ramp to `itl_floor` prevents narrow-rung starvation during heavy media encoding. |
| **Co-resident Voice** (ASR + LLM + TTS on 1 GPU) | `CoSched::Deadline` (default under `auto` / `latency`) or `CoSched::Rr` (`throughput` / AMD) | Per-engine independent mux & `RungController` | Turn arbitration prioritizes ASR finals, LLM TTFT, and TTS first-audio (`downstream.urgent()`); `kv_budget_cap` shares VRAM | Transient co-tenant GPU turns are filtered by `MIN_DWELL_TICKS (64)` and actuator-settling anti-windup so co-resident LLM decode rungs stay stable. |
| **AMD CDNA3/4** (MI300X 192 GiB, MI350X 288 GiB) | `exec/amd.rs` (`SharedPrefix`) | `None` (CUDA `GpuMemoryBudget` only today) | `RungController`, `KvBudget` (`kv_used`), `ItlTracker`, `CodelQueueGuard`, `policy` (`AMD_LATENCY_K = 4`) | Shares identical `RungController` and step planner; AMD block-store `device_pressure()` joins once B2 migrates off snapshots. |
| **Multi-GPU TP > 1** | Sharded weights + KV heads | Scales `>= TPx` automatically | Per-rank `ring_slot_charge` shrinks `1/TP` while `usable_room_bytes` grows | Higher nominal concurrency per rank without manual retuning. |
| **Multi-GPU DP > 1** | Independent mux per rank (`serve/dp.rs`) | Per-rank | Each rank exports `kv_used_milli`, `decode_occupied_extent`, queue depth | DP router steers new requests away from KV-hot or queue-saturated ranks. |
| **Short / Medium context** (`512–8K`) | Prefix-heavy multi-turn chat | Binding on hybrid models (`Tier 1 <= 20%`) | `prefix_pressure` + `ItlTracker` + `cache_first` admission | High prefix hit rate (`78–88%` under 2x–2.5x load) dominates latency and throughput. |
| **Long context** (`32K–128K`) | Chunked prefill + large VMM KV | Dynamic `KvBudget` takes over above load-time `request_bytes` | `kv_used >= 0.92` halts rung widening; `itl_floor` prevents cold-start starvation during 140 ms prefill chunks; `CodelQueueGuard` never false-sheds `c <= capacity` | SRPF + aging prevents a 128K prompt from starving concurrent short prompts while `KvBudget` prevents OOM before admission. |

---

## 7. Verification and Regression Protection

Host-scheduler invariants are guarded by three complementary layers:

1. **Formal Lean 4 Contracts (`scripts/lean_correctness_ci.sh`)**:
   * `kv_budget.v1` (`Plow.KvBudget`): proves Tier 0–3 non-overlap, host-RAM reserve compliance, zero-ring safety, and spill-headroom bounds — fed directly by real `GpuMemoryBudget::compute` + `auto_nominal_slots` outputs across H100, L4, B200, and MI350X shapes (`dst_real_budget_outputs_satisfy_lean_kv_budget_contract`).
   * `mux_sched.v1` (`Plow.MuxSched`): proves Monotonic Burst Draining, Nominal Steady-State Floor, dwell/hysteresis bounds, and objective ITL preservation — fed directly by real `RungController::decide` transition traces (`dst_real_rung_controller_traces_satisfy_lean_mux_sched_contract`).
   * `kv_tier_trace.v1` (`Plow.KvTier`): proves exact `reclaimable_slots` accounting and DMA/hold safety across `KvStore` execution traces.
2. **CPU-Only Deterministic Simulation Tests (`crates/plowrt/src/sched/sim_tests.rs`, `memory/kv_store.rs`)**:
   * Multi-GPU/model Tier-1 budget matrix (H100, L4, B200, MI350X, TP scaling, full-attention vs hybrid).
   * Closed-loop actuator-lag burst simulator and **16-seed randomized multi-wave chaos simulator** (`72,000+` ticks across random Poisson arrivals, bimodal short/long prompts, multi-wave bursts, and warm-cache cooldowns) asserting bounded reversals, cooldown re-arming, and hardware-speed wall-clock invariance (`5 ms` / `25 ms` / `150 ms` ticks).
   * `KvStore` churn-aware `device_pressure_at` test proving active spill/restore churn snaps to `>= 0.90` and decays cleanly below `0.65` on quiescent warm cache.
   * Regression guards verifying `Utilization` cannot bypass `kv_overloaded` or `expansion_pressure_capped`, cold-start long-context/slow-HW never starves below `itl_floor`, warm LRU caches never trap TTS/ASR/full-attention engines, and co-resident voice turns do not cause false LLM contractions.
3. **Live Multi-Wave & Randomized Traffic Replay**:
   * Production single-ramp (`0.88x -> 2.0x -> 2.5x -> 3.0x -> 0.88x`) and multi-wave + seeded Poisson micro-burst (`warm -> wave1 2.5x -> cool 0.5x -> random micro-bursts -> wave3 3.0x -> cool 0.6x`) sweeps with zero manual scheduler overrides verify ITL p50/p90/p99, prefix cache hit rate, cooldown re-arming, zero oscillation reversals, and clean `CodelQueueGuard` behavior.
