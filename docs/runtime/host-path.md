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

## 4. Host optimizations

The default build enables `mimalloc`, `fastokens`, `stringzilla`, `simd-base64` and `pulp`.
Packets and weights stay unchanged.

* `simd-base64` selects AVX2 or NEON at runtime for inputs of at least 64
  encoded bytes. Realtime ASR and raw TTS references require standard padding.
  Media data URLs also accept unpadded input and ASCII whitespace.
* `pulp` scores adjacent TTS time-stretch offsets in parallel. Each lane
  accumulates samples in order, with the earliest offset winning ties.
* `fastokens` enables `hf-tokenizer` and adds a BPE encoder. Hugging Face (HF)
  handles decoding and provides the fallback for unsupported configurations, failed
  load-time probes or encode errors. Probes cover every added token alone and
  in context, with and without special tokens. `PLOW_ENCODE_FAST=0` bypasses
  Fastokens. The Linux CLI bundles PCRE2. The dev shell and workspace set
  `PCRE2_SYS_STATIC=1` for this. Library consumers choose their own linkage.
  Keeping both encoders increases host memory. Check each checkpoint against HF
  before deploying, including its added tokens and normalization rules.
* The CLI and both host benchmarks use mimalloc by default. Library users
  retain control of their allocator. For the system allocator with the other
  optimizations enabled, use `--no-default-features --features fastokens,stringzilla,simd-base64,pulp`
  and append the desired backend features.
* StringZilla hashes complete VMM prefix blocks of at least 128 tokens. These
  hashes are process-local. The cache verifies token IDs on lookup. KV store
  keys and request routing use their existing hashes.
* StringZilla searches for reasoning delimiters in chunks of at least 8 bytes.
  At 32 bytes it can also skip clean prefixes when escaping JSON arguments
  or scanning tool markers that share a first byte. The Rust parser still
  resolves marker priority and holds partial markers across chunks.

Run the host benchmarks with the same Rust version and release profile.
The prefix hash benchmark alternates the Rust control and the selected implementation
and reports median nanoseconds per 8,192-token prompt. The routing
benchmark checks that the same rank wins every request and reports p50 and p99
nanoseconds for eight ranks. Admission times separate rehashing from keyed probes.

```sh
for features in hf-tokenizer hf-tokenizer,stringzilla; do
  nix develop --command cargo test --locked --release -p plowrt --lib \
    --no-default-features --features "$features" -- --ignored --nocapture --test-threads=1 \
    host_prefix_hash_microbench dp_route_microbench admission_pass_microbench \
    host_tool_microbench host_reasoning_microbench
done

# Set HOSTBENCH_TOKENIZER to the checkpoint's tokenizer.json.
nix develop --command cargo test --locked --release -p plowrt --lib \
  -- --ignored --nocapture --test-threads=1 \
  host_fastokens_parity host_base64_microbench host_stretch_microbench
```

The text benchmarks cover clean chunks, early matches, markup and escape-heavy
arguments. The TTS benchmark checks that SIMD selects the same overlap as the
scalar implementation for tones, near ties and mixed signals at 24 and 48 kHz.

Compare the system allocator with HF, mimalloc with HF, and the default
combination with Fastokens. Use the same checkpoint, release profile and CPU
allocation. Set `HOSTBENCH_TOKENIZER` to the checkpoint's `tokenizer.json`.
Repeat in different orders and compare medians.

```sh
export TOOLBENCH_TOKENIZER="$HOSTBENCH_TOKENIZER"
for features in hf-tokenizer hf-tokenizer,mimalloc fastokens,mimalloc; do
  nix develop --command cargo test --locked --release -p plowrt \
    --no-default-features --features "stringzilla,simd-base64,pulp,$features" \
    --test host_serve_bench --test tool_stream_bench -- --ignored --nocapture --test-threads=1
done
```

Linux reports server CPU from `/proc`. macOS reports process CPU including the
client. Compare CPU times within each platform. Both report process peak RSS
in KiB, server allocations and client-observed latency. The reference executor
measures HTTP, tokenization and streaming overhead. Validate model latency
separately on hardware before enabling a feature in deployment.

For a streaming comparison, set
`HOSTBENCH_CELLS=req_c64_t128,stream_c64_t16,stream_c64_t128`. The two
128-token cases use the same short prompt and concurrency. One buffers
the response and the other sends server-sent events. `HOSTCPU` reports the
server worker count, kernel CPU time and process context switches per token.
Linux also reports client CPU per token. On macOS, kernel time covers the
whole process and separate client CPU is unavailable. The four client threads
share the server's CPU affinity by default. Keep that placement consistent
when comparing builds and record any changes to `TOKIO_WORKER_THREADS`.

### SSE delivery

Chat and text completions send the first two events immediately. When the
next event follows the previous one by less than 500 µs, the server can
combine up to four complete events in one body chunk. It stops once the
chunk reaches 8 KiB, the stream ends, or a single 1 ms timer fires. Timer
resolution and scheduling can extend the wait. A timeout resets burst
detection. Clients should parse SSE blank lines across HTTP reads.

`HOSTSSE` reports tokens per token-bearing HTTP/1 chunk and the p50 and p99
time between those chunks as observed by the client. Compare these gaps
alongside time to first token and end-to-end latency. The `HOSTSERVE`
inter-token metric divides each gap by the number of tokens in that chunk,
so it can fall even when the time between deliveries rises. The harness
checks the token count and final `[DONE]` on each streamed response.
