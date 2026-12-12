# Decoder synchronization and Pallas on one TPU v6e

| Layer 0 | Active slots | Synchronized µs | Modeled floor µs | Floor / synchronized | Dependent µs | Floor / dependent | Gated Pallas Δ vs paired XLA, sync µs |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen3-ASR | 1 | 257.0 | 63.8 | 24.8% | 75.9 | 84.1% | -18.8 |
| Qwen3-ASR | 2 | 238.5 | 68.8 | 28.8% | 53.4 | 128.8% | — |
| Qwen3-ASR | 4 | 227.4 | 78.6 | 34.6% | 63.5 | 123.8% | +15.1 |
| Qwen3-ASR | 8 | 263.8 | 98.3 | 37.3% | 78.3 | 125.5% | — |
| Qwen3-ASR | 16 | 309.5 | 137.7 | 44.5% | 112.8 | 122.0% | +25.7 |
| Qwen3-ASR | 32 | 450.8 | 216.4 | 48.0% | 260.4 | 83.1% | +21.1 |
| Cohere Transcribe 2 | 1 | 221.3 | 38.9 | 17.6% | 50.5 | 77.0% | -2.6 |
| Cohere Transcribe 2 | 2 | 221.9 | 43.5 | 19.6% | 54.1 | 80.4% | — |
| Cohere Transcribe 2 | 4 | 263.5 | 52.6 | 20.0% | 141.5 | 37.2% | -10.2 |
| Cohere Transcribe 2 | 8 | 266.6 | 70.9 | 26.6% | 86.0 | 82.3% | — |
| Cohere Transcribe 2 | 16 | 320.1 | 107.3 | 33.5% | 141.0 | 76.1% | +1.8 |
| Cohere Transcribe 2 | 32 | 467.8 | 180.3 | 38.5% | 221.4 | 81.5% | -0.1 |

Each cell used 300 launches with resident checkpoint weights, fixed replay positions and a 1,024-token cache. Qwen used FP8 matrix storage with BF16 activations. Cohere used BF16. The synchronized column includes one host wait per launch. The dependent column feeds the output hidden rows into the next invocation and waits once. The model counts a weight pass and the allocated KV extent against 854.54 GB/s and 459.45 BF16 TFLOP/s. Repeated layers can reuse cached weights, and short positions can read fewer bytes than the modeled extent. Values above 100% need a traffic or cache-residency measurement before certification.

## Two consecutive checkpoint layers

| Model | Slots | Two dispatches / one executable, synchronized µs | Two dispatches / one executable, dependent µs | Hidden relative L2 |
|---|---:|---:|---:|---:|
| Qwen3-ASR | 1 | 321.0 / 316.6 | 150.6 / 134.7 | 0.496% |
| Qwen3-ASR | 4 | 318.0 / 306.3 | 143.5 / 133.3 | 0.197% |
| Qwen3-ASR | 16 | 430.0 / 475.9 | 237.5 / 267.6 | 0.197% |
| Qwen3-ASR | 32 | 731.8 / 628.7 | 540.5 / 421.3 | 0.197% |
| Cohere Transcribe 2 | 1 | 275.6 / 261.3 | 104.1 / 65.0 | 0.267% |
| Cohere Transcribe 2 | 4 | 303.7 / 288.9 | 124.8 / 90.7 | 0.073% |
| Cohere Transcribe 2 | 16 | 490.8 / 472.3 | 287.7 / 230.9 | 0.073% |
| Cohere Transcribe 2 | 32 | 778.1 / 697.7 | 446.2 / 411.7 | 0.073% |

Control, candidate, candidate, control order with 250 iterations per arm. The control enqueues both layer programs with a device-buffer dependency and one terminal wait. It also has a dependent chain measurement across successive pairs. The candidate calls both layers inside one compiled executable. Both arms use distinct checkpoint weights and KV state for each layer. The CSV records the two ABBA-arm times per implementation as well as their means. The shipped ASR decoder already emits a full decoder stack in one PJRT program. The CUDA/HIP persistent interpreter uses device-specific execution and synchronization primitives. On TPU, XLA decides the internal kernel boundaries of the compiled stage.

## Pallas candidates

Four output-channel tile sizes (128, 512, 2,048 and 4,096) fused the vocabulary projection and local top-1 reduction. Each tile returned its score and lowest maximizing token ID. Against a warmed JAX/XLA dot and argmax, output IDs matched on all eight model/width fixtures. The CSV includes mean synchronized times from forward and reverse sweeps with 60 iterations per arm. Qwen’s head accounted for 311 MB of FP8 weights and Cohere’s for 34 MB of BF16 weights. This isolated screen used synthetic BF16 hidden rows and the checkpoint tables.

The gated projection card computes both input projections and the rounded BF16 SiLU product in the same tile. The feed-forward output projection stays in the surrounding graph. Each width used two interleaved 250-launch runs per implementation on layer 0. The CSV includes both tile sizes and both timing modes. The full-decoder test replaced every layer at one active slot using tile 1,024.

| Full decoder path | XLA | Pallas | Unit |
|---|---:|---:|---|
| Qwen3-ASR | 2263.8 | 2240.9 | µs / one token |
| Cohere Transcribe 2 | 1465.2 | 1492.4 | µs / four tokens |

A second attention card fetched the first 128 self-KV rows in native layout when the position was below 128 and selected a dense XLA fallback from position 128 onward. Boundary replays used positions 127, 128 and 1,023. Multi-slot replays used either short or mixed lengths. The populated replays initialized every KV argument with deterministic nonzero BF16 values and reused the same initial tensors in both arms. See the CSV for accuracy and latency per case.

## HTTP concurrency and active decoder width

| Concurrent uploads | Mixed goodput (req/s) | Aggregate p99 (ms) | Qwen / Cohere mean selected width | Qwen / Cohere synchronized efficiency | Qwen / Cohere dependent efficiency |
|---:|---:|---:|---:|---:|---:|
| 1 | 19.43 | 156 | 1.00 / 1.00 | 24.8% / 17.6% | 84.1% / 77.0% |
| 4 | 48.56 | 309 | 2.48 / 1.99 | 29.8% / 19.1% | 116.7% / 66.0% |
| 8 | 68.22 | 425 | 4.34 / 4.15 | 34.7% / 20.6% | 124.0% / 42.2% |
| 16 | 84.76 | 553 | 7.54 / 7.54 | 36.5% / 26.0% | 122.8% / 78.2% |
| 32 | 92.83 | 714 | 14.06 / 12.28 | 41.5% / 30.4% | 109.8% / 73.3% |
| 64 | 97.55 | 923 | 19.53 / 17.20 | 42.9% / 32.7% | 89.5% / 79.7% |

One 96-request sustained cell per concurrency with equal model shares, a two-second SLO and both models resident. All 576 transcripts matched the serial result for their route. The efficiency columns divide summed modeled floors by summed layer replay times, weighted by each observed width. Each scalar dispatch counts once even when it returns several tokens. These estimates cover layer 0. The full-decoder measurements include the internal token steps. The decode certification target is 80%. All six synchronized cells fell short for both routes. Dependent replay can reuse weights between iterations. HTTP p99 includes acoustic processing, queueing and token generation.

## Serving comparisons

Values are control → candidate, averaged across completed runs for each arm. The goodput deadline was two seconds. The CSV includes per-route percentiles, WER, and transcript comparisons for the same model and clip. Each upload cell used 96 requests, except for the acoustic comparison which used 128.

| Change | Arrival | Concurrency | Goodput (req/s) | p50 (ms) | p99 (ms) |
|---|---|---:|---:|---:|---:|
| Qwen scalar 1 → 2 tokens | sustained | 1 | 11.91 → 13.53 | 73.0 → 63.6 | 254.0 → 221.6 |
| Qwen scalar 1 → 2 tokens | sustained | 4 | 37.73 → 37.70 | 93.6 → 92.0 | 321.1 → 321.8 |
| Qwen scalar 1 → 2 tokens | sustained | 32 | 59.77 → 60.52 | 435.0 → 430.3 | 1407.8 → 1401.0 |
| Qwen scalar 1 → 4 tokens | sustained | 1 | 11.91 → 14.44 | 73.0 → 61.9 | 254.0 → 206.0 |
| Qwen scalar 1 → 4 tokens | sustained | 4 | 37.73 → 37.62 | 93.6 → 92.6 | 321.1 → 324.6 |
| Qwen scalar 1 → 4 tokens | sustained | 32 | 59.77 → 60.81 | 435.0 → 430.5 | 1407.8 → 1400.2 |
| Cohere scalar 4 → 8 tokens | sustained | 1 | 42.18 → 42.96 | 19.1 → 18.5 | 73.3 → 71.4 |
| Cohere scalar 4 → 8 tokens | sustained | 4 | 68.63 → 68.88 | 50.2 → 49.7 | 204.0 → 207.8 |
| Cohere scalar 4 → 8 tokens | sustained | 32 | 108.92 → 109.99 | 240.7 → 237.4 | 842.6 → 835.9 |
| Cohere 4 tokens, EOS-aware loop | sustained | 1 | 42.19 → 43.92 | 19.1 → 18.9 | 73.5 → 71.2 |
| Cohere 4 tokens, EOS-aware loop | sustained | 4 | 67.43 → 68.91 | 49.6 → 48.3 | 205.7 → 204.2 |
| Cohere 4 tokens, EOS-aware loop | sustained | 32 | 109.00 → 108.86 | 239.7 → 244.7 | 841.4 → 844.4 |
| Qwen 4 tokens, EOS-aware loop | sustained | 1 | 11.26 → 13.21 | 87.5 → 66.4 | 281.5 → 229.6 |
| Qwen 4 tokens, EOS-aware loop | sustained | 4 | 37.80 → 37.95 | 92.5 → 93.0 | 322.9 → 328.9 |
| Qwen 4 tokens, EOS-aware loop | sustained | 32 | 60.66 → 60.12 | 432.2 → 426.0 | 1403.0 → 1406.7 |
| Cohere EOS-aware 8, Pallas prefix | sustained | 1 | 49.41 → 52.25 | 17.0 → 16.1 | 62.7 → 58.8 |
| Cohere EOS-aware 8, Pallas prefix | sustained | 4 | 67.84 → 67.02 | 49.9 → 50.3 | 209.9 → 207.7 |
| Cohere EOS-aware 8, Pallas prefix | sustained | 32 | 108.66 → 108.34 | 244.4 → 244.8 | 851.5 → 855.9 |
| Cohere scalar 4 → EOS-aware 8 | sustained | 1 | 42.28 → 49.70 | 19.4 → 16.6 | 73.9 → 61.5 |
| Cohere scalar 4 → EOS-aware 8 | sustained | 4 | 68.89 → 69.61 | 49.3 → 49.4 | 200.7 → 201.8 |
| Cohere scalar 4 → EOS-aware 8 | sustained | 32 | 108.60 → 109.71 | 244.6 → 238.8 | 845.0 → 843.2 |
| Mixed routes, Pallas gated projection | sustained | 1 | 19.61 → 19.62 | 44.4 → 45.1 | 153.2 → 153.1 |
| Mixed routes, Pallas gated projection | sustained | 4 | 48.74 → 48.49 | 75.1 → 77.4 | 302.5 → 289.9 |
| Mixed routes, Pallas gated projection | sustained | 32 | 92.62 → 92.68 | 281.3 → 280.5 | 710.1 → 712.8 |
| Mixed routes, smaller encoder windows | sustained | 1 | 18.56 → 18.68 | 45.3 → 44.8 | 155.3 → 152.9 |
| Mixed routes, smaller encoder windows | sustained | 16 | 79.48 → 78.59 | 165.9 → 165.5 | 485.4 → 496.4 |
| Mixed routes, smaller encoder windows | sustained | 32 | 87.21 → 87.60 | 296.3 → 289.7 | 705.8 → 706.3 |
| Mixed routes, smaller encoder windows | sustained | 64 | 95.77 → 95.56 | 504.3 → 507.8 | 1104.2 → 1103.9 |
| Mixed routes, Qwen scalar 1 → 4 tokens | burst | 1 | 6.66 → 6.96 | 44.3 → 39.0 | 153.4 → 125.7 |
| Mixed routes, Qwen scalar 1 → 4 tokens | burst | 32 | 70.48 → 70.14 | 293.3 → 293.6 | 399.2 → 407.7 |
| Mixed routes, Qwen scalar 1 → 4 tokens | burst | 64 | 83.12 → 83.21 | 472.5 → 466.9 | 675.3 → 673.8 |
| Mixed routes, Qwen scalar 1 → 4 tokens | random | 1 | 7.82 → 11.01 | 2221.0 → 1806.5 | 4342.8 → 3567.2 |
| Mixed routes, Qwen scalar 1 → 4 tokens | random | 32 | 68.64 → 69.46 | 175.8 → 176.9 | 709.2 → 704.6 |
| Mixed routes, Qwen scalar 1 → 4 tokens | random | 64 | 68.56 → 69.39 | 172.1 → 173.9 | 711.8 → 712.7 |
| Mixed routes, Qwen scalar 1 → 4 tokens | sustained | 1 | 19.67 → 22.74 | 44.6 → 38.4 | 153.0 → 125.2 |
| Mixed routes, Qwen scalar 1 → 4 tokens | sustained | 32 | 92.28 → 93.18 | 278.2 → 283.3 | 715.3 → 706.2 |
| Mixed routes, Qwen scalar 1 → 4 tokens | sustained | 64 | 98.26 → 98.18 | 494.9 → 499.8 | 923.6 → 920.1 |

The scalar token count applies only while one request is ready on that route. Packed rows still advance one token each. The EOS-aware arms use a bounded StableHLO loop with a fixed token-vector result. The encoder-window comparison adds 200/400/600-frame programs for Qwen and 400/600/1,200-frame programs for Cohere. Both models retain their full windows.

## Transcript and streaming gates

- Qwen (control) held-out English WER was 3.075% on 100 clips with 0 errors. The CSV reports each concurrency.
- Qwen (four) held-out English WER was 3.075% on 100 clips with 0 errors. The CSV reports each concurrency.
- Qwen (canonical) held-out English WER was 3.075% on 100 clips with 0 errors. The CSV reports each concurrency.
- Cohere (canonical-cohere) held-out English WER was 2.397% on 100 clips with 0 errors. The CSV reports each concurrency.
- Cohere (card-cohere) held-out English WER was 2.397% on 100 clips with 0 errors. The CSV reports each concurrency.
- Qwen (acoustic-qwen) held-out English WER was 3.127% on 100 clips with 0 errors. The CSV reports each concurrency.
- Cohere (acoustic-cohere) held-out English WER was 2.397% on 100 clips with 0 errors. The CSV reports each concurrency.
- Control paced Realtime traffic at concurrency 16 completed 96/96 sessions with serial transcript parity across burst, sustained, random arrivals.
- Four paced Realtime traffic at concurrency 16 completed 96/96 sessions with serial transcript parity across burst, sustained, random arrivals.
- Across the two streaming arms, 18/18 route/clip/arrival combinations produced identical final text.

## Rebuilt Qwen recipe

- At concurrency 1 the rebuilt object set delivered 14.41 req/s with a mean run p50 of 62.0 ms (2 runs).
- At concurrency 4 the rebuilt object set delivered 37.32 req/s with a mean run p50 of 94.7 ms (2 runs).
- At concurrency 32 the rebuilt object set delivered 61.39 req/s with a mean run p50 of 429.8 ms (2 runs).

## Full Cohere decoder with prefix attention

The four-token program at initial position 31 took 1463.2 → 1378.4 µs with Pallas short-prefix self-attention in all eight layers. Both programs returned the same four IDs for the timed fixture.

- Populated state, position 31, four-token decoder time 1453.0 → 1381.5 µs.
- Populated state, position 127, four-token decoder time 1434.7 → 1419.0 µs.
- Populated state, position 128, four-token decoder time 1461.8 → 1411.9 µs.
- Populated state, position 900, four-token decoder time 1464.1 → 1428.9 µs.
- Selecting a short-cache or full-cache program once per four-token launch took 1460.0 → 1534.6 µs at position 31 with XLA attention on the short branch. The full branch starts when any of the four token positions would reach 128.
- Selecting a short-cache or full-cache program once per four-token launch took 1454.5 → 1406.1 µs at position 31 with Pallas attention on the short branch. The full branch starts when any of the four token positions would reach 128.

## Repeated mixed serving on the rebuilt object set

| Concurrent uploads | Control → candidate goodput (req/s) | Control → candidate p99 (ms) |
|---:|---:|---:|
| 1 | 19.79 → 22.57 | 150.6 → 126.7 |
| 4 | 48.83 → 41.85 | 292.0 → 370.1 |
| 8 | 68.41 → 67.40 | 421.2 → 414.2 |
| 16 | 84.47 → 85.21 | 554.7 → 557.0 |
| 32 | 94.44 → 93.63 | 683.3 → 698.3 |
| 64 | 97.92 → 97.95 | 925.5 → 922.1 |

Two sustained 96-upload runs per cell and arm using the same traffic plan. All control completions met the two-second SLO. Compared with one-token Qwen, the rebuilt packet adds a four-token scalar decoder. The Cohere object set is identical.

## Rebuilt Cohere programs

Solo sustained arrivals, 96 uploads per concurrency and two runs per arm. The four-token arm uses the original scalar implementation. The eight-token arms stop on EOS.

| Concurrency | Four tokens, req/s | EOS-aware eight, req/s | Eight + Pallas, req/s | Eight + Pallas p50 / p99, ms |
|---:|---:|---:|---:|---:|
| 1 | 42.28 | 49.29 | 53.32 | 15.6 / 57.9 |
| 4 | 68.89 | 68.65 | 69.04 | 49.1 / 204.6 |
| 32 | 108.60 | 110.66 | 111.15 | 242.2 / 833.9 |

The catalog-built scalar layer was replayed with populated KV at positions 127, 128 and 1,023. The reference is the XLA control output on the same input. The CSV includes each position and both timing modes.

## Qwen token count with the EOS-aware Cohere decoder

Equal model shares, two sustained 128-upload runs per arm. Both routes stayed resident.

| Concurrency | Qwen one token, req/s | Two tokens | Four tokens |
|---:|---:|---:|---:|
| 1 | 19.37 | 21.37 | 22.53 |
| 4 | 48.86 | 46.83 | 43.47 |
| 8 | 64.25 | 64.36 | 64.20 |

## Two-route recipe comparison

Both arms use four-token Qwen and EOS-aware eight-token Cohere. The candidate adds the short-prefix Pallas card to Cohere. Each arm serves 3,456 uploads across six concurrency limits and three arrival patterns, with a two-second SLO and two repeats. Random arrivals target 75 requests/s. The CSV includes each pattern and route.

| Sustained concurrency | XLA → Pallas goodput (req/s) | XLA → Pallas p99 (ms) | Candidate Qwen / Cohere modeled sync efficiency |
|---:|---:|---:|---:|
| 1 | 23.55 → 23.86 | 125.7 → 126.1 | 24.8% / 17.8% |
| 4 | 44.19 → 43.81 | 379.7 → 449.3 | 30.0% / 19.4% |
| 8 | 68.17 → 67.51 | 422.8 → 426.6 | 34.7% / 20.4% |
| 16 | 84.24 → 85.05 | 557.5 → 553.3 | 37.0% / 26.0% |
| 32 | 93.95 → 94.40 | 702.5 → 689.8 | 42.7% / 30.4% |
| 64 | 98.04 → 98.43 | 925.0 → 919.5 | 44.9% / 33.1% |

3,456/3,456 uploads produced the same final text across arms. The scalar Cohere efficiency estimate uses the populated position-127 layer replay. The remaining widths use the original matched layer timings. These launch-weighted estimates do not measure device HBM counters. Short prefixes, cache reuse and multiple scalar tokens per dispatch affect the relationship to end-to-end time.

XLA streaming completed 96/96 paced sessions at concurrency 16 with live text and serial transcript parity. Qwen / Cohere p95 time from audio commit to first text was 34.8 / 32.0 ms.

Pallas streaming completed 96/96 paced sessions at concurrency 16 with live text and serial transcript parity. Qwen / Cohere p95 time from audio commit to first text was 34.6 / 32.1 ms.

### Upload deadline

- XLA deadline misses occurred in random at concurrency 1 (80/192).
- Pallas deadline misses occurred in random at concurrency 1 (77/192).

## Reproduction

Generate layer 0 with the matching ASR recipe and compiled decode width. Pass its step tensor map to `campaign.py block-bench --bindings --chain-hidden`. Add `--state-bindings` for a populated cache and `--control-objects` for an interleaved comparison. For two separate decoder layers pass both program names, in order and comma-separated, to `packet_bench --tpu`. For serving, use `campaign.py serve-bench --bucket-metrics` and difference consecutive occupancy snapshots. See the [TPU bring-up commands](../../../docs/bringup/agent-tools.md) and [ASR recipe and serving commands](../../../docs/runtime/asr.md).

The libtpu SHA-256 was `13fe4b883a085db3bce929eea75d0c93dab8ad245694e2d4598826765dbdb951`, the measured ceilings file SHA-256 was `a790eb28e6467350398be8ba11c25589722fc8ea90721fb9339fb559937fa227`, and the mixed audio manifest SHA-256 was `9866e847037f507f03820a47e2f2c127b98e5d42fd9d9ec7304f204dccb168bf`.

The final mixed run used server SHA-256 `2a8c6d981bef008d0952ec973c6227ca8940e92c3e25afd343adcc763378199a`, Qwen object-set SHA-256 `b876656a2aa13e8102173169e9fd53148e8b2c1370cebce7003f96db3df2c4b1` and Cohere object-set SHA-256 `2f3a16896e00bd3bb8b6c6634687624da6cf70662c06f642fefab8ed71707d94`. Pallas harvest and numerical checks used JAX and jaxlib 0.11.2 inside the Nix environment. A fresh offline build of the separate TPU Python shell exceeded the local scratch capacity.
