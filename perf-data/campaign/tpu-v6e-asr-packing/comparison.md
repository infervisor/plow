# Continuous ASR packing and Pallas attention on one TPU v6e

| Decoder layer 0, BF16, 1,024-token context | Launch µs | Floor µs | Floor efficiency | Difference from identical XLA shape |
|---|---:|---:|---:|---:|
| Qwen3-ASR-1.7B, 8 slots | 286.01 | 157.19 | 54.96% | XLA baseline |
| Qwen3-ASR-1.7B, 16 slots | 313.39 | 196.57 | 62.72% | XLA baseline |
| Qwen3-ASR-1.7B, 32 slots | 478.14 | 275.33 | 57.58% | XLA baseline |
| Cohere Transcribe 2, 8 slots | 260.76 | 70.85 | 27.17% | XLA baseline |
| Cohere Transcribe 2, 16 slots | 344.73 | 107.34 | 31.14% | XLA baseline |
| Cohere Transcribe 2, 32 slots | 446.93 | 180.31 | 40.34% | XLA baseline |
| Qwen, 1 slot, XLA, trial 1 | 250.39 | 122.73 | 49.02% | baseline |
| Qwen, 1 slot, Pallas, trial 1 | 265.61 | 122.73 | 46.21% | +15.22 µs |
| Qwen, 1 slot, XLA, trial 2 | 259.08 | 122.73 | 47.37% | baseline |
| Qwen, 1 slot, Pallas, trial 2 | 264.67 | 122.73 | 46.37% | +5.59 µs |

The calibration measured 854.54 GB/s and 459.45 BF16 TFLOP/s. Plow measured 750 synchronized launches at each wide shape with real weights and positions 3, 31, 63 and 127. The same weights serve all active slots. Each lane agreed with its scalar block within 0.67% relative L2. The floor counts one traversal of the declared weights and KV extents. It estimates logical traffic, including masked KV, and does not measure HBM transactions. The 80% decode certificate remains outstanding.

## Kernel comparisons

Each Qwen full-layer trial used two 1,000-launch arms per implementation with the same checkpoint, token position and inputs. All four Pallas arms matched the scalar reference bit for bit. The second trial reversed the arm order in the second pair. Both trials favored XLA.

Each cell below gives **XLA / Pallas** in synchronized µs, averaged across two 200-launch arms on resident BF16 inputs. The headwise implementation fuses both attention products and softmax. The paged implementation uses 128-token pages and per-request lengths. The native-page experiment gives both implementations already paged inputs to isolate the cost of changing layout. The decode microbenchmarks include host synchronization.

| Attention operation, 16 requests | Headwise | Paged with conversion | Native pages |
|---|---:|---:|---:|
| qwen-self | 166.8 / 254.0 | 150.3 / 472.6 | 148.0 / 456.7 |
| cohere-self | 134.7 / 180.0 | 133.8 / 302.3 | 129.0 / 283.5 |
| cohere-cross | 192.3 / 220.5 | 173.3 / 299.8 | 149.9 / 288.0 |

The headwise Qwen microbenchmark at one request favored Pallas by 3.6%. The enclosing real layer reversed that result. At 16 requests, changing the KV layout alone also left paged attention behind XLA on both models.

On the standalone Qwen acoustic encoder layer at full valid length, substituting 128×128 tiled Pallas FlashAttention changed the XLA time of 145.87 µs to 142.28 µs. Its output differed from the independent FP32 oracle by 0.235% relative L2. Its BF16 output differed from the XLA control. The two paired Pallas/XLA timing ratios were 0.948 and 1.006.

On the standalone Cohere acoustic encoder layer at full valid length, substituting 128×128 tiled Pallas FlashAttention changed the XLA time of 207.54 µs to 266.28 µs. Its output differed from the independent FP32 oracle by 0.323% relative L2. Its BF16 output differed from the XLA control. The two paired Pallas/XLA timing ratios were 1.287 and 1.279.

## Mixed serving

Both models shared one chip. Each had its own weights, KV pool and FIFO ingress. The control served four-slot cohorts. The candidate compiled widths 1, 2, 4, 8, 16 and 32 per model. It returned completed requests immediately and refilled slots at token boundaries. All comparisons used the same short English clip manifest, model mix, seed and 2,000 ms SLO. Goodput counts successful responses within that SLO. The wide-grid screen issued 64 uploads per point. The repeated comparison issued 96 per point, twice, at each offered Poisson rate. Burst and sustained points use closed-loop traffic.

| Concurrency 64 | Offered random rate | Control → packed goodput, req/s | Control → packed p99, ms |
|---|---:|---:|---:|
| burst | closed loop, series 35 | 33.93 → 65.38 | 1814.56 → 866.57 |
| sustained | closed loop, series 35 | 31.60 → 76.89 | 2131.60 → 1195.99 |
| random | 35 | 28.53 → 36.10 | 1037.80 → 525.31 |
| burst | closed loop, series 55 | 33.09 → 65.33 | 1849.18 → 865.38 |
| sustained | closed loop, series 55 | 31.39 → 76.78 | 2232.11 → 1198.20 |
| random | 55 | 29.76 → 50.74 | 1796.29 → 891.25 |

The screen, repeated comparison and width-isolation experiment completed 8,832 uploads across both arms with zero errors or transcript mismatches against serial decoding. Each reported endpoint statistic is the mean of the two repeat-level values. The CSV preserves each repeat and all concurrency levels. In the short sustained screen at concurrency 3 and 4, goodput rose while p99 increased from 325 to 379 ms and from 377 to 467 ms respectively. A tighter latency target needs its own traffic qualification.

## Accuracy and streaming

| Model | Held-out English WER | Errors at concurrency 1 / 16 / 32 | 100-clip time at concurrency 32, 4-slot → packed |
|---|---:|---:|---:|
| Qwen3-ASR-1.7B | 3.022% | 0 / 0 / 0 | 4.807 → 1.813 s |
| Cohere Transcribe 2 | 2.397% | 0 / 0 / 0 | 1.762 → 0.834 s |

The Realtime test paced PCM at audio speed, then measured time from commit acknowledgement to first text. Each arm ran 96 sessions split across both models under burst, sustained and seeded random traffic at concurrency 16.

| Model | First text p50, 4-slot → packed (ms) | First text p99 (ms) | Completion p99 (ms) |
|---|---:|---:|---:|
| qwen3-asr | 33.2 → 20.3 | 88.2 → 51.4 | 202.6 → 199.3 |
| cohere-transcribe-2 | 24.8 → 11.7 | 55.7 → 40.2 | 208.6 → 205.3 |

All streaming finals matched their serial transcription. Every session emitted multiple deltas. These timings begin after audio commit. The upload and streaming loads were measured separately.

## Isolating the effect of intermediate widths

Both arms used the same runtime, weights, 32-slot allocation and immediate completion/refill. Both loaded identical executables. The control manifest exposed widths 1 and 32 to the scheduler. The candidate also exposed 2, 4, 8 and 16. Each sustained point had two repeats of 96 mixed uploads.

| Concurrency | Goodput, widths 1 and 32 → full ladder (req/s) | p99 (ms) |
|---:|---:|---:|
| 3 | 15.51 → 25.11 | 645.38 → 371.69 |
| 8 | 22.19 → 47.11 | 1391.21 → 613.55 |
| 64 | 68.58 → 76.64 | 1342.51 → 1194.97 |

The per-model launch counters recorded all six compiled widths during the repeated mixed run. Width switches reuse the same KV buffers. Use the decode bucket metrics to identify live-request counts that repeatedly incur padding.

## Reproduction

The BF16 packets used implementation `3177bbf1c` with the checkpoint revisions pinned in the v6e campaign recipes. The attention experiments used JAX and jaxlib 0.11.2 and PJRT libtpu SHA-256 `13fe4b883a085db3bce929eea75d0c93dab8ad245694e2d4598826765dbdb951`. For a paired decoder comparison, add `--control-objects CONTROL --bindings --inputs INPUTS.json` to the TPU block-bench invocation in the [bring-up guide](../../../docs/bringup/agent-tools.md).

| Artifact | SHA-256 |
|---|---|
| qwen full object inventory | `d8b6e6114de78ff9c60638c07445c82e3d6d5aac1f04a3a5c7b8ff4439a16fe8` |
| cohere full object inventory | `aa085c07a418b34beca0890876cb67567fac3298deb92e506fcdf3f354bce545` |
| Packed serving binary | `6a1b0fecf093d133a1dce96446f8ab2626a2dc373088c688b38b4a833501e452` |
