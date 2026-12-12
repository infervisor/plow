# Packing concurrent ASR requests on one TPU v6e

| Decoder layer 0 | Packed width | Synchronized µs | Calibrated floor µs | Floor / synchronized | Dependent µs |
|---|---:|---:|---:|---:|---:|
| Qwen3-ASR | 5 | 251.6 | 83.5 | 33.2% | 70.4 |
| Qwen3-ASR | 6 | 261.5 | 88.4 | 33.8% | 73.1 |
| Qwen3-ASR | 8 | 265.8 | 98.3 | 37.0% | 77.6 |
| Cohere Transcribe 2 | 5 | 243.4 | 57.2 | 23.5% | 70.4 |
| Cohere Transcribe 2 | 6 | 222.9 | 61.7 | 27.7% | 61.2 |
| Cohere Transcribe 2 | 8 | 256.1 | 70.9 | 27.7% | 74.5 |

Layer 0 ran widths 8, 5, 6, 6, 5, 8, with 700 iterations per measurement. Active rows used the same hidden inputs, mixed positions and populated KV banks. Every active BF16 output matched its width-eight counterpart byte for byte. The calibrated bandwidth and compute ceilings were 854.5 GB/s and 459.4 BF16 TFLOP/s. The synchronized column includes one host wait per invocation. The dependent column amortizes waits and can reuse resident data. The floor assumes one logical weight pass and excludes intermediate traffic.

| Full decoder, one token per live request | Width eight µs | Additional width | Additional width µs | Step time saved |
|---|---:|---:|---:|---:|
| Qwen3-ASR | 3,288 | 5 | 2,560 | 22.2% |
| Cohere Transcribe 2 | 1,003 | 6 | 843 | 15.9% |

Full decoders ran 120 synchronized iterations in each of four alternating-order measurements (8, candidate, candidate, 8). The programs received distinct positions and token IDs per slot with initially empty state. Active output IDs agreed. The additional executables occupy 53.5 MiB for Qwen and 24.1 MiB for Cohere on disk.

## Mixed serving

Both models remained resident on one chip and shared an HTTP endpoint. The two arms used the same server binary, checkpoint weights, tokenizer and 16 English utterances (5.6–29.4 s). Qwen used four-token scalar decode with FP8 decoder weights and BF16 activations. Cohere used EOS-aware eight-token scalar decode with BF16 weights and scalar Pallas attention. The control widths were 1, 2, 4, 8, 16 and 32. The candidate added 5 for Qwen and 6 for Cohere. Each request kept its own KV state. All concurrency values below describe offered client load. The server used its existing admission and scheduling policy.

| Sustained clients | Control req/s | Extra widths req/s | Control p99 ms | Extra widths p99 ms |
|---:|---:|---:|---:|---:|
| 1 | 15.17 | 15.15 | 217 | 217 |
| 4 | 25.57 | 25.33 | 529 | 510 |
| 8 | 41.33 | 42.47 | 429 | 432 |
| 12 | 47.33 | 49.37 | 559 | 542 |
| 16 | 54.74 | 54.42 | 642 | 645 |
| 32 | 64.15 | 64.11 | 1073 | 1071 |

Values are means of two runs of the same seeded plan. At 8, 16 and 32 clients, each arm processed 384 uploads per run, in control/candidate/candidate/control order. At 1, 4 and 12 clients each arm ran 128 uploads twice. Sustained clients issue another request on completion. Comparing arms at the same client count uses identical model and clip assignments.

| Arrival pattern at 32 clients | Control req/s | Extra widths req/s | Control p99 ms | Extra widths p99 ms | Extra-width misses over 2 s |
|---|---:|---:|---:|---:|---:|
| Bursts of 32 uploads | 46.64 | 46.80 | 679 | 682 | 0 |
| Random, 48 offered req/s | 47.82 | 47.83 | 770 | 756 | 0 |
| 24 → 48 → 24, high phase | 46.50 | 46.69 | 887 | 876 | 0 |
| 32 → 64 → 32, high phase | 59.31 | 58.75 | 1129 | 1243 | 0 |

Step traffic doubles simultaneous arrivals per period, then recovers. The high-phase rate counts completions inside its wall-clock window. Its p99 includes queueing for every arrival in that phase through eventual completion. The per-route results and backlog at each transition are in the [measurement table](comparison.csv).

The clearest benefit was at 12 sustained clients. The added widths raised throughput 4.3% and reduced p99 by 17 ms. At 32 clients throughput stayed within 0.1% of control. During the 64 req/s surge the extra widths increased high-phase p99 by 115 ms. Keep them opt-in for deployments with a measured concentration of five or six live decoder requests. The stock packets handled variable traffic well.

## Packing and accuracy

- qwen3-asr used the added executable 2,813 times. Padding fell from 14.7% to 12.1% of launched decoder rows.
- cohere-transcribe-2 used the added executable 6,464 times. Padding fell from 18.8% to 15.2% of launched decoder rows.
- Across 8,192 paired uploads per arm, every request completed and every transcript matched both its serial reference and its paired control. There were 0 deadline misses across both arms.
- The 100-utterance held-out gate passed at concurrency 1, 16 and 32 on each candidate. Qwen WER was 3.075% and Cohere WER was 2.397%, equal to their controls.
- 16 paced, manually committed Realtime turns completed with eight clients shared between the models. Both routes emitted incremental text and matched their serial transcripts. This check used one clip per route. The separate automatic endpoint smoke split the three-clip pause fixture into five turns on both routes.

## Reproduction

At compiler commit `095dba3be`, add `decode_rungs = [5]` to the Qwen experimental recipe and `decode_rungs = [6]` to the Cohere recipe under `[emit]`. Both retain `decode_slots = 32`. The compiler reproduced all 11 Qwen and 14 Cohere module/signature pairs byte for byte and the same pipeline fields as the measured objects. The strict recipe checker verified both object sets. [Qwen recipe](../../../scripts/campaign/recipes/qwen3-asr.tpu-v6e.greedy4-decoder-w8a16.toml) · [Cohere recipe](../../../scripts/campaign/recipes/cohere-transcribe-2.tpu-v6e.greedy8-pallas-bf16.toml)
