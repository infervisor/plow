# Speech decoder specialization on one TPU v6e

| Decoder layer 0 | Time, 1 → 4 slots (µs) | Floor, 1 → 4 slots (µs) | Efficiency, 1 → 4 slots | Time difference per launch | Tokens/s gain |
|---|---:|---:|---:|---:|---:|
| Qwen3-ASR-1.7B | 263.57 → 272.11 | 122.73 → 137.50 | 46.57% → 50.53% | +8.54 µs | 3.87× |
| Cohere Transcribe 2 | 220.31 → 245.61 | 38.93 → 52.61 | 17.67% → 21.42% | +25.30 µs | 3.59× |
| Qwen3-TTS-1.7B CustomVoice | 276.15 → 262.11 | 118.44 → 120.32 | 42.89% → 45.90% | -14.04 µs | 4.21× |
| VoxCPM2 | 263.45 → 253.19 | 110.61 → 111.10 | 41.99% → 43.88% | -10.26 µs | 4.16× |

One BF16 decoder launch shares a set of weights across four independently positioned requests. Each request owns its KV state. Each timing is the mean of two synchronized arms measured in control, candidate, candidate, control order. Native Plow ASR packets used 1,000 launches per arm with a 1,024-token cache. TTS block screening used 500 synchronized JAX launches per arm with a 128-token cache. The four positions were 3, 31, 63 and 127. The ASR four-lane outputs differed from their scalar references by at most 0.67% relative L2.

The measured ceilings were 854.54 GB/s and 459.45 BF16 TFLOP/s. Efficiency divides the modeled floor for that shape by observed wall time. All four decode blocks remain below the 80% certification threshold. The relative gains include reuse of weights across slots. A 75% prefill certificate is also outstanding. Whole-stage logical weight traffic overpredicts the Qwen ASR prefill floor, so that estimate cannot establish absolute efficiency.

The four-layer unroll was rejected. For the same single-prompt generation case it raised Qwen TTS time from 111.33 to 218.70 ms and Vox time from 103.23 to 192.92 ms. Sharing weights between independent requests yielded the larger gain. The per-operation contributions to the remaining roofline gap require a device profile.

## ASR prefill and serving

In the Qwen intermediate 64-token prompt chunk, emitting only the live KV results reduced time from 3,265.41 to 2,630.18 µs. For Cohere, specializing the initial six tokens reduced time from 530.24 to 481.76 µs. Both results come from paired native decoder-stage runs.

Each ASR server processed the same 100 held-out English LibriSpeech clips at concurrency 1, 16 and 32. The runs completed without errors. The following times compare single-slot and four-slot packets with the final streaming-capable runtime used for the candidate.

| Model | Concurrency | WER, both arms | Time for 100 clips (s) | p99 (ms) |
|---|---:|---:|---:|---:|
| Qwen3-ASR-1.7B | 1 | 3.022% | 9.936 → 10.354 | 350.7 → 353.7 |
| Qwen3-ASR-1.7B | 16 | 3.022% | 9.633 → 5.169 | 2205.5 → 1189.6 |
| Qwen3-ASR-1.7B | 32 | 3.022% | 9.625 → 4.807 | 3733.6 → 1890.1 |
| Cohere Transcribe 2 | 1 | 2.397% | 3.373 → 3.613 | 127.2 → 119.6 |
| Cohere Transcribe 2 | 16 | 2.397% | 3.165 → 1.741 | 732.2 → 392.2 |
| Cohere Transcribe 2 | 32 | 2.397% | 3.157 → 1.762 | 1208.7 → 666.1 |

One Plow server kept both ASR models resident on the same device. Four runs in control, candidate, candidate, control order issued 64 uploads per condition, with equal model weights. Random arrivals used a seeded Poisson process at 35 requests/s. Burst and sustained traffic used the stated concurrency as a cap. Goodput counts responses completed within two seconds. The table shows the arithmetic mean across the two runs for each arm, including the per-run p99. All 2,304 requests completed and matched their own model’s serial transcript.

| Traffic | Concurrency | Completed requests/s | p99 (ms) | Goodput (requests/s) |
|---|---:|---:|---:|---:|
| burst | 1 | 6.04 → 5.86 | 196.24 → 201.04 | 6.04 → 5.86 |
| sustained | 1 | 14.97 → 13.95 | 195.82 → 201.66 | 14.97 → 13.95 |
| random | 1 | 13.38 → 12.47 | 3157.25 → 3506.10 | 7.94 → 6.62 |
| burst | 32 | 17.79 → 31.35 | 1788.88 → 1030.82 | 17.79 → 31.35 |
| sustained | 32 | 18.33 → 34.12 | 2048.69 → 1233.86 | 17.90 → 34.12 |
| random | 32 | 15.75 → 27.62 | 2441.38 → 777.71 | 13.78 → 27.62 |
| burst | 64 | 18.32 → 35.29 | 3494.01 → 1818.66 | 10.73 → 35.29 |
| sustained | 64 | 18.26 → 35.11 | 3442.61 → 1768.74 | 10.70 → 35.11 |
| random | 64 | 15.73 → 27.66 | 2445.69 → 775.13 | 13.76 → 27.66 |

Single-request mixed sustained throughput fell from 14.97 to 13.95 requests/s. The four-slot packet benefits overlapping requests. The campaign uses short traffic runs and covers English read speech.

## Streaming

The final binary served 96 paced Realtime connections over burst, sustained and random arrivals with up to 16 concurrent sessions. All final texts matched their model’s serial output. The following counts exclude empty delta events.

| Model | Sessions with multiple deltas | Nonempty deltas per session |
|---|---:|---:|
| Qwen3-ASR-1.7B | 48/48 | 13–36 |
| Cohere Transcribe 2 | 48/48 | 15–43 |

The ASR object inventory SHA-256 values are `2b70c3a5cfe5309e6bba4381367eb8ac2c611d563022cc8fef9cb91ce0735258` (Qwen) and `24876af7e3508b8dd49911c7eabc41dfdbcf786f69c0304d0cc30ec6c5ded1c3` (Cohere).

Both models also produced three turns for three separated speech clips. The same binary subsequently completed 384 mixed uploads at concurrency 32 and 64, with zero serial transcript mismatches.

## Native TTS generation

The Plow TPU program interpreter ran one ahead-of-time compiled generation loop for four distinct checkpoint-tokenized prompts. The control ran four warm single-prompt programs serially. The weights, prompts and input noise were held fixed. The timer covers generation through EOS or the bucket limit. Codec execution and network serving are outside this timer.

| Model | Serial → batch of four (ms) | Output frames or patches | Requests/s gain | Generated audio seconds/s gain |
|---|---:|---:|---:|---:|
| Qwen3-TTS-1.7B CustomVoice | 395.74 → 178.40 | 78 → 83 | 2.22× | 2.36× |
| VoxCPM2 | 398.45 → 121.73 | 54 → 48 | 3.27× | 2.91× |

Qwen used the English Ryan voice and greedy generation with up to 64 codec frames. Vox used ten diffusion steps and up to 32 latent patches. Frame counts changed under batching, so generated audio duration is reported alongside request throughput. A separate native codec check against the reference waveform measured relative L2 of 1.10 × 10⁻⁶ for Qwen (42,240 samples at 24 kHz) and 2.87 × 10⁻⁶ for Vox (107,520 samples at 48 kHz).

Both ASR models recovered the exact expected phrase for each of ten waveforms. Two waveforms used the full native generator and codec. Eight used the batched native generator and an independent reference codec. These are fixed-shape offline TTS programs. General text lengths, perceptual quality, live TTS HTTP serving and production soak performance remain unqualified.

The replay archive includes all six StableHLO modules, v6e executables, signatures, input maps, pinned checkpoint revisions, weight regeneration and sample audio. Its SHA-256 is `47ab20c682d283dd5abc7024029e420aeaff08c8a2ced9c53cd3650f98d73f25`.
