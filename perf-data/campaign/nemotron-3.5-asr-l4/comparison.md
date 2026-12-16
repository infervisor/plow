# Nemotron-3.5-ASR-streaming-0.6B on NVIDIA L4 (`sm_89`) — Campaign Comparison (Wave 4)

Hardware: NVIDIA L4 (`sm_89`, 58 SMs, 48 MiB L2, 23 GiB GDDR6, 72 W TDP, CUDA 13.0, Driver 580.196.07).
Calibrated ceilings (`perf-data/probes/l4_sm89.json`): `261.4 GB/s` HBM read, `230.8 GB/s` copy, `12.19 TF` FP32, `68.8 TF` BF16, `115.5 TOPS` INT8/FP8 sustained (72 W).
Model: `hf:nvidia/nemotron-3.5-asr-streaming-0.6b` (`ea30d66debe3740a08b573244286791d423d6b3e`, `nemotron-3.5-asr-streaming-0.6b.q8_0.gguf`, FP8 E4M3 Ada TC lowering in `nemotron.pkt`).
VRAM: **`4.92 GiB`** (Wave 4e, `-1.17 GiB` vs Wave 3D `6.09 GiB` and `-0.38 GiB` vs Baseline `5.30 GiB`, with 384 stream slots / 256 stream batch / 64 upload batch / 64 decode batch).

## 1. Calibrated L4 Block-vs-Roofline Table (Wave 4 `packet_bench --seq`)

| Program / Kernel Block | Baseline | Wave 3D | Wave 4e | Speedup (vs Base / 3D) | Notes & Roofline Analysis |
|---|---:|---:|---:|---:|---|
| `packed.sub.1.512` (fused Conv0+Conv2) | — | — | **281.6 µs** | — | Fused Conv0+Conv2 NHWC eliminates `[B,256,T/2,64]` HBM intermediate (`-1.13 GiB` VRAM) |
| `packed.sub.64.512` (vs `upload.next.64`) | 40.70 ms | 21.60 ms | **11.40 ms** | **3.57× / 1.89×** | Direct write into packed encoder input; 8× subsampling |
| `packed.enc.64` (vs `encoder.500`) | 69.08 ms | 9.61 ms | **6.34 ms** | **10.9× / 1.52×** | Fine-grained 29-rung packed varlen Conformer (`32..4096`) |
| `packed.enc.256` | — | — | **12.66 ms** | — | Zero padding waste across mixed-length clips |
| `packed.enc.1024` | 193.74 ms | — | **34.94 ms** | **5.55×** | Layer 0: FFN1 `662–808 µs`, FFN2 `571–786 µs`, QKV `677 µs`, Packed RelAttn `139 µs`, Fused GLU+DWConv `90 µs` |
| `packed.enc.2048` | 680.80 ms | — | **62.74 ms** | **10.85×** | ~50 TFLOPS sustained under 72 W TDP (~2,600 RTFx encoder-only) |
| `packed.enc.4096` | — | — | **124.58 ms** | — | Full-clip varlen batch saturation (`~2,630 RTFx` encoder-only) |
| `chunk.next.64` | 7.84 ms | 3.47 ms | **1.835 ms** | **4.27× / 1.89×** | Fused Conv0+Conv2 streaming subsampling |
| `chunk.next.256` | 31.34 ms | 13.65 ms | **7.543 ms** | **4.15× / 1.81×** | 256 concurrent live speakers |
| `batch.joint.16` | — | — | **26.6 µs** | — | 58-SM FP8 TC fused joint + register argmax (zero logit HBM writes) |
| `batch.joint.64` | — | — | **56.3 µs** | — | Eliminates `[B, 1025]` F32 logit materialization + separate argmax |
| `batch.joint.256` | 1.352 ms | ~760 µs | **188.3 µs** | **7.18× / >4.0×** | 1-pass split-K FP8 TC + warp/block register reduction |
| `batch.joint.1024` / `2048` | — | — | **924.7 / 1,499.1 µs** | — | Linear scaling to large RNNT decode batches |

## 2. Offline HTTP Serving (`c=1..256`, 73-Clip LibriSpeech, 256 Reqs/Level, 0 Errors)

Traditional baseline: PyTorch / HuggingFace `nvidia/nemotron-3.5-asr-streaming-0.6b` BF16 dynamic batching on the same NVIDIA L4.

| Conc | Trad HF BF16 RTFx (p50 / p99 ms) | Plow Baseline RTFx (p50 / p99 ms) | Plow Wave 3D RTFx (p50 / p99 ms) | **Plow Wave 4e RTFx (p50 / p99 ms)** | **4e vs 3D** | **4e vs Trad HF** | Wave 4e WER |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 50.0 (117.0 / 450.5) | 71.0 (88.6 / 268.2) | 291.6 (20.2 / 64.7) | **364.5 (17.4 / 48.6)** | **+25.0%** | **7.29×** (p50 6.72×) | 6.37% |
| 4 | 76.4 (310.9 / 736.4) | 96.4 (253.7 / 862.2) | 409.8 (65.1 / 157.8) | **603.0 (39.8 / 82.5)** | **+47.1%** | **7.89×** (p50 7.81×) | 6.20% |
| 16 | 149.4 (613.6 / 1218.8) | 131.8 (739.8 / 2319.7) | 775.6 (129.8 / 297.9) | **991.1 (91.8 / 157.5)** | **+27.8%** | **6.63×** (p50 6.68×) | 6.08% |
| 32 | 160.3 (1559.2 / 1819.4) | 133.1 (1454.3 / 4467.9) | 876.1 (227.4 / 508.4) | **1,203.5 (154.9 / 214.3)** | **+37.4%** | **7.51×** (p50 10.07×) | 5.95% |
| 64 | 159.4 (2641.8 / 3435.3) | 158.6 (2299.3 / 4640.7) | 934.6 (402.4 / 886.7) | **1,307.0 (286.5 / 343.4)** | **+39.8%** | **8.20×** (p50 9.22×) | 5.86% |
| 128 | 166.0 (4432.5 / 5315.0) | 159.1 (4613.8 / 6924.7) | 1,010.6 (669.6 / 1107.3) | **1,327.5 (420.3 / 1113.3)** | **+31.4%** | **8.00×** (p50 10.55×) | 6.08% |
| 256 | 169.7 (5425.3 / 9697.7) | 157.7 (5639.8 / 10097.5) | 1,051.9 (899.3 / 1252.0) | **1,368.8 (807.3 / 985.2)** | **+30.1%** | **8.07×** (p50 6.72×, p99 9.84×) | 6.15% |
| **Geomean** | **123.7** | **124.2** | **693.1** | **925.8** | **+33.6%** | **7.48×** | 5.86–6.37% *(HF 5.31–5.81%)* |

## 3. WebSocket Streaming Unpaced (`c=1..256`, 0 Errors)

| Conc | Baseline RTFx (p50 / p99 ms) | Wave 3D RTFx (p50 / p99 ms) | **Wave 4e RTFx (p50 / p99 ms)** | **4e vs 3D** | **4e vs Base** | WER |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 43.4 (124.0 / 344.3) | 217.7 (26.6 / 59.1) | **217.6 (25.5 / 52.7)** | 0.0% (p99 -10.8%) | **5.01×** | 6.08% |
| 4 | 56.8 (408.8 / 1128.8) | 265.6 (98.2 / 217.2) | **377.7 (62.6 / 119.3)** | **+42.2%** | **6.65×** | 5.73% |
| 16 | 98.6 (966.7 / 2249.3) | 526.2 (178.1 / 482.2) | **667.9 (135.1 / 298.1)** | **+26.9%** | **6.77×** | 5.86% |
| 32 | 104.8 (1941.8 / 3388.0) | 653.6 (280.4 / 798.2) | **859.8 (200.3 / 696.3)** | **+31.5%** | **8.20×** | 5.68% |
| 64 | 109.9 (4036.5 / 5801.6) | 792.6 (432.6 / 1399.2) | **1,037.5 (328.1 / 922.6)** | **+30.9%** | **9.44×** | 6.03% |
| 128 | 122.8 (6399.4 / 11317.8) | 876.4 (778.5 / 1084.2) | **980.7 (575.5 / 1578.3)** | **+11.9%** | **7.99×** | 5.76% |
| 256 | 112.7 (6350.9 / 14279.5) | 723.1 (1225.7 / 2095.7) | **852.4 (780.5 / 1696.3)** | **+17.9%** | **7.56×** | 5.90% |

## 4. WebSocket Streaming Paced 1× Realtime + Live Partials (64–256 Live Speakers, 0 Errors)

| Conc | Baseline Final p50 / p99 (ms) | Wave 3D Final p50 / p99 (ms) | **Wave 4e Final p50 / p99 / TTFT p50 (ms)** | **4e vs 3D (p99)** | **4e vs Base (p50 / p99)** | WER |
|---:|---:|---:|---:|---:|---:|---:|
| 64 | 174.6 / 355.4 | 22.5 / 53.3 | **19.4 / 39.4 / 1044.9** (797 partials) | **-26.1%** | **9.00× / 9.02×** | 6.00% |
| 128 | 256.1 / 597.1 | 24.2 / 102.9 | **19.8 / 58.1 / 1066.8** (1426 partials) | **-43.5%** | **12.9× / 10.3×** | 5.41% |
| 256 | 1383.3 / 2078.3 | 27.1 / 165.8 | **20.4 / 99.4 / 1113.5** (2819 partials) | **-40.0%** | **67.8× / 20.9×** | 5.83% |

## 5. Real-World Bursty Peak Traffic (`bursty_traffic_bench.py`, 0 Errors, 1500 ms HTTP SLO)

| Scenario | Metric | Trad HF BF16 | Plow Wave 3D | **Plow Wave 4e** | **4e vs 3D** | **4e vs Trad HF** |
|---|---|---:|---:|---:|---:|---:|
| `flash_crowd_http` (715 reqs, waves 64/128/192) | RTFx / SLO% | 184.7 / 5.31% | 560.9 / 100% | **564.1 / 100%** | +0.6% / 100% | **3.05× / +94.7 pp** |
| `flash_crowd_http` | p50 / p90 / p99 / max (ms) | 11,475.8 / 16,625.8 / 17,593.7 / 17,663.3 | 178.4 / 808.1 / 1,002.5 / 1,173.7 | **86.5 / 676.0 / 875.2 / 898.9** | **-51.5% p50 / -12.7% p99** | **132.7× p50 / 20.1× p99** |
| `mixed_live128_burst` (299 WS + 192 HTTP) | WS final p50 / p99 (ms) | — | 30.8 / 316.4 | **21.6 / 373.6** | **-29.9% p50** | — |
| `mixed_live128_burst` | HTTP p50 / p99 (ms) / SLO% | — | 505.5 / 1,041.5 / 100% | **369.5 / 706.5 / 100%** | **-26.9% p50 / -32.2% p99** | — |
| `peak_live256_spike` (594 WS + 64 HTTP) | WS final p50 / p99 (ms) | — | 38.8 / 259.7 | **24.6 / 214.8** | **-36.6% p50 / -17.3% p99** | — |
| `peak_live256_spike` | HTTP p50 / p99 (ms) / SLO% | — | 406.9 / 630.4 / 100% | **263.1 / 448.4 / 100%** | **-35.4% p50 / -28.8% p99** | — |

## 5b. Live Multi-Turn Voice Calls: OpenAI Realtime + Integrated Silero VAD v5 (`c=1..800` on 1 L4)

Using Plow's integrated host-CPU Silero VAD v5 packet (`--asr-vad-packet silero_vad.pkt`, `1.2 MiB`, `1.70 ms` p50 per 32 ms tick for 320 streams) with `/v1/realtime?intent=transcription` (`Endpointer::tentative()` speculative turn launch + overlapped log-mel + Wave 4e varlen batcher, `5,120 MiB` VRAM, `0` missing finals, `0` errors):

| Concurrent Calls (`open_min==open_max`) | VAD `silence_ms` | Turns / Finals | `final_ms` p50 / p90 / p99 / max | `eos_ms` p50 / p90 / p99 | WER (31-clip `<=5s` set) |
|---:|---:|---:|---:|---:|---:|
| 60 | 700 | 230 / 230 | **0.0 / 0.1 / 0.1 / 0.1 ms** | **280.9 / 680.5 / 719.8 ms** | 8.31% |
| 120 | 700 | 450 / 450 | **0.0 / 0.1 / 0.1 / 0.1 ms** | **280.6 / 680.3 / 720.8 ms** | 8.61% |
| 200 | 700 | 730 / 730 | **0.0 / 0.0 / 0.1 / 0.2 ms** | **280.6 / 681.2 / 720.3 ms** | 8.60% |
| 400 | 700 | 1,440 / 1,440 | **0.0 / 0.1 / 0.2 / 0.6 ms** | **281.9 / 680.3 / 720.7 ms** | 8.43% |
| 600 | 700 | 2,165 / 2,165 | **0.0 / 0.0 / 0.2 / 0.5 ms** | **283.0 / 681.3 / 721.0 ms** | 8.52% |
| **800** | **700** | **2,883 / 2,883** | **0.0 / 0.1 / 0.3 / 4.7 ms** | **283.7 / 680.8 / 721.2 ms** | **8.59%** |
| 200 | 300 *(Plow default)* | 879 / 879 | **0.0 / 0.1 / 0.1 / 0.1 ms** | **260.2 / 320.2 / 321.0 ms** | 8.71% |
| **600** | **300 *(Plow default)*** | **2,592 / 2,592** | **0.0 / 0.1 / 0.2 / 1.4 ms** | **261.3 / 319.3 / 324.0 ms** | **8.65%** |

## 6. Key Architecture Changes (Wave 4 + Host Rust + Packet ABI)

1. **Fine-Grained Packed Varlen Offline Conformer (`packed.sub.*` + 29 `packed.enc.{32..4096}` rungs)**: Replaces fixed-bucket padded offline encoding with contiguous packed varlen clips, FP16 TC varlen chunked `RelativeAttention`, fused GLU+DWConv1d, and direct write into `BATCH_ENCODER` (eliminating `CopyColsF32` staging).
2. **Fused Conv0+Conv2 NHWC Subsampling**: Eliminates the `[B, 256, T/2, 64]` HBM intermediate (`-1.13 GiB` VRAM, `1.89×` faster on both offline and streaming subsampling).
3. **58-SM FP8 TC Fused RNNT Joint + Register Argmax**: Eliminates `[B, 1025]` logit HBM traffic and separate argmax kernel (`batch.joint.256` `188.3 µs`, `>4×` faster than Wave 3D).
4. **Model-Native Trailing Context (`trailing_encoder_frames = 6`) + Chunk-4 Alignment**: Matches `2 * (chunk_size - 1)` for `chunk_size = 4`, removing 8 wasted silence encoder frames per clip while aligning packed bounds to `next_multiple_of(4)`.
5. **Reusable Host-Side Rust ASR Pre/Post Optimizations (`crates/plowrt/src/asr/{frontend,numerals}.rs`)**: `read_wav_fast` zero-iterator LE WAV decoder (with `WAVE_FORMAT_EXTENSIBLE` support), `f64` half-size `N/2` `RealFftPlan`, zero-branch interior Hann windowing, 4-lane-aligned `dot_f32_unrolled`, L1-streaming row-major normalization, and stack-only `numerals` fast path (`1.384 ms` 5s log-mel, `+5.4%` c=1 RTFx from host-side alone).
6. **Strict Packet ABI & Generic `encdec.greedy.v1` (`crates/packet/src/{dev,typed_abi}.rs`, `crates/plow-asset/src/logical_effects.rs`, `crates/plowrt/src/asr/encdec.rs`)**: All 18 `PLOW_SPEECH_*` ABI constants locked across C/CUDA (`dev_isa.h`) and Rust (`dev_abi` test), all speech emits use strongly-typed `packet::typed_abi::*` structs, exact logical effect footprints enforced, zero model-specific names/code in `plowrt/src/asr/` drivers (`abi_guard_tests`), and Cohere redone cleanly as generic `encdec.greedy.v1` (`op_speech_encdec_ada.cuh`, `op_speech_rnnt_ada.cuh`).
