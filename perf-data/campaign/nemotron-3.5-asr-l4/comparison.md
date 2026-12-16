# Nemotron-3.5-ASR-streaming-0.6B on NVIDIA L4 (`sm_89`) — Revamp Summary

Hardware: NVIDIA L4 (`sm_89`, 58 SMs, 48 MiB L2, 23 GiB GDDR6, 72 W TDP, CUDA 13.0, Driver 580.196.07).
Calibrated ceilings (`perf-data/probes/l4_sm89.json`): `261.4 GB/s` HBM read, `230.8 GB/s` copy, `12.19 TF` FP32, `68.8 TF` BF16, `115.5 TOPS` INT8/FP8 sustained (72 W).
Model: `hf:nvidia/nemotron-3.5-asr-streaming-0.6b` (`ea30d66debe3740a08b573244286791d423d6b3e`, `nemotron-3.5-asr-streaming-0.6b.q8_0.gguf`, Q8_0 linears + FP16 convs/embed + FP32 norms/biases).

## 1. Calibrated L4 Block-vs-Roofline Table (Single Conformer Layer 0 & Subsampling)

| Block / Stage | Measured (µs) | Calibrated L4 Floor (µs) | % of Roofline | Gap vs Roofline & Dominant Bottleneck |
|---|---:|---:|---:|---|
| Baseline `chunk.step.1` Layer 0 (`M=8`) | 2055.2 | 106.2 | 5.2% | 19.4×; FP64 trans/LN + scalar Q8_0 GEMV + cache copies |
| **Revamped `chunk.step.1` Layer 0 (`M=8`)** | **285.7** | **103.2** | **36.1%** | **2.8× (7.19× faster); 19-op persistent sync + small-M TC tile fill** |
| Baseline `chunk.step.128` Layer 0 (`M=1024`) | 10186.8 | 1137.8 | 11.2% | 9.0×; FP32 GEMM tiles + 56-row KV copy (`33 ms/24L`) + FP64 RelAttn |
| **Revamped `chunk.step.128` Layer 0 (`M=1024`)** | **2075.7** | **876.2** | **42.2%** | **2.4× (4.91× faster); Q8_0×Q8_1 per-32-block FP32 dequant in IMMA** |
| Baseline `upload.step.32` Layer 0 (`M=1024`) | 17679.4 | 957.3 | 5.4% | 18.5×; FP32 GEMM + 8192-block virtual skeleton + FP64 RelAttn |
| **Revamped `upload.step.32` Layer 0 (`M=1024`)** | **2227.2** | **779.9** | **35.0%** | **2.9× (7.94× faster); Q8_0×Q8_1 IMMA + 88-row Ring RelAttn** |
| **Revamped `upload.step.64` Layer 0 (`M=2048`)** | **3941.4** | **1530.0** | **38.8%** | **2.6×; sustained 39.3 TOPS persistent Q8×Q8 + fused epilogues** |
| Baseline `upload.next.32` Conv0–6 (subsampling) | 20350.0 | ~3100 | ~15% | 6.6×; NCFW uncoalesced DW Conv2 (`7.94 ms`) + virtual-block skeleton |
| **Revamped `upload.next.32` Conv0–6 (subsampling)** | **5880.8** | **~3100** | **52.7%** | **1.9× (3.46× faster); Conv0 `1.54 ms` (82% copy BW), DW `1.45 ms`** |

## 2. Full-Program `packet_bench --seq` Speedups

| Program | Baseline (ms) | Revamped (ms) | Speedup |
|---|---:|---:|---:|
| `chunk.step.1` (M=8) | 37.52 | **8.92** | **4.21×** |
| `chunk.step.16` (M=128) | 49.92 | **14.68** | **3.40×** |
| `chunk.step.64` (M=512) | 115.92 | **31.70** | **3.66×** |
| `chunk.step.128` (M=1024) | 193.74 | **53.91** | **3.59×** |
| `chunk.step.256` (M=2048) | 387.48 *(2×128)* | **93.43** | **4.15×** |
| `chunk.next.1` | 0.61 | **0.215** | **2.84×** |
| `chunk.next.128` | 15.67 | **7.00** | **2.24×** |
| `upload.step.1` (M=32) | 42.77 | **10.06** | **4.25×** |
| `upload.step.32` (M=1024) | 340.40 | **57.65** | **5.90×** |
| `upload.step.64` (M=2048) | 680.80 *(2×32)* | **101.18** | **6.73×** |
| `upload.next.32` | 20.35 | **5.88** | **3.46×** |
| `encoder.600` (M=76) | 69.08 | **15.79** | **4.38×** |
| `encoder.1200` (M=151) | 103.21 | **19.30** | **5.35×** |
| `encoder.3000` (M=376) | 220.03 | **30.88** | **7.12×** |
| `batch.predict.128` | 0.579 | **0.253** | **2.29×** |
| `batch.joint.512` | 1.352 | **0.534** | **2.53×** |

## 3. End-to-End Serving Performance (c=1 to c=256, 73-Clip LibriSpeech, 256 Reqs/Level, 0 Errors)

VRAM: `5.39 GiB` (vs `5.30 GiB` baseline, despite 1.5× stream slots and 2× batch capacity). Peak GPU power: `70.0 W @ 2025–2040 MHz`. Host RSS: `174 MiB` idle, `1.01 GiB` peak under c=256.

### Offline HTTP (`/v1/audio/transcriptions`, 2-repeat mean)

| Conc | Baseline RTFx | Revamped RTFx | Speedup | Base p50 / p99 (ms) | Revamped p50 / p99 (ms) | WER (Base → Rev) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 71.0 | **228.1** | **3.21×** | 88.6 / 268.2 | **26.3 / 70.8** | 5.14% → **5.14%** |
| 4 | 96.4 | **255.1** | **2.65×** | 253.7 / 862.2 | **94.3 / 313.1** | 5.14% → **5.04%** |
| 16 | 131.8 | **459.7** | **3.49×** | 739.8 / 2319.7 | **204.6 / 632.9** | 5.14% → **5.04%** |
| 32 | 133.1 | **520.8** | **3.91×** | 1454.3 / 4467.9 | **347.3 / 1038.5** | 5.14% → **5.04%** |
| 64 | 158.6 | **565.0** | **3.56×** | 2299.3 / 4640.7 | **620.7 / 1689.0** | 5.14% → **5.04%** |
| 128 | 159.1 | **643.5** | **4.04×** | 4613.8 / 6924.7 | **1002.1 / 1912.8** | 5.14% → **5.04%** |
| 256 | 157.7 | **636.8** | **4.04×** | 5639.8 / 10097.5 | **1347.8 / 2275.2** | 5.14% → **5.04%** |

### WebSocket Streaming Unpaced (`/v1/audio/transcriptions/stream`, 2-repeat mean)

| Conc | Baseline RTFx | Revamped RTFx | Speedup | Base Final p50 / p99 (ms) | Revamped Final p50 / p99 (ms) | WER |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 43.4 | **156.4** | **3.60×** | 124.0 / 344.3 | **36.8 / 73.0** | 5.14% |
| 4 | 56.8 | **186.8** | **3.29×** | 408.8 / 1128.8 | **129.0 / 382.8** | 5.04% |
| 16 | 98.6 | **340.4** | **3.45×** | 966.7 / 2249.3 | **286.0 / 705.7** | 5.04% |
| 32 | 104.8 | **355.4** | **3.39×** | 1941.8 / 3388.0 | **605.5 / 1042.8** | 5.04% |
| 64 | 109.9 | **398.6** | **3.63×** | 4036.5 / 5801.6 | **1054.8 / 1800.4** | 5.04% |
| 128 | 122.8 | **449.8** | **3.66×** | 6399.4 / 11317.8 | **1701.5 / 3316.9** | 5.04% |
| 256 | 112.7 | **461.6** | **4.10×** | 6350.9 / 14279.5 | **1906.0 / 3368.3** | 5.04% |

### WebSocket Streaming Paced 1× Realtime (256 Simultaneous Live Speakers)

| Conc | Baseline Final p50 / p99 (ms) | Revamped Final p50 / p99 (ms) | Revamped + Live Partials p50 / p99 / TTFT p50 (ms) | Speedup (p50 / p99) | WER |
|---:|---:|---:|---:|---:|---:|
| 64 | 174.6 / 355.4 | **39.1 / 61.7** | **38.5 / 59.4 / 1033.0** (1493 partials) | **4.47× / 5.76×** | 5.04% |
| 128 | 256.1 / 597.1 | **42.7 / 87.2** | **43.2 / 90.4 / 1082.8** (1493 partials) | **6.00× / 6.85×** | 5.04% |
| 256 | 1383.3 / 2078.3 | **44.2 / 233.2** | **44.4 / 245.3 / 1290.2** (1493 partials) | **31.3× / 8.91×** | 5.04% |

## 4. Key Architecture Changes Driving the Gains

1. **Planar Q8_0 + 3-stage `cp.async` `IMMA.16832` (`op_speech_ada_q8.cuh`)**: Lossless byte-identical repack from GGUF Q8_0 to `[N][K]` int8 + `[N][K/32]` fp16 scales enables 16B `cp.async` DMA, zero register spills, and fused residual epilogues.
2. **Q8_1 Activation Chain**: Fused `LayerNorm -> Q8_1`, `LayerNorm+SiLU -> Q8_1`, `RelAttn -> Q8_1`, and zero-smem register `Q8Gemm -> Q8_1` cut HBM activation traffic ~4× and eliminate repeated quantization.
3. **Direct FP16 Ring-KV + Cached DwConv1d + Fused QKV (`conformer::append_chunk_step_ada`)**: Cuts Conformer layer from 38 ops → 19 ops, eliminates `33 ms/step` of KV cache shifting, halves KV VRAM (384 slots in ~2.1 GiB), and drops scratch VRAM by ~220 MiB.
4. **Coalesced NHWC Subsampling + Persistent `blocks <= 58` (`rnnt::optimize_for_ada`)**: Fixes 32-way uncoalesced NCFW depthwise conv and removes 8,192–65,535 virtual-block skeleton bloat (`9.98 ms → 0.69 ms`).
5. **L4 Concurrency Geometry & Serving (`nemotron_l4_build.sh`, `serving.rs`)**: `384` stream slots / `256` stream batch / `64` upload batch / `64` decode batch + `BATCH_FORMATION_WINDOW = 1 ms` lifts `sessions` semaphore (`224 → 320 >= 256`) and `uploads` semaphore (`128 → 256`), eliminating queueing cliffs up to 256 concurrent users.
