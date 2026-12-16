# Nemotron-3.5-ASR-streaming-0.6B on NVIDIA L4 (`sm_89`) — Campaign Comparison (Wave 5: BF16 / Q8_0 / FP8)

Hardware: NVIDIA L4 (`sm_89`, 58 SMs, 48 MiB L2, 23 GiB GDDR6, 72 W TDP, CUDA 13.0, Driver 580.196.07).
Calibrated ceilings (`perf-data/probes/l4_sm89.json`): `261.4 GB/s` HBM read, `230.8 GB/s` copy, `12.19 TF` FP32, `68.8 TF` BF16, `115.5 TOPS` INT8/FP8 sustained (72 W).
Model: `hf:nvidia/nemotron-3.5-asr-streaming-0.6b` (`ea30d66debe3740a08b573244286791d423d6b3e`, exact HF F32 `model.safetensors` for BF16/FP8 and lossless `nemotron-3.5-asr-streaming-0.6b.q8_0.gguf` for Q8_0).

## 0. Precision Parity Summary (1× NVIDIA L4, 72 W TDP)

| Engine / Precision | Weights | Activations | KV Cache | VRAM | 73-clip HTTP WER | Offline HTTP Geomean (`c=1..256`) | Offline `c=256` RTFx | Max Live VAD Calls (`silence=700ms`) |
|---|---|---|---|---:|---:|---:|---:|---:|
| Traditional PyTorch/HF BF16 | BF16 | BF16 | BF16 | ~2.6 GiB | 5.31–5.81% | 122.4 RTFx (1.00×) | 169.7 | — |
| Phonon STT (`optimize_3_local`) | BF16/FP16 *(est.)* | BF16/FP16 | BF16/FP16 | — | — | — | — | **200** *(c=65 cliff, p99 128.9 ms)* |
| **Plow Wave 5 Native BF16** (`--ada-bf16 --hf-dir`) | **Native BF16** *(HF F32→BF16)* | **BF16** | FP16 | **5.47 GiB** | **5.78–5.83%** | **774.4 RTFx (6.33× HF)** | **1,091.9** | **800+** *(p99 0.3 ms, 0 miss)* |
| **Plow Wave 5 Lossless Q8_0** (`--ada`) | **Original Q8_0** *(lossless planar)* | **Q8_1 (blk-32)** | FP16 | **5.10 GiB** | **5.07–5.14%** | **807.4 RTFx (6.60× HF)** | **1,103.2** | **800+** *(p99 0.2 ms, 0 miss)* |
| **Plow Wave 5 FP8** (`--ada-fp8 --hf-dir`) | **Row-wise FP8 E4M3** | **Per-Row / Blk-128 FP8** | FP16 | **5.10 GiB** | **6.15–6.49%** | **1,022.9 RTFx (8.36× HF)** | **1,457.5** | **1,000+** *(p99 0.2 ms, 0 miss)* |

## 1. Calibrated L4 Single-Block Roofline Table (`packet_bench --seq` & Layer 0 `--sweep`)

Standalone Wave 5 kernel microbench peaks on this exact L4 (`2048×4096×1024`, `0` stack spills):
- **FP8 `sp_fp8_tc_ada<128,128>`**: **`112.88 TOPS`** (`97.7%` of `115.5 TOPS` ceiling; `REG=148`)
- **BF16 `sp_bf16_tc_ada<128,128>`**: **`66.45 TF`** (`96.6%` of `68.8 TF` ceiling; `REG=149`)
- **Q8_0 `sp_q8_planar_tc_ada<64,128>` (v2)**: **`55.86 TOPS`** (`REG=118`, down from `REG=245` / `45.4 TOPS` in v1)

Full 24-layer Conformer + fused RNNT joint (`packet_bench --seq`, sustained 72 W TDP where L4 throttles SM clocks to ~1545 MHz on 24 consecutive layers):

| Program Role | Wave 2 Q8_0 | Wave 4e FP8 | **Wave 5 BF16** | **Wave 5 Q8_0** | **Wave 5 FP8** | Notes & Roofline Analysis |
|---|---:|---:|---:|---:|---:|---|
| `chunk.step.1` (`M=8`, 24L) | ~22.0 ms | ~6.30 ms | **7.37 ms** | **5.99 ms** *(3.67× W2)* | **5.04 ms** *(1.25× W4e)* | L0 GEMM: FP8 `68.6 µs` (L2 > HBM roof), Q8 `122.0 µs`, BF16 `131.1 µs` |
| `chunk.step.64` (`M=512`, 24L) | — | ~24.0 ms | **30.61 ms** | **28.29 ms** | **20.82 ms** | 64 concurrent live streams in 20.8 ms (6.5% of 320 ms chunk budget) |
| `packed.enc.64` (`M=64`, 24L) | — | 6.34 ms | **8.39 ms** | **7.62 ms** | **6.06 ms** | L0 GEMM % of calibrated HBM floor: **BF16 90.8%**, **FP8 68.7%**, **Q8 55.3%** |
| `packed.enc.256` (`M=256`, 24L) | — | 12.66 ms | **18.23 ms** | **16.00 ms** | **12.35 ms** | `64×128 NS=3` + `64×64 NS=3` eliminates 50% wave quantization |
| `packed.enc.512` (`M=512`, 24L) | — | — | **29.12 ms** | **26.22 ms** | **19.25 ms** | Fine-grained varlen rung, zero padding waste |
| `packed.enc.1024` (`M=1024`, 24L) | ~56 ms | 34.94 ms | **47.87 ms** | **45.02 ms** | **31.98 ms** *(+9.3% W4e)* | `SpAdaQ8Epi` pass-by-value (`-52%` cubin LDL), Per-Row FP8 zero-`part` path |
| `packed.enc.2048` (`M=2048`, 24L) | ~100 ms | 62.74 ms | **82.74 ms** | **85.78 ms** | **58.45 ms** *(+7.3% W4e)* | Native BF16 beats Q8_0 at M=2048; FP8 hits `~2,800 RTFx` encoder-only |
| `batch.joint.16` | — | 26.6 µs | **33.8 µs** | **28.7 µs** | **25.6 µs** | 58-SM TC fused RNNT joint + register argmax (all 3 precisions, 0 logit HBM writes) |
| `batch.joint.64` | — | 56.3 µs | **90.1 µs** | **66.6 µs** | **55.4 µs** | Dispatched via Packet ABI `PLOW_SPEECH_JOINT_WEIGHT_{FP8,Q8_PLANAR,BF16}` |
| `batch.joint.256` | ~760 µs | 188.3 µs | **334.8 µs** | **235.5 µs** | **194.6 µs** | `HMMA.16816.BF16` / `IMMA.16832` / `QMMA.16832` fused argmax |

## 2. Offline HTTP Serving (`c=1..256`, 73-Clip LibriSpeech, 256 Reqs/Level, 0 Errors)

Traditional baseline: PyTorch / HuggingFace `nvidia/nemotron-3.5-asr-streaming-0.6b` BF16 dynamic batching on the same NVIDIA L4.

| Conc | Trad HF BF16 RTFx (p50 / p99 ms) | Wave 4e FP8 RTFx (p50 / p99 ms) | **Wave 5 BF16 RTFx (p50 / p99 ms)** | **Wave 5 Q8_0 RTFx (p50 / p99 ms)** | **Wave 5 FP8 RTFx (p50 / p99 ms)** | **W5 FP8 vs 4e / HF** |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 50.0 (117.0 / 450.5) | 364.5 (17.4 / 48.6) | **340.8** (18.0 / 58.2) | **356.2** (17.4 / 54.5) | **412.7** (14.9 / 46.1) | **+13.2% / 8.25×** |
| 4 | 76.4 (310.9 / 736.4) | 603.0 (39.8 / 82.5) | **520.3** (47.4 / 95.9) | **565.9** (43.4 / 90.0) | **683.5** (36.0 / 72.8) | **+13.4% / 8.95×** |
| 16 | 149.4 (613.6 / 1218.8) | 991.1 (91.8 / 157.5) | **831.6** (112.0 / 188.5) | **889.9** (102.3 / 175.6) | **1,122.0** (80.0 / 142.7) | **+13.2% / 7.51×** |
| 32 | 160.3 (1559.2 / 1819.4) | 1,203.5 (154.9 / 214.3) | **949.6** (196.9 / 269.4) | **991.3** (183.9 / 257.2) | **1,287.5** (139.1 / 192.1) | **+7.0% / 8.03×** |
| 64 | 159.4 (2641.8 / 3435.3) | 1,307.0 (286.5 / 343.4) | **1,040.3** (365.8 / 464.4) | **1,058.7** (368.1 / 442.5) | **1,392.5** (276.2 / 326.8) | **+6.5% / 8.74×** |
| 128 | 166.0 (4432.5 / 5315.0) | 1,327.5 (420.3 / 1113.3) | **1,049.6** (543.7 / 1560.9) | **1,077.1** (527.6 / 1513.2) | **1,416.6** (393.7 / 1023.7) | **+6.7% / 8.53×** |
| 256 | 169.7 (5425.3 / 9697.7) | 1,368.8 (807.3 / 985.2) | **1,091.9** (1023.3 / 1270.5) | **1,103.2** (970.5 / 1384.4) | **1,457.5** (721.8 / 975.4) | **+6.5% / 8.59×** |
| **Geomean** | **122.4** | **925.8** | **774.4** *(6.33× HF)* | **807.4** *(6.60× HF)* | **1,022.9** *(8.36× HF)* | **+10.5% / 8.36×** |
| **WER** | **5.31–5.81%** | 5.86–6.37% | **5.78–5.83%** | **5.07–5.14%** | **6.15–6.49%** | — |

## 3. Phonon STT Side-by-Side: Multi-Turn Realtime Calls + Silero VAD v5 (`c=1..1,000` on 1 L4)

Protocol: 1× realtime multi-turn calls (`open_min == open_max == target`, `missing_finals == 0`, `errors == 0`) with `silence_ms=700` (exact match to Phonon `optimize_3_local`) and `silence_ms=300` (Plow low-latency default). Plow runs integrated host-CPU Silero VAD v5 (`--asr-vad-packet silero_vad.pkt`, `1.2 MiB`), `Endpointer::tentative()` speculative turn launch, overlapped log-mel, and decoupled `/v1/realtime` sessions (`realtime_sessions=2048`).

### 3a. `silence_ms = 700` vs Phonon STT (`optimize_3_local` on L4)

| Calls | Phonon STT (`optimize_3_local`) `final p50/p90/p99` (`eos p50/p90/p99`) | **Plow W5 BF16** `final p50/p90/p99/max` (`eos p50/p90/p99`) | **Plow W5 Q8_0** `final p50/p90/p99/max` (`eos p50/p90/p99`) | **Plow W5 FP8** `final p50/p90/p99/max` (`eos p50/p90/p99`) |
|---:|---|---|---|---|
| 1 | 1.3 / 1.6 / 1.7 ms *(700.6 / 702.2 / 800.6)* | **0.1 / 0.1 / 0.1 / 0.1 ms** *(200.6 / 401.3 / 401.3)* | **0.0 / 0.1 / 0.1 / 0.1 ms** *(200.7 / 401.4 / 401.4)* | **0.0 / 0.0 / 0.0 / 0.0 ms** *(201.1 / 401.2 / 401.2)* |
| 60 | 0.9 / 4.4 / 10.4 ms *(cliff at c=65: 28.6 / 40.1)* | **0.0 / 0.1 / 0.2 / 0.4 ms** *(201.4 / 600.4 / 601.6)* | **0.0 / 0.1 / 0.2 / 0.3 ms** *(201.5 / 599.9 / 601.4)* | **0.0 / 0.1 / 0.2 / 0.3 ms** *(201.3 / 600.1 / 601.6)* |
| 120 | 2.0 / 46.7 / 62.1 ms *(701.3 / 747.1 / 1301.1)* | **0.0 / 0.1 / 0.1 / 0.3 ms** *(201.3 / 599.5 / 601.4)* | **0.0 / 0.2 / 0.3 / 0.5 ms** *(201.3 / 599.8 / 601.6)* | **0.0 / 0.0 / 0.1 / 0.3 ms** *(201.3 / 599.8 / 601.6)* |
| **200** | **15.4 / 102.8 / 128.9 ms** *(max 150.4; eos 711.6/803.9/1305.3)* | **0.0 / 0.0 / 0.2 / 0.9 ms** *(201.5 / 402.1 / 602.0)* | **0.0 / 0.0 / 0.1 / 0.3 ms** *(201.5 / 402.4 / 601.9)* | **0.0 / 0.1 / 0.3 / 0.5 ms** *(201.4 / 402.6 / 602.1)* |
| 400 | *(past Phonon max)* | **0.0 / 0.0 / 0.3 / 0.9 ms** *(202.6 / 500.7 / 603.4)* | **0.0 / 0.0 / 0.4 / 0.9 ms** *(202.0 / 500.9 / 602.7)* | **0.0 / 0.0 / 0.3 / 2.4 ms** *(202.5 / 500.7 / 603.0)* |
| 600 | *(past Phonon max)* | **0.0 / 0.0 / 0.3 / 2.0 ms** *(202.0 / 406.1 / 603.1)* | **0.0 / 0.0 / 0.3 / 1.1 ms** *(202.1 / 404.8 / 603.1)* | **0.0 / 0.1 / 0.3 / 0.7 ms** *(201.5 / 404.5 / 601.9)* |
| **800** | *(4× Phonon max)* | **0.0 / 0.0 / 0.3 / 3.4 ms** *(4,213/4,213 finals; 5.48 GiB, 32.7 W)* | **0.0 / 0.0 / 0.2 / 3.7 ms** *(4,213/4,213 finals; 5.10 GiB, 35.9 W)* | **0.0 / 0.0 / 0.2 / 6.9 ms** *(4,213/4,213 finals)* |
| **1,000** | *(5× Phonon max)* | — | — | **0.0 / 0.0 / 0.2 / 2.5 ms** *(5,266/5,266 finals; 5.10 GiB, 32.6 W)* |

### 3b. `silence_ms = 300` (Low-Latency VAD)

| Calls | **Plow W5 BF16** `final p50/p99/max` (`eos p50/p99`) | **Plow W5 Q8_0** `final p50/p99/max` (`eos p50/p99`) | **Plow W5 FP8** `final p50/p99/max` (`eos p50/p99`) |
|---:|---|---|---|
| 200 | **0.0 / 30.8 / 47.5 ms** *(1.4 / 202.0 ms)* | **0.0 / 31.5 / 52.5 ms** *(1.6 / 203.9 ms)* | **0.0 / 17.6 / 32.7 ms** *(1.6 / 202.4 ms)* |
| 600 | **0.0 / 55.0 / 87.2 ms** *(3.9 / 206.1 ms)* | **0.0 / 55.2 / 78.7 ms** *(1.8 / 203.8 ms)* | **0.0 / 41.1 / 62.4 ms** *(1.9 / 203.4 ms)* |

## 4. WebSocket Streaming Paced 1× RT + Live Partials & Bursty `flash_crowd_http` (0 Errors)

| Workload | Metric | Trad HF BF16 | Wave 4e FP8 | **Wave 5 BF16** | **Wave 5 Q8_0** | **Wave 5 FP8** |
|---|---|---:|---:|---:|---:|---:|
| WS Paced 1× RT `c=64` | Final p50 / p99 (ms) | — | 19.4 / 39.4 | **21.5 / 39.0** | **18.4 / 33.5** | **15.7 / 27.5** |
| WS Paced 1× RT `c=128` | Final p50 / p99 (ms) | — | 19.8 / 58.1 | **25.1 / 72.1** | **21.0 / 75.5** | **17.0 / 49.7** |
| WS Paced 1× RT `c=256` | Final p50 / p99 (ms) | — | 20.4 / 99.4 | **27.2 / 133.6** | **22.4 / 113.4** | **19.7 / 94.6** |
| WS Paced 1× RT `c=256` | WER (73-clip set) | — | 5.83% | **5.63%** | **5.14%** | **5.90%** |
| Bursty `flash_crowd_http` (715 reqs) | RTFx / SLO ≤1500 ms | 184.7 / 5.31% | 564.1 / 100% | **561.7 / 100%** | **562.7 / 100%** | **563.5 / 100%** |
| Bursty `flash_crowd_http` | p50 / p90 / p99 / max (ms) | 11,476 / 16,626 / 17,594 / 17,663 | 86.5 / 676.0 / 875.2 / 898.9 | **121.9 / 706.0 / 1028.3 / 1099.2** | **107.5 / 754.7 / 1013.7 / 1087.4** | **94.8 / 442.8 / 697.7 / 806.5** |

## 5. Key Wave 5 Architecture Changes (Roofline-Driven Across BF16 / Q8_0 / FP8)

1. **Compiler/SASS Spill & I-Cache Elimination (`op_speech_ada_{q8,fp8,bf16}.cuh`)**: Passing `SpAdaQ8Epi` by value instead of by reference and outlining rare `sp_ada_gelu_erf_call` cut monolithic `interp_sm89_speech` local-memory loads by **52%** (`10,416 → 4,979 LDL`), shrunk cubin size to `8.0 MB`, and eliminated 6× L1 I-cache overflow on GEMM callees.
2. **Native Ada BF16 Tensor Core Pipeline (`runtime/nvidia/op_speech_ada_bf16.cuh`)**: Swizzled 128B `BK=64` `ldmatrix.x4` + `HMMA.16816.BF16` (`66.45 TF` = 96.6% L4 ceiling standalone), direct-register BF16 output (`OUT_BF16`, zero SMEM bounce), BF16 LayerNorm/RelAttn outputs, BF16 fused RNNT joint+argmax, and direct exact HF F32 safetensors → BF16 packing (`--ada-bf16 --hf-dir`).
3. **Per-Row FP8 & Small-M TC Upgrades (`runtime/nvidia/op_speech_ada_fp8.cuh`)**: Added Per-Row FP8 activations (`PLOW_SPEECH_LN_OUT_FP8_ROW`, `PLOW_SPEECH_GEMM_PATH_FP8_ROW_IN`) eliminating the second `part[MI][NI][4]` accumulator and all inner-loop scale FMAs (`112.88 TOPS` = 97.7% L4 ceiling standalone), precomputed swizzled LDSM offsets (`off ^ (ks << 5)`), `64×64 NS=3` & `tiles_128 >= 2*nblk` anti-wave-quantization dispatch, and TC `sp_fp8_smallm_ada` for `M=2..8` (`chunk.step.1` L0 GEMM `2.61×` faster).
4. **Upgraded Lossless Planar Q8_0 (`runtime/nvidia/op_speech_ada_q8.cuh`)**: Upgraded `sp_q8_planar_tc_ada` & `sp_q8_smallm_ada` to 128B-swizzled `BK=128` `ldmatrix.x4` + `IMMA.16832`, transposed `sa_s[kb][BM]`/`sb_s[kb][BN]` with `uint2` half4 loads, scalar `d0/d1` accumulators cutting registers from `245 → 118` (`55.86 TOPS`), and fused Q8_0 RNNT joint+argmax (`PLOW_SPEECH_JOINT_WEIGHT_Q8_PLANAR`) — delivering **5.07–5.14% WER** (beating HF BF16) at **6.60× HF BF16 throughput**.
5. **Strict Packet ABI Lock (`runtime/common/dev_isa.h`, `crates/packet/src/{dev,typed_abi}.rs`, `crates/devgen/src/{conformer,rnnt}.rs`)**: Locked 34 speech ABI constants across C/CUDA and Rust (`dev_abi` + `typed_abi` tests), unified `AdaFmt::{PLANAR_Q8, FP8_ROW, BF16}` and `AdaPrecision`, and eliminated hardcoded hex bitmasks in `rnnt.rs::pin_q8`.
