# Nemotron-3.5-ASR-streaming-0.6B on NVIDIA L4 (`sm_89`) — Campaign Comparison (Wave 6: BF16 / Q8_0 / FP8)

Hardware: NVIDIA L4 (`sm_89`, 58 SMs, 48 MiB L2, 23 GiB GDDR6, 72 W TDP, CUDA 13.0, Driver 580.196.07).
Calibrated ceilings (`perf-data/probes/l4_sm89.json`): `261.4 GB/s` HBM read, `230.8 GB/s` copy, `12.19 TF` FP32, `68.8 TF` BF16, `115.5 TOPS` INT8/FP8 sustained (72 W).
Model: `hf:nvidia/nemotron-3.5-asr-streaming-0.6b` (`ea30d66debe3740a08b573244286791d423d6b3e`, exact HF F32 `model.safetensors` for BF16/FP8 and lossless `nemotron-3.5-asr-streaming-0.6b.q8_0.gguf` for Q8_0).

## 0. Precision Parity Summary (1× NVIDIA L4, 72 W TDP)

| Engine / Precision | Weights | Activations | KV Cache | VRAM | 73-clip HTTP WER | Offline HTTP Geomean (`c=1..256`) | Offline `c=256` RTFx | Sub-ms (`p99<1ms`) / Max Live VAD Calls (`silence=700ms`) |
|---|---|---|---|---:|---:|---:|---:|---:|
| Traditional PyTorch/HF BF16 | BF16 | BF16 | BF16 | ~2.6 GiB | 5.31–5.81% | 122.4 RTFx (1.00×) | 169.7 | — |
| Phonon STT (`optimize_3_local`) | BF16/FP16 *(est.)* | BF16/FP16 | BF16/FP16 | — | — | — | — | **— / 200** *(c=65 cliff, p99 128.9 ms)* |
| **Plow Wave 6 Native BF16** (`--ada-bf16 --hf-dir`) | **Native BF16** *(HF F32→BF16)* | **BF16** | FP16 | **5.46 GiB** | **5.83%** | **847.2 RTFx (6.92× HF, +9.4% W5)** | **1,185.5** | **1,200 / 1,500** *(p99 0.4 ms @ 1200, 0 miss)* |
| **Plow Wave 6 Lossless Q8_0** (`--ada`) | **Original Q8_0** *(lossless planar)* | **Per-Row Q8 / Q8_1** | FP16 | **5.09 GiB** | **6.10–6.35%** | **977.6 RTFx (7.99× HF, +21.1% W5)** | **1,382.5** | **1,200 / 1,500** *(p99 0.4 ms @ 1200, 0 miss)* |
| **Plow Wave 6 FP8** (`--ada-fp8 --hf-dir`) | **Row-wise FP8 E4M3** | **Per-Row / Blk-128 FP8** | FP16 | **5.07 GiB** | **6.13–6.49%** | **1,134.1 RTFx (9.27× HF, +10.9% W5)** | **1,574.1** | **1,500 / 2,000** *(p99 0.4 ms @ 1500, 0 miss)* |

## 1. Calibrated L4 Single-Block Roofline Table (`packet_bench --seq` & Standalone Microbench)

Standalone Wave 6 kernel microbench peaks on this exact L4 (`2048×4096×1024`, `0` stack spills):
- **FP8 `sp_fp8_tc_ada<128,128>`**: **`112.88 TOPS`** (`97.7%` of `115.5 TOPS` ceiling; `REG=148`)
- **Lossless Q8_0 `sp_q8_planar_tc_ada<128,128,NS=2,ROW_SCALE_A=true>`**: **`100.56 TOPS`** (`87.1%` of `115.5 TOPS` ceiling; `REG=136`, up from `55.86 TOPS` in Wave 5 = **`+80%`**!)
- **Native BF16 `sp_bf16_tc_ada<128,128>`**: **`66.45 TF`** (`96.6%` of `68.8 TF` ceiling; `REG=149`)

Full 24-layer Conformer (`packet_bench --seq`, sustained 72 W TDP):

| Program Role | Wave 5 BF16 | **Wave 6 BF16** | Wave 5 Q8_0 | **Wave 6 Q8_0** | Wave 5 FP8 | **Wave 6 FP8** | Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| `chunk.step.1` (`M=8`, 24L) | 7.38 ms | **7.44 ms** | 6.02 ms | **5.65 ms** *(+6.6%)* | 5.04 ms | **5.00 ms** | Fused double LayerNorm (`-23` barriers) |
| `chunk.step.64` (`M=512`, 24L) | 31.34 ms | **30.60 ms** *(+2.4%)* | 28.27 ms | **25.63 ms** *(+10.3%)* | 21.20 ms | **20.73 ms** *(+2.3%)* | 64 concurrent live streams in 20.7 ms |
| `packed.enc.256` (`M=256`, 24L) | 18.15 ms | **18.29 ms** | 16.02 ms | **14.73 ms** *(+8.7%)* | 12.29 ms | **12.31 ms** | Varlen packed Conformer |
| `packed.enc.512` (`M=512`, 24L) | 29.80 ms | **28.88 ms** *(+3.2%)* | 26.30 ms | **23.80 ms** *(+10.5%)* | 19.55 ms | **18.92 ms** *(+3.3%)* | Zero padding waste |
| `packed.enc.1024` (`M=1024`, 24L) | 49.09 ms | **47.70 ms** *(+2.9%)* | 45.14 ms | **39.29 ms** *(+14.9%)* | 33.03 ms | **31.59 ms** *(+4.6%)* | Per-Row Q8 + `LN_DOUBLE` |
| `packed.enc.2048` (`M=2048`, 24L) | 89.35 ms | **82.50 ms** *(+8.3%)* | 86.27 ms | **68.32 ms** *(+26.3%)* | 59.09 ms | **58.20 ms** *(+1.5%)* | Q8_0 `128×128 NS=2` + Per-Row Q8 jumps `+26.3%`! |
| `packed.enc.4096` (`M=4096`, 24L) | — | **163.07 ms** | — | **138.76 ms** | — | **118.45 ms** | Full 4096-row offline packed wave |

## 2. Offline HTTP Serving (`c=1..256`, 73-Clip LibriSpeech, 256 Reqs/Level, 0 Errors)

Traditional baseline: PyTorch / HuggingFace `nvidia/nemotron-3.5-asr-streaming-0.6b` BF16 dynamic batching on the same NVIDIA L4.

| Conc | Trad HF BF16 RTFx (p50 / p99 ms) | Wave 5 FP8 RTFx (p50 / p99 ms) | **Wave 6 BF16 RTFx (p50 / p99 ms)** | **Wave 6 Q8_0 RTFx (p50 / p99 ms)** | **Wave 6 FP8 RTFx (p50 / p99 ms)** | **W6 FP8 vs W5 / HF** |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 50.0 (117.0 / 450.5) | 412.7 (14.9 / 46.1) | **364.0** (16.8 / 47.6) | **410.2** (15.2 / 42.0) | **461.1** (13.4 / 36.3) | **+11.7% / 9.22×** |
| 4 | 76.4 (310.9 / 736.4) | 683.5 (36.0 / 72.8) | **569.5** (43.6 / 82.5) | **669.4** (36.9 / 72.8) | **778.8** (31.8 / 58.3) | **+13.9% / 10.19×** |
| 16 | 149.4 (613.6 / 1218.8) | 1,122.0 (80.0 / 142.7) | **922.1** (99.5 / 168.8) | **1,063.6** (85.9 / 141.7) | **1,269.4** (70.3 / 122.3) | **+13.1% / 8.50×** |
| 32 | 160.3 (1559.2 / 1819.4) | 1,287.5 (139.1 / 192.1) | **1,059.7** (172.6 / 230.0) | **1,218.7** (155.4 / 200.8) | **1,433.1** (139.0 / 177.7) | **+11.3% / 8.94×** |
| 64 | 159.4 (2641.8 / 3435.3) | 1,392.5 (276.2 / 326.8) | **1,150.7** (328.8 / 421.6) | **1,333.7** (282.3 / 344.0) | **1,508.5** (250.5 / 294.3) | **+8.3% / 9.46×** |
| 128 | 166.0 (4432.5 / 5315.0) | 1,416.6 (393.7 / 1023.7) | **1,162.2** (477.1 / 1301.7) | **1,358.0** (408.6 / 1081.6) | **1,501.5** (355.0 / 1026.4) | **+6.0% / 9.05×** |
| 256 | 169.7 (5425.3 / 9697.7) | 1,457.5 (721.8 / 975.4) | **1,185.5** (948.1 / 1154.1) | **1,382.5** (775.4 / 1053.7) | **1,574.1** (599.8 / 890.5) | **+8.0% / 9.28×** |
| **Geomean** | **122.4** | **1,022.9** | **847.2** *(6.92× HF, +9.4% W5)* | **977.6** *(7.99× HF, +21.1% W5)* | **1,134.1** *(9.27× HF, +10.9% W5)* | **+10.9% / 9.27×** |
| **WER** | **5.31–5.81%** | 6.15–6.49% | **5.83%** | **6.10–6.35%** | **6.13–6.49%** | — |

## 3. Phonon STT Side-by-Side: Multi-Turn Realtime Calls + AVX2 Silero VAD v5 (`c=1..2,000` on 1 L4)

Protocol: 1× realtime multi-turn calls (`open_min == open_max == target`, `missing_finals == 0`, `errors == 0`) with `silence_ms=700` (exact match to Phonon `optimize_3_local`) and `silence_ms=300` (Plow low-latency default). Plow runs integrated host-CPU 4-channel AVX2+FMA `dot4` Silero VAD v5 (`--asr-vad-packet silero_vad.pkt`, `129.7 µs/stream-frame` @ 2,000 streams / 8 threads), `Endpointer::tentative()` speculative turn launch, overlapped log-mel, and decoupled `/v1/realtime` sessions (`realtime_sessions=4096`).

### 3a. `silence_ms = 700` vs Phonon STT (`optimize_3_local` on L4)

| Calls | Phonon STT (`optimize_3_local`) `final p50/p90/p99` (`eos p50/p90/p99`) | **Plow W6 BF16** `final p50/p90/p99/max` (`eos p50/p90/p99`) | **Plow W6 Q8_0** `final p50/p90/p99/max` (`eos p50/p90/p99`) | **Plow W6 FP8** `final p50/p90/p99/max` (`eos p50/p90/p99`) |
|---:|---|---|---|---|
| 1 | 1.3 / 1.6 / 1.7 ms *(700.6 / 702.2 / 800.6)* | **0.1 / 0.1 / 0.1 / 0.1 ms** *(201.6 / 401.6 / 401.6)* | **0.1 / 0.1 / 0.1 / 0.1 ms** *(201.0 / 400.7 / 400.7)* | **0.1 / 0.1 / 0.1 / 0.1 ms** *(200.9 / 400.5 / 400.5)* |
| 60 | 0.9 / 4.4 / 10.4 ms *(cliff at c=65: 28.6 / 40.1)* | **0.0 / 0.1 / 0.1 / 0.1 ms** *(201.7 / 600.6 / 601.8)* | **0.0 / 0.1 / 0.2 / 0.3 ms** *(201.7 / 600.4 / 601.9)* | **0.0 / 0.1 / 0.1 / 0.2 ms** *(201.7 / 600.6 / 601.9)* |
| 120 | 2.0 / 46.7 / 62.1 ms *(701.3 / 747.1 / 1301.1)* | **0.0 / 0.1 / 0.3 / 0.5 ms** *(201.7 / 600.2 / 601.8)* | **0.0 / 0.1 / 0.3 / 0.4 ms** *(201.7 / 600.2 / 602.1)* | **0.0 / 0.1 / 0.2 / 2.1 ms** *(201.7 / 600.2 / 601.8)* |
| **200** | **15.4 / 102.8 / 128.9 ms** *(max 150.4; eos 711.6/803.9/1305.3)* | **0.0 / 0.1 / 0.2 / 0.3 ms** *(201.7 / 402.5 / 602.1)* | **0.0 / 0.1 / 0.1 / 0.5 ms** *(201.8 / 402.8 / 602.0)* | **0.0 / 0.1 / 0.2 / 0.8 ms** *(201.8 / 402.5 / 602.4)* |
| 600 | *(3× Phonon max)* | **0.0 / 0.1 / 0.3 / 2.6 ms** *(203.6 / 411.0 / 605.2)* | **0.0 / 0.1 / 0.4 / 1.1 ms** *(202.3 / 405.5 / 602.8)* | **0.0 / 0.1 / 0.4 / 0.9 ms** *(202.2 / 404.5 / 602.7)* |
| 1,000 | *(5× Phonon max)* | **0.0 / 0.1 / 0.3 / 4.0 ms** *(5,266/5,266 finals)* | **0.0 / 0.1 / 0.4 / 4.1 ms** *(5,266/5,266 finals)* | **0.0 / 0.1 / 0.3 / 7.3 ms** *(5,266/5,266 finals)* |
| **1,200** | *(6× Phonon max)* | **0.0 / 0.1 / 0.4 / 221.4 ms** *(6,321/6,321 finals)* | **0.0 / 0.1 / 0.4 / 3.8 ms** *(6,321/6,321 finals)* | **0.0 / 0.1 / 0.4 / 2.6 ms** *(6,321/6,321 finals)* |
| **1,500** | *(7.5× Phonon max)* | **0.0 / 319.7 / 485.0 / 620.8 ms** *(7,900/7,900; 5.46 GiB, 34.6 W)* | **0.0 / 0.1 / 267.8 / 411.9 ms** *(7,900/7,900; 5.09 GiB, 35.3 W)* | **0.0 / 0.1 / 0.4 / 6.1 ms** *(7,900/7,900 finals!)* |
| 1,800 | *(9× Phonon max)* | — | — | **0.0 / 0.2 / 286.4 / 426.4 ms** *(9,480/9,480 finals)* |
| **2,000** | *(10× Phonon max)* | — | — | **0.1 / 296.6 / 461.1 / 599.9 ms** *(10,533/10,533; 5.07 GiB, 34.5 W)* |

### 3b. `silence_ms = 300` (Low-Latency VAD)

| Calls | **Plow W6 BF16** `final p50/p99/max` (`eos p50/p99`) | **Plow W6 Q8_0** `final p50/p99/max` (`eos p50/p99`) | **Plow W6 FP8** `final p50/p99/max` (`eos p50/p99`) |
|---:|---|---|---|
| 200 | **0.0 / 24.0 / 32.1 ms** *(1.8 / 202.4 ms)* | **0.0 / 15.1 / 34.0 ms** *(1.9 / 202.6 ms)* | **0.0 / 18.6 / 25.2 ms** *(1.8 / 202.3 ms)* |
| 600 | **0.0 / 53.0 / 76.5 ms** *(4.3 / 211.4 ms)* | **0.0 / 41.3 / 59.3 ms** *(2.4 / 204.2 ms)* | **0.0 / 31.3 / 48.7 ms** *(2.2 / 203.5 ms)* |
| **1,000** | **0.0 / 83.9 / 194.5 ms** *(10.0 / 235.0 ms, 5,281/5,281)* | **0.0 / 59.5 / 113.3 ms** *(11.3 / 216.5 ms, 5,281/5,281)* | **0.0 / 38.0 / 68.4 ms** *(5.4 / 210.5 ms, 5,281/5,281)* |

## 4. WebSocket Streaming Paced 1× RT + Live Partials & Bursty `flash_crowd_http` (0 Errors)

| Workload | Metric | Trad HF BF16 | Wave 5 FP8 | **Wave 6 BF16** | **Wave 6 Q8_0** | **Wave 6 FP8** |
|---|---|---:|---:|---:|---:|---:|
| WS Paced 1× RT `c=64` | Final p50 / p99 (ms) | — | 15.7 / 27.5 | **22.4 / 38.3** | **18.4 / 34.3** | **16.2 / 28.7** |
| WS Paced 1× RT `c=128` | Final p50 / p99 (ms) | — | 17.0 / 49.7 | **26.2 / 71.0** | **21.4 / 60.0** | **18.1 / 51.2** |
| WS Paced 1× RT `c=256` | Final p50 / p99 (ms) | — | 19.7 / 94.6 | **27.6 / 140.4** | **21.9 / 116.9** | **19.7 / 90.3** |
| WS Paced 1× RT `c=256` | WER (73-clip set) | — | 5.90% | **5.63%** | **6.08%** | **5.93%** |
| Bursty `flash_crowd_http` (715 reqs) | RTFx / SLO ≤1500 ms | 184.7 / 5.31% | 563.5 / 100% | **563.5 / 100%** | **564.6 / 100%** | **565.3 / 100%** |
| Bursty `flash_crowd_http` | p50 / p90 / p99 / max (ms) | 11,476 / 16,626 / 17,594 / 17,663 | 94.8 / 442.8 / 697.7 / 806.5 | **90.1 / 819.8 / 1004.4 / 1049.2** | **98.9 / 656.2 / 861.5 / 887.5** | **71.8 / 555.3 / 732.9 / 777.8** |

## 5. Key Wave 6 Architecture Changes (Tracks 1, 2 & 3 Across BF16 / Q8_0 / FP8)

1. **Track 1 — Lossless Q8_0 Per-Row Scaling + `128×128 NS=2` & Fused Double LayerNorm (`op_speech_ada_{q8,fp8,bf16}.cuh`, `conformer.rs`)**:
   - Added `PLOW_SPEECH_LN_OUT_Q8_ROW` (`0x500`) + `PLOW_SPEECH_GEMM_PATH_Q8_ROW_IN` (`0x400`) pulling `sa[row]` out of the Q8_0 K-loop and enabling `128×128 NS=2` `IMMA.16832` (`100.56 TOPS` standalone, `REG=136`, `0` spills — **`+26.3%`** on `packed.enc.2048` and **`+21.1%`** end-to-end HTTP geomean!).
   - Added `PLOW_SPEECH_LN_DOUBLE` (`0x800`) + `SpeechLayerNormDoubleArgs` fusing the 23 inter-layer `norm_out[L] + norm_ffn1[L+1]` pairs into ONE register pass across BF16, Q8_0, and FP8 (`-23` barriers and `-23` full-tensor HBM round-trips).
   - Added `32×32 WK=2` high-SM-occupancy tile for `M=33..64` small-tile GEMMs.
2. **Track 2 — Device-Resident Multi-Step RNNT Greedy Decode Loop & Predictor Fusion (`op_speech_rnnt_ada.cuh`, `op_speech_f32.cuh`, `devgen/src/rnnt.rs`, `plowrt/src/asr/rnnt.rs`)**:
   - Fused `batch.predict` LSTM `hh` GEMMs onto `gates` (`res = gates, res_scale = 1.0`, eliminating both `ScaledAddF32` ops) and replaced 2-op `z`-bounce `store_rows` with 1-op `StreamTailF32` mode-4 parallel scatters (`22 → 15` ops/predict).
   - Added `PLOW_SPEECH_RNNT_DECODE_ADVANCE` (`0x5251`), `PLOW_SPEECH_GEMM_PATH_DYN_M` (`0x800`), `SpeechRnntDecodeAdvanceArgs`, and `batch.decode.loop.{B}.{W}` (`K=16` for `B<=8`, `K=8` for `B>=16`) chaining 8–16 full `[dyn_predict -> dyn_joint_argmax -> advance]` rounds per GPU launch (`+10.9%` FP8, `+21.1%` Q8_0, `+9.4%` BF16 HTTP geomean; `c=1` FP8 `14.9 → 13.4 ms`, `c=256` p50 `721.8 → 599.8 ms`).
   - Eliminated full-buffer `sub_buf.fill(0.0)` in `upload_packed` (zeros padding tails only).
3. **Track 3 — 4-Channel AVX2+FMA Silero VAD v5 & 2,000-Call Live Scale (`plowrt/src/asr/vad.rs`, `serving.rs`)**:
   - Added 4-output-channel `dot4::<FMA>` for `Conv1dF32` and `DenseGemmF32` in `vad.rs` (`129.7 µs/stream-frame` at 2,000 streams on 8 threads, exact reference parity) and raised `realtime_sessions` cap `2048 → 4096`.
   - Scaled 1× L4 to **1,500 concurrent live calls at `p99 = 0.4 ms`** (`7.5×` Phonon max) and **2,000 concurrent live calls with `10,533/10,533` finals (`0` miss, `0` err)** on FP8, and **1,200 sub-ms / 1,500 max live calls** on both Lossless Q8_0 and Native BF16.
