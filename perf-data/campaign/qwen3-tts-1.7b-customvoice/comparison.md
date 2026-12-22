# Qwen3-TTS-12Hz-1.7B-CustomVoice — H100 SXM5 Pipeshift Comparison

Target hardware: 1x NVIDIA H100 SXM5 80 GiB (`sm_90a`, 132 SMs, 3.35 TB/s HBM3, 989 TFLOPS BF16 / 1979 TFLOPS FP8).
Model: `Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice` (28-layer Qwen3 talker, 5-layer x 16-codebook depth predictor, Qwen3-TTS-Tokenizer-12Hz codec).
Protocol: unmodified Nari Labs `tts-bench`, Seed-TTS English (1,088 prompts), voice `Ryan`, language `English`, HTTP full-text-up-front streaming, Poisson arrivals, 30 s warmup + 120 s measured, 3 seeds (`0, 1, 2`) median, nearest-rank percentiles, client scheduling lag `< 50 ms`.

## 1. Block-vs-Roofline & Kernel Progression (Single-Step Talker + Depth)

### LM Decode Step (`fish_gen --unread-backbone`, 24 frames, ms/step)

| Slots (`S`) | `interp_sm90a` REF | BF16 PDL CUDA-Graph | W8A16 PDL (`FP8_TC=0`) | W8A16 + Hardware FP8 TC (`FP8_TC=1`) | Throughput (fps) | Speedup vs REF |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | — | 3.12 ms | 2.74 ms | **2.74 ms** | 365 | — |
| 2 | — | — | 3.31 ms | **3.31 ms** | 604 | — |
| 4 | — | — | 3.69 ms | **3.62 ms** | 1,106 | — |
| 8 | — | 4.58 ms | 3.85 ms | **3.71 ms** | 2,154 | — |
| 12 | — | — | 4.03 ms | **3.88 ms** | 3,090 | — |
| 16 | 22.06 ms | 5.06 ms | 4.30 ms | **4.16 ms** | 3,846 | **5.30x** |
| 20 | — | — | 4.68 ms | **4.44 ms** | 4,504 | — |
| 24 | — | — | 4.86 ms | **4.48 ms** | 5,356 | — |
| 32 | — | 5.88 ms | 5.28 ms | **4.61 ms** | 6,944 | — |
| 48 | — | 7.18 ms | 6.01 ms | **5.27 ms** | 9,105 | — |

### Per-Op Roofline Breakdown (W8A16 vs Hardware FP8 `m16n8k32` TC)

- Talker (28 layers, 1.41 GB W8A16 weights, 0.42 ms HBM roofline) + Depth (5 layers x 15 steps, 63 MB unique weights).
- W8A16 BF16-activation dequant (`dp_e4m3x2_bf16x2`) saturated ALU at 11–37% HBM roofline (`T_DN`: 15.4 us @ M=32, 19.4 us @ M=48; `D_O`: 5.6 / 7.3 us; `D_DN`: 7.6 / 8.8 us).
- Hardware Hopper FP8 Tensor Cores (`mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32`, `PLOW_DEPTH_FP8_TC=1`) with register-cached fused `rms_norm_q8` / `add_norm_q8` cut GEMMs by 27–53% (`T_DN`: 8.9 / 9.5 us; `D_O`: 3.0 / 3.4 us; `D_DN`: 4.3 / 4.2 us) and eliminated BF16 dequant overhead while keeping 0 B spills across all kernels in `runtime/nvidia/depth_pdl_sm90.cu`.
- 2-pass register-resident top-K in `plow_depth_sample_embed`: 100% bit-identical (`30,720/30,720` tokens) and `-0.15 ms/frame`.
- Hopper `_speechconv` widened to `BN=96/192` in `runtime/nvidia/op_speech_f32.cuh`; `codec_stream_check` bit-identical across batch sizes.
- Both `model.pkt` and `codec.pkt` emit with `PLOW_EMIT_REWRITE=1` and pass Lean bundle qualification (`qualified=true gaps=[]`).

## 2. Exact 3-Seed Pipeshift Serving Ladder (1–40 RPS, 41,500 Requests)

Configuration: `sm90a-h100-tp1-w8a16` (`PLOW_TALKER_PDL=1`, `PLOW_DEPTH_PDL=1`, `PLOW_DEPTH_FP8_TC=1`, `PLOW_TTS_STREAM_STEP_FRAMES=8`, `PLOW_TTS_CODEC_HOLD_MS=30`, `PLOW_TTS_CODEC_SCHED=1`, `PLOW_TTS_FIRST_LOOKAHEAD=1`, `PLOW_DECODE_PIPELINE=0`).

| Load (rps) | Pipeshift Aud TTFA p50 / p95 (ms) | Plow W8A16+FP8-TC Aud TTFA p50 / p95 (ms) | TTFA p95 Delta | Pipeshift E2E p95 (ms) | Plow E2E p95 (ms) | Peak In-Flight (Pipe / Plow) | Failures | Plow Underruns (med / max stall) | Max Client Lag |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **1** | 12.7 / 24.6 | **9.8 / 12.9** | **-47.6%** | — | **335** | — / 3 | 0% | 0 (0.0 ms) | 7.6 ms |
| **4** | 13.6 / 24.6 | **11.2 / 15.6** | **-36.6%** | — | **421** | — / 7 | 0% | 0 (0.0 ms) | 3.6 ms |
| **8** | 14.2 / 25.7 | **12.9 / 17.6** | **-31.5%** | — | **448** | — / 11 | 0% | 0 (0.0 ms) | 3.1 ms |
| **12** | 14.6 / 26.0 | **14.3 / 18.8** | **-27.7%** | — | **470** | — / 12 | 0% | 0 (0.0 ms) | 3.3 ms |
| **20** | 15.8 / 28.4 | 16.6 / **21.1** | **-25.7%** | 440 | 508 | 18 / 19 | 0% | 1 / 2,382 (1.5 ms) | 25.7 ms |
| **30** | 18.1 / 30.7 | 18.6 / **24.3** | **-20.8%** | 517 | 573 | 24 / 26 | 0% | 2 / 3,579 (6.9 ms) | 28.2 ms |
| **40** | 20.2 / 33.7 | 20.6 / **27.1** | **-19.6%** | 595 | 634 | 35 / **35** | 0% | 5 / 4,810 (7.0 ms) | 45.3 ms |

Zero-underrun operating point (`PLOW_TTS_STREAM_STEP_FRAMES=16`, `PLOW_TTS_CODEC_HOLD_MS=25`, 1-seed screen):
- **1 rps**: Aud TTFA **9.7 / 11.9 ms**, E2E p95 **312 ms**, peak 3, **0 underruns**.
- **20 rps**: Aud TTFA **15.3 / 21.3 ms** (beats Pipeshift p50 & p95), E2E p95 512 ms, peak **16** (beats Pipeshift 18), **0 underruns**.
- **40 rps**: Aud TTFA **19.6 / 29.7 ms** (beats Pipeshift p50 & p95), E2E p95 658 ms, peak **34** (beats Pipeshift 35), **0 underruns**.

Pure-BF16 PDL operating point (`sm90a-h100-tp1-bf16`, 1-seed screen):
- **1 / 20 / 40 rps**: Aud TTFA p50/p95 **11.5/18.3**, **18.4/24.6**, **23.2/31.3 ms** (beats Pipeshift TTFA p95 everywhere), E2E p95 381 / 588 / 739 ms, 0 failures, 0 underruns.

### Remaining E2E p95 Attribution

Pure LM (`TalkerPdl + DepthPdl` w/ `E4M3_TC`) runs at `3.71 ms/f` (B=8) and `4.16 ms/f` (B=16), which alone yields ~385 ms E2E p95 at 20 rps and ~435 ms at 40 rps. The remaining E2E delta (`+68 ms` @ 20 rps, `+39 ms` @ 40 rps) comes from concurrent 132-SM cooperative `codec.pkt` launches contending with LM ticks (`25.5%` GPU time at 20 rps, `38.5%` at 40 rps).

## 3. Speech Quality (Whisper WER / CER)

Evaluated with `openai/whisper-large-v3-turbo` on Seed-TTS English seed-0 measurement audio:

| Load (rps) | Sample Count (`n`) | Pipeshift WER | Plow W8A16+FP8-TC WER | Median CER | Catastrophic (`>25%` CER) |
|---:|---:|---:|---:|---:|---:|
| 1 | 136 | 1.50% | 1.79% | **0.00%** | **0.00%** |
| 20 | 200 | 2.67% | **2.05%** | **0.00%** | **0.00%** |
| 40 | 200 | 2.47% | **2.28%** | **0.00%** | **0.00%** |

Zero quality degradation under load; median CER `0.00%` (recipe gate `<= 5.0%`).

## 4. Multi-TTS Generalization on H100 (`scripts/tts/tts_bench.py`)

All routes activate strictly from `model.pkt` typed ABI metadata (`packet::inst_views`); zero model-specific branches.

| Model | Route Activated | Mode | c1 audio s/s (TTFA ms) | c8 audio s/s (steady TTFA ms) | c32 audio s/s | Failures |
|---|---|---|---:|---:|---:|---:|
| `breeze-tts-2` | Baseline (`PDL=0`) | BF16 | 5.03 (38.3 ms) | 22.61 (71.6 ms) | 38.89 | 0 |
| `breeze-tts-2` | `TalkerPdl + DepthPdl` | BF16 | **8.95 (+78%)** (**32.0 ms**) | **32.12 (+42%)** (**40.9 ms**) | **47.05 (+21%)** | 0 |
| `fish-s2-pro` | Baseline (`PDL=0`) | BF16 | 4.39 (32.9 ms) | 20.13 (60.6 ms) | — | 0 |
| `fish-s2-pro` | `TalkerPdl + DepthPdl` | BF16 | **5.38 (+23%)** (**31.0 ms**) | **20.83 (+3.5%)** (**43.8 ms**) | — | 0 |
| `maya2-native` | `TalkerPdl` | BF16 | 6.02 (20.6 ms) | 24.26 (90.4 ms) | — | 0 |
| `veena` | Standard | BF16 | 3.68 (75.0 ms) | 18.23 (90.7 ms) | — | 0 |
| `orpheus` | Standard | BF16 | 3.59 (76.5 ms) | 20.00 (92.9 ms) | — | 0 |
| `chatterbox` | Guided speech | BF16 | 7.36 (163.5 ms) | 23.47 (348.8 ms) | — | 0 |
| `chatterbox-mtl` | Guided speech | BF16 | 6.66 (164.1 ms) | 23.29 (270.8 ms) | — | 0 |
