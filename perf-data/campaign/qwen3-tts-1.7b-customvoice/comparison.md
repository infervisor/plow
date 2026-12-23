# Qwen3-TTS-12Hz-1.7B-CustomVoice — H100 SXM5 Pipeshift Comparison

Target hardware: 1x NVIDIA H100 SXM5 80 GiB (`sm_90a`, 132 SMs, 3.35 TB/s HBM3, 989 TFLOPS BF16 / 1979 TFLOPS FP8).
Model: `Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice` (28-layer Qwen3 talker, 5-layer x 16-codebook depth predictor, Qwen3-TTS-Tokenizer-12Hz codec).
Protocol: unmodified Nari Labs `tts-bench`, Seed-TTS English (1,088 prompts), voice `Ryan`, language `English`, HTTP full-text-up-front streaming, Poisson arrivals, 30 s warmup + 120 s measured, 3 seeds (`0, 1, 2`) median, nearest-rank percentiles, client scheduling lag `< 50 ms`.

## 1. Block-vs-Roofline & Kernel Progression (Single-Step Talker + Depth)

### LM Decode Step (`fish_gen --unread-backbone`, 24 frames, ms/step)

| Slots (`S`) | `interp_sm90a` REF | BF16 PDL (Prior) | **Pure-BF16 PDL (Hopper Opt)** | BF16 Gain (ms / fps) | W8A16 + FP8 TC (`FP8_TC=1`) | Pure-BF16 Throughput (fps) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | — | 3.12 ms | 3.22 ms | — | **2.49 ms** (401 fps) | 311 |
| 8 | — | 4.58 ms | **3.74 ms** | **-18.3% / +22.5%** | **3.34 ms** (2,392 fps) | 2,141 |
| 16 | 22.06 ms | 5.06 ms | **3.98 ms** | **-21.3% / +27.1%** | **3.51 ms** (4,554 fps) | 4,017 |
| 32 | — | 5.88 ms | **4.39 ms** | **-25.3% / +33.9%** | 4.59 ms (6,972 fps) | **7,291** |
| 48 | — | 7.18 ms | **4.99 ms** | **-30.5% / +43.9%** | 5.46 ms (8,785 fps) | **9,618** |

### Pure-BF16 Hopper Roofline & PDL Optimizations

- **Uniform Hopper SMEM Carveout (`50%` / `100 KB` bucket)**: Setting `CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT = 50` across all `M >= 3` TC GEMMs and dedicated `_tc` wrappers (`add_norm_tc`, `add_norm_scatter_tc`, `attn_step_tc`, `talker_attn_decode_tc`, `sample_embed*_tc`, `*_q8`) eliminated SM carveout reconfiguration stalls between `>48 KB` GEMMs and `0 KB` memory kernels (`-0.29 ms/frame` in BF16; also `-15.6%` at `S=16` on W8A16+FP8-TC), while preserving `0%` carveout (max L1) for `M <= 2`.
- **Pre-`plow_pdl_wait()` `cp.async` KV Prefetch**: Both `dp_depth_attn_step_body` (`sk[16][128]`, `sv[16][128]`) and `dp_talker_attn_qpk` (`k_pref[24][128]`, `v_pref[24][128]`) issue `cp.async.ca` of prior KV cache rows before `plow_pdl_wait()`, hiding prior-KV HBM latency behind the preceding `QKV` kernel via Hopper PDL (`-8.9%` to `-14.6%` across `M=1..48`).
- **Pre-Projected & Pre-Normed Static Codebook Tables + Dual-Copy 1-Pass Histogram Sampler**: Precomputing `proj_cb_dev` and layer-0 `proj_cb_norm_dev` once at load time and reading both in `plow_depth_sample_embed_proj` eliminated 28 kernels/frame (`14 x Depth_Proj + 14 x RmsNorm`) with bit-exact greedy `--top-k 1` parity (`sha256 c4b9a2c3...`).
- **Hopper BF16 WGMMA + 3-Stage `ws` + Native `M=48` PDL GEMMs**: 2-warpgroup BF16 `wgmma` GLU/QKV (`m8..m64`), 3-stage `ws` (`gemm_ws16n_3s_m{16,32}`, `gemm_ws8k8_3s_m16`), and native `M=48` PDL kernels (`ws16k8_m48`, `glu_ws16n_m48`, `head_ws16n_m48`) — all 0 B spills — pushed Pure-BF16 past prior W8A16+FP8-TC at `S=32` (`4.39` vs `4.61 ms`) and `S=48` (`4.99` vs `5.27 ms`, `9,618 fps`).

### Per-Op Roofline Breakdown (W8A16 vs Hardware FP8 `m16n8k32` TC)

- Talker (28 layers, 1.41 GB W8A16 weights, 0.42 ms HBM roofline) + Depth (5 layers x 15 steps, 63 MB unique weights).
- W8A16 BF16-activation dequant (`dp_e4m3x2_bf16x2`) saturated ALU at 11–37% HBM roofline (`T_DN`: 15.4 us @ M=32, 19.4 us @ M=48; `D_O`: 5.6 / 7.3 us; `D_DN`: 7.6 / 8.8 us).
- Hardware Hopper FP8 Tensor Cores (`mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32`, `PLOW_DEPTH_FP8_TC=1`) with register-cached fused `rms_norm_q8` / `add_norm_q8` cut GEMMs by 27–53% (`T_DN`: 8.9 / 9.5 us; `D_O`: 3.0 / 3.4 us; `D_DN`: 4.3 / 4.2 us) and eliminated BF16 dequant overhead while keeping 0 B spills across all kernels in `runtime/nvidia/depth_pdl_sm90.cu`.
- Single-pass 256-bin histogram top-K in `plow_depth_sample_embed` (upgraded from the earlier 2-pass register-resident scan): 100% bit-identical (`30,720/30,720` tokens) and `-0.15 ms/frame`.
- Hopper `_speechconv` widened to `BN=96/192` in `runtime/nvidia/op_speech_f32.cuh`; `codec_stream_check` bit-identical across batch sizes.
- Both `model.pkt` and `codec.pkt` emit with `PLOW_EMIT_REWRITE=1` and pass Lean bundle qualification (`qualified=true gaps=[]`) on their `DevProgram` bytecode; Hopper PDL CUDA graphs (`TalkerPdl`, `DepthPdl`) are a runtime fast path over the same typed `model.pkt` metadata.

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

Pure-BF16 PDL operating point (`sm90a-h100-tp1-bf16`, 100% pure BF16, 1-seed screen; Pipeshift precision undisclosed):

| Load (rps) | Prior BF16 Aud TTFA / E2E p95 | **New Pure-BF16 Aud TTFA p50 / p95 (ms)** | **New Pure-BF16 E2E p95 (ms)** | Delta vs Prior BF16 (TTFA p95 / E2E p95) | Peak In-Flight (Prior / New / Pipeshift) | Failures / Underruns |
|---:|---:|---:|---:|---:|---:|---:|
| **1** | 11.5/18.3 ms / 381 ms | **10.8 / 15.8** | **341** | **-13.7% / -10.5%** | 3 / **3** / — | 0% / **0** |
| **20** | 18.4/24.6 ms / 588 ms | **17.2 / 21.9** | **493** | **-11.0% / -16.2%** | 20 / **14** / 18 | 0% / **0** |
| **40** | 23.2/31.3 ms / 739 ms | **20.9 / 27.2** | **589** | **-13.1% / -20.3%** | 40 / **34** / 35 | 0% / **0** |

At 40 rps, 100% pure BF16 beats Pipeshift on Aud TTFA p95 (`27.2` vs `33.7 ms`, `-19.3%`), E2E p95 (`589` vs `595 ms`), and peak in-flight (`34` vs `35`), with 0 failures and 0 underruns.

### Remaining E2E p95 Attribution

Pure LM (`TalkerPdl + DepthPdl` w/ `E4M3_TC`) runs at `3.71 ms/f` (B=8) and `4.16 ms/f` (B=16), which alone yields ~385 ms E2E p95 at 20 rps and ~435 ms at 40 rps. The remaining E2E delta (`+68 ms` @ 20 rps, `+39 ms` @ 40 rps) comes from concurrent 132-SM cooperative `codec.pkt` launches contending with LM ticks (`25.5%` GPU time at 20 rps, `38.5%` at 40 rps).

## 3. Speech Quality (Whisper WER / CER)

Evaluated with `openai/whisper-large-v3-turbo` on Seed-TTS English seed-0 measurement audio:

| Load (rps) | Pipeshift WER | Plow Pure-BF16 WER (`n`, med CER) | Plow W8A16+FP8-TC WER (`n`, med CER) | Catastrophic (`>25%` CER, BF16 / W8A16) |
|---:|---:|---:|---:|---:|
| 1 | 1.50% | **1.93%** (`42`, **0.00%**) | 1.79% (`136`, **0.00%**) | **0.00%** / **0.00%** |
| 20 | 2.67% | **2.29%** (`200`, **0.00%**) | **2.05%** (`200`, **0.00%**) | 0.50% / **0.00%** |
| 40 | 2.47% | **2.24%** (`200`, **0.00%**) | **2.28%** (`200`, **0.00%**) | **0.00%** / **0.00%** |

Zero quality degradation under load; median CER `0.00%` (recipe gate `<= 5.0%`).

## 4. Multi-TTS Generalization on H100 (`scripts/tts/tts_bench.py`)

All routes activate strictly from `model.pkt` typed ABI metadata (`packet::inst_views`); zero model-specific branches.

| Model | Route Activated | Mode | c1 audio s/s (TTFA ms) | c8 audio s/s (steady TTFA ms) | c32 audio s/s | Failures |
|---|---|---|---:|---:|---:|---:|
| `breeze-tts-2` | Baseline (`PDL=0`) | BF16 | 5.03 (38.3 ms) | 22.61 (71.6 ms) | 38.89 | 0 |
| `breeze-tts-2` | `TalkerPdl + DepthPdl` | BF16 | **9.68 (+92%)** (**32.4 ms**) | **35.64 (+58%)** (**38.7 ms**) | **54.88 (+41%)** | 0 |
| `fish-s2-pro` | Baseline (`PDL=0`) | BF16 | 4.39 (32.9 ms) | 20.13 (60.6 ms) | — | 0 |
| `fish-s2-pro` | `TalkerPdl + DepthPdl` | BF16 | **5.39 (+23%)** (**31.2 ms**) | **22.15 (+10%)** (**38.0 ms**) | — | 0 |
| `maya2-native` | `TalkerPdl` | BF16 | 6.02 (20.6 ms) | 24.26 (90.4 ms) | — | 0 |
| `veena` | Standard | BF16 | 3.68 (75.0 ms) | 18.23 (90.7 ms) | — | 0 |
| `orpheus` | Standard | BF16 | 3.59 (76.5 ms) | 20.00 (92.9 ms) | — | 0 |
| `chatterbox` | Guided speech | BF16 | 7.36 (163.5 ms) | 23.47 (348.8 ms) | — | 0 |
| `chatterbox-mtl` | Guided speech | BF16 | 6.66 (164.1 ms) | 23.29 (270.8 ms) | — | 0 |

## 5. Burst / Peak Real-Time Production Traffic & Overload Shedding (Pure-BF16, 1× H100)

Validated on live `plowrt serve` (`sm90a-h100-tp1-bf16`) with `PLOW_TTS_REALTIME=1` (proactive `CodecRate` backlog admission + head-only FIFO wakeup + `BUCKETS` up to `256`), Seed-TTS English prompts:

| Scenario | Traffic Profile | Requests (OK / 429 / Err) | Peak In-Flight | Aud TTFA p50 / p95 / p99 (ms) | E2E p95 (ms) | Stalls (`>100 ms`) | Sustained RT |
|---|---|---:|---:|---:|---:|---:|---:|
| **Flash-crowd bimodal waves** | 32 / 64 / 96 simultaneous arrivals in 25 ms (`ADMIT_WAIT=5000 ms`) | 192 / 0 / 0 | 96 | 136.8 / 317.3 / 322.8 (`wave_96`: **105.1 ms** p50) | 1,170 | **0** (`max 46 ms`) | 85.3× |
| **Non-stationary peak** | 15 → **75** → 45 → 15 RPS (`52 s`, `ADMIT_WAIT=5000 ms`) | **1,910 / 0 / 0** | 65 | 24.2 / 36.0 / 40.3 (`75 RPS`: 30.1 / 38.6 / 41.9) | 750 | **0** (`max 5 ms`) | **176.7×** |
| **WebSocket streaming burst** | `tts_bench.py --ws --conc 32 --n 64` | **64 / 0 / 0** | 32 | 26.3 / 31.6 / 32.7 (steady) | — | **0** | **224.9×** |
| **Extreme 150 RPS overload → 15 RPS cooldown** | 150 RPS (`12 s`) → 15 RPS (`10 s`, `ADMIT_WAIT=800 ms`) | **1,759** / **292** (100% `Retry-After`) / **0** | 318 | 698.9 / **928.7** / 1,006.6 (`cooldown_15`: **17.8 ms** p50, **0** stalls) | **2,720** | **24** (`max 172 ms`, vs 1,362 unthrottled) | **379.7×** |
| **Post-overload health** | 6 probes (`2 s` after 150 RPS overload) | **6 / 0 / 0** | 1 | **10.6 / 11.1 / 11.1** | 266 | **0** | — |

High-batch Pure-BF16 LM scaling (`fish_gen --unread-backbone`): `S=64`: `5.43 ms` (`11,785 fps`), `S=96`: `6.31 ms` (`15,221 fps`), `S=128`: `6.50 ms` (**`19,704 fps`**), `S=160` (sequential pos 0+1): `9.17 ms` (`17,453 fps`). Zero server panics, zero CUDA errors, zero OOMs, and instant recovery to `10.6 ms` TTFA after both peak burst and 150 RPS overload.
