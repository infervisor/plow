# Cohere Transcribe 2.0 (2.0B) on NVIDIA L4 (`sm_89`, 58 SMs, 72 W TDP)

Comparison of **Plow unified single-packet Ada FP8 + FP16-TC (`cohere_asr_v2.v1`, 6.45 GiB VRAM for 256 slots)** vs **HuggingFace `transformers 5.27.1` BF16** on the 73-clip LibriSpeech validation set (`c=1..384` live HTTP + `715`-request `flash_crowd_http`, `0` errors across all runs).

## Calibrated Roofline Progression (`packet_bench` on L4)

| Program | v1 (ms) | v2 (ms) | Speedup | Key Optimization |
|---|---:|---:|---:|---|
| `sub.1.512` | 0.414 | **0.402** | 1.03× | Ada NHWC TC Conv2d + pre-transposed FP8 bridge |
| `enc.64` | 21.33 | **17.99** | 1.19× | Single-pass `BM=64/BN=32` small-M + fused SwiGLU + fused QKV |
| `enc.1024` | 130.67 | **110.48** | 1.18× | `BM=128/BN=128` L2-swizzled FP8 TC + Dual-B SwiGLU (`-24.2 GB` HBM/4096) |
| `enc.2048` | 273.64 | **204.25** | 1.34× | + FP16 TC (`m16n8k16`) tiled bidirectional FlashAttention + 8-row sliding `conv_mod` |
| `enc.4096` | 555.77 | **416.72** | 1.33× | ~85% of 72 W power-capped L4 FP8 TC roof |
| `dec.16` | 1.220 | **1.186** | 1.03× | Fused Dual-B SwiGLU + slot-compacted GQA self-attn + cached BF16 cross-KV |
| `dec.64` | 1.711 | **1.485** | 1.15× | `43,100 tok/s` across 64 active slots |
| `dec.256` | 2.724 | **2.517** | 1.08× | `101,700 tok/s` across 256 active slots |

## Serving Comparison (`c=1..384` + `flash_crowd_http`)

| Scenario / Conc | Plow RTFx | HF BF16 RTFx | Gain | Plow p50 (ms) | HF p50 (ms) | Plow p90 (ms) | HF p90 (ms) | Plow p99 (ms) | HF p99 (ms) | Plow WER |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `c=1` | **78.8** | 21.7 | **3.63×** | **73.3** | 271.8 | **132.2** | 462.2 | **431.6** | 1089.2 | 3.39% |
| `c=4` | **126.7** | 54.7 | **2.32×** | **184.8** | 391.3 | **303.3** | 772.3 | **819.3** | 1270.6 | 3.39% |
| `c=16` | **240.4** | 92.5 | **2.60×** | **373.5** | 867.8 | **678.3** | 2161.9 | **1804.5** | 2161.9 | 3.13% |
| `c=32` | **368.8** | 94.2 (peak) | **3.92×** | **456.1** | 1617.3 | **766.2** | 3086.0 | **1297.2** | 3086.0 | 3.39% |
| `c=64` | **353.9** | 75.5 | **4.69×** | **983.4** | 4965.9 | **1093.0** | 4965.9 | **1352.0** | 4965.9 | 3.30% |
| `c=128` (256 reqs) | **447.4** | — | **4.75× HF peak** | **1421.1** | — | **1953.9** | — | **2582.7** | — | 3.30% |
| `c=256` (256 reqs) | **478.7** | — | **5.08× HF peak** | **2769.6** | — | **3301.8** | — | **3423.6** | — | 3.20% |
| `c=384` (384 reqs) | **455.8** | — | **4.84× HF peak** | **3290.6** | — | **4478.6** | — | **4800.8** | — | 3.22% |
| `flash_crowd_http` (715 reqs) | **456.5** | — | **4.85× HF peak** | **2138.9** | — | **2861.7** | — | **3361.8** | — | 3.26% |
