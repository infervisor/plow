# Cohere Transcribe 2.0 (2.0B) on NVIDIA L4 (`sm_89`, 58 SMs, 72 W TDP)

Comparison of **Plow unified single-packet Ada FP8 + FP16-TC Wave 2 (`encdec.greedy.v1`, 6.45 GiB VRAM for 256 slots)** vs **Plow v2 baseline** and **HuggingFace `transformers 5.27.1` BF16** on the 73-clip LibriSpeech validation set (`256` reqs/level `c=1..384` live HTTP + `715`-request `flash_crowd_http`, `0` errors across all runs).

## Calibrated Roofline Progression (`packet_bench` on L4, 72 W TDP)

| Program | v1 (ms) | v2 (ms) | **Wave 2 (ms)** | W2 vs v2 | Key Wave 2 Optimization |
|---|---:|---:|---:|---:|---|
| `sub.1.512` | 0.414 | 0.402 | **0.125** | **3.22×** | Fused FP16-I/O TC subsampler (`Conv2dFused` + DW + 1x1 SiLU) + zero-copy pack |
| `sub.4.512` | — | 1.616 | **0.244** | **6.63×** | Batched FP16-I/O TC subsampler |
| `sub.4.1536` | — | 5.127 | **0.701** | **7.31×** | Length-masked batched FP16-I/O TC subsampler |
| `sub.16.1536` | — | — | **2.647** | `165 µs/clip` | New 16-clip subsampler rung (4× fewer subsampler launches at high `c`) |
| `enc.64` | 21.33 | 18.00 | **17.61** | 1.02× | Per-Row FP8 RMSNorm + `OUT_F16` QKV/PW1 + quant-only Per-Row FP8 `O_proj` |
| `enc.256` | — | 36.78 | **32.84** | **1.12×** | 1-pass Dual-B Per-Row FP8 SwiGLU (`BM=16/32/64, BN=128, BK=128`, 0 spills) |
| `enc.512` | — | 62.40 | **51.30** | **1.22×** | `O_proj` `2.48×`, `PW1` `1.98×`, `QKV` `1.47×`, `QkvNormRopeF16` `1.76×` |
| `enc.1024` | 130.67 | 109.27 | **87.75** | **1.25×** | `SwiGLU` `77.4 TOPS` sustained @ 72 W TDP (0 `STL`/`LDL` spills), `FFN_down` `2.0×` |
| `enc.2048` | 273.64 | 203.99 | **157.43** | **1.30×** | ~97% of 72 W sustained L4 FP8 TC roof |
| `enc.4096` | 555.77 | 417.63 | **318.97** | **1.31×** | Sustained 72 W TDP ceiling across 48L Macaron Conformer |
| `dec.1` | — | 1.198 | **1.102** | **1.09×** | Fused FP16 `self_qkv` + 58-SM fused Per-Row FP8 `lm_head+argmax` (`-16.8 MB` logits) |
| `dec.16` | 1.220 | 1.187 | **1.162** | 1.02× | Zero-copy typed metadata staging (`SpeechEncDecDecMeta`) |
| `dec.64` | 1.711 | 1.479 | **1.414** | **1.05×** | `45,260 tok/s` across 64 active slots |
| `dec.128` | — | 2.167 | **1.501** | **1.44×** | `85,280 tok/s` across 128 active slots (eliminated 16.8 MB `dec_logits` R/W) |
| `dec.256` | 2.724 | 2.517 | **2.312** | **1.09×** | `110,720 tok/s` across 256 active slots |

## Serving Comparison (`c=1..384` + `flash_crowd_http`)

| Scenario / Conc | **Plow W2 RTFx** | Plow v2 RTFx | HF BF16 RTFx | Gain vs HF | **Plow W2 p50 (ms)** | HF p50 (ms) | **Plow W2 p90 (ms)** | **Plow W2 p99 (ms)** | Plow W2 WER |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `c=1` | **86.5** | 78.8 | 21.7 | **3.99×** | **63.6** | 271.8 | **119.2** | **388.2** | 3.27% |
| `c=4` | **156.1** | 126.7 | 54.7 | **2.85×** | **146.8** | 391.3 | **298.7** | **539.2** | 3.20% |
| `c=16` | **364.9** | 240.4 | 92.5 | **3.94×** | **247.0** | 867.8 | **449.7** | **984.7** | 3.10% |
| `c=32` | **471.6** | 368.8 | 94.2 (peak) | **5.01×** | **399.0** | 1617.3 | **606.5** | **1273.0** | 3.08% |
| `c=64` | **543.5** | 353.9 | 75.5 | **7.20×** | **619.0** | 4965.9 | **1136.2** | **1818.1** | 3.08% |
| `c=128` | **562.1** | 447.4 | — | **5.97× HF peak** | **1202.5** | — | **2026.2** | **2618.7** | 3.27% |
| `c=256` | **630.6** | 478.7 | — | **6.69× HF peak** | **2159.0** | — | **2312.2** | **2461.3** | 3.10% |
| `c=384` | **635.4** | 455.8 | — | **6.75× HF peak** | **2132.2** | — | **2281.0** | **2441.2** | 3.17% |
| `flash_crowd_http` (715 reqs) | **542.6** | 456.5 | — | **5.76× HF peak (SLO 72.7% vs 15.4%)** | **831.8** | — | **2441.7** | **2833.9** | 3.29% |
