# Qwen3-ASR 0.6B on NVIDIA L4 (`sm_89`, 58 SMs, 72 W TDP)

Comparison of **Plow Ada FP8 (`ada_fp8lt_v4`)** vs **honest no-cache vLLM 0.31.0** (`--no-enable-prefix-caching --mm-processor-cache-gb 0`) on the 73-clip LibriSpeech validation set (`256` requests/level + `715`-request `flash_crowd_http` bursty traffic, `0` errors across all runs).

## Key Kernel & Runtime Optimizations
- **Overlapped 1-pass `BM=128, BN=128, K=32` Ada FP8 TC Conv2d (`sp_cs_conv_fp8_ada`):** `packed.64.0` `16.17 ms -> 11.09 ms` (beats cuDNN BF16 `12.37 ms` by `12%`); `packed.128.0` `32.21 ms -> 22.13 ms` (beats cuDNN BF16 `25.26 ms` by `14%`).
- **W8A8 FP8 cuBLASLt decoder + FP8 cuBLASLt `lm_head` + FP8 KV cache + coalesced 16-lane/row `fa_decode_rg8_hd128_item`:** `B=1: 3.35 ms (298.5 tok/s)`, `B=64: 7.79 ms (8,199 tok/s)`, `B=256: 19.99 ms (12,773 tok/s)`.
- **Packed varlen FP8 prefill (`PLOW_NV_FP8_PACKED_VARLEN=1` on Ada `HD=128`):** `interp_sm89_pfpackedseg` `224.8 us -> 103.7 us` (`2.17x`).
- **Parked-slot `kvlen=1` masking** in `serve/engine.rs` + deferred/back-to-back prefill scheduling.

## Serving Comparison (`c=1..384` + `flash_crowd_http`)

| Scenario / Conc | Plow RTFx | vLLM RTFx | Gain | Plow p50 (ms) | vLLM p50 (ms) | Plow p90 (ms) | vLLM p90 (ms) | Plow p99 (ms) | vLLM p99 (ms) | Plow WER |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `c=1` | **69.7** | 40.9 | **1.70×** | **83.6** | 141.6 | **151.3** | 254.5 | **347.5** | 574.3 | 4.16% |
| `c=4` | **160.2** | 130.8 | **1.22×** | **147.4** | 177.7 | **249.0** | 318.2 | **572.0** | 692.1 | 4.23% |
| `c=16` | **375.0** | 335.5 | **1.12×** | **245.5** | 278.9 | **431.5** | 477.6 | **917.7** | 1044.3 | 4.35% |
| `c=32` | **449.3** | 446.5 | **1.01×** | **393.5** | 395.1 | 704.5 | 659.8 | 1557.4 | 1465.3 | 4.13% |
| `c=64` | **563.7** | 543.1 | **1.04×** | **564.9** | 606.9 | 1051.6 | 1027.0 | 1710.5 | 1672.7 | 4.01% |
| `c=128` | **667.6** | 587.4 | **1.14×** | **897.9** | 1094.5 | **1626.3** | 1890.3 | **2056.0** | 2357.1 | 4.11% |
| `c=256` | **653.2** | 585.9 | **1.11×** | **1493.6** | 2066.1 | **1789.7** | 2301.5 | **2319.1** | 2672.3 | 4.06% |
| `c=384` | **652.0** | — | — | **1474.0** | — | **1778.1** | — | **2294.4** | — | 4.06% |
| `flash_crowd_http` (715 reqs) | 539.1 | 542.4 | **SLO 90.2% vs 75.2%** | **868.3** | 924.0 | **1492.0** | 2191.6 | **2721.3** | 3119.9 | 4.01% |
