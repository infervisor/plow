# Qwen3-ASR 1.7B on NVIDIA L4 (`sm_89`, 58 SMs, 72 W TDP)

Comparison of **Plow Ada FP8 (`ada_fp8lt_v4`)** vs **honest no-cache vLLM 0.31.0** (`--no-enable-prefix-caching --mm-processor-cache-gb 0`) on the 73-clip LibriSpeech validation set (`256` requests/level + `715`-request `flash_crowd_http` bursty traffic, `0` errors across all runs).

## Key Kernel & Runtime Optimizations
- Shared Ada FP8 stack with Qwen3-ASR 0.6B: `sp_cs_conv_fp8_ada` (`BM=128/BN=128` 1-pass FP8 TC Conv2d), W8A8 FP8 cuBLASLt decoder + FP8 cuBLASLt `lm_head`, FP8 KV cache + `fa_decode_rg8_hd128_item`, packed varlen FP8 prefill, and parked-slot `kvlen=1` masking.
- Verified `step_bench` (`ctx=128`, `100% SLOTS_AGREE`): `B=1: 7.67 ms (130.3 tok/s)`, `B=64: 13.96 ms (4,583 tok/s)`, `B=256: 28.29 ms (9,044 tok/s)`.

## Serving Comparison (`c=1..384` + `flash_crowd_http`)

| Scenario / Conc | Plow RTFx | vLLM RTFx | Gain | Plow p50 (ms) | vLLM p50 (ms) | Plow p90 (ms) | vLLM p90 (ms) | Plow p99 (ms) | vLLM p99 (ms) | Plow WER |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `c=1` | **31.9** | 17.3 | **1.84×** | **182.7** | 334.2 | **337.6** | 616.0 | **773.5** | 1380.4 | 4.40% |
| `c=4` | **74.3** | 58.8 | **1.26×** | **317.9** | 386.5 | **540.5** | 718.1 | **1220.4** | 1577.1 | 4.33% |
| `c=16` | **179.9** | 171.7 | **1.05×** | **506.0** | 540.3 | 932.6 | 927.1 | 2201.2 | 2079.1 | 4.53% |
| `c=32` | 236.0 | 237.0 | 1.00× | 737.5 | 715.8 | 1356.6 | 1266.7 | 3021.6 | 2726.3 | 4.55% |
| `c=64` | **309.1** | 296.7 | **1.04×** | **1065.7** | 1069.7 | 1900.5 | 1854.7 | 3040.1 | 2923.5 | 4.60% |
| `c=128` | **371.3** | 332.1 | **1.12×** | **1580.7** | 1813.3 | **2972.6** | 3222.6 | **3552.8** | 3975.2 | 4.53% |
| `c=256` | **383.5** | 353.4 | **1.09×** | **2580.4** | 3242.7 | **3017.5** | 3674.9 | **4099.7** | 4503.6 | 4.60% |
| `c=384` | **383.8** | — | — | **2602.2** | — | **3030.0** | — | **4147.1** | — | 4.38% |
| `flash_crowd_http` (715 reqs) | 404.7 | 406.6 | **SLO 14.1% vs 9.1%** | 3629.2 | 3472.2 | 5921.8 | 5779.8 | **8279.2** | 8296.9 | 4.31% |
