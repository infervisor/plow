# Qwen3-ASR 1.7B on NVIDIA L4 (`sm_89`, 58 SMs, 72 W TDP)

Comparison of **Plow Ada FP8 Wave 2 (`ada_fp8lt_w2`)** vs **Plow `ada_fp8lt_v4`** and **honest no-cache vLLM 0.31.0** (`--no-enable-prefix-caching --mm-processor-cache-gb 0`) on the 73-clip LibriSpeech validation set (`256` requests/level `c=1..384` + `715`-request `flash_crowd_http` bursty traffic, `0` errors across all runs).

## Calibrated Block-vs-Roofline Progression (`packet_bench` & `step_bench` on L4, 72 W TDP)

| Block / Program | v4 Base (ms) | **Wave 2 (ms)** | Speedup | Key Wave 2 Optimization |
|---|---:|---:|---:|---|
| Audio `packed.16` | 11.15 | **7.44** | **1.50×** | NHWC FP8 Conv1/2/3 (`BN=160` `cp.async`), Conv3 direct packed out (no `PackNcfwRows`) |
| Audio `packed.64` | 27.42 | **17.52** | **1.57×** | Conv stem `10.00 -> 5.10 ms`, Per-Row FP8 `conv_out`/LN/QKV/O_proj + fused FP16 QKV GA |
| Audio `packed.128` | 53.20 | **35.22** | **1.51×** | Sustained 72 W TDP ceiling across 24L audio encoder (`width=1024`) |
| LLM Decode `B=1` (`ctx=128`) | 7.670 | **7.621** | 1.01× | `PLOW_NV_FA_FOLD=1` (`fa_decode_rg8_hd128_item` merge-fold, -28 `FlashMerge` ops) |
| LLM Decode `B=64` (`ctx=128`) | 13.960 | **13.619** | **1.03×** | `4,700 tok/s`, `100% SLOTS_AGREE` |
| LLM Decode `B=128` (`ctx=128`) | — | **17.800** | — | `7,183 tok/s`, `100% SLOTS_AGREE` |
| LLM Decode `B=256` (`ctx=128`) | 28.290 | **26.614** | **1.06×** | `9,609 tok/s`, `100% SLOTS_AGREE` (`-1.68 ms/step` from `Opart` R/W elimination) |

### Runtime & Scheduling Updates
- **`PLOW_ASR_ENCODE_HOLD_INFLIGHT=4`** (down from `64`): unlocks packed audio encoder batches across `c=4..32` while keeping `c=1` at `0 ms` hold.
- **Improved WER (`3.96–4.31%` vs v4 `4.31–4.60%`)** from FP16 QKV (`10-bit` mantissa) + NHWC FP8 Conv stem + Per-Row FP8 attention/projection lowering.

## Serving Comparison (`c=1..384` + `flash_crowd_http`)

| Scenario / Conc | **Plow W2 RTFx** | Plow v4 RTFx | vLLM RTFx | **Gain vs vLLM** | **Plow W2 p50 (ms)** | vLLM p50 (ms) | **Plow W2 p90 (ms)** | vLLM p90 (ms) | **Plow W2 p99 (ms)** | vLLM p99 (ms) | Plow W2 WER |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `c=1` | **32.7** | 31.9 | 17.3 | **1.89×** | **178.1** | 334.2 | **330.2** | 616.0 | **778.2** | 1380.4 | 4.06% |
| `c=4` | **84.4** | 74.3 | 58.8 | **1.44×** | **277.3** | 386.5 | **493.0** | 718.1 | **1119.3** | 1577.1 | 3.99% |
| `c=16` | **201.2** | 179.9 | 171.7 | **1.17×** | **442.8** | 540.3 | **813.6** | 927.1 | **1932.0** | 2079.1 | 4.08% |
| `c=32` | **268.3** | 236.0 | 237.0 | **1.13×** | **640.9** | 715.8 | **1186.3** | 1266.7 | **2590.4** | 2726.3 | 3.96% |
| `c=64` | **350.3** | 309.1 | 296.7 | **1.18×** | **893.3** | 1069.7 | **1638.8** | 1854.7 | **2570.1** | 2923.5 | 4.01% |
| `c=128` | **424.2** | 371.3 | 332.1 | **1.28×** | **1353.2** | 1813.3 | **2530.9** | 3222.6 | **3066.6** | 3975.2 | 4.03% |
| `c=256` | **421.1** | 383.5 | 353.4 | **1.19×** | **2266.5** | 3242.7 | **2676.3** | 3674.9 | **3773.9** | 4503.6 | 4.31% |
| `c=384` | **421.8** | 383.8 | — | — | **2278.4** | — | **2690.1** | — | **3783.0** | — | 4.13% |
| `flash_crowd_http` (715 reqs) | **454.3** | 404.7 | 406.6 | **1.12× (SLO 28.3% vs 9.1%)** | **2379.0** | 3472.2 | **4660.7** | 5779.8 | **7048.3** | 8296.9 | 4.04% |
