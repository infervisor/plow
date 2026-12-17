# Qwen3-ASR 0.6B on NVIDIA L4 (`sm_89`, 58 SMs, 72 W TDP)

Comparison of **Plow Ada FP8 Wave 2 (`ada_fp8lt_w2`)** vs **Plow `ada_fp8lt_v4`** and **honest no-cache vLLM 0.31.0** (`--no-enable-prefix-caching --mm-processor-cache-gb 0`) on the 73-clip LibriSpeech validation set (`256` requests/level `c=1..384` + `715`-request `flash_crowd_http` bursty traffic, `0` errors across all runs).

## Calibrated Block-vs-Roofline Progression (`packet_bench` & `step_bench` on L4, 72 W TDP)

| Block / Program | v4 Base (ms) | **Wave 2 (ms)** | Speedup | Key Wave 2 Optimization |
|---|---:|---:|---:|---|
| Audio `packed.16` | 6.98 | **4.33** | **1.61×** | NHWC FP8 Conv1/2/3 (`BN=160` `cp.async`), Conv3 direct packed out (no `PackNcfwRows`) |
| Audio `packed.64` | 20.36 | **13.28** | **1.53×** | Conv stem `10.00 -> 5.08 ms` (`1.97×`), `conv_out` `764 -> 163 µs` (`4.69×`), Transformer `641 -> 358 µs/L` (`1.79×`) |
| Audio `packed.128` | 40.48 | **25.21** | **1.61×** | Per-Row FP8 LN + 1-launch fused FP16 QKV + `GroupedAttention` + quant-only `out_proj` |
| LLM Decode `B=1` (`ctx=128`) | 3.361 | **3.325** | 1.01× | `PLOW_NV_FA_FOLD=1` (`fa_decode_rg8_hd128_item` merge-fold, -28 `FlashMerge` ops) |
| LLM Decode `B=16` (`ctx=128`) | 5.090 | **4.972** | **1.02×** | `3,213 tok/s`, `100% SLOTS_AGREE` |
| LLM Decode `B=64` (`ctx=128`) | 7.578 | **7.413** | **1.02×** | `8,645 tok/s`, `100% SLOTS_AGREE` |
| LLM Decode `B=128` (`ctx=128`) | 11.515 | **11.026** | **1.04×** | `11,631 tok/s`, `100% SLOTS_AGREE` |
| LLM Decode `B=256` (`ctx=128`) | 19.990 | **18.478** | **1.08×** | `13,911 tok/s`, `100% SLOTS_AGREE` (`-1.51 ms/step` from `Opart` R/W elimination) |

### Runtime & Scheduling Updates
- **`PLOW_ASR_ENCODE_HOLD_INFLIGHT=4`** (down from `64`): unlocks packed audio encoder batches across `c=4..32` while keeping `c=1` at `0 ms` hold.
- **`PLOW_LT_FP8_FAST_ACCUM_MAX_K=2048`**: retains FP8 fast accumulation on `qkv/gate_up/o_proj/lm_head` while keeping exact FP32 accumulation on `K=3072` `down_proj` (`4.09–4.35%` WER across `c=1..384`).
- **Integrated Silero VAD `/v1/realtime` verified (`silero_vad.pkt`, `silence_ms=300`)**: `128` concurrent live WebSocket streams (`open=128..128`), `458/458` finals (`0` misses, `0` errors), `3.53%` WER, `final_ms p50=0.1 ms / p99=64.2 ms`.

## Serving Comparison (`c=1..384` + `flash_crowd_http`)

| Scenario / Conc | **Plow W2 RTFx** | Plow v4 RTFx | vLLM RTFx | **Gain vs vLLM** | **Plow W2 p50 (ms)** | vLLM p50 (ms) | **Plow W2 p90 (ms)** | vLLM p90 (ms) | **Plow W2 p99 (ms)** | vLLM p99 (ms) | Plow W2 WER |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `c=1` | **72.5** | 69.7 | 40.9 | **1.77×** | **80.3** | 141.6 | **145.4** | 254.5 | **337.7** | 574.3 | 4.35% |
| `c=4` | **180.7** | 160.2 | 130.8 | **1.38×** | **129.5** | 177.7 | **236.8** | 318.2 | **513.5** | 692.1 | 4.33% |
| `c=16` | **398.7** | 375.0 | 335.5 | **1.19×** | **225.4** | 278.9 | **415.3** | 477.6 | **949.9** | 1044.3 | 4.18% |
| `c=32` | **529.0** | 449.3 | 446.5 | **1.18×** | **327.8** | 395.1 | **596.6** | 659.8 | **1329.6** | 1465.3 | 4.23% |
| `c=64` | **668.1** | 563.7 | 543.1 | **1.23×** | **467.9** | 606.9 | **861.9** | 1027.0 | **1384.5** | 1672.7 | 4.16% |
| `c=128` | **765.9** | 667.6 | 587.4 | **1.30×** | **738.9** | 1094.5 | **1347.7** | 1890.3 | **1740.7** | 2357.1 | 4.28% |
| `c=256` | **741.2** | 653.2 | 585.9 | **1.27×** | **1252.4** | 2066.1 | **1524.8** | 2301.5 | **2043.4** | 2672.3 | 4.28% |
| `c=384` | **751.0** | 652.0 | — | — | **1224.1** | — | **1501.1** | — | **2011.1** | — | 4.28% |
| `flash_crowd_http` (715 reqs) | **543.4** | 539.1 | 542.4 | **SLO 99.2% vs 75.2%** | **630.9** | 924.0 | **1086.4** | 2191.6 | **1474.4** | 3119.9 | 4.09% |
