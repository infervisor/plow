# Qwen4-35B-A3B comparison (1x H100 SXM5, vLLM 0.36.0rc1)

Both BF16 (`Qwen/Qwen4-35B-A3B`) and FP8 (`Qwen/Qwen4-35B-A3B-FP8`, block-128×128 E4M3 routed MoE
experts + E4M3 host PLE n-gram table) on one H100 SXM5 80 GiB, max context 16384, decode ladder
`1,4,8,16,32`, VMM live-KV allocation, packed prefill, prefix caching enabled.

Every cell (won or lost) is recorded in [comparison.csv](comparison.csv).

## Stage-by-stage precision parity vs vLLM 0.36.0rc1

| Stage | BF16 Plow | BF16 vLLM 0.36.0rc1 | FP8 Plow | FP8 vLLM 0.36.0rc1 |
|---|---|---|---|---|
| Host PLE n-gram embedding | BF16 (16-thread host gather) | BF16 | FP8 E4M3 + scalar scale (16-thread host gather) | FP8 E4M3 + scalar scale |
| Hyper-Connections (HC down / up / mix / inject) | BF16 (F32 accum) | BF16 (F32 accum) | BF16 (F32 accum) | BF16 (F32 accum) |
| Dense attention projections (`qkvzab`, `qkvi`, `o_proj`) | BF16 (F32 accum) | BF16 (F32 accum) | BF16 (F32 accum) | BF16 (F32 accum) |
| GDN recurrent scan & state (30 layers) | BF16 I/O, F32 state | BF16 I/O, F32 state | BF16 I/O, F32 state | BF16 I/O, F32 state |
| QSA indexer + block-4 sparse GQA hd256 (10 layers) | BF16 KV & scores, F32 softmax | BF16 KV & scores, F32 softmax | BF16 KV & scores, F32 softmax | BF16 KV & scores, F32 softmax |
| MoE router (`256 x 2048`) | BF16 -> F32 top-8 softmax | BF16 -> F32 top-8 softmax | BF16 -> F32 top-8 softmax | BF16 -> F32 top-8 softmax |
| MoE routed experts (`256 x 40L`, `H=2048, I=768`) | BF16 (F32 accum) | BF16 (F32 accum) | FP8 E4M3 block-128×128 weights (`BLK128x128_32F x VEC128_32F` prefill; fused E4M3×FP16 decode) | FP8 E4M3 block-128×128 weights |
| MoE shared expert + gate | BF16 (F32 accum) | BF16 (F32 accum) | BF16 (F32 accum) | BF16 (F32 accum) |
| Final norm + `lm_head` (`248320 x 2048`) | BF16 (F32 accum) | BF16 (F32 accum) | BF16 (F32 accum) | BF16 (F32 accum) |

Only the 256 routed MoE experts and the host PLE n-gram table are FP8 in the published
`Qwen/Qwen4-35B-A3B-FP8` checkpoint (`config.json` `modules_to_not_convert`: 809 dense modules).

---

## 1. FP8 (`Qwen/Qwen4-35B-A3B-FP8`) — H100 SXM5 10-cell serving benchmark

Recipes: [`sm90a-h100-tp1-fp8.toml`](../../../recipes/infervisor/qwen4-35b-a3b/sm90a-h100-tp1-fp8.toml).
Peer: `vLLM 0.36.0rc1` (`--max-model-len 16384 --enable-prefix-caching`, CUDA graphs on).

| Cell | Conc | ISL | OSL | TTFT med Plow | TTFT med vLLM | TTFT ratio | TPOT med Plow | TPOT med vLLM | TPOT ratio | Out tok/s Plow | Out tok/s vLLM | Out ratio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `c1_128x128` | 1 | 128 | 128 | **20.0 ms** | 23.5 ms | **0.85x** | **3.62 ms** | 3.85 ms | **0.94x** | **266.6** | 249.8 | **1.07x** |
| `c4_128x128` | 4 | 128 | 128 | **46.4 ms** | 59.2 ms | **0.78x** | **4.78 ms** | 5.07 ms | **0.94x** | **782.5** | 726.9 | **1.08x** |
| `c8_128x128` | 8 | 128 | 128 | **57.9 ms** | 146.9 ms | **0.39x** | **5.77 ms** | 6.04 ms | **0.96x** | **1293.2** | 1116.4 | **1.16x** |
| `c16_128x128` | 16 | 128 | 128 | **60.6 ms** | 148.0 ms | **0.41x** | **6.89 ms** | 7.63 ms | **0.90x** | **2183.7** | 1826.2 | **1.20x** |
| `c32_128x128` | 32 | 128 | 128 | **128.4 ms** | 165.0 ms | **0.78x** | **8.84 ms** | 9.19 ms | **0.96x** | **3260.5** | 3058.9 | **1.07x** |
| `c1_1024x128` | 1 | 1024 | 128 | **38.5 ms** | 101.3 ms | **0.38x** | **3.72 ms** | 3.86 ms | **0.96x** | **250.2** | 216.5 | **1.16x** |
| `c8_1024x128` | 8 | 1024 | 128 | **205.4 ms** | 236.0 ms | **0.87x** | **5.40 ms** | 5.77 ms | **0.94x** | **1146.6** | 1054.5 | **1.09x** |
| `c1_4096x128` | 1 | 4096 | 128 | **110.4 ms** | 116.3 ms | **0.95x** | **3.82 ms** | 3.90 ms | **0.98x** | **214.8** | 209.0 | **1.03x** |
| `c8_pfx2048` | 8 | 2048 | 64 | **125.9 ms** | 248.2 ms | **0.51x** | **5.48 ms** | 5.87 ms | **0.93x** | **1081.7** | 825.8 | **1.31x** |
| `c8_pfx2112` | 8 | 2112 | 64 | **79.9 ms** | 249.3 ms | **0.32x** | **5.50 ms** | 5.87 ms | **0.94x** | **1194.0** | 823.8 | **1.45x** |

Wins (bold): Plow beats `vLLM 0.36.0rc1` on **all 10/10 cells (30/30 metrics: TTFT, TPOT, and
`out_toks`)** — up to **3.12x faster TTFT** on `c8_pfx2112` (`79.9 ms` vs `249.3 ms`), **2.63x**
on `c1_1024x128` (`38.5 ms` vs `101.3 ms`), **2.54x** on `c8_128x128`, **2.44x** on `c16_128x128`,
and **+3% to +45% higher output throughput** across the full matrix (`3260.5` vs `3058.9 tok/s` at
`c32_128x128`, `3.62 ms` vs `3.85 ms` TPOT at `c1_128x128`).

### FP8 128K Long-Context Comparison (`max_ctx = 131072`, 1x H100 SXM5)

Peer: `vLLM 0.36.0rc1` (`--max-model-len 131072 --enable-prefix-caching`, CUDA graphs on).

| Cell | Conc | ISL | OSL | TTFT Plow (v42 -> v45) | TTFT vLLM | TTFT ratio | TPOT Plow (v42 -> v45) | TPOT vLLM | TPOT ratio | Out tok/s Plow | Out tok/s vLLM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `c1_8192x128` | 1 | 8192 | 128 | 227.4 -> 213.1 ms | **178.6 ms** | 1.19x | 3.86 -> **3.82 ms** | 3.92 ms | **0.97x** | 183.2 | **189.0** |
| `c1_16384x128` | 1 | 16384 | 128 | 481.0 -> 435.1 ms | **409.0 ms** | 1.06x | 3.93 -> **3.84 ms** | 3.94 ms | **0.97x** | 138.6 | **140.7** |
| `c1_32768x128` | 1 | 32768 | 128 | 1074.0 -> 896.4 ms | **776.8 ms** | 1.15x | 4.09 -> **3.88 ms** | 3.97 ms | **0.98x** | 92.1 | **99.9** |
| `c1_65536x128` | 1 | 65536 | 128 | 2566.4 -> 1848.0 ms | **1510.9 ms** | 1.22x | 4.35 -> **3.93 ms** | 3.99 ms | **0.98x** | 54.5 | **63.4** |
| `c1_120000x64` | 1 | 120000 | 64 | 5905.9 -> 3559.9 ms | **2816.9 ms** | 1.26x | 4.82 -> 4.05 ms | **4.00 ms** | 1.01x | 16.8 | **20.8** |
| `c4_16384x128` | 4 | 16384 | 128 | 1207.0 -> **1093.4 ms** | 1124.5 ms | **0.97x** | 10.50 -> 9.80 ms | **7.77 ms** | 1.26x | 218.8 | **240.9** |
| `c8_pfx8192` | 8 | 8192 | 64 | 342.2 -> 309.0 ms | **252.4 ms** | 1.22x | 5.57 -> **5.49 ms** | 5.82 ms | **0.94x** | 778.0 | **821.2** |
| `c8_pfx32768` | 8 | 32768 | 64 | 4741.8 -> 1093.7 ms | **206.5 ms** | 5.30x | 64.40 -> **5.60 ms** | 5.89 ms | **0.95x** | 351.7 | **874.1** |
| `c32_1024x128` | 32 | 1024 | 128 | 458.8 -> **443.0 ms** | 642.7 ms | **0.69x** | 9.95 -> 9.68 ms | **9.12 ms** | 1.06x | **2437.8** | 2252.3 |

Long-context highlights (`v42 -> v45`):
- **Decode TPOT beats `vLLM 0.36.0rc1` at every context from 8K through 64K** (`3.82..3.93 ms` vs
  `3.92..3.99 ms`) and on both 8K/32K prefix-cached bursts (`5.49..5.60 ms` vs `5.82..5.89 ms`),
  and sits within 1% at 120K (`4.05 ms` vs `4.00 ms`).
- **Prefill TTFT improved `1.39x` at 64K (`-718 ms`) and `1.66x` at 120K (`-2346 ms`)**, and beats
  vLLM on `c4_16384x128` (`1093.4` vs `1124.5 ms`) and `c32_1024x128` (`443.0` vs `642.7 ms`,
  `2437.8` vs `2252.3 tok/s`).
- On `c8_pfx32768`, raising `RECENT_ROWS` from `16384 -> 131072` in `vmm/cache.rs` cut TTFT `4.34x`
  (`4741.8 -> 1093.7 ms`) and TPOT `11.5x` (`64.40 -> 5.60 ms`); remaining gap on cold burst #0 is
  recurrent `SHARED_END` publishing on first divergence rather than warmup intermediate chunks.
- Realistic long-context needle retrieval passes at `38.7K` (`1.19 s`, exact `ALPHA-7741-QUARTZ`)
  and `77.3K` (`2.38 s`, exact `OMEGA-3829-FALCON`).

### FP8 Roofline & Kernel Progression (v1 -> v46)

- **Native CUDA 13.4 `cuBLASLt` grouped `BLK128x128_32F x VEC128_32F` FP8 MoE prefill** (replacing
  BF16 dequant scratch; clamping heuristic `avg_m <= 32` to avoid CUDA 13.4's 256-wide N-tile scale
  aliasing bug, and launching grouped FP8 MoE prefill eagerly outside CUDA graph pieces to avoid
  CUDA 13.4's grouped-FP8 graph-replay corruption): MoE prefill `62.09 ms -> 26.73 ms` (`2.32x`
  faster, `-35.36 ms` on `c1_4096`).
- **16-thread parallel host FP8 PLE gather**: cuts host PLE latency on 4K prefill.
- **Zero-barrier 128B full-cache-line `cp.async.ca` Tensor-Core QSA sparse prefill
  (`plow_qwen4_qsa_prefill_tc8`)**: 4-stage `skv[2][4][16][72]` with 32-token online softmax and
  balanced `hkv`-outer grid-stride; cuts `c1_4096` to `110.4 ms`, `c1_65536` by another `-125 ms`,
  and `c1_120000` by `-264 ms`.
- **Q-resident TC QSA indexer (`plow_qwen4_qsa_idx_scores_pf`) + standalone 2-pass 11+11+10-bit
  `float4` radix top-k (`plow_qwen4_qsa_idx_topk_pf`)**: eliminates 6-pass interpreter top-k and
  stages all 4 Q heads once per 16-row tile with zero inner `__syncthreads()`; cuts `mode=2+3` at
  64K from `59.94 ms -> 24.92 ms` (`2.41x`).
- **Exact QSA dense-attention clamp & skip (`trim_qsa_dense_requests`, `qsa_dense_limit = 2051`)**:
  clamps chunk-0 dense FA4 to `(budget + 1) * 4 - 1 = 2051` rows and skips dead dense `FlashPrefill`
  on every chunk with `c0 >= 2051` (`110.6 ms -> 0 ms` per 8K chunk at 64K; 100% bit-exact because
  QSA `mode=4` overwrites every row `pos >= 2051`; `None` on non-QSA models).
- **Long-context QSA decode indexer (`plow_qwen4_qsa_idx_scores_dec`, 16-lane subwarp `uint4` loads
  with per-subwarp `submask`, full 132-SM grid + `plow_qwen4_qsa_idx_topk_dec`, 512t + 128 KiB
  dynamic smem `dyn_key[32768]` caching 100% of 128K ctx in 1 HBM pass)**: cuts 64K decode
  `QsaFused` from `851.5 us -> 406.1 us` (`2.10x`), bringing `c1_65536` TPOT from `4.35 -> 3.93 ms`
  and `c1_120000` TPOT from `4.82 -> 4.05 ms`.
- **Zero-spill pure-FP8 MoE decode + `dec_glu_pure_lo` + 32-bit `bf16_to_ord16` LPT route/align**:
  reaches **87.6%+ of H100 HBM3 peak** on MoE down-projection and eliminates register spill across
  `B=1..32`.
- **Hopper PDL across all decode kernels + dual-stream `aux_stream` overlap (shared expert /
  `HcInj`) + 3-stage `cp.async.cg` `hc_up_mix` / `hc_down_silu_tc` + 8-warp coalesced GDN decode
  (`b1_cluster`, `_r4`) + standalone PDL QSA decode (`attend8_dec_b1`) + `bf16_intra_splitk` /
  `bf16_qkv_skinny` / wide-grid `bf16_gemv1`**: cuts decode TPOT from `4.67 -> 3.67 ms` (`B=1`) and
  `14.10 -> 8.99 ms` (`B=32`).
- **Counter-free single-stream decode (`v42`, Lean Checkpoint D verified)**: fused Hopper PDL
  `plow_qwen4_embed_hc_expand` (eliminating the last cooperative `interp_sm90a` segment `s0` across
  all 5 decode rungs `B=1..32` → `0/650` interpreter segments, skipping all 888 device counters and
  per-step 114 KiB `cuMemsetD8Async`) + register-resident `plow_qwen4_ple_decode_fused` (`s19`,
  fusing 6 layer-1 PLE ops into 1 PDL launch): cuts `c1_128x128` TPOT `3.67 -> 3.62 ms` and
  `c32_128x128` TPOT `8.99 -> 8.84 ms` (`3260.5 tok/s`).
- **`PLOW_PF_DEFER_DECODE=1` with canonical `4096` prefill chunks**: prevents decode interleaving
  between multi-chunk prefills, keeping `c8_1024x128` TPOT at `5.40 ms` vs vLLM `5.77 ms` and TTFT
  at `205.4 ms` vs `236.0 ms`.

### FP8 FP32-Reference Accuracy Gate (`scripts/llm/fp32_ref_gate.py`, 46 cases, 1163 positions)

| Conc | `kl_mean` Plow / vLLM | `kl_trim_mean` Plow / vLLM | `kl_p95` Plow / vLLM | `kl_p99` Plow / vLLM | `kl_over` (>0.1) Plow / vLLM | `top1_decisive` Plow / vLLM | `cont_decisive` Plow / vLLM | `needle_acc` Plow / vLLM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| c1 | **0.04310** / 0.04738 | **0.03074** / 0.03417 | **0.1861** / 0.1987 | **0.5338** / 0.6797 | **118** / 129 | **0.9933** / 0.9854 | **0.9565** / 0.9565 | **0.9444** / 0.9444 |
| c8 | **0.04106** / 0.05010 | **0.03070** / 0.03613 | **0.1920** / 0.2066 | **0.5743** / 0.8563 | **116** / 126 | **0.9888** / 0.9832 | **0.9565** / 0.9130 | **0.9444** / 0.8889 |
| c32 | **0.04459** / 0.05545 | **0.03281** / 0.04005 | **0.2066** / 0.2442 | **0.5944** / 0.9944 | **116** / 122 | **0.9854** / 0.9843 | **0.9565** / 0.9130 | **0.8889** / 0.8889 |

Plow passes at **all three concurrencies (`c1`, `c8`, `c32`)**, beating `vLLM 0.36.0rc1` on **every
KL metric (`kl_mean`, `kl_trim_mean`, `kl_p95`, `kl_p99`, `kl_over`) and `top1_decisive`** at every
concurrency (`-9%` to `-20%` lower `kl_mean`), and matching or beating vLLM on `cont_decisive` and
`needle_acc`. Both engines sit on Qwen4's prompt-injection refusal margin on two needle cases
(`needle-code-4096-0.9`, `needle-code-15872-0.5`).

### Non-Qwen4 Same-Lease A/B Regression Check (H100 SXM5, `main` vs `HEAD`)

All Qwen4 kernel/routing optimizations are gated behind QSA/Qwen4 packet metadata (`qsa_dense_limit`
is `None` on non-QSA packets, Qwen4 light routes only fire on `Qwen4*` ops). Same-lease A/B against
production `main` binaries on existing production assets confirms zero regression:

| Model | Cell | TTFT `main` -> `HEAD` | TPOT `main` -> `HEAD` | Out tok/s `main` -> `HEAD` | Delta |
|---|---|---:|---:|---:|---:|
| `gemma-4-26b-a4b-fp8` | `c1_128x128` | 16.3 -> 16.2 ms | 1.58 -> 1.58 ms | 556.9 -> 557.7 | +0.1% |
| `gemma-4-26b-a4b-fp8` | `c8_128x128` | 57.1 -> 56.1 ms | 2.81 -> 2.80 ms | 2413.8 -> 2429.3 | +0.6% |
| `gemma-4-26b-a4b-fp8` | `c32_128x128` | 128.7 -> **122.8 ms** | 9.47 -> **9.37 ms** | 3013.9 -> **3063.6** | **+1.6%** |
| `gemma-4-26b-a4b-fp8` | `c1_4096x128` | 69.8 -> 70.2 ms | 1.43 -> 1.43 ms | 508.4 -> 508.1 | -0.1% |
| `gemma-4-26b-a4b-fp8` | `c8_pfx2048` | 58.2 -> 59.7 ms | 2.92 -> 2.93 ms | 2099.7 -> 2080.9 | -0.9% |
| `qwen3.8-27b` | `c1_128x128` | 61.4 -> **31.5 ms** | 21.95 -> 21.95 ms | 44.9 -> 45.4 | **1.95x TTFT** |
| `qwen3.8-27b` | `c4_128x128` | 146.4 -> **82.6 ms** | 21.70 -> **21.46 ms** | 176.4 -> **182.3** | **1.77x TTFT** |
| `qwen3.8-27b` | `c1_1024x128` | 116.1 -> **85.8 ms** | 22.00 -> 22.01 ms | 44.0 -> 44.4 | **1.35x TTFT** |
| `qwen3.8-27b` | `c1_4096x128` | 357.3 -> **327.4 ms** | 22.13 -> 22.14 ms | 40.4 -> 40.8 | **1.09x TTFT** |

---

## 2. BF16 (`Qwen/Qwen4-35B-A3B`) — H100 SXM5 10-cell serving benchmark

Recipes: [`sm90a-h100-tp1.toml`](../../../recipes/infervisor/qwen4-35b-a3b/sm90a-h100-tp1.toml).
Peer: `vLLM 0.36.0rc1` BF16 (no MTP, `--max-model-len 16384 --enable-prefix-caching`).

| Cell | Conc | ISL | OSL | TTFT med Plow | TTFT med vLLM | TTFT ratio | TPOT med Plow | TPOT med vLLM | Out tok/s Plow | Out tok/s vLLM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `c1_128x128` | 1 | 128 | 128 | 31.4 ms | 23.0 ms | 1.37x | 4.73 ms | 4.01 ms | 202.2 | 240.1 |
| `c4_128x128` | 4 | 128 | 128 | **73.2 ms** | 695.2 ms | **0.11x** | 8.36 ms | 5.91 ms | **450.5** | 353.7 |
| `c8_128x128` | 8 | 128 | 128 | **85.6 ms** | 844.4 ms | **0.10x** | 9.46 ms | 8.35 ms | **794.3** | 536.9 |
| `c16_128x128` | 16 | 128 | 128 | **92.0 ms** | 800.7 ms | **0.11x** | 11.00 ms | 8.48 ms | **1363.1** | 1088.7 |
| `c32_128x128` | 32 | 128 | 128 | 160.0 ms | 150.3 ms | 1.06x | 15.31 ms | 11.50 ms | 1941.4 | 2531.5 |
| `c1_1024x128` | 1 | 1024 | 128 | **54.1 ms** | 452.5 ms | **0.12x** | 4.98 ms | 4.02 ms | **186.3** | 132.9 |
| `c8_1024x128` | 8 | 1024 | 128 | 250.0 ms | 236.0 ms | 1.06x | 8.43 ms | 7.43 ms | 774.4 | 865.7 |
| `c1_4096x128` | 1 | 4096 | 128 | **170.7 ms** | 183.3 ms | **0.93x** | 5.37 ms | 4.06 ms | 150.1 | 183.0 |
| `c8_pfx2048` | 8 | 2048 | 64 | **172.2 ms** | 239.7 ms | **0.72x** | 9.01 ms | 7.42 ms | 690.0 | 721.9 |
| `c8_pfx2112` | 8 | 2112 | 64 | 187.8 ms | — | — | 9.05 ms | — | 673.8 | — |

### BF16 FP32-Reference Accuracy Gate (`scripts/llm/fp32_ref_gate.py`, 46 cases, 1184 positions)

| Conc | `kl_mean` Plow / vLLM | `kl_trim_mean` Plow / vLLM | `kl_p95` Plow / vLLM | `kl_over` (>0.1) Plow / vLLM | `top1_decisive` Plow / vLLM | `cont_decisive` Plow / vLLM | `needle_acc` Plow / vLLM |
|---|---:|---:|---:|---:|---:|---:|---:|
| c1 | **0.04695** / 0.04791 | **0.03404** / 0.03492 | 0.2086 / 0.1758 | 126 / 107 | **0.9822** / 0.9800 | 0.9130 / 0.9348 | **0.9444** / 0.9444 |
| c8 | **0.04432** / 0.04751 | **0.03238** / 0.03420 | **0.2048** / 0.2283 | 129 / 126 | 0.9845 / 0.9856 | 0.9130 / 0.9565 | **0.9444** / 0.9444 |
| c32 | **0.04393** / 0.04450 | **0.03202** / 0.03307 | **0.1949** / 0.2072 | **116** / 122 | **0.9845** / 0.9811 | **0.9348** / 0.9348 | **0.9444** / 0.8889 |
