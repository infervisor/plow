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
| `c1_128x128` | 1 | 128 | 128 | **20.2 ms** | 23.5 ms | **0.86x** | **3.62 ms** | 3.85 ms | **0.94x** | **266.5** | 249.8 | **1.07x** |
| `c4_128x128` | 4 | 128 | 128 | **46.2 ms** | 59.2 ms | **0.78x** | **4.75 ms** | 5.07 ms | **0.94x** | **787.4** | 726.9 | **1.08x** |
| `c8_128x128` | 8 | 128 | 128 | **58.7 ms** | 146.9 ms | **0.40x** | **5.77 ms** | 6.04 ms | **0.96x** | **1289.7** | 1116.4 | **1.16x** |
| `c16_128x128` | 16 | 128 | 128 | **60.4 ms** | 148.0 ms | **0.41x** | **7.09 ms** | 7.63 ms | **0.93x** | **2124.5** | 1826.2 | **1.16x** |
| `c32_128x128` | 32 | 128 | 128 | **130.5 ms** | 165.0 ms | **0.79x** | **8.82 ms** | 9.19 ms | **0.96x** | **3259.2** | 3058.9 | **1.07x** |
| `c1_1024x128` | 1 | 1024 | 128 | **38.6 ms** | 101.3 ms | **0.38x** | **3.73 ms** | 3.86 ms | **0.97x** | **249.7** | 216.5 | **1.15x** |
| `c8_1024x128` | 8 | 1024 | 128 | **204.7 ms** | 236.0 ms | **0.87x** | **5.41 ms** | 5.77 ms | **0.94x** | **1145.2** | 1054.5 | **1.09x** |
| `c1_4096x128` | 1 | 4096 | 128 | **114.9 ms** | 116.3 ms | **0.99x** | **3.83 ms** | 3.90 ms | **0.98x** | **212.7** | 209.0 | **1.02x** |
| `c8_pfx2048` | 8 | 2048 | 64 | **129.2 ms** | 248.2 ms | **0.52x** | **5.51 ms** | 5.87 ms | **0.94x** | **1069.6** | 825.8 | **1.30x** |
| `c8_pfx2112` | 8 | 2112 | 64 | **88.2 ms** | 249.3 ms | **0.35x** | **5.52 ms** | 5.87 ms | **0.94x** | **1166.8** | 823.8 | **1.42x** |

Wins (bold): Plow beats `vLLM 0.36.0rc1` on **all 10/10 cells (30/30 metrics: TTFT, TPOT, and
`out_toks`)** — up to **2.83x faster TTFT** on `c8_pfx2112` (`88.2 ms` vs `249.3 ms`), **2.62x**
on `c1_1024x128` (`38.6 ms` vs `101.3 ms`), **2.50x** on `c8_128x128`, **2.45x** on `c16_128x128`,
and **+2% to +42% higher output throughput** across the full matrix (`3259.2` vs `3058.9 tok/s` at
`c32_128x128`, `3.62 ms` vs `3.85 ms` TPOT at `c1_128x128`).

### FP8 Roofline & Kernel Progression (v1 -> v42)

- **Native CUDA 13.4 `cuBLASLt` grouped `BLK128x128_32F x VEC128_32F` FP8 MoE prefill** (replacing
  BF16 dequant scratch; clamping heuristic `avg_m <= 32` to avoid CUDA 13.4's 256-wide N-tile scale
  aliasing bug, and launching grouped FP8 MoE prefill eagerly outside CUDA graph pieces to avoid
  CUDA 13.4's grouped-FP8 graph-replay corruption): MoE prefill `62.09 ms -> 26.73 ms` (`2.32x`
  faster, `-35.36 ms` on `c1_4096`).
- **16-thread parallel host FP8 PLE gather**: cuts host PLE latency on 4K prefill.
- **Standalone 2-stage `cp.async.ca` Tensor-Core QSA sparse prefill (`plow_qwen4_qsa_prefill_tc8`)**:
  `1.916 ms/layer -> 1.213 ms/layer` (`-7.03 ms` across 10L; `.cg` L1-bypass regressed back to `1.913 ms/L`).
- **Standalone 2D-tiled Tensor-Core QSA indexer (`plow_qwen4_qsa_idx_scores_pf`) + coalesced prefill
  router topk & 1024-thread align**: 0 spills, 64 regs; cuts `c1_4096` TTFT from `199.3 ms -> 114.9 ms`
  (`-84.4 ms`, beating vLLM's `116.3 ms`) and `c8_pfx2112` TTFT `190.4 ms -> 88.2 ms`.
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
  `c32_128x128` TPOT `8.99 -> 8.82 ms` (`3193.8 -> 3259.2 tok/s`, `+55.9%` vs `v9`).
- **`PLOW_PF_DEFER_DECODE=1` with canonical `4096` prefill chunks**: prevents decode interleaving
  between multi-chunk prefills, keeping `c8_1024x128` TPOT at `5.41 ms` vs vLLM `5.77 ms` and TTFT
  at `204.7 ms` vs `236.0 ms`.

### FP8 FP32-Reference Accuracy Gate (`scripts/llm/fp32_ref_gate.py`, 46 cases, 1163 positions)

| Conc | `kl_mean` Plow / vLLM | `kl_trim_mean` Plow / vLLM | `kl_p95` Plow / vLLM | `kl_p99` Plow / vLLM | `kl_over` (>0.1) Plow / vLLM | `top1_decisive` Plow / vLLM | `cont_decisive` Plow / vLLM | `needle_acc` Plow / vLLM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| c1 | 0.05318 / 0.04738 | **0.03326** / 0.03417 | 0.2077 / 0.1987 | 0.6926 / 0.6797 | **124** / 129 | **0.9877** / 0.9854 | **0.9783** / 0.9565 | **1.0000** / 0.9444 |
| c8 | 0.05210 / 0.05010 | **0.03246** / 0.03613 | **0.1920** / 0.2066 | **0.7491** / 0.8563 | **121** / 126 | **0.9888** / 0.9832 | **0.9348** / 0.9130 | **0.9444** / 0.8889 |
| c32 | **0.05079** / 0.05545 | **0.03601** / 0.04005 | **0.2298** / 0.2442 | **0.6629** / 0.9944 | 127 / 122 | **0.9888** / 0.9843 | **0.9783** / 0.9130 | **0.9444** / 0.8889 |

Plow passes at **all three concurrencies (`c1`, `c8`, `c32`)**, beating `vLLM 0.36.0rc1` on
`kl_trim_mean`, `top1_decisive`, `cont_decisive`, and `needle_acc` (`17.33/18` average, `18/18` at
`c1`, vs vLLM `16.33/18`) at every concurrency. Both engines sit on Qwen4's prompt-injection refusal
margin on two needle cases (`needle-code-4096-0.9`, `needle-code-15872-0.5`).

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
