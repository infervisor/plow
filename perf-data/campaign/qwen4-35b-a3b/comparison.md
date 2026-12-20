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

| Cell | Conc | ISL | OSL | TTFT med Plow | TTFT med vLLM | TTFT ratio | TPOT med Plow | TPOT med vLLM | Out tok/s Plow | Out tok/s vLLM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `c1_128x128` | 1 | 128 | 128 | 36.7 ms | 23.5 ms | 1.56x | 4.67 ms | 3.85 ms | 203.1 | 249.8 |
| `c4_128x128` | 4 | 128 | 128 | 106.1 ms | 59.2 ms | 1.79x | 6.32 ms | 5.07 ms | 562.5 | 726.9 |
| `c8_128x128` | 8 | 128 | 128 | **87.0 ms** | 146.9 ms | **0.59x** | 7.75 ms | 6.04 ms | 954.0 | 1116.4 |
| `c16_128x128` | 16 | 128 | 128 | **89.0 ms** | 148.0 ms | **0.60x** | 10.52 ms | 7.63 ms | 1425.4 | 1826.2 |
| `c32_128x128` | 32 | 128 | 128 | **162.9 ms** | 165.0 ms | **0.99x** | 14.10 ms | 9.19 ms | 2090.9 | 3058.9 |
| `c1_1024x128` | 1 | 1024 | 128 | **46.6 ms** | 101.3 ms | **0.46x** | 4.87 ms | 3.86 ms | 192.3 | 216.5 |
| `c8_1024x128` | 8 | 1024 | 128 | **225.9 ms** | 236.0 ms | **0.96x** | 7.65 ms | 5.77 ms | 854.1 | 1054.5 |
| `c1_4096x128` | 1 | 4096 | 128 | 124.0 ms | 116.3 ms | 1.07x | 5.28 ms | 3.90 ms | 161.0 | 209.0 |
| `c8_pfx2048` | 8 | 2048 | 64 | **198.9 ms** | 248.2 ms | **0.80x** | 8.14 ms | 5.87 ms | 717.4 | 825.8 |
| `c8_pfx2112` | 8 | 2112 | 64 | **114.5 ms** | 249.3 ms | **0.46x** | 8.13 ms | 5.87 ms | 814.2 | 823.8 |

Wins (bold): Plow beats `vLLM 0.36.0rc1` on **7/10 TTFT cells** — up to **2.17x faster** on
`c1_1024x128` (`46.6 ms` vs `101.3 ms`), **2.18x faster** on `c8_pfx2112` (`114.5 ms` vs `249.3 ms`),
**1.69x faster** on `c8_128x128`, and **1.66x faster** on `c16_128x128`.

### FP8 Roofline & Kernel Progression (v1 -> v9)

- **Native CUDA 13.4 `cuBLASLt` grouped `BLK128x128_32F x VEC128_32F` FP8 MoE prefill** (replacing
  BF16 dequant scratch; clamping heuristic `avg_m <= 32` to avoid CUDA 13.4's 256-wide N-tile scale
  aliasing bug): MoE prefill `62.09 ms -> 26.73 ms` (`2.32x` faster, `-35.36 ms` on `c1_4096`).
- **16-thread parallel host FP8 PLE gather**: cuts host PLE latency on 4K prefill.
- **Standalone 2-stage `cp.async.ca` Tensor-Core QSA sparse prefill (`plow_qwen4_qsa_prefill_tc8`)**:
  `1.916 ms/layer -> 1.213 ms/layer` (`-7.03 ms` across 10L; `.cg` L1-bypass regressed back to `1.913 ms/L`).
- **Standalone 2D-tiled Tensor-Core QSA indexer (`plow_qwen4_qsa_idx_scores_pf`)**: 0 spills, 64 regs;
  cuts `c8_pfx2112` TTFT `190.4 ms -> 114.5 ms` and `c1_4096` TTFT `136.7 ms -> 124.0 ms` (total
  `c1_4096` reduction `199.3 ms -> 124.0 ms`, `-75.3 ms`).
- **4-way pre-issued FP8-BLK MoE decode (`n_slices = 64`)**: beats `cuBLASLt` FP8 WGMMA at every
  batch size on H100 (`B=1: 25.9 vs 32.9 us`, `B=4: 49.7 vs 61.5 us`, `B=8: 77.3 vs 91.5 us`,
  `B=16: 121.5 vs 142.7 us`, `B=32: 188.7 vs 211.6 us`; `dec_down` at `B=32` reaches **87.6% of H100
  HBM3 peak**).
- **Selective skinny BF16 GEMM (`M<=8, N<=512` + `M<=4, N<=4096`) & 1-wave `DownSiluInj` + `UpMix`**:
  cuts `c4_128` TPOT `8.31 ms -> 6.32 ms`, `c8_128` TPOT `9.01 ms -> 7.75 ms`, `c16_128` TPOT
  `11.59 ms -> 10.52 ms`.

### FP8 FP32-Reference Accuracy Gate (`scripts/llm/fp32_ref_gate.py`, 46 cases, 1163 positions)

| Conc | `kl_mean` Plow / vLLM | `kl_trim_mean` Plow / vLLM | `kl_p95` Plow / vLLM | `kl_over` (>0.1) Plow / vLLM | `top1_decisive` Plow / vLLM | `cont_decisive` Plow / vLLM | `needle_acc` Plow / vLLM |
|---|---:|---:|---:|---:|---:|---:|---:|
| c1 | **0.04222** / 0.04738 | **0.03070** / 0.03417 | **0.1742** / 0.1987 | **109** / 129 | **0.9854** / 0.9854 | 0.9348 / 0.9565 | 0.8889 / 0.9444 |
| c8 | **0.04389** / 0.05010 | **0.03229** / 0.03613 | **0.1994** / 0.2066 | **116** / 126 | **0.9888** / 0.9832 | **0.9348** / 0.9130 | **0.9444** / 0.8889 |
| c32 | **0.04405** / 0.05545 | **0.03253** / 0.04005 | **0.1846** / 0.2442 | **109** / 122 | **0.9888** / 0.9843 | **0.9348** / 0.9130 | **0.8889** / 0.8889 |

Plow achieves **11–21% lower KL divergence** and higher or tied `top1_decisive` vs `vLLM 0.36.0rc1`
at all three concurrencies (`c8` passes with zero slack). Both Plow and vLLM average `16.33/18` on
the needle suite because the two boundary cases (`needle-code-4096-0.9`, `needle-code-15872-0.5`)
sit on Qwen4's prompt-injection refusal margin.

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
