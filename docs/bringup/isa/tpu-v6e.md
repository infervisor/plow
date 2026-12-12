# Google TPU v6e (Trillium)

| item | value |
|---|---|
| target | closed-compiler accelerator. The executable unit is a program compiled by the vendor library from StableHLO and loaded through the PJRT C API; plow authors no device instructions |
| `IsaLevel` (`crates/hwspec/src/isa.rs`) | `TpuV6e` (`arch_flag` `tpu_v6e`) |
| `GpuSpec` | `TPU_V6E` in `crates/hwspec/src/google/tpu.rs`; `Arch::TpuV6e`, `compute_cap (6,0)`; lookup keys `tpu-v6e`, `v6e` |
| `plowrt` feature | `tpu` (`crates/plowrt/src/device/pjrt.rs`, `crates/plowrt/src/exec/tpu.rs`) |
| design | [docs/arch/32-tpu-backend.md](../../arch/32-tpu-backend.md) |
| status | `plowc tpu-emit` / `tpu-build`, PJRT device layer, `TpuEngine` and `plowrt serve` run on hardware; no production recipe ships yet |

Unless stated otherwise, measurements below used one v6e chip (`ct6e-standard-1t`), vendor library 0.0.48 (PJRT API 0.115), and a bare PJRT host. The Pallas attention sweep specifies its JAX toolchain separately.

## 1. Execution model

| resource | value | source |
|---|---|---|
| executors | one chip = one executor; a process owns the chip exclusively | a second client fails "already in use" |
| memory | 32 GiB HBM per chip; 31.24 GiB usable as reported by the device | [vendor documented: Cloud TPU v6e]; device memory stats |
| bandwidth | 1,638 GB/s peak. `GpuSpec` uses this fallback because `bandwidth_measured` is unset. The speech campaign supplies its own 854.54 GB/s calibration | [Cloud TPU v6e](https://docs.cloud.google.com/tpu/docs/v6e), [campaign calibration](../../../perf-data/campaign/tpu-v6e-asr-packing/comparison.md) |
| host access | HBM is not host-addressable. Every transfer is an explicit upload or readback | PJRT API |
| compile | StableHLO text compiles through the C API in 0.5–50 s by program size; a serialized executable reloads in a fresh process in 3 ms | — |

### Hardware visible to a kernel author

Plow emits StableHLO, optionally with a Pallas/Mosaic custom call. The vendor compiler assigns physical layouts, schedules instructions and serializes the executable. The public programming interface exposes operations, memory spaces and dependencies. Machine instruction encodings, issue latencies and a supported native disassembler are outside that interface. In particular, the warp, register and SM fields in Plow’s shared GPU schema are placeholders on this target. [Backend contract](../../arch/32-tpu-backend.md) · [Plow hardware descriptor](../../../crates/hwspec/src/google/tpu.rs)

| Resource on one v6e chip | Consequence for kernel design |
|---|---|
| One TensorCore with two 256 × 256 matrix units (MXUs). Peak 918 BF16 TFLOP/s and 1,836 INT8 TOP/s. | For a projection, count the useful rows sharing each weight tile. A single decode row can stream the weights efficiently while using little peak arithmetic. Compare elapsed time and bytes per row before padding a dimension to 256. [Google chip specification](https://docs.cloud.google.com/tpu/docs/v6e) |
| Vector unit with 128 lanes × 8 sublanes, two cross-lane units, and a scalar unit. A typical FP32 vector register covers an 8 × 128 array. | Softmax, masks and rescaling use vector operations. The trailing array dimensions determine the vector layout. A transpose, reduction across lanes or broadcast can materially affect a fused kernel. Scalar loop bounds and addresses can reside in scalar memory. [Google chip specification](https://docs.cloud.google.com/tpu/docs/v6e) · [Pallas TPU layouts](https://docs.jax.dev/en/latest/pallas/tpu/details.html) |
| 128 MiB vector memory (VMEM) and 1 MiB scalar memory (SMEM) per TensorCore. HBM holds the resident tensors. | Budget VMEM for input and output tiles, accumulators, scratch and in-flight buffers. Use scalar prefetch for page or expert indices when those indices can select which HBM blocks to fetch. A mask applied after loading saves no input transfer by itself. [JAX hardware reference](https://docs.jax.dev/en/latest/pallas/tpu/hardware.html) · [Scalar prefetch](https://docs.jax.dev/en/latest/pallas/tpu/sparse.html) |
| Two SparseCores, each with 16 subcores and 256 KiB VMEM. | SparseCore has a separate programming model for irregular data movement. The dense ASR kernels described below run on TensorCore. [JAX hardware reference](https://docs.jax.dev/en/latest/pallas/tpu/hardware.html) |
| PCIe Gen5 host link. Four ICI ports provide 800 GB/s aggregate bidirectional inter-chip bandwidth on a 2D torus. | Host scalar readbacks pay a synchronization cost. Keep dependent steps on device when the host can defer reading the result. The ICI figure applies to chip-to-chip communication and has no place in a single-chip HBM floor. [Google chip specification](https://docs.cloud.google.com/tpu/docs/v6e) |

### Reading a TPU kernel and its profile

1. **Map buffers and grid axes.** A TPU Pallas grid generally visits blocks in lexicographic order on a single TensorCore. Consecutive visits to the same input tile can reuse it. For tiled matmul, making the reduction index innermost keeps partial sums on one output tile. Common block shapes use trailing multiples of 8 and 128, with exceptions for full array dimensions. Check the actual operand layout and dtype. [Pallas TPU kernel details](https://docs.jax.dev/en/latest/pallas/tpu/details.html)
2. **Account for data movement.** Write down the useful KV length, allocated extent, pages fetched per work unit and bytes padded per head. Software pipelining can overlap DMA of the next tile with current compute. Larger tiles amortize transfer overhead and can also fetch more masked data. Sweep tile size at short, full and mixed lengths. [TPU pipelining](https://docs.jax.dev/en/latest/pallas/tpu/pipelining.html)
3. **Inspect the compiled program.** Start with the emitted `.mlir` for shapes, dot axes, custom calls and state aliases. With a TPU profile, inspect optimized HLO for copies, transposes and fusion boundaries. Use the timeline for host waits and the memory viewer for compiler-planned peak live buffers. A StableHLO transpose alone cannot establish that a device copy occurred. [XProf Graph Viewer](https://openxla.org/xprof/graph_viewer) · [Memory Viewer](https://openxla.org/xprof/memory_viewer)
4. **Measure the enclosing block.** Use the matched checkpoint, precision, populated state and live-length distribution. The floor in seconds is the larger of FLOPs / sustained FLOPs per second and bytes / sustained bytes per second. State which bytes the model counts. The ASR calibration used 459.45 BF16 TFLOP/s and 854.54 GB/s, a crossover near 538 FLOPs/byte. Keep per-launch host waits and dependent-chain timings separate. [ASR measurements](../../../perf-data/campaign/tpu-v6e-asr-packing/comparison.md) · [Paired block harness](../agent-tools.md)

### Grouped query heads in short, dense attention

For a query shaped `[batch, rows, kv_heads, groups, head_dim]`, transpose it to
`[batch, kv_heads, rows, groups, head_dim]` and reshape the middle query axes to
`rows * groups`. Multiply by keys shaped `[batch, kv_heads, head_dim, key_rows]`,
then reshape the logits to `[batch, kv_heads, rows, groups, key_rows]` before masking
and softmax. The tested JAX expression cast the keys to FP32 before the matmul.
Keep the row and group order identical when reshaping the result.

On VoxCPM2's 11-row diffusion transformer, with head dimension 128 and two guidance
branches per request, this changed one BF16 block at 16 requests from 292 to 165 µs.
The 12-layer stack took 2,149 versus 704 µs. The single-layer output matched the
control on the sampled input, and the stack differed by 0.224% relative L2.
At one request the same stack took 564 versus 570 µs. Measure at the actual batch
width and check the decoded audio when moving the expression into a generator.
These measurements used JAX/jaxlib 0.11.2, random activations and synchronized launches.

### Where Pallas has paid off on this chip

- **Quantized KV writes.** Updating rows and their scales together, with aliased outputs, reduced 30 layer updates from 1.931 to 1.053 ms. The enclosing 16-row decode step at position 100 fell from 9.56 to 8.63 ms. The transfer avoided was the graph’s separate scale update. [Measured decode breakdown](#decode-operation-timings) · [Kernel implementation](../../../scripts/gen_kernels/tpu/kernels.py)
- **Few-row quantized projections.** For 60 chained 2816 × 2816 projections at one row, fusing input quantization, INT8 dot and rescaling reduced 393 to 332 µs. At 16 rows the same comparison was 333 versus 334 µs. Use the measured row range when selecting this kernel. [Measured decode breakdown](#decode-operation-timings)
- **BF16 ASR attention.** The headwise prototype covered the whole cache and padded one or two query groups to eight. Single-request Qwen attention improved 3.6% in isolation. Two complete Qwen layer trials slowed by 2.2–6.1%. Those block replays used a fixed token position of 3 and initially zeroed KV. They establish the result for that replay. A long populated prefix needs a separate replay. [ASR block comparison](../../../perf-data/campaign/tpu-v6e-asr-packing/comparison.md)
- **Short causal prefixes.** Cohere’s scalar decoder can load the first 128 rows of native BF16 KV, then compute QK, softmax and PV in one Pallas call. The causal mask selects dense attention when position 128 becomes visible. At position 31, the four-token decoder with populated KV took 1,453 → 1,382 µs. At position 127 the gain narrowed to 16 µs. Packed requests have a separate decoder. [Full-decoder and serving comparisons](../../../perf-data/campaign/tpu-v6e-asr-synchronization/comparison.md)

For the ASR feed-forward block, fusing the two projections and BF16 SiLU product into
a 1,024-column Pallas tile improved some one-slot layer replays. Across the full scalar
decoder Qwen took 2,264 → 2,241 µs per token and Cohere took 1,465 → 1,492 µs per four
tokens. At 32 slots the Qwen vocabulary projection and top-1 reduction took 343 µs in
XLA and 976 µs with the fastest Pallas tile tested. The ASR decoder already puts all
layers in one PJRT executable. To measure the cost of splitting it, replay distinct
consecutive layers with resident state and one terminal wait. [Concurrency and synchronization measurements](../../../perf-data/campaign/tpu-v6e-asr-synchronization/comparison.md)

For paged attention, a v6e sweep used resident BF16 KV in native 128-token pages, head dimension 128, 16 requests with live lengths linearly spaced from 32 to the maximum, and JAX/jaxlib 0.11.2. The self-attention cache extent was 1,024 tokens and cross-attention used 438 valid rows at maximum. Each configuration ran twice for 200 host-synchronized launches in forward and reverse configuration order. All outputs were within 2% relative L2 of XLA on randomized tensors. These are isolated operation times in µs.

| Operation | XLA | Pallas, 1 page/tile | 2 | 4 | 8 |
|---|---:|---:|---:|---:|---:|
| Qwen self-attention | 164.9 | 467.0 | 340.6 | 284.4 | 265.0 |
| Cohere self-attention | 150.0 | 300.4 | 238.2 | 210.5 | 199.6 |
| Cohere cross-attention | 169.7 | 304.1 | 259.5 | 239.1 | — |

The one-page configuration understated Pallas performance at this concurrency. Larger tiles recovered 21–43% of its elapsed time. XLA led every 16-request case. This sweep varied pages per compute block only. Establishing the cause of the remaining gap requires a device profile.

## 2. Launch and state

| item | value |
|---|---|
| library open / client create | 0.03 s / 1.5 s |
| launch, synchronous | 105 µs |
| launch, chained on the previous result handle | 65 µs |
| launch + scalar readback | 182 µs |
| host upload | 7.8–8.3 GiB/s at 1 GiB, 3.4–3.8 GiB/s at 4–16 GiB |
| in-place state | needs both `tf.aliasing_output` on the argument and donation at execute. 1/4/16 GiB cache updated in 301/280/274 µs with peak = capacity. Without the alias mark a 1 GiB cache costs 1862 µs and 2× peak |

## 3. Matrix unit

| item | value |
|---|---|
| bf16 GEMM 4096³ | 288 µs ≈ 477 TFLOP/s |
| operand types accepted | bf16, f32, f16, int8, `f8E4M3FN`, `f8E4M3B11FNUZ`, `f8E5M2` |
| one-row GEMV, weight 262144×2816 | bf16 1.32 ms; `f8E4M3FN` 1.16 ms; `f8E4M3B11FNUZ` / `f8E5M2` / int8 1.02 ms. Converting the weight to bf16 in-program and passing both operands 8-bit cost the same |
| the same weight at 8 / 32 / 128 rows | bf16 1.33 / 1.32 / 1.32 ms; `f8E4M3FN` 0.96 / 0.92 / 1.01 ms |
| consequence | a matmul over a large weight costs about one weight pass whatever the row count up to 128: ~0.6·10¹² elements/s for bf16, ~0.8·10¹² for 8-bit. 8-bit weights halve HBM and buy 13–23 % time, not 2× |
| table decode | a uint8 weight decoded through a 256-entry gather is three orders slower. Do not use |

## 4. Routed experts (E = 128, k = 8, I = 704, H = 2816, one row, per layer, launch included)

| form | bf16 | `f8E4M3FN` |
|---|---|---|
| general gather of the k experts | 2.7 ms | 3.8 ms |
| k contiguous dynamic slices | 0.20 ms | 0.21 ms |
| all experts, masked | 1.36 ms | 1.23 ms |

## 5. Whole decode step as one launch (plain StableHLO)

The routed step is checked by text only: a chat prompt forced through it from `plowrt` continues
greedily with the right answer and the end-of-turn token. No reference-distribution gate has run.

| decoder | rows | step |
|---|---|---|
| dense, 3 B parameters, bf16 | 1 / 8 | 6.3 / 7.7 ms |
| routed, 26 B parameters (4 B active), 8-bit weights, 26.4 GiB HBM at 4 slots × 8 K, experts as slices | 1 / 4 | 9.0 / 17.3 ms |
| the same, 28.0 GiB at 16 slots × 2 K, every expert computed and gated | 1 / 8 / 16 | 38.7 / 29.8 / 32.4 ms |

Removing one part from the routed step at 1 row: experts −3.6 ms, attention −2.2 ms, dense MLP
−1.4 ms, output head −1.0 ms; the remainder (norms, cache writes, embedding) is 1.0 ms. The bf16
output head is at one weight pass. The slice form of the experts costs one pass per
(row, expert) pair; the all-experts form costs one pass over every expert and is flat in rows, so
it wins from about 8 rows. Neither is a kernel: a routed kernel that passes only the experts a
step hits is the open item.

## 6. Served (`plowrt serve`, tpu build, slot engine)

Routed 26 B-parameter decoder, 8-bit weights, 8 slots × 4 K, decode rungs 1/4/8 (slices, slices,
all experts), one 128-row prefill bucket, greedy on device. Client: `vllm bench serve` through
`scripts/bench/plowbench.sh`, random prompts, 128 output tokens, all requests succeeded. One run
per cell, not a campaign; no peer serves this checkpoint on this chip (§7).

| input | concurrency | output tok/s | TTFT mean | TPOT mean |
|---|---|---|---|---|
| 128 | 1 | 100.7 | 39 ms | 9.70 ms |
| 128 | 4 | 205.7 | 89 ms | 18.9 ms |
| 128 | 8 | 224.8 | 143 ms | 34.5 ms |
| 1024 | 1 | 83.3 | 305 ms | 9.70 ms |

The served step equals the bare step plus about 0.7 ms of host work (two small uploads, wait,
readback). Prefill runs 128 rows per launch with every expert computed: about 38 ms per chunk.

### Routed decoder at 8 slots × 8 K, long prompts and session turns

Decode rungs 1/4/8 at context buckets 2048/8192, prefill buckets 128 and 512 (a 512-row chunk
costs about 77 ms, a 128-row one 38 ms). 26.4 + 4.4 GiB HBM.

| case | TTFT | note |
|---|---|---|
| cold prompt, 1 stream, 1 K / 4 K / 7.8 K | 155 / 614 / 1189 ms | prefill ≈ 6.6 K tokens/s; TPOT 9.8 ms |
| cold 4 K prompts, 8 streams | 2.15 s mean | prefills are serial; TPOT 58 ms while they interleave |
| session turn on a 7.9 K context (`X-Session-Id`), 1 session | 39 ms | 7851 of 7890 prompt rows reused |
| the same, 8 concurrent sessions | 71–109 ms | about 50 ms/token per stream at this context |
| 8 sessions opening cold at once, 7.9 K each | 1.2–12 s | the last waits for seven 1.2 s prefills |

Session reuse is the slot serve engine's own; nothing in it is TPU specific. A long-context
retrieval answer (an item's value from a 7.9 K-token list) is correct on every turn.

### Routed decoder under session traffic (8 slots × 8 K)

Voice-agent sessions: a 4–8 K-token first turn, then five 60-token follow-up turns 4–10 s apart
under one `X-Session-Id`, sessions starting 2 s apart. One run per row.

| sessions | `--session-slack` | follow-up reuse | follow-up TTFT p50 / p95 | under 500 ms | per-token p50 / p95 |
|---|---|---|---|---|---|
| 4 | 0 | 5 % | 1150 / 2526 ms | 1/20 | 17.7 / 86 ms |
| 4 | 8 | 99 % | 40 / 56 ms | 20/20 | 17.6 / 19 ms |
| 6 | 8 | 79 % | 42 / 3246 ms | 22/30 | 32 / 86 ms |
| 8 | 8 | 87 % | 41 / 2080 ms | 31/40 | 32 / 89 ms |
| 12 | 8 | 25 % | 5284 / 7890 ms | 11/60 | 94 / 103 ms |

With the default slack of 0 an idle session's slot is taken by the next request, so interleaved
sessions never resume: retention needs slack = slots. First turns are cold: 0.9–1.6 s. More
sessions than slots thrash. The tail at 6–8 sessions is follow-ups that re-prefilled (cause not
diagnosed) or waited behind another session's cold prefill, which also stalls decode. A decode
launch covers slots up to the highest live one, so one live stream in a high slot pays the wide
rung; mapping rows to slots in the program removes that.

### Routed expert kernel and fp8 cache (routed decoder)

Graph-level facts that forced kernels:

| fact | measurement |
|---|---|
| in-place update of a donated, aliased state | 16/32-bit element types: 65–70 µs for 1 GiB. 8-bit types: copied, 3.55 ms per GiB |
| the same 8-bit row write from a kernel with aliased input/output (one 32-row block) | 65–70 µs, peak = capacity |
| graph conditional / `while` | 25 µs per skipped conditional, about 50 µs per loop iteration: data-dependent skipping loses |
| reshape of a weight inside the program | copies the tensor each launch; a kernel's block layout is a load-time view |
| kernel block not tile aligned (last dim 704) | whole-array relayout, 1.1 ms per call |
| fp8 packed four per 32-bit word, unpacked in the graph | in-place writes, but reads far below streaming rate: 49.7 ms/step at 8 rows |

Routed expert kernel: one grid step per distinct hit expert, weight blocks chosen by prefetched
ids, fp8 cast in the kernel, per-row gate, steps past the hit count skipped without a fetch.
About 11.5 µs per expert visited (every expert computed in the graph: 8.7 µs each for all 128).
The down weights are loaded transposed (`[E, I, H]`) so blocks are tile aligned and need no
in-kernel transpose (8 rows, 64 experts: 545 µs; paired rows `[E, H/2, 2I]`: 840 µs). Prefill
does not use the kernel (its scratch memory, 128 MiB, overflows at prefill row counts) and runs
every expert over the same layout.

fp8 cache: native e4m3b11 state with one f32 scale per (slot, head, row), K and V heads in one
tensor per layer; scales fold into scores and probabilities; decode rows written by the kernel
above. Half the bf16 cache: 16 slots × 8 K in 4.4 GiB.

Served, 128 in / 128 out, one run per cell:

| set | 1 stream | 4 | 8 | 16 | cold 7.8 K TTFT |
|---|---|---|---|---|---|
| slices / all experts, bf16 cache, 8 slots | 9.8 ms | 18.9 ms | 34.2 ms | n/a | 1.19 s |
| routed kernel, bf16 cache, 8 slots | 9.3 ms | 18.7 ms | 20.6 ms (370 tok/s) | n/a | 1.65 s |
| routed kernel, fp8 cache, 16 slots | 9.25 ms | 18.3 ms | 21.6 ms (339 tok/s) | 38.4 ms (380 tok/s) | 2.35 s |

Three further steps on that set, same traffic shape (`--session-slack 16`, 4–8 K prompts, 4–10 s
think time, 6 turns), one run per cell:

- prefill rows of the 8-bit cache written by a kernel (one 32-row block per grid step) instead of a
  graph scatter: cold 7.8 K TTFT 2.35 → 1.64 s;
- live-row mask: a parked row's routing is zeroed, so the kernel visits only experts a stepping
  row routes to;
- slot compaction: a `swap` program exchanges two device slots (33 ms) and the engine keeps the
  stepping slots lowest, so the rung follows their count; admission then stops steering by slot
  position, which had been refusing resumes above its limit (the re-prefills below).

| step | sessions | reuse | re-prefilled follow-ups | follow-up TTFT p50 / p95 | under 500 ms | per-token p50 / p95 |
|---|---|---|---|---|---|---|
| kernel + fp8 cache | 8 | 94 % | 2 | 92 / 2242 ms | 35/40 | 14.3 / 155 ms |
| | 16 | 94 % | 4 | 199 / 3960 ms | 47/77 | 29.5 / 155 ms |
| + prefill writer, live mask | 8 | 99 % | 0 | 47 / 716 ms | 37/40 | 10.9 / 14.3 ms |
| | 16 | 91 % | 6 | 51 / 2901 ms | 57/77 | 17.4 / 115 ms |
| + slot compaction | 8 | 99 % | 0 | 46 / 115 ms | 39/40 | 9.4 / 13.5 ms |
| | 16 | 99 % | 0 | 47 / 1115 ms | 63/75 | 11.1 / 49.9 ms |
| + transposed down weights | 8 | 99 % | 0 | 41 / 48 ms | 39/40 | 8.7 / 38.9 ms |
| | 16 | 99 % | 0 | 41 / 730 ms | 65/70 | 9.1 / 22.3 ms |

Fixed streams on the final set (128 in / 128 out), per-token / aggregate:

| streams | 1 | 4 | 8 | 16 |
|---|---|---|---|---|
| per token | 8.8 ms | 11.6 ms | 15.7 ms | 21.4 ms |
| tok/s | 111 | 327 | 481 | 689 |

Cold 7.8 K TTFT 1.15 s; first turns in the session traffic (4–7 K) p50 0.96 s.

Tried and rejected: capping prefill to 128 rows per tick while decode is live (`--co-sched rr
--pf-interleave 128`): 16 sessions, follow-up TTFT p95 3.0 s and first-turn p50 2.5 s; the uncapped
512-row chunk is better on both.

Prefill MoE (cold 7.8 K / 2 K TTFT, one stream): every expert over 512-row chunks 1.15 s / –;
the same with 1024-row chunks (fits the 2048 ring; 2048-row chunks do not at 16 slots) 1.06 s /
265 ms; expert-grouped kernel (pairs sorted by expert into 64-row tiles, one grid step per used
tile) with 1024-row chunks 0.76 s / 191 ms. With the expert MoE removed (timing only) 0.31 s at
512-row chunks: the rest of prefill is not the limit.

### Integer matrix-unit rates

One multiply of two 16384 x 16384 operands (4.4e12 multiply-adds, far above the bytes moved),
graph level, 20 launches, two runs agreeing within 1 %:

| operands | time | vs bf16 | device bytes per element |
|---|---|---|---|
| bf16 x bf16 → f32 | 11.24 ms (0.39e15 multiply-adds/s) | 1.00 | 2 |
| fp8 (e4m3) weights cast to bf16 | 11.05 ms | 1.02 | 1 |
| int8 x int8 → s32 | 6.96 ms | 1.62 | 1 |
| int4 x int4 → s32 | 6.50 ms | 1.73 | 0.5 (packed) |

int8 and int4 run natively, in the graph and in kernels; int4 is not faster than int8 by the
2x a datasheet ratio suggests, it is half the bytes. A kernel does not multiply int4 by int8
(mixed widths are not implemented). Integer weights cast to bf16 before the multiply run at the
bf16 rate.

### int8 weights (QAT checkpoint), bf16 activations

Weights: the published QAT checkpoint (bf16), block-quantized to int8 with one scale per output
row (`quantize_fp8.py --codes int8`), 24.5 GB of twins. Same set otherwise: routed kernel, fp8
cache, 16 slots x 8 K, expert-grouped prefill with 128/512/1024-row chunks. One run per cell.

| streams (128 in / 128 out) | 1 | 4 | 8 | 16 |
|---|---|---|---|---|
| per token | 7.1 ms | 9.1 ms | 12.4 ms | 19.0 ms |
| tok/s | 137 | 420 | 615 | 788 |

Cold TTFT 7.8 K 627 ms, 2 K 158 ms. Session traffic (4-8 K prompts, 6 turns, 4-10 s think):
8 sessions follow-up TTFT p50 31 / p95 70 ms, 40/40 under 500 ms, per-token p50 7.0 / p95 9.8 ms,
first turn p50 511 ms; 16 sessions follow-up p50 31 / p95 358 ms, 79/80 under 500 ms, per-token
p50 7.1 / p95 9.6 ms, first turn p50 503 ms. Faster than the fp8 weights at every width: e4m3fn
is not a native type and its cast to bf16 costs more than int8's.

### W8A8: int8 weights x int8 activations

Every dense projection and both expert multiplies take int8 rows (one f32 scale per row,
computed on the fly) against the int8 weights and accumulate in s32; the activation between the
two expert multiplies is requantized per row inside the kernel. Residual stream, norms, router,
attention scores and the head stay bf16/f32; the cache stays fp8. Kernel math is checked on a
host CPU with the kernels interpreted, on a small random model of the same layout: kernel forms
against the plain-graph statement of the same math agree to 2e-7 with identical tokens.

| streams (128 in / 128 out) | 1 | 4 | 8 | 16 |
|---|---|---|---|---|
| per token | 7.07 ms | 8.55 ms | 12.1 ms | 18.1 ms |
| tok/s | 138 | 443 | 626 | 822 |

Cold TTFT 7.8 K 625 ms, 2 K 158 ms (unchanged from bf16 activations: prefill is not bound by
the multiply rate). Session traffic: 8 sessions follow-up TTFT p50 33 / p95 64 ms, 40/40 under
500 ms, per-token p50 7.0 / p95 8.7 ms, first turn p50 450 ms; 16 sessions follow-up p50 33 /
p95 200 ms, 74/76 under 500 ms, per-token p50 7.0 / p95 10.9 ms, first turn p50 448 ms.

16 K context, 16 slots (cache 5.69 GiB; attention buckets 2 K / 8 K / 16 K; the slot swap
copies 2048 rows per kernel step, a whole 16 K head overflows kernel scratch memory):

| | value |
|---|---|
| per token, 1 / 8 / 16 streams (128 in / 128 out) | 6.96 / 12.0 / 18.3 ms (139 / 626 / 810 tok/s) |
| cold TTFT, 15 K prompt | 1.24 s |
| follow-up TTFT on a 15.6 K conversation | 33-35 ms, retrieval from the context correct |
| 8 sessions, 8-14 K prompts: follow-up TTFT p50 / p95 | 35 / 533 ms, 38/40 under 500 ms; per-token p50 7.0 / p95 10.8 ms |
| 16 sessions, 8-14 K prompts: follow-up TTFT p50 / p95 | 35 / 701 ms, 74/80 under 500 ms; per-token p50 7.0 / p95 11.7 ms |
| first turn (8-14 K, cold) p50 | 0.91 s (8 sessions), 1.07 s (16 sessions) |

The same 16 K set with one concatenated block per expert, the int8 embedding / head twin
(16-row padded lookup, head in 4096-row blocks below 8 rows) and the one-row routing path (the
row's 8 experts are the kernel steps; no scatter, top-k or select):

| | value |
|---|---|
| per token, 1 / 8 / 16 streams | 5.97 / 11.6 / 18.5 ms (162 / 652 / 802 tok/s) |
| cold TTFT, 15 K prompt | 1.23 s |
| follow-up TTFT on a 15.6 K conversation | 33 ms |
| 8 sessions, 8.6-15 K prompts | follow-up TTFT p50 34 / p95 43 ms, 39/40 under 500 ms; per-token p50 6.4 / p95 8.7 ms |
| 16 sessions, 9-16 K prompts | follow-up TTFT p50 35 / p95 866 ms, 63/73 under 500 ms; per-token p50 6.6 / p95 11.3 ms |

Prefill is unchanged by the single block: its limit is elsewhere. The follow-up tail at 16
sessions is other sessions' 1 s cold prefills running between decode steps.

Prefill rotation (`--pf-chunk 1024`: each prefilling prompt gets one chunk per turn instead of
first come first served), same set, 16 sessions, 8-16 K prompts:

| | follow-up TTFT p50 / p95 / max | under 500 ms | per-token p50 / p95 | cold TTFT p50 / p95 |
|---|---|---|---|---|
| first come first served | 34 / 774 / 1295 ms | 67/75 | 6.8 / 14.6 ms | 1087 / 1262 ms |
| rotation | 35 / 109 / 124 ms | 76/76 | 7.1 / 41.3 ms | 985 / 1311 ms |

A follow-up no longer waits behind a whole cold prompt, only behind one chunk. The cost is in
the per-token tail: running streams now see a prefill chunk between steps more often.

Cross-session prefix share: a fresh prompt copies the whole slot of the session that holds its
longest common prefix (`copy` program, in place on the device) and prefills only the rest. A
donor qualifies while it has written fewer than ring - window (1024) rows past the prefix,
since the copy moves the sliding rings as they are. Six sessions, the same 10.4 K document,
different questions, arriving 0.4 s apart behind the first:

| | TTFT, first | TTFT, the other five | cached rows | answers |
|---|---|---|---|---|
| share off | 896 ms | 875-2849 ms (queued cold prefills) | 0 | 6/6 correct |
| share on | 897 ms | 31-33 ms | 10 403 of 10 423 | 6/6 correct |

Where one-stream decode time goes (5.90 ms; a block removed at a time): attention 1.21 ms,
dense MLP 1.06, experts 1.28, head 0.38, remainder 1.66. The remainder, by the engine step
timer on the ablated program: K/V projections and their norms 0.6 ms (the cache write itself
0.1), step-input uploads 0.17 (three at 55 us), launch 0.15, and argument passing: a launch
costs about 0.2 us per weight argument (893) and 1.9 us per state tensor (60). The server adds
nothing measurable over the engine step (1.64 vs 1.66 ms).

Dense multiplies at one row. Thirty `[1, I]` int8 x `[O, I]` int8 multiplies in one program,
launch subtracted, graph multiply against a kernel that fetches the weight as one block:

| weight `[O, I]` | graph, 1 row | kernel, 1 row | either, 4+ rows |
|---|---|---|---|
| `[4096, 2816]` (11.5 MB) | 15.2 us | 6.7 us (1.7 TB/s) | 6.6 us |
| `[2048, 2816]` | 7.2 us | 2.6 us | 2.9 us |
| `[2112, 2816]` | 6.3 us | 2.7 us | 2.6 us |
| `[2816, 4096]` | 8.9 us | 6.6 us | 6.7 us |
| `[2816, 2112]` | 5.0 us | 250 us | 2.6 us |

Below 4 rows the graph multiply runs at about half the memory rate; from 4 rows it matches the
kernel. A kernel block whose last dimension is not a multiple of 128 (2112) is relaid out on
every fetch, so the dense down projection is loaded transposed (`[I, H]`, contracted over its
rows), which costs the graph multiply nothing at any width. The one-row decode program uses
the kernel for every dense projection; wider rungs keep the graph multiply.

16 K set with that, one step-input upload per launch (`in.step` = ids, positions, live rows)
and the slot copy:

| | value |
|---|---|
| per token, 1 / 4 / 8 / 16 streams | 4.5 / 8.3 / 11.4 / 18.1 ms (211 / 457 / 662 / 820 tok/s) |
| cold TTFT, 15 K prompt | 1.23 s |
| follow-up TTFT on a 15.6 K conversation | 33 ms |
| 8 sessions, 9-15 K prompts | follow-up TTFT p50 34 / p95 58 ms, 40/40 under 500 ms; per-token p50 4.6 / p95 9.2 ms |
| 16 sessions, rotation | follow-up TTFT p50 35 / p95 87 / max 100 ms, 80/80 under 500 ms; per-token p50 4.8 / p95 37 ms |

A request whose prompt plus `max_tokens` exceeds the context is refused with HTTP 400
`context_length_exceeded` (context 16383: the last row is the padding row).

Token batch: `mix-<T>-a<C>` runs a decode step for the live slots and one slot's prefill
chunk of up to T rows in one launch. The decode rows join the chunk's rows through the dense
multiplies and the grouped expert kernel; only attention is done per group, and a slot without
a feed writes nothing. Engine step times at T = 512, context bucket 2048:

| | time |
|---|---|
| prefill chunk alone | 42 ms |
| decode step alone, 1 / 15 streams (same token) | 4.3 / 8.4 ms |
| mixed launch, 0 / 1 / 15 decode rows | 49 / 49 / 49 ms |

A cache read placed between two in-place kernel writers (the decode rows' write, then the
chunk's) makes the whole cache a copy: 91 ms instead of 49. Every group writes first, then
every group reads. The mixed launch is as wide as a full chunk whatever it carries, so the
serve layer uses it only with decode rows to carry, a chunk of at least half its width, and
no shorter prompt waiting (that one goes first through the ordinary path). 16 sessions,
8-16 K prompts:

| | follow-up TTFT p50 / p95 | under 500 ms | per-token p50 / p95 | cold TTFT p50 / p95 |
|---|---|---|---|---|
| rotation | 35 / 102 ms | 80/80 | 5.9 / 50 ms | 1023 / 1340 ms |
| rotation + token batch | 35 / 72 ms | 80/80 | 5.0 / 44 ms | 1121 / 1466 ms |
| first come first served | 35 / 786 ms | 70/80 | 4.6 / 16 ms | 1019 / 1264 ms |
| first come first served + token batch | 34 / 711 ms | 72/80 | 5.6 / 12 ms | 1073 / 1263 ms |

On this traffic the differences from token batch are within run-to-run spread; the gain is the
step time above while streams decode during a cold prefill. Prefill context buckets
(`prefill-<T>-a<C>`, the chunk reads only the cache rows below C): TTFT at 2 K 157 -> 144 ms,
cold 15 K 1.23 -> 1.18 s. A 1024-row chunk fetches every expert once per layer (2.3 GB), about
46 of its 80 ms, so cold prefill is bound by expert fetches per chunk, not by rows.

A 2048-row chunk (`prefill-2048-a8192`; the ring stays at two windows, its sliding layers read
the window before the chunk from the ring and the chunk's own rows directly) does not shorten
cold prefill: TTFT 142 / 278 / 558 ms at 2 / 4 / 8 K, the same per row as 1024-row chunks. The
expert cost follows kernel tiles (64 rows through one expert's block, about 8 us each), not
distinct experts, so more rows per chunk only help with more rows per tile. The 16 K-bucket
variant does not compile at 16 slots (HLO temporaries 31.5 GB against 31.24 GB); the engine
runs a chunk past a width's widest context as chunks of the next narrower width.

The programs and their signatures come from `scripts/gen_kernels/tpu_gemma4_a4b.py`
(`nix develop .#tpu`); `test_tpu_gemma4_a4b.py` compares the forms on a tiny checkpoint with
the kernels interpreted on the CPU.

Kernel correctness on the device, real int8 weights. `check-moe-<R>` programs (stateless, built
with the set) run the routed kernel and the grouped prefill kernel against the plain-graph
statement of the same expert math at layers 0, 15 and 29, for 1, 8 and 64 rows, and report the
largest deviation relative to the reference's largest magnitude: 0 ppm in all 18 cases, with a
non-zero reference in each. Run by the hardware test `check_objects_report_small_deviations`.

Greedy text is not a usable equality check at this precision: 40 prompts, 48 tokens each.

| pair | identical | first word equal | mean common prefix |
|---|---|---|---|
| plain-graph W8A8, 1-row program vs 4-row program (same math) | 16/40 | 40/40 | 0.73 |
| kernel forms vs plain-graph, W8A8 | 10/40 | 40/40 | 0.56 |
| bf16 activations vs W8A8, plain-graph | 14/40 | 39/40 | 0.59 |

The same math compiled at another width already diverges on most prompts (near-tied logits,
different summation order), so the kernel pair's divergence is of that kind; the ppm check
above is the correctness statement.

Decode block table, W8A8, one stream, 7.06 ms per token as served (each row: the drop when that
component is removed; bound = its weight bytes at 1.64 TB/s):

| component | measured | bound | ratio |
|---|---|---|---|
| attention: q/o projections, scores, softmax, values | 1.59 ms | 0.49 ms | 3.2 |
| dense MLP (gate, up, down) | 1.12 ms | 0.33 ms | 3.4 |
| routed experts (8 per layer) | 1.95 ms | 0.87 ms | 2.2 |
| output head (bf16, 262144 rows) | 1.10 ms | 0.90 ms | 1.2 |
| rest: embedding, norms, router, k/v projections, cache write, launch, host | 1.61 ms | 0.3 ms | 5 |

At 16 streams (18.1 ms per step) the bound is about 13 ms (the hit experts' bytes dominate):
ratio 1.4. Prefill, 2 K prompt, 158 ms: experts 91 ms, attention 38 ms, dense MLP 8 ms.

One-row multiplies against a 369 MB int8 stack `[32, 4096, 2816]`, 32 separate 2-D multiplies:
250 us beyond launch = 1.48 TB/s, the memory rate. The same as one batched multiply with a single
row: 459 us (8 rows: 252 us). 4-bit weights, same element count, half the bytes: int4 x int4
390 us, int4 widened to int8 in the graph 387 us: slower than int8. The serving precision for
this chip is int8 weights and int8 rows; 4-bit buys memory only.

Per-operation cost on one row `[1, 2816]`, 240 in a chain, launch subtracted:

| operation | each |
|---|---|
| elementwise (fused) | 0.23 us |
| RMS norm | 1.85 us |
| softmax over 2816 | 2.8 us |
| top-8 of 128 plus scatter back | 2.8 us |
| multiply by `[128, 2816]` int8 (router sized) | 1.35 us |
| multiply by `[2816, 2816]` int8 cast to bf16, serial chain | 10.0 us (7.9 MB: 0.8 TB/s) |
| the same with int8 rows (quantize, int8 x int8, rescale) | 12.2 us |

Shapes that fall off the memory rate with few rows, and the form that restores it:

| case | slow | fast |
|---|---|---|
| one row against a tall table, int8 `[262144, 2816]` (output head) | one multiply 0.93 ms; bf16 table 1.22 ms | 64 blocks of 4096 rows 0.56 ms (8 rows, one multiply: 0.55 ms) |
| lookup of one row from an int8 table | 1.12 ms (lowered to a slice of 8-bit data, which copies) | gather of 16 rows 6 us (bf16 table, one row: 1.5 us) |
| batched multiply `[32, 4096, 2816]` with one row | 459 us | 32 separate multiplies 250 us |

Routed expert kernel, one concatenated block per expert (`[3 I, H]`: gate-up rows, then down
transposed; assembled at load) against two blocks: 8 rows / 64 experts 368 us vs 545 us per
layer; one row / 8 experts 148 us vs 166 us (launch included). Its exact int8 path alone: one
row 38 us beyond launch for 8 experts (bytes: 29 us). Merging the three small side blocks into
one changes nothing. Fused q|k|v and gate|up projections (one multiply each) are not faster
served (7.15 vs 6.95 ms per token) and were dropped.

### Agentic voice traffic (W8A8, 12 K context, 20 slots)

Closed loop, N sessions always live: a 5 K-token system prompt shared by every session, turns of
~24 output tokens, every third turn carries a 500-1500-token tool result, a session ends past
~11 K tokens and a new one opens. 60 s runs. SLO as measured here: TTFT <= 300 ms and no gap
between two tokens over 60 ms. Slots come from the generator's `auto` (weights 23.57 GiB, a slot
324 MiB at 12 K, 1.2 GiB kept for temporaries: 20 slots; 16 K: 20 with 0.3 GiB kept).

Prefill launch time on this set is ~25 ms + 0.054 ms per row (128 rows 32 ms, 256 rows 40 ms,
512 rows 55 ms, 1024 rows 80 ms): a launch streams every expert block once whatever it carries.
A chunk that runs ahead of a decode step is a token gap for every live stream, so the per-tick
row cap (`--pf-interleave`) sets the gap and the prefill rate together.

| live sessions | per-tick cap | turns/s | later turns: TTFT p50 / p95 | worst gap p50 / p95 | later turns in SLO | opening turns in SLO |
|---|---|---|---|---|---|---|
| 16 | none (1024-row chunks) | 5.96 | 87 / 267 ms | 48 / 102 ms | 55% | 65% |
| 16 | 128 rows | 4.82 | 364 / 1876 ms | 46 / 84 ms | 37% | 63% |
| 16 | 512 rows | 5.44 | 143 / 487 ms | 65 / 128 ms | 38% | 50% |
| 16 | 256 rows | 5.61 | 155 / 604 ms | 49 / 96 ms | 68% | 91% |
| 12 | 256 rows | 4.66 | 67 / 491 ms | 43 / 56 ms | 84% | 88% |
| 8 | 256 rows | 3.46 | 57 / 406 ms | 14 / 58 ms | 88% | 82% |
| 24 | 256 rows | 2.47 | 3236 / 18207 ms | 51 / 97 ms | 24% | 79% |

- The 16 K / 16-slot set on the same traffic: later turns TTFT p95 1.1-1.5 s, 44-49% in SLO. With
  as many live sessions as slots, a finished session still holds a slot and a new session evicts
  one that is between turns, which then prefills 5-12 K rows again.
- More live sessions than slots (24 on 20) collapses: prompt reuse falls from 94% to 67% and the
  evicted sessions' cold prefill takes the device. There is no off-slot store for a parked
  session on this backend; the shared system prompt comes back by slot copy (2.4 ms), the rest
  is prefilled.
- A cap of 128 rows cannot carry the load (2.6 K prompt rows/s needed, 128 rows per ~46 ms tick);
  512 rows breaks the gap; 256 rows (40 ms + the decode step) is the widest that keeps it.
- One launch carrying a decode step plus prefill lanes (`mix-<T1>.<T2>..`) does not help this
  traffic: it computes every slot's decode row (attention over 20 caches) while 3-4 streams are
  live, so `mix-128` takes 46 ms against 32 ms + a 4-7 ms compacted decode step, and the
  three-lane form (68-86 ms) is a gap by itself. Served with it: 39-48% in SLO.
- A launch of rows from any slots with per-slot attention (128 rows, 64 per slot) took 55 ms and
  was removed.

Slots against the widest prefill bucket (12 K context, weights 23.57 GiB, a slot 324 MiB; the
compiler refuses a program whose weights + state + temporaries exceed 31.24 GiB):

| slots | state | widest bucket that compiles | what the next one needs |
|---|---|---|---|
| 20 | 6.33 GiB | 1024 rows | - |
| 23 | 7.28 GiB | 256 rows | 512 rows: 31.29-31.41 GiB; 1024 rows: 31.70-32.04 GiB |

So a 512-row chunk carries about 0.5 GiB of temporaries and a 1024-row chunk about 1 GiB: the
slot count and the cold prefill rate trade against each other and are planned together.

23 slots, buckets to 256 rows, 256-row cap: 16 live sessions 63% of later turns in SLO (TTFT
174 / 618 ms, gap p95 95 ms), 20 live 45% (TTFT 253 / 1799 ms). More slots do not raise what
this traffic can hold: the limit is prefill rows per second under the gap cap (one 256-row
launch plus the decode step per ~52 ms tick against 2.4-2.9 K prompt rows per second), and it
is reached near 12 live sessions.

### Programs emitted by the compiler

`plowc --hf-dir <ckpt> tpu-emit` writes StableHLO modules from the emitter's model config; device
kernels come from the catalog (`scripts/gen_kernels/tpu/`) as harvested cards, placed in the
module as text and called. Compiled through the PJRT C API and run on the chip:

| program | check | result |
|---|---|---|
| `check-dot8` (card against the graph multiply) | deviation | 0 ppm |
| `check-ops` (top-k composite, batched contraction, reductions, rsqrt, compare / select) | deviation | 0 ppm on each |
| `copy` (20 slots, 12 K) | time; prefix-share retrieval, 8 sessions on a 10.4 K shared document | 2.2 ms (generator's: 2.2 ms); 8 / 8 correct, followers 32 ms TTFT with 10.4 K rows reused |
| `swap` (20 slots, 12 K) | time | 4.4 ms (generator's: 4.4 ms) |

**Decode steps from the compiler** (`tpu-emit --decode 1,4,8,16,20 --attend 8192,12288`, W8A8, 20
slots x 12 K). A step is composed of pieces (norm, rotary embedding, int8 and fp8 quantizers, int8
linear, router, activation, attention over a slot's cache, embedding, head) and kernel cards
(`dot8`, since replaced by `lin8`; `put_rows`, which now writes the scales too; `experts_routed`). Each piece is compared on the chip with
its plain statement in `scripts/gen_kernels/tpu/reference.py`, harvested as a card
(`tpu-emit --checks`, then `tpu-cards`):

| check | deviation |
|---|---|
| 11 pieces at 1, 8 and 16 rows, each attention geometry (ring, window, full) | 0 ppm each (59 checks) |
| `experts_routed` card at 1, 8 and 16 rows, against the plain int8 statement of every expert | 0 ppm |
| `dot8` cards (8 weight shapes) against the graph multiply | 0 ppm |

A check reports the mean deviation and the largest one beyond a unit in the last place of the
result's type; both are 0 above. `put_rows`, `put_run` and `put_slot` have no check program yet.

Tokens, compiler's set against the generator's, same engine loop (`engine_decode_tokens`): each
stream is fed a passage one token a step (a chat turn asking the model to repeat a ~90-token
text, then the text), and each step's greedy prediction is recorded. "Copy" counts the
predictions inside the repeated text, where the next fed token is the right answer; "differ"
counts predictions that are not the generator's at the same rung.

| rows | copy, generator | copy, compiler | differ from the generator |
|---|---|---|---|
| 1 | 107 / 107 | 107 / 107 | 0 of 227 |
| 4 | 389 / 389 | 389 / 389 | 0 of 830 |
| 8 | 744 / 744 | 744 / 744 | 167 of 1592 |
| 16 | 1488 / 1488 | 1488 / 1488 | 0 of 3184 |
| 20 | 1877 / 1877 | 1877 / 1877 | 0 of 4014 |

The 8-row program compiles to a different rounding than the generator's; every difference is at
a low-margin position, none inside the repeated text. The generator's own rungs differ from each
other by as much on the same streams (8 against 16 rows: 192 of 1592; 16 against 20: 200 of
1592), so a prediction at a low-margin position is not stable across rungs in this precision
form: an item for the accuracy pass.

Step time, engine loop (upload, launch, read tokens), steady state, ms, at row 100 / row 11888:

| rows | generator | compiler |
|---|---|---|
| 1 | 4.43 / 4.41 | 4.46 / 4.43 |
| 4 | 5.77 / 5.91 | 5.81 / 5.95 |
| 8 | 6.85 / 7.07 | 6.90 / 7.04 |
| 16 | 9.32 / 10.00 | 9.62 / 10.11 |
| 20 | 10.24 / 10.73 | 10.42 / 10.88 |

Compiled statistics of each program (code size, temporaries, peak) match the generator's. The
3 % at 16 and 20 rows is open.

**Object build in the compiler** (`plowc tpu-build --lib <libtpu.so> --dir <dir>`, built with
`--features tpu`): PJRT compile and serialize of every module in the directory, and the build
record `objects.json`.

| item | result |
|---|---|
| `swap`, `copy` and the ten decode steps, one process | 208 s (copy 1.8 s, swap 3.5 s, a decode step 16 to 23 s) |
| second run on the same directory | nothing compiled |
| compile options: two fields against a client's full default set (1081 bytes) | same code bytes; `copy.tpx` byte-identical to the two-field build of the earlier tool |
| tokens on the built set | identical to the table above on every prediction |
| step time, ms, row 100 / row 11888 at 4, 8, 16, 20 rows | 5.76 / 5.90, 6.75 / 6.99, 9.56 / 10.03, 10.35 / 10.81 |
| record naming another library build | load refused, both builds named |

**Prefill chunks from the compiler** (`tpu-emit --prefill 128,256,512,1024`, both context
buckets): a chunk is a run of one slot, written by the `put_run` card, read by every row from
that slot's cache, its experts through the `experts_grouped` card (64-row tiles).

| check | result |
|---|---|
| run attention (ring and full) and run scale-write against their references, 128 and 1024 rows | 0 ppm |
| `experts_grouped` card at 128 and 1024 rows against the plain int8 statement of every expert | 0 ppm |
| the same run attention compiled apart from its reference (slot index taken in another form) | mean 333 and 436 ppm, nothing beyond one bf16 unit |
| compile, 8 chunk programs | 23 to 30 s each |

The third row is the device, not the emitter: two compilations of one attention round about
one 16-bit output in six onto the neighbouring value. It is the size of the rung-to-rung
token differences above, and belongs to the accuracy pass.

Tokens and time, engine loop (`engine_prefill_tokens`): eight prompts, each a document and a
request to repeat its first sentence, prefilled one per slot and then decoded together for 32
greedy tokens. Compiler's prefill with the generator's decode steps against the generator's
set:

| prompt, tokens | chunks, rows | prefill, generator | prefill, compiler | 33 tokens |
|---|---|---|---|---|
| 128 | 128 | 35.4 ms | 33.2 ms | identical |
| 212 | 256 | 42.2 ms | 39.7 ms | identical |
| 299 | 512 | 56.6 ms | 53.9 ms | identical |
| 568 | 1024 | 82.6 ms | 79.5 ms | identical |
| 1021 | 1024 | 81.1 ms | 78.0 ms | identical |
| 2048 | 2 x 1024 | 161.8 ms | 155.6 ms | identical |
| 4169 | 4 x 1024, 128 | 353.9 ms | 339.3 ms | identical |
| 8942 | 9 x 1024 (both context buckets) | 729.0 ms | 701.1 ms | identical |

Every stream returns the sentence asked for. The generator's times repeat to 1.1 ms between
runs. With the compiler's decode steps as well (the whole set from `tpu-emit` and
`tpu-build`, 20 programs) the answers are the same sentences; the streams then differ after
the answer on 4 of 8, the 8-row step's rounding noted above.

**Mixed launches from the compiler** (`tpu-emit --mix 128,128.128.128,512.128.128`): a decode
step for every slot and one prefill run per lane in one program. The layer takes the rows in
groups; every group writes its cache rows before any group reads, the slots' rows write under
their live flags, and all rows go through `experts_grouped` together.

| check | generator's set | compiler's set |
|---|---|---|
| compile, 6 programs | | 32 to 41 s each |
| masked scale-write against its reference (4 rows, both geometries) | | 0 ppm |
| tokens, `engine_mix_tokens`: 8 prompts (19 to 512 tokens) entering one per launch while the earlier streams decode, 16 launches more | | identical on every token of every stream |
| 512-row chunk alone | 47.3 ms | 44.2 ms |
| packed launch, that chunk and 0 / 1 / 19 decode rows | 77.9 / 79.3 / 79.6 ms | 74.4 / 75.8 / 76.1 ms |
| decode step alone, 1 / 19 rows | 4.4 / 10.3 ms | 4.4 / 10.4 ms |

With these the whole serving set of this model comes from `tpu-emit` and `tpu-build`: `swap`,
`copy`, 10 decode steps, 8 prefill chunks and 6 mixed launches, 26 programs. Adding the mixed
launches left the 20 others byte-identical, and the build compiled only the six.
`scripts/gen_kernels/tpu_gemma4_a4b.py` is no longer needed to serve; it stays as the
comparison the tables above are made against.

Served through the server on that set (greedy, one prompt on every stream, 96 tokens): the
text at 1 and at 4 streams is the generator's set's, character for character; at 8, 16 and 20
streams every text is a correct answer and 16 of 44 are the generator's (served text at these
widths also differs between two runs of the generator's set).

**16 K context from the compiler** (`tpu-emit --slots auto --ctx 16384 --prefill
128,256,512,1024 --decode 1,4,8,16,18 --attend 8192,16384`): the plan gives 18 slots (a slot
364 MiB beside 23.57 GiB of weights); 20 programs, 16 to 30 s each to build, the 1024-row chunk
that reads all 16 K rows included.

| run | result |
|---|---|
| engine, one 16214-token prompt (`engine_prefill_tokens`) | prefill 1281 ms, then 32 greedy tokens that restate the passage |
| served, one conversation from 15.4 K to 15.9 K tokens, 14 turns | cold TTFT 1213 ms; follow-up TTFT 31-32 ms; 4.5 ms per token; 13 of 13 retrievals from the context correct |
| served, a prompt past the context | HTTP 400 `context_length_exceeded` (context 16383) |

Agentic sessions to 16 K (`scripts/bench/agentic_turns.py`: one 5 K system prompt shared by
every session, 10 turns, each adding about 1060 prompt tokens up to 15.6 K, 64 output tokens,
no think time; `--pf-chunk 1024`):

| sessions | requests / errors | requests/s | output tok/s | TTFT p50 / p99 | per-token p50 / p99 | prompt rows reused |
|---|---|---|---|---|---|---|
| 1 | 10 / 0 | 2.31 | 148 | 115 / 471 ms | 4.48 / 4.50 ms | 85.5% |
| 4 | 40 / 0 | 3.69 | 236 | 217 / 1419 ms | 12.4 / 15.2 ms | 87.0% |
| 8 | 80 / 0 | 4.30 | 276 | 297 / 1889 ms | 22.4 / 33.9 ms | 88.5% |
| 16 | 160 / 0 | 5.15 | 330 | 843 / 2545 ms | 34.9 / 45.9 ms | 89.3% |
| 18 | 180 / 0 | 5.22 | 334 | 969 / 2756 ms | 38.7 / 49.7 ms | 89.4% |

Without think time every session returns with a thousand new prompt rows the moment its reply
ends, so the device prefills 4 to 5.5 K rows per second between decode steps: this traffic is
bound by the prefill rate (a 1024-row chunk in 78 ms), and it saturates near 5.2 requests per
second. The p99 TTFT is the first turn (a 6 K prompt, 5 K of it copied from another slot).

Catch-up prefix share. A prompt used to take its shared prefix once, when its prefill started,
from what another slot held at that instant; sessions arriving together on one system prompt
then each prefilled most of it (52.6% of the first turn's rows reused in the table above). Now
a prefill under way moves, between chunks, to any slot that has gone at least 32 rows further
on the same prefix (one slot copy, 2.4 ms). On the packed path a slot prepared for a prompt
was never a donor, so nothing was shared at all; it donates once it holds rows of that prompt.
Same loop, the set with its mixed launches:

| sessions | path | first turn: rows reused | first turn: TTFT p50 / p99 | requests/s | TTFT p50 / p99, all turns | per-token p50 |
|---|---|---|---|---|---|---|
| 8 | chunks, before | 52.6% | 1456 / 1975 ms | 4.30 | 297 / 1889 ms | 22.4 ms |
| 8 | chunks | 73.1% | 891 / 1160 ms | 4.63 | 695 / 1073 ms | 16.5 ms |
| 16 | chunks | 78.3% | 1278 / 2008 ms | 5.14 | 1266 / 1798 ms | 29.4 ms |
| 18 | chunks | 78.9% | 1297 / 2232 ms | 5.26 | 1382 / 2026 ms | 32.3 ms |
| 8 | packed, before | 0% | 4077 / 4123 ms | 3.35 | 850 / 4079 ms | 21.0 ms |
| 8 | packed | 73.0% | 1535 / 1599 ms | 3.77 | 1054 / 1598 ms | 17.5 ms |
| 16 | packed | 78.3% | 2668 / 2814 ms | 4.16 | 2016 / 2811 ms | 32.3 ms |
| 18 | packed | 78.8% | 2933 / 3123 ms | 4.25 | 2317 / 3123 ms | 34.2 ms |

The later turns' median TTFT rises with the share because the sessions now finish their first
turn together and return together: eight prompts of 1060 new rows at one instant are 0.9 s of
prefill, and the median waits for half of it. The same happens with a fixed 3 s think time
(TTFT p50 809 / 1536 / 1715 ms at 8 / 16 / 18 sessions). The packed path (the default once a set
has mixed launches) stays about 20% behind on this traffic: serve it with
`PLOW_CPU_PACK_PREFILL=0`, or build the set without `--mix`.

The 16 K set's six mixed launches build in 32 to 40 s at 18 slots. Eight prompts through packed
launches and through the same set's plain prefill and decode: the copied passages are
identical, the free text parts on low-margin tokens (both valid).

Production-like open loop (`agentic_turns.py --open-loop`: Poisson session arrivals, sampled
turn counts, think times and lengths, prompts capped at 16 K; 240 s, chunks path; in SLO =
TTFT <= 500 ms and <= 50 ms per token):

| sessions/s | requests/s | live sessions | TTFT p50 / p99 | per-token p50 / p99 | rows reused | in SLO |
|---|---|---|---|---|---|---|
| 0.21 | 0.50 | 3.2 | 134 / 587 ms | 6.3 / 12.0 ms | 75.0% | 96.6% |
| 0.43 | 1.49 | 12.4 | 177 / 1388 ms | 12.1 / 48.7 ms | 65.0% | 84.3% |
| 0.87 | 1.91 | 68.7 | 22.5 / 31.8 s | 50.8 / 85.2 ms | 17.9% | 0% (52 errors) |

Past the slot count the mix collapses: a thinking session holds a slot, a new one evicts it,
and the evicted session prefills its whole context again (reuse 18%).

**Sessions past the slot count.** Slots stay unlocked: a live request always gets one. What
changed is the price of the eviction. The set carries `save` and `load` programs beside `swap`
and `copy` (one slot's state out as one flat vector per element type; `load` writes it back
through `put_slot`), and the slot layer keeps an off-slot store on the host, bounded by
`--cpu-park-mib` (`PLOW_CPU_PARK_MIB`, 0 = off). A prompt seated on a slot whose retained
session was evicted for it saves that slot first; a prompt whose longest prefix is in the store
loads it instead of prefilling. One slot of the 18 x 16 K set is 382 MB: saved in 76 ms, loaded
in 41 ms, against 780 ms to prefill a 10 K context again (550 ms since the chunk changes
below). A loaded slot saves the same bytes
and continues its stream token for token (`engine_park_round_trip`). Only a session evicted
while retained is saved: the session table marks the slot and the request seated there tells
the engine. Saving every overwritten slot also saved sessions that had ended (137 saves for 52
loads at 12 live sessions).

The server sheds with `--shed-queue-depth N` (429 and `Retry-After` once N requests wait for a
first token; the client ends that session, as a balancer would send it elsewhere), and
`--ttft-slo-ms` / `--tbt-slo-ms` size each tick's prefill in milliseconds. Same open loop, 48
GiB store, 175 s measured; the first row of each rate is the table above (0.87 repeated);
"refused" counts the measured window, "in SLO" is of the requests served:

| sessions/s | serve options | served req/s | live sessions | TTFT p50 / p99 | per-token p50 / p99 | rows reused | refused | in SLO | in-SLO req/s |
|---|---|---|---|---|---|---|---|---|---|
| 0.43 | before | 1.49 | 12.4 | 177 / 1388 ms | 12.1 / 48.7 ms | 65.0% | 0 | 84.3% | 1.26 |
| 0.43 | park | 1.49 | 12.5 | 193 / 1342 ms | 13.0 / 41.0 ms | 71.1% | 0 | 86.6% | 1.29 |
| 0.87 | before | 1.86 | 68.2 | 21.6 / 32.5 s | 50.7 / 78.2 ms | 17.1% | 0 | 0% | 0 |
| 0.87 | park | 2.33 | 68.8 | 19.1 / 30.3 s | 41.7 / 58.3 ms | 69.3% | 0 | 0.7% | 0.02 |
| 0.87 | park, shed 4 | 1.99 | 30.5 | 1059 / 3592 ms | 41.8 / 62.2 ms | 70.3% | 19% | 22% | 0.43 |
| 0.87 | park, shed 2 | 1.95 | 27.1 | 440 / 2369 ms | 37.7 / 58.7 ms | 69.1% | 22% | 54% | 1.05 |
| 0.87 | park, shed 2, SLO 500 / 50 ms | 1.62 | 15.9 | 327 / 3692 ms | 17.0 / 27.0 ms | 68.9% | 28% | 64% | 1.03 |
| 0.87 | park, shed 1 | 1.67 | 17.8 | 220 / 1318 ms | 19.3 / 41.4 ms | 68.1% | 26% | 83% | 1.39 |
| 0.87 | park, shed 1, SLO 500 / 50 ms | 1.19 | 9.6 | 235 / 1494 ms | 10.0 / 15.4 ms | 66.2% | 37% | 79% | 0.95 |
| 0.43 | park, chunk programs with tiles without padding | 1.54 | 11.8 | 121 / 817 ms | 11.0 / 28.5 ms | 71.4% | 0 | 95.2% | 1.47 |
| 0.87 | park, those programs | 2.70 | 65.0 | 15.2 / 28.1 s | 36.9 / 50.3 ms | 70.5% | 0 | 0.8% | 0.02 |
| 0.87 | park, shed 1, those programs | 1.81 | 18.0 | 172 / 967 ms | 17.4 / 31.8 ms | 69.4% | 24% | 93% | 1.69 |

At 0.87 sessions a second the mix offers more than the chip serves, so without shedding 58
requests are in flight on 18 slots and the latency is queue wait whatever the eviction costs;
parking alone raises what is served by 25% and the reuse from 17% to 69%. With shedding at
depth 1 the same offered load yields more in-SLO requests a second (1.39) than the uncongested
rate did (1.29): a quarter of the requests are turned away at arrival and 83% of the rest are
inside the SLO, at a 220 ms median TTFT. The SLO-sized prefill holds the per-token p99 at
27 ms and pays for it in TTFT p99; with depth 1 it turns more requests away (37%) and yields
less in-SLO traffic (0.95), so at depth 1 the queue bound alone is the setting. Device time at 2 requests a second of this mix: decode steps 0.43 s a second,
prefill 0.28 (3.6 K new rows a second), saves and loads 0.15.

The last three rows are the same runs on the set rebuilt with the chunk changes below (bf16
scores and rows, tiles without padding): the uncongested rate goes from 86.6% to 95.2% in SLO
with the TTFT p99 at 817 ms, and under overload with the queue bound at 1 the chip serves
1.69 in-SLO requests a second (1.39) with 93% of what it admits inside the SLO. Without the
bound the faster prefill only serves more of the queue (2.70 requests a second) late.

A save does not need to hold the tick: a program that runs in 0.31 ms alone completes in
1.74 ms while a 128 MiB download is in flight (the download takes 45 ms either way). Letting
the save's download finish behind the following launches needs its 382 MB of device memory
beside the widest launch's temporaries; not done.

**Cache-write kernels** (`put_rows` with and without live flags, `put_run`, `put_slot`, both
cache geometries, 20 slots x 12 K): each against the plain statement of its own operands,
0 ppm in all eight check programs. `put_rows` writes a decode row's scales as well (below).

**Roofline of this set** (W8A8, 20 slots x 12 K; every time taken in a process started on an
idle device, see §8). Bound = the bytes a step has to fetch at the datasheet 1638 GB/s plus its
multiply-adds at the measured int8 rate (0.63e15 per second). Bytes: dense projections of the
30 layers 1645 MB, head table 738 MB, one expert block 5.95 MB (128 per layer, 22.8 GB in all),
one slot's cache as a row needs it at the 8 K bucket 189 MB (5 full layers of 16.8 MB, the live
half of 25 rings of 8.4 MB).

One-row decode step, each row the drop when the part is removed from the program:

| part | measured | bound | ratio |
|---|---|---|---|
| attention: q/o projections, scores, softmax, values | 0.63 ms | 0.61 ms | 1.0 |
| dense MLP | 0.45 ms | 0.33 ms | 1.4 |
| routed experts, 8 per layer | 1.32 ms | 0.87 ms | 1.5 |
| output head, int8, 262144 rows | 0.52 ms | 0.45 ms | 1.2 |
| the step with those four removed: embedding, norms, router, k/v projections, cache write, launch | 1.33 ms | 0.38 ms | 3.5 |
| whole step | 4.40 ms | 2.45 ms | 1.8 |

Of the last row's 1.33 ms the cache write (quantize, row put, scale put) is 0.41 ms. The rest is
about ten norms, the router and two small projections per layer at 1 to 3 us each: per-operation
cost, not bytes.

16-row decode step, the same token in every row (so 8 experts per layer):

| part | measured | bound | ratio |
|---|---|---|---|
| attention | 3.77 ms | 2.33 ms | 1.6 |
| routed experts | 2.17 ms | 0.87 ms | 2.5 |
| output head | 0.35 ms | 0.45 ms | 0.8 |
| dense MLP | 0.29 ms | 0.33 ms | 0.9 |
| the step with those four removed | 2.00 ms | 0.38 ms | 5 |
| whole step | 9.31 ms | 4.19 ms | 2.2 |

Attention reads each row's whole ring (294 MB a row, not the live 189 MB): against the bytes it
actually moves it is at 1.1. Removing the row put, the scale put or the whole cache write moves
the 16-row step by -0.3 to +0.7 ms, inside the spread between two separately compiled modules
of the same step (about 5%); the 3% between the generator's and the compiler's 16- and 20-row
steps is inside it too.

Served, every stream a different essay (one server, 45 s per width, per-token p50; the bound
takes the distinct experts of uniform routing, 29 / 52 / 82 / 93 per layer at 4 / 8 / 16 / 20
rows, which a real router stays under):

| streams | 1 | 4 | 8 | 16 | 20 |
|---|---|---|---|---|---|
| per token | 4.61 ms | 8.05 ms | 10.7 ms | 16.3 ms | 17.9 ms |
| tokens/s | 214 | 483 | 716 | 952 | 1068 |
| bound | 2.45 ms | 5.10 ms | 8.01 ms | 12.3 ms | 13.9 ms |
| ratio | 1.9 | 1.6 | 1.3 | 1.3 | 1.3 |

Different tokens cost 2.3 / 3.8 / 7.0 / 7.6 ms over the same-token step at 4 / 8 / 16 / 20
rows. The further expert blocks at the memory rate (3.6 us each) come to 2.3 / 4.7 / 8.1 /
9.2 ms under uniform routing: wide decode is bound by expert bytes and fetches them at the
roofline; what is left above the bound is the same-token table.
The 16- and 20-row steps through the grouped kernel with 4-row tiles, which computes only the
routed (row, expert) pairs where the routed kernel computes every row for every hit expert:
16.6 / 18.6 ms per token at 16 / 20 streams against 16.3 / 17.9 ms. The row work inside the
kernel is not what the step waits for; the routed kernel stays.

Prefill chunk (one launch; a chunk of 128 rows or more hits every expert of every layer):

| chunk rows | 128 | 256 | 512 | 1024 |
|---|---|---|---|---|
| measured, 64-row tiles, f32 scores and expert rows | 33.2 ms | 39.7 ms | 53.9 ms | 78.0 ms |
| bf16 scores and expert rows, padded tiles sized by chunk width (below) | 22.7 ms | 31.5 ms | 44.6 ms | 67.6 ms |
| measured now: tiles without padding, 256 rows; run write shifted by gather (below) | 19.5 ms | 24.7 ms | 34.3 ms | 50.5 ms |
| bound: 24.7 GB fetched + 4.8 us of multiply-adds a row | 15.7 ms | 16.3 ms | 17.5 ms | 20.0 ms |
| ratio now | 1.2 | 1.5 | 2.0 | 2.5 |

The paragraphs below were measured on the first row's programs.

A 1024-row chunk: experts about 45 ms (13.9 ms is the 128 x 30 block fetches at the memory
rate), attention about 19 ms, the rest 14 ms. With one expert a tile and each expert's last
tile padded, tiles of 64 / 128 / 256 rows take 80.1 / 85.2 / 105.4 ms and tiles of 16 / 32
rows 92.1 / 82.7 ms. What that follows is taken apart under "Tiles without padding" below: the
padding rows' transfers and a multiply cost per step, not element-wise work. A chunk costs its
width, not its rows: 128 tokens through the 1024-row program take 82 ms.

The graph operations around that kernel, each timed alone 30 times (once per layer) at the
chunk's sizes (8192 pairs, 16384 tile rows):

| operation | per chunk |
|---|---|
| gather of the 8192 result rows (f32, 2816 wide) and their sum per row | 9.6 ms (10.7 ms with the routing weights applied) |
| gather of the tile rows from the chunk's int8 rows (16384 rows) | 3.8 ms |
| scatter of 8192 entries (pair order to tile slot) | 1.0 ms |
| count per expert: scatter-add 0.19 ms, one-hot sum 0.13 ms | |
| stable sort of the 8192 expert ids | 0.23 ms |

A row gather moves about 300 GB/s, a fifth of the memory rate, so the two gathers are 14 of the
chunk's 80 ms; the chunk with the sort, the scatters and the result gather replaced by fixed
slices takes 67.1 ms. The result gather is f32 because each expert's output is summed in f32;
bf16 rows would halve it and are a precision decision for the accuracy pass.

Sliding attention of a chunk scores every row against the whole 2048-row ring while 1024 keys
per row are live. Reading, per block of rows, only the ring rows that block can see (a wrapped
slice of window + block rows) leaves the chunk where it was: 80.4 ms with 256-row blocks
(1280 keys, 62% of the scores), 85.0 ms with 128-row blocks, against 80.1 ms. The chunk's
attention time does not follow its score count; the whole-ring read stays.

**Where a 1024-row chunk goes.** The same chunk from the generator (80.2 ms, 20 slots x 12 K,
8 K bucket), each row the chunk without the part, every program timed after an idle gap:

| removed | chunk | the part |
|---|---|---|
| attention read | 59.8 ms | 20.4 ms |
| attention read and experts | 12.1 ms | experts 47.7 ms |
| K/V quantization, ring write and scale write | 72.0 ms | 8.2 ms |
| ring write only | 75.4 ms | 4.8 ms |
| scale write only | 76.2 ms | 4.0 ms |
| dense MLP | 76.5 ms | 3.7 ms |

What is left with attention read and experts gone is 12.1 ms, most of it the cache write and
the MLP; the chunk's distance from its bound is the experts and the attention read. (The rows
do not add up exactly: a part's removal also removes what only it consumed.)

The attention read is two multiplies and the passes between them over the scores: 1.2e9 scores
a chunk, 4.7 GB as f32. Without scale, mask and softmax the chunk is 70.2 ms, so the multiplies
with the cache conversion are 10.4 ms and the passes 10.0 ms (the value-scale multiply alone
0.4 ms). It does not follow layout or blocking: scores kept in the multiply's own layout, no
transpose, 80.1 ms; scores taken 256 / 128 rows at a time 79.6 / 79.3 ms. It follows the bytes
of a score.

Two precision choices, each inside what the set already rounds to (int8 activations, an 8-bit
float cache, bf16 between blocks):

| 1024-row chunk | time |
|---|---|
| f32 scores, f32 expert rows | 80.2 ms |
| bf16 scores: the multiply's result, the scaled and masked score and `exp(s - max)` in bf16, the normalising sum accumulated in f32 | 74.1 ms |
| bf16 expert rows: each (row, expert) output rounded to bf16 before a row's experts are summed in f32 | 74.1 ms |
| both | 68.1 ms |

The scores are bf16 in the decode step as well as the chunk. The expert rows are rounded in
the chunk kernel only: a decode step gathers nothing, so the rounding buys it nothing (a
16-row step 9.59 to 9.60 ms with it, 9.54 ms without). Both are in the
reference statements, and the expert statement is told which kernel it states, so a kernel or
piece is still checked against a statement of its own arithmetic. The grouped kernel now takes
the routing weight before the activation is quantized, as the routed kernel and the statement
do, so its result gather carries no multiply. The seven prompts' tokens tell nothing about either choice: they leave
the f32 chunk's tokens at the same low-margin positions (token 14 to 26) where a re-blocking
of the same arithmetic does. Their accuracy belongs to the accuracy pass.

No effect, measured on the same chunk: the expert kernel's two per-expert scale vectors as one
block (80.2 ms); the ring write in blocks of 128 / 256 / 512 rows instead of 32 (79.9 / 79.8 /
79.9 ms).

**The run write's shift.** The ring write of a chunk cost 61 to 74 us a call (2 against 20
slots within 27 us, so in place) whatever its block width, and not in its kernel: 30 calls
take 2.22 ms, 2.19 ms with the body reduced to a block copy, 2.08 ms with 512-row blocks, and
the same with or without the transpose to the cache's layout (8 heads: 1.228 / 1.229 ms). It
was the graph operation that shifts the value block onto the cache's block grid, a dynamic
update-slice of 8-bit data:

| the shift, 30 calls of 2.1 MB | time |
|---|---|
| dynamic update-slice into a zero block | 1.226 ms |
| a static pad in its place (timing only) | 0.348 ms |
| none (timing only) | 0.345 ms |
| row gather of the values | 0.554 ms |

The run write shifts with the gather: 7 us a call instead of 29. (A kernel that takes the
unshifted values as one block and slices them itself does not compile: the device compiler
cannot prove a dynamic row offset aligned.)

What a chunk's cache write costs now, one of K / V of a sliding layer on the 8-bit float cache
(30 rounds): the run write with its shift 25 us, the quantization (bf16 to 8-bit float with a
scale per row and head) 20 us, the scale write 9 us; over a chunk's 60 writes 3.2 ms.

Measured and not adopted: the attention result normalised instead of its weights (values
scaled before the multiply, the result divided by the sum). With the sum still a separate
reduction the 1024-row chunk is unchanged (51.3 against 51.2 ms on the programs below); with
the sum riding the value multiply as a column of ones it is 49.6 ms. The one pass that can be
removed is the sum's read of the scores, 3% of the chunk, for another change of rounding.

**Tiles without padding.** The grouped kernel gave every expert its own tiles, the last one
padded: `rows x 8 / G + 128` tiles of G rows. Bodies of that kernel in the 1024-row chunk
(64-row tiles, bf16 scores and rows, generator programs):

| kernel body | chunk | the part |
|---|---|---|
| whole | 68.0 ms | |
| every operand touched, no row work | 57.1 ms | row work 10.9 ms |
| the two multiplies and bare conversions | 66.0 ms | multiplies 8.9 ms |
| no GELU | 67.1 ms | 0.9 ms |
| no requantization of the activation | 66.4 ms | 1.6 ms |
| no output scaling | 67.9 ms | 0.1 ms |

The row work is the multiplies, and they cost by the step more than by the row: with 32-row
tiles the body without row work is 2.5 ms faster and the whole kernel 2.6 ms slower, about
1.5 us a step for an expert's 5.95 MB passing through the matrix unit. The body without row
work follows the tile rows, padding included: 54.6 / 57.1 / 67.2 / 86.1 ms at 32 / 64 / 128 /
256-row tiles. Moving the rows with no expert at all (30 rounds; each column adds a stage and
ends in a reduction that reads its result):

| layout of 8192 pairs | gather of the tile rows | + a kernel copying each tile to a bf16 block | + gather of the result rows |
|---|---|---|---|
| 256 tiles of 64 rows, half padding | 4.6 ms | 12.9 ms | 16.6 ms |
| 160 tiles of 256 rows, four fifths padding | 15.4 ms | 34.5 ms | 38.9 ms |
| 128 tiles of 64 rows, no padding | 2.4 ms | 4.7 ms | 8.9 ms |

Padding was moved like real rows: 7.7 ms of a chunk. The kernel now cuts its tiles from the
expert-sorted pairs with no padding, `rows x 8 / G` of them. A grid step is one (tile, expert)
crossing, in pair order, at most tiles + 127: consecutive steps name the same tile or the same
expert block, so each is fetched once and a tile is written once; a step applies its expert to
the whole tile and keeps the rows that are that expert's. Per row the arithmetic is unchanged:
the seven prompts' tokens are identical at every tile width, and the kernel reads 0 ppm
against its statement. One chunk, generator programs:

| chunk rows | padded tiles | 16 | 32 | 64 | 128 | 256 | 512 |
|---|---|---|---|---|---|---|---|
| 128 | 24.9 ms (16 rows) | 24.9 | | 22.4 | | 21.6 | |
| 256 | | | | 28.5 | | 27.0 | |
| 512 | | | | 40.0 | | 37.4 | |
| 1024 | 68.0 ms (64 rows) | | 63.6 | 56.0 | 52.5 | 51.2 | 54.5 |

Wide tiles are fewer steps and fewer transfers, until a step's row work outgrows them. The
compiler asks for 256-row tiles in every launch (fewer for a launch with fewer pairs).

**The compiler's set with all of it** (bf16 scores, bf16 expert rows in the chunk kernel,
tiles without padding at 256 rows, the run write's gather shift; both sets rebuilt): 155 check
programs on the chip (every kernel and piece at decode 1 / 4 / 16, chunks of 128 / 512 / 1024
rows, one mixed launch), largest deviation 0 ppm.

| chunk rows | 128 | 256 | 512 | 1024 |
|---|---|---|---|---|
| f32 scores and rows, 64-row padded tiles | 33.2 ms | 39.7 ms | 53.9 ms | 78.0 ms |
| bf16 scores and rows, padded tiles sized by width | 22.7 ms | 31.5 ms | 44.6 ms | 67.6 ms |
| tiles without padding, gather shift | 19.5 ms | 24.7 ms | 34.3 ms | 50.5 ms |

Decode step, 20 slots x 12 K, same token in every row, row 100 / row 11888, against the
f32-score programs timed in alternation (the chunk changes do not touch it):

| rows | f32 scores | now |
|---|---|---|
| 1 | 4.45 / 4.43 ms | 4.42 / 4.40 ms |
| 4 | 5.79 / 5.93 ms | 5.80 / 5.93 ms |
| 8 | 6.86 / 7.09 ms | 6.76 / 7.00 ms |
| 16 | 9.33 / 10.01 ms | 9.56 / 9.91 ms |
| 20 | 10.26 / 10.75 ms | 10.38 / 10.77 ms |

The 2% at row 100 of the 16- and 20-row steps is the open difference between the two
emitters noted above, not the scores: deep in the context the 16-row step is the faster one.

Served, 18 slots x 16 K:

| | f32, 64-row tiles | bf16 scores and rows | tiles without padding |
|---|---|---|---|
| 15.4 K conversation, first turn to first token | 1213 ms | 1066 ms | 795 ms |
| its follow-up turns | 31 to 32 ms | 25 ms | 21 ms |
| first question on a 10.4 K prompt | | 736 ms | 550 ms |
| seven more questions on it, 10.4 K rows reused, all correct | | 24 ms | 20 ms |
| one stream, per token p50 / p95 | | 4.56 / 4.60 ms | 4.57 / 4.62 ms |
| sixteen streams of different text, per token p50 / p95 | 18.1 ms | 16.4 / 17.6 ms | 16.3 / 17.4 ms |

#### Decode operation timings

With attention, dense MLP, experts and head removed, a decode
step still took 1.35 ms at 1 row and 2.03 ms at 16 rows (generator programs, 20 slots x 12 K,
row 100). Removing one more part at a time:

| removed as well | 1 row | 16 rows |
|---|---|---|
| router | -0.33 ms | -0.21 ms |
| norms (weight multiply kept) | -0.22 ms | -0.11 ms |
| key/value path: quantize, row write, scale write | -0.44 ms | -1.30 ms |
| all three: embedding, projections of k/v and the launch | 0.51 ms left | 0.42 ms left |

The 16-row key/value path, each part timed alone 30 times (once per layer), 16 rows, 8-bit
cache `[20, 16, 2048, 256]`:

| form | 30 calls |
|---|---|
| `put_rows` (rows only) | 1.042 ms |
| `put_rows` and the scales as 16 dynamic update-slices in the graph | 1.931 ms |
| `put_rows` writing the scales in the same grid step (cache block 32 rows, scale block 128 columns) | 1.053 ms |
| the same with a one-column mask instead of a full-block one | 1.048 ms |

A row's scales as 16 graph updates cost 30 us a layer; inside the kernel they cost nothing.
`put_rows` now takes `(cache, scales, wp, val, sval, live)` and returns both, aliased in place;
the graph's scale write is gone from decode and mixed launches (a chunk keeps its run form).

Few-row graph operations cost by count, not bytes. 60 linears 2816 x 2816 (int8 weight,
quantize, product, rescale), chained:

| rows | graph | one kernel | graph, norm before each | one kernel, norm before each |
|---|---|---|---|---|
| 1 | 393 us | 332 us | 465 us | 332 us |
| 2 | 352 us | 327 us | 366 us | 346 us |
| 4 | 342 us | 338 us | 363 us | 348 us |
| 16 | 333 us | 334 us | 348 us | 342 us |

30 routers (norm, 128 x 2816 product, softmax, top 8, renormalise), chained: 464 / 299 / 310 /
322 us at 1 / 2 / 4 / 16 rows; with the top 8 taken by rank instead of `top_k` (same values
and ids, ties included) 388 / 253 / 251 / 312 us; without any selection 349 / 215 / 215 /
204 us. A single row runs its graph operations at about half the speed of two.

Two changes follow. Below 4 rows a linear is one kernel, `lin8` (quantize, int8 product,
rescale, bf16 out); its statement is the plain linear rounded to bf16 (`linear_i8_rounded`:
compared with the unrounded graph it reads 264 to 283 ppm mean and nothing beyond one ulp, see
§8). And a one-row decode step carries its row twice through the layers: everything but the
cache write, attention and the experts runs on two identical rows; those three and the head
take the first. Selection by rank was not adopted: with the twin it saves about 0.05 ms a step.

143 check programs on the chip (8 of `lin8`, `put_rows` with scales), largest deviation 0 ppm.
Decode step, 20 slots x 12 K, same token in every row, row 100 / row 11888, each column a
separate set:

| rows | before | scales in `put_rows` | and `lin8`, twin row |
|---|---|---|---|
| 1 | 4.42 / 4.40 ms | 4.53 / 4.41 ms | 4.17 / 4.20 ms |
| 4 | 5.80 / 5.93 ms | 5.59 / 5.73 ms | 5.62 / 5.77 ms |
| 8 | 6.76 / 7.00 ms | 6.40 / 6.64 ms | 6.43 / 6.67 ms |
| 16 | 9.56 / 9.91 ms | 8.63 / 9.07 ms | 8.67 / 9.10 ms |
| 20 | 10.38 / 10.77 ms | 9.79 / 10.35 ms | 9.84 / 10.39 ms |

Against the bounds of the roofline table: 1 row 4.17 against 2.45 ms (1.7, was 1.8), 16 rows
8.67 against 4.19 ms (2.1, was 2.3). Chunks are unchanged (1024 rows: 50.3 to 52.4 ms).

Served, 18 slots x 16 K, the same passes as above:

| | before | now |
|---|---|---|
| 15.4 K conversation, first turn / follow-ups | 795 / 21 ms | 794 / 21 ms |
| first question on a 10.4 K prompt / seven reuses | 550 / 20 ms | 550 / 19 to 22 ms |
| one stream, per token p50 / p95 | 4.57 / 4.62 ms | 4.17 to 4.21 / 4.30 to 4.36 ms |
| four streams, p50 / p95 | | 7.86 to 7.93 / 8.39 to 8.48 ms |
| sixteen streams of different text, p50 / p95 | 16.3 / 17.4 ms | 15.99 to 16.23 / 17.04 to 17.16 ms |

Sixteen streams of different text gain little: that step is bound by the further expert
blocks it fetches (see the served table under "Roofline of this set").

**A chunk's attention as one kernel** (measured, not yet in the compiler). Online softmax in
f32 with the scores kept on chip: grid (kv head, query block, key block), keys and values
converted from 8-bit float in the kernel, key and value scales applied to scores and weights,
key blocks past every row's reach neither fetched nor computed. Equal to `attend_run` on the
host to 4e-7 (f32, full, window and wrapped-ring masks). 30 calls chained at the 1024-row
chunk's shapes, 20 slots:

| layer, form | 30 calls |
|---|---|
| sliding (8 kv heads, hd 256, ring 2048), graph statement | 5.96 ms |
| sliding, kernel, query x key blocks 256 x 1024 / 1024 x 1024 / 512 x 512 / 128 x 512 / 256 x 256 | 6.31 / 5.93 / 6.98 / 9.11 / 16.3 ms |
| sliding, 256 x 1024: bf16 cache / bf16 exp / no mask / all three (timing only) | 6.13 / 6.29 / 6.08 / 5.98 ms |
| sliding, positions from the run's start, only the ring blocks a query block reaches: 256 x 1024 / 256 x 512 / 256 x 256 | 6.79 / 8.31 / 11.6 ms |
| full (2 kv heads, hd 512, 8192 rows read), chunk at position 4000, graph | 39.6 ms |
| full, kernel, 256 x 1024 / 512 x 1024 | 13.2 / 13.9 ms |
| full, chunk at position 0: graph / kernel | 39.6 / 5.1 ms |

A sliding layer's attention is bound by element-wise work on its scores, kernel or graph
(0.2 ms a call against 0.04 ms of multiplies): neither the 8-bit conversion, the exponential's
type nor the mask moves it, and smaller key blocks add a cost per step that outweighs the
blocks skipped. A full layer's graph form reads all 8192 rows for every query; the kernel reads
only the rows at or before each block's last position. Per 1024-row chunk at mid-context that
is about 4.4 ms (9%), more near the start of a prompt. Next step: the kernel for full layers,
with a statement of its own blockwise arithmetic; sliding layers stay as they are.

### Dense 3 B-parameter decoder, bf16, against the peer

32 slots × 2 K, decode rungs 1/8/32 each at context buckets 256/512/1024/1536/2048, prefill
buckets 128 and 1024. Same client, same cells, same chip, one server at a time; peer 0.34 with
`--max-model-len 2048 --max-num-seqs 32`. One run per cell.

| input | concurrency | plow tok/s | peer tok/s | ratio | plow TTFT / TPOT | peer TTFT / TPOT |
|---|---|---|---|---|---|---|
| 128 | 1 | 164.0 | 162.1 | 1.01× | 8.9 / 6.08 ms | 27.4 / 6.00 ms |
| 128 | 8 | 1190 | 1237 | 0.96× | 24.2 / 6.56 ms | 35.7 / 6.22 ms |
| 128 | 32 | 3501 | 3276 | 1.07× | 72.5 / 8.42 ms | 101.7 / 9.02 ms |
| 1024 | 8 | 778 | 1029 | 0.76× | 130.8 / 9.28 ms | 86.7 / 7.13 ms |

Context buckets are what closed the gap: with attention reading the whole 2 K capacity the same
set served 2064 tok/s at 32 streams (0.63×). Open: prefill throughput at long prompts and the
8-stream step.

## 7. Peer on this chip

The peer TPU serving stack (0.34) does not load this 8-bit checkpoint: its loader fails placing
the 8-bit float arrays on the device. The bf16 form needs 51.6 GB and does not fit. There is no
peer number for this model on one v6e.

## 8. Pitfalls

- The serve layer for slot engines ignored the mux's per-tick prefill row budget outside
  round-robin co-scheduling, so `--pf-interleave` had no effect and every chunk ran at the
  widest bucket ahead of live streams. `PLOW_TICK_TRACE` showed it (80 ms launch + decode).
- Device steps run slow for about a minute after a compile session on the same host: a one-row
  decode step took 6.5 ms right after compiling ten programs and 4.4 ms seventy seconds later,
  same files; steps of 16 rows and more were unaffected. Time a program only after the host has
  been quiet, or discard the first pass. Loaded-but-unused programs do not slow a set (28
  programs against 20: same step times).
- The same slow state follows process churn. Processes that each load the 23.57 GiB of weights,
  started one right after another: the first one or two time the one-row step at 4.4 ms, the
  following ones at 6.0 to 6.9 ms, the same executable; four idle minutes restore 4.4 ms. One
  long-lived server does not drift: one stream decoded for six minutes holds 4.57 ms per token
  (p95 4.62 ms) in every 15 s window. Compare programs inside one process, or leave the device
  idle between processes; a step time from the third process in a row is not a measurement.
- A conversion to bf16 and straight back to f32 in the graph does not round: the compiler
  removes the pair. 720766 of 720896 values came back unrounded; the same pair inside a kernel
  rounds every one, to nearest even, exactly as the graph's `reduce_precision(8, 7)` does. A
  reference statement that rounds a value it keeps in f32 must say so with `reduce_precision`;
  written as the conversion pair, the expert statement stopped matching its kernels (160 ppm
  mean) once they rounded each expert's rows. The same holds for a kernel's bf16 result read
  back as f32: the one-kernel linear against the plain linear read 264 to 283 ppm mean, none
  beyond one ulp, until the statement rounded with `reduce_precision`.
- Two graphs that are the same arithmetic but not the same operations do not round alike on
  the device. The emitted attention with a finite start value for its maximum, where the
  reference has minus infinity, left every result within one bf16 step of the reference but a
  third of them on the neighbouring value (333 to 435 ppm mean); with the same start value the
  two are one computation and the check reads 0.
- A dynamic update-slice of 8-bit data moves about 70 GB/s (29 us for 2.1 MB); a row gather of
  the same bytes is four times faster, and a transpose of them costs nothing measurable. Shift
  8-bit blocks with a gather.
- A kernel cannot place one row at a dynamic, unaligned position by itself: a dynamic row
  slice in VMEM fails to compile (the alignment cannot be proven), and a DMA into an 8-bit HBM
  array needs a row offset that is a multiple of the 32-row tile. Write the whole aligned
  block, with the row selected by mask, as `put_rows` does.
- Padding is not free in a kernel's block layout: a padded tile row is gathered, transferred in
  and transferred out like a real one (about 1.2 us a row over a chunk's 30 layers).
- PJRT function-table indices come from header offsets, never from counting declarations.
- The vendor library must stay mapped for the life of the process.
- A bf16 form of a model larger than usable HBM does not load; check §3.3 of the design before
  planning a precision.
