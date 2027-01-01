# Gemma 4 26B FP8 on one Trainium2 chip: decode blocks against the roofline

Kernel experiments on a trn2.48xlarge, NKI 0.8.1, neuronx-cc 2.29, 8 separate cores per chip. Random weights in the
checkpoint's shapes, FP8 KV with one scale per token and head, every output compared with NumPy. These are standalone
kernels: plow does not emit them yet.

Ceiling: 2818 GB/s per chip (8 cores streaming BF16 weights together, mean). Datasheet: 2900.

## Against plow on one H100

The baseline for this work is plow's own FP8 recipe on one H100 SXM5 (`sm90a-h100-tp1-fp8`): same checkpoint, FP8 KV, raw
decode steps with no server on either side. H100 figures are `step_bench --spread` at a 1,024-token context, from
[gemma26b-h100-20261023](../gemma26b-h100-20261023/comparison.md) up to 16 rows and from commit `5f129e2f0` above.

| Rows | H100 ms | Trainium2 ms | Trainium2 speed vs H100 |
|---|---|---|---|
| 1 | 4.32 | **3.74** | 1.16x |
| 4 | 5.68 | not measured | |
| 8 | 6.63 | not measured | |
| 16 | 8.58 | not measured | |
| 32 | **11.12** | 16.74 / 17.68 | 0.66x / 0.63x |
| 64 | 14.91 | not measured | |
| 128 | 20.66 | not measured | |

Limits of this table: the Trainium2 programs hold 2,048 positions in the global cache, and read all of them. The H100 numbers
come from `plowrt`, the Trainium2 ones from a host script with prototype kernels. Neither uses speculative decoding,
which the H100 recipe serves with. The H100 packet passed the recipe's FP32 gates; Trainium2 has only the token agreement below.

Prefill on the H100 takes 14.2 ms for 128 tokens, 25.5 for 1,024 and 76.2 for 4,096. There is no whole-model prefill on
Trainium2 to set against it yet.

## Whole model on one chip

All 30 layers, embedding, head, token exchange and KV writes, 8 cores, prototype kernels driven from a host script
(plowrt runs the earlier 1-row program, below). Real prompts of 24 to 1841 tokens, 2,048-position global cache, steps queued back to back, host clock, first launch excluded:

| Rows | Experts split by | ms per step | tokens/s |
|---|---|---|---|
| 1 | chip half | 9.24 | 108 |
| 1 | HBM stack | **3.74** | 267 |
| 32 | chip half | **16.74** | 1910 |
| 32 | HBM stack | 17.68 | 1810 |

Each pair ran in alternation on one chip; the 1-row pair was repeated on a second chip with the same result. The two
stack-split programs run in one process from one copy of the weights, at no measurable cost to switch, so sharing costs
0.9 ms per 32-row step and saves 25 GB per chip.

Left out of these times: positions and write indices were on the device before the clock started, and there is no prefill and
no server. Generating 96 tokens from a cold start averages 4.8 to 6.9 ms per step at 1 row.

Against the FP32 reference with the reference's tokens fed in, top-1 agrees on 382 of 384 tokens at 1 row and 98.9% of 3072
at 32. Hugging Face in BF16 agrees on 98.2% of the same 32-row tokens.

HBM: at most 8.24 GB per stack for the weights and 1.36 for both programs' KV, of 23.5 usable.

One sliding layer at 1 row, traced, microseconds (two exchanges before the second became one all-reduce):

| Phase | Time | HBM floor | Tensor floor |
|---|---|---|---|
| Norms | 16.3 | 0 | 7.3 |
| Attention | 19.3 | 16.3 | 9.1 |
| Router, dense MLP, experts | 35.1 | 32.8 | 20.0 |
| Exchange 1 | 12.8 | 0 | 0 |
| Exchange 2 | 22.0, then 12.8 | 0 | 0 |

The exchanges between cores are the largest gap. At 32 rows the expert loads bind, at 272 GB/s per core against 320 for the
split by half.

The 32-row program is two executables of 15 layers. As one it takes 25.8 ms: between 296000 and 356000 instructions the
compiler switches to a coarser dependency graph.

### From plowrt

`plowrt` runs the earlier 1-row program (experts split by chip half) from `packet.json` alone, with no Python, and loads its
30 GB in 2.8 s. Checked with the `neuron_decode` example from saved prompt caches, 96 greedy tokens, 2,048-position cache:

| First position decoded | Tokens equal to FP32 before the first difference | ms per step, one queued ahead | ms per step, waiting for each |
|---|---|---|---|
| 587 | 64 | 9.25 | 9.76 |
| 29 | 96 of 96 | 9.25 | 9.72 |
| 287 | 96 of 96 | 9.24 | 9.69 |
| 1487 | 44 | 9.24 | 9.76 |

Both orders give the same tokens. The same program from the host script takes 9.24 ms. The 3.74 ms program is not in a packet
yet, and the engine has no prefill, one row and greedy sampling only.

### vLLM-Neuron, for reference

vLLM-Neuron 0.32 on one chip of the same node, 1024-token prompts, 1 request at a time: 13.1 to 14.1 ms per output token.
It serves the original model with **BF16 weights and BF16 KV**, twice the bytes of FP8, and its figure comes through a
server. It is a reference point, not a like-for-like comparison.

The Gemma 4 support we ran (pull request 306) lists FP8 weights as not implemented and refuses an FP8 KV cache with
prefix caching, so BF16 is the only precision it offers for this model. A later comparison through one client stays FP8
against BF16.

## Where the data sits

HBM is NUMA (docs/bringup/isa/trn2.md, section 1): with the chip busy a core reads its own stack at 300 to 352 GB/s and the
other stack of its half at 108. At 1 row half of the cores were reading routed experts from the other stack. Splitting every
expert over the four stacks, 176 of 704 hidden features each, keeps every read local: five chained sliding layers go from
1134 to 774 us at 1 row, same accuracy.

## KV in host memory

Each chip has a PCIe Gen4 x8 link, shared by pairs of chips: 13.9 GB/s to the device and 14.3 back.

| One sequence | FP8 KV | Park | Restore |
|---|---|---|---|
| 4K | 147 MB | 10.6 ms | 11.1 ms |
| 32K | 440 MB | 31.4 ms | 32.7 ms |
| 128K | 1447 MB | 102 ms | 105 ms |

Restoring slows a decode step on the same chip by under 2%, parking by 12 to 25%. Reading the KV of 128 sequences at 4K from
the host would take 1.35 s per step, so host memory holds only idle sequences.

## Kernels, all 8 cores running

| Kernel | Rows | Time per core | GB/s per core | Share of ceiling |
|---|---|---|---|---|
| Output head + top 8, 32768 x 2816 BF16 | 1 / 128 | 498 / 520 us | 370 / 355 | 105% / 101% |
| FP8 weight stream, BF16 rows | 32 / 128 | | 316 / 255 | 90% / 72% |
| One expert, BF16 rows | 1 / 32 / 128 | 19.4 / 19.5 / 28.8 us | 307 / 305 / 207 | 87% / 87% / 59% |
| One expert, FP8 rows into gate/up | 128 | 21.0 us | 283 | 80% |
| Sliding attention, one head of one sequence, 1152 rows | 2 queries | 2.06 us | 286 | 81% |
| Global attention, one head of one sequence, 4K context | 8 queries | 19.2 us | 219 | 62% |
| Global attention, one head of one sequence, 16K context | 8 queries | 65.1 us | 258 | 73% |

One core alone: router top 8 with renormalised weights 1.4 to 2.6 us; an expert chosen by a run-time id loads within 2% of
a fixed address; a BF16 128 x 128 transpose 120 ns. All-reduce over 8 cores: 10.3 us at 1 row, 28.8 us at 128.
A queued launch costs about 20 us on top of its work.

## One whole sliding layer, real weights

One core, 32 sequences at positions 608 to 639 of a real prompt: norms, RoPE, attention, router, all 128 experts and the
dense MLP. Reference: HF model code in FP32 on the dequantised FP8 checkpoint, itself within 0.9997 cosine of the original
BF16 model's layer outputs. The current token's own key and value are used, but not yet written to the cache.

| Layer | Output cosine | Output RMS error | Same experts, of 8 | Time |
|---|---|---|---|---|
| 0 | 0.99999 | 0.4% | 8.00 | 3.81 ms |
| 1 | 0.99997 | 0.8% | 7.94 | 3.80 ms |
| 2 | 0.99998 | 0.7% | 7.94 | 3.80 ms |
| 3 | 0.99998 | 0.6% | 7.97 | 3.80 ms |
| 4 | 0.99999 | 0.4% | 8.00 | 3.80 ms |

Split over 8 cores (one KV head and 16 experts each, two all-reduces), layer 0 gives the same output at 32 rows and
0.999997 at 1 row, and all cores end with identical values.

Layers 0 to 4 in one program, each fed by the one before, on 8 cores (host clock, launch included):

| Exchange | Rows | 5 layers | Output cosine after layer 4 |
|---|---|---|---|
| none (timing only) | 32 | 2.53 ms | |
| FP32 | 32 | 3.60 ms | 0.99995 |
| BF16 | 32 | 3.04 ms | 0.99995 |
| BF16, second exchange in two parts | 32 | 2.94 ms | 0.99995 |
| FP32 | 1 | 2.41 ms | 0.99999 |
| BF16 in two parts, routed experts only | 1 | 1.18 to 1.26 ms | 0.99999 |

With routed experts one layer alone takes 0.42 ms and each further layer about 0.21 ms. Each half of the chip keeps half
of every expert's hidden features, so the 8 routed experts are 16 pieces, 2 per core. A core reads its own HBM stack at
365 GB/s and the other stack of its half at 200 to 207; the runtime refuses addresses in the other half.

## KV writes and embedding

| Operation | One core | Check |
|---|---|---|
| Append K, V and the V scale, 1 / 32 / 128 rows | 3.3 / 4.4 / 4.9 us | every byte; skipped rows write nothing |
| Turn a full K block into its transposed FP8 form | 3.5 us | exact |
| Embedding rows from a row-major table, 1 / 128 rows | 3.4 / 5.9 us | below 1e-7 |

Steps queued back to back read the rows the previous step wrote. None of this is inside the full layer yet.

## Global layer

Layer 5 with real weights and real KV at 640 tokens, on 8 cores: output cosine 0.99999 at 32 rows, 7.97 of 8 experts the
same, all cores identical. Each KV head's rows are split over 4 cores. Attention and each further whole layer in a chain,
microseconds, all 128 experts read at every row count; contexts above 640 use random KV and were checked against FP64:

| Rows | Whole layer, 640 | Attention, 640 | 4K | 16K | 64K |
|---|---|---|---|---|---|
| 1 | 428 | 71 | 63 | 76 | 130 |
| 8 | 489 | 82 | 105 | 194 | 709 to 757 |
| 32 | 561 to 586 | 139 | 246 | 564 | 4462 |

64K at 8 and 32 rows is slower than its KV bytes explain, and the cause is not known.

Attention scores are at most 32.1 in all 30 layers, because q and k are normalised and their gains are constants. `exp` in
FP32 therefore needs no max. Without it, 5 sliding layers at 32 rows take 2.86 ms instead of 2.90 (mean of 4 chips, both
versions on each chip) with the same accuracy.

## Prefill and mixed steps, sliding layer, 8 cores

| Kernel | 128 rows | 512 rows | 1024 rows |
|---|---|---|---|
| Attention, per 128-token tile and KV head | 7.0 us | 7.0 us | 7.0 us |
| One expert, every row | 21.1 us | 70.7 us | 136.6 us |
| One expert, its own rows gathered, per block of 128 | | 26.5 us | 35.5 us |

Every row through every expert wins at 128 rows; gathering wins from 512. Several prompts share a chunk: changing one
prompt's cache changed no bit of the others. Kernel sums put prefill near 11600, 27000 and 32000 tokens/s per chip at 128,
512 and 1024 rows. That leaves out norms, RoPE, KV quantising, the router and the exchanges; the layer as assembled gives
about 4400 at 128.

Sliding attention after FlashAttention's pipeline, per 128-row tile and KV head, 512-row chunk, real q, k and v. The error is
against FP32 and equals that of the FP8 cache alone (0.031) in both versions:

| | One core | All 8 cores |
|---|---|---|
| The kernel in the assembled prefill layer | 10.05 us | 10.43 us |
| Blocks outside the window skipped, PV behind QK, two tiles per instruction, row sum on Vector | 6.23 us | **6.95 us** |

It is not in the assembled layer yet, where this step is 37 of 1722 us at 512 rows. The experts are about 73%.

Prompt rows added to a 32-row decode step, everything except attention: 32 more rows cost 3% in the experts and 11% in
all; 96 more cost 45%.

## What changed a kernel

| Change | Before | After |
|---|---|---|
| Sliding attention: one softmax instruction covers 4 to 8 sequences (one core) | 4.4 us | 1.9 us |
| Expert at 128 rows: FP8 rows and double-rate gate/up (8 cores) | 28.8 us | 21.0 us |
| GEMM at 32 rows: 3 buffers of 4 tiles instead of 2 of 1 (one core, per weight column) | 2.4 us | 1.1 us |

## Projected decode step, 4K context

Sums of the kernel times above, not a measured step. Norms, RoPE, KV append and embedding are not included.
Batch 1 uses 1K context and assumes each global head's rows are split over 4 cores, which has not been run.

| Part | Batch 1 | Batch 128 |
|---|---|---|
| Experts | 0.58 ms | 10.1 ms |
| Sliding attention KV | 0.05 ms | 6.6 ms |
| Global attention KV | 0.02 ms | 3.1 ms |
| Attention and dense MLP weights | 0.65 ms | 0.8 ms |
| Output head | 0.50 ms | 0.5 ms |
| 61 all-reduces | 0.63 ms | 1.8 ms |
| **Sum** | **2.4 ms** | **22.8 ms** |
| Memory floor | 1.7 ms | 15.9 ms |
