# trn2 — AWS Trainium2 (NeuronCore-v3)

| | |
|---|---|
| `IsaLevel` | `IsaLevel::Trn2` (`crates/hwspec/src/isa.rs`), arch flag `trn2`, `compute_cap (3, 0)`, `nki.isa.nc_version.gen3`. `caps()` has no GPU instruction family; matrix dtypes fp16/bf16/fp8 |
| ISA table | `IsaLevel::Trn2.neuron()` = `NEURONCORE_V3` in `crates/hwspec/src/aws/isa.rs`: `matmul(a, b)` (is the pair legal, in which mode), `engines("<nki.isa name>")`, engine clocks and widths, tile limits |
| `GpuSpec` | `TRAINIUM2` in `crates/hwspec/src/aws/trn2.rs` (`--gpu trn2`). `shared_mem` is the usable SBUF, `l1_shared_total` the whole of it |
| Instances | trn2.3xlarge (1 chip), trn2.48xlarge and trn2u.48xlarge (16), UltraServer (64) |
| SKUs plow ships | none: no recipe or tuning record yet. `plowc` emits one thing, the decode step of Gemma 4 26B-A4B in FP8 (§ "The decode steps plowc emits"), and `plowrt` runs it with the `neuron` feature |

trn3 shares this programming model: read this file first, then [trn3.md](trn3.md) for what changes.

Every figure carries its kind of evidence:

| tag | meaning |
|---|---|
| `[vendor documented: …]` | AWS documentation, named in §11 |
| `[AWS measured: …]` | a device timing AWS recorded in its open kernel library (`aws-neuron/nki-library`). One kernel, one compiler version: a planning hint, not a ceiling |
| `[plow measured]` | timed on a trn2.48xlarge with neuronx-cc 2.29 |
| `[compiled in plow]` | compiled to a trn2 NEFF with neuronx-cc 2.29.40821, or run in the NKI CPU simulator. No device |
| `derived` | arithmetic on the rows above |
| `(v2)` | documented for NeuronCore-v2 only; later guides list just their differences |
| `(UNVERIFIED)` | no primary source: a hypothesis |

AWS publishes no machine encoding. `nki.isa` (`nisa`) is the lowest documented level; `nki.language`
is `nl` below.

## 1. Execution model

There are no threads, warps or blocks. One NeuronCore runs one program, written as tiles, and the
compiler turns it into one instruction stream per engine.

| quantity | trn2 | source |
|---|---|---|
| NeuronCores per chip | 8, independent | [vendor documented: chip page] |
| partitions | 128. A tile is `[P <= 128, F...]`: P is parallel lanes, F is time | [vendor documented: base guide] |
| sequencers | Tensor, Vector, Scalar, GpSimd, Sync; asynchronous, each in order, joined by hardware semaphores the compiler inserts | [vendor documented: base guide] |
| scalar registers | 64 x 32-bit per sequencer. neuronx-cc cannot spill them (`NCC_IGCA094`) | [vendor documented: `nki.isa.VirtualRegister`; compile-config troubleshooting] |
| SBUF | 28 MiB = 128 x 224 KiB, **of which 212,984 B per partition are usable** (16 KiB + 8 B reserved). Every engine reads it; software-managed, no cache | [vendor documented: trn2 guide; `nl.tile_size.sbuf_fmax_bytes`] |
| PSUM | 2 MiB = 128 x 16 KiB = 8 banks x 2 KiB per partition (512 FP32). Tensor's only destination | [vendor documented: trn2 guide, base guide] |
| HBM | 96 GiB, 4 stacks; 2.9 TB/s (chip page, instance table) or 3 TB/s (trn2 guide). hwspec uses 2.9 | the documents disagree |
| HBM share per core | 362 GB/s, or 151 B per Tensor clock | derived: 2.9 TB/s / 8 |
| DMA | 16 engines per core, 16 in-order queues each, served round robin. 368 GB/s per core (23 B/ns per engine); another page gives 27.2 GB/s per engine | [vendor documented: DMA bandwidth guide; DMA overview] the documents disagree |
| LNC | `LNC=2` pairs two cores that share an HBM stack into one logical core: two programs (`nl.program_id()`) in one NEFF. 1 and 2 are the only values | [vendor documented: LNC page] |
| chip to chip | NeuronLink-v3, 1280 GB/s per chip (chip page). EC2 table: 1024 GiB/s in the instance (4x4 torus) and 256 GiB/s across an UltraServer | the documents disagree on GB or GiB |
| HBM generation, bus width | not stated. hwspec: `MemKind::Hbm`, 4 x 1024 bits from the stack count | |

**HBM is NUMA.** Memory belongs to the stack of the core it was allocated for. Cores 0-1, 2-3, 4-5 and
6-7 each share a stack, and a core addresses only the two stacks of its half of the chip (cores 0-3 or
4-7). GB/s per core [plow measured: all 64 reader and owner pairs, then all 8 cores at once]:

| read from | one core alone | all 8 cores |
|---|---|---|
| own stack | 413 | 300 to 352 |
| other stack of the half | 214 | 108 |
| the other half | `NRT_INVALID` | |

The two cores of a stack share the link to the other one, so a chip reading only near memory gets 861
GB/s against 2473 in the same probe. Which core of the pair a tensor was allocated for does not matter.
`TileProgram::check` refuses a tensor its core cannot address.

Engines (elements per clock):

| engine | clock | width | reads and writes | job |
|---|---|---|---|---|
| Tensor | 2.4 GHz | 2x128 BF16/FP16 in, 4x128 FP8 in, 128 out | SBUF in, PSUM out | matmul, transpose |
| Vector | 0.96 GHz | 512 BF16/FP16, 256 other | SBUF, PSUM | reductions, two-tensor math, copies |
| Scalar | 1.2 GHz | 128 | SBUF, PSUM | nonlinear functions with scale and bias, copies |
| GpSimd | 1.2 GHz | 8 x 512-bit processors; no width stated | SBUF only | gather, top-k, masks, integer math |
| DMA | | §4 | any memory | copy, transpose, cast, reduce |

[vendor documented: trn2 guide "Compute Engine Specifications"; `nisa.tensor_copy` (GpSimd and PSUM)]

* Vector, Scalar and DMA compute in FP32 whatever the tile dtype, and convert on read and write at no
  cost. FP8 gets no extra Vector or Scalar width on trn2 [vendor documented: base guide, trn2 guide].
* Port conflicts: a Vector instruction with two SBUF inputs, or a wide-mode one with both sides in
  SBUF, blocks GpSimd's SBUF access for its whole length, and the reverse. Vector on PSUM does not.
  Vector and Scalar may use PSUM together unless they hit the same bank [vendor documented: trn2
  guide "Data Movement Updates"].

## 2. Matrix instructions

### `nisa.nc_matmul` (Tensor)

`dst[M, N] (PSUM) = stationary[K, M].T @ moving[K, N]`, K on the partition axis of both inputs.
It issues two instructions: LoadStationary (LS), then MultiplyMoving (MM).

| mode (`MatmulMode`) | operands | max tile M x K x N | MACs/clk | TFLOPS per core |
|---|---|---|---|---|
| `Standard` | BF16, FP16, FP8 in any mix; TF32 x TF32 | 128 x 128 x 512 | 16384 | 79 |
| `DoubleFp8` (`perf_mode=nisa.matmul_perf_mode.double_row`) | FP8 x FP8 | 128 x 256 x 512 | 32768 | 158 |
| `Fp32` | FP32 x FP32, TF32 x FP32 | 128 x 128 x 512 | 4096 | 20 |

[vendor documented: trn2 guide, `nc_matmul`]. MACs = 128 x K (FP32: a quarter) reproduce the stated
TFLOPS at 2.4 GHz within 2%. FP8 x BF16 and TF32 x FP32 are documented as legal; their rates are
inferred from the mode rules (UNVERIFIED).

Operand legality (ask `neuron().matmul(a, b)`):

| dtype | trn2 | note |
|---|---|---|
| `float8_e4m3` | yes | IEEE-style: max finite 240 |
| `float8_e5m2` | yes | mixes with `float8_e4m3`, also in `double_row` |
| `float8_e4m3fn` (OCP, max 448) | **no** | same bias; bytes `0x78..0x7E` are 256..448 there and inf/NaN here |
| `bfloat16`, `float16`, `tfloat32`, `float32` | yes | `float32`/`tfloat32` pair only with each other |
| int8 and other integers | **no** | no integer matmul on Tensor |
| MX (`*_x4`) | no | trn3 |

Operand rules [vendor documented: `nc_matmul`]:

| rule | detail |
|---|---|
| destination | PSUM, FP32, inside one bank per partition: N <= 512. At most 8 full results are live |
| `accumulate` | the first matmul into a PSUM tile overwrites (`False`), the rest add (`True`). K > 128 is a chain of them: a *matmul accumulation group* |
| free axes | up to 3 on `moving` and `dst`. Counts and strides of `moving` and `dst` may come from a register; `stationary` is fully static |
| `double_row` layout | split K in halves, stacked on the first free axis: `[128, 2, M]` and `[128, 2, N]`, K index `k = 128*h + p`. Pad an odd K with zeros |
| `double_row` excludes | column tiling, runtime-sized operands, transpose |
| row/column tiling | `tile_position`, `tile_size` in {32, 64, 128} run several small matmuls in parallel. NKI derives the real tile size from the stationary shape, so pass the same value |
| one-hot operand | `is_stationary_onezero` / `is_moving_onezero` promise values 0 or 1. An FP32 operand can then run up to twice as fast; other dtypes gain nothing |

* Transpose: `nisa.nc_transpose(engine=tensor)` up to 128 x 128, bit-accurate, SBUF to PSUM. FP8 input
  gives 16-bit PSUM output with a zero high byte. Vector transposes up to 32 x 32.
* Structured sparsity (4:16 up to 1:2) exists in hardware. No `nki.isa` argument exposes it.

### Cost model

| item | clocks | source |
|---|---|---|
| MM | `max(N, 64)` Tensor clocks: 512 for a full tile | [vendor documented: base guide "Performance Consideration"] (v2) |
| LS | `M / 4` Tensor clocks, in the background of the previous MM | same (v2) |
| full tile (N = 512) | 512 clocks = 213 ns | derived |
| small tile | passes under about 96 moving columns ran at half rate | [AWS measured: `grouped_conv2d_kernels.py`] |
| narrow `stationary` | M = 128 takes 27 ns at N = 1 or 32; **M = 88 takes 73 ns**, 64 takes 54. No difference at N = 128 (58 ns) | [plow measured] |
| FP32 against BF16 | 4x slower | documented, and [AWS measured: same file] |

Always issue M = 128. When a weight slice is narrower, pack the slices back to back and read each through
a 128-wide view at its own byte offset: 88-wide slices at an 88-byte step run at 27 ns, unaligned, and
the surplus result columns are ignored. K below 128 is not slower up to N = 32 [plow measured].

Two balances decide most kernels:

* **Weights from HBM (decode).** At 151 B per Tensor clock a 128 x 128 weight tile takes 108 clocks to
  arrive in FP8, 217 in BF16, and a 128 x 256 `double_row` tile 217. The matmul that uses it takes
  `max(N, 64)`. So streamed weights are HBM-bound until N is about 108 (FP8), or 217 (BF16,
  `double_row`) tokens or rows (derived). Below that, more compute does not help: smaller weights do.
* **PSUM eviction (prefill).** trn2's PSUM is FP32, so the eviction never gets Vector's wide mode
  (§3). A 128 x 512 result takes 427 ns on Scalar or 533 ns on Vector, against 213 ns per matmul. To
  stay Tensor-bound, accumulate at least K = 256 per eviction (two `Standard` steps) on Scalar, 384 on
  Vector, or split evictions over both (derived, UNVERIFIED).

Operand order:

* Put the operand with the **long** free axis in `stationary` when the other one is short. A decode
  GEMV is weights stationary, activations moving [vendor documented: perf guide Opt #7].
* Swapping stationary and moving also transposes the result for free. Choose the order that puts the
  next op's reduction or contraction axis where it needs to be (Opt #8).

## 3. Vector, Scalar and GpSimd instructions

| instruction | engine | does | limits |
|---|---|---|---|
| `tensor_copy` | Vector, Scalar, GpSimd | copy, cast, PSUM eviction | GpSimd: SBUF only |
| `tensor_scalar` | Vector, Scalar, GpSimd | `(x op0 a) op1 b`; operands scalar or one per partition | Scalar on trn2: only mul, add, mul then add, and `rsqrt` alone, operands FP32. Two ops cost the same as one |
| `tensor_tensor` | Vector, GpSimd | `x op y` | GpSimd: integer and bitwise work |
| `scalar_tensor_tensor` | Vector | `(x op0 a) op1 y`, at about the cost of `tensor_tensor` | `data` and `operand1` not both in PSUM |
| `activation` | Scalar, GpSimd | `f(x * scale + bias)` | reduction: add only |
| `activation_reduce` | Scalar | the same plus a running sum along F | |
| `tensor_reduce` | Vector, GpSimd | sum, max, min along F or P | GpSimd: int32, uint32 only |
| `tensor_scalar_reduce` | Vector | `x op a` and its reduction in one pass | |
| `range_select`, `select_reduce` | Vector | keep values inside bounds / by predicate, with a reduction | `range_select`: give `reduce_res` as FP32 when `dst` is 16-bit, or it can return NaN |
| `max8`, `nc_find_index8` | Vector | top 8 values per partition, then their positions | F from 8 to 16384 |
| `bn_stats`, `bn_aggr` | Vector | mean and variance | F <= 512 per `bn_stats` |
| `nc_stream_shuffle` | Vector | any permutation of partitions | inside each quadrant of 32 partitions |
| `topk` | GpSimd | top k with indices, over groups of 16 partitions | BF16 in SBUF; 8 <= n < 65536; k <= 16384 (8192 sorted); about `4n + k` GpSimd clocks; NaN input undefined |
| `local_gather` | GpSimd | gather inside SBUF by uint16 index | 4096 indices per core and call; each group of 16 partitions reads its own group |
| `nc_n_gather` | GpSimd | gather along F by uint32 index | keep to 512 indices a call (§8) |
| `affine_select`, `iota` | GpSimd | masks and index ramps from an affine pattern | |

[vendor documented: `nki.isa` API reference]. `neuron().engines(name)` covers every instruction.

Throughput. One input tile costs F engine clocks, two cost 2F (v2). Vector's wide modes divide that
[vendor documented: trn2 guide]:

| factor | needs |
|---|---|
| 4x | `tensor_copy`, `tensor_scalar`: SBUF to SBUF, both BF16/FP16, inner axis contiguous |
| 2x | the same two with another dtype or a strided inner axis, SBUF to SBUF |
| 2x | the same two from PSUM to SBUF, both BF16/FP16, contiguous. FP32 PSUM, trn2's only matmul output, does not qualify |
| 2x | `tensor_tensor`, all BF16/FP16, contiguous, `dst` in SBUF, at most one input in PSUM |

Device timings to plan with (each includes its fixed cost):

| operation | time | source |
|---|---|---|
| any Vector or GpSimd instruction, fixed part | 0.37 to 0.4 us issued alone; 0.08 us in a full queue | [AWS measured: `_bitonic_plan.py`, `grouped_conv2d_kernels.py`, `bitonic_sort_design_spec.md`] |
| Vector FP32, per element of a partition | 0.52 ns one input, 1.04 ns two | [AWS measured: `_bitonic_plan.py`] |
| FP8 to BF16 dequantize, `[128, 1024]` | 0.75 us Vector, 1.2 us Scalar, about 3x that on GpSimd | [AWS measured: GLM-5.3 `moe_expert.py`] |
| GpSimd gather or copy | about 300 elements per partition per us | [AWS measured: `grouped_conv2d_kernels.py`] |
| `nc_n_gather`, 512 indices from a table of 512 | 2.3 us | [AWS measured: `_bitonic_plan.py`] |
| BF16 transpose of a 128 x 128 tile on Tensor, with its PSUM copy | 120 ns | [plow measured] |
| all-reduce in SBUF over a chip's 8 separate cores, 2816 BF16 per row | 10.3 us for 1 row, 14.6 for 32, 28.8 for 128 | [plow measured] |
| one-hot BF16 matmul that selects rows | 80 ns + 0.25 ns per column; FP32 1.7 ns per column | [AWS measured: `scatter_add_dedup.py`] |

The guide's rule for short or dependent instructions is about 100 extra engine clocks (v2). A matmul
against a one-hot matrix beats GpSimd for most row selections from SBUF.

### Which engine for which op

| op | mapping | notes |
|---|---|---|
| dense / expert GEMM | Tensor; FP8 x FP8 `double_row` when compute-bound, FP8 weight x BF16 activation when HBM-bound | scale factors: one multiply per row or column after PSUM |
| PSUM eviction + scale + bias + activation | one `nisa.activation(op, data=psum, scale, bias)` on Scalar, or `tensor_scalar` on Vector | fuse: the combination costs the same as the bare op |
| RMSNorm | `tensor_scalar_reduce` / `activation_reduce` (free axis) or a Tensor ones-vector matmul (partition axis) | pick by the neighbours' layout |
| softmax | max: Vector `tensor_reduce`; exp with sum: Scalar `activation_reduce`; divide: Vector or Scalar | trn3 has one instruction for exp and sum |
| softmax over a long KV stream | `exp` on the PSUM eviction with the K scale as `scale` and log(V scale) + mask as `bias`; row sum as a product or on Vector | see the attention pipeline below |
| QK, PV | Tensor. hd 256 = 2 x 128 K steps, hd 512 = 4 x 128; halve both with `double_row` | rows are the contraction axis of PV: a `[rows, hd]` V loads without a transpose |
| RoPE | Vector `scalar_tensor_tensor` / `tensor_tensor` on precomputed sin, cos | |
| router top-k | GpSimd `topk`, or Vector `max8` + `nc_find_index8` for k <= 8 | |
| gather / scatter rows | DMA `swdge` from HBM; one-hot matmul or GpSimd in SBUF | compute instructions have no indirection (trn3 does) |
| causal / sliding mask | GpSimd `affine_select`, or Vector `range_select` | |
| argmax | Vector `max8` + `nc_find_index8` per partition, then reduce over partitions | |

### Attention pipeline

The order of work follows FlashAttention, with block sizes set by these costs [plow measured]:

| instruction | cost |
|---|---|
| product, 128 x 128 stationary, N moving columns (128 to 512) | 0.42 ns x N + 4 ns; M = 1 costs the same |
| `exp` from PSUM with scale and bias, N columns | 245 ns + 0.83 ns x N |
| any product with an SBUF operand at a run-time address | at least 265 ns |
| Vector or Scalar instruction with one operand at a run-time address | 100 to 200 ns more, less when it is long |

* Make one instruction cover two query tiles (N = 512, the limit of a product). At N = 256 `exp` costs nearly as much as a block's products.
* If the scores are bounded, drop the max. Gemma 4 normalises q and k, so `exp` in FP32 is safe and every block's P is
  final at once. Then run PV a few blocks behind QK instead of after the whole softmax.
* Do not let the product that broadcasts 1/sum wait in the Tensor queue for its inputs: issue it a few blocks later.
* Skip blocks outside the window, and never by giving products run-time addresses. Load the blocks a tile needs to fixed
  places with run-time HBM offsets.
* Keep one FP8 scale per token. One scale for all tokens raised the attention error by up to 2x on real data, because a
  per-token scale keeps each token's largest entry exact. FP8 queries raised it by up to 2.4x; FP8 attention weights cost
  almost nothing, but need the max.

### Hidden cache rows

- A zero attention weight does not hide a value that is not finite: the row is still multiplied, and 0 x NaN is NaN. One
  such row turns every row of a prefill run into NaN, and FP8 conversion then clips it to a finite number that looks right.
  Write only finite numbers to a cache, also for free slots and padding.
- A block whose key scale must be 0 is hidden by that scale alone. Any other value there brings its old keys back.
- Read back what must stay or become zero, not only what must be written, for every tile index. A zero tile that lived
  across a whole program was copied out four times per layer, and one of those copies, in one layer, wrote garbage. First
  tokens and most caches still looked right. The cause is not known; a fresh tile per copy avoids sharing it.

## 4. Memory movement

Every HBM access is a DMA the program issues. Nothing is cached or prefetched for you.

| instruction | moves | rules |
|---|---|---|
| `nisa.dma_copy` | HBM <-> SBUF, HBM <-> HBM, SBUF <-> SBUF | casts through FP32 when dtypes differ. `dma_engines` restricts which engines serve it (`swdge`, `hwdge`) |
| `nisa.dma_transpose` | HBM or SBUF -> SBUF, last axis to partitions | 2- and 4-byte dtypes only, **not FP8**. At best 90% of DMA bandwidth from HBM, 50% SBUF to SBUF |
| `nisa.dma_compute` | sums up to 16 sources, or read-modify-write at indices | add only, scales 1.0, `swdge`, indices unique within a call |
| `nki.lnc.sendrecv`, `sendrecv_compute` | between the two cores of an `LNC=2` pair | the `nki.isa` names are deprecated |
| `nki.collectives` | across ranks | run by the collective cores |

[vendor documented: `nki.isa`, trn2 guide, DMA overview]. GpSimd also has its own DMA, 307 GB/s per core
(153 each way), which reaches any SBUF or HBM in the instance; `swdge` is how a kernel uses it
[vendor documented: trn2 guide].

### Payload and layout

One DMA engine serves 8 partitions. Move P = 128 and **at least 2 KiB, better 4 KiB, contiguous per
partition**. Below 256 B per partition the transfer is mostly overhead: about 1300 ns from semaphore to
start [vendor documented: DMA bandwidth guide].

| dtype | F for 2 KiB | F for 4 KiB |
|---|---|---|
| FP32 | 512 | 1024 |
| BF16, FP16 | 1024 | 2048 |
| FP8 | 2048 | 4096 |

So store weights in HBM as `[K = 128, N]` chunks with N long, in the exact SBUF layout (including the
`double_row` split). A load is then one contiguous copy with no transpose.

A tuned kernel streaming expert weights reached about 435 GB/s per `LNC=2` pair, 218 per core or 60% of
the datasheet share [AWS measured: GLM-5.3 `moe_expert.py`]. plow's kernels do better with separate cores,
3 or 4 buffers and 8 to 12 KiB per partition in each load: per core with all 8 running, 352 GB/s for BF16
weights and 316 for FP8 [plow measured].

A load must fill all 128 partitions to reach the full rate: one core streams 427 GB/s into 128
partitions, 238 into 96, 218 into 88 and 202 into 64, at any length from 5 KiB [plow measured].

Each load has a fixed cost near 0.7 us, so small ones do not reach these rates. Bytes that are not
contiguous in a partition are far slower: a column of 1-byte elements reads at under 1 GB/s. An
address that comes from a register costs about 2% [plow measured].

### Who builds the descriptor (`dge_mode`)

| mode | built by | use for | cost and limits |
|---|---|---|---|
| `none` | host, before load | static addresses: streamed weights | HBM for each descriptor. Not possible in a runtime loop |
| `hwdge` | hardware block, 2 per core, from the Scalar or Sync sequencer | addresses from a register: KV slot, loop index, expert id | about 600 ns per instruction; hide it under compute. No indirection |
| `swdge` | GpSimd | index-tile gather and scatter, runtime strides and counts | GpSimd time: about 0.65 us per DMA [AWS measured: `grouped_conv2d_kernels.py`] |
| `unknown` | compiler's choice | the default | |

[vendor documented: DGE reference].

* `hwdge` and indirect `swdge` transposes take 2-byte dtypes only and a last axis of at most 128. The
  source moves 16 rows at a time: `swdge` needs a first axis divisible by 16, `hwdge` exactly 16 (2-D).
* Runtime strides or counts (`NkiTensor.ap`) need `swdge` and a static innermost axis.
* Index tiles for indirect DMAs are uint32 `[128, n]`. Use n = 64: n = 1 is three times slower, and
  **n = 128 hangs the DMA queue on trn2** [AWS measured: `_bitonic_plan.py`,
  `bitonic_sort_design_spec.md`]. An indirect gather costs about 2.9 ns per element.

### Exchanges between the cores

One exchange of BF16 rows of 2,816 features, 8 cores, slowest core, the middle of a chain of 112 [plow measured]:

| rows in the run | all-gather, SBUF | all-gather, HBM | reduce-scatter, HBM | all_to_all, HBM |
|---|---|---|---|---|
| 256 | 22.6 us | 22.9 | 22.0 | 8.9 |
| 512 | 33.2 | 32.1 | 32.9 | 10.8 |
| 1,024 | 58.5 | 50.5 | 54.9 | 13.0 |
| 2,048 | 117 | 86 | 97 | 19.6 |
| fixed part | 12 | 14 | 12 | 8 |
| us per MB | 7 to 10 | 6.3 | 7.4 | 7 to 9 |

* MB counts a core's own part: what it ends up with in an all-gather, what it hands over in the others. Writing the parts
  to HBM and reading the result comes on top: 11 to 13 us for a reduce-scatter of 512 rows, 2 for its all_to_all.
* So a kernel whose cores have whole rows and trade heads with `all_to_all` beats one that gathers all rows everywhere,
  from 1,024 rows on by far.
* An exchange takes queue 11 of each of the 16 copy engines and one write on GpSimd. Tensor, Vector and Scalar stay free.
  Beside products that stream weights it costs them 2 to 21 us with loads of 1.4 MB, and 14 to 40 with loads of 360 KB.
* Every load behind it in the queue waits for it. Issue the next loads first.
* No gain: other algorithms (`NEURON_RT_CC_ALG_TYPES`; the runtime accepts four of ten on one chip, the default is the
  fastest or within 1.5 us), the runtime's switches for packets, chunks and order, and an exchange cut in parts: two
  halves take 44 us for 32, four quarters 67.

### Access rules inside SBUF and PSUM

* Up to 4 free axes, each with a 16-bit stride; sizes up to 64K elements in SBUF, 4K in PSUM (v2). No
  partition stride.
* Start partition: 0 for more than 64 partitions, 0 or 64 for 33 to 64, a multiple of 32 up to 32. All
  operands of a Vector instruction need the same one (`NCC_IBIR297`), and the compiler may place a tile
  of up to 64 partitions at 64: allocate 128 partitions and use a slice [plow measured].
* Inner stride above 16 bytes halves the port bandwidth [vendor documented: base guide] (v2).
* Cover several sequences with one Vector or Scalar instruction. A softmax over one sequence at a time
  spent most of its time waiting on dependent short instructions; 4 to 8 at a time was 2.3x faster
  [plow measured].
* Cross-partition moves: whole halves or quadrants with a Vector or Scalar copy; any permutation inside
  32 partitions with `nc_stream_shuffle`; anything else is a transpose.

## 5. Ordering and control flow

* You do not write semaphores. The compiler derives them from tile reads and writes. To constrain it:
  `with nl.no_reorder()`, or `instr.schedule_after(...)` / `schedule_before(...)` within one block.
* An exchange between the cores runs completely beside matmuls whose weights are already in SBUF: 31 us
  together, 44 and 17 alone. Beside matmuls that stream their weights from HBM it hardly does: 65 to 70 us
  together, 44 and 39 alone. It makes no difference whether the loads use GpSimd's queue or the hardware queue
  (`dge_mode.hwdge`). Every exchange waits for the end of the one before it, whatever its kind, so cutting one in
  parts costs about 12 us a part. Times are plus or minus 10 us [plow measured].
* Every queue is in order. An instruction that waits (for a peer, a collective, a DMA) holds everything
  queued behind it on that engine: issue the waiting one late, or on an idle engine
  [AWS measured: GLM-5.3 `moe_expert.py`].
* `nki.lnc.core_barrier(data, cores=(0, 1))` orders shared-HBM accesses of an `LNC=2` pair. Nothing
  else does: without it one core reads what the other has not yet written.
* Both programs of an `LNC=2` NEFF must take the same device-side control flow. Different trip counts
  deadlock or corrupt [vendor documented: LNC page]. Keep their shared-HBM allocations symmetric.

| construct | resolved | use |
|---|---|---|
| Python `for` / `if` | when traced: straight-line code | small counts, and anything inside `no_reorder` |
| `nl.fori_loop(lo, hi, body)` | on the device; bounds are int32 and may come from `nisa.scalar_load` | runtime lengths: context blocks, routed rows |
| `nl.fori_loop(..., unroll=True)` | by the compiler; constant bounds | long static loops: traced once |
| `nl.while_loop`, `nl.if_else` | on the device | |

* A runtime loop waits for every engine at its back edge, about 9 us per iteration in one
  kernel and 15 us in a trn3 one, and nothing prefetches across it [AWS measured:
  `mla_vup_oproj_cte.py`, `all_expert_mx_impl.py`]. Use few,
  around large bodies, and cover lengths with a small set of buckets. plow measured 15 us per pass, and
  31 us per instruction for a resident interpreter that decodes ops in such a loop: compile whole steps.
* Price of control flow with NKI 0.8.1, 64 in a row around four matmuls [plow measured]. At each one all five
  queues drain and meet in a barrier twice, and the semaphores are cleared, so work on both sides never
  overlaps.

  | construct | extra time |
  |---|---|
  | `nl.if_else`, not taken | 5.3 to 6.4 us |
  | `nl.if_else`, taken | 8.8 to 9.3 us |
  | `nl.while_loop`, per turn | 3.1 us |

* Fixed short forms beat a loop over the cached blocks [plow measured: Gemma 26B prefill, ms per run of 512
  tokens]. The loop took 35.4 at token 512, 36.7 at 7,680 and 38.4 at 15,872, against 36.9 everywhere for the
  fixed 16K form. One turn of 4 blocks for 4 tiles costs 83 us per global layer, and nothing overlaps across
  it. A fixed form for prompts up to 4K saves 1.9 ms.
* A branch inside a stream of products costs more than its own price: in the experts' loop 37 to 70 us a layer
  when taken, about 50 when not, where skipping the work would have saved up to 134 [plow measured].
* Conditions live in registers, and 64 loaded at once are too many (`NCC_IGCA094`): load each one just
  before its branch.
* A branch or loop is also a wall for the scheduler. A tile that is loaded before it and used only behind it
  stays in SBUF all the way through. Load behind the loop what is needed only there.
* `NCC_EGCA111 ... Spilling is disabled for kernels` means that SBUF is full, with or without control flow: a
  prefill part without any branch failed the same way once one tile of 8 KB per partition was added.
* Unrolled loops cost compile time instead: about 173k instructions took 14 minutes [AWS measured:
  `mla_vup_oproj_cte.py`]; plow's 338k-matmul GEMM program took 3.5 minutes.
* A queued NEFF launch costs about 20 us on top of its work; a blocking `nrt_execute` adds about 45 more
  [plow measured].
* Shapes are static. Start, stride and count of some operands can come from a register (§2, §4).

## 6. Toolchain

| piece | what it is |
|---|---|
| `nki` (Python wheel, Apache-2.0) | traces a kernel into NKI IR; `nki.simulate` runs it on the CPU |
| `neuronx-cc` (proprietary) | compiles to a NEFF for a named target. Needs no device |
| NEFF | the executable: every engine's stream plus static DMA descriptors, for a fixed LNC degree |
| `libnrt.so` | loads and executes NEFFs (`nrt_load`, `nrt_execute`); inputs may alias outputs, so KV updates in place |

None of it is in `flake.nix`. plowc runs it through `runtime/CMakeLists.txt` from a Python given with
`--neuron-python`.

```bash
export NEURON_PLATFORM_TARGET_OVERRIDE=trn2   # compile for trn2 on any x86-64 Linux host
export NEURON_LOGICAL_NC_CONFIG=1             # LNC degree; must match at compile and at run time
```

One full-tile FP8 matmul. The probe that `[compiled in plow]` had this shape and wrote FP32:

```python
def fp8_tile(w, x):                       # HBM: w [128, 2, 128] e4m3, x [128, 2, 512] e4m3
    out = nl.ndarray((128, 512), dtype=nl.float32, buffer=nl.shared_hbm)
    sw = nl.ndarray((128, 2, 128), dtype=w.dtype, buffer=nl.sbuf)
    sx = nl.ndarray((128, 2, 512), dtype=x.dtype, buffer=nl.sbuf)
    ps = nl.ndarray((128, 512), dtype=nl.float32, buffer=nl.psum)
    so = nl.ndarray((128, 512), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=sw, src=w); nisa.dma_copy(dst=sx, src=x)
    nisa.nc_matmul(dst=ps, stationary=sw, moving=sx, accumulate=False,
                   perf_mode=nisa.matmul_perf_mode.double_row)
    nisa.tensor_copy(dst=so, src=ps)      # evict PSUM; fuse scale or activation here instead
    nisa.dma_copy(dst=out, src=so)
    return out
```

`nki.compiler.CompileConfig` decides who allocates and schedules:

| setting | effect |
|---|---|
| default | neuronx-cc does both. It may spill SBUF to HBM without failing |
| `allocation=Allocation.LINEAR` | NKI places tiles. Running out of SBUF is an error that names the largest live tile |
| `scheduling=True` | NKI orders instructions. Experimental |
| `OptLevel.O2` | also turns on automatic prefetch |
| `register_load_reuse=False` | the documented fix for `NCC_IGCA094` (out of scalar registers) |

`address=(partition, byte)` pins a tile [vendor documented: compile-config pages].

Inspect with Neuron Explorer's per-engine timeline. Read, in order, the idle gaps of the limiting
engine, the semaphore it waits on (an engine name, or `q...` for a DMA), spill save/reload bytes, and the
load repeat factor per tensor.

### The decode steps plowc emits

```bash
plowc --hf-dir CKPT --gpu trn2 --arch trn2 --batch 1,8,16,32 --max-ctx 2048 --emit devblob+cubin \
      --neuron-python VENV/bin/python --out DIR
```

It covers one thing, the decode step of Gemma 4 26B-A4B in FP8 at 1, 4, 8, 12, 16 or 32 rows, ascending and as many
as wanted in one packet, and refuses the rest. `--max-ctx` is what a global layer holds per row, a multiple
of 512 up to 16384. Without `+cubin` it stops before the NEFFs and needs no Neuron SDK.

The head samples on the chip: per row 1 / temperature (0 = the most likely token), a uniform draw, `top_p` and `top_k`. It
keeps the best 8 of every 512 ids, and `top_k` goes up to 64. A request with `top_k` 0 and `top_p` 1 can therefore miss
unlikely ids. The most seen on the texts tried, no bound: 0.07% of the probability at temperature 1.0, 2.5% at 1.5 and 29%
at 2.0. Of level scores the most likely token is always the lower id, as in plowrt's own sampler, and so is every draw of
a prefill. A decode's draw gives the turns of level scores to one of them: the exact order would cost a step 0.066 ms
(3.37 ms at one row), that of the most likely token costs nothing [plow measured]. `plowrt` refuses `min_p`, penalties,
`logit_bias`, `logprobs` and grammars, which need the logits on the host.

`DIR` is an asset directory: `plowrt serve --assets DIR` serves it. The packet is in `DIR/neuron/`:

| file | written by | holds |
|---|---|---|
| `decode_r32_c2048_0.plan.json`, `_1`, `seal_...` | `devgen::neuron_step` | every op with its weight tiles, constants and the rewrite sites it relies on |
| the same names, `.neff` | `runtime/aws/step_program.py` | the plan traced through `neuron_ops.py`, one function per op |
| `packet.json` | `devgen::neuron_step` | the programs, the home core of every tensor, and what each core binds |
| `*.bin` | `devgen::neuron_step` | packed weights, and the host's tables per position |
| `packed-weights.json` | `devgen::neuron_step` | how the weights were packed, and the sha256 of each, for a host that packs them again (`docs/DISTRIBUTION.md`) |

- devgen decides and the Python only spells: a shape, offset or constant missing from the plan is an error
  there, not a default.
- An op whose fusion egglog did not approve fails the emit with the node and the weight. Add a fusion as a
  rule in `crates/rewrite` first, then a kernel.
- `NormLinear` means that a norm shares the pass of the op before it, a residual's: no instruction joins it to the
  matmul. The first layer has no residual before it, so its norm is an op of its own, though its site counts as
  lowered. Joined to the embedding's scale it would save one chained instruction, about 0.2 us of a step of 3.4 ms.
- `near_bytes` must be 0 for every core: expert and embedding weights have one copy or share per HBM stack.
- Rungs share the weights, the position table and one set of caches, with a slot per row of the widest. So a
  sequence changes rungs between two steps without a copy. A narrower run finds each row's caches by
  `load_row`, and the spare rows of a run that is not full name slot 0 past the context. Against a rung with
  caches of its own, 8 rows take 3.2% longer, 16 rows 6.8%, and 1 and 32 rows no longer [plow measured, 16K].
- A prefill stage may name `short` forms: NEFFs with the same bindings whose global attention reads only the first
  `reach` positions. plowrt launches the shortest one that covers the last used tile. With a reach of 4,096 a
  512-token run takes 34.7 ms instead of 36.7 and leaves the same bytes; it costs 269 MB of HBM per chip and
  1.5 s of loading [plow measured, whole-model prototype].
- A row at position `--max-ctx` is parked: it runs for no sequence, writes nothing, keeps its next token and
  takes no part in the other rows' results. Each table has an entry for it.
- A step is cut at layer boundaries into NEFFs below `max_instructions`. devgen estimates from the products
  an op issues; `step_program.py` counts and refuses a longer program. A cut hands on the residual and the
  next layer's normed input, so the norm stays fused with the op before it. The limit is 250,000: two
  prefill programs of about 300,000 gave NaN from their 11th layer on with neuronx-cc 2.29, and were right in
  shorter parts.
- A row whose values are NaN returns an id of 2^30 or more, because comparing scores with a NaN finds none of
  them the best and reads as token 0. plowrt refuses a packet whose programs do so while it loads. Later it
  ends the request of that row, and the packet needs a store for it: a slot is clean again once an empty copy
  is loaded over it. Without a store the engine stops. plowc has no chip to run what it emits on, so it cannot
  check this itself.
- NaN in a row of a decode step does not reach the other rows [plow measured]: GpSimd's maximum over the rows, which
  lists the experts, skips NaN in any place. In a prefill it reaches every prompt of the run, because products
  with a diagonal multiply it by zero. In tests every prompt that shared a run with the one at fault became NaN.
- A new op takes a variant in `plow_asset::step_plan::Op`, its arguments in `touches`
  (`devgen::neuron_step::packet`), a method in `neuron_ops.py` with its check in `test_neuron_ops.py`, and a
  method of the same name in `step_program.py`, which owns the loads. Replacing a kernel touches
  `neuron_ops.py` alone.

**Kept prompts.** `--neuron-prefix-entries N` adds the programs `save` and `load` and room for N copies of a slot beside
the caches. 0, the default, leaves all of it out. plowrt keeps the beginnings of prompts there, and a prompt goes on from the
longest one it begins with.

- A copy has all whole blocks of a slot: 72 MB per HBM stack at 16K, 7.0 GB for 96. It is used whole or not at all, because
  a sliding cache is a ring of 9 blocks and holds nothing from before its window.
- Never reused: the last 8 to 135 tokens of a prompt (the last 8 because a chat template may leave them out of the next turn,
  the rest because only whole blocks are copied), the answer, which the next turn prefills as part of its prompt, and a
  beginning that two prompts share for less than 1,024 tokens. Nothing outlives the process.
- A slot may be copied with a part of a block behind the copy's end, but not with a whole one: that block takes the oldest one
  out of the ring, and a prompt that goes on from the copy then computes with a gap. The FP32 gate passes with that fault.
- Check an emitted packet with `neuron_decode DIR --store` (an example of `plowrt`, one chip, no saved caches needed). It
  compares the bytes of prompts that go on from a copy and of one that was never copied.

**Runs of the prefill.** A run takes up to 4 blocks of 128 positions, of one prompt or several. A packet may have
prefills of other widths, and plowrt picks the cheapest way to get in what waits, by the time a run of each took of late:
a chip at its power limit takes longer than a cool one. All write the same caches, so a prompt may go from one to the
other.

- Each core has a fixed number of places for (expert, 64 rows). What finds none is left out and counted for its block, and
  the block is wrong. The prompt then starts over with such a block in a run of its own, on the widest prefill: only
  there a lone block always has room. If it was the widest one that left rows out, all blocks that the prompt had in that
  run take runs of the next narrower one instead, and the others stay in the runs they were in.
  `plowrt_prefill_refused_runs_total` counts such runs, `plowrt_prefill_restarts_total` the prompts that started over. A
  prefill with room for any blocks says so in the packet (`never_drops`). If that is the widest one, a prompt that starts
  over shares its runs.
- The stages of the widest prefill may have other programs between them: with `--pf-stages N` plowrt queues N at a time, a
  decode step behind each part, and runs of a narrower prefill for short prompts. Two runs of one program may not overlap,
  as they share its scratch tensors. `neuron_decode DIR --split N` checks on a chip that the caches and tokens stay the same.
- **A run cannot be repeated in place.** It overwrites up to 3 blocks of the ring of 9 that its own first blocks need,
  and a repeat would read later blocks for them without any error. So the prompt starts over, from its first block or a
  copy. plowrt reads the result of a run at the latest before it queues the second run of that width after it, so at most
  one more run is lost.
- The number of places decides which core of a stack runs what the other has no room for, so it changes the order in
  which a row's experts are added, and the last bits. A program with other places needs its own FP32 gate.
- 768 rows a run fit in SBUF and save 8% per token, measured on 4 layers; 1,024 do not fit [plow measured]. The input of the
  MLP and the experts, 48 KB at 1,024 rows, finds no room beside the two tiles that are made from it.

**Listed experts.** A rung of more than one row lists the distinct experts of the batch on the chip, and the
two cores of a stack load and run only those, each half of them, from fixed SBUF slots.

- A program has a fixed number of slots, and an expert without one is left out: the result is wrong. With a
  slot per expert, 64 a core, or 32 at 8 rows, that cannot happen. That needs exactly eight experts per row.
  A cut at the eighth logit keeps a ninth when two are level, about twice in a million choices, and
  `nc_find_index8` on the logits gives the first of two level ones twice. So the router puts the expert's
  number into the last 7 bits of each logit: then no two of a row are equal. That is one op. Counting along
  the level ones took six, and 3% of a one-row step, whose expert loads wait for the router.
- The loads of a slot without an expert are skipped, and its weight is zero. Its buffer is cleared once, but the
  compiler may put other bytes there, see "A skipped load can leave foreign bytes" in §8. That cannot give a
  wrong token: zero times them is zero, or a NaN, which the head flags and plowrt reports. Addresses are fixed
  when a program is compiled, and all cores run the same NEFF, so one trace of it on any inputs shows whether
  it can happen: see "Check every NEFF" in §8. None so far has a foreign write. Ways without that risk [plow
  measured]: load any
  expert into an empty slot, +8% of a step at 8 rows and +4.5% at 32; clear it with an `and`, +16% and +33%;
  fixed addresses, for which 72 KB are missing beside the attention at 32 rows.
- 16 and 32 rows get a second, faster program with fewer slots, `decode_listed_...`. It returns the most
  that any layer needed, and its `limit` names the exact program. Both run the experts they share in one
  order, so a batch that fits gives the same bits on either. plowrt checks the count of every step, and
  repeats one that is over, and the one queued behind it, with the exact program from the same positions,
  tokens and draws.
- A seal must not follow a step that may be wrong, and waiting for the answer idles the chip: with a slot due
  in 22% of the steps at 32 rows, that cost the whole gain. So plowrt runs a step that fills a block on the
  exact program.
- A slot that stays empty still costs its products. Spread between full ones, empty slots give the next load
  time: 8 rows take 0.25 ms less so than with the empty ones last, and 4 rows 0.14 ms.
- The order of a sum depends on the whole batch, so a prompt's tokens can change with its neighbours, in
  near ties.
- Choose slots from prompts of many languages and topics. 64 prompts of one kind never needed more than 99
  slots of a stack at 32 rows. Of 64 in 35 languages, code and tables, some needed 119.

Distinct experts of a stack's batch, the most of any layer, per generated step [plow measured]:

| rows | steps | median | p99 | most | slots per stack | steps that need more |
|---|---|---|---|---|---|---|
| 8 | 8,163 | 54 | 59 | 62 | 64 | cannot |
| 16 | 6,034 | 80 | 89 | 94 | 92 | 4 |
| 32 | 6,840 | 107 | 114 | 119 | 116 | 5 |

Queued steps on one chip, 96 in a row [plow measured]:

| rows | slots per core | instructions per NEFF at 2048 | ms per step at 2048 | at 16384 |
|---|---|---|---|---|
| 1 | | 41,666 | 3.29 | 3.43 |
| 8 | 32 | 172,523 | 8.58 | 9.03 |
| 16 | 46 | 243,957 | 11.31 | 12.61 |
| 16, exact | 64 | 159,660 and 161,563 | 13.41 | 14.34 |
| 32 | 58 | 159,873 and 161,782 | 15.78 | 18.93 |
| 32, exact | 64 | 172,922 and 174,826 | 16.38 | 19.71 |

The prompts are the same short ones at both contexts: a global layer reads every block it can hold. In
plowrt, one step ahead and with the seals, 1, 8, 16 and 32 rows take 3.25, 8.89, 11.30 and 15.75 ms at 2048
positions, and 3.38, 8.97, 12.55 and 18.89 ms at 16384. Two NEFFs cost about 0.6 ms more than one: a 32-row
step of 295,000 instructions took 13.8 ms whole and 14.4 ms in two parts.

A rung of 4 rows has 16 slots per core and 104,218 instructions at 16384 positions. There it takes 6.38 ms with
four live rows, 6.10 with three and 5.84 with two [plow measured]. With 8 slots, enough for two live rows only,
two take 5.26 ms. That was not worth a program that loses experts unseen if it ever gets a third row.

`--neuron-keep-hidden` adds one op that stores each row's final hidden state, normed, in the scratch tensors
`final.r<rows>.c<core>`, BF16 `[feature % 128, feature / 128, row]`. Score a packet's logits from it. The
tokens are the same with it and without.

## 7. What a kernel plan must name

Write these down before code. They are what reviewers and the next agent check.

| item | example |
|---|---|
| core split | 8 cores, each `M / 8` output columns; or `LNC=2` pairs |
| layout at each step | weight `[K=128, 2, M]` e4m3 in HBM = SBUF; activation `[K, 2, N]` |
| operand pair and mode | `float8_e4m3` x `float8_e4m3`, `DoubleFp8` |
| accumulation depth | K steps per PSUM eviction, and which engine evicts |
| clocks per engine | Tensor, Vector, Scalar, GpSimd, and HBM bytes / 151 |
| live SBUF | bytes per partition, double-buffered, against 212,984 |
| descriptors | `none` for weights, `hwdge` for KV, count per iteration |
| runtime values | which bounds, offsets and strides are registers |

## 8. Pitfalls

**Dtypes and numerics**
* `float8_e4m3fn` checkpoint bytes read as `float8_e4m3` turn every `0x78..0x7E` into inf or NaN. All
  other bytes read the same. Halving the value and doubling the tensor's scale is exact except for the odd
  codes `0x01..0x0F` and their negatives (the subnormals and the first normal binade), which move by at
  most 2^-9; rescaling by 448/240 re-rounds almost every code
  [vendor documented: `nc_matmul`; checked with `ml_dtypes`].
* PyTorch's `torch.float8_e4m3fn` does not compile for trn2. The override
  `UNSAFE_FP8FNCAST=1` relabels it as `float8_e4m3` **without rescaling**: it is only right for weights
  rescaled beforehand [vendor documented: NKI 0.8.1 `_config.py`; archived Llama 3.1 405B tutorial].
* One NEFF uses one FP8 convention: never mix `float8_e4m3` and `float8_e4m3fn` tensors in a program
  [vendor documented: `nki.isa` matmul validation].
* Narrowing FP32 to `float8_e4m3` gives inf from 248 up [plow measured]: clamp to +-240. The simulator
  writes bytes above `0x77` instead.
* FP8 KV and activations quantize against 240, not 448.
* A per-output-channel weight scale multiplies after PSUM. A scale that varies along K (block or MX
  scales) cannot: dequantize the tile to BF16 on Scalar or Vector first.

**PSUM and matmul**
* Accumulating onto a PSUM tile that `memset` or `tensor_copy` initialized is undefined on v3. Start
  every group with `accumulate=False` [vendor documented: `nc_matmul`].
* Fewer than 128 partitions or columns costs the same time as 128. Pack small matmuls side by side.

**Loops and allocation**
* A tile that stays live across a runtime `fori_loop` boundary is rejected by neuronx-cc
  (`NCC_IBIR092`), with default, `LINEAR` and pinned allocation. Load and evict inside the body
  `[compiled in plow]`.
* `nl.fori_loop`, `while_loop` and `if_else` fail to compile inside `nl.no_reorder`. The simulator
  accepts them [vendor documented: control flow page].
* A passing `nki.simulate` proves values, not that the kernel compiles, fits or is fast. Compile every
  kernel for trn2 as well.
* Declare a working tile in the innermost loop that uses it, not as one big array outside: the large
  form can spill [vendor documented: perf guide].
* **A tile made anew in every turn of a Python loop can be given away too early** [plow measured]. neuronx-cc 2.29 gave the
  place of such tiles, PSUM and SBUF, to later turns without a wait for their last reader: 156 pairs of accesses a layer
  in the sums of the experts' outputs. The results were right each time, and only the trace check below finds it. It can
  come with a change elsewhere: the code of that loop was the same in builds without it.
  - Cure: make one set before the loop and take its tiles in turns. 0 pairs, the same bytes; four tiles cost no time, two
    about 1%.
  - No cure: `address_rotation`, `non_ssa_legalization` and `Allocation.LINEAR`. Without `nl.no_reorder` 32 pairs stay.
* **Several copies out of one tile on the compiler's own queues: what writes there next waits for the last one only**
  [plow measured]. neuronx-cc 2.29 uses those queues for `dge_mode.none` and for a transpose within SBUF. The same holds
  for what writes next to the HBM that several such copies fill. In the traces the copies ended in order, at times less
  than 1 us before that write.
  - Cure: no `dge_mode.none` for a copy out of SBUF, as what follows one on the listed queue waits for each. A transpose
    within SBUF has no other queue: give each a tile of its own (`neuron_ops.turned`).
* **What takes the place of a tile waits for its last reader, and not always for an indexed write to HBM before that**
  [plow measured]. One of 188 such writes whose tile an engine read again was not waited for, and none of 566 whose tile
  nobody did. Cure: write from a copy.

**Runtime addressing**
* Treat a runtime offset as **not bounds-checked**. The scalar page says `scalar_offset` reads other
  data silently; the `dma_copy` reference says out-of-range access is an error by default
  (`oob_mode`). Check the range on the host.
* **A skipped load can leave foreign bytes in its buffer** [plow measured]. neuronx-cc 2.29 treats
  `nisa.dma_copy(..., oob_mode=skip)` into SBUF as a full overwrite, also when the load is skipped at run
  time. Before such a load it may give the buffer's place to other data, or move the buffer.
  - Affected: a kernel that reads the buffer after a skipped load and expects what was there before, such as
    zeros or earlier weights. Skipped writes to HBM are not affected.
  - Signs: NaN or wrong values that come and go with unrelated changes or the length of the program, or that
    differ between repeats. Foreign bytes times weight 0 stay hidden until one of them is NaN.
  - Check in a trace: each buffer keeps one address, and nothing else writes there between its first load and
    its last read. Right results and equal repeats are not enough: a program of four layers gave both while
    its buffers moved.
  - Cure: give the buffer a fixed address, `nl.ndarray(..., address=(0, offset))`. The compiler then holds it
    from its first write to its last read. Use new buffers in every layer and never skip the first load into
    one, so that nothing has to survive between layers. The compiler adds 16 KB to the offset. Checked in
    traces of four layers.
  - Or do not skip: let an absent entry read a row of zeros. That is right for loads with a vector of indices
    too, which were not tested at a fixed address, and takes the time of a load.
  - Or keep the skip, where foreign bytes can do no silent harm, and check every NEFF, see below.
  - No cure: spare bytes that no load fills, read at the end of the program (holds in short programs, fails in
    longer ones), and `disable_address_rotation()`. One tile for all buffers gives right results but runs 3.5
    times slower, because every load then blocks all of them.
* **An index can wrap into the tensor again** [plow measured]. The chip counts the address of a row in bytes
  modulo 2^32, and NKI's simulator does not. Row 1e7 of 7,744 bytes is 77.4 GB past the start and 130 MB after the
  wrap, so the load is not skipped: it brings foreign rows. Keep an index that is to be skipped behind the
  tensor and, with all that is added to it, below 4 GiB. It is a matter of safety, not of speed: a decode that
  loaded foreign experts into its empty slots took 3.37, 9.25, 13.5 and 19.0 ms at 1, 8, 16 and 32 rows, and takes
  the same without them.
* **A `dma_transpose` with a skipped index hangs the core** [plow measured], in `oob_mode=skip` too. Let an absent
  entry read row 0 and give it the weight zero.
* **A skipped plain write can let the copy before it be overwritten** [plow measured]. A copy with a
  `scalar_offset` and `oob_mode=skip` that is skipped at run time raises its semaphore before its own waits
  are over: 46 of 48 in a test program, up to 6 us early. What is queued behind it still starts only after these
  waits. neuronx-cc 2.29 counts on the order of copies to one tensor and may let the next user of a source tile
  wait only for a later copy. If that one is skipped, the tile is overwritten while the earlier copy still reads
  it. The documentation does not mention it.
  - Seen: after a change that only reordered the attention, 100 of 400 prefill runs had wrong key bytes in
    one cache block, mostly zeros. 0 of 400 before the change, because the tiles happened to lie elsewhere.
  - Rule: no plain write that may be skipped. Use `vector_offset`, one index per partition; an index past the
    end skips its row. Such copies keep their order: none of about 9,000 traced ones signalled early. Prefill:
    0 of 400 runs damaged in the order that failed, the same bytes, and no extra time (37.26 against 37.37 ms
    a run).
  - Each index counts from the start of the tensor. The step between the partitions in `.ap()` does not apply
    to it, so the same index for all partitions writes only the first one correctly.
  - Loads that may be skipped can stay plain if every reader waits for its own load. The check below tells.
  - No cure: binding the tensor under one name per copy. The compiler no longer knows that they are one
    memory, and a write overtakes a read of the same rows (368 of 400 runs wrong).
* **Check every NEFF** for both, once per emission: `scripts/bench/neuron_check.sh --packet DIR` runs each program
  once on a chip and reads the trace of core 0. What waits for what is fixed when a program is compiled, so zero
  inputs and one core will do. It leaves `trace-check.json` beside the packet, and `plowbench-doctor.sh` refuses to
  serve a packet with a NEFF that is not in it.
  - It proves for each two accesses to the same bytes, one of them a write, that the second waits for the first.
    A pair it cannot prove fails the packet, however far apart the two were: how long a copy takes depends on how
    busy the DMA is. `kinds` in the report counts such pairs, by what the two are and with the nearest distance.
  - A wait may lead through an exchange between the cores: its end (`$S[n]>=v`) comes after this core's start, a
    write of 1 to the doorbell, and the start waits for the copies that it sends. The exchanges take turns with the
    register semaphores that no listed instruction raises.
  - **A trace can lose signals** [plow measured]: the last ones of 21 of 1,320 cache writes in one prefill. Such a
    copy then seems to end with the next signal of its semaphore, up to 330 us later. If that hides whether the run
    kept the order, the program is run again, four times in all: it passes once every pair was seen in order.
  - Tried on the faulty build above and on a good one of the same kernel: it names the copy of the damaged block in
    the first, and nothing else there or in the second.
  - *Corrected:* an earlier version of this page said that neuronx-cc 2.29 gives the sources of a prefill's cache
    writes away without waiting for them. It does not in any prefill of ours. The check had taken lost signals for
    late ends, and had not understood the exchanges. Without any cure all of these pairs are in order, and 220 runs
    of 4 blocks and 240 of 2 gave the same cache bytes while the host moved 6 to 8 GB/s through the same HBM.
  - An engine is done with an instruction once a later one of its queue has given its signal: 128,000 instructions and
    7,000 copies in six traces, no exception [plow measured]. That a queue has only come to a later one says less.
    Pairs that rest on that alone are listed (`by_queue_alone`, `by_queue_nearest_us`) and fail less than 5 us apart.
  - Not covered: accesses whose address is in a register (`address_in_register`), and where the compiler's own
    loads write (`compiler_loads`; what waits for them is covered).
  - Only a copy with a bound of its own (`src_bound_reg`, `dst_bound_reg`) is skipped as a whole. Indexed ones and
    the gather of a `dma_transpose` (`idx_bound_reg`) are not: 2,250 traced gathers signalled after their wait.
  - On the packet of 1, 4, 8, 16 and 32 rows and prefills of 256 and 512, 32 programs: 9.4 million pairs, each of them
    enforced. 250 of the 346 accesses with an address in a register are in the 1-row program.
* Offsets past 4 GiB are disputed. The scalar page supports them (int32 offsets count elements times
  stride; int64 works on HBM). AWS's GLM-5.3 kernel keeps every KV tensor under 4 GiB, citing the DMA's
  byte offset. Split KV pools at 4 GiB until plow tests it.

**DMA**
* Many small loads are limited by DMA packets, not by bandwidth, and HBM channel interleaving does not
  help. Coalesce [vendor documented: DMA bandwidth guide].
* A strided copy that gives each partition single elements becomes one descriptor per element. Load the
  natural layout and transpose on Tensor.
* There is no FP8 DMA transpose. Lay FP8 weights out for the matmul offline; transpose FP8 activations
  on Tensor and account for its 16-bit output.
* `swdge` takes GpSimd away from masks and top-k.
* An `nc_n_gather` wider than 512 per partition splits into groups, and AWS's top-k code records that
  the split form corrupts results on hardware [AWS measured: `rotational_topk_utils.py`]. Issue one call per 512.

## 9. Roofline numbers

Per chip, documented peaks. Only HBM is calibrated: 2818 GB/s, 8 cores streaming BF16 weights through a
GEMM. A percentage against the others is not a plow efficiency figure ([target.md](../target.md) §3).
Measured kernels: `perf-data/campaign/gemma26b-trn2-20270102/comparison.md`.

| ceiling | value | source |
|---|---|---|
| HBM | 2.9 TB/s | chip page |
| DMA | 3.5 TB/s (chip page); 368 GB/s x 8 cores = 2.94 TB/s (DMA bandwidth guide) | the documents disagree |
| FP8 `double_row` | 1299 TFLOPS | chip page |
| BF16 | 667 TFLOPS | chip page |
| FP32 | 181 TFLOPS | chip page |
| ridge, BF16 / FP8 | 230 / 448 FLOP per byte | derived |
| SBUF, all cores | 224 MiB | chip page |

8 x the per-core figures in §2 gives 632 and 1264. The chip page is 3 to 6% higher and states no
clock that explains it; hwspec derives its rate from width and clock. `costmodel` and
`scripts/campaign/roofline.py` carry the chip-page peaks and reject precisions the Tensor Engine does
not multiply (INT8, and MX or FP4 on trn2).

`scripts/bench/calibrate_neuron.py` measures one core, a chip (`--chip`) and its collectives
(`--collectives`). Its read-only HBM probe stops at 2510 GB/s, below what the GEMM stream reaches.

### Under the power limit

All eight cores without a pause, real rows [plow measured]:

| | first minute | slowest | after 9 to 10 minutes |
|---|---|---|---|
| product 128 x 128 x 256, BF16 rows | 153 to 180 ns | 219 to 234 (minute 4) | |
| the same, FP8 rows | 143 to 161 | 207 (minute 4) | |
| two products, `double_row` | 162 to 189 | 245 (minute 4) | |
| prefill of 512 rows | 35.3 ms | 38.5 (minute 7.5) | 37.9 |
| prefill of 2,048 rows, three layers | 8.8 ms | 10.1 (minute 6) | 9.8 |

* One core alone, or rows of ones, gives 111 ns for the first line: kernel times from one core are too good.
* The limit acts within microseconds. In traces a program keeps full speed for its first 10 to 360 us, 0.422 ns a BF16 column
  and 0.212 at the double rate, and has 0.514 and 0.257 for about 91% of its product time. Vector and Scalar keep theirs.
* The budget is the chip's: one or two cores at once are free, four take 20% longer and eight 23 to 39%.
* What costs power, as time of a product against BF16 rows of normal numbers, eight cores:

  | | time |
  |---|---|
  | rows of ones or zeros | 0.77, full speed |
  | half of the outputs of each weight tile zero | 0.88 |
  | half of the features of every row zero | 0.93 |
  | half of all numbers zero, anywhere | 1.00 |
  | every second row zero | 1.07 |
  | FP8 rows, normal rate | 0.94 |
  | FP8 rows, `double_row` | 0.54 |
  | twice as many loads of the stationary side | 1.02 |
  | Vector beside it, 60% busy | 1.05 |
  | Scalar, GpSimd or HBM copies beside it | 1.00 to 1.02 |

  So changing bits draw the power. Zeros help as whole blocks or as a fixed part of the array: clear padding blocks and the
  unused end of a tile. And hide the work of the other engines behind products, it costs almost nothing there.
* A prefill keeps its speed for four to five minutes, products alone for seconds. So time a program for ten minutes before
  its figure is taken for a chip that serves. At 90% load a prefill of 512 rows lost nothing in ten minutes.
* At the limit `double_row` does 1.9 times the products of BF16 rows for the same power.
* `/sys/devices/virtual/neuron_device/neuronN/stats/hardware/power/utilization`: least, most and mean of the last minute in
  percent of the limit. Idle 4 to 11, a prefill 102 to 110 until the chip is held at 98 to 100.
* `neuron_coreM/stats/hardware/ham_throttle/throttle` beside it is the speed of a core, and 255 is full speed: a product's
  time times this value stays the same. An idle core reads 128, with the cause `activity_1`; at the limit the cause is
  `power_3` or `power_4`.

## 10. Decision checklist

Before writing:
1. Which engine limits the op? Compute clocks per engine from §2 and §3, and HBM bytes / 151 B per
   Tensor clock. The largest is the floor; the plan is to hide the rest under it.
2. HBM-bound (decode)? Keep weights FP8 and activations BF16. Compute-bound (prefill)? Use FP8 x FP8
   `double_row`, and at least K = 256 per eviction.
3. Is every operand pair legal (`neuron().matmul`)? Is the checkpoint `e4m3fn`?
4. What is on the partition axis at each step? Count transposes. Zero is normal for
   linear -> norm -> linear.
5. Do all loads move 128 partitions x at least 2 KiB, contiguous, from an HBM layout equal to the SBUF
   layout?
6. Do live tiles fit 212,984 B per partition and 8 PSUM banks, with the next load double-buffered?
7. Which sizes are static, bucketed, or runtime? Is each runtime loop's body large enough to hide its
   back edge?
8. Which descriptors are static (`none`) and which need a register (`hwdge`)?

Before accepting:

9. Values match a NumPy/`ml_dtypes` reference in `nki.simulate`, and the kernel compiles for trn2.
10. On hardware: same values, no spill, limiting engine over 90% busy (compute-bound) or HBM over 60%
    (memory-bound), which are the vendor's own bars [vendor documented: perf guide].

## 11. Sources

| tag above | document (docs in `aws-neuron/aws-neuron-sdk`, commit `1468de8b`, Dec 28 2026) |
|---|---|
| chip page | `platforms/arch/neuron-hardware/trainium2.rst`, `neuron-core-v3.rst` |
| EC2 table | `platforms/arch/neuron-hardware/trn2-arch.rst` |
| trn2 guide | `nki/guides/architecture/trainium2_arch.rst` |
| base guide | `nki/guides/architecture/trainium_inferentia2_arch.rst` (NeuronCore-v2) |
| perf guide | `nki/deep-dives/nki_perf_guide.rst` |
| DMA bandwidth guide, DMA overview, DGE reference | `nki/deep-dives/nki-dma-bandwidth-guide.rst`, `nki/get-started/about/nki-dma-overview.rst`, `nki/deep-dives/nki-dge.rst` |
| scalar page | `nki/deep-dives/nki-scalar.rst` |
| control flow page, LNC page, compile-config pages | `nki/deep-dives/nki-control-flow.rst`, `nki/get-started/about/lnc.rst`, `nki/deep-dives/nki-compile-config.rst`, `nki-compile-config-tshoot.rst` |
| `nki.isa`, `nc_matmul` and other API names | NKI 0.8.1 API reference |
| AWS measured | `aws-neuron/nki-library` at `7c9c531` (Nov 30 2026); the file is named in each tag |
