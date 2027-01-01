# trn2 — AWS Trainium2 (NeuronCore-v3)

| | |
|---|---|
| `IsaLevel` | `IsaLevel::Trn2` (`crates/hwspec/src/isa.rs`), arch flag `trn2`, `compute_cap (3, 0)`, `nki.isa.nc_version.gen3`. `caps()` has no GPU instruction family; matrix dtypes fp16/bf16/fp8 |
| ISA table | `IsaLevel::Trn2.neuron()` = `NEURONCORE_V3` in `crates/hwspec/src/aws/isa.rs`: `matmul(a, b)` (is the pair legal, in which mode), `engines("<nki.isa name>")`, engine clocks and widths, tile limits |
| `GpuSpec` | `TRAINIUM2` in `crates/hwspec/src/aws/trn2.rs` (`--gpu trn2`) |
| Instances | trn2.3xlarge (1 chip), trn2.48xlarge and trn2u.48xlarge (16), UltraServer (64) |
| SKUs plow ships | none. No kernels, recipes, tuning records or runtime backend. `plowc` refuses to emit for `trn2` |

trn3 shares this programming model: read this file first, then [trn3.md](trn3.md) for what changes.

**Nothing here is measured in plow on hardware.** Sources: the public Neuron SDK documentation at
`aws-neuron/aws-neuron-sdk` commit `1468de8b` (Dec 28 2026) and the NKI 0.8.1 API reference (§9).
`[compiled in plow]` = compiled to a trn2 NEFF with neuronx-cc 2.29.40821, or run in the NKI CPU
simulator, without a device. Figures the documents give only for NeuronCore-v2 are marked `(v2)`.

AWS publishes no machine encoding. `nki.isa` (`nisa`) is the lowest documented level; `nki.language`
is `nl` below.

## 1. Execution model

There are no threads, warps or blocks. One NeuronCore runs one program, written as tiles, and the
compiler turns it into one instruction stream per engine.

| quantity | trn2 | source |
|---|---|---|
| NeuronCores per chip | 8, independent | [vendor documented: chip page] |
| partitions | 128. A tile is `[P <= 128, F...]`: P is parallel lanes, F is time | [vendor documented: base guide] |
| sequencers | Tensor, Vector, Scalar, GpSimd, Sync; asynchronous, ordered by hardware semaphores the compiler inserts | [vendor documented: base guide] |
| scalar registers | 64 x 32-bit per sequencer. neuronx-cc cannot spill them (`NCC_IGCA094`) | [vendor documented: `nki.isa.VirtualRegister`; compile-config troubleshooting] |
| SBUF | 28 MiB = 128 x 224 KiB. Every engine reads it; software-managed, no cache | [vendor documented: trn2 guide] |
| PSUM | 2 MiB = 128 x 16 KiB = 8 banks x 2 KiB per partition (512 FP32). Tensor's only destination | [vendor documented: trn2 guide, base guide] |
| HBM | 96 GiB, 4 stacks; 2.9 TB/s (chip page, instance table) or 3 TB/s (trn2 guide). hwspec uses 2.9 | the documents disagree |
| HBM share per core | 362 GB/s, or 151 B per Tensor clock | derived: 2.9 TB/s / 8 |
| DMA | 16 engines per core. Aggregate 368 GB/s per core (23 B/ns per engine); another page gives 27.2 GB/s per engine | [vendor documented: DMA bandwidth guide; DMA overview] the documents disagree |
| LNC | `LNC=2` pairs two cores that share an HBM stack into one logical core: two programs (`nl.program_id()`) in one NEFF. 1 and 2 are the only values | [vendor documented: LNC page] |
| chip to chip | NeuronLink-v3, 1024 GB/s per chip inside the instance (4x4 torus), 256 GB/s more across an UltraServer | [vendor documented: EC2 Trn2 page] |
| HBM generation, bus width | not stated. hwspec: `MemKind::Hbm`, 4 x 1024 bits from the stack count | |

Engines (elements per clock):

| engine | clock | width | reads and writes | job |
|---|---|---|---|---|
| Tensor | 2.4 GHz | 2x128 BF16/FP16 in, 4x128 FP8 in, 128 out | SBUF in, PSUM out | matmul, transpose |
| Vector | 0.96 GHz | 512 BF16/FP16, 256 other | SBUF, PSUM | reductions, two-tensor math, copies |
| Scalar | 1.2 GHz | 128 | SBUF, PSUM | nonlinear functions with scale and bias, copies |
| GpSimd | 1.2 GHz | 8 x 512-bit processors; no width stated | SBUF only | gather, top-k, masks, integer math |
| DMA | | §3 | any memory | copy, transpose, cast, reduce |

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
| `Fp32` | FP32 x FP32 | 128 x 128 x 512 | 4096 | 20 |

[vendor documented: trn2 guide, `nc_matmul`]. MACs = 128 x K (FP32: a quarter) reproduce the stated
TFLOPS at 2.4 GHz within 2%. FP8 x BF16 at the `Standard` rate and TF32 x FP32 at the `Fp32` rate are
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

* Accumulation is FP32, inside the array and in PSUM. `dst` must be FP32.
* `accumulate`: the first matmul into a PSUM tile overwrites (`False`), the rest add (`True`). K > 128
  is a chain of them: a *matmul accumulation group*.
* `double_row` layout: split K in halves and stack them on the first free axis: `[128, 2, M]` and
  `[128, 2, N]`, K index `k = 128*h + p`. Pad an odd K with zeros. It excludes column tiling and
  transpose.
* Row/column tiling (`tile_position`, `tile_size` in {32, 64, 128}) runs several small matmuls in
  parallel. NKI derives the real tile size from the stationary shape, so pass the same value.
* Transpose: `nisa.nc_transpose(engine=tensor)` up to 128 x 128, bit-accurate. FP8 input gives 16-bit
  PSUM output with a zero high byte.
* Structured sparsity (4:16 up to 1:2) exists in hardware. No `nki.isa` argument exposes it.

### Cost model for planning

| item | clocks | source |
|---|---|---|
| MM | `max(N, 64)` Tensor clocks: 512 for a full tile | [vendor documented: base guide "Performance Consideration"] (v2) |
| LS | `M / 4` Tensor clocks, in the background of the previous MM | same (v2) |
| full tile (N = 512) | 512 clocks = 213 ns | derived |
| Vector, Scalar | F engine clocks for one input tile, 2F for two (divide by 4 or 2 in Vector's wide mode) | [vendor documented: base guide, trn2 guide] |
| any short or dependent instruction | add about 100 engine clocks | [vendor documented: base guide] (v2) |
| runtime-loop back edge | waits for every engine; about 8 to 22 us reported | [third party: AWS `nki-library` GLM-5.3 kernel comments] (UNVERIFIED) |

* Put the operand with the **long** free axis in `stationary` when the other one is short. A decode
  GEMV is weights stationary, activations moving [vendor documented: perf guide Opt #7].
* Swapping stationary and moving also transposes the result for free. Choose the order that puts the
  next op's reduction or contraction axis where it needs to be (Opt #8).

### Which engine for which op

| op | mapping | notes |
|---|---|---|
| dense / expert GEMM | Tensor; FP8 x FP8 `double_row` when compute-bound, FP8 weight x BF16 activation when HBM-bound | scale factors: one multiply per row or column after PSUM |
| PSUM eviction + scale + bias + activation | one `nisa.activation(op, data=psum, scale, bias)` on Scalar, or `tensor_scalar` on Vector | fuse: the combination costs the same as the bare op |
| RMSNorm | `tensor_scalar_reduce` / `activation_reduce` (free axis) or a Tensor ones-vector matmul (partition axis) | pick by the neighbours' layout |
| softmax | max: Vector `tensor_reduce`; exp with sum: Scalar `activation_reduce`; divide: Vector or Scalar | trn3 has one instruction for exp and sum |
| QK, PV | Tensor. hd 256 = 2 x 128 K steps, hd 512 = 4 x 128; halve both with `double_row` | rows are the contraction axis of PV: a `[rows, hd]` V loads without a transpose |
| RoPE | Vector `scalar_tensor_tensor` / `tensor_tensor` on precomputed sin, cos | |
| router top-k | GpSimd `topk` (BF16 values, groups of 16 partitions), or Vector `max8` + `nc_find_index8` for k <= 8 | |
| gather / scatter rows | DMA `swdge` from HBM; GpSimd `local_gather` / `nc_n_gather` in SBUF | compute instructions have no indirection (trn3 does) |
| causal / sliding mask | GpSimd `affine_select`, or Vector `range_select` | |
| argmax | Vector `max8` + `nc_find_index8` per partition, then reduce over partitions | |

## 3. Memory movement

Every HBM access is a DMA the program issues. Nothing is cached or prefetched for you.

| instruction | moves | rules |
|---|---|---|
| `nisa.dma_copy` | HBM <-> SBUF, HBM <-> HBM, SBUF <-> SBUF | casts through FP32 when dtypes differ |
| `nisa.dma_transpose` | HBM or SBUF -> SBUF, last axis to partitions | 2- and 4-byte dtypes only, **not FP8**. At best 90% of DMA bandwidth from HBM, 50% SBUF to SBUF |
| `nisa.dma_compute` | DMA with scale and reduce | |
| `nki.lnc.sendrecv`, `sendrecv_compute` | between the two cores of an `LNC=2` pair | the `nki.isa` names are deprecated |
| `nki.collectives` | across ranks | run by the collective cores |

[vendor documented: `nki.isa`, trn2 guide, DMA overview]

Payload rule: one DMA engine serves 8 partitions. Move P = 128 and **at least 2 KiB, better 4 KiB,
contiguous per partition**. Below 256 B per partition the transfer is mostly overhead (about 1300 ns
from semaphore to start) [vendor documented: DMA bandwidth guide].

| dtype | F for 2 KiB | F for 4 KiB |
|---|---|---|
| FP32 | 512 | 1024 |
| BF16, FP16 | 1024 | 2048 |
| FP8 | 2048 | 4096 |

So store weights in HBM as `[K = 128, N]` chunks with N long, in the exact SBUF layout (including the
`double_row` split). A load is then one contiguous copy with no transpose.

Who builds the descriptor (`dge_mode`):

| mode | built by | use for | cost |
|---|---|---|---|
| `none` | host, before load | static addresses: streamed weights | HBM for each descriptor |
| `hwdge` | hardware block, 2 per core, from the Scalar or Sync sequencer | addresses from a register: KV slot, loop index, expert id | about 600 ns per instruction; hide it under compute. No indirection |
| `swdge` | GpSimd | index-tile gather and scatter | GpSimd time |
| `unknown` | compiler's choice | the default | |

[vendor documented: DGE reference]. `hwdge` transposes and indirect `swdge` ones take 2-byte dtypes only.

Access inside SBUF and PSUM:
* Up to 4 free axes, each with a 16-bit size and a signed 16-bit stride; no partition stride.
* Start partition: 0 for more than 64 partitions, 0 or 64 for 33 to 64, a multiple of 32 up to 32.
* Inner stride above 16 bytes halves the port bandwidth [vendor documented: base guide] (v2).
* Cross-partition moves: whole halves or quadrants with a Vector/Scalar copy; any permutation inside
  32 partitions with `nc_stream_shuffle`; anything else is a transpose.

## 4. Ordering

* You do not write semaphores. The compiler derives them from tile reads and writes. To constrain it:
  `with nl.no_reorder()`, or `instr.schedule_after(...)` / `schedule_before(...)` within one block.
* `nki.lnc.core_barrier(data, cores=(0, 1))` orders shared-HBM accesses of an `LNC=2` pair.
* Both programs of an `LNC=2` NEFF must take the same device-side control flow. Different trip counts
  deadlock or corrupt [vendor documented: LNC page]. Keep their shared-HBM allocations symmetric.

| construct | resolved | use |
|---|---|---|
| Python `for` / `if` | when traced: straight-line code | small counts, and anything inside `no_reorder` |
| `nl.fori_loop(lo, hi, body)` | on the device; `hi` may be an int32 `nisa.scalar_load` | runtime lengths: context blocks, routed rows |
| `nl.fori_loop(..., unroll=True)` | by the compiler; constant bounds | long static loops: traced once |
| `nl.while_loop`, `nl.if_else` | on the device | |

* Use few runtime loops, around large bodies, and cover lengths with a small set of buckets.
* Shapes are static. Strides and counts of some operands can come from a register
  (`NkiTensor.ap` with `nisa.NkiScalar`): `moving` and `dst` of `nc_matmul`, not `stationary`.

## 5. Toolchain

| piece | what it is |
|---|---|
| `nki` (Python wheel, Apache-2.0) | traces a kernel into NKI IR; `nki.simulate` runs it on the CPU |
| `neuronx-cc` (proprietary) | compiles to a NEFF for a named target. Needs no device |
| NEFF | the executable: every engine's stream plus static DMA descriptors, for a fixed LNC degree |
| `libnrt.so` | loads and executes NEFFs (`nrt_load`, `nrt_execute`); inputs may alias outputs, so KV updates in place |

None of it is in `flake.nix`, and plow has no build step for it.

```bash
export NEURON_PLATFORM_TARGET_OVERRIDE=trn2   # compile for trn2 on any x86-64 Linux host
export NEURON_LOGICAL_NC_CONFIG=1             # LNC degree; must match at compile and at run time
```

One full-tile FP8 matmul (the same shape as the probe kernel `[compiled in plow]`, which wrote FP32):

```python
def fp8_tile(w, x):                       # HBM: w [128, 2, 128] e4m3, x [128, 2, 512] e4m3
    out = nl.ndarray((128, 512), dtype=nl.bfloat16, buffer=nl.shared_hbm)
    sw = nl.ndarray((128, 2, 128), dtype=w.dtype, buffer=nl.sbuf)
    sx = nl.ndarray((128, 2, 512), dtype=x.dtype, buffer=nl.sbuf)
    ps = nl.ndarray((128, 512), dtype=nl.float32, buffer=nl.psum)
    so = nl.ndarray((128, 512), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.dma_copy(dst=sw, src=w); nisa.dma_copy(dst=sx, src=x)
    nisa.nc_matmul(dst=ps, stationary=sw, moving=sx, accumulate=False,
                   perf_mode=nisa.matmul_perf_mode.double_row)
    nisa.tensor_copy(dst=so, src=ps)      # evict PSUM; fuse scale or activation here instead
    nisa.dma_copy(dst=out, src=so)
    return out
```

Allocation and scheduling: neuronx-cc decides by default. `nki.compiler.CompileConfig(
allocation=Allocation.LINEAR, scheduling=True)` hands both to NKI, where running out of SBUF is an
error that names the largest live tile. `address=(partition, byte)` pins a tile.

Inspect: Neuron Explorer per-engine timeline. Read, in order, the idle gaps of the limiting engine,
the semaphore it waits on (an engine name, or `q...` for a DMA), spill save/reload bytes, and the load
repeat factor per tensor.

## 6. Pitfalls

**Dtypes and numerics**
* `float8_e4m3fn` checkpoint bytes read as `float8_e4m3` turn every `0x78..0x7E` into inf or NaN. All
  other bytes read the same. Halving the value and doubling the tensor's scale is exact except for odd
  subnormals; rescaling by 448/240 re-rounds almost every code
  [vendor documented: `nc_matmul`; checked with `ml_dtypes`].
* One NEFF uses one FP8 convention: never mix `float8_e4m3` and `float8_e4m3fn` tensors in a program
  [vendor documented: `nki.isa` matmul validation].
* Overflow when narrowing FP32 to `float8_e4m3`: the simulator writes bytes above `0x77`. What the
  hardware writes is not documented (UNVERIFIED): clamp to +-240 until it is measured.
* FP8 KV and activations quantize against 240, not 448.
* A per-output-channel weight scale multiplies after PSUM. A scale that varies along K (block or MX
  scales) cannot: dequantize the tile to BF16 on Scalar or Vector first.

**PSUM and matmul**
* Accumulating onto a PSUM tile that `memset` or `tensor_copy` initialized is undefined on v3. Start
  every group with `accumulate=False` [vendor documented: `nc_matmul`].
* `dst` must fit one PSUM bank per partition: N <= 512. At most 8 full results are in flight.
* FP32 matmuls run at a quarter rate. Narrow to BF16 first unless accuracy needs it.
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
* One HBM tensor addressed by a runtime offset must stay under 4 GiB: split larger KV pools
  [third party: AWS `nki-library` GLM-5.3 notes].

**DMA**
* Many small loads are limited by DMA packets, not by bandwidth, and HBM channel interleaving does not
  help. Coalesce [vendor documented: DMA bandwidth guide].
* There is no FP8 DMA transpose. Lay FP8 weights out for the matmul offline; transpose FP8 activations
  on Tensor and account for its 16-bit output.
* `swdge` takes GpSimd away from masks and top-k.

## 7. Roofline numbers

Per chip, documented peaks. **None is calibrated**: a percentage against these is not a plow
efficiency figure ([target.md](../target.md) §3).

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
clock that explains it; hwspec derives its rate from width and clock.

Calibrate before sizing anything, one core and then all eight: HBM read with 4 KiB per partition; a
back-to-back full-tile matmul per mode; the FP8 byte map and overflow byte; the runtime-loop back
edge. Register the HBM result in `TRAINIUM2.mem.bandwidth_measured`.

## 8. Decision checklist

Before writing:
1. Which engine limits the op? Compute clocks per engine from §2, and HBM bytes / 151 B per Tensor
   clock. The largest is the floor; the plan is to hide the rest under it.
2. HBM-bound (decode)? Keep weights FP8 and activations BF16. Compute-bound (prefill)? Use FP8 x FP8
   `double_row`.
3. Is every operand pair legal (`neuron().matmul`)? Is the checkpoint `e4m3fn`?
4. What is on the partition axis at each step? Count transposes. Zero is normal for
   linear -> norm -> linear.
5. Do all loads move 128 partitions x at least 2 KiB, contiguous, from an HBM layout equal to the SBUF
   layout?
6. Do live tiles fit 28 MiB and 8 PSUM banks, with the next load double-buffered?
7. Which sizes are static, bucketed, or runtime? Is each runtime loop's body large enough to hide its
   back edge?
8. Which descriptors are static (`none`) and which need a register (`hwdge`)?

Before accepting:

9. Values match a NumPy/`ml_dtypes` reference in `nki.simulate`, and the kernel compiles for trn2.
10. On hardware: same values, no spill, limiting engine over 90% busy (compute-bound) or HBM over 60%
    (memory-bound), which are the vendor's own bars [vendor documented: perf guide].

## 9. Sources

| tag above | document (docs in `aws-neuron/aws-neuron-sdk`, commit `1468de8b`) |
|---|---|
| chip page | `platforms/arch/neuron-hardware/trainium2.rst`, `neuron-core-v3.rst` |
| EC2 Trn2 page | `platforms/arch/neuron-hardware/trn2-arch.rst` |
| trn2 guide | `nki/guides/architecture/trainium2_arch.rst` |
| base guide | `nki/guides/architecture/trainium_inferentia2_arch.rst` (NeuronCore-v2; later guides give only the differences) |
| perf guide | `nki/deep-dives/nki_perf_guide.rst` |
| DMA bandwidth guide, DMA overview, DGE reference | `nki/deep-dives/nki-dma-bandwidth-guide.rst`, `nki/get-started/about/nki-dma-overview.rst`, `nki/deep-dives/nki-dge.rst` |
| control flow page, LNC page, compile-config troubleshooting | `nki/deep-dives/nki-control-flow.rst`, `nki/get-started/about/lnc.rst`, `nki/deep-dives/nki-compile-config-tshoot.rst` |
| `nki.isa`, `nc_matmul` and other API names | NKI 0.8.1 API reference |
| GLM-5.3 notes | `aws-neuron/nki-library`, `models/glm53_trn2` |
