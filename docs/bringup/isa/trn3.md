# trn3 — AWS Trainium3 (NeuronCore-v4)

| | |
|---|---|
| `IsaLevel` | `IsaLevel::Trn3` (`crates/hwspec/src/isa.rs`), arch flag `trn3`, `compute_cap (4, 0)`, `nki.isa.nc_version.gen4`. `caps()`: `block_scale_mma`; matrix dtypes fp16/bf16/fp8/fp4 |
| ISA table | `IsaLevel::Trn3.neuron()` = `NEURONCORE_V4` in `crates/hwspec/src/aws/isa.rs` |
| `GpuSpec` | `TRAINIUM3` in `crates/hwspec/src/aws/trn3.rs` (`--gpu trn3`) |
| Instances | Trn3 UltraServer Gen1 (64 chips, 16 per server) and Gen2 (144 chips, 4 per server) |
| SKUs plow ships | none. `plowc` refuses to emit for `trn3` |

This file lists what differs from trn2. Engines, tiles, DMA, control flow, toolchain and the checklist
are in [trn2.md](trn2.md) and hold here unless a row below replaces them.

**Everything here comes from vendor documentation. plow has run nothing on Trainium3.** Same sources
and tags as trn2.md (§9 below). Trainium3SR, which keeps weights and KV in SRAM, is a different chip and
is not covered.

## 1. Execution model (deltas vs trn2)

| quantity | trn2 | trn3 | source |
|---|---|---|---|
| SBUF per core | 28 MiB, 224 KiB per partition | 32 MiB, 256 KiB per partition | [vendor documented: trn3 guide] |
| PSUM | 2 MiB, FP32 | 2 MiB, FP32 or BF16 | [vendor documented: trn3 guide] |
| HBM | 96 GiB, 2.9 TB/s | 144 GiB; 4.9 TB/s (chip page, UltraServer table) or 4.7 TB/s (NKI guide). hwspec uses 4.9 | the documents disagree |
| HBM share per core | 362 GB/s, 151 B per Tensor clock | 612 GB/s, 255 B per Tensor clock | derived |
| DMA per core | 368 GB/s | 528 GB/s (16 x 33 B/ns); another page gives 38.4 GB/s per engine | the documents disagree |
| NeuronLink per chip | 1280 GB/s, torus | 2560 GB/s, switched: every chip of an UltraServer is in one address space | [vendor documented: EC2 Trn3 page] |

| engine | trn3 clock | trn3 width (elements/clk) | change |
|---|---|---|---|
| Tensor | 2.4 GHz | 8x128 MX in, 2x128 other in, 128 out | MX mode |
| Vector | 1.2 GHz | 512 FP8/BF16/FP16, 256 other | 1.25x clock, FP8 wide |
| Scalar | 1.2 GHz | 256 FP8/BF16/FP16, 128 other | 2x on 16-bit and FP8 for `tensor_scalar`, `tensor_copy` |
| GpSimd | 1.2 GHz | 128 | width now stated |

[vendor documented: trn3 guide "Compute Engine Specifications"]. The Tensor row gives no FP8 width; the
chip page says FP8 double mode is still supported, so hwspec keeps trn2's `DoubleFp8` rate (UNVERIFIED).

## 2. Matrix instructions

| mode (`MatmulMode`) | operands | max tile M x K x N | MACs/clk | TFLOPS per core |
|---|---|---|---|---|
| `Standard` | as trn2 | 128 x 128 x 4096 (FP32 dst) or 8192 (BF16 dst) | 16384 | 79 |
| `DoubleFp8` | FP8 x FP8 | 128 x 256 x the same N | 32768 | 158 (trn2 figure) |
| `QuadMx` (`nisa.nc_matmul_mx`) | MXFP8/MXFP4, any mix | 128 x 512 x the same N | 65536 | 315 |
| `Fp32` | as trn2 | 128 x 128 x 4096 | 4096 | 20 |

* **OCP FP8 is native**: `float8_e4m3fn` (max 448) is a legal operand, also in `double_row`. It cannot
  meet `float8_e4m3` in one matmul, and one NEFF uses one convention. An `e4m3fn` checkpoint loads
  unchanged, which it does not on trn2.
* N can span all 8 PSUM banks in one instruction. A long N blocks eviction until it ends; size it for
  the pipeline, not for the limit.
* BF16 PSUM: the array still accumulates in FP32, rounds to BF16 on write, and a later `accumulate`
  re-reads and re-rounds. It doubles PSUM capacity and eviction rate, at one rounding per K chunk.
  Keep FP32 for long accumulation groups.
* Background transpose: the hardware runs a transpose beside a matmul by itself. Nothing to enable.
* `nc_matmul` and most Vector, Scalar and GpSimd instructions take index tiles
  (`NkiTensor.indirect(index)`) to gather or scatter along the free axis. Indirect `nc_matmul` needs
  `tile_position=(0, 0)` and a 16-bit or FP8 dtype. This replaces GpSimd gathers for routed rows.

### `nisa.nc_matmul_mx` layout

`nc_matmul_mx(dst, stationary, moving, stationary_scale, moving_scale)`; `dst` FP32 or BF16 in PSUM.

* Data dtypes: `float8_e4m3fn_x4`, `float8_e5m2_x4`, `float4_e2m1fn_x4`. One `_x4` element packs four
  values that are **128 apart along K**: `k = 128*q + p` goes to partition `p`, slot `q`. K = 512 becomes
  `[128, M]` and `[128, N]` of `_x4`.
* One E8M0 scale (`float8_e8m0fnu`) covers a group of 8 partitions x 4 slots = 32 values of K.
* Scales sit in the same 32-partition quadrant as their data, 4 partitions per quadrant starting at
  offset 0, 4, 8 or 12. `[128, M]` data needs a `[128, M]` scale tile with 16 useful partitions. Pack up
  to four scale tiles into one.
* Stationary: P in {32, 64, 128}, free size even and at most 128.
* The group is **not** 32 consecutive K values. Checkpoints with consecutive OCP groups must be
  regrouped: the four slots of a group come from four different consecutive blocks, so their scales
  differ. Quantize for this layout, or dequantize.
* `nisa.quantize_mx` (Vector, SBUF to SBUF) writes data and scales in this layout at 4 elements per
  partition per clock, MXFP8 only. Its input must already be interleaved.

## 3. Memory movement (deltas)

* DMAs take `priority` 0 (highest) to 3, through `dma_copy`, `dma_transpose` and `nki.lnc.sendrecv`. The
  runtime variables `NEURON_RT_DBG_DMA_QOS_SERVICE_LEVEL` and `NEURON_RT_DBG_CC_DMA_QOS_SERVICE_LEVEL`
  count the other way: 3 is highest.
* DMA read-add-write into SBUF (BF16, FP32) exists in hardware but has no `nki.isa` call
  [vendor documented: trn3 guide].
* Another chip's HBM in the UltraServer is an address. `nki.collectives` is still the supported path.

## 4. Instructions trn2 lacks

| instruction | engine | does |
|---|---|---|
| `nc_matmul_mx` | Tensor | §2 |
| `exponential` | Vector | `exp(x - max)` with a running sum: a softmax numerator and denominator in one pass, at 4x Scalar's rate |
| `quantize_mx` | Vector | BF16/FP16 to MXFP8 plus scales |
| `activate2` | Scalar, GpSimd | `activation` with subtract, optional scale and bias, and add/max/min/absmax/absmin reduction |
| `rand2` | Vector | uniform random numbers |

`rand_set_state` and `rand_get_state` gain Vector. The trn3 guide says `activate2` and Traffic Shaping
have no NKI call; NKI 0.8.1 has `activate2` and DMA `priority`.

## 5. Toolchain

As trn2, with `NEURON_PLATFORM_TARGET_OVERRIDE=trn3`. A trn2 NEFF does not target trn3; compile per
level.

## 6. Pitfalls

* Porting a trn2 FP8 kernel: weights rescaled for `float8_e4m3` and `e4m3fn` weights are different
  tensors. Pick one convention for the whole NEFF, including KV.
* Softmax still on Scalar `exp` leaves Vector's 4x path unused.
* MX throughput needs scales and data to arrive together: two DMAs per operand, and the scale one is
  small. Pack scales so its payload per partition clears 2 KiB.
* `priority` in `nki.isa` and the runtime QoS variables run in opposite directions.
* A `quantize_mx` source in PSUM is rejected. Evict first.

## 7. Roofline numbers

Per chip, documented peaks, **not calibrated**.

| ceiling | value | source |
|---|---|---|
| HBM | 4.9 TB/s | chip page |
| DMA | 4.9 TB/s (chip page); 16 x 33 B/ns x 8 cores = 4.2 TB/s (DMA guide) | the documents disagree |
| MXFP8, MXFP4 | 2517 TFLOPS | chip page |
| FP8 `double_row` | no chip figure; 1258 from width and clock | derived (UNVERIFIED) |
| BF16 | 671 TFLOPS | chip page |
| FP32 | 183 TFLOPS | chip page |
| ridge, BF16 / FP8 / MXFP8 | 137 / 257 / 514 FLOP per byte | derived |
| SBUF, all cores | 256 MiB | chip page |

If the DMA guide's 528 GB/s per core is the real limit, one chip cannot draw the full 4.9 TB/s. Measure
this first.

## 8. Decision checklist (on top of trn2)

1. Weights OCP FP8? Use `double_row` with the published bytes. MX only if the scales can be regrouped.
2. Softmax on `exponential`; norms and scales split between Vector and Scalar, which are now close.
3. Gathers by `indirect` index tiles before GpSimd or `swdge`.
4. BF16 PSUM only for short accumulation groups, with accuracy checked against FP32.

## 9. Sources

Documents in `aws-neuron/aws-neuron-sdk`, commit `1468de8b`: `platforms/arch/neuron-hardware/`
`trainium3.rst` and `neuron-core-v4.rst` (chip page), `trn3-arch.rst` (EC2 Trn3 page);
`nki/guides/architecture/trainium3_arch.rst` (trn3 guide); `nki/deep-dives/mxfp-matmul.rst`; the DMA
pages listed in [trn2.md](trn2.md) §9; NKI 0.8.1 API reference.
