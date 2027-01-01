# trn3 — AWS Trainium3 (NeuronCore-v4)

| | |
|---|---|
| `IsaLevel` | `IsaLevel::Trn3` (`crates/hwspec/src/isa.rs`), arch flag `trn3`, `compute_cap (4, 0)`, `nki.isa.nc_version.gen4`. `caps()`: `block_scale_mma`; matrix dtypes fp16/bf16/fp8/fp4 |
| ISA table | `IsaLevel::Trn3.neuron()` = `NEURONCORE_V4` in `crates/hwspec/src/aws/isa.rs` |
| `GpuSpec` | `TRAINIUM3` in `crates/hwspec/src/aws/trn3.rs` (`--gpu trn3`) |
| Instances | Trn3 UltraServer Gen1 (64 chips, 16 per server) and Gen2 (144 chips, 4 per server) |
| SKUs plow ships | none. `plowc` refuses to emit for `trn3` |

Read [trn2.md](trn2.md) first. Engines, tiles, DMA, control flow, toolchain, the plan table and the
checklist are there and hold here unless a row below replaces them. Tags are trn2.md's.

**plow has run nothing on Trainium3.** Everything here is vendor documentation, or a timing AWS
recorded in its open kernel library. Trainium3SR, which keeps weights and KV in SRAM, is a different
chip and is not covered.

Two silicon steppings have separate compiler targets: `trn3` (sub-version 1) and `trn3pre`
(sub-version 0). `nisa.exponential` needs sub-version 1 [vendor documented: NKI 0.8.1 API and target
table].

## 1. Execution model (deltas vs trn2)

| quantity | trn2 | trn3 | source |
|---|---|---|---|
| SBUF per core | 28 MiB; 212,984 B per partition usable | 32 MiB; 245,752 B per partition usable | [vendor documented: trn3 guide; `nl.tile_size.sbuf_fmax_bytes`] |
| PSUM | 2 MiB, FP32 | 2 MiB, FP32 or BF16 | [vendor documented: trn3 guide] |
| HBM | 96 GiB, 2.9 TB/s | 144 GiB; 4.9 TB/s (chip page, UltraServer table) or 4.7 TB/s (NKI guide). hwspec uses 4.9 | the documents disagree |
| HBM share per core | 362 GB/s, 151 B per Tensor clock | 612 GB/s, 255 B per Tensor clock | derived |
| DMA per core | 368 GB/s | 528 GB/s (16 x 33 B/ns); another page gives 38.4 GB/s per engine | the documents disagree |
| DMA queues | round robin | four priorities, then round robin | [vendor documented: trn3 guide] |

| engine | trn3 clock | trn3 width (elements/clk) | change |
|---|---|---|---|
| Tensor | 2.4 GHz | 8x128 MX in, 2x128 other in, 128 out | MX mode |
| Vector | 1.2 GHz | 512 FP8/BF16/FP16, 256 other | 1.25x clock, FP8 wide |
| Scalar | 1.2 GHz | 256 FP8/BF16/FP16, 128 other | up to 2x on 16-bit and FP8 for `tensor_scalar`, `tensor_copy` |
| GpSimd | 1.2 GHz | 128 | width now stated |

[vendor documented: trn3 guide "Compute Engine Specifications"]. The Tensor row gives no width for plain
FP8. The chip page says FP8 double mode is still there without a rate, so hwspec keeps trn2's
`DoubleFp8` rate (UNVERIFIED).

NeuronLink, per chip, both directions summed [vendor documented: EC2 Trn3 page]. Not every pair of chips
is one hop:

| UltraServer | nearest | in the rack | across racks | total |
|---|---|---|---|---|
| Gen1, 64 chips | 1024 GB/s, direct link to one paired chip | 1024 GB/s, switch over 32 chips | 512 GB/s, link to the peer rack | 2560 GB/s |
| Gen2, 144 chips | 1024 GB/s, switch over the server's 4 chips | 1280 GB/s, switch | 256 GB/s | 2560 GB/s |

Put the heaviest traffic of a tensor-parallel group on the nearest tier.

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
* BF16 PSUM: the array still accumulates in FP32, rounds to BF16 on write (nearest-even or stochastic),
  and a later `accumulate` re-reads and re-rounds. It doubles PSUM capacity and eviction rate, at one
  rounding per K chunk. Keep FP32 for long accumulation groups.
* Background transpose: the hardware runs a transpose beside a matmul by itself. Nothing to enable.

Balances (derived; method in trn2.md §2):

| stream or eviction | trn3 |
|---|---|
| 128 x 128 FP8 weight tile from HBM | 64 Tensor clocks, equal to the shortest matmul |
| 128 x 128 BF16, or 128 x 256 FP8 | 128 clocks |
| 128 x 512 MXFP8 with its scales | 265 clocks; MXFP4 136 |
| evict 128 x 512 FP32 PSUM | 427 ns on Vector or Scalar: two matmuls per eviction |
| evict 128 x 512 BF16 PSUM to BF16 | 213 ns on Vector at its 2x rate: one matmul per eviction. Scalar's "up to 2x" from PSUM is UNVERIFIED |

`QuadMx` therefore pays off only when a loaded weight tile is reused over N above about 265 (MXFP8).
A single-token decode step is HBM-bound in every FP8 mode, and only MXFP4 cuts its bytes.

### `nisa.nc_matmul_mx` layout

`nc_matmul_mx(dst, stationary, moving, stationary_scale, moving_scale)`; `dst` FP32 or BF16 in PSUM.

Data. One `_x4` element packs four values that are **128 apart along K**:

```
k = 128*q + p      ->  partition p, slot q of 4            K = 512 -> [128, M] and [128, N] of _x4
scale group g, free index f  =  partitions 8g .. 8g+7, all 4 slots, column f      (32 values of K)
```

| operand | dtype | shape |
|---|---|---|
| data | `float8_e4m3fn_x4`, `float8_e5m2_x4`, `float4_e2m1fn_x4` | stationary `[P, M]`, P in {32, 64, 128}, M even and <= 128; moving `[P, N]`, N <= 4096 (FP32 dst) or 8192 (BF16 dst) |
| scale | `float8_e8m0fnu`, one per group | same free size as its data; 4 useful partitions in each 32-partition quadrant |

* Scales sit in the quadrant of their data, starting at offset 0, 4, 8 or 12 in it. `[128, M]` data has
  16 useful scale partitions: 0-3, 32-35, 64-67, 96-99. Pack up to four scale tiles into one
  `[128, M]` tile with the four offsets.
* The scale **view must span the quadrants**: `scales[off:128]`, not `scales[off:off+4]`. The short form
  compiles and applies the wrong scales to three quadrants [AWS measured: gpt-oss
  `gate_up_projection_mx.py`].
* The group is **not** 32 consecutive K values. Checkpoints with consecutive OCP groups must be
  regrouped: the four slots of a group come from four different consecutive blocks, so their scales
  differ. Quantize for this layout, or dequantize.
* Everything is contiguous on the free axis. Only row tiling exists, for `_x4` K of 64 or less.
* The hardware maps MXFP4 to MXFP8 before it multiplies, so both run at the same rate.
* DMA cannot cast to or from an MX dtype. Move MX tiles as bytes.
* `nisa.quantize_mx` (Vector, SBUF to SBUF) writes data and scales in this layout at 4 elements per
  partition per clock. MXFP8 output only. Its input must already be interleaved, P a multiple of 32, F
  a multiple of 4. Its scale is twice the OCP sample algorithm's, and 2^-127 for an all-zero group, so
  do not expect byte equality with a host quantizer.
* Interleaving costs a strided copy. Fold it into the write of an earlier Vector or Scalar
  instruction; store MX weights interleaved. Vector runs at half Tensor's clock, so quantize each
  activation tile once and reuse it over many weight tiles.

[vendor documented: MX guide, trn3 guide, `nc_matmul_mx`, `quantize_mx`]

## 3. Tensor indirection

`tile.indirect(index, num_elem)` makes a view whose columns are picked by an index tile, for a gather
(as input) or a scatter (as `dst`) inside a compute instruction. It replaces GpSimd gathers and one-hot
matmuls for columns in SBUF or PSUM. trn2 has nothing like it [vendor documented: tensor indirection
page; `NkiTensor.indirect`].

```
view[p, i] = tile[p, index[16*(p // 16) + i % 16,  i // 16]]
```

| rule | detail |
|---|---|
| data | 2-D `[P, F]`, contiguous, P a multiple of 16 |
| index | `uint16` SBUF tile `[P, K]`, contiguous; offsets run down 16 rows, then to the next column; starts at a partition multiple of 32 and an even column |
| groups | each 16 partitions read their own offsets on Vector, Scalar and GpSimd. On Tensor every group must hold the same offsets |
| bounds | **not checked**, neither on the device nor, for a sliced tile, in the simulator |
| scatter | input contiguous; no offset twice in a group; Scalar cannot scatter into PSUM |
| engine | pass `engine=` explicitly to `tensor_copy`, `tensor_scalar`, `tensor_tensor` |

| accepts a view | operands | engines |
|---|---|---|
| `tensor_copy` | src, dst | Vector, Scalar |
| `tensor_scalar` | data, dst | Vector, Scalar, GpSimd |
| `tensor_tensor` | data1, dst (`data2` cannot) | Vector |
| `tensor_reduce`, `tensor_scalar_reduce`, `tensor_scalar_cumulative`, `exponential` | input, dst | Vector |
| `tensor_copy_predicated` | predicate, dst | Vector |
| `activation`, `activate2` | data, dst | Scalar (GpSimd: `activation` data only) |
| `nc_matmul` | stationary, moving, dst | Tensor; `tile_position=(0, 0)`, 16-bit or FP8 dtype |
| `nc_matmul_mx` | each data tile with its scale tile, same index; dst | Tensor |

* Tensor reads a gathered `stationary` in reverse: row `m` of `dst` uses `offset[M-1-m]`. Store the
  offsets reversed. Its data tile holds at most 128 elements per partition.
* Unequal offsets between groups on Tensor give a wrong result on the device; only the simulator
  rejects them.
* A view is final: slice, reshape or offset the tile before calling `indirect`.
* It selects **columns** (the free axis). Picking rows from HBM is still a `swdge` DMA.

## 4. Memory movement (deltas)

* DMAs take `priority` 0 (highest) to 3, through `dma_copy`, `dma_transpose` and `nki.lnc.sendrecv`. The
  runtime variables `NEURON_RT_DBG_DMA_QOS_SERVICE_LEVEL` and `NEURON_RT_DBG_CC_DMA_QOS_SERVICE_LEVEL`
  count the other way: 3 is highest.
* `dma_engines` masks `swdge` copies only. Masking `hwdge` ones is trn2-only.
* DMA read-add-write into SBUF (BF16, FP32) exists in hardware but has no `nki.isa` call
  [vendor documented: trn3 guide].
* Another chip's HBM in the UltraServer is an address. `nki.collectives` is still the supported path.

Timings that show what layout costs here [AWS measured]:

| copy | rate | file |
|---|---|---|
| FP32 weight gathered one element at a time per partition | 6.5 GB/s, 1.2% of the DMA ceiling | `deepseek_v3_router.py` |
| MX scales, `[4, 18432 B]` per copy | 123.5 GB/s | gpt-oss `gate_up_projection_mx.py` |
| the same bytes packed as `[16, 4608 B]` | 328.1 GB/s | same |

## 5. Instructions trn2 lacks

| instruction | engine | does |
|---|---|---|
| `nc_matmul_mx` | Tensor | §2 |
| `exponential` | Vector | `exp(x - max)` with a running sum: a softmax numerator and denominator in one pass, at 4x Scalar's rate. Sub-version 1 only |
| `quantize_mx` | Vector | BF16/FP16 to MXFP8 plus scales |
| `activate2` | Scalar, GpSimd | `activation` with subtract, optional scale and bias, and add/max/min/absmax/absmin reduction |
| `rand2` | Vector | uniform random numbers |

`rand_set_state` and `rand_get_state` gain Vector. `abs_max` and `abs_min` are new operators, and
`tensor_scalar` accepts `square` and `relu` as its first one. The trn3 guide says `activate2` and DMA
traffic shaping have no NKI call; NKI 0.8.1 has `activate2` and `priority`.

What moves, op by op:

| op | trn2 | trn3 |
|---|---|---|
| FP8 GEMM | e4m3 after a rescale | e4m3fn unchanged; MX when K is regrouped |
| softmax | max on Vector, exp on Scalar | max, then `exponential`, both on Vector |
| PSUM eviction | FP32 at 1x | BF16 at 2x on Vector |
| routed rows, top-k columns | one-hot matmul, GpSimd | `indirect` in the consumer |
| FP8 KV dequantize | Vector 2x, Scalar 1x | wide on both |

## 6. Toolchain

As trn2, with `NEURON_PLATFORM_TARGET_OVERRIDE=trn3`. A trn2 NEFF does not target trn3; compile per
level.

## 7. Pitfalls

* Porting a trn2 FP8 kernel: weights rescaled for `float8_e4m3` and `e4m3fn` weights are different
  tensors. Pick one convention for the whole NEFF, including KV.
* Softmax still on Scalar `exp` leaves Vector's 4x path unused. Compiling it for `trn3pre` fails.
* MX throughput needs scales and data to arrive together: two DMAs per operand, and the scale one is
  small. Pack scales across partitions (§4).
* A `quantize_mx` source in PSUM is rejected. Evict first.
* A wrong MX scale view or an out-of-range indirect offset raises no error. Compare every MX or indirect
  kernel against a NumPy reference, on the device too.
* `priority` in `nki.isa` and the runtime QoS variables run in opposite directions.

## 8. Roofline numbers

Per chip, documented peaks, **not calibrated**.

| ceiling | value | source |
|---|---|---|
| HBM | 4.9 TB/s | chip page |
| DMA | 4.9 TB/s (chip page); 16 x 33 B/ns x 8 cores = 4.2 TB/s (DMA bandwidth guide) | the documents disagree |
| MXFP8, MXFP4 | 2517 TFLOPS | chip page |
| FP8 `double_row` | no chip figure; 1258 from width and clock | an estimate, labelled as one by `costmodel` and `roofline.py`, and refused for certification |
| BF16 | 671 TFLOPS | chip page |
| FP32 | 183 TFLOPS | chip page |
| ridge, BF16 / FP8 / MXFP8 | 137 / 257 / 514 FLOP per byte | derived |
| SBUF, all cores | 256 MiB | chip page |

If the DMA bandwidth guide's 528 GB/s per core is the real limit, one chip cannot draw the full
4.9 TB/s. Measure this first.

## 9. Decision checklist (on top of trn2)

1. Weights OCP FP8? Use `double_row` with the published bytes. MX only if the scales can be regrouped
   and tiles are reused (§2).
2. Softmax on `exponential`; norms and scales split between Vector and Scalar, which are now close.
3. Gathers by `indirect` index tiles before GpSimd or `swdge`; offsets range-checked on the host.
4. BF16 PSUM only for short accumulation groups, with accuracy checked against FP32.
5. Which NeuronLink tier does each collective cross?

## 10. Sources

Documents in `aws-neuron/aws-neuron-sdk`, commit `1468de8b`: `platforms/arch/neuron-hardware/`
`trainium3.rst` and `neuron-core-v4.rst` (chip page), `trn3-arch.rst` (EC2 Trn3 page);
`nki/guides/architecture/trainium3_arch.rst` (trn3 guide); `nki/deep-dives/mxfp-matmul.rst` (MX guide);
`nki/deep-dives/nki-tensor-indirection.rst`; the DMA pages in [trn2.md](trn2.md) §11; NKI 0.8.1 API
reference; `aws-neuron/nki-library` at `7c9c531` for `[AWS measured]`.
