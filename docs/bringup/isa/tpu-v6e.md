# Google TPU v6e (Trillium) — `tpu_v6e`

| Item | Value |
|---|---|
| Target | Closed-compiler systolic-array accelerator. The executable unit is a static-shape XLA program compiled from StableHLO (optionally with Pallas/Mosaic `tpu_custom_call` kernels) by `libtpu.so` and loaded via the PJRT C API; plow authors no raw machine instructions. |
| `IsaLevel` (`crates/hwspec/src/isa.rs`) | `TpuV6e` (`arch_flag` `tpu_v6e`) |
| `GpuSpec` (`crates/hwspec/src/google/tpu.rs`) | `TPU_V6E` (`Vendor::Google`, `Arch::TpuV6e`, `compute_cap (6, 0)`; lookup keys `tpu-v6e`, `v6e`) |
| PCI identity | Vendor `0x1ae0`, device `0x006f` (detected via `/sys/bus/pci/devices` without loading `libtpu.so`) |
| `plowrt` feature & runtime | `tpu` (`crates/plowrt/src/device/pjrt.rs`, `crates/plowrt/src/exec/tpu.rs`, `crates/plowrt/src/asr/tpu.rs`) |
| Emitters & kernel catalog | `crates/devgen/src/tpu/`, `scripts/gen_kernels/tpu/{kernels.py,reference.py,harvest.py}` |
| Build & compile | `plowc tpu-emit` / `tpu-asr-emit` / `tpu-cards` + `plowc tpu-build` (`--features tpu`) |
| Architecture design | [docs/arch/32-tpu-backend.md](../../arch/32-tpu-backend.md) |
| Calibrated ceilings & campaign results | `scripts/bench/calibrate_ceilings.py`, [docs/arch/32-tpu-backend.md §16.1](../../arch/32-tpu-backend.md#161-results-by-generation) |

This file describes v6e hardware, execution model, memory/tile rules, Mosaic/Pallas constraints,
toolchain mechanics, and compiler/hardware pitfalls. Model-level benchmark results stay in campaign
reports and runtime docs, not here.

---

## 1. Execution model

| Resource (1 v6e chip) | Specification | Source |
|---|---|---|
| Core count | 1 TensorCore per chip (1 PJRT addressable device per chip) | [vendor documented: Cloud TPU v6e] |
| Matrix units (MXUs) | Two `256 × 256` systolic arrays per TensorCore | [vendor documented: Cloud TPU v6e] |
| Vector unit (VPU) | 128 lanes × 8 sublanes (`8 × 128` native 32-bit vector register), 2 cross-lane units (XLUs), 1 scalar unit | [vendor documented: Cloud TPU v6e], [Pallas TPU layouts] |
| On-chip SRAM | 128 MiB Vector Memory (VMEM) + 1 MiB Scalar Memory (SMEM) per TensorCore | [vendor documented: JAX TPU hardware] |
| SparseCore | 2 SparseCores per chip, each with 16 subcores and 256 KiB VMEM | [vendor documented: JAX TPU hardware] |
| Device memory (HBM) | 32 GiB HBM3 per chip (usable capacity reported by PJRT is slightly lower due to runtime reservations), 1,638 GB/s peak bandwidth | [vendor documented: Cloud TPU v6e], `crates/hwspec/src/google/tpu.rs` |
| Host & inter-chip links | PCIe Gen5 host link; 4 ICI ports providing 800 GB/s aggregate bidirectional inter-chip bandwidth on a 2D torus | [vendor documented: Cloud TPU v6e] |
| Host memory access | HBM is **not** host-addressable; buffers are opaque PJRT handles; every host transfer is an explicit upload or readback | [vendor documented: PJRT C API] |
| Process ownership | Exclusive: one process holds the chip via `libtpu.so`; a second client fails with "already in use" | [measured in plow: `docs/arch/32-tpu-backend.md` §16.1] |

### Hardware visible to a kernel author

Plow emits StableHLO, optionally splicing harvested Pallas/Mosaic `tpu_custom_call` kernels. The
vendor compiler (`libtpu.so`) owns instruction selection, register allocation, physical HBM layouts,
DMA scheduling, and binary serialization. Machine encodings, issue latencies, and a native
disassembler are outside the public interface; warp, register, and SM fields in Plow's shared
`GpuSpec` struct are placeholders on this target.

What **is** visible and directly controls performance:

- **Two `256 × 256` MXUs.** Matmuls stream weight tiles through wide systolic arrays. Small
  batches (e.g., 1–128 rows on a large weight matrix) remain weight-bandwidth-bound rather than
  MXU-bound; count useful rows sharing each weight tile before padding a dimension up to 256.
- **VPU (`8 × 128` register tile) and XLUs.** Elementwise ops, softmax, masks, reductions, and
  quantization run on the VPU. Trailing dimensions determine vector register layout; cross-lane
  transposes, broadcasts, and reductions can dominate fused kernels when misaligned.
- **128 MiB VMEM and 1 MiB SMEM.** Every Pallas kernel block (input tiles, output tiles,
  accumulators, double-buffer slots, and scratch) must fit inside 128 MiB VMEM. Scalar loop
  bounds, page tables, and routed expert indices live in SMEM and drive **scalar prefetch** so
  only referenced HBM blocks are DMA'd. A mask applied *after* loading saves no HBM traffic.
- **SparseCore.** Has a separate programming model for irregular gather/scatter workloads; Plow's
  dense LLM, ASR, and TTS kernels run on TensorCore.
- **ICI vs HBM.** The 800 GB/s ICI figure is chip-to-chip interconnect bandwidth only and does not
  enter single-chip HBM roofline floors.

---

## 2. Matrix / tensor instructions

### MXU operand types and conversion behavior

| Operand type | MXU execution | Accumulator | Notes |
|---|---|---|---|
| `bf16` | Native | `f32` | Native floating-point matmul type [vendor documented: Cloud TPU v6e] |
| `int8` | Native | `s32` | Native integer matmul (W8A8) in both XLA graphs and Mosaic kernels [measured in plow] |
| `int4` | Native (`int4 × int4`) | `s32` | Native in graphs and kernels, half the weight bytes of `int8`, but does not reach the nominal 2× rate over `int8`; mixed `int4 × int8` is **not** implemented in Mosaic kernels [measured in plow] |
| `f8E4M3B11FNUZ`, `f8E5M2` | Converted in-program | `f32` | Accepted as buffer/operand types; native hardware conversion to `bf16` is cheaper than `f8E4M3FN`; preferred 8-bit float format for FP8 KV caches (`f8E4M3B11FNUZ`, exponent bias 11) [measured in plow] |
| `f8E4M3FN` | Converted in-program | `f32` | Accepted as buffer/operand type; halves weight HBM vs `bf16` and trims large-GEMV time modestly, not by 2×; conversion costs more than `int8` or `f8E4M3B11FNUZ` [measured in plow] |
| `f32`, `f16` | Supported (f32 via BF16/multi-pass or VPU) | `f32` | `f32` is reserved for declared numeric islands (norms, softmax sums, router scores, RNG, waveform codecs) and never used for LLM matmul operands (rule R8) |
| `uint8` + 256-entry LUT | Software gather | — | Unusable (orders of magnitude slower); never use table-lookup dequantization [measured in plow] |

Key precision rules:

- Integer weights cast to `bf16` before multiplication execute at the `bf16` MXU rate, not the
  `int8` rate.
- **Mosaic constraints [vendor documented: Pallas TPU details]:**
  - Matmul accumulators/results in Mosaic kernels follow hardware accumulator types (`f32` for
    floating matmuls, `s32` for integer matmuls); integer reductions have restrictions in Mosaic.
  - Shape-specialised cards: every kernel card is traced at fixed static shapes and dtypes.
- **Rounding semantics [measured in plow]:**
  - An XLA graph `f32 → bf16 → f32` round-trip is **elided** by the compiler as a no-op, whereas
    the same cast inside a Mosaic kernel rounds every element to nearest-even. Reference
    statements written in StableHLO to match a Mosaic kernel must emit explicit
    `reduce_precision(8, 7)` (not a cast pair).
  - Algebraically equivalent expressions with different ops (e.g., finite initial max vs `-inf`
    in softmax) can differ by 1 ULP in `bf16`. Emitter pieces intended to verify at 0 ppm against
    their reference must match op for op.

### Grouped-query head packing for short dense attention

For short dense attention with query `[batch, rows, kv_heads, groups, head_dim]`, transposing to
`[batch, kv_heads, rows, groups, head_dim]` and folding `rows * groups` packs all query heads
sharing a KV head into one MXU tile before multiplying by `[batch, kv_heads, head_dim, key_rows]`
and reshaping logits back for masking and softmax. Keep row and group order identical when
reshaping the output.

---

## 3. Memory movement

### Memory spaces and DMA rules

- **HBM → VMEM DMA:** Pallas grids visit blocks in lexicographic order on the single TensorCore.
  Ordering grid axes so consecutive steps reference the same input tile reuses it in VMEM without
  re-fetching from HBM. Making the reduction axis innermost keeps partial sums resident on one
  output tile.
- **Tile alignment [vendor documented: Pallas TPU details; measured in plow]:**
  - Common VMEM block shapes require the trailing two dimensions to be multiples of `8 × 128`
    (unless a dimension spans the entire array).
  - Non-tile-aligned kernel blocks trigger a **whole-array relayout** on every call. Load weights
    pre-transposed (e.g., MoE down weights as `[E, I, H]`) via load-time `WeightPart` transforms
    so blocks are tile-aligned with no in-kernel transpose.
  - **8-bit HBM DMA alignment:** DMA into an 8-bit HBM array requires a row offset aligned to a
    **32-row tile**, and VMEM cannot compile a dynamic unaligned row slice. To update one dynamic
    row in an 8-bit cache, DMA the enclosing 32-row aligned block and select the target row by
    mask (as `put_rows` does).
- **Padding is not free in block layouts:** Padded tile rows are gathered, DMA'd into VMEM, and
  DMA'd back out like real rows. Unpadded tile crossings (`experts_grouped`: sorting routed pairs
  back-to-back into tiles and stepping `(tile, expert)` crossings) avoid moving padded rows while
  preserving VMEM reuse of both tiles and weight blocks.
- **VMEM capacity ceiling (128 MiB):** Large heads or prefill tiles can overflow VMEM scratch
  (e.g., copying a 16 K KV head in one step overflows VMEM, so slot swaps iterate in 2048-row
  kernel steps; prefill MoE uses tiled `experts_grouped` rather than the decode routed kernel).
- **Weight reshapes inside a program:** Reshaping a weight tensor inside StableHLO can force a
  device copy on every launch; keep block layouts as load-time host views (`WeightPart`).

### In-place donated state updates

Updating persistent HBM buffers (KV caches, stream state tables) in place requires **both**:

1. `tf.aliasing_output = <result_index>` on the StableHLO function argument, **and**
2. buffer donation (`Arg::Donate(Buf)`) at `PJRT_LoadedExecutable_Execute`.

Without the alias attribute, `libtpu` silently allocates and copies the entire buffer (2× peak HBM).
Furthermore, **element width matters in XLA vs Pallas [measured in plow]**:

- **16/32-bit state (`bf16`, `f32`):** XLA updates aliased + donated buffers in place with no
  capacity-proportional latency or extra HBM.
- **8-bit state (`f8E4M3B11FNUZ` / `int8`):** plain XLA `dynamic_update_slice` copies the whole
  buffer (and even small 8-bit dynamic update-slices run far slower than row gathers). Packing
  four 8-bit values per 32-bit word restores in-place XLA writes but ruins read streaming rate.
  **Use native 8-bit arrays with aliased Pallas kernels** (`put_rows` fusing KV + scale writes,
  `put_run` for prefill runs, `put_slot` for slot moves), and use row gathers rather than
  dynamic update-slices to shift 8-bit blocks (a pure transpose of 8-bit data costs nothing
  measurable).

### Host transfers

- Host uploads (`PJRT_Client_BufferFromHostBuffer`) transfer from pageable host memory over PCIe
  Gen5. Weights are uploaded once at load (`Arg::Keep`); per-step inputs are packed into minimal
  buffers (e.g., a single `[3, slots]` `in.step` tensor) and invariant step scalars are cached on
  device.
- Host readbacks (`PJRT_Buffer_ToHostBuffer`) synchronize the host on the producer event. Keep
  outputs minimal (token IDs, requested `out.logits` rows only).

---

## 4. Synchronization and ordering

- **Completion model:** There are no device-side wait/successor counters or host-mapped rings.
  Execution completes via `PJRT_Event` (`OnReady`, `IsReady`, `Await`, `Error`). The `OnReady`
  callback thread is unspecified by PJRT **[vendor documented: PJRT C API]**, so callbacks must
  only flip an atomic / unpark and never acquire runtime locks.
- **Chaining vs synchronous launch:** PJRT output `Buf` handles are futures: submitting execution
  `n + 1` with execution `n`'s output handles chains on device without waiting for host readback,
  saving host synchronization overhead compared to synchronous launch + scalar readback.
- **Device loops vs host round-trips:** Because host scalar readbacks stall on synchronization,
  dependent scalar steps can be chained on device (e.g., ASR `greedy_steps` with optional
  `greedy_early_stop` `while` loop). Note that plain XLA graph `cond`/`while` carries per-branch
  and per-iteration overhead, so data-dependent inner-loop skipping inside a layer loses to
  scalar-prefetch Pallas grids.
- **Mixed-group cache aliasing order [measured in plow]:** In launches combining decode and
  prefill row groups over shared KV caches, **every group must write its cache rows before any
  group reads the cache**. Reading a cache before all writes complete creates overlapping old/new
  lifetimes and forces XLA copy insertion to duplicate the entire cache buffer.
- **Pallas software pipelining [vendor documented: TPU pipelining]:** Overlap HBM DMA of the next
  tile with MXU/VPU compute on the current tile using double-buffered VMEM slots; balance tile size
  between amortizing DMA setup and avoiding excess masked compute.
- **Device-to-device executable handoff:** Passing one loaded executable's output `Buf` directly as
  another executable's input within the same `PjrtDevice` client works with zero host copies
  (used in TPU ASR `encoder` → `projection` → `decoder`).
- **Process-wide device turn:** One `PjrtDevice` client per `libtpu.so` is shared across all
  co-hosted models in a `plowrt` process (`CLIENTS` weak cache + RAII `HbmReservation` ledger).

---

## 5. Toolchain as plow uses it

| Stage | Tool / path | Role |
|---|---|---|
| StableHLO emission | `crates/devgen/src/tpu/` (`hlo.rs`, `pieces.rs`, `routed.rs`, `programs.rs`, `asr.rs`, `plan.rs`) | Emits typed static-shape StableHLO `.mlir` modules, `<program>.json` (`ObjectSig`), optional `asr.json`, and `requests.json` for needed Pallas cards. |
| Pallas/Mosaic harvest | `scripts/gen_kernels/tpu/{kernels.py,reference.py,harvest.py,card_spec.py}` | Traces shape-specialised `tpu_custom_call` cards and plain StableHLO reference cards into a digest-checked catalog (invoked directly or via `plowc tpu-emit --harvest <python>`). |
| Kernel catalog cards | `dot8`, `lin8`, `put_rows`, `put_run`, `put_slot`, `experts_routed`, `experts_grouped`, `causal_prefix_attention`, `gated_projection` | Spliced into emitted modules by `crates/devgen/src/tpu/catalog.rs`; digest mismatch is refused. |
| Card verification | `plowc tpu-cards --catalog <dir> --out <dir>` | Emits `check-<card>.mlir` comparing each harvested kernel card on-device against its plain StableHLO reference statement. |
| AOT compile | `plowc tpu-build --lib <libtpu.so> --dir <dir>` (`crates/plowc/src/tpu_build.rs`, feature `tpu`) | Calls `PJRT_Client_Compile` → `PJRT_LoadedExecutable_GetExecutable` → `PJRT_Executable_Serialize` with minimal `CompileOptionsProto` (`num_replicas=1, num_partitions=1`; leaving debug options to library defaults matches a client's full default set while partial debug sets are refused). Writes `objects.json` (`ObjectSet`). |
| Runtime load & exec | `crates/plowrt/src/device/pjrt.rs`, `exec/tpu.rs`, `asr/tpu.rs` | `dlopen`s `libtpu.so` with `RTLD_NOW | RTLD_LOCAL` (`ManuallyDrop`), guards one-time `PJRT_Plugin_Initialize`, verifies `objects.json` + `ObjectKey` + SHA-256 digests, and calls `PJRT_Client_DeserializeAndLoad` only (rule R1 enforced by unit test `no_compile_slot`). |
| Benchmarking & profiling | `plowrt --example packet_bench --tpu`, `scripts/bench/calibrate_ceilings.py`, `PLOW_TICK_TRACE`, XProf Graph Viewer & Memory Viewer | Measures isolated blocks, chained sequences, sustained ceilings, tick timelines, optimized HLO copies/fusions, and compiler-planned peak live buffers. |

**Inspection order when diagnosing a TPU kernel or program:**

1. Inspect emitted `.mlir` for shapes, dot axes, `tpu_custom_call` contracts, and `tf.aliasing_output`.
2. Inspect optimized HLO (XProf Graph Viewer) for unexpected copies, relayouts, transposes, and
   fusion boundaries (a StableHLO transpose alone does not prove a device copy occurred).
3. Inspect XProf Memory Viewer for compiler-planned peak live buffers and timeline for host waits.
4. Measure the enclosing block on hardware with matched precision, populated state, and live-length
   distribution; keep host-synchronized and device-chained timings separate.

---

## 6. Pitfalls

All items below are **[measured in plow]** on v6e unless tagged otherwise:

1. **Missing `tf.aliasing_output` silently copies the whole state buffer.** Donation alone is not
   enough; both the StableHLO argument attribute and `Arg::Donate` are required, or peak HBM
   doubles and step latency scales with buffer capacity.
2. **8-bit state updates copy in plain XLA.** Aliased + donated `dynamic_update_slice` stays in
   place for 16/32-bit arrays, but copies the entire buffer for 8-bit arrays. Use aliased Pallas
   kernels (`put_rows` / `put_run` / `put_slot`) on 32-row aligned blocks instead.
3. **Mixed-launch read-before-write breaks KV aliasing.** In launches with both decode and prefill
   groups, reading a cache before every group has written it forces XLA to duplicate the whole
   cache buffer. Always emit all cache writes before any attention read.
4. **Dynamic unaligned 8-bit DMA and VMEM slicing fail to compile.** VMEM cannot prove alignment
   on a dynamic row slice, and 8-bit HBM DMA requires a 32-row aligned offset. Write the aligned
   32-row block with a row mask (`put_rows`).
5. **Non-tile-aligned kernel blocks force whole-array relayouts.** Keep trailing dimensions
   tile-aligned (`8 × 128` for 16/32-bit, `32`-row tile for 8-bit DMA) by transposing weights at
   load time (`WeightPart`), never reshaping weights inside the program.
6. **Padded tile rows cost full DMA bandwidth.** Every padded row in a Pallas block layout is
   gathered, transferred in, and transferred out like a real row. Prefer unpadded tile crossings
   (`experts_grouped`) over per-expert padded tiles.
7. **8-bit `dynamic_update_slice` is slow; shift with gather.** Moving 8-bit blocks via
   `dynamic_update_slice` runs far below streaming rate; a row gather of the same bytes is much
   faster, and a pure transpose costs nothing measurable.
8. **Few-row graph ops scale by op count, not bytes.** At 1 row, row-local XLA ops run at roughly
   half the speed of 2 rows. Below 4 rows, fuse quantize + int8 dot + rescale into one kernel
   (`lin8`), and carry a 1-row decode step as a 2-row twin through row-local ops (taking row 0 for
   cache write, attention, experts, and head).
9. **Graph `f32 → bf16 → f32` is elided; Mosaic rounds.** XLA removes the cast pair in graphs,
   while Mosaic kernels round to nearest-even. Use `reduce_precision(8, 7)` in StableHLO reference
   statements to match kernel rounding, and match ops verbatim (e.g., `-inf` vs finite softmax
   init) to avoid 1-ULP rounding drift.
10. **Pallas does not automatically beat XLA.** On dense multi-request attention over moderate
    context (e.g., 16 requests × 1024 ctx) and wide vocabulary projections, plain XLA can beat
    Pallas tiles; sliding-window attention is often elementwise-score-bound rather than DMA-bound.
    Always benchmark Pallas cards inside the enclosing block against XLA before adopting.
11. **Post-compile and process-churn slow state.** Short (1-row) device steps run noticeably
    slower immediately after a compile session or after rapid back-to-back processes that each load
    large weights; letting the chip sit idle restores baseline speed, and one long-lived server
    does not drift. Never trust a timing from a fresh process immediately after compilation or
    process churn; compare variants inside one process or after an idle window.
12. **Do not use `uint8` LUT dequantization.** A `uint8` weight decoded through a 256-entry gather
    is orders of magnitude slower than native `bf16` / `int8` / `fp8` conversion.
13. **PJRT ABI and library lifetime.** PJRT function-table slot indices must be derived from
    `pjrt_c_api.h` byte offsets, never by counting declarations. `libtpu.so` must be opened with
    `RTLD_NOW | RTLD_LOCAL` and remain mapped for the lifetime of the process (`ManuallyDrop`).
    Because `libtpu.so` grabs exclusive chip ownership on client creation, inventory/target probing
    must use PCI sysfs (`0x1ae0:0x006f`), never PJRT.
14. **Compilation determinism across calls.** Compiling one module in a fresh process is
    deterministic; compiling multiple modules sequentially in one process alters a few embedded
    identifier bytes, so `.tpx` digests identify a build, not a source module.

---

## 7. Hardware datasheet bounds

Datasheet peaks per v6e chip (`crates/hwspec/src/google/tpu.rs`):

| Metric | Datasheet peak | Notes |
|---|---|---|
| BF16 matrix throughput | 918 TFLOP/s | Two `256 × 256` MXUs [vendor documented: Cloud TPU v6e] |
| INT8 matrix throughput | 1,836 TOP/s | Native `int8 × int8 → s32` [vendor documented: Cloud TPU v6e] |
| HBM3 capacity | 32 GiB | Usable capacity reported by `PJRT_Device_MemoryStats` is slightly lower |
| HBM3 bandwidth | 1,638 GB/s | `GpuSpec` fallback (`bandwidth_measured` unset) |
| ICI bandwidth | 800 GB/s | Bidirectional aggregate across 4 ports (multi-chip only; excluded from single-chip HBM floors) |

For calibrated sustained compute/bandwidth ceilings and model-level roofline tables, run
`scripts/bench/calibrate_ceilings.py` on the target host.

---

## 8. Decision checklist

Before writing or changing a `devgen::tpu` emitter piece or a `scripts/gen_kernels/tpu/` Pallas
card for `tpu_v6e`:

1. **Check capacity first.** Verify `weights + slots × kv_bytes/slot + scratch ≤ usable HBM`
   ([32-tpu-backend.md §3.3](../../arch/32-tpu-backend.md#33-capacity)) before choosing precision
   or slot/context geometry.
2. **Choose precision by hardware support.** Prefer `int8` (W8A8) for native MXU throughput or
   `bf16` for native float; use `f8E4M3B11FNUZ` for 8-bit KV caches and W8A16 only where HBM
   savings justify in-program conversion and parity gates pass.
3. **Verify tile & DMA alignment.** Trailing dims multiples of `8 × 128` for 16/32-bit VMEM tiles;
   32-row aligned blocks for 8-bit HBM DMA; pre-transpose weights at load (`WeightPart`) rather
   than reshaping in-program.
4. **Verify state aliasing.** Every persistent state argument has `tf.aliasing_output` and
   `Arg::Donate`; every 8-bit state write uses an aliased Pallas kernel; in mixed launches, all
   cache writes precede all attention reads.
5. **Budget VMEM (128 MiB).** Confirm input tiles, output tiles, accumulators, and double-buffered
   pipelining fit in VMEM at the widest context/chunk size.
6. **Avoid moving padded or masked data.** Use scalar prefetch (SMEM) or unpadded tile crossings
   so masked/unused blocks are never DMA'd from HBM.
7. **Match reference rounding.** Use `reduce_precision(8, 7)` in StableHLO reference statements when
   verifying Mosaic kernels, and run `plowc tpu-cards` on-device checks.
8. **Measure cleanly.** Compare XLA vs Pallas inside the enclosing block on a settled chip inside
   one long-lived process (never right after a compile burst), and keep host-synchronized vs
   device-chained timings separate.

---

## 9. Sources

- [Cloud TPU v6e (Trillium) architecture](https://docs.cloud.google.com/tpu/docs/v6e)
- [JAX Pallas TPU hardware reference](https://docs.jax.dev/en/latest/pallas/tpu/hardware.html)
- [JAX Pallas TPU kernel details & layouts](https://docs.jax.dev/en/latest/pallas/tpu/details.html)
- [JAX Pallas TPU pipelining](https://docs.jax.dev/en/latest/pallas/tpu/pipelining.html)
- [JAX Pallas scalar prefetch & sparse access](https://docs.jax.dev/en/latest/pallas/tpu/sparse.html)
- [XProf Graph Viewer](https://openxla.org/xprof/graph_viewer) · [XProf Memory Viewer](https://openxla.org/xprof/memory_viewer)
- Repo: [docs/arch/32-tpu-backend.md](../../arch/32-tpu-backend.md), [crates/hwspec/src/google/tpu.rs](../../../crates/hwspec/src/google/tpu.rs), [scripts/gen_kernels/tpu/kernels.py](../../../scripts/gen_kernels/tpu/kernels.py)
