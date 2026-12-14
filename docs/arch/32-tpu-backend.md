# 32 — Google TPU backend

> **Status: implemented on v6e for routed LLM decoders, ASR serving, offline TTS replay, and
> distribution verification; generic `PacketRuntime` lowering, online TTS HTTP/streaming serving,
> multi-chip TP, and non-v6e generations remain design.**
>
> **Implemented on v6e:** `devgen::tpu` family emitters (routed LLM + ASR), harvested Pallas/Mosaic
> kernel catalog (`scripts/gen_kernels/tpu/`), `plowc` subcommands (`tpu-emit`, `tpu-cards`,
> `tpu-asr-emit`, `tpu-asr-block`, `tpu-build`), `plow_asset::tpu_object`, PJRT device layer
> (`crates/plowrt/src/device/pjrt.rs` with process-wide HBM reservation ledger and R1 test),
> `TpuPrograms` + `TpuEngine` under `ServeEngine::Tpu(CpuServe)` (slot compaction, context attend
> ladders, mixed decode+prefill, host sampling/logits, device slot copy, host session parking),
> multi-model TPU ASR serving & streaming (`crates/plowrt/src/asr/tpu.rs`), shared-weight multi-width
> offline TTS replay, and sysfs target detection + bundle verification (`crates/plowrt/src/dist/tpu.rs`).
>
> Hardware and ISA constraints live in `docs/bringup/isa/tpu-v6e.md`; hardware measurements live
> in §16.1.
> TPU facts are tagged **[doc]** (Google docs, the PJRT C header, the StableHLO spec, JAX
> source), **[re]** (unofficial reverse-engineering notes on one libtpu build; a hypothesis),
> **[open: En]** (settled by experiment n in §16) or **[meas]** (§16.1 and `tpu-v6e.md`). Plow facts
> are from the code. Sizes marked ≈ are computed from packet geometry or nominal parameter counts,
> not measured.

Plow cannot ship its own kernels to a TPU: the only executable unit is a whole static-shape XLA
program compiled by Google's closed `libtpu.so`. This backend therefore compiles each program to
one such executable ahead of time. The chapter defines how the plow contract (prebuilt objects,
no compiler in `plowrt`) is kept, and how token batching, prefill/decode, the KV cache, the mux,
and speech/packet pipelines map onto a device that offers buffer handles instead of pointers.

**Scope.** The chapter is written by capability, not by model: dense decoders, decoder
variants (per-layer attention geometry, shared caches, large lookup tables, routed experts),
and speech/packet pipelines (encoders, host-driven decoders, codecs, second-stage decoders). A
model is supported when every capability its programs use is lowered (§3); model names appear only
as examples. LLM programs ship in **native bf16**, **block fp8**, or **int8 (W8A8)**; speech
pipelines additionally use **W8A16** (FP8 weight storage with BF16 activations) and **f32**
waveform decoders where parity requires it (R8). TPU generations are data (§1.1): nothing below
depends on a particular one. Rejected at emit until designed: latent (MLA) caches, recurrent state
families, speculative decoding, multi-chip TP.

---

## 1. What the device gives us

| Property | TPU | Consequence |
|---|---|---|
| Lowest public interface | PJRT C API of `libtpu.so`, input StableHLO **[doc]**; no public ISA | no `runtime/tpu/` interpreter |
| Prebuilt code | `PJRT_Executable_Serialize` / `PJRT_Executable_DeserializeAndLoad`; the blob is platform- and library-version-specific **[doc]**, and sensitive to topology and device assignment **[doc/re]** | the object kind: plowc makes it, plowrt loads it |
| Custom kernels | a Pallas/Mosaic kernel is a `tpu_custom_call` op carrying MLIR bytecode inside the module **[doc]** | spliced in at build time, never loaded separately |
| Shapes | static; bounded dynamism at best **[doc]** | one executable per packet program |
| Element types | StableHLO defines `bf16`, `f16`, `f32`, `f64`, `f8E4M3FN`, `f8E4M3B11FNUZ`, `f8E5M2`, `i8`…`i64` **[doc/meas]**; bf16 is the native floating matmul type, int8 runs natively on the matrix unit **[meas]** | declared precision forms only (R8, §3.2) |
| Memory | HBM is not host-addressable; no reserve/map; buffers are handles; inputs are donatable by default (`non_donatable_input_indices` opts out) **[doc]** | no pointer table, no VMM, no host `memcpy` into KV or into a state table |
| Completion | `PJRT_Event` (`OnReady`, `IsReady`, `Await`, `Error`) **[doc]** | no device counters; host sequence accounting (§6.3) |
| Ownership | one process holds the chips exclusively **[meas]** | all models, pipelines, replicas and metrics share one `plowrt` |
| Compiler location | inside `libtpu.so` | "no compiler in plowrt" is behavioural (R1) |

### 1.1 Generations

A generation is a row of data. plowrt never branches on it; an object is bound to one through
its compatibility key (§5.2).

| Generation | isa tag | HBM per PJRT device **[doc]** | PJRT devices per chip |
|---|---|---|---|
| v5e | `tpu_v5e` | 16 GiB | 1 |
| v6e | `tpu_v6e` | 32 GiB | 1 |
| v5p | `tpu_v5p` | 95 GiB | 1 |
| tpu7x | `tpu_7x` | 96 GiB | 2 |

A *chip* is not always one PJRT *device*; §7.4 keeps them apart.

**Adding a generation** touches data only:

1. a row here, an `hwspec` entry (PCI device id, HBM, devices per chip) and an isa tag;
2. objects rebuilt against that target — blobs do not move between generations;
3. the generation-dependent measurements rerun and recorded (E4, E5, E7, E9, E17, E21);
4. kernel-catalog cards re-harvested, since kernel block sizes are tuned per generation
   (§10.2), and tunedb entries keyed by the new fingerprint.

No rule, signature kind or runtime path in this chapter is specific to a generation. What a
generation changes is capacity (§3.3) and measured constants.

## 2. Rules

- **R1. plowrt never compiles.** The compile entry points (`PJRT_Client_Compile`,
  `PJRT_Compile`, PhaseCompile) keep their slots in the mirrored C table (ABI layout) but have
  no safe wrapper in `plowrt`; a test asserts no call site. The object build reaches them
  through one unsafe generic table call whose argument structs it owns. Load refuses, by
  name, an object whose compatibility key (§5.2) differs from the live device. There is no
  fallback.
- **R2. The packet stays the contract.** Program set, tensor table, rungs, buckets, `max_ctx`,
  `serve.json`, `packet_pipeline.json` and weight binding come from the packet. Each model
  object names its source packet program (or declared program sequence, §9.2) and is
  **semantically equivalent** to it (§10.1) under its declared specialization; pairing is by
  `PLOW_PACKET_HASH`, as for a cubin.
- **R3. Specialized executables, no interpreter.** A packet program may have several objects,
  one per declared specialization (context bucket, sampling, K steps). Auxiliary objects
  (`kvcopy`, `rowio`) have their own typed effect contract bound to the packet hash. There is
  no generic interpreter written in StableHLO.
- **R4. State is device-resident, full-capacity and donated.** Persistent state has one shape
  for all programs of a packet, so any object accepts any other's results without repacking.
  This holds for KV caches and for the slot-indexed state tables of pipeline packets alike.
- **R5. `libtpu.so` is dlopen'd, pinned and not redistributed** (licence: Google Cloud terms).
- **R6. No model branches in plowrt.** Model shape lives in the packet and in typed object
  signatures (§5.3). Pipeline control flow stays in the existing named drivers (§9).
- **R7. Host access to device tensors is declared.** Every way a driver touches a packet tensor
  (full write, row write, row copy, read) is listed per tensor in `objects.json`; an access
  outside the declaration is refused by name. Nothing is emulated by reading a tensor back,
  editing it and re-uploading it.
- **R8. Precision forms.** A `tpu_*` LLM packet is **native bf16**, **block fp8** or
  **int8 (W8A8)**; every model of the target set must exist in at least one, and the LLM emitter
  refuses other forms (MXFP4, Q8, fp16 weights, f32 matmul operands). Experimental speech packets
  additionally use power-of-two scaled **FP8 weight storage with BF16 activations (W8A16)** for
  memory-bound ASR/TTS decoders and **f32** for neural waveform codecs where the PCM contract
  requires it. f32 otherwise survives only as declared islands inside a program (§3.2). The int8
  form was first refused and is now the preferred one where a checkpoint has it: integer operands
  are what the matrix unit runs fastest (§16.1).

## 3. Capabilities

### 3.1 Capability classes

The baseline is a dense bf16 decoder with one attention geometry and one cache per layer.
Each row is a capability a packet may use beyond it, and where this chapter answers it. A
model is supported when all the capabilities of all its packets are.

| Class | Capability | What it asks of the backend | § |
|---|---|---|---|
| Decoder | per-layer attention geometry | head dimension, KV head count, window, rotary span and projection sharing are per layer, not global | 8.1 |
| Decoder | sliding-window caches | power-of-two rings with a mask beside full-context caches | 7.1, 7.3 |
| Decoder | shared caches | a layer reads another layer's cache and writes none | 8.2 |
| Decoder | large lookup tables | per-token gathers from tables of several GiB | 8.2 |
| Decoder | routed experts | top-k of E expert MLPs per row; weights reached on GPU through device-pointer tables | 8.3 |
| Decoder | host token policy | grammar masks, forced tokens, guided draws, logprobs on the logits row | 8.4 |
| Pipeline | forward encoders | a role is a chain of programs at a capacity ladder | 9.2 |
| Pipeline | encoder → decoder handoff | encoder rows replace prompt embeddings at prefill | 9.4 |
| Pipeline | host-driven decode loops | a data-dependent number of small launches (transducer greedy search) | 9.5 |
| Pipeline | slot-indexed stream state | per-stream rows of whole state tables, addressed by host-written lanes | 9.3 |
| Pipeline | codecs and vocoders | conv / conv-transpose signal programs, stateless or streaming | 9.6 |
| Pipeline | second-stage decoders | a program that consumes another program's hidden rows on device and samples in-program | 9.7 |
| Pipeline | media sidecars | encoder packets whose rows are injected by content key; bidirectional spans | 8.5 |

Host work is not a capability of the backend and does not change: audio decode and feature
extraction, tokenizers and text rules, endpointing, a packet whose executor is `host`.

For the routed decoder, the checkpoint adapter resolves tensor names, transposed projections,
tied embeddings and per-layer key/value sharing when it builds the ordered weight inventory.
Each layer binds its attention, dense branch, router and expert operands to indices in that
inventory. Decode, prefill, mixed launches and reference checks all lower from those bindings.
Object signatures retain the checkpoint names and packed-weight parts for loading.

### 3.2 Precision forms

Three forms, for all packets (R8). A recipe picks one per packet.

| Form | Weights | Arithmetic | Scales |
|---|---|---|---|
| **Native bf16** | bf16 | bf16 operands on the matrix unit, f32 accumulation | none |
| **int8 (W8A8)** | int8 with one f32 scale per output row (checkpoint twins `int8/<name>`, `int8/<name>_scale`), embedding and head included | each activation row quantized to int8, its largest magnitude on 127; exact integer products with i32 accumulation, then both scales | `weight` (per output row) and program-internal (per activation row) |
| **Block fp8** | e4m3 with a scale grid per 128×128 weight block (`w_scale f32[⌈N/128⌉][K/128]`, checkpoint layout `hf-fp8-block128`) | activations quantized per group of 128 along K (`QUANT_FP8_BLOCK128`, `a_scale f32[K/128][M]`); block dot products, then scale | part of the packet; `weight` (grid) and program-internal (activation) |

- **Block fp8 is defined for GEMM-class ops** (`GEMM_FP8_BLOCK128*`, `GEMM_FP8_BLK`,
  `GEMV_FP8_BLK`, `DENSE_GLU_FP8_BLK`, the block expert ops). Embedding, lm_head, norms, convs
  and everything a packet leaves in bf16 stay bf16 inside a block-fp8 packet.
- **On TPU block fp8 is first a storage form**: it halves weight HBM. The lowering keeps the
  packet's semantics — the activation quantization is applied as the packet states it, and the
  scaled block dot products are computed either on e4m3 operands or on their exact dequantized
  values, whichever E17 shows libtpu compiles well. Results are gated by tolerance against the
  same block-fp8 packet on another backend.
- **KV** is bf16 in the bf16 and block-fp8 forms at first. fp8 KV (per-(token, head) scales
  as extra `state` `[slot][kv_head][ring]`) is an option of the block-fp8 form, after E17,
  and is what the int8 form stores: e4m3 with exponent bias 11, the 8-bit float the device
  converts natively, largest magnitude of a stored row on 28.
- **The int8 form keeps bf16 where no twin exists**: norm weights, router projection and
  scales, layer scalars. Norm statistics and router scores are f32 islands as below.
- **The int8 form's attention scores and expert partials are bf16, their sums f32.** A chunk's
  scores are its widest tensor (rows x heads x keys) and every pass over them is paid in
  bytes; its (row, expert) partials are its largest gather. The multiply's result, the scaled
  and masked score and `exp(s - max)` are bf16 and the normalising sum is accumulated in f32;
  a chunk's partials are rounded to bf16, gathered back to their rows and summed in f32 (a
  decode step gathers nothing and keeps them f32). Both feed a bf16 result, behind int8
  activations and an 8-bit float cache.
- **f32 islands.** Kept exactly where a packet already has them and nowhere else: norm
  statistics, softmax scores, router scores and expert partials, sampler mathematics and RNG,
  phase accumulators (`CUMSUM_F64`: f64 if E17 allows it, else a two-float accumulator),
  PCM output. An island never carries a matmul or conv operand.

Packets in any other precision are not a TPU form and must be re-emitted, which is devgen and
prep work outside this backend:

| Packet precision elsewhere | TPU form |
|---|---|
| per-channel fp8 weights with per-token activation quant | bf16, or block fp8 from a block-128 checkpoint |
| 8-bit weights with 16-bit activations, 4-bit block formats | bf16 or block fp8 |
| f32 ops with bf16 rounding marked on each op | bf16: the marked rounding becomes the operand type instead of an emulation |
| f32 activations with integer-quantized or fp16 weights | bf16: weights converted at emit; the f32 ops take their bf16-rounding mode |
| f32 signal programs (codecs, vocoders, encoders) | bf16 operands with the f32 islands above |

A stage is admitted in bf16 only by its own parity gate (§10.4). A stage that fails at bf16
has no TPU form under R8; that is a decision, not a workaround (§15).

A packet's GPU-only precision arms (split-bf16 weight images, 3×TF32, per-size conv arms) are
work partitioning and vanish in lowering (§10.1).

### 3.3 Capacity

State is fully preallocated (R4), so whether a recipe fits a generation is arithmetic, done at
emit and checked again by the ledger at load (§6.2):

```
weights        ≈ params × 2 B (bf16) | × 1 B (block fp8; the grid adds 1/16384)
kv_bytes/slot  = Σ over layers that own a cache of  2 (K,V) × kv_heads × ring × head_dim × 2 B
ring           = ctx                                              for full-context layers
ring           = next_pow2(window + largest_prefill_bucket − 1)   for sliding layers
stream state   = Σ over state tables of  slots × rows × width × element size
fit            : weights + slots × kv_bytes/slot + stream state + scratch ≤ HBM per device (§1.1)
```

Consequences that hold for every generation:

- sliding-layer state does not shrink with `max_ctx`, so a recipe bounds its largest prefill
  bucket;
- `(slots, max_ctx)` is a recipe choice per generation, not a property of the model;
- a model whose weights exceed one device in both forms needs TP (§7.4) or a larger
  generation; nothing in the runtime pages weights;
- all packets co-served in one process are sized as one ledger.

## 4. Shape of the system

```mermaid
flowchart LR
    subgraph BUILD["build host"]
        CKPT["HF checkpoint + config"] --> FAM["devgen::tpu family emitters<br/>routed LLM + ASR → StableHLO"]
        PKT["packets (planned)<br/>model.pkt, codec.pkt, …"] -.-> SEM["devgen::tpu packet lowering<br/>(planned)"]
        CAT["kernel catalog<br/>scripts/gen_kernels/tpu/<br/>harvested tpu_custom_call cards"] --> FAM
        FAM --> MLIR["*.mlir + *.json<br/>optional asr.json"]
        SEM -.-> MLIR
        MLIR --> CC["plowc tpu-build<br/>PJRT Compile + Serialize"]
        CC --> OBJ["tpu/*.tpx + *.json + objects.json"]
        OBJ --> VER["plowc tpu-cards / packet_bench<br/>fresh-process reload + parity"]
    end
    subgraph RUN["serving host — one process owns the chips"]
        LOAD["device/pjrt.rs (PjrtDevice)<br/>DeserializeAndLoad only + HBM ledger"] --> PROG["exec/tpu.rs TpuPrograms<br/>buffer table, variant loads"]
        PROG --> ENG["exec/tpu.rs TpuEngine<br/>SlotEngine (LLM)"]
        PROG --> ASR["asr/tpu.rs TpuAsrRuntime<br/>encoder + projection + packed decode"]
        LOAD -.-> PRT["TpuPacketRuntime<br/>(PacketRuntime, planned)"]
        ENG --> SE["ServeEngine::Tpu(CpuServe)"] --> MUX["serve/mux.rs"]
        ASR --> ASRS["asr/serving.rs<br/>HTTP / SSE / WS / Realtime"]
        PRT -.-> DRV["pipeline drivers (planned)<br/>rnnt, codec, guided"]
        TURN["device turn / shared PjrtDevice"] -.-> ENG
        TURN -.-> ASR
        TURN -.-> PRT
    end
    OBJ --> LOAD
    SMI["plow-smi: sysfs + gRPC :8431<br/>never loads libtpu"] -.-> RUN
```

## 5. Artifacts

### 5.1 Layout

Implemented TPU object directory (`<assets>/tpu/` or a standalone object directory):

```
<assets>/model.pkt  build.json  weights.json                  # when paired with a bundle/packet
<assets>/tpu/objects.json                                      # ObjectSet: compatibility key + per-program digests
<assets>/tpu/<program>.tpx                                     # serialized PJRT executable
<assets>/tpu/<program>.json                                    # ObjectSig: args, state aliases, results, geometry
<assets>/tpu/asr.json                                          # TpuAsrPipeline (ASR object sets only; digest in objects.json)
```

For future multi-packet bundles produced by generic packet lowering (§9.1), executables nest by
packet (`<assets>/tpu/<packet>/<role>-<rows>[-c<ctx>][-k<K>].tpx`).

Implemented distribution support (`crates/plow-asset/src/dist.rs`,
`crates/plowrt/src/dist/manifest.rs`, `crates/plowrt/src/dist/tpu.rs`):

- `objset_root("google") = "tpu"`, `runtime_compiled("google") = false`, `.tpx` in
  `OBJSET_SUFFIXES`;
- `vendor == "google"` packing and verification dispatches to `dist::tpu::tpu_objects(dir)`,
  which requires `objects.json`, validates every `ObjectEntry`, checks every `<program>.tpx` and
  `<program>.json` digest and `ObjectSig::validate()`, validates `asr.json` (and its
  `asr_sha256` digest) for speech sets, and ships only signed object files;
- recipes declare `vendor = "google"`; isa-prefix derivation maps `tpu_*`→`google`, and
  `tpu_programs` bundles may ship an objset without a `.pkt` file.

Modular bucket packets ([31](31-modular-packet-buckets.md)) need nothing new: a bucket is one
program pinned to a base tensor table, which is exactly one object checked by T-sig (§10.4).

### 5.2 Compatibility key

Recorded in `objects.json` (`ObjectSet::key: ObjectKey`) and checked strictly before any
executable is deserialized (`ObjectKey::refuses` in `crates/plow-asset/src/tpu_object.rs`):

- **Checked today**: `platform_version`, `pjrt_api` `(major, minor)`, `libtpu_sha256`,
  `compile_options` (serialized `CompileOptionsProto` hex), `libtpu_init_args`
  (`LIBTPU_INIT_ARGS`), and optional `packet_hash` (SHA-256 of paired `model.pkt` when present),
  plus per-program `tpx_sha256`, `module_sha256`, optional `signature_sha256`, and `asr_sha256`.
- **Planned for multi-chip and generic packet builds**: emitter version, catalog card digests,
  StableHLO version, topology, PJRT device ids, and argument layouts/shardings in `build.json`
  `runtime_requires`.

A libtpu bump republishes every TPU bundle. The dist label carries the pin so two can coexist:
`<isa>-<sku>-tp<n>-<ctx>-lt<pin>`.

### 5.3 Signature

Each executable has a sidecar `<program>.json` (`ObjectSig`, verified by `ObjectSig::validate()`
and keyed by `objects.json`) listing **every** argument and result in call order (no globs):
tensor name, `dtype`, `shape`, optional `parts: Vec<WeightPart>` (checkpoint tensors concatenated
and optionally transposed at upload), state alias index, geometry metadata (`rows`, `slots`, `ctx`,
`ring`, `window`, `attend`, `pad_clamped`, `vocab`, `logits_dtype`), and argument kind:

| Kind | Status | Meaning | Shape rule |
|---|---|---|---|
| `weight` | implemented | uploaded once; passed as `Arg::Keep` (non-donatable) | tensor shape in logical layout (§10.1), or assembled from `parts` |
| `state` | implemented | persistent; passed as `Arg::Donate`; `result` index gives the aliased output | full capacity (`[slots]…`, `[ctx]`, `[ring]`), identical across all objects of a set |
| `step` | implemented | host-written (or device-handed-off) per launch; `Arg::Keep` | bucket-shaped (`[B]`, `[T]`, scalars) |
| `link` | planned (`TpuPacketRuntime`) | explicit inter-object tensor declared in packet-pipeline signatures; direct device handoff between executables in one PJRT client already works **[meas]** (used by ASR `encoder` → `projection` → `decoder`) | producer's shape; consumer donates unless shared |
| `out` | implicit in `results` (explicit kind planned) | non-state results returned by the executable (tokens, logits, encoder rows, parked slot vectors) | bucket-shaped |

Weights are always parameters, never constants: one device copy serves all objects (including
shared-weight variant sets via `TpuPrograms::load_variants`) and nothing is folded into a blob.

**Host access (R7).** Planned for generic `TpuPacketRuntime`: each packet tensor carries a declared
host access (`none`, `write`, `rows`, `read`) derived at emit from the driver's access table
(§9.1), refusing undeclared access by name.

**In-place update needs two things at once** **[meas]**: the module marks the `state`
argument as aliasing its result (`tf.aliasing_output = <result index>` on the argument), and
the caller donates the buffer (`Arg::Donate`). With both, a write to a 16 GiB buffer costs the
same as to a 1 GiB one and adds no temporary; with the marking missing, the library silently
allocates and copies the whole buffer. `ObjectSig::validate()` rejects any `state` argument
without a unique valid result alias, any duplicate state name, or any non-state argument with an
alias.

The PJRT executable metadata has no portable per-result alias table **[doc]**. Today alias
correctness is enforced by emitter construction + `ObjectSig::validate()` + on-device hardware
verification (E4). Storing optimised-HLO / buffer-assignment alias evidence in `objects.json` and
re-proving it in `plowrt qualify` remains planned.

## 6. plowrt

### 6.1 Device layer — `crates/plowrt/src/device/pjrt.rs`, feature `tpu`

`Backend` (`device/mod.rs`) is byte-addressed: `alloc → DeviceMem{base,len}`, `upload(dst,
off, bytes)`, a required `launch_persistent`. PJRT does not fit it and is not forced into it.
`pjrt.rs` is a typed sibling:

```rust
pub enum Arg<'a> { Keep(&'a Buf), Donate(Buf) }
pub struct PjrtDevice { /* Arc<Client>: api table, client, addressable devices, HBM ledger */ }
impl PjrtDevice {
    pub fn open(lib: &Path) -> Result<Self>;                              // process-cached client
    pub fn load(&self, tpx: &[u8]) -> Result<Exec>;                       // DeserializeAndLoad
    pub fn buffer_from_host(&self, device: usize, ty: ElemTy, dims: &[i64], src: &[u8]) -> Result<Buf>;
    pub fn execute(&self, exec: &Exec, args: Vec<Arg<'_>>) -> Result<(Vec<Buf>, Event)>;
    pub fn execute_on(&self, device: usize, exec: &Exec, args: Vec<Arg<'_>>) -> Result<(Vec<Buf>, Event)>;
    pub fn to_host(&self, buf: &Buf, dst: &mut [u8]) -> Result<()>;       // plus readback, to_host_1d
    pub fn memory_stats(&self, device: usize) -> Result<MemStats>;
    pub fn reserve_hbm(&self, device: usize, bytes: u64) -> Result<HbmReservation>;
}
```

- Single-donation safety is enforced by Rust ownership: `Arg::Donate(Buf)` consumes the handle,
  so a buffer cannot be donated twice or reused after donation.
- One `PjrtDevice` client per canonicalized `libtpu.so` path is shared across every engine and
  ASR model in the process via a weak process-global cache (`CLIENTS`), with `PJRT_Plugin_Initialize`
  guarded to run once per library path.
- `dlopen` path: `--tpu-lib` / `PLOW_TPU_LIB` (planned fallback: `$PLOW_HOME/vendor/libtpu/<pin>/libtpu.so`),
  loaded with `RTLD_NOW | RTLD_LOCAL` (`libtpu` embeds tcmalloc **[re]** **[open: E15]**) and
  kept mapped for process lifetime (`ManuallyDrop<Library>`).
- `PJRT_Api_Version`, function-table slot bounds, and every argument `struct_size` are checked
  before use. R1 is enforced by unit test `no_compile_slot`, which asserts no compile slot is in
  `slot::USED` and no `.call_slot(` site exists in `plowrt/src`.
- Every extension used (none in phase 1) is named in §16 and probed at load.
- Implemented integration: `hwspec::Vendor::Google`, `Arch::TpuV6e` / `IsaLevel::TpuV6e`,
  `ServeEngine::Tpu(CpuServe)`, sysfs PCI detection in `dist::live_target` (without loading
  `libtpu.so`), process-wide RAII HBM reservation ledger (`reserve_hbm` / `HbmReservation`) in
  `PjrtDevice`, `ObjectKey` validation (including `LIBTPU_INIT_ARGS` and optional `packet_hash`),
  host sampling / logprobs / grammar via `plowc tpu-emit --logits` (`out.logits`), and single-step
  `--harvest`. Planned: `ExecutorClass::TcGoogle`, `DeviceHandle::Tpu`, the `abi.json` isa rule,
  tunedb `decode::Backend`, and a `"tpu"` arm in `load_packet_runtime_on` (`exec/packet_runtime.rs`).

### 6.2 Memory — a buffer table replaces the pointer table

`PlowProgram.tensors` is a device-pointer table indexed by tensor handle. `TpuEngine` and
`TpuPacketRuntime` keep the same index space over `Buf`:

| Class | Buffer | Notes |
|---|---|---|
| weights | one per tensor, from the mmap'd safetensors | upload path chosen by E10 |
| cache state (`kv.*`) | one per packet cache tensor, full capacity, zeroed on device | donated every launch |
| stream state (`state.*` slot tables of pipeline packets, sampler histories) | one per tensor, full capacity | donated; rows addressed by host-written slot lanes |
| sequence state (`in.ids`, `in.pos`, `in.kvlen`, `last_token[db]`) | small, full capacity | donated when a program advances them |
| links | one per declared `link` | owned by the table between producer and consumer |
| `act.*` scratch | none | program-internal |
| step inputs | a host shadow per tensor; uploaded when dirty, before the launch that reads it | a 4-byte lane write costs no device call |
| logits for the host | a small `out`: rows gathered by a `step` index list | the baseline; `PJRT_Buffer_CopyRawToHost(offset, size)` exists in the core header but exposes device layout **[open: E11]** |

After a launch the table replaces each donated handle with the returned one; it is the only
owner.

**Capacity.** No growth, no VMM: all state is fully allocated at load, as on CPU and Metal.
A **process-wide** reservation ledger covers, for every loaded packet of every model,
`weights + state + links + per-object scratch + in-flight depth × outputs`, checked against
`PJRT_Device_MemoryStats`. A model that does not fit is refused at load and the load rolls back
(handles dropped, ledger restored). There is no co-tenant eviction on pressure at first;
`kv_admission_budget` returns `None` as on CPU. Fragmentation across model loads and executable
residency are **[open: E5, E12]**.

"Unified memory" in the Metal sense (host pointer = device buffer) does not exist. The property
the engine needs from it — no per-step copy of state — is R4.

### 6.3 Launch, completion and faults

Device wait/successor counters, `xctr`, counter reset and the GQ cursor do not exist; libtpu
schedules the core.

**Phase 4 is synchronous**: one launch in flight per engine; the tick uploads `step` inputs,
executes, requests the token download, and waits for its event (bounded spin, then park). The
`OnReady` callback does one atomic store and one unpark; it takes no lock and touches no mux
state, because its thread is unspecified **[doc]**.

**Lookahead (phase 9)** is not a consequence of adding atomics. Its contract:

- an execution owns its donated inputs from submit; a handle is never donated twice, and never
  while a download of it is pending — the token snapshot is a separate `out`, not `in.ids`;
- step n+1 is submitted with step n's result handles (PJRT results are futures) **[meas]** (§16.1);
- completions can arrive out of order: the engine publishes a **contiguous completed prefix**
  (`completed_seq` = highest k with all ≤ k done), with the shape of `exec/cpu/control.rs`;
- slot generations and deferred retirement are kept as in `DecodePipe`
  (`exec/gpu.rs`: an unfed row still writes its KV), so EOS, cancel and slot reuse are gated on
  the queued step;
- a row whose next token the host must choose (grammar-constrained, guided CFG, host-drawn
  codebook) pins its launch to depth 0;
- unload drains in-flight executions before dropping handles.

**Faults.** An event error or a failed execute poisons every `state` and `link` handle that
execution owned and every queued generation. The engine fails the affected requests, drops and
re-creates its state buffers, and reports degraded; if re-creation fails the model unloads.
Whether a device fault needs a process restart is **[open: E7]**.

### 6.4 Engine — `crates/plowrt/src/exec/tpu.rs`

Three ways into the mux exist: the CUDA arm calls `GpuEngine` methods directly; AMD implements
`SeqEngine`; Metal and TPU implement `SlotEngine` under `CpuServe` (`serve/cpu_serve.rs`), which
holds a `Box<dyn SlotEngine>` and provides the `SeqEngine` surface. TPU is installed as
`ServeEngine::Tpu(CpuServe)` (`crates/plowrt/src/serve/engine.rs`).

`exec/tpu.rs` layers two abstractions:
- **`TpuPrograms`**: loads and validates an `ObjectSet` (`objects.json`, per-program `.json` and
  `.tpx` digests), reserves HBM via `PjrtDevice::reserve_hbm`, uploads checkpoint weights once
  (supporting `WeightPart` concatenation/transpose and shared-weight multi-directory loads via
  `TpuPrograms::load_variants`), manages donated state handles, and exposes named program launches.
  Used directly by `TpuEngine`, `TpuAsrRuntime` (`asr/tpu.rs`), and offline TTS replay.
- **`TpuEngine`**: wraps `TpuPrograms` to implement `SlotEngine` for causal LLM serving.

Implemented `SlotEngine` surface (`crates/plowrt/src/serve/cpu_serve.rs`):

```rust
pub trait SlotEngine: Send {
    fn prefill_buckets(&self) -> Vec<(usize, u32)>;
    fn prefill_slot(&mut self, slot: usize, prompt: &[u32]) -> Result<u32>;
    fn prefill_slot_chunk(&mut self, slot: usize, prompt: &[u32], ch: Chunk) -> Result<()>;
    fn last_token(&self) -> Result<u32>;
    fn decode_step_batched_at(&mut self, pos: &[u32], kvlen: &[u32], ids: &[u32], dp: usize) -> Result<Vec<u32>>;
    fn batch(&self) -> usize;
    fn decode_rungs(&self) -> Vec<u32>;
    fn decode_prog_for(&self, rows: usize) -> (usize, u32);
    fn ring_slack(&self) -> u32;
    fn compacts_rows(&self) -> bool { false }           // TPU: true when swap.tpx is present
    fn host_model(&self) -> Option<&CpuModel> { None }  // TPU: None (no host KV pointers)
    fn max_ctx(&self) -> usize;
    fn describe(&self) -> String;
    fn host_sampling(&self) -> bool { false }           // TPU: true when emitted with --logits
    fn logits_row(&self, row: usize, out: &mut Vec<f32>) -> bool { false }
    fn copies_slots(&self) -> bool { false }            // TPU: true when copy.tpx is present
    fn copy_slot(&mut self, donor: usize, slot: usize) -> Result<()>;
    fn parks_slots(&self) -> bool { false }             // TPU: true when save/load.tpx present
    fn park_slot(&mut self, slot: usize) -> Result<Vec<Vec<u8>>>;
    fn unpark_slot(&mut self, slot: usize, state: &[Vec<u8>]) -> Result<()>;
    fn pack_rows(&self) -> Option<u32> { None }
    fn pack_lanes(&self) -> Option<(u32, u32, u32)> { None }
    fn pack_lanes_for(&self, ctx_need: usize) -> Option<(u32, u32, u32)>;
    fn prefill_packed(&mut self, members: &[PackMember<'_>]) -> Result<Vec<u32>>;
}
```

Status of the preparatory refactors:

1. **Done:** `model() -> &CpuModel` replaced by metadata methods (`batch`, `decode_rungs`,
   `decode_prog_for`, `ring_slack`, `compacts_rows`) and optional `host_model()`. `TpuEngine`
   loads without `CpuModel`.
2. **Done:** device-side slot copy (`copy_slot` via `copy.tpx`) and host session parking
   (`park_slot`/`unpark_slot` via `save.tpx`/`load.tpx`) live on `SlotEngine` and are wired in
   `CpuServe`. Same-slot session resume moves cursors in `CpuServe`.
3. **Done (host sampling) / Planned (multistep):** `host_sampling` and `logits_row` are on
   `SlotEngine` and delegated by `CpuServe` (enabling temperature, top-p/k, penalties, logprobs,
   grammar, and guided draws when emitted with `--logits`). LLM `multistep_quantum` / `multi_step`
   delegation remains planned (ASR already uses in-program multi-token greedy loops, §9).
4. **Planned — extract the online TTS speech surface.** The mux's TTS paths (`SpeechJob`,
   `DepthJob`: prompt overlays, frame-code rows, depth step, per-slot sampler reset, speaker
   memory) still take `&mut GpuEngine`. Moving them behind a `SpeechEngine` trait — `write_overlay`,
   `write_frame_codes`, `depth_step`, `reset_stream`, `set_speaker_memory` — unlocks online TTS
   streaming on TPU (§9.7).
5. **Planned — lift remaining TTS build gates.** `tts` serving is `cfg(feature = "cuda")` with a
   stub otherwise, batched-stream RNNT paths are CUDA-only, and codec/reference-encoder/voice-cond
   loaders pass `"cuda"` to `load_packet_runtime_on`. Lifting those gates to `any(cuda, tpu)`
   follows `TpuPacketRuntime` and `SpeechEngine`.

`kv_rebase`, instruction patching and reading `last_token` from host memory are internal to the
CPU and Metal engines and have TPU counterparts inside `TpuEngine` (§7.2). `mux.rs` has no
`cfg(feature = "tpu")` behaviour site (only `ServeEngine::is_tpu()`). If phase 9 lookahead needs
more than `SlotEngine` delegation, `TpuEngine` can implement `SeqEngine` directly while keeping
the shared tick body.

## 7. Serving adaptation (decoders)

### 7.1 Token batch, rows and rungs

| Mechanism today | On TPU |
|---|---|
| Rung ladder (`PLOW_DECODE_BATCH_LADDER`), recorded positionally in the packet | unchanged; one `decode-<B>.tpx` per rung |
| Rung chosen by **highest live slot**; row b = slot b; idle rows below the extent run as padding with `kvlen = 1` and still write their slot's KV | **implemented with slot compaction**: when `swap.tpx` is present (`compacts_rows() = true`), `TpuEngine` maintains a `dev_of`/`serve_of` permutation and swaps live slots into `0..n` before launch so the rung is sized by live slot count, not highest slot index. Without `swap.tpx`, falls back to highest live slot |
| Mux holds the extent low (`admission_limit`); slots never compact | unchanged when `swap.tpx` is absent; with `swap.tpx` live slots compact transparently inside `TpuEngine` |
| Step inputs `in.ids/in.pos/in.kvlen` | step inputs uploaded per launch (packed into one `[3, slots]` `in.step` buffer when the program accepts it, else `in.ids` / `in.pos` / `in.live`) |
| Greedy token: `ARGMAX_FIN` writes `in.ids[b]`, host reads it | the program returns a `[B]` token snapshot (`out.tokens`, plus optional `out.logits` when emitted with `--logits`) |
| `d_last` (every slot's newest token; feeds decode rows riding a packed launch whose `in.ids` holds compact rows) | tracked in `TpuEngine` / `CpuServe`; packed mix launches take every slot's token alongside prefill lanes |
| Device sampler `plow_sample`/`plow_penalize`/`plow_advance` (separate cubin) | phase 9: folded into decode. Needs its own contract: params `[B]`, RNG stream and seed reset per sequence, penalty history `[db][V]` reset on admit, and feedback of host-edited tokens. Frequency/presence/bias rows stay on the host, as on CUDA. Host sampling via `out.logits` (`--logits`) is implemented today |
| `PLOW_MULTISTEP=K` (`MultiStep`: ring `[batch][K]`, `fed [batch]`) | phase 9 for LLMs: `decode-<B>-k<K>.tpx`, the step repeated K times with the same ring and `fed` semantics. Implemented today for single-request ASR via `greedy_steps` + `greedy_early_stop` (`while` loop on device, §9) |
| `DecodePipe` | §6.3 lookahead |
| `TokenBatch` / packed prefill / mixed step | **mixed decode + prefill lanes implemented** (`plowc tpu-emit --mix`, `pack_lanes_for`, `prefill_packed`); generic `TokenBatch` packet lowering remains phase 11 (contract below) |

**Token-batch contract.** The descriptor's arrays (`input_ids[T]`, `positions[T]`, `active[T]`,
`sample_rows_idx[S]`) become `step` tensors at fixed capacities T and S, with counts
`real_rows`, `sample_rows` as scalars (`S = 0` must skip the output segment). Flattening spans
to a per-row `rowslot[T]` alone loses information, so the launch also carries, per row:
attention bounds (`kv_row0`, `kv_len` of its span) and a reset bit, and per span: `state_slot`,
phase flags (`RESET_STATE | DECODE | SAMPLE`) and row boundaries. Padding rows write no state.
Outputs map back to slots through `sample_rows_idx`. Speculative `rowslot` verify is rejected.

**Context length.** Dense masked attention reads the whole cache extent whatever `kvlen` is.
Two answers were evaluated on v6e (E9, `docs/bringup/isa/tpu-v6e.md`):

1. **Context ladder (implemented)** — decode, prefill, and mixed objects per `(rung, attend bucket)`
   (`plowc tpu-emit --attend`, `ObjectSig::attend`). The bucket bounds the *read extent of
   full-attention layers only*; `TpuEngine` picks the narrowest bucket covering the live `kvlen`
   on every launch (for a K-step object, `kvlen + K`). Rules that keep it sound:
   - write positions are never bounded by the bucket (an idle row can sit at a high `pos` with
     `kvlen = 1`);
   - sliding layers ignore the bucket: their ring is `window + chunk − 1` rounded up, `kvlen`
     keeps growing past the wrap, and the read gathers the logical window through the ring mask;
   - RoPE uses absolute positions.
2. **A Pallas attention custom call** with runtime grid bounds (Pallas supports data-dependent
   grids via scalar prefetch **[doc]**). On v6e, context ladders closed the dense 3B gap vs the
   peer (0.63× → 1.07× at c=32); a 16-request 1024-ctx Pallas paged-attention sweep lost to XLA,
   while a short-prefix (128-row) Pallas card improved scalar ASR decode (§10.2, `tpu-v6e.md`).

A packet with mostly sliding layers makes the ladder cheap: only its full layers scale with the
bucket.

### 7.2 Prefill and decode

| Mechanism today | On TPU |
|---|---|
| One prefill program per row bucket; long prompts covered by `plan_chunks` | unchanged; `prefill-<T>.tpx` |
| Slot selected by pointer rebase (`kv_rebase`, per-slot tensor tables) | `slot` is a scalar `step` argument |
| lm_head row at `clen − 1`; its argmax is the first token | computed in the program; returned as `out` and written to `last_token[slot]` |
| Segmented and staged prefill (`PLOW_STAGE_ROWS`), GQ, L2 placement | not applicable; one launch per chunk. The sliding ring is therefore sized from the largest prefill bucket (§3.3) |
| Prefill and decode alternate on one stream, prefill first, bounded by `PLOW_PF_HOLD` / ITL budget; no preemption | unchanged in the mux. `act.*` is program-internal so sharing it is no longer a hazard; `in.*` is shared state and still requires alternation |
| `max_ctx` baked; runtime may lower, not raise | unchanged |

**Per-launch patches are not one mechanism.** `exec/kvrow.rs` rewrites instruction immediates
per launch, by opcode: the cache write row (`i[3]`; MLA latent caches in `i[2]`, sometimes
with an empty declared list), chunk rebase (attention bounds, row counts, pool counts, and
turning surplus `DsaPoolStash` into NOPs), the lm_head row, and flash/merge split counts.
The emitter therefore owns a **launch-semantics table**: for each opcode, which immediates are
launch-variant and how each derives from the launch scalars `(slot, c0, clen)` and the per-row
state. For single-span packets those three scalars suffice. Split counts
(`nsplit`) are GPU work partitioning and disappear in lowering. An opcode without an entry
fails the emit.

A chunk shorter than its bucket is padded; rows `≥ clen` must not write the cache. The program
writes `select(row < clen, new, old)` unless E4 shows a cheaper form.

### 7.3 Cache state

The engine preserves **logical cache semantics**, not bytes. `live_kv` already describes more
than one layout (head-major, and head-interleaved full-layer rows,
`crates/plow-asset/src/live_kv.rs`), and the device's physical layout is libtpu's. The logical
shape of a dense cache tensor stays `[slot][kv_head][ring][head_dim]` (global: `ring = ctx`;
sliding: power-of-two ring with mask), with `kv_head` and `head_dim` per layer. KV-image
export/import goes through an explicit conversion and is not offered at first.

| Feature | Depends on | On TPU |
|---|---|---|
| Flat addressing, `kvlen` bounds reads, no clear on recycle | nothing | same |
| Global-layer growth (`ensure_rows`, premap, 2 MiB blocks), live rings (`PLOW_VMM_LIVE_RINGS`) | VMM | none; full preallocation |
| Budgeted admission, co-tenant eviction | VMM accounting | static ledger (§6.2) |
| Same-slot session resume | cursors only | works unchanged |
| Sessions past the slot count | nothing | **implemented**: `save.tpx` and `load.tpx` (`SlotEngine::{park_slot, unpark_slot}`) move one slot's state to host memory and back (one flat vector per element type). `CpuServe` keeps evicted retained sessions in a bounded host store and reloads on prefix hit instead of prefilling. Slots stay unlocked |
| Cross-slot `share_prefix` (CPU/Metal: host copy; plain bf16 without scales; unwrapped prefixes only) | host-addressable KV | **whole-slot device copy implemented**: `copy.tpx` (`SlotEngine::copy_slot`) copies one slot's whole state on device. Exact-row partial `kvcopy.tpx` (`(from, to, rows)` with `select` on row index) remains phase 11 if needed |
| CUDA block store and VMM prefix (content-addressed 32-row blocks; address-based `StoreOps`; classes Window, Tail, Scale, State; transfer holds; host tier) | a copy kernel, device addresses | later, and a redesign: `memory/kv_store.rs` is address-based and `memory/prefix.rs` owns a `GrowablePool`, so neither is a drop-in policy layer. Needs handle/index storage ops and event-backed fill and hold lifecycles |
| AMD `SharedPrefix` (whole-block multi-map) | VMM aliasing | does not port |
| Sampled-row shared tail (`kv_shared_tail`) | a CUDA executor | not needed; the lm_head row selection already lives in the program |

**In-place update verification (E4).** XLA's copy insertion adds copies when old and new values
overlap in lifetime (a read of the cache after a write to it, loop-carried state) **[doc]**, and
a flat steady-state `bytes_in_use` does not rule out a large reused temporary. On v6e, **E4
passed** (§16.1): with both `tf.aliasing_output` and buffer donation, updating a 1 / 4 / 16 GiB
cache takes 301 / 280 / 274 µs with peak HBM = capacity, and slot-table scatter is similarly in
place. E4 remains a mandatory onboarding check for every new TPU generation (§1.1).

Fallback if a future generation copies: one buffer per slot per cache tensor, with argument b
always meaning slot b (holes included). It bounds a copy to one slot; it does not make updates
efficient, and it multiplies arguments by `db` (E12).

### 7.4 Mux, co-serving, DP and TP

- **Host logic** — admission, fairness, streaming, backpressure, cancellation, stop handling,
  detokenize — is unchanged.
- **Tick thread**: `run_one_tick` on an `EngineThread`, as for CPU.
- **Device turn.** `cosched.rs` forbids two models executing at once because of CUDA
  cooperative-grid occupancy. That reason does not transfer; the rule is kept on TPU as an
  explicit choice (one execution per device, turn held to completion) until E7 measures
  concurrent executions. Every launcher shares the process's `PjrtDevice` and HBM ledger:
  LLM tick threads, co-hosted ASR models (`asr/tpu.rs`), and future pipeline threads.
  `serve/portable.rs` provides `load_tpu_engine` / `load_tpu_engine_on` (selecting the configured
  Google device index), and `PjrtDevice::reserve_hbm` enforces the process-wide memory budget. A
  full voice agent (recognizer + language model + synthesizer in one process under deadline
  co-scheduling) is the qualifying workload.
- **Devices.** Three notions are kept separate: physical chips (what a recipe's `units`
  counts), PJRT devices (more than one per chip on some generations, §1.1), and replica/partition
  axes of a compiled program. `PjrtDevice::execute_on(device, ...)` selects the target device
  explicitly; cross-device relocation of one serialized `.tpx` is capability-dependent **[doc]**
  **[open: E13]**, so the design assumes one object per target device unless E13 shows otherwise.
- **Data-parallel** (first): replicas `m#r` are N engines behind the in-process router
  (`serve/dp.rs`), one per PJRT device. A pipeline's packets stay on the device of the engine
  they feed.
- **Tensor-parallel** (after DP): baked at compile time. The rank processes, peer scratch and
  `xctr` of `CudaGroupServe` are replaced by one SPMD program; every parameter and state
  tensor needs an explicit sharding or SPMD replicates it. Single host only; multi-host needs
  its own coordination design.

## 8. Decoder variants

Each subsection is one capability of §3.1. None needs a new runtime mechanism; each needs the
lowering to be typed per layer (§10.1). Model names are examples.

### 8.1 Per-layer attention geometry

A packet may give every layer its own geometry (the Gemma 4 family does).

| Property | Lowering |
|---|---|
| Layer kind (sliding or full) and window: an immediate of the attention op | static per layer; sliding layers get the ring read, full layers the bucketed read (§7.1) |
| Head dimension and KV head count per layer | per-tensor dims from typed tensors; no global `head_dim` |
| Projection sharing (V taken from the raw K projection; a layer without a V projection) | the cache-write op lowers per its operand list, not per a fixed q/k/v triple |
| Per-projection norms, with or without weights; attention scale | as the packet states |
| Partial rotary spans, per-kind base | generated tables stay `weight` arguments |
| Gated activations, sandwich norms, folded per-layer scalars, embedding scale, logit soft-cap | mathematics; rounding points follow the packet |
| Tied input and output embeddings | one `weight` argument |

### 8.2 Large tables and shared caches

- **Large lookup tables** (per-layer token embeddings: a `[vocab][layers·width]` table of
  several GiB). Default: a device `weight`, gathered in the program — the only form compatible
  with lookahead and K-step. A `table=host` specialization uploads the gathered rows as a
  `step` input; it frees the HBM on a small generation and pins the model to synchronous
  launches. Gather cost at this size is **[open: E18]**. Alternative emitted forms of the same
  prologue lower to the same mathematics.
- **Shared caches.** A sharing layer has no K/V projection and no cache tensor; it reads the
  cache of an earlier layer of its kind. In one SSA program that is a second use of the source
  layer's updated value; T-eff (§10.4) checks the read follows the source's write in both
  prefill and decode. Such layers add no state (§3.3).

### 8.3 Routed experts

A layer applies top-k of E expert MLPs per row, optionally beside a dense MLP. Symbols: H
hidden, I expert intermediate, so one (row, expert) pair touches `3·I·H` weights.

**Expert weights.** On GPU an op reaches them through host-filled tables of device pointers.
Those tensors are not materialised on TPU: the stacked checkpoint tensors (`[E][2I][H]`,
`[E][H][I]`) are each one `weight` argument and an expert is an index.

**Routing** lowers as the packet states it. Top-k is a `sort` with the comparator (score
descending, id ascending) **[doc]**, so ties match the packet's rule.

**Expert application** has five forms (both StableHLO and Pallas forms are implemented and
measured on v6e, `scripts/gen_kernels/tpu/kernels.py` and `docs/bringup/isa/tpu-v6e.md`):

| Form | Shape | Cost | Use |
|---|---|---|---|
| Contiguous slices | each routed (row, expert) pair takes its expert as one dynamic slice of the stacked tensor and runs a GEMV pair | weight traffic = pairs × `3·I·H`, no gather copy; cost grows with rows | plain-StableHLO decode at small rungs. Measured fastest plain form there (§16.1); a general `gather` of the same experts is an order of magnitude slower |
| Aligned tiles | sort the `rows·k` pairs by expert; lay them into tiles of R slots, each tile one expert, capacity `⌈(rows·k + E·(R−1)) / R⌉` tiles; gather one expert per tile; batched matmul `[tiles][R][H]`; scatter-add partials back by row | weight traffic = tiles × `3·I·H`; padding ≤ E·(R−1) slots | superseded by the next row: the padding is gathered and moved like real rows |
| Unpadded tiles (`experts_grouped`) | sort the `rows·k` pairs by expert; cut the sorted pairs into `⌈rows·k / R⌉` tiles of R rows, experts back to back; a kernel step is one (tile, expert) crossing, at most tiles + E − 1 of them; the step applies its expert to the tile and keeps the rows that are that expert's; gather the partials back by row | weight traffic = hit experts × `3·I·H`; no row is moved that is not a pair | **implemented** Pallas kernel for prefill and mixed launches |
| All experts, masked | batched matmul over `[E]` with a `[rows][E]` gate that is zero off the top-k | E/k × the needed arithmetic; weight traffic fixed at `E·3·I·H` | plain-StableHLO decode rungs with `rows·k ≥ E` |
| Paged custom call (`experts_routed`) | a Pallas kernel whose expert weight blocks are fetched directly by routed expert id via scalar prefetch **[doc/meas]** | weight traffic = hit experts × `3·I·H`, no gather copy | **implemented** Pallas kernel for decode rungs (§10.2) |

The tile forms are the packet's own grouped-prefill structure (align, grouped gate/up,
grouped down, combine) restated with a static tile count. In the unpadded form a tile and an
expert's block are each fetched once however many steps use them, since consecutive steps
name the same block, and a tile is written once, when the steps move to the next. R is one
width for every launch (256 rows, fewer for a launch with fewer pairs): a step's cost is
its expert's weights passing through the matrix unit, nearly flat in the rows up to there, so
a wide tile is fewer steps and fewer transfers. E19 chooses per generation. Fused and grouped GPU
variants of the expert ops are work partitioning. In the block-fp8 form the stacked tensors
are e4m3 with their grids and the structure is unchanged.

### 8.4 Host token policy

| Feature | Where it runs | On TPU |
|---|---|---|
| Channel and token forcing, stop handling, chat template | host, after sampling | unchanged |
| Grammar-constrained output | host mask on the logits row | `logits_row` per constrained row: one `[V]` f32 row per step. The row's launch is depth 0 (§6.3). An in-program mask (`step` bitmask `[B][V/8]`) is a later specialization |
| Guided (two-row) draws | host, from two logits rows | same path; depth 0 |
| Logprobs | host, from the logits row | same path |
| Device sampler | separate GPU object | §7.1 |

### 8.5 Media sidecars

Emitted today for one vendor only; the design keeps the door open without scheduling it early:

- media encoders are sidecar packets under the `forward.v1` driver — the pipeline runtime,
  opcode set and bf16 form of §9, with item-count and frame-count rungs as capacities;
- injection (rows whose id carries a soft-token key are replaced from a slab through a hash
  table) lowers like the embedding overlay of §9.4: slab and table are `step` inputs, the
  replacement is a `select`;
- bidirectional media spans change the attention mask of sliding layers and forbid a chunk
  boundary inside a span; the mask term is program-internal, the chunk rule stays in the host
  planner.

## 9. Speech and packet pipelines

Two routes exist for non-LLM models on TPU:

- **Implemented direct speech paths** (family emitters + `TpuPrograms`, no `PacketRuntime`):
  - **ASR serving (`crates/devgen/src/tpu/asr.rs`, `crates/plowrt/src/asr/tpu.rs`,
    `docs/runtime/asr.md`):** supports both audio-token decoders (e.g. Qwen3-ASR) and
    cross-attention encoder-decoders (e.g. Cohere Transcribe 2). `plowc tpu-asr-emit` emits the
    acoustic encoder (with optional shorter `--encoder-rungs` sharing the output ABI), cross-attention
    projection, optional KV-only intermediate prefill chunks (`prefill_kv`) and exact initial prompt
    programs (`initial`), multi-token scalar greedy decoders (`--greedy-steps`, with optional
    `--greedy-early-stop` device `while` loop), packed multi-slot decode rungs (`--decode-slots`
    powers of two plus custom `--decode-rungs`), and optional harvested Pallas short-prefix attention
    cards. `TpuAsrRuntime` keeps weights resident, hands encoder/projection `Buf` handles directly
    to decoders on device without host round-trips, swaps KV banks on slot release, caches invariant
    step buffers, co-hosts multiple models on one shared `PjrtDevice` with per-model queues and
    HTTP 429 admission, and serves HTTP `/v1/audio/transcriptions`, SSE, native WebSockets, and
    VAD-driven Realtime sessions. Experimental W8A16 decoder weight storage is supported alongside
    BF16.
  - **Offline TTS replay (`TpuPrograms::load_variants`, `docs/runtime/tts.md`):** runs fixed-shape
    StableHLO generators (BF16 and W8A16, widths 1 / 4 / 16 sharing one resident weight allocation,
    with optional in-packet active-lane width compaction) and fixed-shape waveform decoders through
    `TpuPrograms` and `packet_bench --tpu`. Online streaming TTS (`POST /v1/audio/speech`,
    `SpeechEngine`) remains planned (§6.4, §9.6–§9.7).
- **Planned generic packet pipelines (`TpuPacketRuntime`, §9.1–§9.7 below):** lowers arbitrary
  `packet_pipeline.json`-driven assets (`PacketRuntime`, [20](20-asr-pipelines.md),
  [24](24-tts-pipelines.md)) so RNNT transducers, streaming codecs, multi-stage vocoders, and
  second-stage speech decoders run without per-family emitters.

The audio frontend (decode, resample, log-mel), tokenizers, text rules, sentence segmentation,
endpointing and stream scheduling are host code and do not change in either route. What changes
for generic packet pipelines is everything `PacketRuntime` assumes about memory.

### 9.1 `TpuPacketRuntime`

The trait is byte-addressed: `tensor(name)`, whole and offset writes, whole and offset reads,
`copy_tensor(src, off, dst, off, bytes)`, `create_tensor`, `run(program)`,
`run_sequence(programs)`. CUDA implements it with base + offset transfers and captures one
graph per program sequence because every pointer is fixed at load. The TPU implementation
keeps the trait and replaces the mechanism:

| Trait call | CUDA today | TPU |
|---|---|---|
| `tensor(name)` | handle into the pointer table | handle into the buffer table |
| `write_tensor` (whole) | H2D | `step`: replace the host shadow, mark dirty. `state`: one upload replacing the handle |
| `write_tensor_at` (lane tables, per-item codes, per-slot bases, overlay rows) | H2D at `base + offset` | `step`: edit the shadow. `state`: a `rowio` write (§9.3) |
| zeroing a slot's range (sampler history, predictor state) | device memset | `rowio` write of zeros, or nothing where the program already reads zeros at `pos == 0` / `fresh` |
| `read_tensor(_at)` | D2H at `base + offset` | `out`: one download per launch, cached until the next launch. `weight` (the mel filterbank read at bind): served from the packet's host bytes. `state` rows: `rowio` read |
| `copy_tensor` (encoder rows into the joint window) | D2D at offsets | deferred and fused into the next launch unit (§9.2), else a `rowio` copy |
| `snapshot_tensor`, `PacketData::Buffer` (retained device frames) | raw device buffer | not offered; the host copy of the codes is the path |
| `create_tensor` (per-session state copies) | device allocation outside the packet | declines (the trait default). Stream state lives only in the packet's slot tables |
| `run_sequence` | one captured graph | one launch unit |

The default `write_tensor_at` — read the whole tensor, edit, write it back — is never used
(R7): on a state table it would move the table through the host on every step.

Which calls a driver may make on which tensor is fixed by its ABI. devgen keeps one **access
table per driver** (`causal.v1`, `forward.v1`, `rnnt.greedy.v1`, `codec.v1`,
`tts.codec_lm.v1`/`v2`, `tts.guided_lm.v1`): tensor role → access, and role pattern → launch
unit. The table is the source of the `host access` and unit entries in `objects.json`. A new
driver version adds a table; the runtime contains no driver names.

### 9.2 Launch units

A pipeline role is often a *sequence* of programs: an encoder bucket is a chain of
fused stages; a vocoder render is an encoder program, dozens of solver-step programs and a
vocoder program. The split exists for GPU launch granularity. On TPU each declared
sequence compiles to **one executable per capacity**, so object count follows capacities, not
capacities × stages, and tensors that live only between the stages are program-internal.

- A launch unit is a program, or a role sequence the pipeline metadata names
  (`program_sequence`, `program_capacity_sequences`), optionally preceded by deferred
  transfers. `run`/`run_sequence` resolves to exactly one unit or is refused by name.
- **Deferred transfers.** Host calls between two runs form a transaction: shadow edits,
  queued row copies, queued row writes. At the next run the runtime uploads dirty shadows and
  either hands the queued copies to a unit that takes them as scalar arguments (a transducer
  step: `first_frame` → `[copy window, predictor, joint]` in one launch) or issues `rowio`
  launches first.
- **Liveness.** The emitter computes, over the units of a packet, which tensors cross a unit
  boundary: read-before-write in a unit → argument; written and later read by another unit →
  `link` or `state`; named by a host-access entry → `step` or `out`. The rest are internal.
- Capacity ladders are emit-time choices. A codec packet can declare dozens of `(batch,
  units)` capacities; each is a deserialize and a resident executable (§12), so TPU recipes
  prune ladders to what E5 shows affordable.

### 9.3 Slot-indexed state and `rowio`

Streaming state is whole tables with one row group per stream: encoder attention and conv
caches `[slots·rows][C]`, recurrent predictor state `[slots][width]`, codec tails
`[slots][tail][C]`, sampler histories `[rows][window]`. Programs address them by
host-written lanes (`slot`, `pos`, `key_start`) through gather and store ops
(`GATHER_ROWS_F32`, `STREAM_TAIL_F32` with its ring modes, the stream-input form of
`CONV1D_F32` that reads `[state[slot]; x]`).

- They are `state` (R4): donated, scattered by runtime slot index, returned. Whether that
  scatter is in place for a large table is the same question as the KV write and is part of E4.
- Stream slots are host-pooled as today. Most tables need no reset: a stream at `pos == 0`
  reads zeros by the op's own definition.
- **`rowio`** is the auxiliary object family for the remaining host touches, emitted per
  `(tensor, row capacity)` that an access table declares: `rowwrite(t, row0, n, payload)`
  (per-voice memory at a slot, explicit resets), `rowcopy(src, s0, dst, d0, n)`,
  `rowread(t, row0, n) → out`. Each has a typed effect contract and exact-row semantics, like
  `kvcopy`.

### 9.4 Encoder → decoder handoff

A `forward.v1` encoder packet produces rows; the decoder is an ordinary causal model whose
prefill replaces declared prompt rows through `EMBED_OVERLAY_BF16`: a `[overlay_rows][hidden]`
tensor and a u32 index per prompt row (`u32::MAX` keeps the token embedding). Audio encoders
in front of a language-model decoder, and text encoders in front of a speech decoder, are the
same mechanism.

- Each encoder capacity (frame buckets, packed chunk buckets) is one launch unit. A guarantee
  another backend gets by construction (packed and single buckets bit-identical through a
  reproduced split) is not lowered; it is restated as the numeric gate of §10.4 applied to
  both bucket kinds.
- **Handoff.** In the implemented ASR path (`asr/tpu.rs`), zero-copy device handoff is already
  the default: encoder and projection result `Buf` handles are passed directly as decoder `step`
  arguments within the shared `PjrtDevice` **[meas]** (E20 passed). For generic
  `TpuPacketRuntime`, baseline handoff reads `out` rows to the host and writes the prefill `step`
  overlay (also feeding any host-side window cache), with direct handle handoff whenever capacities
  match.
- The overlay write is `SpeechEngine::write_overlay` (§6.4), shared by every producer of
  prompt rows.
- The decoder runs under the mux like any model. The encoder thread takes the device turn
  (§7.4).

### 9.5 Host-driven decode loops

The transducer driver (`rnnt.greedy.v1`) runs only through `PacketRuntime`, on a cohort thread
of its own; with `TpuPacketRuntime` it needs no mux change.

| Piece | Packet form | On TPU |
|---|---|---|
| Encoder, offline | one role per duration capacity | one launch unit per capacity |
| Encoder, streaming | slot tables for attention and conv caches; lanes for slot, position and key start | `state` (§9.3); only the batched-stream form is offered (a per-session form relies on `create_tensor`) |
| Predictor | recurrent cells with state banks | `state` tables; bank choice stays a program selection |
| Joint | row rungs; argmax ids | `out` ids |
| Greedy loop | **host**: per iteration write the token and lane tables, copy a window of encoder rows, run predictor + joint, read ids. One joint evaluates a window of frames speculatively; the first emission invalidates the tail. The trip count is data-dependent | one fused launch unit per iteration (§9.2) with shadowed lane uploads and one small download. Cost is launch overhead × iterations, so E7's per-launch figure decides the real-time stream count |

A device-side loop (`while` over predictor + joint with early exit) would remove the
per-iteration round trip. It is not a packet program, so it would be an auxiliary object with
its own typed contract and token fixtures against the host loop; it waits for E8 and E7.

### 9.6 Codecs, vocoders and guided decoders

- **Codec-token decoders** (`tts.codec_lm.v*`). The language model is a plain causal model on
  the mux; the host demultiplexes codes. Nothing beyond §7.
- **Guided decoders** (`tts.guided_lm.v1`). Two slots per request; prefill rows are
  host-assembled embeddings written through the overlay path; each step the host draws from
  two downloaded logits rows, so guided rows run at depth 0 (§8.4). A GPU-side guided sampler
  object is not ported; an in-program guided draw is a later specialization.
- **Stateless codecs** (`codec.v1`): one program per `(batch, units)` capacity, per-item
  lengths and seeds, a window re-decoded with lookahead. Needs the conv set in its bf16 form
  and `RAND_F32`.
- **Multi-stage vocoders** (`codec.v1`): an encoder program, a fixed number of unrolled solver
  steps at a doubled guidance batch, and a vocoder program form **one launch unit** per
  capacity. Per-voice slot tensors are written by `rowio`; per-voice cached attention state is
  `state` filled by its own units. Phase and seam values the host carries between renders
  stay `step`/`out`; phase accumulation follows §3.2.
- **Streaming codecs**: `step` units over slot-indexed state tables (§9.3), driven by slot and
  position lanes. The codec worker batches pending streams into one unit, writes codes and
  lanes into shadows, and downloads PCM as `out`. A slot's audio must not depend on its
  batch; on TPU that is a property verified per capacity, not a knob.
- **Reference and conditioning encoders**: `forward`-style units run once per voice; results
  are cached on the host. These are the stages most exposed to the bf16 rule (§15).

### 9.7 Second-stage decoders

Per output frame a backbone decodes one row, then a second transformer samples the remaining
codebooks autoregressively from the backbone's hidden state. The second stage is an auxiliary
program of the same packet, one unrolled program per decode rung.

| Mechanism on GPU | On TPU |
|---|---|
| The second stage reads the step's hidden rows and logits in place through pointer tables rebuilt and rebased per row; active rows are compacted | the decode object exports those tensors as `link`s; the second-stage object takes them at rung width with a row mask. No compaction |
| Backbone launch, then second-stage launch | **one launch unit** `[decode, second stage]` per rung when nothing between them needs the host, returning the frame's codes as one `out`. Two units otherwise |
| Second-stage caches: rewritten from position 0 every frame | program-internal; never state |
| Samplers are packet ops (top-k, nucleus, exponential-race or Gumbel draws, repetition-aware resampling, penalties, forced and minimum steps) | lowered as mathematics. The RNG is a stateless counter hash of (seed, step, coordinate, draw, class): integer ops, bit-reproducible, so sampled fixtures are valid across backends |
| Sampler history, penalty bitmap: per-slot rows, cleared on admit | `state`; reset through `rowio` |
| Per-voice memory uploaded at a slot offset | `rowio` write |
| Codes read back per frame; the previous frame's codes embed into the next backbone step | `out` codes. In the fused unit the codes also feed the next step on device, so the host read is for streaming only and no longer gates the next launch |
| A host controller draws the first codebook from downloaded logits; a device controller exists as a separate GPU object | two units with the host draw between them (depth 0). A device controller is not ported; an in-program one needs the controller expressed as packet ops |
| Stop: a class threshold, checked on the host after readback | unchanged; these rows never use K-step |

**Cadence.** A frame is tens of milliseconds of audio. Per frame the device sees one or two
decoder units and a share of a codec unit, for all streams of the rung at once. E7's launch
overhead and E21's conv throughput decide the stream count per generation.

## 10. plowc

### 10.1 Semantic lowering — `crates/devgen`, target `tpu_*`

**Decoder and speech families are emitted from the model configuration** (`crates/devgen/src/tpu/`:
`routed.rs` + `programs.rs` for routed LLM decoders, `asr.rs` + `asr/decoder.rs` for audio-token
and cross-attention ASR). The serving programs of a decoder — token-batch rungs, attend buckets,
slot-indexed caches, per-row 8-bit forms, and ASR encoder/decoder rungs — have no packet program
to lower from, and packet tensors are not typed yet (step 1 below). A family emitter therefore
takes the family's configuration, the checkpoint's weight inventory and the planned state, and
composes a program from **pieces** (`pieces.rs`): small functions over a typed StableHLO builder
(`hlo.rs`: norm, rotary embedding, row and cache quantizers, int8 linear, router, attention over a
slot's cache, embedding, head), each with a plain reference statement it must equal (§10.4). Rows
reach the caches in one of two ways, and only the cache write, the attention and the expert kernel
differ between them: a decode step's row r is slot r; a prefill chunk's rows are a run of one slot.
The cache writers of both ways and the slot move are kernels (`put_rows`, `put_run`, `put_slot`),
each checked on the device against a plain statement of its own operands. A decode row's key/value
row and its scales are written in the same kernel step (the aligned cache block and scale block the
row is in), not as one graph update per row. At few rows graph operations cost by count rather than
bytes, so below 4 rows a linear (quantize, product, rescale) is one kernel (`lin8`), and a one-row
decode step carries its row twice through the row-local operations: on one row they run at about
half the speed they have on two. The cache write, the attention and the experts take only the
first. A layer takes its rows in groups of either kind, so a mixed launch (a decode step and
prefill lanes) is the same layer over several groups, every group writing before any reads. The
plan (`plan.rs`) is made before any program is written: state layout, ring size, and the slot count
that fits beside the weights and the widest prefill chunk's temporaries. When built beside a
`model.pkt`, `ObjectKey::packet_hash` records and checks its SHA-256 (R2). The generic packet
lowering below remains the planned route for arbitrary `PacketRuntime` pipelines (§9.1).

A packet program is not a dataflow graph: tensors are names and byte sizes, instructions
mutate them, and stream entries encode slice execution and carry protocols. The generic packet
emitter is therefore a lowering pass, not a per-instruction translation:

1. **Typed tensors (prerequisite).** devgen declares tensors by name and byte size, like the
   packet's `TensorDecl`. Add compiler-side metadata as devgen constructs each tensor and
   view: element type, logical dimensions, strides, alias ranges. Lowering rejects any
   operand whose type or view is unresolved. Pipeline tensor roles already carry dtype and
   shape and are cross-checked.
2. **Versioned writes.** Each mutation creates a new SSA version; partial writes become
   updates of the previous version; overlapping views are resolved to index ranges.
3. **Effects.** Read-modify-write and recurrent ordering are kept from the instruction
   dependency edges; stream, wait and successor tables are then dropped.
4. **Launch semantics** (§7.2) turn launch-variant immediates into arguments; the rest fold.
5. **Units and liveness** (§9.2) decide which tensors become arguments and results.
6. **Coverage matrix.** Every opcode in `runtime/common/dev_isa.h` is `lowered`,
   `rejected` or `not-applicable`, per phase, and an unlisted opcode fails the emit:

| Class | Examples | Status |
|---|---|---|
| Dense LLM mathematics | `EMBED`, `RMSNORM`, norm/residual fusions, `GEMM*`, `GEMV*`, `GLU`, `HEADNORM_ROPE`, `FLASH_*`, `SOFTCAP`, `ARGMAX*` | lowered (phase 3) |
| GPU work partitioning | flash split/merge, segments, `GEMM_SPLITK` and its zero/cast, `GEMM_BLK_PF`, `GEMM_LT_PF`, size-specialised GEMM arms, split-bf16 and 3×TF32 arms | lowered to the plain operation |
| Decoder variants | per-layer inputs (`PER_LAYER_INPUT`, `GLU_STRIDED`), per-layer attention geometry | lowered (phase 5) |
| Routed experts | router score / top-k, expert gate-up and down, combine, align and grouped prefill forms | lowered to §8.3 (phase 6); pointer-table operands dropped |
| Signal set, in its bf16-operand mode | `DENSE_GEMM_F32`, `GEMM_F32`, `LAYERNORM_F32`, `RMSNORM_F32`, `ROW_STATS_F32`, `CONV1D_F32`, `CONV_TRANSPOSE1D_F32`, `CONV2D_F32`, `CAUSAL_DEPTHWISE_CONV1D_F32`, `PACK_NCFW_ROWS_F32`, `ATTENTION_F32`, `RELATIVE_ATTENTION_F32`, `GROUPED_ATTENTION_F32`, `CHUNK_ATTENTION_F32`, `ROPE_AXIAL_F32`, `LSTM_CELL_F32`, `UNARY_F32`, `BINARY_F32`, `GLU_F32`, `SILU_F32`, `RELU_F32`, `SCALED_ADD_F32`, `BROADCAST_ADD_F32`, `ARGMAX_F32`, `REDUCE_ROWS_F32`, `LENGTH_AFFINE_U32`, `TRIM_SILENCE_F32`, `CUMSUM_F64`, `RAND_F32` | lowered (phases 7, 10) |
| Stream state and movement | `GATHER_ROWS_F32`, `COPY_COLS_F32`, `STREAM_TAIL_F32`, `ROW_GATHER` | lowered as gather/scatter on `state` (§9.3) |
| Pipeline decoder glue | `EMBED_OVERLAY_BF16`, `EMBED_POS_BF16`, `EMBED_FRAME_BF16`, `GEMV_F32_OUT`, `SAMPLE_FISH_BF16`, `SAMPLE_SMALL_F32` | lowered (phases 7, 10) |
| Media sidecars | `MM_ROWS_BF16`, `MM_SPAN_EXTENT` | rejected until phase 12 (§8.5) |
| Block fp8 | `QUANT_FP8_BLOCK128`, `GEMM_FP8_BLOCK128*`, `GEMM_FP8_BLK`, `GEMV_FP8_BLK`, `DENSE_GLU_FP8_BLK`, block expert ops, `SUM4_BF16` | lowered (phase 6), per §3.2 |
| Other precisions | per-channel `QUANT_FP8` / `*_FP8` / `*_W8A8`, `*_MXFP4`, `*_AFFINE_Q4`, `Q8_GEMM_F32`, `EMBED_F16_F32` | rejected (R8); the int8 form is written by the family emitter, not lowered from `*_W8A8` ops |
| Other model families | MLA, KDA, GDN, Mamba, index/sparse attention, DSA pools, engram, hyper-connections | rejected |
| Cross-GPU protocols | `XREDUCE*`, `XARGMAX_FIN`, `XALLTOALL_HEADS`, `XDCP_GATHER`, `DCP_KV_*` | rejected (become collectives with TP) |
| Interpreter machinery | GQ, trace, poison, counters | not applicable |

The emitter is Rust, writes one MLIR module per unit at a pinned StableHLO version, and lowers
nothing below StableHLO.

**Weights and constants.** Checkpoint tensors are bound by name as today. For `tpu_*` the
device layout of a weight is its logical layout:

- GPU images are not requested: preshuffled weights and scales, split bf16 hi/lo images with
  swizzle, re-blocked conv weights (`#cb16`), channel-tile and phase-major orderings, TMA
  tensor maps, expert pointer tables.
- Derived tensors that are part of the exported weights are bound as they are: weight-norm
  and LayerScale already folded, SnakeBeta `[exp(α) | 1/(exp(β)+1e-9)]`, projection-folded
  codebooks.
- Where an export stores only a GPU ordering, the upload applies a **declared, exact**
  transform recorded in `objects.json`: a permutation. Nothing else is transformed at upload;
  conversion of a checkpoint to bf16 or block fp8 happens at emit, where the gates see it.
- Generated constants (RoPE tables) are `weight` arguments; tied embeddings share one
  argument. Matmul precision is fixed in the compile options, and rounding points follow the
  packet.

### 10.2 Kernel catalog — `scripts/gen_kernels/tpu/`

The counterpart of role cubins. A card is the **complete call contract** of a `tpu_custom_call`
traced from a Pallas/Mosaic kernel at static shapes: operand and result types and layouts, aliases,
side-effect attributes, `backend_config` (MLIR bytecode, flags, memory configs), IR version,
and any sharding context. JAX, jaxlib and libtpu are pinned together per card, and each card
ships a compile-and-reload fixture that runs without JAX (`plowc tpu-cards`). Order of use:

1. plain StableHLO as the baseline;
2. plow-written Mosaic/Pallas cards (`scripts/gen_kernels/tpu/kernels.py`) where measurement shows
   plain XLA loses — implemented today: `dot8`, `lin8` (few-row fused int8 linear), `put_rows` /
   `put_run` / `put_slot` (fused KV + scale writes and slot moves), `experts_routed` /
   `experts_grouped` (scalar-prefetch decode and unpadded-tile prefill experts),
   `causal_prefix_attention` (short 128-row scalar prefix attention for ASR), and
   `gated_projection`. On v6e, a 16-request 1024-ctx Pallas paged-attention sweep lost to XLA,
   while `put_rows`, `lin8`, `experts_routed`/`experts_grouped`, and short-prefix
   `causal_prefix_attention` improved measured step time (`docs/bringup/isa/tpu-v6e.md`).

Cards are per generation (§1.1): block sizes and memory configs are tuned for one chip.

**Flow.** Either two-step or single-command (`plowc tpu-emit --harvest <python>`): the emitter
writes `requests.json` (kernel name, operand types, parameters), `scripts/gen_kernels/tpu/harvest.py`
traces each at those shapes into one private StableHLO function and records its types and digest,
and the emitter places each card's text in the module and calls it; a card whose text does not
match its recorded digest is refused (`crates/devgen/src/tpu/catalog.rs`). The same step traces
reference statements (`reference.py`) as cards without a device kernel for `plowc tpu-cards`
parity checks.

A card spliced into a hand-emitted module compiles through the C API and matches (E16,
passed). Mosaic limits **[doc]**: shape-specialised cards; block last-two
dimensions multiples of 8×128 unless they span the whole array; f32 matmul results; no
integer reductions.

### 10.3 Object build — `plowc tpu-*` (and planned `--emit devblob+tpx`)

`PJRT_Client_Compile(program, CompileOptionsProto)` → `PJRT_LoadedExecutable_GetExecutable` →
`PJRT_Executable_Serialize` → `.tpx`, then `objects.json`. Recipe: `[target] vendor = "google"`,
`isa`, `sku`, `units`, `toolchain = "libtpu-<pin>"`.

Implemented `plowc` commands:

- `plowc --hf-dir <ckpt> tpu-emit --slots <N|auto> --ctx <C> --prefill … --decode … [--mix …] [--attend …] [--logits] [--checks] [--catalog <dir> | --harvest <py>] --out <dir>`: emits routed LLM StableHLO modules, `<program>.json` signatures, and `requests.json`.
- `plowc tpu-cards --catalog <dir> --out <dir>`: emits on-device card-vs-reference parity programs (`check-<card>.mlir`).
- `plowc --hf-dir <ckpt> tpu-asr-emit --frames <F> [--encoder-rungs …] [--decode-slots <N>] [--decode-rungs …] [--greedy-steps <K>] [--greedy-early-stop] [--catalog <dir>] --out <dir>` and `tpu-asr-block`: emits ASR speech pipelines and single-layer roofline blocks.
- `plowc tpu-build --lib <libtpu.so> --dir <dir>` (feature `tpu`, `crates/plowc/src/tpu_build.rs`): compiles every emitted module in `<dir>` and writes `objects.json` (`ObjectSet`: `platform_version`, `pjrt_api`, `libtpu_sha256`, `compile_options`, `libtpu_init_args`, optional `packet_hash`, per-program `module_sha256` / `tpx_sha256` / `signature_sha256`, and `asr_sha256` when `asr.json` is present); a module whose record is current is skipped.

The compile options are the two-field message `num_replicas = 1, num_partitions = 1`: with debug
options left to the library the generated code is byte-identical to a client's full default set,
and a partial debug set is refused by the compiler. Compilation is deterministic for one module in
a fresh process; an executable compiled after another in the same process differs in a few
embedded identifier bytes, so digests identify a build, not a module. The runtime requires
`objects.json`, verifies every `.tpx` (and `asr.json`) digest, and refuses any mismatch in
`platform_version`, `pjrt_api`, `libtpu_sha256`, `LIBTPU_INIT_ARGS`, or paired `packet_hash`.

Compiling without a TPU (`PJRT_TopologyDescription_Create` + `PJRT_Compile`) is **[open: E6]**;
until it passes, objects are built on a TPU host. Unified `--emit devblob+tpx` for generic packet
bundles follows generic packet lowering (§10.1).

### 10.4 Checks

- **Lean.** Checkpoints D and F verify the counter/dependency schedule and allocation safety
  over one shared schedule/address-map payload (`crates/lean_verify/src/checkpoints`). A TPU
  object has neither; both are recorded as not applicable. The TPU obligations are separate,
  named checks: **T-own** (each `state` argument has exactly one aliased result; each `link`
  has one producer and its declared consumers; no tensor is two arguments), **T-eff** (the
  lowered effect order respects every packet dependency edge, including a KV-shared layer's
  read after its source's write), **T-sig** (all objects of a packet agree on `state`
  entries), **T-acc** (every host access a driver table declares has a unit or `rowio` object,
  and no object exposes more). K is kept, with GPU scheduling knobs out of scope for `tpu_*`.
- **Pieces and cards.** Each piece of a family emitter, and each kernel card with a plain
  graph statement, is compared on the device with its reference on generated operands by a
  `check-*` program. It returns, relative to the reference's largest value, the mean
  deviation and the largest deviation beyond one unit in the last place of the result's
  type, in parts per million. A piece is written op for op as its reference lowers, so the
  device compiles the two as one computation and both read zero; two copies that are compiled
  apart round a 16-bit result differently (measured on a run's attention: about one output in
  six on the neighbouring value, none further), which is why the largest deviation is taken
  past that unit. A program is
  then compared as a whole per rung by its greedy predictions on fed passages: two compilations
  of the same step may round differently, so the pass criterion is the predictions at
  high-margin positions (a text the model is asked to repeat), not equality of whole traces.
- **Numerics, decoders.** Per-layer and logit tolerances against the fp32 reference, plus
  deterministic greedy token fixtures. Token-exact agreement across backends alone is brittle,
  and the CPU engine cannot run every packet.
- **Numerics, pipelines.** The existing gates, unchanged in kind, applied to the bf16 form:
  each signal packet against its reference module (rel-L2), task-level accuracy on the fixed
  sets, sampled-code fixtures at fixed seeds. The f32 packets pass near 1e-6; the bf16 form
  will not, so each stage records its own bf16 tolerance with the recipe, and the task-level
  gate is the one that admits it.
- **Numerics, block fp8.** Against the same block-fp8 packet on its GPU backend, and against
  the fp32 reference gate.
- **Round trip.** Every `.tpx` is reloaded in a fresh process before publish.
- **Without a TPU.** The same `pjrt.rs` runs against the open PJRT CPU plugin (signatures,
  ownership, donation, mux and driver lifecycles, the whole signal opcode set) and a
  fake plugin (callback ordering, injected faults). These run in CI; a TPU runner proves
  hardware behaviour.

## 11. Identity and distribution

- **Fingerprint (implemented for v6e):** `crates/plowrt/src/dist/mod.rs` (`probe_sysfs_tpu`) scans
  `/sys/bus/pci/devices` for vendor `0x1ae0` (device `0x006f` → `TPU_V6E` / `tpu_v6e`) and counts
  visible chips without loading `libtpu.so` (avoiding exclusive chip capture). Runtime HBM stats
  come from `PJRT_Device_MemoryStats` when a client is open. Adding further generations extends
  the PCI device-id table and `hwspec`.
- **Bundle verification (implemented):** `crates/plowrt/src/dist/tpu.rs` (`tpu_objects`) checks
  `objects.json`, every `<program>.json` (`ObjectSig::validate()`), every `<program>.tpx` SHA-256,
  and `asr.json` when present.
- **Selection (`plow_asset::dist::assess_one`):** vendor, isa and device count exact — no
  oversubscription, since an object is bound to its topology — plus the libtpu pin being
  installed or installable. Bundles of one process must share a pin.
- **Planned:** `plowrt pull` fetching the pinned libtpu wheel from PyPI into
  `$PLOW_HOME/vendor/libtpu/<pin>` with bundle digest verification (nothing of Google's enters the
  plow registry).

## 12. Load and warm-up

Load = verify key → deserialize each object → upload weights → create state → one warm
execution per object. Each stage is timed and reported separately (deserialize, weight
transfer, state init, first token or first audio). The object count is

```
decoder:  prefill buckets + rungs × ctx buckets (× K variants) (+ second-stage units per rung)
pipeline: Σ capacities per role (one unit each) + rowio objects
```

A co-serving process loads several such sets. If deserialize time or residency makes that too
expensive, objects load lazily by rung or capacity with the widest first, and a request that
needs an unloaded capacity rides the next larger one **[open: E5]**.

## 13. plow-smi

Separate repo, off the critical path. Today `plows-exporter/src/collector/tpu.rs` scrapes
`http://localhost:8431/metrics` as Prometheus text and covers v2–v5p; that port is a gRPC
service (`tpu.monitoring.runtime.RuntimeMetricService`) **[doc]**, and TPUs are invisible to
`top` and `ctl`.

- `plows-gpu/src/backend/tpu.rs`: inventory from `/sys/bus/pci/devices` with no workload
  running; generation table; HBM capacity; owner pid from `/proc/*/fd` on `/dev/vfio/<group>`.
- Runtime metrics over gRPC from the process holding the chips: duty cycle, TensorCore
  utilisation, HBM used/total. No service means an idle device, not an error.
- Temperature and power from the AI Telemetry Collector endpoint when present **[open: E14]**.
- Never loads libtpu. Emits the existing `gpu_*` metric names; inferos gets a fixture captured
  on a real node.

## 14. Phases

Phases are capabilities. Which models each unlocks follows from §3.1 and is tracked with the
recipes, not here.

| # | Deliverable | Gate | Status (v6e) |
|---|---|---|---|
| 0 | PJRT C API bring-up probes: E1–E4 | **E4 passes**: donated cache + slot-table scatter in place, AOT round trip in a fresh process | **Done** (§16.1) |
| 1 | Remaining experiments E5–E21 | numbers recorded per generation; §3.2, §7.1, §7.3, §8.3 choices fixed | **Mostly done** (E6, E13, E14, E15, E21 open) |
| 2 | `device/pjrt.rs`, R1 test, `SlotEngine` refactor items 1–3; `SpeechEngine` extraction & TTS gate lift (items 4–5) | `.tpx` loads and steps; existing backend suites unchanged | **Items 1–3 done**; items 4–5 + CPU/fake PJRT CI plugin open |
| 3 | Emitter + object build (`plowc tpu-emit` / `tpu-build`); identity and dist (`.tpx`, `objects.json`, `dist/tpu.rs`) | parity checks pass; signed bundles verify | **Family emitters + dist done**; generic packet lowering open |
| 4 | `TpuEngine` under `ServeEngine::Tpu(CpuServe)`: greedy + host sampling (`--logits`), rung ladder, synchronous; HBM ledger | serves through mux; token fixtures pass; load stages timed | **Done** |
| 5 | Decoder variants: per-layer geometry, sliding rings, shared caches, large tables (§8.1, §8.2); host token policy (§8.4) | per-layer/logit tolerances; constrained-output fixtures | **Done** (routed decoder + `--logits`) |
| 6 | Routed experts (§8.3); 8-bit weight forms (int8 W8A8, e4m3/W8A16, block fp8) | expert form measured; numeric parity gates | **Done** (int8 W8A8 + FP8 KV + W8A16 speech; block-fp8 packet lowering open) |
| 7 | Speech / pipeline runtime: ASR encoder→decoder handoff, packed decode, `TpuPacketRuntime`, `rowio`, host-driven RNNT, stateless codecs | task accuracy gates; real-time factor | **ASR serving + streaming done** (`asr/tpu.rs`, Qwen3-ASR & Cohere Transcribe 2); generic `TpuPacketRuntime` / RNNT open |
| 8 | Data-parallel over devices; multi-model co-serving on one shared `PjrtDevice` | N replicas on multi-chip VM; co-served workload meets latency table | **Single-chip multi-model ASR co-hosting done**; multi-chip DP open |
| 9 | Context attend ladder, slot compaction, host session parking; in-program LLM sampler, LLM multistep K, lookahead | ITL and throughput against peer on same VM | **Attend ladder, slot compaction, session parking, ASR multistep K done** (dense 3B 1.07× vs peer at c=32); LLM device sampler/K/lookahead open |
| 10 | Guided decoders, multi-stage vocoders, second-stage decoders, streaming codecs (§9.6, §9.7) | sampled-code fixtures; codec parity; real-time stream count | **Offline TTS replay done** (`TpuPrograms::load_variants`, Qwen3-TTS & VoxCPM2); online streaming TTS route open |
| 11 | Device slot copy / `kvcopy`; mixed decode+prefill launches; generic `TokenBatch` | prefix and mixed-step tests pass on TPU | **Whole-slot `copy.tpx` + `--mix` lanes done**; partial `kvcopy` & generic `TokenBatch` open |
| 12 | FP8 KV; kernel catalog; media sidecars; block store; TP | measured against phase 9 baseline | **FP8 KV + 9-kernel Pallas catalog done**; media sidecars, block store, TP open |

plow-smi (§13) proceeds in parallel from day one. Per the repository's performance order
(`docs/bringup/agent-tools.md`), tuning and any peer comparison wait for calibrated
block-vs-roofline tables, a fusion review and per-op targets; kernel or catalog work those
measurements call for is done first. The same order applies to each pipeline stage in phases 7
and 10. A new generation (§1.1) re-enters at phase 1 for its measurements and reuses
everything else.

## 15. Risks and decisions

- **In-place state update (E4).** Passed on v6e (§16.1); remains a mandatory onboarding gate for
  each new generation (§1.1) before enabling full-capacity donated caches.
- **Generic packet lowering effort (§10.1).** Family emitters cover routed LLMs and ASR today;
  lowering arbitrary `dev_isa.h` packet pipelines (`TpuPacketRuntime`) remains the largest
  unimplemented piece and is held by the opcode coverage matrix and CPU-golden parity checks.
- **Masked attention cost (E9).** Context ladders solved dense 3B decode on v6e; long-context
  prefill and high-concurrency attention still benefit from generation-specific tuning or
  selective custom calls (`docs/bringup/isa/tpu-v6e.md`).
- **Expert access (E19).** Solved on v6e by `experts_routed` (decode) and `experts_grouped`
  (prefill/mixed); needs re-tuning per new generation.
- **Signal programs at bf16 (R8, E21).** Waveform codecs and reference encoders are f32 elsewhere
  under tight parity gates. Experimental TTS recipes keep f32 waveform decoders where parity
  requires it; moving a stage to bf16 or W8A16 requires passing its intelligibility/WER gate
  (e.g. VoxCPM2 W8A16 traded 17 → 22 word errors on 169 words for 2.45× generator speedup,
  `docs/runtime/tts.md`).
- **Launch granularity (E7).** Host-driven loops and second-stage decoders issue many small
  launches at a fixed cadence; v6e synchronous launch is ~105 µs (~182 µs with scalar readback),
  so chaining steps on device (like ASR `greedy_steps` + `greedy_early_stop`) materially reduces
  host overhead when streams are few.
- **8-bit arithmetic on the device (E17).** On v6e, int8 (W8A8) runs natively on the MXU while
  8-bit float weights (`f8E4M3FN` / `f8E4M3B11FNUZ` / `f8E5M2`) convert in-program, halving HBM
  and gaining ~13–23% over bf16 on large projections rather than 2×.
- **Object count and residency (E5).** Pipelines and attend/decode ladders multiply executables;
  ladders must stay pruned and shared-weight variant loading (`TpuPrograms::load_variants`) used
  so weights are never duplicated.
- **libtpu churn.** Releases arrive roughly biweekly and blobs are build-bound; a deserialize
  abort on one generation was reported on 2026-11-18 (`google-pytorch/torch_tpu#6802`). Mitigation:
  pin, enforce `ObjectKey` strictly, republish per pin, keep two pins live.
- **Licence.** No redistribution grant is visible for `libtpu.so`; fetch at install. Needs legal
  sign-off before a node image embeds `libtpu.so`.
- **HBM.** Full preallocation makes capacity a hard limit per generation (§3.3); the smallest
  generations fit small models only.
- **Open decisions:** whether to invest in off-box compile (E6) vs TPU-host build runners;
  priority of generic `TpuPacketRuntime` lowering vs direct family emitters for online TTS
  streaming (`SpeechEngine`); DP vs SPMD TP priority for multi-chip hosts; legal/packaging flow
  for `plowrt pull` fetching `libtpu`.

## 16. Experiments

| | Question | Method |
|---|---|---|
| E1 | Inventory and identity | PCI ids, `iommu_group`, `/dev/vfio`, metadata `accelerator-type` / `tpu-env`, `TPU_*` env |
| E2 | Bare host without Python | `dlopen`, `GetPjrtApi`, `PJRT_Client_Create` with no options; required env and hugepage settings; devices and attributes |
| E3 | Single ownership | a second process while the first holds the client |
| **E4** | **Donated state in real programs** | (a) one attention block: runtime-indexed decode write, ragged chunk write (`row < clen`), attention read of the updated cache, ring wrap, token readback; K-step variant. (b) a slot table `[slots][tail][C]`: gather rows by a slot lane, compute, scatter back. Compile → serialize → fresh-process load. Sweep donated capacity 1–16 GiB separately from the read extent (extent cost is E9); record latency, peak `bytes_in_use`, optimised HLO and buffer assignment |
| E5 | Serialization contract and load time | load on another VM, device count, libtpu version, generation, device assignment; time compile, deserialize, first execution; 10²–10³ objects resident |
| E6 | Off-box compile | `PJRT_TopologyDescription_Create` + `PJRT_Compile` without TPUs |
| E7 | Launch overhead, chaining, threads, faults | 10k trivial launches; a 50 Hz cadence of small launches beside a large one; submit n+1 on n's result futures; `kMaxInflightComputations` 1 vs 2; launches from several host threads on one client; callback thread; behaviour after an injected error |
| E8 | Loops in one launch | unrolled K vs `while` with early exit; a data-dependent `while` (a transducer step) |
| E9 | Read cost vs context | decode attention at `kvlen` 512 inside extents 2k/8k/32k; a scalar-prefetch grid kernel |
| E10 | Upload path | `BufferFromHostBuffer` semantics, `DmaMap`, GB/s from mmap |
| E11 | Partial readback | row-gather `out` vs `PJRT_Buffer_CopyRawToHost` (layout, alignment); a `[V]` logits row per step |
| E12 | Argument count and residency | objects with 10²–10⁴ parameters; fragmentation after load/unload cycles |
| E13 | Multi-device | one object on each device via `execute_device`; SPMD over 4; device-to-device copy |
| E14 | Telemetry | gRPC `ListSupportedMetrics` idle and busy; collector endpoint |
| E15 | Address space | RSS after `dlopen`; allocator conflicts under `RTLD_LOCAL` |
| E16 | Custom call outside JAX | a harvested `tpu_custom_call` contract in a hand-emitted module compiles through the C API and reloads |
| E17 | Block fp8 on the device | compile, run and time a block-128 GEMM three ways: `f8E4M3FN` operands, in-program decode to bf16, and the bf16 baseline; the activation quantization step; an `f64` cumulative sum |
| E18 | Large-table gather | rows from a multi-GiB `[vocab][layers·width]` table and from a tied embedding at B = 1…64 |
| E19 | Expert access | §8.3's three forms at decode B = 1, 16, 64 and prefill T = 1024, 2048, for a representative (E, k, I, H) |
| E20 | Device handoff between objects | a result handle of one executable as the argument of another loaded executable, same client; lifetime under donation |
| E21 | Signal kernels at bf16 | conv1d, conv-transpose1d (stride = kernel / 2), depthwise conv, LSTM cell and short-window attention at codec shapes with bf16 operands: throughput, and error against f32 through a full codec |

### 16.1 Results by generation

Measured through the PJRT C API with no Python at run time (objects compiled from StableHLO text
through `PJRT_Client_Compile`, serialized, and loaded in a fresh process). v6e hardware and ISA
constraints live in `docs/bringup/isa/tpu-v6e.md`. One column per generation; a new generation
adds a column.

| | Result | v6e (1 chip, libtpu 0.0.48, PJRT API 0.115) |
|---|---|---|
| E1 | PCI identity | vendor `0x1ae0`, device `0x006f` (`tpu_v6e`); detected via sysfs without loading `libtpu.so` |
| E2 | bare host | passes with no client options: `dlopen` 0.03 s, client create 1.5 s, one device, 31.24 GiB usable |
| E3 | single ownership | confirmed: a second process is refused by name while the first holds the chip |
| E4a | donated cache, alias-marked: runtime-indexed write, attention read of updated cache, small readback | 1 / 4 / 16 GiB capacity: 301 / 280 / 274 µs per step; peak HBM = capacity. **In place, no capacity-proportional cost** |
| E4a | same, alias marking absent | 1 GiB: 1862 µs per step; peak HBM = 2× capacity (full copy) |
| E4b | slot-table gather / update / scatter, alias-marked | 8 MiB / 0.5 GiB table: 233 / 243 µs; peak = table |
| E5 | round trip & residency | serialize 64–790 KiB per object; fresh-process load ~3 ms for a small object; loaded-but-unused objects (28 vs 20) add no step penalty. Cross-version compatibility remains version-bound |
| E7 | launch overhead, trivial program | synchronous 105 µs; chained on previous result future 65 µs; with scalar readback 182 µs. Fault recovery & multi-thread concurrency still open |
| E8 | device `while` loop with early exit | passes and runs in ASR `greedy8-bf16` (`greedy_early_stop = true`): executes step 0 then loops while below limit and outside stop set, donating final KV |
| E9 | read cost vs context | context attend ladder closed dense 3B gap vs peer (0.63× → 1.07× at c=32). Pallas 16-req 1024-ctx paged attention lost to XLA (199–265 µs vs 150–165 µs); short 128-row Pallas causal prefix improved scalar Cohere decode (1,453 → 1,382 µs at pos 31) |
| E10 | upload, `BufferFromHostBuffer` from pageable memory | 7.8–8.3 GiB/s at 1 GiB; 3.4–3.8 GiB/s at 4–16 GiB |
| E16 | harvested `tpu_custom_call` outside JAX | passes; 9 Mosaic/Pallas cards in `scripts/gen_kernels/tpu/kernels.py` compile via `plowc tpu-build` and pass `plowc tpu-cards` on-device checks |
| E17 | 8-bit operands & matrix unit | bf16 4096³: 288 µs ≈ 477 TFLOP/s; ASR calibrated floor 459.45 BF16 TFLOP/s, 854.54 GB/s. `f8E4M3FN` / `f8E4M3B11FNUZ` / `f8E5M2` / `int8` accepted; 8-bit weights halve HBM and gain 13–23% on large GEMVs; int8 W8A8 runs natively on MXU; uint8 LUT decode is 3 orders slower |
| E19 | expert access, one row, E = 128, k = 8, I = 704, H = 2816, per layer incl. launch | plain StableHLO: general gather 2.7 / 3.8 ms (bf16 / e4m3); contiguous slices 0.20 / 0.21 ms; all experts masked 1.36 / 1.23 ms. Pallas `experts_routed` + `experts_grouped` and `put_rows` / `lin8` further reduce served step latency (`scripts/gen_kernels/tpu/kernels.py`) |
| E20 | device handoff between executables | passes and runs in ASR serving (`encoder` → `projection` → `decoder` pass `Buf` handles directly within one `PjrtDevice` without host round-trips) |
| — | served LLM (`plowrt serve`, v6e) | dense 3B bf16 (32 slots × 2 K, attend ladder): 164 / 1190 / 3501 tok/s at c = 1 / 8 / 32 (1.01× / 0.96× / 1.07× vs peer 0.34). Routed 26B (4B active, W8A8 + FP8 KV, 20 slots × 12 K): served under agentic voice traffic (`plowc tpu-emit` + `TpuEngine`) |
| — | served ASR & offline TTS (v6e) | co-hosted Qwen3-ASR + Cohere Transcribe 2 (BF16 & W8A16, up to 32 slots, HTTP/SSE/WS/Realtime) validated across burst, sustained, random, and step traffic (`docs/runtime/asr.md`). Offline Qwen3-TTS & VoxCPM2 multi-width (1/4/16) BF16 & W8A16 replay validated (`docs/runtime/tts.md`) |

Consequences already drawn: phase 0's gate is met on v6e; the per-slot fallback of §7.3 is not
needed there; donated state updates, device-to-device executable handoff, harvested Pallas cards,
and device `while` loops with early exit all work through the bare PJRT C API on v6e. Open
experiments for v6e: E6 (off-box compile), E13 (multi-chip SPMD/relocation), E14 (telemetry),
E15 (RSS/allocator audit), and E21 (bf16 waveform codec parity).
