# 32 — Google TPU backend (design)

> **Status: design. Nothing here is implemented, and no TPU-side claim has been run on a TPU.**
> TPU facts are tagged **[doc]** (Google docs, the PJRT C header at API 0.118, the StableHLO
> spec, JAX source), **[re]** (unofficial reverse-engineering notes on one libtpu build; a
> hypothesis) or **[open: En]** (settled by experiment n in §16). Plow facts are from the code.
> Sizes marked ≈ are computed from packet geometry or nominal parameter counts, not measured.

Plow cannot ship its own kernels to a TPU: the only executable unit is a whole static-shape XLA
program compiled by Google's closed `libtpu.so`. This backend therefore compiles each packet
program to one such executable ahead of time. The chapter defines how the plow contract (packet
+ prebuilt objects, no compiler in `plowrt`) is kept, and how token batching, prefill/decode,
the KV cache, the mux and the speech packet pipelines map onto a device that offers buffer
handles instead of pointers.

**Target set:** every Gemma 4 model, every ASR model and every TTS model that has a canonical
recipe (§3). The bring-up order starts with a plain dense decoder and reaches them in phases
(§14). Every model ships in one of exactly two precision forms, **native bf16** or **block
fp8** (R8). Rejected at emit until designed: MLA latent caches, recurrent/GDN state,
speculative decoding, TP.

---

## 1. What the device gives us

| Property | TPU | Consequence |
|---|---|---|
| Lowest public interface | PJRT C API of `libtpu.so`, input StableHLO **[doc]**; no public ISA | no `runtime/tpu/` interpreter |
| Prebuilt code | `PJRT_Executable_Serialize` / `PJRT_Executable_DeserializeAndLoad`; the blob is platform- and library-version-specific **[doc]**, and sensitive to topology and device assignment **[doc/re]** | the object kind: plowc makes it, plowrt loads it |
| Custom kernels | a Pallas/Mosaic kernel is a `tpu_custom_call` op carrying MLIR bytecode inside the module **[doc]** | spliced in at build time, never loaded separately |
| Shapes | static; bounded dynamism at best **[doc]** | one executable per packet program |
| Element types | StableHLO defines `bf16`, `f16`, `f32`, `f64`, `f8E4M3FN`, `i8`…`i64` **[doc]**; bf16 is the native matmul type; whether libtpu computes on `f8E4M3FN` directly is **[open: E17]** | two precision forms only (R8, §3.2) |
| Memory | HBM is not host-addressable; no reserve/map; buffers are handles; inputs are donatable by default (`non_donatable_input_indices` opts out) **[doc]** | no pointer table, no VMM, no host `memcpy` into KV or into a state table |
| Completion | `PJRT_Event` (`OnReady`, `IsReady`, `Await`, `Error`) **[doc]** | no device counters; host sequence accounting (§6.3) |
| Ownership | one process holds the chips **[re]** **[open: E3]** | all models, pipelines, replicas and metrics share one `plowrt` |
| Compiler location | inside `libtpu.so` | "no compiler in plowrt" is behavioural (R1) |

HBM per chip **[doc]**: v5e 16 GiB, v6e 32 GiB, v5p 95 GiB, tpu7x 192 GiB exposed as two
96 GiB PJRT devices. A *chip* is not always one PJRT *device*; §7.4 keeps them apart.

## 2. Rules

- **R1. plowrt never compiles.** The compile entry points (`PJRT_Client_Compile`,
  `PJRT_Compile`, PhaseCompile) keep their slots in the mirrored C table (ABI layout) but have
  no safe wrapper in `plowrt`; a test asserts no call site. Load refuses, by name, an object
  whose compatibility key (§5.2) differs from the live device. There is no fallback.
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
  This holds for KV caches and for the slot-indexed state tables of speech packets alike.
- **R5. `libtpu.so` is dlopen'd, pinned and not redistributed** (licence: Google Cloud terms).
- **R6. No model branches in plowrt.** Model shape lives in the packet and in typed object
  signatures (§5.3). Speech control flow stays in the existing named drivers (§9).
- **R7. Host access to device tensors is declared.** Every way a driver touches a packet tensor
  (full write, row write, row copy, read) is listed per tensor in `objects.json`; an access
  outside the declaration is refused by name. Nothing is emulated by reading a tensor back,
  editing it and re-uploading it.
- **R8. Two precision forms.** A `tpu_*` packet is **native bf16** or **block fp8**; every
  model of the target set must exist in at least one, and the emitter refuses anything else
  (per-channel W8A8, W8A16, MXFP4, Q8, fp16 weights, f32 matmul operands). f32 survives only
  as declared islands inside a program (§3.2); an island is not a form.

## 3. Model coverage

### 3.1 What each family adds

The baseline is a dense bf16 decoder (Llama, Qwen3). Everything below is what the audited
packets need beyond it; "§" is where this chapter answers it.

| Family | Models | Needs beyond the baseline | § |
|---|---|---|---|
| Gemma 4 dense | 12B, 31B | per-layer attention geometry (sliding hd 256 / full hd 512, different KV head counts, partial RoPE, V from the raw K projection on full layers, weightless `v_norm`), sliding rings, GeGLU, sandwich norms, embed scale, logit softcap | 8.1 |
| Gemma 4 E-series | E2B, E4B | per-layer-embedding prologue over a `[vocab][L·256]` table (≈4.7 GB / ≈5.6 GB bf16), KV-shared tail layers that read an earlier layer's cache and write none | 8.2 |
| Gemma 4 MoE | 26B-A4B | every layer = dense MLP **plus** 128 experts, top-8; expert weights reached on GPU through host-filled device-pointer tables | 8.3 |
| Gemma 4 serving | all | reasoning channel and constrained tools/grammar (host, on the logits row), logprobs, prefix reuse, voice-agent co-serving | 8.4 |
| Gemma 4 multimodal | E4B, 12B, 26B, 31B | f32 encoder sidecar packets, soft-token row injection, bidirectional media spans; experimental and NVIDIA-only at emit today | 8.5 |
| ASR, causal | Qwen3-ASR 1.7B, 0.6B | `encoder.pkt` (`forward.v1`, f32 with bf16-rounding emulation, conv2d + windowed attention) feeding LLM prefill through an embedding overlay | 9.4 |
| ASR, RNNT | Nemotron 3.5 | one packet; f32 FastConformer with Q8 and fp16 weights; slot-indexed streaming caches; LSTM predictor; a host-driven greedy loop with a data-dependent trip count | 9.5 |
| VAD | Silero | none: the recipe's executor is `host`, the packet is device-agnostic | 9.5 |
| TTS, codec LM | Veena, Orpheus | plain LM + `codec.pkt` (SNAC: f32 conv / conv-transpose, noise) | 9.6 |
| TTS, guided LM | Chatterbox, Chatterbox-MTL | CFG slot pairs, host-assembled prompt rows, `s3gen.pkt` (conformer, 10 unrolled Euler steps, HiFT with an f64 phase accumulator), `voice_cond.pkt` | 9.6 |
| TTS, depth stage | Fish S2 Pro, Breeze TTS 2, Maya2, Qwen3-TTS | a second AR program per frame reading the backbone's hidden state on device, in-program samplers with a counter-hash RNG, streaming codec state tables, reference encoders | 9.7 |

### 3.2 Precision forms

Two forms, for all models (R8). A recipe picks one per packet.

| Form | Weights | Arithmetic | Scales |
|---|---|---|---|
| **Native bf16** | bf16 | bf16 operands on the matrix unit, f32 accumulation | none |
| **Block fp8** | e4m3 with a scale grid per 128×128 weight block (`w_scale f32[⌈N/128⌉][K/128]`, checkpoint layout `hf-fp8-block128`) | activations quantized per group of 128 along K (`QUANT_FP8_BLOCK128`, `a_scale f32[K/128][M]`); block dot products, then scale | part of the packet; `weight` (grid) and program-internal (activation) |

- **Block fp8 is defined for GEMM-class ops** (`GEMM_FP8_BLOCK128*`, `GEMM_FP8_BLK`,
  `GEMV_FP8_BLK`, `DENSE_GLU_FP8_BLK`, the block MoE ops). Embedding, lm_head, norms, convs and
  everything a packet leaves in bf16 stay bf16 inside a block-fp8 packet.
- **On TPU block fp8 is first a storage form**: it halves weight HBM. The lowering keeps the
  packet's semantics — the activation quantization is applied as the packet states it, and the
  scaled block dot products are computed either on e4m3 operands or on their exact dequantized
  values, whichever E17 shows libtpu compiles well. Results are gated by tolerance against the
  same block-fp8 packet on its GPU backend.
- **KV** is bf16 in both forms at first. fp8 KV (per-(token, head) scales as extra `state`
  `[slot][kv_head][ring]`) is an option of the block-fp8 form, after E17.
- **f32 islands.** Kept exactly where a packet already has them and nowhere else: norm
  statistics, softmax scores, router scores and MoE partials, sampler mathematics and RNG,
  phase accumulators (`CUMSUM_F64`: f64 if E17 allows it, else a two-float accumulator),
  PCM output. An island never carries a matmul or conv operand.

What that means per family — the packets to emit for `tpu_*`, which is devgen and prep work
outside this backend:

| Family | Packet precision today | TPU form |
|---|---|---|
| Gemma 4 (all five) | bf16 (CPU and bf16 H100 recipes); per-channel W8A8 + fp8 KV (fp8 H100 recipes) | **bf16** from the existing emit. **Block fp8** needs a block-128 checkpoint and a Gemma emit on the block ops; today's per-channel fp8 packets are not a TPU form |
| Speech backbones (Llama- and Qwen3-shaped LMs, T3, depth transformers) | bf16; W8A16 e4m3 on L4 (Fish, Maya2); fp16 depth weights (Maya2) | **bf16**; block fp8 available to the LM like any dense decoder |
| Qwen3-ASR encoder | f32 ops with bf16 rounding marked on every op (it emulates the bf16 reference) | **bf16**: the marked rounding points become the operand type instead of an emulation |
| Nemotron | f32 activations, Q8_0 linears, fp16 conv weights and embedding | **bf16**: weights converted at emit; the f32 ops take their bf16-rounding mode |
| Codecs, vocoders, reference and voice encoders | f32 activations; split-bf16 or 3×TF32 arms on GPU | **bf16** operands with the f32 islands above |

A speech stage is admitted in bf16 only by its own parity gate (§10.4). One is known to be at
risk: the Fish reference encoder is plain f32 on GPU because bf16 weights flip codes. A stage
that fails at bf16 has no TPU form under R8 and is a decision, not a workaround (§15).

A packet's GPU-only precision arms (split-bf16 weight images, 3×TF32, per-size conv arms) are
work partitioning and vanish in lowering (§10.1).

### 3.3 What fits where

Weights are ≈ 2 bytes per parameter at bf16 and ≈ 1 at block fp8 (the grid adds 1/16384);
exact bytes come from `weights.json` at emit.
State is fully preallocated (R4), so a recipe fixes `(slots, max_ctx)` by arithmetic:

```
kv_bytes/slot = Σ over non-shared layers of  2 (K,V) × kv_heads × ring × head_dim × 2 B
ring          = ctx                      for full layers
ring          = next_pow2(window + largest_prefill_bucket − 1)   for sliding layers
```

Worked example, Gemma 4 12B (40 sliding layers, 8 KV heads, hd 256, window 1024; 8 full
layers, 1 KV head, hd 512): with prefill buckets ≤ 1025 the sliding ring is 2048 and a slot
costs ≈ 0.63 GiB of sliding state plus ≈ 0.25 GiB of global state at ctx 16384 — ≈ 0.9 GiB.
Sliding state does not shrink with `max_ctx`, so TPU recipes bound the largest prefill bucket.

| Model | Weights ≈ bf16 / block fp8 | Single PJRT device, bf16 | Block fp8 adds |
|---|---|---|---|
| Gemma 4 E2B, E4B | small; dominated by the PLE and embedding tables, which stay bf16 | v6e and up; v5e only with the host-gather PLE form (§8.2) | little |
| Gemma 4 12B | 24 / 12 GB | v6e (few slots), v5p, tpu7x | v5e (few slots); more slots on v6e |
| Gemma 4 26B-A4B | 52 / 26 GB | v5p, tpu7x | v6e (few slots) |
| Gemma 4 31B | 62 / 31 GB | v5p, tpu7x | nothing on v6e: weights alone fill it |
| ASR, TTS | ≤ a few GB each | any; the voice-agent trio (ASR + E4B + TTS) is sized as one ledger (§6.2) | — |

31B on v6e needs TP across chips, which is not in the first phases.

## 4. Shape of the system

```mermaid
flowchart LR
    subgraph BUILD["build host"]
        PKT["packets: model.pkt, encoder.pkt,<br/>codec.pkt, s3gen.pkt, …"] --> SEM["devgen tpu: semantic lowering<br/>typed tensors, effects → StableHLO"]
        PIPE["packet_pipeline.json<br/>drivers, roles, sequences"] --> SEM
        CAT["kernel catalog<br/>harvested tpu_custom_call contracts"] --> SEM
        SEM --> MLIR["one module per program<br/>or declared sequence"]
        MLIR --> CC["plowc: PJRT Compile + Serialize"]
        CC --> OBJ["tpu/*.tpx + tpu/objects.json"]
        OBJ --> VER["fresh-process reload<br/>numeric + token + audio fixtures"]
    end
    subgraph RUN["serving host — one process owns the chips"]
        LOAD["device/pjrt.rs<br/>DeserializeAndLoad only"] --> ENG["exec/tpu.rs TpuEngine<br/>buffer table, launches"]
        LOAD --> PRT["TpuPacketRuntime<br/>(PacketRuntime)"]
        ENG --> SE["CpuServe (SeqEngine)"] --> MUX[serve/mux.rs]
        PRT --> DRV["ASR / TTS drivers<br/>causal, rnnt, codec, guided"]
        DRV --> MUX
        TURN["device turn (cosched)"] -.-> ENG
        TURN -.-> PRT
    end
    PKT --> LOAD
    OBJ --> LOAD
    SMI["plow-smi: sysfs + gRPC :8431<br/>never loads libtpu"] -.-> RUN
```

## 5. Artifacts

### 5.1 Layout

```
<assets>/model.pkt  build.json  weights.json  plow_config.h   # unchanged
<assets>/encoder.pkt  codec.pkt  s3gen.pkt  …                 # unchanged; each has its own object set
<assets>/tpu/objects.json                                      # signatures, key, evidence, host access
<assets>/tpu/<packet>/<role>-<rows>[-c<ctx>][-k<K>].tpx        # one serialized executable each
```

Dist changes: `objset_root("google") = "tpu"`; `.tpx` in `OBJSET_SUFFIXES`; a manifest role
for `tpu/objects.json` (an unclassified asset is reported today,
`crates/plowrt/src/dist/manifest.rs`); `runtime_compiled("google") = false`
(`crates/plow-asset/src/dist.rs`). The recipe declares `vendor = "google"`; the isa-prefix
derivation there (`gfx*`→amd, `sm_*`→nvidia, else cpu) gains `tpu_*`→google so a disagreement
is still refused.

Modular bucket packets ([31](31-modular-packet-buckets.md)) need nothing new: a bucket is one
program pinned to a base tensor table, which is exactly one object checked by T-sig (§10.4).

### 5.2 Compatibility key

Recorded in `objects.json` and `build.json` `runtime_requires`, checked before any load:

- **what was compiled**: packet hash, module digest, emitter version, catalog card digests,
  StableHLO version, serialized `CompileOptionsProto` (precision, replica and partition counts,
  device assignment), `LIBTPU_INIT_ARGS`;
- **what compiled it**: libtpu digest and version, PJRT API version, `platform_version`;
- **where it runs**: generation, topology, PJRT device ids, argument layouts and shardings.

A libtpu bump republishes every TPU bundle. The dist label carries the pin so two can coexist:
`<isa>-<sku>-tp<n>-<ctx>-lt<pin>`.

### 5.3 Signature

`objects.json` lists, per executable, **every** argument and result in call order, fully
expanded (no globs): packet tensor name, dtype, shape, layout, sharding, and a kind:

| Kind | Meaning | Shape rule |
|---|---|---|
| `weight` | uploaded once; marked non-donatable | packet tensor shape; logical layout (§10.1) |
| `state` | persistent; donated; result index given | full capacity (`[db]…`, `[ctx]`, `[slots]…`), identical in every object of the packet |
| `link` | produced by one object, consumed by a later one, never read by the host (a backbone step's hidden rows for the depth stage; an encoder's rows for the joint) | producer's shape; the consumer donates it unless a second consumer is declared. Passing one executable's result to another is **[open: E20]** |
| `step` | host-written for this launch | bucket-shaped (`[B]`, `[T]`, scalars) |
| `out` | produced for the host | bucket-shaped |

Weights are always parameters, never constants: one device copy serves all objects and nothing
is folded into a blob.

Each packet tensor also carries its **host access** (R7): `none`, `write` (whole), `rows`
(row-range write, copy or read through `rowio`, §9.3), `read`. It is derived at emit from the
driver's access table (§9.1), not discovered at run time.

The PJRT executable metadata has no portable per-result alias table **[doc]**. Alias evidence
is therefore produced at build time (optimised HLO and buffer assignment for each `state`
argument), stored in `objects.json` bound to the blob digest, and re-proved behaviourally by
E4's method in `plowrt qualify`. Load checks digests, the key, and that all objects of a packet
agree on every `state` entry.

## 6. plowrt

### 6.1 Device layer — `crates/plowrt/src/device/pjrt.rs`, feature `tpu`

`Backend` (`device/mod.rs`) is byte-addressed: `alloc → DeviceMem{base,len}`, `upload(dst,
off, bytes)`, a required `launch_persistent`. PJRT does not fit it and is not forced into it.
`pjrt.rs` is a typed sibling:

```rust
pub struct PjrtDevice { /* client, devices, api table */ }
impl PjrtDevice {
    pub fn load(&self, tpx: &[u8]) -> Result<Exec>;                    // DeserializeAndLoad
    pub fn buffer_from_host(&self, ty: ElemTy, dims: &[i64], src: &[u8]) -> Result<Buf>;
    pub fn zeros(&self, ty: ElemTy, dims: &[i64]) -> Result<Buf>;
    pub fn execute(&self, e: &Exec, args: &[&Buf], keep: &[i64]) -> Result<(Vec<Buf>, Event)>;
    pub fn to_host(&self, b: &Buf, dst: &mut [u8]) -> Result<Event>;
    pub fn memory_stats(&self, dev: usize) -> Result<MemStats>;
}
```

- Shared with the other backends: inventory, `fingerprint()`, `DevId` (tag `tpu`),
  `dist::live_target`.
- One `PjrtDevice` per process is shared by every engine and packet runtime; it is `Sync` only
  as far as E7 shows the client to be, and until then launches are serialised by the device
  turn (§7.4).
- `dlopen` order: `--libtpu` / `PLOW_LIBTPU`, then `$PLOW_HOME/vendor/libtpu/<pin>/libtpu.so`,
  `RTLD_LOCAL` (libtpu embeds tcmalloc and overrides `operator new` **[re]** **[open: E15]**).
- `PJRT_Api_Version` and each struct's `struct_size` are checked before first use.
- Every extension used (none in phase 1) is named in §16 and probed at load.
- New variants: `hwspec::Vendor::Google`, `Arch`/`IsaLevel` `tpu_v5e | tpu_v6e | tpu_7x`,
  `ExecutorClass::TcGoogle`, `DeviceHandle::Tpu`, `ServeEngine::Tpu`, the `abi.json` isa rule,
  tunedb `decode::Backend`, and a `"tpu"` arm in `load_packet_runtime_on`
  (`exec/packet_runtime.rs`).

### 6.2 Memory — a buffer table replaces the pointer table

`PlowProgram.tensors` is a device-pointer table indexed by tensor handle. `TpuEngine` and
`TpuPacketRuntime` keep the same index space over `Buf`:

| Class | Buffer | Notes |
|---|---|---|
| weights | one per tensor, from the mmap'd safetensors | upload path chosen by E10 |
| cache state (`kv.*`) | one per packet cache tensor, full capacity, zeroed on device | donated every launch |
| stream state (`state.*` slot tables of speech packets, sampler histories) | one per tensor, full capacity | donated; rows addressed by host-written slot lanes |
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
residency are **[open: E4, E12]**.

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
- step n+1 is submitted with step n's result handles (PJRT results are futures) **[open: E7]**;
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

Three ways into the mux exist: the CUDA arm calls ~120 `GpuEngine` methods directly; AMD
implements ~46 `SeqEngine` methods; Metal implements `SlotEngine` under `CpuServe`
(`serve/cpu_serve.rs`), which holds a `Box<dyn SlotEngine>` and provides the required
`SeqEngine` surface. TPU takes the Metal route: `ServeEngine::Tpu(CpuServe)`.

`SlotEngine` as it stands:

```rust
fn prefill_buckets(&self) -> Vec<(usize, u32)>;
fn prefill_slot(&mut self, slot: usize, prompt: &[u32]) -> Result<u32>;
fn prefill_slot_chunk(/* slot, prompt, Chunk */) -> Result<()>;
fn last_token(&self) -> Result<u32>;
fn decode_step_batched_at(/* pos, kvlen, ids, decode program */) -> Result<Vec<u32>>;
fn model(&self) -> &CpuModel;                       // ← host-memory model
fn max_ctx(&self) -> usize;   fn describe(&self) -> String;
fn logits_row(&self, row: usize, out: &mut Vec<f32>) -> bool { false }   // optional
fn pack_rows(&self) -> Option<u32> { None }                              // optional
fn prefill_packed(/* members */) -> Result<Vec<u32>>;                    // optional
```

A preparatory refactor, with no behaviour change on CPU, Metal or CUDA:

1. Replace `model() -> &CpuModel` with `meta() -> &SlotMeta`. `CpuServe` uses the model beyond
   construction — `decode_prog_for`, `blob.progs` widths — so `SlotMeta` carries: blob program
   table and widths, decode-program selection, `live_kv`, batch, ring slack, prefix
   eligibility. `TpuEngine` loads without `CpuModel` (which resolves CPU kernels).
2. Move the one host-memory operation in `CpuServe` — cross-slot `share_prefix`, a
   `copy_nonoverlapping` per tensor and head — behind `SlotEngine::copy_prefix(from, to, rows)
   -> Result<bool>` with a declining default. Same-slot session resume only moves cursors and
   stays in `CpuServe`.
3. Add capability methods `SlotEngine::{host_sampling, multistep_quantum, multi_step}` with
   declining defaults and `CpuServe` delegation. `CpuServe` declines multistep and inherits
   `host_sampling = false` today, so without this the wrapper caps TPU at greedy — and Gemma 4
   reasoning-channel forcing, grammar masks and guided-LM draws all sit behind host sampling.
4. Extract the speech surface. The mux's speech paths (`SpeechJob`, `DepthJob`: prompt
   overlays, frame-code rows, the depth step, per-slot sampler reset, speaker memory) take
   `&mut GpuEngine` and reach device pointers directly; they go through neither `SeqEngine`
   nor `SlotEngine`. They move behind a `SpeechEngine` trait — `write_overlay`,
   `write_frame_codes`, `depth_step`, `reset_stream`, `set_speaker_memory` — implemented by
   `GpuEngine` as pure delegation and by `TpuEngine` (§9.7).
5. Lift the build gates. `tts` is `cfg(feature = "cuda")` with a stub `serving` otherwise, the
   batched-stream RNNT paths are CUDA-only, and codec, reference-encoder and voice-conditioning
   loaders pass the literal `"cuda"` to `load_packet_runtime_on`. The gate becomes
   `any(cuda, tpu)` and the backend name comes from the serving engine.

`kv_rebase`, instruction patching and reading `last_token` from host memory are internal to the
CPU and Metal engines and have TPU counterparts inside `TpuEngine` (§7.2).

Phase 4 offers greedy plus host sampling (`host_sampling = true`, `logits_row`), and
`honours_sampling` follows from that. If phase 9 needs more than the delegation in (3),
`TpuEngine` implements `SeqEngine` directly; the shared tick body is kept either way, and
`mux.rs` gains no `cfg(feature = "tpu")` behaviour site.

## 7. Serving adaptation (LLM)

### 7.1 Token batch, rows and rungs

| Mechanism today | On TPU |
|---|---|
| Rung ladder (`PLOW_DECODE_BATCH_LADDER`), recorded positionally in the packet | unchanged; one `decode-<B>.tpx` per rung |
| Rung chosen by **highest live slot**; row b = slot b; idle rows below the extent run as padding with `kvlen = 1` and still write their slot's KV | unchanged. Rung B takes full-capacity state and statically addresses slots `0..B`. No row→slot gather in the ordinary path |
| Mux holds the extent low (`admission_limit`); slots never compact | unchanged |
| Step inputs `in.ids/in.pos/in.kvlen` | `state` at full capacity; the rung reads the first B entries |
| Greedy token: `ARGMAX_FIN` writes `in.ids[b]`, host reads it | the program writes `in.ids` and `last_token[slot]` (state) and returns a `[B]` token snapshot (`out`) for the host |
| `d_last` (every slot's newest token; feeds decode rows riding a packed launch whose `in.ids` holds compact rows) | `last_token[db]` is distinct state for the same reason; packed programs gather from it by slot |
| Device sampler `plow_sample`/`plow_penalize`/`plow_advance` (separate cubin) | phase 9: folded into decode. Needs its own contract: params `[B]`, RNG stream and seed reset per sequence, penalty history `[db][V]` reset on admit, and feedback of host-edited tokens. Frequency/presence/bias rows stay on the host, as on CUDA |
| `PLOW_MULTISTEP=K` (`MultiStep`: ring `[batch][K]`, `fed [batch]`) | phase 9: `decode-<B>-k<K>.tpx`, the step repeated K times (unrolled, or `while` if E8 passes) with the same ring and `fed` semantics. Never for speech rows, as today |
| `DecodePipe` | §6.3 lookahead |
| `TokenBatch` / packed prefill / mixed step | phase 11; contract below |

**Token-batch contract.** The descriptor's arrays (`input_ids[T]`, `positions[T]`, `active[T]`,
`sample_rows_idx[S]`) become `step` tensors at fixed capacities T and S, with counts
`real_rows`, `sample_rows` as scalars (`S = 0` must skip the output segment). Flattening spans
to a per-row `rowslot[T]` alone loses information, so the launch also carries, per row:
attention bounds (`kv_row0`, `kv_len` of its span) and a reset bit, and per span: `state_slot`,
phase flags (`RESET_STATE | DECODE | SAMPLE`) and row boundaries. Padding rows write no state.
Outputs map back to slots through `sample_rows_idx`. Speculative `rowslot` verify is rejected.

**Context length.** Dense masked attention reads the whole cache extent whatever `kvlen` is.
Two answers, chosen by E9:

1. **Context ladder** — decode objects per `(rung, read-extent bucket)`. The bucket bounds the
   *read extent of full-attention layers only* and is chosen to cover the largest live `kvlen`
   in the extent (for a K-step object, `kvlen + K`). Rules that keep it sound:
   - write positions are never bounded by the bucket (an idle row can sit at a high `pos` with
     `kvlen = 1`);
   - sliding layers ignore the bucket: their ring is `window + chunk − 1` rounded up, `kvlen`
     keeps growing past the wrap, and the read gathers the logical window through the ring mask;
   - RoPE uses absolute positions.
2. **A paged-attention custom call** with runtime grid bounds (Pallas supports data-dependent
   grids via scalar prefetch **[doc]**; the unrolling limit applies to in-kernel loops).

Phase 4 ships (1) with a single bucket. Gemma 4 makes the ladder cheap: only its full layers
(8 of 48 on 12B, 10 of 60 on 31B) scale with the bucket.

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
state. For dense and Gemma 4 packets (single span) those three scalars suffice. Split counts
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
| Cross-slot `share_prefix` (CPU/Metal: host copy; plain bf16 without scales; unwrapped prefixes only) | host-addressable KV | phase 11: `kvcopy.tpx` with scalar `(from, to, rows)`; copies exactly `rows` rows (`select` on row index — a rounded-up copy would overwrite rows the target keeps). Same eligibility limits |
| CUDA block store and VMM prefix (content-addressed 32-row blocks; address-based `StoreOps`; classes Window, Tail, Scale, State; transfer holds; host tier) | a copy kernel, device addresses | later, and a redesign: `memory/kv_store.rs` is address-based and `memory/prefix.rs` owns a `GrowablePool`, so neither is a drop-in policy layer. Needs handle/index storage ops and event-backed fill and hold lifecycles |
| AMD `SharedPrefix` (whole-block multi-map) | VMM aliasing | does not port |
| Sampled-row shared tail (`kv_shared_tail`) | a CUDA executor | not needed; the lm_head row selection already lives in the program |

**The deciding question** is whether libtpu updates a donated multi-gigabyte buffer in place.
XLA's copy insertion adds copies when old and new values overlap in lifetime (a read of the
cache after a write to it, loop-carried state) **[doc]**, and a flat steady-state
`bytes_in_use` does not rule out a large reused temporary. E4 tests the real patterns: the KV
write, and the slot-table scatter of §9.3.

Fallback if it copies: one buffer per slot per cache tensor, with argument b always meaning
slot b (holes included). It bounds a copy to one slot; it does not make updates efficient, and
it multiplies arguments by `db` (E12).

### 7.4 Mux, co-serving, DP and TP

- **Host logic** — admission, fairness, streaming, backpressure, cancellation, stop handling,
  detokenize — is unchanged.
- **Tick thread**: `run_one_tick` on an `EngineThread`, as for CPU.
- **Device turn.** `cosched.rs` forbids two models executing at once because of CUDA
  cooperative-grid occupancy. That reason does not transfer; the rule is kept on TPU as an
  explicit choice (one execution per device, turn held to completion) until E7 measures
  concurrent executions. Every launcher takes the turn: each model's tick thread, the ASR
  encoder thread, the RNNT cohort thread, the codec worker and the vocoder render thread. The
  voice agent (ASR + Gemma 4 E4B + TTS in one process under deadline co-scheduling) is the
  qualifying workload. `serve/portable.rs` today assumes device 0 and the CPU/Metal loaders;
  it gains a TPU loader and the ledger.
- **Devices.** Three notions are kept separate: physical chips (what a recipe's `units`
  counts), PJRT devices (two per tpu7x chip), and replica/partition axes of a compiled
  program. `execute_device` relocation is capability-dependent **[doc]** **[open: E13]**; the
  design assumes one object per target device unless E13 shows otherwise.
- **Data-parallel** (first): replicas `m#r` are N engines behind the in-process router
  (`serve/dp.rs`), one per PJRT device. A pipeline's packets stay on the device of the engine
  they feed.
- **Tensor-parallel** (after DP): baked at compile time. The rank processes, peer scratch and
  `xctr` of `CudaGroupServe` are replaced by one SPMD program; every parameter and state
  tensor needs an explicit sharding or SPMD replicates it. Single host only; multi-host needs
  its own coordination design.

## 8. Gemma 4

All five models lower from the packets their CPU recipes already emit (bf16 weights and KV);
the CPU runtime implements every Gemma text opcode, so it is the per-layer reference for the
dense and E-series models at small context.

### 8.1 Dense (12B, 31B)

Nothing here needs a new mechanism; it needs the lowering to be per-layer typed.

| Property | Lowering |
|---|---|
| Layer pattern (`layer_types`) and window: an immediate of the attention op | static per layer; sliding layers get the ring read, full layers the bucketed read (§7.1) |
| Head geometry: sliding hd 256, full hd 512; KV heads differ by type | per-tensor dims from typed tensors (§10.1); no global `head_dim` |
| Full layers: no `v_proj`, V is the raw K projection (12B, 26B, 31B) | one projection feeds both cache tensors; `HEADNORM_ROPE` lowers per its operand list, not per a fixed q/k/v triple |
| Norms: `q_norm`, `k_norm` with weights, weightless `v_norm`; attention scale 1 | as the packet states |
| RoPE: full layers rotate 64 pairs `(i, i+256)` at θ 1e6 and leave the rest; sliding θ 1e4 | generated tables stay `weight` arguments |
| GeGLU (tanh form), sandwich norms, `layer_scalar` folded into the second residual | math class; bf16 rounding points follow the packet |
| Embedding × `bf16_round(√hidden)`; tied lm_head; softcap 30 | one `weight` argument serves embed and lm_head |

### 8.2 E-series (E2B, E4B)

- **Per-layer embeddings.** The prologue gathers `[B or T][L·256]` rows from a
  `[vocab][L·256]` table, scales, adds a projection of the token embedding, normalises in f32,
  and each layer consumes its 256-wide slice through a gated projection. Two emitted forms
  exist (`PER_LAYER_INPUT`, and the split `GLU_STRIDED` + projection + norm-residual form);
  both lower to the same mathematics, and the `tpu_*` target takes the split form.
- **Where the table lives.** Default: a device `weight` (≈ 4.7 GB E2B, ≈ 5.6 GB E4B), gathered
  in the program — the only form compatible with lookahead and K-step. A `ple=host`
  specialization (the CPU engine's mmap gather, moved to the launch boundary) uploads the
  gathered rows as a `step` input; it frees the HBM on v5e and pins the model to synchronous
  launches. Gather cost from a table this size is **[open: E18]**.
- **KV sharing.** A shared tail layer has no k/v projection and no cache tensor; it reads the
  cache of the last non-shared layer of its type (`kv_source`). In one SSA program that is a
  second use of the source layer's updated value; T-eff (§10.4) checks the read follows the
  source's write in both prefill and decode. E2B's double-wide MLP on shared layers is a
  per-layer dimension.

### 8.3 MoE (26B-A4B)

Every layer runs the dense MLP and the experts and sums them. The router is weightless
RMS × scale × H^−½, a projection, softmax, top-8 with lowest-id ties, renormalisation and a
per-expert scale; partial outputs are f32.

**Expert weights.** On GPU an op reaches them through `moe.ewt` / `moe.est`: host-filled tables
of device pointers, two per expert. Those tensors are not materialised on TPU. The checkpoint's
fused layout is already stacked (`gate_up [E][2I][H]`, `down [E][H][I]`), so each is one
`weight` argument and an expert is an index.

**Top-k** is a `sort` with the comparator (score descending, id ascending) **[doc]**, so ties
match the packet.

**Expert application** has three candidate forms. Sizes for this model: one (row, expert) pair
touches 3·I·H ≈ 5.9 M weights ≈ 12 MB; all experts of a layer ≈ 1.5 GB.

| Form | Shape | Cost | Use |
|---|---|---|---|
| Aligned tiles | sort the `rows·k` pairs by expert; lay them into tiles of R slots, each tile one expert, capacity `ceil((rows·k + E·(R−1)) / R)` tiles; gather one expert per tile; batched matmul `[tiles][R][H]`; scatter-add partials back by row | weight traffic = tiles × 12 MB; padding ≤ E·(R−1) slots | prefill (R ≈ 128) and decode (R = 1 is a plain per-pair gather) |
| All experts, masked | batched matmul over `[E]` with a `[rows][E]` gate that is zero off the top-k | 16× the needed arithmetic; weight traffic fixed at 1.5 GB | decode rungs with `B·k ≥ E` (B ≥ 16), if E19 favours it |
| Paged custom call | a kernel whose block index comes from scalar prefetch: the routed expert ids select which weight blocks are read **[doc]** | no gather copy | catalog card (§10.2) if the two above lose |

The aligned-tile form is the packet's own prefill structure (`MOE_ALIGN_GEMMA_PF`,
`MOE_GROUP_GLU/DOWN_GEMMA_PF`, `MOE_COMBINE_NORM_GEMMA_PF`), restated with a static tile count;
the lowering keeps one structure for prefill and decode and picks R per object. E19 chooses.
The decode opcodes (`MOE_ROUTER_GEMMA_SCORE*`, `_TOPK`, `MOE_EXPERT_GLU_NORM_GEMMA`,
`MOE_EXPERT_DOWN_GEMMA`, `MOE_COMBINE_NORM_GEMMA`) lower to the same graph; the fused and
grouped GPU variants are work partitioning.

In the block-fp8 form the stacked expert tensors are e4m3 with their grids, and the tile
structure is unchanged. Out of scope: the per-channel fp8 and MXFP4 expert ops, and the 26B
speculative drafter.

### 8.4 Serving features

| Feature | Where it runs | On TPU |
|---|---|---|
| Reasoning channel forcing, stop handling, chat template | host, after sampling | unchanged |
| Constrained tools and `response_format` (grammar mask on the logits row) | host | `logits_row` per constrained row: one `[V]` f32 row (≈ 1 MiB at V = 262144) per step. The row's launch is depth 0 (§6.3). An in-program mask (`step` bitmask `[B][V/8]`) is a phase 9 option |
| Logprobs | host, from the logits row | same path |
| Decode pipeline, packed prefill, prefill/decode overlap knobs | CUDA executor features | §6.3, phase 11, not applicable respectively |
| Prefix cache, block store, live rings | VMM | §7.3 |
| Device sampler | separate cubin | §7.1, phase 9 |
| Speculative decoding (26B drafter) | CUDA | rejected |

### 8.5 Multimodal

Experimental today, and the emitter refuses every non-NVIDIA target for it. The design keeps
the door open without scheduling it before phase 12:

- the vision and audio towers are sidecar packets under the `forward.v1` driver — the same
  pipeline runtime, opcode set and bf16 form as §9, with image-count and mel-frame rungs as
  capacities;
- injection (`MM_ROWS_BF16`: rows whose id carries the soft-token bit are replaced from a slab
  through a hash table) lowers like the embedding overlay of §9.4: slab and table are `step`
  inputs, the replacement is a `select`;
- bidirectional media spans (`MM_SPAN_EXTENT`) change the attention mask of sliding layers and
  forbid a chunk boundary inside a span; the mask term is program-internal, the chunk rule
  stays in the host planner.

## 9. Packet pipelines: ASR, TTS and encoders

Speech in plow is not a runtime mode. A compiled asset declares pipelines
(`packet_pipeline.json`: driver, program roles, tensor roles, parameters); a host driver binds
the roles and runs numbered programs through `PacketRuntime` ([20](20-asr-pipelines.md),
[24](24-tts-pipelines.md)). The audio frontend (decode, resample, log-mel), tokenizers, text
rules, sentence segmentation, endpointing and stream scheduling are host code and do not
change. What changes is everything `PacketRuntime` assumes about memory.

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
| `write_tensor_at` (lane tables, per-item codes, `pos_base[slot]`, overlay rows) | H2D at `base + offset` | `step`: edit the shadow. `state`: a `rowio` write (§9.3) |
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

A pipeline role is often a *sequence* of programs: a Qwen3-ASR encoder bucket is a chain of
fused stages, an S3Gen render is one encoder program, forty flow-matching part programs and
one vocoder program. The split exists for GPU launch granularity. On TPU each declared
sequence compiles to **one executable per capacity**, so object count follows capacities, not
capacities × stages, and tensors that live only between the stages are program-internal.

- A launch unit is a program, or a role sequence the pipeline metadata names
  (`program_sequence`, `program_capacity_sequences`), optionally preceded by deferred
  transfers. `run`/`run_sequence` resolves to exactly one unit or is refused by name.
- **Deferred transfers.** Host calls between two runs form a transaction: shadow edits,
  queued row copies, queued row writes. At the next run the runtime uploads dirty shadows and
  either hands the queued copies to a unit that takes them as scalar arguments (the RNNT
  step: `first_frame` → `[copy window, predictor, joint]` in one launch) or issues `rowio`
  launches first.
- **Liveness.** The emitter computes, over the units of a packet, which tensors cross a unit
  boundary: read-before-write in a unit → argument; written and later read by another unit →
  `link` or `state`; named by a host-access entry → `step` or `out`. The rest are internal.
- Capacity ladders are emit-time choices. A codec packet can declare dozens of `(batch,
  frames)` capacities and S3Gen 67 `(batch, tokens)` ones; each is a deserialize and a
  resident executable (§12), so TPU recipes prune ladders to what E5 shows affordable.

### 9.3 Slot-indexed state and `rowio`

Streaming state is whole tables with one row group per stream: cache-aware conformer
attention and conv caches `[slots·rows][C]`, predictor `h`/`c` `[slots][640]`, codec tails
`[256 slots][tail][C]`, sampler histories `[rows][window]`. Programs address them by
host-written lanes (`slot`, `pos`, `key_start`) through gather and store ops
(`GATHER_ROWS_F32`, `STREAM_TAIL_F32` with its ring modes, the stream-input form of
`CONV1D_F32` that reads `[state[slot]; x]`).

- They are `state` (R4): donated, scattered by runtime slot index, returned. Whether that
  scatter is in place for a large table is the same question as the KV write and is part of E4.
- Stream slots are host-pooled as today. Most tables need no reset: a stream at `pos == 0`
  reads zeros by the op's own definition.
- **`rowio`** is the auxiliary object family for the remaining host touches, emitted per
  `(tensor, row capacity)` that an access table declares: `rowwrite(t, row0, n, payload)`
  (speaker memory at a slot, explicit resets), `rowcopy(src, s0, dst, d0, n)`,
  `rowread(t, row0, n) → out`. Each has a typed effect contract and exact-row semantics, like
  `kvcopy`.

### 9.4 Encoder → LLM handoff (Qwen3-ASR)

`encoder.pkt` produces f32 rows; the decoder is an ordinary dense LLM whose prefill replaces
declared prompt rows through `EMBED_OVERLAY_BF16`: an f32 `[overlay_rows][hidden]` tensor and
a u32 index per prompt row (`u32::MAX` keeps the token embedding).

- The encoder is a `forward.v1` pipeline: six single-utterance frame buckets and packed
  chunk buckets, one launch unit each. Its attention is windowed (`GROUPED_ATTENTION_F32`),
  its convs are 3×3 stride-2 (`CONV2D_F32`), and its marked bf16 rounding is the operand type
  (§3.2).
  Packed and single buckets are bit-identical on CUDA by construction (`split_rows` reproduces
  the single-bucket split-K); on TPU the split is not lowered, and the guarantee is restated
  as the numeric gate of §10.4 applied to both bucket kinds.
- **Handoff.** Baseline, as on CUDA: the encoder's `out` rows are read to the host and written
  as the prefill's `step` overlay, once per prefill chunk — a few MB per utterance. The host
  copy also feeds the window cache used for partials. A zero-copy form (the encoder's result
  handle passed as the prefill argument, both in one PJRT client) is a later option that
  needs equal overlay capacities.
- The overlay write is `SpeechEngine::write_overlay` (§6.4), so the mux path is shared with
  TTS prompt rows.
- The decoder runs under the mux as a phase 4 model, greedy. The encoder thread takes the
  device turn (§7.4) instead of running beside the co-tenant's.

### 9.5 RNNT and VAD (Nemotron, Silero)

Nemotron is one packet driven only through `PacketRuntime` by a cohort thread of its own; with
`TpuPacketRuntime` it needs no mux change.

| Piece | Packet form | On TPU |
|---|---|---|
| Subsampling, FastConformer (offline: 15 duration buckets) | convs, `RELATIVE_ATTENTION_F32`, causal depthwise conv, projections (Q8 today) | one launch unit per capacity, bf16 form |
| Streaming encoder | slot tables for attention K/V and conv caches; lanes for slot, position and key start | `state` (§9.3); the batched-stream form is the only one offered (the single-stream form relies on `create_tensor`) |
| Predictor | two LSTM layers of width 640, two state banks | `state` tables; bank choice stays a program selection |
| Joint | rungs up to 16 rows; argmax ids | `out` ids, 4 B per row |
| Greedy loop | **host**: per iteration write the token and lane tables, copy up to 16 encoder rows into the joint window, run predictor + joint, read ids. One joint evaluates up to 16 frames speculatively; the first non-blank invalidates the tail. Iterations ≈ tokens + frames / 16, capped by symbols per frame | one fused launch unit per iteration (§9.2) with shadowed lane uploads and one small download. Cost is launch overhead × iterations, so E7's per-launch figure decides whether this is real-time at the target stream count |

A device-side greedy loop (`while` over predictor + joint with early exit) would remove the
per-iteration round trip. It is not a packet program, so it would be an auxiliary object with
its own typed contract and token fixtures against the host loop; it waits for E8 and E7.

Silero VAD runs on the host executor for every vendor and needs only to be selectable beside a
`google` bundle.

### 9.6 Codec LM and guided LM

- **Veena, Orpheus** (`tts.codec_lm.v1`). The LM is a plain causal model on the mux; seven
  decode steps make a frame and the host demultiplexes codes. `codec.pkt` (SNAC) is stateless:
  it re-decodes a short window with lookahead, one program per `(batch, frames)` capacity, with
  per-item lengths and seeds. Needs: the conv set in its bf16 form, `RAND_F32`. This is the
  first TTS target.
- **Chatterbox, Chatterbox-MTL** (`tts.guided_lm.v1`). Two slots per request (conditional and
  unconditional); prefill rows are host-assembled embeddings (voice rows, text embedding plus
  position, BOS) written through the overlay path; each step the host draws from the two
  downloaded logits rows, so guided rows run at depth 0. The device CFG sampler is a separate
  cubin and is not ported; an in-program CFG draw is a phase 9 specialization.
- **S3Gen** (`codec.v1`). One launch unit per `(batch, tokens)` capacity covering encoder, ten
  Euler steps with baked `t`/`dt` at a doubled CFG batch, and the HiFT vocoder (iSTFT as a
  conv-transpose; the sine-generator phase per §3.2). Voices are slot tensors written by
  `rowio`; the per-voice cached prompt K/V (per step, per block) is `state` filled by the
  `cprefill` units. The NSF phase and seam the host carries between renders stay `step`/`out`.
- **`voice_cond.pkt`, reference encoders** (Mimi, Fish encoder, ECAPA where it is a packet):
  `forward`-style units, run once per cloned voice; results are cached on the host as today.
  The Fish encoder is the stage most likely to fail its gate at bf16 (§3.2).

### 9.7 Depth-stage models (Fish S2 Pro, Breeze TTS 2, Qwen3-TTS, Maya2)

Per frame the backbone decodes one row, then a second transformer samples the remaining
codebooks (9, 15, 15, 31) autoregressively from the backbone's hidden state. The depth program
is an auxiliary program in `model.pkt`, one unrolled program per decode rung.

| Mechanism today (CUDA) | On TPU |
|---|---|
| Depth reads the step's hidden rows and logits in place through pointer tables rebuilt and rebased per row; active rows are compacted | the decode object exports those tensors as `link`s; the depth object takes them at rung width with a row mask. No compaction |
| Backbone launch, then depth launch | **one launch unit** `[decode, depth]` per rung when nothing between them needs the host, returning the frame's codes as one `out`. Two units otherwise |
| Depth KV (`act.fish.*`, per-group caches): rewritten from position 0 every frame | program-internal; never state |
| Samplers `SAMPLE_FISH_BF16`, `SAMPLE_SMALL_F32` (top-k, nucleus, exponential race or Gumbel, repetition-aware resampling, penalties, forced and minimum steps) are packet ops | lowered as mathematics. The RNG is a stateless counter hash of (seed, step, coordinate, draw, class): integer ops, bit-reproducible, so sampled token fixtures are valid across backends |
| Sampler history, penalty bitmap: per-slot rows, memset on admit | `state`; reset through `rowio` |
| Speaker depth memory uploaded at a slot offset | `rowio` write |
| Codes read back per frame; frame embedding `EMBED_FRAME_BF16` of the previous frame's codes feeds the next backbone step | `out` codes (tens of bytes). In the fused unit the codes also feed the next step on device, so the host read is for streaming only and no longer gates the next launch |
| Maya2: cb0 drawn by a host controller from downloaded logits; an optional device controller is a separate cubin | two units with the host draw between them (depth 0). The device controller is not ported; an in-program one would need the controller expressed as packet ops |
| Breeze: T5-style text encoder sub-packet whose rows round-trip through the host into the overlay | §9.4's handoff |
| Stop: class ≥ stop class, checked on the host after readback | unchanged; speech never uses K-step |

**Streaming codecs** (the 12 Hz tokenizer decoder, Mimi, Fish's DAC): `step.b<B>.f<N>` units
over 256-slot state tables (pre-conv tails, rotated attention K\|V windows, upsampler and
residual-unit tails), driven by `stream.slot` and `pos`. The codec worker batches pending
streams into one unit, writes codes and lanes into shadows, and downloads PCM as `out`.
A slot's audio must not depend on its batch (the reason the GPU recipe disables per-size conv
arms); on TPU that is a property to verify per capacity, not a knob.

**Cadence.** A frame is 46–80 ms of audio (12.5–21.5 Hz). Per frame the device sees one or two
LM units and a share of a codec unit, for all streams of the rung at once. E7's launch
overhead and E21's conv throughput decide the stream count; neither is known.

## 10. plowc

### 10.1 Semantic lowering — `crates/devgen`, target `tpu_*`

A packet program is not a dataflow graph: tensors are names and byte sizes, instructions
mutate them, and stream entries encode slice execution and carry protocols. The emitter is
therefore a lowering pass, not a per-instruction translation:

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
6. **Coverage matrix.** Every opcode in `runtime/common/dev_isa.h` (237 today) is `lowered`,
   `rejected` or `not-applicable`, per phase, and an unlisted opcode fails the emit:

| Class | Examples | Status |
|---|---|---|
| Dense LLM mathematics | `EMBED`, `RMSNORM`, norm/residual fusions, `GEMM*`, `GEMV*`, `GLU`, `HEADNORM_ROPE`, `FLASH_*`, `SOFTCAP`, `ARGMAX*` | lowered (phase 3) |
| GPU work partitioning | flash split/merge, segments, `GEMM_SPLITK` and its zero/cast, `GEMM_BLK_PF`, `GEMM_LT_PF`, size-specialised GEMM arms, split-bf16 and 3×TF32 arms | lowered to the plain operation |
| Gemma 4 | per-layer inputs (`PER_LAYER_INPUT`, `GLU_STRIDED`), per-layer attention geometry | lowered (phase 5) |
| Gemma 4 MoE | `MOE_ROUTER_GEMMA*`, `MOE_EXPERT_*_GEMMA`, `MOE_COMBINE_*_GEMMA`, `MOE_ALIGN_GEMMA_PF`, `MOE_GROUP_*_GEMMA_PF` | lowered to §8.3 (phase 6); pointer-table operands dropped |
| Speech signal set, in its bf16-operand mode | `DENSE_GEMM_F32`, `GEMM_F32`, `LAYERNORM_F32`, `RMSNORM_F32`, `ROW_STATS_F32`, `CONV1D_F32`, `CONV_TRANSPOSE1D_F32`, `CONV2D_F32`, `CAUSAL_DEPTHWISE_CONV1D_F32`, `PACK_NCFW_ROWS_F32`, `ATTENTION_F32`, `RELATIVE_ATTENTION_F32`, `GROUPED_ATTENTION_F32`, `CHUNK_ATTENTION_F32`, `ROPE_AXIAL_F32`, `LSTM_CELL_F32`, `UNARY_F32`, `BINARY_F32`, `GLU_F32`, `SILU_F32`, `RELU_F32`, `SCALED_ADD_F32`, `BROADCAST_ADD_F32`, `ARGMAX_F32`, `REDUCE_ROWS_F32`, `LENGTH_AFFINE_U32`, `TRIM_SILENCE_F32`, `CUMSUM_F64`, `RAND_F32` | lowered (phases 7, 10) |
| Speech state and movement | `GATHER_ROWS_F32`, `COPY_COLS_F32`, `STREAM_TAIL_F32`, `ROW_GATHER` | lowered as gather/scatter on `state` (§9.3) |
| Speech LM glue | `EMBED_OVERLAY_BF16`, `EMBED_POS_BF16`, `EMBED_FRAME_BF16`, `GEMV_F32_OUT`, `SAMPLE_FISH_BF16`, `SAMPLE_SMALL_F32` | lowered (phases 7, 10) |
| Multimodal | `MM_ROWS_BF16`, `MM_SPAN_EXTENT` | rejected until phase 12 (§8.5) |
| Block fp8 | `QUANT_FP8_BLOCK128`, `GEMM_FP8_BLOCK128*`, `GEMM_FP8_BLK`, `GEMV_FP8_BLK`, `DENSE_GLU_FP8_BLK`, block MoE ops, `SUM4_BF16` | lowered (phase 6), per §3.2 |
| Other precisions | per-channel `QUANT_FP8` / `*_FP8` / `*_W8A8`, `*_MXFP4`, `*_AFFINE_Q4`, `Q8_GEMM_F32`, `EMBED_F16_F32` | rejected (R8); the `tpu_*` emit does not produce them |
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
traced from a Pallas kernel at static shapes: operand and result types and layouts, aliases,
side-effect attributes, `backend_config` (MLIR bytecode, flags, memory configs), IR version,
and any sharding context. JAX, jaxlib and libtpu are pinned together per card, and each card
ships a compile-and-reload fixture that runs without JAX. Order of use:

1. none — plain StableHLO is the baseline; measured kernel work may precede phase 9;
2. harvested kernels (Ragged Paged Attention) for decode attention;
3. plow-written Mosaic kernels where (1) and (2) lose by measurement: the paged expert kernel
   of §8.3 and the streaming conv of §9.7 are the expected candidates.

Whether a card spliced into a hand-emitted module compiles through the C API is E16, run
before any catalog work. Mosaic limits **[doc]**: shape-specialised cards; block last-two
dimensions multiples of 8×128 unless they span the whole array; f32 matmul results; no
integer reductions.

### 10.3 Object build — `plowc --emit devblob+tpx`

`PJRT_Client_Compile(program, CompileOptionsProto)` → `PJRT_LoadedExecutable_GetExecutable` →
`PJRT_Executable_Serialize` → `.tpx`, then `objects.json`. Recipe: `[target] vendor =
"google"`, `isa`, `sku`, `units`, `toolchain = "libtpu-<pin>"`. A recipe with pipeline packets
builds one object set per packet under one key. Compiling without a TPU
(`PJRT_TopologyDescription_Create` + `PJRT_Compile`) is **[open: E6]**; until it passes,
objects are built on a TPU host.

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
- **Numerics, LLM.** Per-layer and logit tolerances against the fp32 reference, plus
  deterministic greedy token fixtures. Token-exact agreement across backends alone is brittle,
  and the CPU engine cannot run every packet.
- **Numerics, speech.** The existing gates, unchanged in kind, applied to the bf16 form: each
  codec and encoder packet against its reference module (rel-L2), ASR by WER and TTS by CER on
  the fixed sets, sampled-code fixtures at fixed seeds. The f32 packets pass near 1e-6; the
  bf16 form will not, so each stage records its own bf16 tolerance with the model, and the
  end-to-end WER/CER gate is the one that admits it.
- **Numerics, block fp8.** Against the same block-fp8 packet on its GPU backend, and against
  the fp32 reference gate.
- **Round trip.** Every `.tpx` is reloaded in a fresh process before publish.
- **Without a TPU.** The same `pjrt.rs` runs against the open PJRT CPU plugin (signatures,
  ownership, donation, mux and driver lifecycles, the whole speech opcode set) and a
  fake plugin (callback ordering, injected faults). These run in CI; a TPU runner proves
  hardware behaviour.

## 11. Identity and distribution

- Fingerprint: PCI vendor `0x1ae0`, device id → generation, chip count; HBM from
  `PJRT_Device_MemoryStats`; driver = libtpu version. `plowrt target --json` reports
  `vendor: "google"`, `units` = chips, and the PJRT device count separately.
- Selection (`plow_asset::dist::assess_one`): vendor, isa and device count exact — no
  oversubscription, since an object is bound to its topology — plus the libtpu pin being
  installed or installable. Bundles of one process must share a pin.
- `plowrt pull` fetches the pinned libtpu wheel from PyPI into `$PLOW_HOME/vendor/libtpu/<pin>`
  and checks the digest named by the bundle. Nothing of Google's enters the plow registry.

## 12. Load and warm-up

Load = verify key → deserialize each object → upload weights → create state → one warm
execution per object. Each stage is timed and reported separately (deserialize, weight
transfer, state init, first token or first audio). The object count is

```
LLM:      prefill buckets + rungs × ctx buckets (× K variants) (+ depth units per rung)
pipeline: Σ capacities per role (one unit each) + rowio objects
```

A voice-agent process loads several such sets. If deserialize time or residency makes that too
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

| # | Deliverable | Gate |
|---|---|---|
| 0 | `tools/tpu-probe` (Rust, PJRT C API only): E1–E4 | **E4 passes**: one attention block with donated cache and one slot-table scatter, AOT round trip in a fresh process — correct, and at fixed read extent and update size, growing the donated capacity adds neither capacity-proportional latency nor a capacity-sized temporary |
| 1 | remaining experiments E5–E21 | numbers recorded in this chapter; §3.2 (block-fp8 arithmetic), §7.1, §7.3, §8.3 choices fixed |
| 2 | `device/pjrt.rs`, R1 test, CPU-plugin and fake-plugin tests; `SlotEngine` refactor items 1–3; `SpeechEngine` extraction and gate lift (items 4–5) | hand-made `.tpx` loads and steps; CPU, Metal and CUDA suites unchanged |
| 3 | semantic lowering + object build for dense bf16; identity and dist (`.tpx`, key, label) | per-layer tolerances on Llama-68M and Qwen3-0.6B |
| 4 | `TpuEngine` under `CpuServe`: greedy + host sampling, one ctx bucket, rung ladder, synchronous; process-wide reservation ledger | serves through the mux; token fixtures pass; load stages timed |
| 5 | **Gemma 4 dense and E-series**: 12B, 31B, then E4B, E2B (§8.1, §8.2); grammar and reasoning through host sampling | per-layer and logit tolerances; the Gemma logit-parity and fp32-reference gates; tool-call fixtures |
| 6 | **Gemma 4 26B-A4B** (§8.3); **block fp8 form** for LLM packets (§3.2), starting with 12B | same gates; expert form chosen by E19; block-fp8 objects within tolerance of the GPU block-fp8 packet |
| 7 | **Pipeline runtime**: `TpuPacketRuntime`, launch units, `rowio`, speech signal set at bf16. Models in order: Nemotron ASR, SNAC codec with Veena and Orpheus, Qwen3-ASR (encoder + overlay) | per-stage bf16 tolerances recorded; WER and CER on the fixed sets; RTF at one stream |
| 8 | data-parallel over devices; multi-model co-serving; the voice agent (ASR + Gemma 4 E4B + TTS) | N replicas on one VM; the voice SLO table on one device |
| 9 | in-program sampler, multistep K, lookahead, ctx ladder | ITL and throughput against vLLM-TPU on the same VM |
| 10 | **Guided and depth TTS**: Chatterbox and Chatterbox-MTL (S3Gen, voice conditioning), then Fish S2 Pro, Breeze TTS 2, Qwen3-TTS, Maya2 (fused decode + depth, streaming codecs, reference encoders) | sampled-code fixtures; codec parity per capacity; CER; real-time stream count against the CUDA recipe's |
| 11 | `kvcopy`; token batch and packed prefill | mux prefix and mixed-step tests pass on TPU |
| 12 | fp8 KV; Gemma 4 multimodal; kernel catalog; block store; TP | each against phase 9 numbers |

plow-smi (§13) proceeds in parallel from day one. Per the repository's performance order
(`docs/bringup/agent-tools.md`), phase 9 tuning and any peer comparison wait for calibrated
block-vs-roofline tables, a fusion review and per-op targets; kernel or catalog work those
measurements call for is done first. The same order applies to each speech stage in phases 7
and 10.

## 15. Risks and decisions

- **In-place state update (E4).** Decides §7.3 and §9.3 and whether phase 3 starts.
- **Lowering effort (§10.1).** The largest piece of new code. The target set roughly triples
  the opcode coverage of the dense scope; it is held by the coverage matrix and by reusing the
  CPU golden as the opcode-level oracle.
- **Masked attention cost (E9).** Decides ladder vs custom call and the object count.
- **MoE expert access (E19).** A wrong form makes 26B slower than 31B.
- **Speech at bf16 (R8, E21).** Every speech encoder, codec and vocoder is f32 today under
  parity gates near 1e-6, and R8 moves their operands to bf16. Each stage needs a bf16 packet
  and its own gate; a stage that fails (the Fish reference encoder is the known candidate) has
  no TPU form, and the choice is then to retrain or re-export it, or to drop that feature
  (voice cloning for that model) on TPU.
- **Packets that do not exist yet.** A block-fp8 Gemma 4 (checkpoint and emit) and bf16
  variants of the Nemotron and codec packets are prerequisites owned by devgen and prep.
- **Launch granularity (E7).** RNNT decoding and depth TTS issue many small launches at a
  fixed cadence; a per-launch cost near a millisecond is fine, ten is not.
- **e4m3 on the device (E17).** If libtpu neither computes on e4m3 nor decodes it cheaply,
  block fp8 costs time for its memory and stays a fit-only option.
- **Object count and residency (E5).** Pipelines multiply capacities; ladders must be pruned.
- **libtpu churn.** A release about every two weeks; blobs are build-bound; a deserialize
  abort on tpu7x was reported on 2026-11-18 (google-pytorch/torch_tpu#6802). Mitigation: pin,
  republish per pin, keep two pins live.
- **Licence.** No redistribution grant is visible; fetch at install. Needs legal sign-off
  before a node image contains libtpu.
- **HBM.** Full preallocation: v5e (16 GiB) fits speech models and the E-series; 26B needs
  block fp8 to fit v6e, 31B needs v5p or tpu7x in either form (§3.3).
- **Decisions needed:** accept R1 as behavioural; accept R3 and R7; first target generation
  and VM shape (v6e covers E-series, 12B, all speech, and 26B at block fp8; tpu7x covers
  everything); which form each recipe ships first; whether a device-side RNNT loop and an in-program
  Maya2 controller are wanted or the host forms are enough.

## 16. Experiments

| | Question | Method |
|---|---|---|
| E1 | Inventory and identity | PCI ids, `iommu_group`, `/dev/vfio`, metadata `accelerator-type` / `tpu-env`, `TPU_*` env |
| E2 | Bare host without Python | `dlopen`, `GetPjrtApi`, `PJRT_Client_Create` with no options; required env and hugepage settings; devices and attributes |
| E3 | Single ownership | a second process while the first holds the client |
| **E4** | **Donated state in real programs** | (a) one attention block: runtime-indexed decode write, ragged chunk write (`row < clen`), attention read of the updated cache, ring wrap, token readback; K-step variant. (b) a slot table `[256][tail][C]`: gather rows by a slot lane, compute, scatter back. Compile → serialize → fresh-process load. Sweep donated capacity 1–16 GiB separately from the read extent (extent cost is E9); record latency, peak `bytes_in_use`, optimised HLO and buffer assignment |
| E5 | Serialization contract and load time | load on another VM, device count, libtpu version, generation, device assignment; time compile, deserialize, first execution; 10²–10³ objects resident |
| E6 | Off-box compile | `PJRT_TopologyDescription_Create` + `PJRT_Compile` without TPUs |
| E7 | Launch overhead, chaining, threads, faults | 10k trivial launches; a 50 Hz cadence of small launches beside a large one; submit n+1 on n's result futures; `kMaxInflightComputations` 1 vs 2; launches from several host threads on one client; callback thread; behaviour after an injected error |
| E8 | Loops in one launch | unrolled K vs `while` with early exit; a data-dependent `while` (the RNNT step) |
| E9 | Read cost vs context | decode attention at `kvlen` 512 inside extents 2k/8k/32k; a scalar-prefetch grid kernel |
| E10 | Upload path | `BufferFromHostBuffer` semantics, `DmaMap`, GB/s from mmap |
| E11 | Partial readback | row-gather `out` vs `PJRT_Buffer_CopyRawToHost` (layout, alignment); a `[V]` logits row per step |
| E12 | Argument count and residency | objects with 10²–10⁴ parameters; fragmentation after load/unload cycles |
| E13 | Multi-device | one object on each device via `execute_device`; SPMD over 4; device-to-device copy |
| E14 | Telemetry | gRPC `ListSupportedMetrics` idle and busy; collector endpoint |
| E15 | Address space | RSS after `dlopen`; allocator conflicts under `RTLD_LOCAL` |
| E16 | Custom call outside JAX | a harvested `tpu_custom_call` contract in a hand-emitted module compiles through the C API and reloads |
| E17 | Block fp8 on the device | compile, run and time a block-128 GEMM three ways: `f8E4M3FN` operands, in-program decode to bf16, and the bf16 baseline; the activation quantization step; an `f64` cumulative sum |
| E18 | Large-table gather | rows from a 5 GiB `[262144][L·256]` table and from the tied embedding at B = 1…64 |
| E19 | MoE expert access | §8.3's three forms at decode B = 1, 16, 64 and prefill T = 1024, 2048 with 128 experts, top-8 |
| E20 | Device handoff between objects | a result handle of one executable as the argument of another loaded executable, same client; lifetime under donation |
| E21 | Speech kernels at bf16 | conv1d, conv-transpose1d (stride = kernel / 2), depthwise conv, LSTM cell and short-window attention at codec shapes with bf16 operands: throughput, and error against f32 through a full codec |
