# 22 — KV Cache

> **Scope:** How Plow stores, addresses, writes, reads, sizes, shares and reuses
> attention KV. This chapter is the single source of truth for KV; where other
> chapters describe a paged/page-table KV design, read this one instead — see
> [§13](#13-what-this-chapter-replaces).
>
> Everything below is what the emitter (`crates/devgen`) writes into a packet and
> what the runtime (`crates/plowrt`) and device interpreters (`runtime/`) do with
> it on this branch. Numbers are measured on Gemma-4-12B BF16, H100, TP1.

---

## The five decisions

| Decision | What Plow does | Why |
|---|---|---|
| **Layout** | Head-major, batch-major: `[slot][kv_head][ring_row][head_dim]` | The *reader* decides. Decode walks one head at a time, so a head's rows must be contiguous |
| **Addressing** | A power-of-two **ring** per layer, indexed `row & kv_mask` | A windowed layer never needs more than `window + chunk` live rows |
| **Write** | The per-head norm+RoPE op stores straight into the cache | The cache write is not a copy, it *is* the norm's store |
| **Allocation** | Global layers on CUDA VMM, sliding layers on flat device memory | A slot's full-layer tracks grow by the row; a wrapping ring has no stable block identity |
| **Reuse** | Radix-matched boundaries whose rows live in a content-addressed block store, gathered into the slot | Sharing by copy keeps the kernel's flat addressing and the slot's memory private; the store holds a prefix once |

---

## 1. Layout: head-major, batch-major, ring-addressed

One KV tensor per layer per side (K and V). Its element index is

```
elem = ((slot * n_kv_head + kv_head) * kv_stride + (row & kv_mask)) * head_dim + d
```

`kv_stride` is the **allocated** ring depth, not the current length, so it has to
travel with the instruction rather than be inferred
(`runtime/common/dev_isa.h:1488`): `HEADNORM_ROPE j0 = out_stride`,
`FLASH_PREFILL j0 = kv_stride`, `FLASH_DECODE i3 = kv_stride`.

```mermaid
flowchart TD
    subgraph Layer L K cache one slot
        subgraph kv_head 0
            H0R0[row 0]
            H0R1[row 1]
            H0RN[row ring-1]
        end
        subgraph kv_head 1
            H1R0[row 0]
            H1R1[row 1]
            H1RN[row ring-1]
        end
    end
    H0R0 --- H0R1 --- H0RN
    H1R0 --- H1R1 --- H1RN
    DEC[flash decode walks ONE head] --> H0R0
    DEC -.reads sequentially.-> H0RN
```

The rationale is worth quoting in full, because it is the one place the layout
choice is argued from the reader rather than the writer
(`runtime/common/dev_isa.h:1474-1486`):

> THE KV CACHE IS HEAD-MAJOR: `[kv_head][ctx][head_dim]`, NOT
> `[ctx][kv_head][head_dim]`.
>
> Token-major looks like the natural choice — appending a token is one
> contiguous write across every head — and it is what this ran with for a long
> time. But it is the READER that decides. `flash_decode` walks ONE head at a
> time, so under token-major its consecutive KV rows sit `n_kv_head * head_dim`
> apart: at Gemma-31B that is 16 x 256 halves = 8 KB of stride around 512 bytes
> of payload. A workgroup's 512 threads then span 512 KB of address space to
> read 256 KB of data, and every row lands in a different DRAM page.
>
> Head-major makes one head's rows CONTIGUOUS, so those same 512 threads read
> 256 KB of dead-sequential memory. And the writer pays nothing for it:
> `headnorm_rope` already runs one wave per `(token, head)`, so each wave still
> writes its own contiguous 512 bytes — just at a different address.

**The batch axis is outermost** and each sequence owns a private ring
(`crates/devgen/src/lib.rs:2393`): the per-slot stride is `kv_head * ring * hd`,
and at one slot the tensor is byte-identical to the single-sequence cache.

**Measured:** the old "a byte-repack (token-major, or vLLM-style paging) is a
measured null here" note (`crates/devgen/src/lib.rs`) predates the repository
and has no surviving evidence (doc 27 §4.6). The evidence that does exist: the
P0 paging gate of 2026-10-28 (a page table read inside the persistent decode
body, identity table, digests equal) made every serving rung 2–3.7 % slower and
its code was reverted (doc 27 §6.5). The flat layout stays; re-opening it needs a
new measurement.

---

## 2. The ring, and the chunk that sizes it

A windowed layer only ever reads the last `window` positions, so storing `ctx`
rows for it is waste. Plow stores a **ring** instead and masks the index. The
device header carries the invariant (`runtime/common/dev_isa.h:1856`):

> A prefill CHUNK of C tokens has queries at `[c0, c0+C)`, which between them
> need KV rows `[c0-1023, c0+C-1]` — a span of `W + C - 1`. And the chunk writes
> all C of its rows before flash reads any of them, so a row must not be
> clobbered before it is used: `RING >= window + max_chunk - 1`.

Two consequences that drive every memory decision in this chapter:

1. **The ring is sized by the chunk, not by the context.** A sliding layer's
   footprint is fixed once you choose the prefill chunk; growing `max_ctx`
   costs it nothing.
2. **A ring is only possible at all because prefill is chunked**
   (`dev_isa.h:1871`). Unchunked prefill would need the whole prompt live.

The emitter's formulas (`crates/devgen/src/lib.rs`):

| Function | Definition | Line |
|---|---|---|
| `kv_ring_rows(window, chunk)` | `(window + chunk - 1).next_power_of_two()` | 3094 |
| `kv_ring(full=true, ...)` | `(ctx, 0xFFFF_FFFF)` — no masking on global layers | 3139 |
| `kv_ring(full=false, ...)` | `r = min(ctx, kv_ring_rows(...))`, mask `r - 1` | 3139 |
| `default_chunk(window)` | `window.next_power_of_two()` clamped to `[128, 8192]` | 3041 |
| `request_chunk(window)` | `PLOW_MAX_REQUEST_CHUNK` else `max_chunk(window)` | 3072 |
| `appended_rungs(window, ctx)` | `PLOW_PF_LADDER_APPEND` rungs the ring already holds | 3104 |

The ring must be a power of two because the index is an AND, and the emitter
asserts it: a non-power-of-two ring "aliases rows to WRONG (in-bounds) rows —
silent corruption", and a ring below `window + chunk - 1` means "a chunk's rows
would wrap onto their own history — a silent wrong answer, not a crash".

```mermaid
flowchart LR
    subgraph Sliding ring 8192 rows
        W[window 1024 rows still readable]
        C[chunk 4096 rows being written now]
        F[free 3071 rows of slack]
    end
    W --> C --> F
    NOTE[ring must cover window plus chunk minus 1]
```

Note that `kv_ring` is fed **`request_chunk`**, not the aggregate `max_chunk`:
the invariant is about the rows *one sequence* writes before its flash reads,
not the total rows in a packed launch. Since each slot owns its own ring, a
packed launch of several shorter requests does not widen it. See
[§6](#6-what-it-costs) for the lever this opens, and
[13 — Prefill Chunking](13-prefill-chunking.md) for the bucket ladder that the
same chunk decision sets.

Scale of the win, from the header's own worked example: on Gemma-4-31B, 50 of 60
layers are windowed, and at 128k context a full-depth cache would be 110 GiB "of
which 99 GiB is never read". Ringing the sliding layers takes their share from
about 100 GiB to 6.7 GiB.

---

## 3. The write is the norm's store

There is **no KV append op**. `HeadNormRope` (and its fp8 twin) writes the cache
as the store half of the per-head norm, at exactly the layout `FlashDecode`
reads (`crates/devgen/src/lib.rs:2374`). K and V are separate emissions of the
same op: the V site is weightless and skips RoPE.

The op carries the geometry it needs: `j0` = ring depth, `j1` = ring mask, `t5`
= positions, `t6` = fp8 scale tensor when present. Whether it writes the cache
at all is decided by `out_stride`: zero means the token-major `[ntok][nhead][hd]`
layout, which is the **query** norm, not a cache.

Four write addressings share one body (`runtime/nvidia/op_norm.cuh:796-812`):

| Mode | Row address | When |
|---|---|---|
| Packed prefill | `pfslot[t]` selects the slot, `pos[t]` the row | Cross-request packed chunks; `pfslot[t] < 0` rows are skipped padding |
| Per-batch ring | token `t` *is* sequence `t`, row `pos[t]` | Batched decode; no host patching |
| Mixed step | slot and position from `plow_mixed_row` | Prefill and decode rows in one launch |
| Legacy single ring | `(out_row0 + t)`, `out_row0` patched per step | The original B=1 path |

Every one of them masks with `kv_mask`, so a sliding layer wraps and a global
layer does not.

### The one place head-major is not free

[§1](#1-layout-head-major-batch-major-ring-addressed) argues that head-major
costs the writer nothing, and for the norm's store that holds: a wave writes its
own contiguous row either way. It stops holding the moment something wants to
move a **row range** rather than a row, which is exactly what CPU-prefill
handoff does (`crates/plowrt/src/exec/kv_handoff.rs`):

> MLA declares `kv.{l}.ckv` as `dbatch × ctx × dk` — `[slot][seq][width]`. Rows
> `[0, n)` are one run of `n × row_bytes`. Dense GQA declares `kv.{l}.k` as
> `dbatch × kv_heads × ring × head_dim` — `[slot][head][seq][dim]`. The same
> rows are `kv_heads` runs strided by the ring, and a single-run copy would
> write head 0's rows over the front of head 0 and nothing else correctly.

So a transfer that is one memcpy under a sequence-major cache becomes a
`kv_heads`-way scatter under this one. The module discriminates the two by
`HeadNormRope`'s ring stride, which dense GQA sets and MLA's k-rope leaves at
zero, and refuses by name rather than guessing. `check_transferable` and
`plan_with_layout` now plan that scatter, so head-major caches can hand off;
`check_seq_major` remains the stricter test for paths that still require one
run.

---

---

## 4. The read

Prefill and decode read the same bytes through `kv_stride` and `kv_mask`. Decode
resolves a head base once and then walks `kbase + (kv & kv_mask) * D`
(`runtime/nvidia/op_attention.cuh:784`); prefill stages tiles by
`row = kv & kv_mask` (`op_attention.cuh:1648`). The window arrives as an operand
(`FLASH_DECODE i4`, `FLASH_PREFILL i5`), so one kernel serves global and sliding
layers, and the attention **role objects** are selected on that signature: the
sliding role matches `n_head 16, n_kv_head 8, window 1024, hd 256`, while the
global px4 role additionally requires `window == 0` and `kv_mask == u32::MAX`
(`crates/devgen/src/attention_prefill_role.rs:398-430`).

---

## 5. FP8 KV

`PLOW_FP8_KV` stores the cache as e4m3 with a per-row f32 scale. A "row" is one
`(token, kv_head)` vector; its amax picks the scale as `amax / 448`, and the
scale array is `f32[kv_head][ctx]` **in the same head-major ring**, so the
reader indexes it with the row it already computed
(`runtime/nvidia/op_norm.cuh:946-956`). Both K and V are quantized; Q is not,
because Q is never cached.

Readers differ by phase: decode accumulates the dot product on raw values and
applies the row scale once at the end (`op_attention.cuh:895`), while prefill
dequantizes at the shared-memory staging step so the tensor-core path below it
sees bf16 unchanged (`op_attention.cuh:1650`).

> **Accuracy of the "half the bytes" claim.** The comments say half. Netting the
> scale it is a little less: at `hd 256` a row is 256 bytes plus a 4-byte scale
> against 512 bytes, so about 49%. At `hd 512` it is closer to 49.6%. The
> difference never matters for a sizing decision, but the doc should not repeat
> a round number the code does not quite deliver.

---

## 6. What it costs

Per slot, summed over layers:

```
per_slot_bytes = Σ_layers  kv_heads(L) × ring_rows(L) × head_dim(L) × elem_bytes × 2
```

Gemma-4-12B is 48 layers: **8 global** (1 KV head, `hd` 512, ring = ctx) and
**40 sliding** (8 KV heads, `hd` 256, window 1024, ring = `next_pow2(1024 +
chunk - 1)`). One KV head serves all 16 query heads on the global layers
(`crates/devgen/src/lib.rs:4527`).

Three shipped packets, predicted against what the runtime actually uploaded:

| Packet | ctx | chunk | slots | sliding ring | global / sliding per slot | per slot | predicted | uploaded |
|---|---|---|---|---|---|---|---|---|
| default | 8192 | 4096 | 16 | 8192 | 128 MiB / 2560 MiB | 2.625 GiB | 42.0 GiB | **42.00** |
| long context | 16384 | 4096 | 16 | 8192 | 256 MiB / 2560 MiB | 2.75 GiB | 44.0 GiB | **44.00** |
| 32 slot | 8192 | 2048 | 32 | 4096 | 128 MiB / 1280 MiB | 1.375 GiB | 44.0 GiB | **44.00** |

Read the table across, not down. **Doubling the context costs 2 GiB**, because
only the 8 global layers scale with context. **Halving the chunk saves 20 GiB**
at the same slot count, because the 40 sliding layers — 95% of the footprint —
are sized by the chunk. The sliding layers dominate not because their window is
large but because their ring is eight times their window.

This makes the prefill chunk a three-way decision, and the three pull in
different directions:

1. it is the top of the prefill bucket ladder, so larger is better for prefill
   throughput;
2. it multiplies the sliding KV, so smaller is better for concurrency;
3. the qualified attention **role objects** require the 4096 and 8192 row rungs,
   so dropping it disables them.

That third constraint is why the 32-slot packet above runs with both attention
roles off — and it is avoidable. `kv_ring` is sized by `request_chunk`, and
`PLOW_MAX_REQUEST_CHUNK` lowers that independently of `PLOW_MAX_CHUNK`, while
the packed planner enforces the same cap per request
(`plan_with_limit`, `crates/plow-asset/src/packed_prefill.rs:461-486`). The two
knobs therefore separate the ladder from the ring.

Because the ring rounds `window + request_chunk - 1` **up** to a power of two,
it usually has slack, and `request_chunk` need not be a power of two — only a
prefill rung. Window 1024 at request chunk **4224** rings `next_pow2(5247) =
8192`, exactly what a 4096 chunk costs: 128 extra rows per launch for free.
`appended_rungs` admits such a rung above `PLOW_MAX_CHUNK` on the same
already-holds-it test.

**The cap is applied before the bucket is picked, not after.** The serve layer
bounds each candidate's slice at `pf_chunk_rows().min(e.pf_request_max_rows())`
and the serialized path does the same in `prefill_chunk`
(`crates/plowrt/src/exec/gpu.rs`); `pick_prefill_bucket` then only has to cover
that capped slice. So the cap decides where a prompt splits and the rung merely
covers the piece — on the 12B ladder packet at `PLOW_MAX_REQUEST_CHUNK=4224` an
8192-token prompt splits `[4224, 3968]`, the 3968-row tail landing on the 4096
rung with 128 padded rows.

**Verified at emit.** A packet emitted with `PLOW_MAX_CHUNK=4096` and
`PLOW_MAX_REQUEST_CHUNK=1024` declares, in its own `HeadNormRope` operands:

| Layer | `j0` ring | `j1` mask | vs chunk 4096 |
|---|---|---|---|
| global `hd` 512 | 8192 | `0xFFFFFFFF` | unchanged, it is `ctx` |
| sliding `hd` 256 | **2048** | **2047** | 8192 → 2048 |

with `prefill_buckets` still `[128, 512, 1024, 2048, 4096]`, so the M4096 rungs
the attention roles require survive, and `max_request_rows = 1024` recorded for
masked padding. Per slot that is 640 MiB sliding plus 128 MiB global = **0.75
GiB**, so 32 slots need **24 GiB** of KV rather than the 84 GiB a chunk-4096
ring would demand — with both roles eligible, which the shipped 32-slot packet
had to give up.

What this does not yet show is the serving cost: a 1024-row request cap makes
long prompts arrive as more, smaller packed chunks. Emit-verified, not yet
benchmarked.

**Staged sliding prefill (`PLOW_STAGE_ROWS`) removes that cost.** With a request
chunk above the window-derived default chunk, the emitter keeps the ring at
`next_pow2(window + stage - 1)` (window 1024: stage 1024, ring 2048) and, in every
bucket wider than a stage, emits each sliding layer's K/V write and attention once
per stage: `W_0 R_0 W_1 R_1 ...`, each attention in its own segment and each write
gated on the previous stage's attention. The projections, norms and MLP still run
the whole launch. Stage `k` binds its own slot mask (`stage_slots`, rows outside
the stage are `-1`) and span table (`plan_stage`, the request's rows
`[k*S, (k+1)*S)` with `kvlen` at the stage end), so each write wraps at most one
stage onto history no later query reads; the ring's contents after the launch
equal those of sequential stage-sized launches, which is what decode, riders and
prefix publishes read. The runtime binds stages by position
(`packed_prefill::stage_map`; `Manifest::validate` proves the interleaving and
segment order) and uploads every stage's tables with the launch's. Full-attention
layers are unstaged. Riders write in stage 0 and attend after its attention;
unpacked prefill is held to one stage. A prefix boundary is still publishable only
within `ring - window` rows of a slice's end, so a slice is cut to keep a shared
prefix end inside that slack (`pf_publish_cap`). `PLOW_STAGE_ROWS=0` restores a
ring sized for the whole request chunk.

---

## 7. Slots, and who owns the memory

A **slot** is one of the `B` sequence lanes the compiled decode batch provides
(`crates/plowrt/src/exec/gpu.rs`). Admission happens in the serve mux,
which places a job in the first idle slot inside the current decode rung and
charges a KV row budget across all live slots; when the budget is full "the job
stays queued, says nothing, costs no slot. This is the whole backpressure
mechanism" (`crates/plowrt/src/serve/mux.rs`).

Recycling a slot does **not** clear its cache. `in.kvlen` bounds what attention
reads, so rewinding `pos[b]` to zero makes the old rows unreachable.

The allocator is split by layer type:

- **Global layers are CUDA VMM-backed.** One contiguous virtual reservation per
  `(layer, K|V)` spans the whole batch-major tensor, so the tensor table keeps
  one base and the flash addressing is untouched (`memory/vmm.rs`).
  Physical blocks — `PLOW_VMM_BLOCK_MIB`, default 2 MiB — are mapped under a
  slot's frontier as it grows (`ensure_rows`), with a `vmm-premap` thread
  mapping the next block column once decode is within an eighth of a block of
  it and `ensure_rows` acting as the correctness backstop. Every block under a
  slot's window is **private to that slot**: nothing is multi-mapped, so a slot
  may overwrite any of its rows at any time, and recycling a slot hands its
  blocks to the next occupant unchanged.
- **Sliding layers stay on flat device allocations** (`vmm.rs`: "full
  layers VMM-backed, sliding on cudaMalloc"), because a wrapping ring has no
  stable block identity to map.

```mermaid
flowchart TD
    subgraph Virtual address space per global layer
        S0[slot 0 window]
        S1[slot 1 window]
    end
    subgraph Physical blocks, one owner each
        B2[slot 0 blocks]
        B3[slot 1 blocks]
    end
    subgraph KV block store slabs
        P[prefix blocks]
        W[window blocks]
        T[state blobs]
    end
    S0 --> B2
    S1 --> B3
    P -. gather on attach .-> S0
    P -. gather on attach .-> S1
```

Two pools smooth the driver cost. The **block pool**
(`PLOW_KV_POOL_MIB`, default 512) parks zero-reference handles instead of
releasing them and pre-creates about two window columns so even the first
request after load skips the commit. **Deferred reclaim**
(`PLOW_VMM_DEFERRED_RECLAIM`, default on) keeps block column 0 mapped when it is
private and hands the rest to a background thread, because "nothing about that
work has to happen before the next occupant starts EXCEPT block column 0:
prefill writes row 0 at once, and an idle decode row parks at `pos = 0`".
Waiting for an in-flight copy-out uses a condvar rather than sleep polling.

---

## 8. Prefix cache

The cache answers one question: can a new prompt start from another sequence's
already-computed KV? The answer has two halves — an index that says *which*
rows, and a store that *holds* them — and neither touches the slot memory of
[§7](#7-slots-and-who-owns-the-memory). The store itself is
[26 — KV block store](26-kv-block-store.md); this section is the view from the
cache.

**Matching.** Token ids are hashed per 32-row block with a chained block hash and
matched in a radix tree; every hash match is then verified against the node's
stored tokens, so a collision ends the match rather than serving the wrong KV
(`crates/plowrt/src/memory/prefix.rs`). The tree indexes **boundaries**: a
published row count `p` of one sequence, quantised to 32 rows, with a kind
(`PROMPT_END`, `SHARED_END`, `CHECKPOINT`).

**Every cached row lives in the block store.** A boundary's rows are split into
row classes, each `[tensor][row][hd]` in 32-row blocks on a per-class slab
(`exec/gpu/kv_blocks.rs`, `memory/kv_store.rs`):

| class | rows kept | holds |
|---|---|---|
| `Prefix` | every row `[0, p)` | the full-attention layers' K and V, with their fp8 scales |
| `Window(w)` | the last `w` rows before `p` | the sliding rings' K and V, with the ring scales |
| `State` | one blob captured at row `p` | recurrent state (GDN), when the packet exposes a capture op |

Blocks are content-addressed by the chained token hash, immutable once their
copy's event has fired, and shared: two boundaries of one conversation, or two
conversations on one system prompt, reference the same `Prefix` blocks, so a
turn publishes only the rows the store does not already hold.

**Publish.** At a boundary the engine checks the rings still hold it
(`rows - p <= ring - window`, otherwise the window has wrapped past and the
boundary is refused, never copied late), then scatters the missing blocks of
each class with one launch per class on the engine stream and commits the
boundary only once every copy is submitted. A same-session boundary replaces the
previous one (retire-on-publish). For a recurrent model the state is captured at
the chunk end that coincides with `p` — the packed prefill paths cut a chunk at
the boundary for it — and a packet without a capture op gets no attach at all.

**Attach.** For a prompt, pick the deepest boundary `p ≤ match` whose blocks
are all ready; `ensure_rows(p)` maps the slot's own blocks; then one gather per
class copies the rows into the slot: `Prefix` rows into the full-layer tracks,
`Window` rows into ring positions `r & mask`, the `State` blob into the slot's
state buffers. Blocks that were spilled to the host tier come in as H2D copies
on the same stream. The slot's first launch waits on the gather's event, and
the last prompt token is always recomputed.

```mermaid
sequenceDiagram
    participant A as Sequence A
    participant S as Block store
    participant B as Sequence B
    A->>S: publish at boundary p_a
    Note over S: new 32-row blocks scattered, shared ones referenced
    B->>S: lookup prompt, verify tokens
    S-->>B: gather Prefix, Window, State into B's private slot
    Note over B: recompute at least the last token
```

**Why copy rather than map.** The VMM granule is 2 MiB — thousands of rows of
one head — while a boundary is 32-row aligned, so mapping could only ever share
whole granules and everything below them (the partial block, the rings, the
scales) had to be copied anyway. Mapping also made a shared block writable by
every sharer, which forced a strict-publish check on every scale write. With
the store, the sharing unit is the 32-row block, slot memory is private, and a
cached prefix exists once in the store plus once per live slot that uses it.
The price is the gather: about 0.3 ms D2D for a 5.7K-token prefix on 26B FP8,
a few milliseconds from the host tier.

**Publishing is gated.** Every prefill completion and slot recycle used to
publish regardless of whether anything could ever reuse it.
`PLOW_VMM_PUBLISH_SHARED` (default on) records each sequence's leading 32 tokens
and publishes a shared end only once that lead has been seen on another
sequence; a sequence's own prompt end is always published, at the cold end of
the LRU until something attaches to it, so the first conversation with a new
system prompt does not miss its whole turn 2.

**Enablement is an allowlist, not a probe.** With `PLOW_VMM_PREFIX` unset the
runtime enables prefix reuse only on the geometry it was qualified on (Hopper,
no TP, the Gemma-4 hybrid KV shape; `exec/gpu/prefix.rs`
`select_vmm_prefix_layout`). `PLOW_PREFIX_CACHE=0` is the master switch and
disables every side effect; with the cache on, the store is unconditional.

**Eviction and the two tiers.** The device slabs run under a free-memory floor
(`PLOW_VMM_CACHE_MIN_FREE_MIB`, default 4% of the device) and, only when one is
named, a static soft cap (`PLOW_VMM_CACHE_MIB`, or
`PLOW_VMM_CACHE_MEMORY_UTILIZATION` as a fraction; default none, the cache grows
into free memory as vLLM's does): under pressure the store releases
whole slab chunks back to the slot pool, compacting live blocks first on a
dedicated DtoD stream so compaction never blocks spills or restores. Victims
are taken in order: blocks no boundary needs any more; boundaries demoted by a
session end, abort, disconnect or TTL (`PLOW_PREFIX_SESSION_TTL_S`); then the
least-recently used live boundary. When the host tier is armed, TTL expiry
demotes the boundary to the cold LRU band rather than deleting it immediately,
keeping idle sessions attachable while host RAM has headroom. A session
boundary inside its TTL and a shared end that has served two attaches are
**shielded**: victims only once nothing else is left. A victim block spills to
the pinned host tier when one is armed — on by default, sized by what the host
can spare: `MemAvailable` minus a reserve of `max(MemTotal / 8, 16 GiB)`,
capped at `MemTotal / 4` (`memory/vmm.rs` `host_tier_default`;
`PLOW_HOST_KVCACHE_SIZE` overrides the size, `0` turns it off;
`PLOW_KV_HOST_PREPIN=1` pre-pins the arena at startup so runtime host growth
costs zero driver time). Spills submit coalesced ~32 MiB fenced D2H sub-batches
and restores submit coalesced single-fence H2D batches without holding the store
lock; concurrent attaches on an in-flight spill cancel its eviction in place
with zero H2D traffic. Typed `SpillOutcome` (`Spilled`, `HostFull`, `Busy`)
ensures only genuine host-tier exhaustion triggers `host_lru` eviction (busy
shared blocks stay on device while unheld blocks spill), and slab chunks
rebalance across classes (4-slot chunks up to 64 MiB for large blocks, with
cross-class host and empty-device chunk reclamation) when workload shapes shift.
A session's prompt-end boundary stops 8 rows short of the prompt end: the next
turn re-renders the last prompt rows (Gemma 4 drops the generation prompt's
empty thought channel, 4 tokens), so a boundary inside them never attached.
`memory/vmm_sim_tests.rs` replays agentic traces against the real pool on a
byte-accounting driver.

---

## 9. Plow and PagedAttention, one level apart

Both systems face the same contradiction: KV must look **contiguous to the
attention kernel**, but sequences arrive and leave at unpredictable lengths, so
one contiguous allocation per sequence either reserves for the worst case or
fragments the heap. The two resolve it at different layers of the machine.

**vLLM resolves it in software, inside the kernel.** KV lives in fixed-size
blocks — 16 tokens is the common default. Each sequence owns a block table
mapping logical block index to physical block, the attention kernel takes that
table as an argument and gathers block by block, and sharing a prefix means
pointing two block tables at one physical block and copying on write.

**Plow resolves it in hardware, underneath the kernel.** Each slot gets one
contiguous *virtual* range per layer and side; physical blocks are mapped into
it as the sequence grows. The kernel is handed a flat base and a stride and
never learns the memory is discontiguous — the MMU translates. Sharing is a
separate mechanism: cached rows live in the block store and are gathered into
the slot's private range on attach.

| | vLLM PagedAttention | Plow |
|---|---|---|
| Indirection lives in | the kernel, a block-table lookup per block | the MMU, ordinary page tables |
| The kernel sees | a gather over block pointers | flat base plus stride, `row & kv_mask` |
| Growth granularity | about 16 tokens | the VMM granule: 2 MiB, i.e. 4096 rows of one head at `hd` 256 bf16 |
| Sharing unit | a block, copy-on-write | a 32-row store block, gathered into the slot |
| Windowed layers | still blocks, still `ctx`-many | not paged at all; a ring of `window + chunk` rows |
| Growth cost | a free-list pop | a driver map call, hidden by pool and premap |
| Fragmentation | none by construction | none inside a reservation; fixed block size per class in the store |

**What Plow's side buys.** The kernel reads dead-sequential memory with no block
table in registers and no per-block branch — that is what makes a 512-thread
workgroup read 256 KB of contiguous KV ([§1](#1-layout-head-major-batch-major-ring-addressed)).
And the windowed layers get something a block table cannot express: because the
ring is *addressed* modulo its size, 40 of 48 layers never allocate beyond
`window + chunk` rows however long the context grows. That is the 20 GiB in
[§6](#6-what-it-costs).

**What it costs.** A hit is a copy, not a pointer swap: one gather per class
into the slot, and a cached prefix occupies HBM once in the store and once per
live slot that attached it. That is the price of keeping the kernel flat and the
slot private, and [§8](#8-prefix-cache) is what it buys. Driver calls on the
admission path are the second cost, paid down by the block pool, the premap
thread and deferred reclaim.

One measured note, offered as a result rather than an argument: Plow has tried
the other side. A page table inside the persistent decode body (32-row pages,
head-major inside the page) cost 2–3.7 % per decode step with an identity table
(doc 27 §6.5, 2026-10-28; reverted) — the extra address arithmetic and register
pressure in a 255-register body, not the table load. That is a finding about
these kernels, not a general claim about PagedAttention, which solves a harder
allocation problem than Plow's fixed slot count poses.

---

## 10. Packed prefill and prefix reuse

A packed launch writes several slots' KV rows in one kernel, so **every row must
be mapped before the launch**. The unified token-batch route (always on; the
`PLOW_PF_BATCH` opt-in that once stood beside it was removed on 2026-10-03,
`29963a917`) plans that admission from the packed metadata, reserving the
admitted slot's rows plus row zero of every other slot
(`admit_packed_slot`, `gpu.rs`). The admitted rows are the true bound of what the
sequence's launches can write (`admission_rows`): `max(prompt + max_tokens + quantum, prompt +
pad bucket)`, capped at `max_ctx`, where the quantum is one decode step group (a multistep
launch or the lookahead step runs past the last kept token) and the pad-bucket term applies only
on packets whose padding is unmasked. It replaced a flat
`max(block_rows, widest bucket)` margin (4224 rows on the 12B ladder packets), which held
two to three idle blocks per sequence away from the prefix cache.

The decision is (`gpu.rs`, "VMM prefix cache selection"):

```rust
let prefix_requested = config.nv_prefix_requested(prefix_layout.is_some());
let unified_packed   = !config.fusion
                    && prefix_layout.is_some() && packed_prefill_metadata.is_some();
let packed_prefix    = prefix_requested && unified_packed;
```

If prefix reuse is on without that route (fusion on, or no packed metadata),
packed prefill is dropped, not silently degraded, and the log says so. With the
shipped defaults — fusion off — packed prefill and prefix reuse coexist.

Padding interacts here too. A packed bucket's pad rows are charged to one
request's KV positions unless masked padding is compiled in
(`PLOW_MAX_REQUEST_CHUNK`), which marks pad rows with slot `-1` so the write
skips them. Without it, a long prompt near `max_ctx` is *rejected*: no request
can absorb a multi-thousand-row pad.

---

## 11. Tensor parallelism and context parallelism

Under TP the cache shards on the **kv-head axis** and replicates when it cannot
split: `kvh_local = kvh / tp` when `tp <= kvh`, else 1, with `tp / kvh` ranks
sharing a head (`crates/devgen/src/lib.rs:2385`). Ring depth is never split by
TP, only the head count, so on Gemma-4 global layers — one KV head — every rank
holds a full copy. The comment calls this "the design's chosen tradeoff": 2x on
a minority of layers.

Decode context parallelism is **declared but not implemented**: `dcp_layout`
panics for `d > 1`, and the cross-rank merge op is a reserved stub
(`docs/arch/21-decode-context-parallelism.md:157`). It is scoped to the MLA
latent cache, not to this dense head-major cache.

---

## 12. Knobs

| Knob | Default | Effect |
|---|---|---|
| `PLOW_MAX_CHUNK` | `next_pow2(window)` | Prefill chunk; sets the sliding ring and the bucket ladder top |
| `PLOW_MAX_REQUEST_CHUNK` | = `PLOW_MAX_CHUNK` | Per-request cap; enables masked padding and shrinks the ring independently |
| `PLOW_STAGE_ROWS` | window-derived chunk when the request chunk exceeds it | Rows per sliding-layer stage of a packed launch; the ring holds `window + stage - 1`. `0` = unstaged |
| `PLOW_FP8_KV` | off | e4m3 cache with per-row scales |
| `PLOW_PREFIX_CACHE` | on | Master switch for all prefix reuse |
| `PLOW_VMM_PREFIX` | unset = auto | Force VMM prefix reuse on or off, bypassing the allowlist |
| `PLOW_VMM_PUBLISH_SHARED` | on | Publish only leads seen on a second sequence |
| `PLOW_VMM_BLOCK_MIB` | 2 | Physical block size of a slot's full-layer tracks |
| `PLOW_KV_POOL_MIB` | 512 | Block pool cap; 0 disables |
| `PLOW_VMM_DEFERRED_RECLAIM` | on | Background unmapping, keeping column 0 mapped |
| `PLOW_VMM_STALE_RESERVE` | on | CUDA: the reclaimer keeps a retired window's private blocks mapped for the slot's next occupant, within the `PLOW_KV_POOL_MIB` cap; a failed create unmaps one before an OOM |
| `PLOW_VMM_CACHE_MEMORY_UTILIZATION` | 0 (no static cap) | Optional prefix cache soft cap as a fraction of device memory; by default the cache grows into free memory down to the pressure floor |
| `PLOW_VMM_CACHE_MIB` | unset | Explicit soft cap in MiB; overrides the fraction above. `0` = OOM-driven eviction only |
| `PLOW_VMM_CACHE_MIN_FREE_MIB` | unset = 4% of device | Keep cached prefixes until free device memory would drop below this; `0` rolls back to the byte budget as the only trim trigger |
| `PLOW_HOST_KVCACHE_SIZE` | unset = `min(MemAvailable − max(MemTotal/8, 16 GiB), MemTotal/4)` | Pinned host tier of the block store; `0` = device only |
| `PLOW_KV_HOST_PREPIN` | on | Pre-pin the host KV arena at startup (zero runtime host-grow stalls; `0` = grow on demand) |
| `PLOW_PREFIX_SESSION_TTL_S` | 150 | Idle time after which a session's boundary is demoted |
| `PLOW_VMM_LIVE_RINGS` | off | Grow packet KV with the live frontier; disables prefix auto-selection |

Production and every recipe keep the prefix cache on; a matched comparison
keeps prefix caching on in the reference engine too and draws unique prompts
per cell, or random prompts sharing a short lead silently become cache hits on
one side only.

---

## 13. What this chapter replaces

[06 — Runtime](06-runtime.md) described KV as page-table indirection over a
`BlockAllocator` and a per-sequence `PageTable`, in the style of PagedAttention.
That code exists at `crates/plowrt/src/memory/kv.rs` but is **retained and
unused** (`memory/streamer.rs:212`); no shipping GPU packet reaches it, and a
paged repack of this cache is a measured null. The live design is the head-major
ring in this chapter.

Two further things that do not exist, despite appearing in older notes: there is
no separate KV append or copy op, and no KV-keep size knob.

Retired: the CUDA boundary-snapshot path (contiguous snapshot copies plus
whole-block VMM multi-mapping, its `PLOW_KV_STORE` switch and snapshot pool
knobs) was removed on 2026-10-23 (`063c35bd5`, merged with PR #108,
`a9efb9a04`); the block store of §8 and doc 26 is the only boundary storage on
CUDA. AMD keeps its `SharedPrefix` snapshot path (doc 26 B2).
