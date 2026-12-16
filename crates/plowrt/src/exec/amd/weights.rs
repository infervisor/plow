use super::*;

/// Rows-equivalent cost charged per launch in the chunk DP. Tuned in the
/// reference; `PLOW_LAUNCH_ROWS` overrides. It is what stops the DP from
/// choosing a hundred tiny chunks that each pay a full dispatch.
///
/// **416 is about 4x low and is deliberately left alone.** Measured over five
/// plan pairs on GLM-5.2 gfx942, a launch is ~231 ms and a padded row costs
/// 0.078-0.202 ms with no trend in context, so the honest price is ~1650 rows;
/// `PLOW_LAUNCH_ROWS=1780` is -16% at 1025 tokens and -31% at 3073 and never
/// regressed at any of 14 lengths up to 71808. It is not landed because
/// [`crate::config::AmdConfig::ragged_chunk`] DOMINATES it at every one of those
/// lengths and its output-visible blast radius is a strict subset of ragged's —
/// the reprice is a partial ragged, not an alternative to it, and under ragged
/// this constant is never read (see the early return in [`plan_chunks_cfg`]).
/// Raise this only if ragged-M is ruled out for a reason other than speed.
/// `perf-data/plow-gfx942/glm52-chunk-policy.md`.
pub(crate) const LAUNCH_ROWS: u32 = 416;

/// Cover `n_prompt` tokens with chunks drawn from the compiled bucket ladder.
///
/// Not a fixed chunk size: buckets are a ladder and the DP mixes them, so a
/// 1500-token prompt can be 1024+512 rather than two 1024s with 548 padded rows
/// that cost full compute. Each launch is charged [`LAUNCH_ROWS`] rows so the
/// DP trades padding against dispatch count instead of minimising one alone.
///
/// Returned largest-first, which puts the ragged chunk LAST — the tail is where
/// padding lands, and a padded row writes KV nothing reads.
///
/// Under `PLOW_RAGGED_CHUNK` the trade the DP exists to make DISAPPEARS: the row
/// shrink in [`rebase_chunk_rows`] makes padded rows cost nothing, so the cover
/// is simply the fewest launches, `ceil(n / max_bucket)`. See the branch below.
pub fn plan_chunks(buckets: &[u32], n_prompt: u32) -> Result<Vec<u32>> {
    plan_chunks_capped(buckets, n_prompt, u32::MAX)
}

/// Plan from compiled prefill rungs no wider than `max_bucket`.
pub fn plan_chunks_capped(buckets: &[u32], n_prompt: u32, max_bucket: u32) -> Result<Vec<u32>> {
    let cfg = &crate::config::RuntimeConfig::get().amd;
    let eligible: Vec<u32> = buckets
        .iter()
        .copied()
        .filter(|&b| b > 0 && b <= max_bucket)
        .collect();
    plan_chunks_cfg(
        &eligible,
        n_prompt,
        cfg.launch_rows.unwrap_or(LAUNCH_ROWS),
        cfg.ragged_chunk,
    )
}

/// [`plan_chunks`] with its two policy inputs passed in rather than read from the
/// process-wide [`crate::config::RuntimeConfig`], which is a `OnceLock` and so
/// cannot be toggled by a unit test. Every cover rule is argued here; the public
/// wrapper only supplies the config.
pub fn plan_chunks_cfg(
    buckets: &[u32],
    n_prompt: u32,
    launch_rows: u32,
    ragged: bool,
) -> Result<Vec<u32>> {
    // THE CAP IS THE PACKET'S OWN LADDER, and there is deliberately no second
    // constant here to disagree with it. The widest compiled prefill bucket IS
    // `shapes.max_chunk` in the manifest (`devgen::manifest` defines it as
    // `max(prefill_buckets)`), and the same emit sizes the KV ring from it — so a
    // runtime `MAX_CHUNK` could only ever be a stale copy that silently discards
    // rungs the blob was built to use. It was 8192, and it is what made a packet
    // carrying a 16384 rung serve as if the rung were absent.
    //
    // The `RING >= window + chunk - 1` invariant that constant stood for is
    // enforced where the ring is SIZED, at emit (`devgen::kv_ring`), and it is
    // vacuous for the models that can exceed 8192 today: the MLA family is
    // full-causal (`window = 0`), so `kv_ring` returns `(ctx, MASK_NONE)` and the
    // chunk does not size the cache at all. The generic (windowed) path cannot
    // reach a wider bucket in the first place — its ladder derives from
    // `max_chunk()`, which `MAX_CHUNK_MAX` caps at 8192.
    let mut bkt: Vec<u32> = buckets.iter().copied().filter(|&b| b > 0).collect();
    bkt.sort_unstable();
    bkt.dedup();
    if bkt.is_empty() {
        return Err(RuntimeError::Device(
            "no prefill bucket at or under the max chunk — is this a decode-only blob?".into(),
        ));
    }
    if n_prompt == 0 {
        return Ok(Vec::new());
    }
    // RAGGED-M: the padding is free, so the ONLY thing worth minimising is the
    // launch count, and the minimum is `ceil(n / max_bucket)`. Take the widest
    // bucket while more than one launch is left, then cover the remainder with
    // the SMALLEST bucket that holds it — `rebase_chunk_rows` runs that chunk at
    // its real row count, so the choice of rung costs nothing and only has to be
    // big enough.
    //
    // This is why repricing `LAUNCH_ROWS` is NOT an alternative to the shrink but
    // a consequence of it. Under the padded regime the DP is right to refuse a
    // wider tail: covering 4097 with one 8192 chunk really does cost ~4095 rows
    // of dead compute, which is worse than the second launch. Only once the
    // padding is free does "fewest launches" become the cheapest cover.
    if ragged {
        let max_b = *bkt.last().expect("non-empty");
        let mut out = Vec::new();
        let mut rem = n_prompt;
        while rem > max_b {
            out.push(max_b);
            rem -= max_b;
        }
        if rem > 0 {
            out.push(*bkt.iter().find(|&&b| b >= rem).expect("rem <= max bucket"));
        }
        return Ok(out);
    }
    let quant = bkt[0];
    let rows = n_prompt.div_ceil(quant) as usize;

    // cost[r] = cheapest cover of r quanta; pick[r] = the bucket that achieved it.
    let mut cost = vec![u64::MAX; rows + 1];
    let mut pick = vec![0u32; rows + 1];
    cost[0] = 0;
    for r in 1..=rows {
        for &b in &bkt {
            let step = (b / quant).max(1) as usize;
            let prev = r.saturating_sub(step);
            if cost[prev] == u64::MAX {
                continue;
            }
            let c = cost[prev] + (b + launch_rows) as u64;
            if c < cost[r] {
                cost[r] = c;
                pick[r] = b;
            }
        }
    }
    if cost[rows] == u64::MAX {
        return Err(RuntimeError::Device(format!(
            "no chunk cover for {n_prompt} tokens from buckets {bkt:?}"
        )));
    }
    let mut out = Vec::new();
    let mut r = rows;
    while r > 0 {
        let b = pick[r];
        out.push(b);
        r = r.saturating_sub((b / quant).max(1) as usize);
    }
    // Reconstruction walks backwards, so this is already smallest-last after
    // the reverse — i.e. largest first, ragged chunk at the tail.
    out.sort_unstable_by(|a, b| b.cmp(a));
    Ok(out)
}

// The packet declares the expert POINTER TABLES per layer and NO checkpoint contains them: they
// are tables of DEVICE POINTERS the host computes after the named weights land.
//
// Two families, same reason. `expert_*` are the routed experts, packed by `bind_packed_experts`.
// `dense_*` are the first `first_k_dense_replace` layers' FFN, whose PREFILL runs on the grouped
// expert arms with degenerate 1-expert routing and therefore also reaches its weights only through
// a pointer table (`bind_dense_ffn_tables`).
//
// Missing one there is not a subtle bug: the named-weight loop fails the load with
// `MISSING WEIGHT`, because no checkpoint has a tensor by these names. The predicate is
// `packet::names::is_host_filled_table`, shared with the CUDA loader and the VRAM planner —
// the AMD loader was the only one of the five sites that had it.

/// Pack a MoE model's routed experts and fill its expert POINTER TABLES.
///
/// Fill the DENSE-FFN pointer tables a PREFILL packet declares for its first
/// `first_k_dense_replace` layers (3 on GLM-5.2, 1 on Kimi).
///
/// # Why a dense layer has a pointer table at all
///
/// Its prefill runs on the GROUPED EXPERT arms (ops 85/86) with degenerate
/// 1-expert routing — see `emit_glm_dense_block_prefill` in
/// `crates/devgen/src/mla.rs` and the header of `d_moe_align_pf`. Those ops
/// reach their weights only through `wtab[e*3 + j]`, so even a single "expert"
/// needs the indirection. The reason is a real ISA gap: there is no block-fp8
/// tiled GEMM opcode, and ops 85/86 already are one.
///
/// # Why this is trivial next to [`bind_packed_experts`]
///
/// Nothing is packed and nothing is sliced. Unlike the 256 routed experts, the
/// dense `gate_proj`/`up_proj`/`down_proj` and their `weight_scale_inv` grids
/// ARE declared tensors, so they are already uploaded, already TP-sharded on the
/// right axis by the ordinary named-weight path, and already at a stable device
/// address. All this owes the packet is the three addresses, in the same
/// `{gate, up, down}` order `expert_weight_table` uses.
///
/// A decode-only blob declares no such table and this is a no-op — which is what
/// keeps every existing GLM asset loading unchanged.
pub(super) fn bind_dense_ffn_tables(
    be: &HsaBackend,
    blob: &DevBlob,
    devp: &[DeviceMem],
    names: &[String],
) -> Result<usize> {
    const PROJ: [&str; 3] = ["gate_proj", "up_proj", "down_proj"];
    let mut filled = 0usize;
    for (i, td) in blob.tensors.iter().enumerate() {
        // `mlp.dense_weight_table` -> weights; `mlp.dense_scale_table` -> the
        // scale twins.
        //
        // TWO scale spellings, tried in this order, because the quantisations
        // that reach this table spell theirs differently and a packet carries
        // whichever its checkpoint had:
        //
        //   `.weight_scale_inv`  block-fp8, an f32 [N/128][K/128] grid (GLM-5.2)
        //   `.weight_scale`      MX microscaling, one E8M0 byte per 32 elements
        //
        // `_inv` is probed FIRST and a block-fp8 packet therefore resolves on the
        // first candidate, to exactly the name this loop used to build — that is
        // what makes the GLM path byte-identical rather than merely equivalent.
        // A packet with neither is still a hard error naming both.
        let (pfx, suffixes): (&str, &[&str]) = match td
            .name
            .strip_suffix("dense_weight_table")
            .map(|p| (p, &[".weight"][..]))
            .or_else(|| {
                td.name
                    .strip_suffix("dense_scale_table")
                    .map(|p| (p, &[".weight_scale_inv", ".weight_scale"][..]))
            }) {
            Some(v) => v,
            None => continue,
        };
        let mut addrs = [0u64; 3];
        for (j, proj) in PROJ.iter().enumerate() {
            let cands: Vec<String> = suffixes.iter().map(|s| format!("{pfx}{proj}{s}")).collect();
            let (want, k) = cands
                .iter()
                .find_map(|w| names.iter().position(|n| n == w).map(|k| (w, k)))
                .ok_or_else(|| {
                    RuntimeError::Device(format!(
                        "dense-FFN prefill table `{}` needs one of {cands:?}, none of which \
                         the packet declares. The table and the three projections are emitted \
                         together by declare_glm_rows; a packet with one and not the other is \
                         malformed.",
                        td.name
                    ))
                })?;
            // A zero base would be read by the kernel as the EP "not my expert"
            // sentinel and the tile would be silently skipped, so an unbound
            // weight must fail here rather than produce a layer that computes
            // nothing.
            if devp[k].base == 0 {
                return Err(RuntimeError::Device(format!(
                    "`{want}` has no device allocation; the grouped arm reads a null weight base \
                     as the 'not my expert' sentinel and would skip the whole layer"
                )));
            }
            addrs[j] = devp[k].base;
        }
        let bytes: Vec<u8> = addrs.iter().flat_map(|a| a.to_le_bytes()).collect();
        EngineDevice::upload(be, &devp[i], 0, &bytes)?;
        filled += 1;
    }
    Ok(filled)
}

/// GLM-5.2 (and DeepSeek-shaped models generally) keep every expert as its own
/// checkpoint tensor — 256 x {gate, up, down} x {weight, block scale} per layer,
/// 115k lookups a rank. `devgen` deliberately declares none of them
/// (`mla.rs`: "declaring 75*256*6 handles would bloat the tensor table for zero
/// emit benefit"): the ops only ever reach an expert through
/// `expert_weight_table[eid*3 + j]`. So the host owes the packet, per MoE layer,
/// ONE contiguous weight buffer + ONE scale buffer holding this rank's experts,
/// and the two tables of addresses into them.
///
/// Ported from `runtime/tests/glm52_decode.c` (the TP4 decode this is checked
/// against), with the per-projection slicing delegated to
/// [`crate::asset::shard`] rather than re-derived — the expert `gate`/`up`/
/// `down` shard on exactly the same axes as their dense counterparts, and the
/// classifier already keys on those names.
///
/// # TP vs EP is read off the packet, not off a flag
///
/// The gate/up op carries the `I_moe` it will stream per expert: the FULL
/// `moe_intermediate_size` under expert-parallel (whole experts, `E/N` of them
/// per rank) and `moe_intermediate_size / n_gpu` under tensor-parallel (a slice
/// of every expert). Against the checkpoint's own expert shape that decides
/// which layout to build, so a packet emitted `--ep` cannot be bound as if it
/// were TP. It matters that this is not a host-side flag: the mismatch has no
/// symptom other than wrong tokens.
///
/// The same instruction is found by OPCODE, not by the name of the tensor it
/// writes — see the note at `GLU_ARMS`.
///
/// # The expert NAME is read off the checkpoint, for the same reason
///
/// Three checkpoints reach this function and none of them spells an expert the
/// way the other two do (see [`ExpertNames`]). [`resolve_expert_names`] probes
/// for the one that is there and [`check_expert_geometry`] then makes the
/// weight and its scale agree with each other, so a checkpoint whose scale is
/// the wrong SIZE fails by name rather than by producing wrong numbers of the
/// right length.
#[allow(clippy::too_many_arguments)]
/// Where the weight-load wall clock actually goes.
///
/// There was NO load timing in this engine: it logged GiB and a tensor count and
/// never a second, so every claim about load cost came from a runbook rather
/// than from the runtime. The phases below are the four that can each be the
/// whole cost depending on the machine and the page-cache state, and which one
/// dominates decides which optimisation is worth anything:
///
/// * `fault` — first touch of the checkpoint mmap. Zero on a warm cache;
///   NVMe-bound on a genuinely cold one, in which case nothing else matters.
/// * `gather` — [`crate::asset::shard::slice_for`]. Free (a borrow) for a
///   replicated or column shard, a full row-by-row copy for a row shard.
/// * `memcpy` — page cache → pinned staging slab, on one core.
/// * `dma` — `hsa_amd_memory_async_copy` submit + signal wait.
///
/// `Cell`, not atomics: one rank's load is one thread, and the counters are
/// touched once per 64 MiB chunk, so this must not appear in any profile.
#[derive(Default)]
pub(super) struct LoadProf {
    pub(super) fault_ns: Cell<u64>,
    pub(super) gather_ns: Cell<u64>,
    pub(super) memcpy_ns: Cell<u64>,
    pub(super) dma_ns: Cell<u64>,
    pub(super) alloc_ns: Cell<u64>,
    pub(super) memset_ns: Cell<u64>,
    /// Chunks pushed through the staging slab — the signal round-trip count.
    pub(super) chunks: Cell<u64>,
}

impl LoadProf {
    pub(super) fn add(c: &Cell<u64>, t: Instant) {
        c.set(c.get() + t.elapsed().as_nanos() as u64);
    }

    /// One `Instant::now()` reused as both "stop A" and "start B".
    pub(super) fn split(c: &Cell<u64>, t: Instant) -> Instant {
        let now = Instant::now();
        c.set(c.get() + now.duration_since(t).as_nanos() as u64);
        now
    }

    pub(super) fn ms(c: &Cell<u64>) -> f64 {
        c.get() as f64 / 1e6
    }

    pub(super) fn report(&self, what: &str, wall: std::time::Duration, bytes: u64) {
        let gib = bytes as f64 / (1u64 << 30) as f64;
        let s = wall.as_secs_f64();
        tracing::info!(
            phase = what,
            wall_s = format!("{s:.2}").as_str(),
            gib = format!("{gib:.2}").as_str(),
            gib_s = format!("{:.2}", if s > 0.0 { gib / s } else { 0.0 }).as_str(),
            fault_ms = format!("{:.0}", Self::ms(&self.fault_ns)).as_str(),
            gather_ms = format!("{:.0}", Self::ms(&self.gather_ns)).as_str(),
            memcpy_ms = format!("{:.0}", Self::ms(&self.memcpy_ns)).as_str(),
            dma_ms = format!("{:.0}", Self::ms(&self.dma_ns)).as_str(),
            alloc_ms = format!("{:.0}", Self::ms(&self.alloc_ns)).as_str(),
            memset_ms = format!("{:.0}", Self::ms(&self.memset_ns)).as_str(),
            chunks = self.chunks.get(),
            "LOAD PHASES"
        );
    }
}

/// Is the mmap-fault phase being measured separately?
///
/// A page fault on an mmap'd checkpoint is charged to whoever touches the page
/// FIRST, and here that is the `copy_from_slice` into the staging slab — so on a
/// cold cache `memcpy` silently contains all of the NVMe time and the breakdown
/// says nothing. Reading one byte per page first moves that cost onto its own
/// counter. It is off by default because it is a second pass over the source
/// (cheap when warm, but not free) and this is the load path, not a benchmark.
pub(super) fn profile_faults() -> bool {
    crate::config::RuntimeConfig::get().load_profile
}

/// Touch one byte of every page so the fault cost lands on `fault_ns` rather
/// than hiding inside the staging memcpy. Returns without reading anything the
/// caller can observe; `read_volatile` is what stops LLVM deleting it.
///
/// Must be handed the bytes the rank will ACTUALLY read ([`touched`]), never the
/// whole tensor. A column-parallel rank binds a contiguous 1/tp slice, so
/// prefaulting the whole thing pulls four times the bytes off the drive and the
/// profile then describes a load nobody runs — a mistake this made once, and one
/// that flattered nothing: it inflated the very phase it was there to measure.
pub(super) fn prefault(src: &[u8], prof: &LoadProf) {
    let ns = prefault_ns(src);
    prof.fault_ns.set(prof.fault_ns.get() + ns);
}

/// [`prefault`] without the profile handle, for gather workers that cannot
/// touch the `Cell` counters; the caller folds the returned ns in.
pub(super) fn prefault_ns(src: &[u8]) -> u64 {
    let t = Instant::now();
    let mut acc = 0u8;
    let mut i = 0usize;
    while i < src.len() {
        // SAFETY: `i < src.len()`, and a `u8` read is always aligned.
        acc ^= unsafe { std::ptr::read_volatile(src.as_ptr().add(i)) };
        i += 4096;
    }
    std::hint::black_box(acc);
    t.elapsed().as_nanos() as u64
}

/// A column-parallel weight declared a second time at full width (`PLOW_GLM_ROWBAND_ATTN`, and the
/// all-to-all arm's W_uv replica). Its shard is a contiguous row range of that twin (`slice_for`),
/// so the rank binds the shard as a view `rank * bytes` into the twin instead of a second copy.
/// Per tensor: the index of its full twin, when it has one.
pub(super) fn column_twins(
    tensors: &[crate::asset::devblob::DevTensor],
    n_gpu: u32,
) -> Vec<Option<usize>> {
    tensors
        .iter()
        .enumerate()
        .map(|(i, td)| {
            if n_gpu < 2
                || !packet::names::is_checkpoint_weight(&td.name)
                || crate::asset::shard::shard_of(&td.name) != crate::asset::shard::Shard::Column
            {
                return None;
            }
            let full = td.bytes.checked_mul(u64::from(n_gpu))?;
            tensors
                .iter()
                .enumerate()
                .position(|(j, w)| j != i && w.name == td.name && w.bytes == full)
        })
        .collect()
}

/// The full-width twins the row-band arm declares: a checkpoint weight that also has a
/// `1/n_gpu` declaration. With `--rowband` off these are never carved and never uploaded,
/// so a packet that carries the siblings costs their program records and nothing else.
pub(super) fn rowband_twin_ids(
    tensors: &[crate::asset::devblob::DevTensor],
    n_gpu: u32,
) -> Vec<bool> {
    tensors
        .iter()
        .map(|t| {
            n_gpu > 1
                && packet::names::is_checkpoint_weight(&t.name)
                && tensors
                    .iter()
                    .any(|s| s.name == t.name && s.bytes * u64::from(n_gpu) == t.bytes)
        })
        .collect()
}

/// Device bytes the row-band arm replicates on every rank: each full-width weight that also has
/// a `1/n_gpu` declaration, plus the FP32 copy the native fold makes of the full W_uv.
pub(super) fn rowband_replicated_bytes(
    tensors: &[crate::asset::devblob::DevTensor],
    n_gpu: u32,
) -> u64 {
    tensors
        .iter()
        .filter(|t| {
            n_gpu > 1
                && packet::names::is_checkpoint_weight(&t.name)
                && tensors
                    .iter()
                    .any(|s| s.name == t.name && s.bytes * u64::from(n_gpu) == t.bytes)
        })
        .map(|t| {
            if t.name.ends_with("derived.v_absorb.weight") {
                3 * t.bytes
            } else {
                t.bytes
            }
        })
        .sum()
}

/// The bytes rank `rank` will actually TOUCH for `name`, as a queueable span.
///
/// Not the whole tensor: a column-parallel rank binds one contiguous 1/tp range
/// and faulting all of it in would read four times what that rank needs. The
/// range comes from [`crate::asset::shard::slice_for`] itself — the same
/// function that will do the real bind — so it cannot drift from the real read.
///
/// The one case that must NOT go through `slice_for` is a row-parallel gather:
/// it returns `Cow::Owned`, and doing the gather twice would cost more than the
/// prefetch saves. A row gather is strided over every row, so the bytes it
/// touches ARE the whole tensor, which is what this returns for it.
pub(super) fn touched<'a>(
    ckpt: &'a crate::asset::checkpoint::Checkpoint,
    name: &str,
    axis: crate::asset::shard::Shard,
    want: u64,
    rank: u32,
    n_gpu: u32,
) -> Option<&'a [u8]> {
    let (src, shape) = ckpt.tensor_ex(name)?;
    let strided = n_gpu > 1 && shape.len() == 2 && axis == crate::asset::shard::Shard::Row;
    if strided {
        return Some(src);
    }
    match crate::asset::shard::slice_for_as(name, axis, src, shape, want, rank, n_gpu) {
        Ok(std::borrow::Cow::Borrowed(s)) => Some(s),
        // An `Owned` here would mean the row guard above missed a case; the
        // gather has already happened, so fall back to the whole tensor rather
        // than pretend the range is known.
        _ => Some(src),
    }
}

/// [`touched`], resolved into a span the prefetch pool can carry to a thread.
pub(super) fn weight_span(
    ckpt: &crate::asset::checkpoint::Checkpoint,
    name: &str,
    axis: crate::asset::shard::Shard,
    want: u64,
    rank: u32,
    n_gpu: u32,
) -> Option<crate::asset::checkpoint::Span> {
    let (src, _) = ckpt.tensor_ex(name)?;
    let span = touched(ckpt, name, axis, want, rank, n_gpu)?;
    let off = span.as_ptr() as usize - src.as_ptr() as usize;
    ckpt.span(name, off, span.len())
}

/// How ONE routed expert is spelled in the checkpoint on disk.
///
/// Three spellings reach this loader and they disagree on all four axes:
///
/// | checkpoint | sub-namespace | projections | payload | scale |
/// |---|---|---|---|---|
/// | GLM-5.2 / DeepSeek block-fp8 | `…mlp.` | `gate_proj`/`up_proj`/`down_proj` | `.weight` | `.weight_scale_inv` |
/// | Kimi-K2.7-Code MXFP4 | `…mlp.` | the same three | `.weight` | `.weight_scale` |
/// | Kimi-K3 (compressed-tensors mxfp4) | `…block_sparse_moe.` | `w1`/`w3`/`w2` | `.weight_packed` | `.weight_scale` |
///
/// The middle row is the reason this is RESOLVED and not switched on a flag: a
/// K2.7 checkpoint is the standard projection names with an E8M0 scale, so
/// "mxfp4" and "Mixtral-spelled" are independent facts and no single boolean
/// carries both. A flag that disagrees with the bytes is the failure this file
/// keeps finding; the bytes are the only thing that cannot disagree with itself.
///
/// `proj` is in `expert_weight_table` slot order — gate, up, down — which is why
/// the Mixtral row reads `w1`/`w3`/`w2` and not `w1`/`w2`/`w3`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct ExpertNames {
    /// Everything up to and including `experts.`; an expert index follows.
    pub(super) ns: String,
    /// gate, up, down.
    pub(super) proj: [&'static str; 3],
    /// `.weight` or `.weight_packed`.
    pub(super) payload: &'static str,
    /// `.weight_scale_inv` (block-fp8 f32 grid) or `.weight_scale` (E8M0 row); empty for an
    /// expert the packet declares bf16.
    pub(super) scale: &'static str,
}

impl ExpertNames {
    /// `shared`: name the SHARED expert instead of routed expert `e`.
    ///
    /// GLM spells it `…mlp.shared_experts.{gate,up,down}_proj.*` beside
    /// `…mlp.experts.{e}.{gate,up,down}_proj.*`, so the substitution is exactly `experts.{e}.`
    /// -> `shared_experts.` and everything after it — projection name, payload suffix, scale
    /// suffix — is the routed spelling unchanged. Only the shared-expert fold passes `true`,
    /// and only for the last table entry.
    pub(super) fn projection(&self, e: u32, j: usize, shared: bool, suffix: &str) -> String {
        let ns = match self.ns.strip_suffix("experts.") {
            Some(base) if shared => format!("{base}shared_experts."),
            _ => format!("{}{e}.", self.ns),
        };
        format!("{ns}{}{suffix}", self.proj[j])
    }

    pub(super) fn weight_of(&self, e: u32, j: usize, shared: bool) -> String {
        self.projection(e, j, shared, self.payload)
    }

    pub(super) fn scale_of(&self, e: u32, j: usize, shared: bool) -> String {
        self.projection(e, j, shared, self.scale)
    }

    /// Is the scale an MX microscaling row (one E8M0 byte per 32 elements along
    /// K) rather than a block-fp8 `[N/128][K/128]` f32 grid?
    pub(super) fn microscaled(&self) -> bool {
        self.scale == ".weight_scale" || self.scale == ".scale"
    }

    pub(super) fn bf16(&self) -> bool {
        self.scale.is_empty()
    }
}

/// The weight encoding (`PLOW_MOE_ENC_*`) every encoding-carrying expert op streaming table
/// `i_ewt` declares, or `None` if no such op reads it. Ops that disagree are refused.
pub(super) fn declared_expert_enc(blob: &DevBlob, i_ewt: usize) -> Result<Option<u32>> {
    let mut enc = None;
    for d in blob.progs.iter().flat_map(|p| &p.insts) {
        let (table, slot) = match DevOp::from_u16(d.op) {
            Some(DevOp::MoeGroupGluPf | DevOp::MoeGroupDownPf) => (d.t[2], object::MOE_PF_ENC_SLOT),
            Some(
                DevOp::MoeGroupGluFp8Blk
                | DevOp::MoeGroupDownFp8Blk
                | DevOp::MoeExpertGluFp8Blk
                | DevOp::MoeExpertDownFp8Blk,
            ) => (d.t[3], 6),
            _ => continue,
        };
        if table as usize != i_ewt {
            continue;
        }
        match enc {
            None => enc = Some(d.i[slot]),
            Some(e) if e == d.i[slot] => {}
            Some(e) => {
                return Err(RuntimeError::Device(format!(
                    "{}: expert ops declare encodings {e} and {} for one table",
                    blob.tensors[i_ewt].name, d.i[slot]
                )))
            }
        }
    }
    Ok(enc)
}

/// Which spelling THIS checkpoint uses, decided by probing it.
///
/// `pfx` is what is left of the packet's `…expert_weight_table` after the suffix
/// is stripped, and it is not always a checkpoint prefix: the GLM emitter
/// declares the table under the model prefix (`model.layers.{l}.mlp.`), the K3
/// emitter under its own `moe.` namespace (`moe.language_model.model.layers.{l}.`)
/// because `packet::names` classifies compiler-owned tensors by that prefix. So
/// `moe.` is stripped and the MoE sub-namespace is probed rather than assumed.
///
/// ORDER IS THE COMPATIBILITY GUARANTEE. The first candidate is `{pfx}experts.0.
/// gate_proj.weight` + `.weight_scale_inv` — character for character the two
/// names this function replaced hardcoded — so a block-fp8 packet resolves on
/// probe one and every name built downstream is the name it was built before.
pub(super) fn resolve_expert_names(
    ckpt: &crate::asset::checkpoint::Checkpoint,
    pfx: &str,
    bf16: bool,
) -> Result<ExpertNames> {
    const TEMPLATES: [([&str; 3], &str); 3] = [
        (["gate_proj", "up_proj", "down_proj"], ".weight"),
        (["w1", "w3", "w2"], ".weight_packed"),
        (["w1", "w3", "w2"], ".weight"),
    ];
    const SCALES: [&str; 3] = [".weight_scale_inv", ".weight_scale", ".scale"];
    let base = pfx.strip_prefix("moe.").unwrap_or(pfx);
    let mut tried: Vec<String> = Vec::new();
    for sub in ["", "mlp.", "block_sparse_moe."] {
        for (proj, payload) in TEMPLATES {
            let ns = format!("{base}{sub}experts.");
            let probe = format!("{ns}0.{}{payload}", proj[0]);
            if ckpt.tensor_ex(&probe).is_none() {
                tried.push(probe);
                continue;
            }
            // The payload is there, so this IS the layout — a missing scale is
            // now a broken checkpoint and not a wrong guess, and saying so beats
            // falling through to a spelling that cannot be right.
            let found = SCALES.into_iter().find(|scale| {
                ckpt.tensor_ex(&format!("{ns}0.{}{scale}", proj[0]))
                    .is_some()
            });
            if bf16 {
                let (w, shape) = ckpt.tensor_ex(&probe).expect("probed above");
                if let Some(scale) = found {
                    return Err(RuntimeError::Device(format!(
                        "EXPERT ENCODING MISMATCH: the packet declares `{pfx}` experts bf16, but \
                         the checkpoint has the scale twin `{ns}0.{}{scale}`",
                        proj[0]
                    )));
                }
                if w.len() != 2 * shape.iter().product::<usize>() {
                    return Err(RuntimeError::Device(format!(
                        "EXPERT ENCODING MISMATCH: the packet declares `{pfx}` experts bf16, but \
                         `{probe}` {shape:?} is {} B, not two bytes per element",
                        w.len()
                    )));
                }
                return Ok(ExpertNames {
                    ns,
                    proj,
                    payload,
                    scale: "",
                });
            }
            if let Some(scale) = found {
                return Ok(ExpertNames {
                    ns,
                    proj,
                    payload,
                    scale,
                });
            }
            return Err(RuntimeError::Device(format!(
                "MISSING EXPERT SCALE: `{probe}` is in the checkpoint but none of \
                 `{ns}0.{}` with any of {SCALES:?} is. A quantized expert without its scale \
                 cannot be dequantized, and binding the payload alone would decode from \
                 4-bit or 8-bit mantissas read as if they were already scaled.",
                proj[0]
            )));
        }
    }
    Err(RuntimeError::Device(format!(
        "MISSING EXPERT WEIGHT: the packet declares `{pfx}expert_weight_table` but the \
         checkpoint has no routed experts under any spelling this loader knows. Probed: \
         {tried:?}"
    )))
}

/// Fail unless expert 0's three scale twins are the right SIZE for the weights
/// they scale.
///
/// Every expert in a layer is the same shape, and `slice_for` re-checks each one
/// against the stride derived here — so this is the only place the WEIGHT and its
/// SCALE are compared to each other at all. Getting it wrong is silent in the
/// worst way: an E8M0 row and a block-fp8 grid can be the same number of bytes
/// for some geometries, so a size that merely "looks plausible" is exactly the
/// thing that must not be accepted.
pub(super) fn check_expert_geometry(
    ckpt: &crate::asset::checkpoint::Checkpoint,
    n: &ExpertNames,
) -> Result<()> {
    let miss = |name: &str| {
        RuntimeError::Device(format!(
            "MISSING EXPERT WEIGHT: {name} (expert 0 resolved to the `{}` + `{}` layout \
             under `{}`, so every projection must be present in it)",
            n.payload, n.scale, n.ns
        ))
    };
    for j in 0..3 {
        let (wn, sn) = (n.weight_of(0, j, false), n.scale_of(0, j, false));
        let (w, ws) = ckpt.tensor_ex(&wn).ok_or_else(|| miss(&wn))?;
        if n.bf16() {
            if ws.len() != 2 || w.len() != 2 * ws[0] * ws[1] {
                return Err(RuntimeError::Device(format!(
                    "EXPERT GEOMETRY: bf16 `{wn}` {ws:?} ({} B) is not a 2-D bf16 matrix",
                    w.len()
                )));
            }
            continue;
        }
        let (s, ss) = ckpt.tensor_ex(&sn).ok_or_else(|| miss(&sn))?;
        let bad = |m: String| {
            Err(RuntimeError::Device(format!(
                "EXPERT SCALE GEOMETRY: `{sn}` {ss:?} ({} B) cannot be the scale of `{wn}` \
                 {ws:?} ({} B): {m}",
                s.len(),
                w.len()
            )))
        };
        if ws.len() != 2 || ss.len() != 2 {
            return bad(
                "both must be 2-D — a routed expert is a matrix and its scale is \
                        a grid or a per-group row, never a vector"
                    .into(),
            );
        }
        let (wn0, wn1, sn0, sn1) = (ws[0], ws[1], ss[0], ss[1]);
        if n.microscaled() {
            // MX: payload is [N, K/2] (two fp4 per byte), scale is [N, K/32]
            // (one E8M0 byte per group of 32 along K). Both are u8, so the byte
            // count IS the element count.
            if w.len() != wn0 * wn1 || s.len() != sn0 * sn1 {
                return bad("an mxfp4 payload and its E8M0 scale are both u8, so each \
                            must be exactly the product of its shape"
                    .into());
            }
            if sn0 != wn0 {
                return bad(format!("the output dim disagrees: {wn0} vs {sn0}"));
            }
            if wn1 * 2 != sn1 * 32 {
                return bad(format!(
                    "K disagrees: the payload packs {} elements per row, the scale covers {}",
                    wn1 * 2,
                    sn1 * 32
                ));
            }
        } else {
            // Block-fp8: payload is [N, K] e4m3 (1 B/element), scale is
            // [ceil(N/128), ceil(K/128)] f32. Verified against
            // zai-org/GLM-5.2-FP8: [2048, 6144] -> [16, 48].
            const B: usize = 128;
            if w.len() != wn0 * wn1 {
                return bad("an fp8 e4m3 payload is 1 B/element, so it must be exactly \
                            the product of its shape"
                    .into());
            }
            let (gn, gk) = (wn0.div_ceil(B), wn1.div_ceil(B));
            if (sn0, sn1) != (gn, gk) || s.len() != gn * gk * 4 {
                return bad(format!(
                    "a block-fp8 scale grid must be [{gn}, {gk}] f32 ({} B)",
                    gn * gk * 4
                ));
            }
        }
    }
    Ok(())
}

/// One entry of the per-layer expert gather plan.
///
/// `(name, dst, bytes, scrub, pf_dst, pf_rows, pf_kbytes, moe2_dst, moe2_rows, moe2_kbytes,
/// moe2_scale, fp8_spelling)`. See `bind_packed_experts`, which builds it, and
/// `gather_expert_entry`, which consumes it.
pub(super) type ExpertEntry = (
    String,
    u64,
    u64,
    bool,
    u64,
    u64,
    u64,
    u64,
    u64,
    u64,
    bool,
    bool,
);

/// One expert plan entry gathered on a worker, minus the ring push.
///
/// `data` borrows the checkpoint mmap for a column/replicated shard and owns a
/// `Vec` for a row gather; either way the bytes are exactly what the old
/// sequential loop handed the ring for this destination.
pub(super) struct GatheredExpert<'a> {
    pub(super) dst: u64,
    pub(super) want: u64,
    pub(super) scrub: bool,
    pub(super) data: std::borrow::Cow<'a, [u8]>,
    /// (device dst, permuted payload) when the preshuffled pf slab is declared.
    pub(super) pf: Option<(u64, Vec<u8>)>,
    /// Lean stage-2 companion payload or scale, already in the object's exact layout.
    pub(super) moe2: Option<(u64, Vec<u8>)>,
    pub(super) gather_ns: u64,
    pub(super) fault_ns: u64,
}

pub(crate) fn shuffle_moe_weight_16x32(src: &[u8], rows: usize, kbytes: usize) -> Result<Vec<u8>> {
    if rows == 0 || !rows.is_multiple_of(16) || kbytes == 0 || !kbytes.is_multiple_of(32) {
        return Err(RuntimeError::Device(format!(
            "MoE 16x32 weight layout requires rows%16=0 and Kbytes%32=0, got {rows}x{kbytes}"
        )));
    }
    if src.len() != rows.saturating_mul(kbytes) {
        return Err(RuntimeError::Device(format!(
            "MoE 16x32 weight layout got {} B for {rows}x{kbytes}",
            src.len()
        )));
    }
    let mut dst = vec![0u8; src.len()];
    let mut at = 0usize;
    for nb in 0..rows / 16 {
        for kb in 0..kbytes / 32 {
            for kh in 0..2 {
                for nr in 0..16 {
                    let s = (nb * 16 + nr) * kbytes + kb * 32 + kh * 16;
                    dst[at..at + 16].copy_from_slice(&src[s..s + 16]);
                    at += 16;
                }
            }
        }
    }
    Ok(dst)
}

/// The resident layout is pinned per object family: GLM-5.2 H6144 (96 scales per projection) on
/// gfx942, whose AITER objects read FNUZ e4m3 and so take doubled scales, and GLM-5.3-Flash
/// H4096 (64 scales) on gfx950, whose objects read the checkpoint's OCP bytes as-is.
pub(crate) fn resident_moe_scales(src: &[u8]) -> Result<Vec<u8>> {
    let factor = match src.len() {
        384 => 2.0f32,
        256 => 1.0,
        _ => {
            return Err(RuntimeError::Device(
                "resident MoE requires 96 (H6144) or 64 (H4096) f32 scales per projection".into(),
            ))
        }
    };
    let mut out = Vec::with_capacity(src.len());
    for chunk in src.chunks_exact(4) {
        let scaled = factor * f32::from_le_bytes(chunk.try_into().unwrap());
        if !scaled.is_finite() {
            return Err(RuntimeError::Device(
                "resident MoE scale overflows or is not finite".into(),
            ));
        }
        out.extend_from_slice(&scaled.to_le_bytes());
    }
    Ok(out)
}

pub(super) fn shuffle_mxfp4_moe2_scale(src: &[u8], rows: usize, groups: usize) -> Result<Vec<u8>> {
    if rows == 0 || groups == 0 || src.len() != rows.saturating_mul(groups) {
        return Err(RuntimeError::Device(format!(
            "lean MoE stage-2 scale layout got {} B for {rows}x{groups}",
            src.len()
        )));
    }
    let padded_rows = rows.div_ceil(256) * 256;
    let padded_groups = groups.div_ceil(8) * 8;
    let mut dst = vec![127u8; padded_rows * padded_groups];
    let mut at = 0usize;
    for nb in 0..padded_rows / 32 {
        for gb in 0..padded_groups / 8 {
            for gi in 0..4 {
                for nr in 0..16 {
                    for gh in 0..2 {
                        for nh in 0..2 {
                            let row = nb * 32 + nh * 16 + nr;
                            let group = gb * 8 + gh * 4 + gi;
                            dst[at] = if row < rows && group < groups {
                                src[row * groups + group]
                            } else {
                                127
                            };
                            at += 1;
                        }
                    }
                }
            }
        }
    }
    Ok(dst)
}

/// Expert-gather workers per rank. Every rank of a TP group loads at once, so
/// the box runs `n_gpu *` this many gather threads; the clamp keeps one rank
/// from claiming the whole socket while still passing the ~16-thread knee of
/// [`crate::asset::checkpoint::Checkpoint::populate`]'s scaling table.
pub(super) fn expert_gather_threads(n_gpu: u32) -> usize {
    let cores = std::thread::available_parallelism().map_or(16, |n| n.get());
    (cores / n_gpu.max(1) as usize).clamp(8, 16)
}

/// The host-side work for one plan entry: fault the span in, slice this rank's
/// shard, optionally preshuffle. Pure reads of the checkpoint — safe from any
/// worker — and all device interaction stays with the caller.
pub(super) fn gather_expert_entry<'a>(
    ckpt: &'a crate::asset::checkpoint::Checkpoint,
    entry: &ExpertEntry,
    shard_rank: u32,
    shard_n: u32,
    populate: bool,
    do_prefault: bool,
    resident: bool,
) -> Result<GatheredExpert<'a>> {
    let (
        name,
        dst,
        want,
        scrub,
        pf_dst,
        pf_rows,
        pf_k,
        moe2_dst,
        moe2_rows,
        moe2_k,
        moe2_scale,
        fp8_spelling,
    ) = entry;
    // `fp8_spelling`: take the checkpoint's OWN block-FP8 bytes for this name even if a later
    // shard shadows it with a BF16 dequant. Only the shared-expert fold's entries set it — the
    // lite prep dequantises `shared_experts.*` (it only filters `experts.{e}.*` out of its
    // derived shards), and packing a BF16 payload into the FP8 expert slab would be a
    // half-sized-operand read, not a precision question. The prefetch hints below resolve by
    // name and would fault in the shadow instead, so they are skipped for these.
    let (src, shape) = if *fp8_spelling {
        ckpt.fp8_tensor_ex(name).ok_or_else(|| {
            RuntimeError::Device(format!(
                "MISSING EXPERT WEIGHT: {name} has no block-FP8 spelling in this checkpoint.                  The shared-expert fold packs it into the FP8 expert slab, so a BF16-only                  checkpoint cannot serve a folded packet."
            ))
        })?
    } else {
        ckpt.tensor_ex(name)
            .ok_or_else(|| RuntimeError::Device(format!("MISSING EXPERT WEIGHT: {name}")))?
    };
    if populate && !fp8_spelling {
        let axis = crate::asset::shard::shard_of(name);
        if let Some(s) = weight_span(ckpt, name, axis, *want, shard_rank, shard_n) {
            ckpt.populate(s);
        }
    }
    let mut fault_ns = 0u64;
    if do_prefault && !fp8_spelling {
        if let Some(s) = touched(
            ckpt,
            name,
            crate::asset::shard::shard_of(name),
            *want,
            shard_rank,
            shard_n,
        ) {
            fault_ns = prefault_ns(s);
        }
    }
    // `tp = 1` is the EP/single-GPU case: bind the expert whole. Otherwise the
    // classifier sees the gate/up projection (`gate_proj.weight` or
    // `.w1.weight`: a contiguous output-row slice) and the down projection
    // (`down_proj.weight` or `.w2.weight`: a strided input-column gather), and
    // BOTH scale spellings ride the same substring tests onto the same axis —
    // which is exactly the C reference's hand-rolled
    // `j < 2 ? offset : gather_row` split.
    let t = Instant::now();
    let mut data = crate::asset::shard::slice_for(name, src, shape, *want, shard_rank, shard_n)?;
    if resident {
        data = std::borrow::Cow::Owned(if *pf_rows == 0 {
            resident_moe_scales(&data)?
        } else {
            shuffle_moe_weight_16x32(&data, *pf_rows as usize, *pf_k as usize)?
        });
    }
    let mut gather_ns = t.elapsed().as_nanos() as u64;
    let pf = if *pf_dst != 0 {
        // Preshuffled copy: out[((kt*R)+r)*64 + b] = in[r*K + kt*64 + b]. A pure
        // permutation of the SAME bytes — the scrub-during-push commutes with it,
        // so the pf slab sees exactly the values the row-major slab does.
        let t = Instant::now();
        let (rows, kb) = (*pf_rows as usize, *pf_k as usize);
        debug_assert_eq!(data.len(), rows * kb);
        debug_assert_eq!(kb % 64, 0);
        let mut shuffled = vec![0u8; data.len()];
        let nkt = kb / 64;
        for r in 0..rows {
            for kt in 0..nkt {
                let s = r * kb + kt * 64;
                let d = (kt * rows + r) * 64;
                shuffled[d..d + 64].copy_from_slice(&data[s..s + 64]);
            }
        }
        gather_ns += t.elapsed().as_nanos() as u64;
        Some((*pf_dst, shuffled))
    } else {
        None
    };
    let moe2 = if *moe2_dst == 0 {
        None
    } else {
        let t = Instant::now();
        let shuffled = if *moe2_scale {
            shuffle_mxfp4_moe2_scale(&data, *moe2_rows as usize, *moe2_k as usize)?
        } else {
            shuffle_moe_weight_16x32(&data, *moe2_rows as usize, *moe2_k as usize)?
        };
        gather_ns += t.elapsed().as_nanos() as u64;
        Some((*moe2_dst, shuffled))
    };
    Ok(GatheredExpert {
        dst: *dst,
        want: *want,
        scrub: *scrub,
        data,
        pf,
        moe2,
        gather_ns,
        fault_ns,
    })
}

pub(super) fn bind_packed_experts(
    be: &HsaBackend,
    blob: &DevBlob,
    ckpt: &crate::asset::checkpoint::Checkpoint,
    devp: &[DeviceMem],
    names: &[String],
    ring: &mut crate::device::hsa::HsaUploadRing,
    rank: u32,
    n_gpu: u32,
    prof: &LoadProf,
    do_prefault: bool,
    populate: bool,
    resident_tables: &[Option<u16>],
) -> Result<(
    Vec<DeviceMem>,
    u64,
    Vec<(u16, amd_moe_aiter::ResidentWeights)>,
)> {
    // `_sf` is PLOW_GLM_MOE_SHARED_FOLD's spelling of the same `[E][3]` u64 table, one entry
    // longer, whose LAST entry is the shared expert rather than a routed one. The suffix is the
    // whole signal: the packet has already given up its `shared_experts.*` GEMM packets and its
    // combine's `shared` operand, so this loop is what has to put those weights where the fused
    // call will look for them.
    let layers: Vec<(usize, String, bool, bool)> = blob
        .tensors
        .iter()
        .enumerate()
        .filter_map(|(i, td)| {
            if let Some(pfx) = td.name.strip_suffix("expert_weight_table_ep") {
                Some((i, pfx.to_string(), true, false))
            } else if let Some(pfx) = td.name.strip_suffix("expert_weight_table_sf") {
                Some((i, pfx.to_string(), false, true))
            } else {
                td.name
                    .strip_suffix("expert_weight_table")
                    .map(|pfx| (i, pfx.to_string(), false, false))
            }
        })
        .collect();
    if layers.is_empty() {
        return Ok((Vec::new(), 0, Vec::new()));
    }
    let t0 = std::time::Instant::now();
    // `I_moe` is not inferred: it is read off the very instruction that will
    // stream these weights. Every gate/up arm — per-slot bf16, per-slot
    // block-fp8, and the grouped fp8 collapse — reads the layer's
    // `expert_weight_table` from `t[3]` and carries `I_moe` in `i[1]`
    // (`crates/packet/src/slots.rs`).
    //
    // The `down` arm shares `t[3]` and carries H there instead, so the two must
    // be told apart. This USED to key on `t[0] == act.fu`, the tensor the gate/up
    // arm writes — which worked only because every emitter before Kimi-K3 named
    // that tensor exactly `act.fu`. K3's does not: its MoE activations are
    // per-layer (`act.l1.moe.fu`), so the name lookup failed outright and no K3
    // packet could bind an expert. The OPCODE is what actually distinguishes the
    // two arms, it is the same fact devgen encoded when it chose the op, and it
    // cannot be renamed. On every pre-K3 packet this selects the identical
    // instruction: the ops below are exactly the ones that write `act.fu`.
    const GLU_ARMS: [DevOp; 3] = [
        DevOp::MoeExpertGlu,
        DevOp::MoeExpertGluFp8Blk,
        DevOp::MoeGroupGluFp8Blk,
    ];
    // A BATCHED decode program routes its MoE through the GROUPED PREFILL chain, not the
    // per-slot decode chain: at T rows the emitter picks `MoeGroupGluPf`, which sorts the
    // (row, expert) pairs by expert so one expert's weights cross HBM once for every row that
    // chose it. That is the correct chain for a batch — MoE has no cross-row state, and sharing
    // the weight traffic across rows is the whole point of batching a memory-bound decode.
    //
    // Its operands sit in DIFFERENT SLOTS, which is the entire reason this needs its own arm:
    // the table is `t[2]` and `I_moe` is `i[0]` (`crates/packet/src/slots.rs:196`), against
    // `t[3]` / `i[1]` on the three arms above. Matching it with the same slot indices would
    // find nothing, and the loader would report `expert_weight_table is declared but no decode
    // instruction streams experts through it` on a program that streams them perfectly well.
    let dec = blob.progs.last().expect("checked non-empty");
    let i_moe_of = |i_ewt: usize| -> Option<u64> {
        let ep_full = blob
            .progs
            .iter()
            .flat_map(|p| &p.insts)
            .find(|d| {
                d.op == DevOp::MoeGroupGluPf as u16 && d.t[2] as usize == i_ewt && d.i[6] == n_gpu
            })
            .map(|d| d.i[0] as u64);
        if ep_full.is_some() {
            return ep_full;
        }
        // The widest decode program first; under the gfx950 AITER companion only the single-row
        // program streams the row-major slab, so fall back to every program.
        let mut insts = dec
            .insts
            .iter()
            .chain(blob.progs.iter().flat_map(|p| &p.insts));
        insts.find_map(|d| {
            if d.t[3] as usize == i_ewt && GLU_ARMS.iter().any(|&o| o as u16 == d.op) {
                Some(d.i[1] as u64)
            } else if d.t[2] as usize == i_ewt && d.op == DevOp::MoeGroupGluPf as u16 {
                Some(d.i[0] as u64)
            } else if d.t[3] as usize == i_ewt && d.op == DevOp::MoeGluFp8Block128 as u16 {
                Some(d.i[0] as u64)
            } else if d.t[2] as usize == i_ewt && d.op == DevOp::MoeAiterFp8Pf as u16 {
                Some(d.i[2] as u64)
            } else {
                None
            }
        })
    };

    let mut bufs = Vec::with_capacity(layers.len() * 2);
    let mut resident_weights = Vec::new();
    let mut i_moe = 0u64;
    // Which spelling the checkpoint turned out to have, for the one log line
    // that says so. A load that binds the wrong layout is silent by nature, so
    // the resolved answer belongs in the record rather than in a debug session.
    let mut layout = String::from("none");
    let mut wbytes = 0u64;
    for (i_ewt, pfx, ep_table, shared_fold) in &layers {
        let resident = resident_tables[*i_ewt].is_some();
        let table_suffix = if *ep_table {
            "expert_scale_table_ep"
        } else if *shared_fold {
            "expert_scale_table_sf"
        } else {
            "expert_scale_table"
        };
        let i_est = names
            .iter()
            .position(|x| *x == format!("{pfx}{table_suffix}"))
            .ok_or_else(|| {
                RuntimeError::Device(format!(
                    "{pfx}expert_weight_table has no matching expert_scale_table"
                ))
            })?;
        // The declared table size IS the expert count: `[E][3]` u64.
        let n_exp = (blob.tensors[*i_ewt].bytes / 24) as u32;
        if n_exp == 0 || !blob.tensors[*i_ewt].bytes.is_multiple_of(24) {
            return Err(RuntimeError::Device(format!(
                "{pfx}expert_weight_table is {} B, not a whole [E][3] u64 table",
                blob.tensors[*i_ewt].bytes
            )));
        }
        i_moe = i_moe_of(*i_ewt).ok_or_else(|| {
            RuntimeError::Device(format!(
                "{pfx}expert_weight_table is declared but no decode instruction \
                 streams experts through it — nothing to pack against"
            ))
        })?;
        // WHICH SPELLING, from the checkpoint, before anything is sized against
        // it — then the weight/scale size agreement, once, for expert 0.
        let en = resolve_expert_names(ckpt, pfx, declared_expert_enc(blob, *i_ewt)? == Some(0))?;
        check_expert_geometry(ckpt, &en)?;
        layout = format!("{}{{gate,up,down}}{}+{}", en.ns, en.payload, en.scale);
        // Geometry from expert 0; every expert in a layer is the same shape.
        let probe = en.weight_of(0, 0, false);
        let (w0, shape0) = ckpt
            .tensor_ex(&probe)
            .ok_or_else(|| RuntimeError::Device(format!("MISSING EXPERT WEIGHT: {probe}")))?;
        // `I_moe` is the gate projection's OUTPUT dim under every spelling —
        // `[I_moe, K]` for `gate_proj.weight`, `[I_moe, latent/2]` for a packed
        // `w1.weight_packed`. The packing halves K, never N, so this comparison
        // against the packet's declared `I_moe` is unaffected by it.
        let i_moe_full = *shape0.first().unwrap_or(&0) as u64;
        let (owned, whole) = if i_moe == i_moe_full {
            // EP: this rank owns a contiguous block of WHOLE experts.
            (
                packet::moe_ep::balanced_expert_range(n_exp, n_gpu, rank),
                true,
            )
        } else if i_moe * n_gpu as u64 == i_moe_full {
            // TP: every rank slices every expert.
            (0..n_exp, false)
        } else {
            return Err(RuntimeError::Device(format!(
                "{pfx}: the packet streams I_moe={i_moe} per expert but the checkpoint's \
                 experts are {i_moe_full} wide, which is neither the whole expert (EP) \
                 nor a 1/{n_gpu} slice (TP)"
            )));
        };
        let n_local = owned.len() as u64;
        // Slot strides: what ONE {expert, proj} occupies in the packed buffer.
        let w_stride = w0.len() as u64 / if whole { 1 } else { n_gpu as u64 };
        let s_probe = en.scale_of(0, 0, false);
        let s_stride = if en.bf16() {
            0
        } else {
            ckpt.tensor_ex(&s_probe)
                .ok_or_else(|| RuntimeError::Device(format!("MISSING EXPERT SCALE: {s_probe}")))?
                .0
                .len() as u64
                / if whole { 1 } else { n_gpu as u64 }
        };

        // The fold's own preconditions, checked where the checkpoint is: TP (under EP the routed
        // experts are whole per rank while the shared expert is sliced on every rank, so there is
        // no rank that owns it), and — the one
        // that actually bites on a lite-prepped dir — a block-FP8 shared expert the slab can hold.
        if *shared_fold {
            // Any routed count: the native call's table is 257 entries, the grouped W8A8 chain's
            // GLM-5.3 table 289.
            if whole {
                return Err(RuntimeError::Device(format!(
                    "{pfx}: the shared-expert fold is a TP construction, not EP over {n_exp}"
                )));
            }
            for j in 0..3 {
                // MXFP4: the checkpoint's own packed u8 payload + E8M0 scale, which no prep
                // shadows; the scale must match the routed slot's too.
                if en.microscaled() {
                    for shared_name in [
                        en.weight_of(n_exp - 1, j, true),
                        en.scale_of(n_exp - 1, j, true),
                    ] {
                        let routed_name = if shared_name.ends_with(en.scale) {
                            en.scale_of(0, j, false)
                        } else {
                            en.weight_of(0, j, false)
                        };
                        let shared = ckpt.tensor_ex(&shared_name).map(|(b, s)| (b.len(), s));
                        let routed = ckpt.tensor_ex(&routed_name).map(|(b, s)| (b.len(), s));
                        if shared.is_none() || shared != routed {
                            return Err(RuntimeError::Device(format!(
                                "{pfx}: the shared-expert fold routes `{shared_name}` ({shared:?}) \
                                 AS routed `{routed_name}` ({routed:?}) and cannot reshape it"
                            )));
                        }
                    }
                    continue;
                }
                let (name, want) = (en.weight_of(n_exp - 1, j, true), w0.len());
                let (bytes, shape) = ckpt.fp8_tensor_ex(&name).ok_or_else(|| {
                    RuntimeError::Device(format!(
                        "{pfx}: the shared-expert fold needs `{name}` as block-FP8. This                          checkpoint has no FP8 spelling of it — `glm52_prep_lite.py` filters                          only `experts.{{e}}.*` out of its dequantised shards, so a prep that                          also dropped the shared expert is what a folded packet needs."
                    ))
                })?;
                let routed = ckpt.tensor_ex(&en.weight_of(0, j, false)).map(|(_, s)| s);
                if bytes.len() != want || Some(shape) != routed {
                    return Err(RuntimeError::Device(format!(
                        "{pfx}: `{name}` is {:?} ({} B) but routed expert 0's same projection is                          {routed:?} ({want} B); the fold routes the shared expert AS a routed                          expert and cannot reshape it",
                        shape,
                        bytes.len()
                    )));
                }
            }
        }
        // GLM-5.2 (H6144, 256 routed) or GLM-5.3-Flash (H4096, 288 routed); the fold adds one.
        let resident_h = shape0.get(1).copied().unwrap_or(0) as u64;
        let routed = match resident_h {
            6144 => 256,
            4096 => 288,
            _ => 0,
        };
        if resident
            && (*ep_table
                || whole
                || n_gpu != 8
                || !(routed..=routed + 1).contains(&n_exp)
                || i_moe != 256
                || en.microscaled()
                || shape0.len() != 2
                || shape0[0] != 2048
                || w_stride != 256 * resident_h
                || s_stride != resident_h / 64 * 4
                || resident_tables[*i_ewt] != Some(i_est as u16))
        {
            return Err(RuntimeError::Device(format!(
                "{pfx}: resident MoE requires TP8 block-FP8 I256 H6144/E256 or H4096/E288 weights"
            )));
        }
        let t_alloc = Instant::now();
        let d_w = EngineDevice::alloc(be, (n_local * 3 * w_stride).max(1))?;
        let d_s = EngineDevice::alloc(be, (n_local * 3 * s_stride).max(1))?;
        LoadProf::add(&prof.alloc_ns, t_alloc);
        let (wtab, stab) = if resident {
            resident_weights.push((
                *i_ewt as u16,
                amd_moe_aiter::ResidentWeights::new(d_w.base, d_s.base, n_local, resident_h),
            ));
            (
                amd_moe_aiter::resident_expert_table(d_w.base, w_stride, n_local),
                amd_moe_aiter::resident_expert_table(d_s.base, s_stride, n_local),
            )
        } else {
            (
                crate::orch::moe::packed_expert_table(d_w.base, w_stride, n_exp, owned.clone()),
                crate::orch::moe::packed_expert_table(d_s.base, s_stride, n_exp, owned.clone()),
            )
        };
        // PRESHUFFLED PREFILL SLAB (PLOW_MOE_PF_SHUF): the blob declaring
        // `{pfx}expert_weight_table_pf` is the emit-time opt-in. A SECOND slab holds every
        // projection permuted to B'[K/64][R][64] so the grouped prefill GEMM's per-k-tile B
        // stream is one contiguous 16 KiB block (full 128 B lines) instead of 64 B row-slices
        // at K-stride — the aiter-asm preshuffle, done once at bind. Decode keeps streaming
        // whole rows from the row-major slab; the cost is one extra slab of HBM and one host
        // permutation pass per projection.
        let i_ewt_pf = names
            .iter()
            .position(|x| *x == format!("{pfx}expert_weight_table_pf"));
        let (d_wp, wptab) = if i_ewt_pf.is_some() {
            if en.microscaled() {
                return Err(RuntimeError::Device(format!(
                    "{pfx}expert_weight_table_pf declared for an MXFP4 expert layout — the \
                     preshuffle transform is defined for 1 B/element block-fp8 payloads only"
                )));
            }
            let t_a = Instant::now();
            let d = EngineDevice::alloc(be, (n_local * 3 * w_stride).max(1))?;
            LoadProf::add(&prof.alloc_ns, t_a);
            let t = crate::orch::moe::packed_expert_table(d.base, w_stride, n_exp, owned.clone());
            (Some(d), Some(t))
        } else {
            (None, None)
        };
        // gfx950 AITER COMPANION SLAB (`expert_weight_table[_sf]_ai`): every projection again,
        // in AITER's 16x16 shuffle (`shuffle_moe_weight_16x32`), at the row-major slab's packed
        // offsets; the scales are the row-major slab's own (OCP, unscaled). The fused call reads
        // it through `ResidentWeights::companion`, the single-row decode keeps the row-major one.
        let ai_name = if *shared_fold {
            format!("{pfx}expert_weight_table_sf_ai")
        } else {
            format!("{pfx}expert_weight_table_ai")
        };
        let i_ewt_ai = names.iter().position(|x| *x == ai_name);
        let (d_ai, aitab) = if let Some(i_ai) = i_ewt_ai {
            if *ep_table
                || whole
                || resident
                || en.microscaled()
                || i_moe != 256
                || shape0.len() != 2
                || shape0[1] != 4096
                || w_stride != 256 * 4096
                || s_stride != 64 * 4
            {
                return Err(RuntimeError::Device(format!(
                    "{pfx}: the AITER companion slab requires TP block-FP8 H4096/I256 weights"
                )));
            }
            let t_a = Instant::now();
            let d = EngineDevice::alloc(be, (n_local * 3 * w_stride).max(1))?;
            LoadProf::add(&prof.alloc_ns, t_a);
            let t = crate::orch::moe::packed_expert_table(d.base, w_stride, n_exp, owned.clone());
            resident_weights.push((
                i_ai as u16,
                amd_moe_aiter::ResidentWeights::companion(d.base, w_stride, d_s.base, s_stride),
            ));
            (Some(d), Some(t))
        } else {
            (None, None)
        };
        let moe2_weight_suffix = if *ep_table {
            "expert_weight_table_moe2_ep"
        } else {
            "expert_weight_table_moe2"
        };
        let moe2_scale_suffix = if *ep_table {
            "expert_scale_table_moe2_ep"
        } else {
            "expert_scale_table_moe2"
        };
        let i_ewt_moe2 = names
            .iter()
            .position(|x| *x == format!("{pfx}{moe2_weight_suffix}"));
        let i_est_moe2 = names
            .iter()
            .position(|x| *x == format!("{pfx}{moe2_scale_suffix}"));
        if i_ewt_moe2.is_some() != i_est_moe2.is_some() {
            return Err(RuntimeError::Device(format!(
                "{pfx}: lean MoE stage-2 weight and scale companion tables must be declared together"
            )));
        }
        let (d_w2, d_s2, w2tab, s2tab) = if i_ewt_moe2.is_some() {
            if !en.microscaled() {
                return Err(RuntimeError::Device(format!(
                    "{pfx}: lean MoE stage-2 companion requires MXFP4 payloads with E8M0 scales"
                )));
            }
            let kbytes = usize::try_from(i_moe / 2).unwrap_or(0);
            let groups = usize::try_from(i_moe / 32).unwrap_or(0);
            if kbytes == 0 || groups == 0 || w_stride as usize % kbytes != 0 {
                return Err(RuntimeError::Device(format!(
                    "{pfx}: lean MoE stage-2 cannot derive down geometry from I={i_moe}, stride={w_stride}"
                )));
            }
            let rows = w_stride as usize / kbytes;
            if s_stride as usize != rows.saturating_mul(groups) {
                return Err(RuntimeError::Device(format!(
                    "{pfx}: down scale stride {s_stride} disagrees with {rows}x{groups} E8M0 rows"
                )));
            }
            let scale_stride = rows.div_ceil(256) * 256 * (groups.div_ceil(8) * 8);
            let t_a = Instant::now();
            let dw = EngineDevice::alloc(be, (n_local * w_stride).max(1))?;
            let ds = EngineDevice::alloc(be, (n_local * scale_stride as u64).max(1))?;
            LoadProf::add(&prof.alloc_ns, t_a);
            let mut wt = vec![0u64; n_exp as usize * 3];
            let mut st = vec![0u64; n_exp as usize * 3];
            for (local, e) in owned.clone().enumerate() {
                wt[e as usize * 3 + 2] = dw.base + local as u64 * w_stride;
                st[e as usize * 3 + 2] = ds.base + local as u64 * scale_stride as u64;
            }
            (Some(dw), Some(ds), Some(wt), Some(st))
        } else {
            (None, None, None, None)
        };

        // The layer's reads, IN ORDER, before any of them happens.
        //
        // Materialised up front (~3 k `String`s per layer, the same ones a
        // build-at-use loop would allocate) so a worker pool can claim entries
        // by index; workers claim in plan order, which keeps the disk reads
        // roughly sequential.
        let (shard_rank, shard_n) = if whole { (0, 1) } else { (rank, n_gpu) };
        // Scrub 0x80 (OCP -0) out of BLOCK-FP8 expert payloads on the way through the staging
        // slab — value-identical, and it is what lets the CDNA3 grouped-GEMM staging decode
        // drop its neg-0 mask (`mpf_fp8x4_to_bf16_h`, runtime/amd/op_moe.h). Never the scales
        // (f32) and never an MXFP4 payload (0x80 there is two live fp4 nibbles).
        let scrub_w = !en.microscaled() && !en.bf16();
        // Per-entry: (name, dst, bytes, scrub, pf_dst, pf_rows, pf_kbytes). pf_dst == 0 means no
        // preshuffled copy (scale entries, or the pf table not declared). Geometry per
        // projection: gate/up are [I_moe][K] row-major shards, down is [H][I_moe] — in both
        // cases the shard is [rows][kbytes] with rows*kbytes == w_stride.
        let mut plan: Vec<ExpertEntry> = Vec::with_capacity(owned.len() * 6);
        for e in owned {
            // The shared-expert fold makes the LAST table entry the shared expert: same three
            // projections, same [128,128] block-fp8 grid, same TP slice — it is shape-identical
            // to a routed expert, which is the whole reason it can be routed as one — but under
            // `shared_experts.` instead of `experts.{e}.`, and taken in its quantized spelling.
            let shared = *shared_fold && e == n_exp - 1;
            for j in 0..3 {
                let idx = e as usize * 3 + j;
                let (pf_rows, pf_k) = if j < 2 {
                    (i_moe, w_stride / i_moe)
                } else {
                    (w_stride / i_moe, i_moe)
                };
                let pf_dst = wptab.as_ref().map_or(0, |t| t[idx]);
                let w2_dst = w2tab.as_ref().or(aitab.as_ref()).map_or(0, |t| t[idx]);
                let s2_dst = s2tab.as_ref().map_or(0, |t| t[idx]);
                let down_kbytes = i_moe / 2;
                let down_rows = if down_kbytes == 0 {
                    0
                } else {
                    w_stride / down_kbytes
                };
                let down_groups = i_moe / 32;
                plan.push((
                    en.weight_of(e, j, shared),
                    wtab[idx],
                    w_stride,
                    scrub_w,
                    pf_dst,
                    pf_rows,
                    pf_k,
                    w2_dst,
                    if aitab.is_some() { pf_rows } else { down_rows },
                    if aitab.is_some() { pf_k } else { down_kbytes },
                    false,
                    shared && !en.microscaled(),
                ));
                if en.bf16() {
                    continue;
                }
                plan.push((
                    en.scale_of(e, j, shared),
                    stab[idx],
                    s_stride,
                    false,
                    0,
                    0,
                    0,
                    s2_dst,
                    down_rows,
                    down_groups,
                    true,
                    // The scale grid is f32 and the lite prep never rewrites it, so the
                    // ordinary name already resolves to the checkpoint's own.
                    false,
                ));
            }
        }
        // THE GATHER RUNS ON A WORKER POOL; the ring stays on this thread.
        //
        // One thread walking the plan was the whole load on a DeepSeek-shaped
        // checkpoint: the down projection and every 2-D scale are row shards, so
        // `slice_for` is thousands of sub-KiB strided copies per expert, and the
        // pf preshuffle is another full pass — page-fault- and latency-bound
        // work one core cannot saturate the page cache with (measured 57 s of
        // gather on a warm GLM-5.2 TP8 rank). Workers do the fault + slice +
        // preshuffle in parallel and each faults its own span in via
        // `Checkpoint::populate` first — the ~16-way concurrency the drive
        // needs on a cold cache comes from the pool itself, so this loop no
        // longer feeds the shared `Prefetcher`.
        //
        // Push order is COMPLETION order, not plan order: every entry carries
        // its precomputed device address, so the destination bytes are
        // identical either way. The ring keeps a single owner because pinned
        // staging is the SDMA correctness rule (see the note below), and the
        // bounded channel is the memory cap: at most `2 * workers` gathered
        // entries (~a few MiB each) exist at once.
        //
        // `gather_ns`/`fault_ns` become worker-summed parallel time — same
        // convention as `PrefetchStats`, and they can exceed wall clock.
        let workers = expert_gather_threads(n_gpu).min(plan.len().max(1));
        let next = std::sync::atomic::AtomicUsize::new(0);
        let stop = std::sync::atomic::AtomicBool::new(false);
        let plan = &plan;
        // Through a PINNED slab, always. The copy does not pin its source, so
        // handing it a `slice_for` gather buffer (an ordinary `Vec`) faults the
        // SDMA engine — the one trap the C reference calls out by name.
        let mut push_gathered = |g: GatheredExpert| -> Result<()> {
            prof.gather_ns.set(prof.gather_ns.get() + g.gather_ns);
            prof.fault_ns.set(prof.fault_ns.get() + g.fault_ns);
            let stage_bytes = ring.chunk();
            for (o, chunk) in g.data.chunks(stage_bytes).enumerate() {
                let t = Instant::now();
                let at = g.dst + (o * stage_bytes) as u64;
                if g.scrub {
                    ring.push_scrub_fp8_neg0(at, chunk)?;
                } else {
                    ring.push(at, chunk)?;
                }
                LoadProf::add(&prof.memcpy_ns, t);
                prof.chunks.set(prof.chunks.get() + 1);
            }
            wbytes += g.want;
            if let Some((pf_dst, shuffled)) = g.pf {
                for (o, chunk) in shuffled.chunks(stage_bytes).enumerate() {
                    let t = Instant::now();
                    ring.push_scrub_fp8_neg0(pf_dst + (o * stage_bytes) as u64, chunk)?;
                    LoadProf::add(&prof.memcpy_ns, t);
                    prof.chunks.set(prof.chunks.get() + 1);
                }
                wbytes += g.want;
            }
            if let Some((dst, shuffled)) = g.moe2 {
                for (o, chunk) in shuffled.chunks(stage_bytes).enumerate() {
                    let t = Instant::now();
                    ring.push(dst + (o * stage_bytes) as u64, chunk)?;
                    LoadProf::add(&prof.memcpy_ns, t);
                    prof.chunks.set(prof.chunks.get() + 1);
                }
                wbytes += shuffled.len() as u64;
            }
            Ok(())
        };
        std::thread::scope(|s| -> Result<()> {
            let (tx, rx) = std::sync::mpsc::sync_channel::<Result<GatheredExpert>>(workers * 2);
            for _ in 0..workers {
                let tx = tx.clone();
                let (next, stop) = (&next, &stop);
                s.spawn(move || loop {
                    if stop.load(std::sync::atomic::Ordering::Relaxed) {
                        return;
                    }
                    let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let Some(entry) = plan.get(i) else { return };
                    let r = gather_expert_entry(
                        ckpt,
                        entry,
                        shard_rank,
                        shard_n,
                        populate,
                        do_prefault,
                        resident,
                    );
                    if tx.send(r).is_err() {
                        return;
                    }
                });
            }
            drop(tx);
            // On error: stop the claimers, then keep draining so no worker is
            // left blocked in `send` when the scope joins — that would hang.
            let mut first_err = None;
            while let Ok(r) = rx.recv() {
                if first_err.is_some() {
                    continue;
                }
                if let Err(e) = r.and_then(&mut push_gathered) {
                    stop.store(true, std::sync::atomic::Ordering::Relaxed);
                    first_err = Some(e);
                }
            }
            first_err.map_or(Ok(()), Err)
        })?;
        EngineDevice::upload(be, &devp[*i_ewt], 0, as_bytes(&wtab))?;
        EngineDevice::upload(be, &devp[i_est], 0, as_bytes(&stab))?;
        if let (Some(ip), Some(tab)) = (i_ewt_pf, &wptab) {
            EngineDevice::upload(be, &devp[ip], 0, as_bytes(tab))?;
        }
        if let (Some(ia), Some(tab)) = (i_ewt_ai, &aitab) {
            EngineDevice::upload(be, &devp[ia], 0, as_bytes(tab))?;
        }
        if let (Some(iw), Some(is), Some(wt), Some(st)) = (i_ewt_moe2, i_est_moe2, &w2tab, &s2tab) {
            EngineDevice::upload(be, &devp[iw], 0, as_bytes(wt))?;
            EngineDevice::upload(be, &devp[is], 0, as_bytes(st))?;
        }
        bufs.push(d_w);
        bufs.push(d_s);
        if let Some(d) = d_wp {
            bufs.push(d);
        }
        if let Some(d) = d_w2 {
            bufs.push(d);
        }
        if let Some(d) = d_s2 {
            bufs.push(d);
        }
        if let Some(d) = d_ai {
            bufs.push(d);
        }
    }
    // No expert is bound until its copy has retired. The pointer tables above
    // are uploaded through the blocking path and name a DIFFERENT address, so
    // they are ordered by construction; the expert bytes are not.
    ring.drain()?;
    tracing::info!(
        layers = layers.len(),
        gib = format!("{:.2}", wbytes as f64 / (1u64 << 30) as f64).as_str(),
        i_moe,
        layout = layout.as_str(),
        secs = format!("{:.1}", t0.elapsed().as_secs_f64()).as_str(),
        "routed experts packed; expert pointer tables filled"
    );
    Ok((bufs, wbytes, resident_weights))
}

/// Contiguous instruction span covering every KV-row patch site, or `None` when
/// there are none.
///
/// The sites are SCATTERED in k/v pairs across all layers (Gemma-31B: `[4,664]`
/// of 676), so one contiguous slice beats a per-instruction scatter: fewer
/// bytes than the whole stream and, more importantly, ONE h2d submission
/// instead of `n_kvrow` of them. Submission overhead, not bytes, is what costs
/// here.
/// May this compiler-owned tensor skip the load-time zeroing?
///
/// The skip is a PERFORMANCE optimisation with a precondition, not a property
/// of the `kv.` namespace: it is sound only where every element is WRITTEN
/// BEFORE IT IS READ. An append-only KV cache satisfies that — attention reads
/// only `[0, kvlen)` and each row is written on the step that admits it — which
/// is why skipping it saves 11.5 GiB of memset on GLM and changes nothing.
///
/// Kimi-K3 put two things under `kv.` that do NOT satisfy it, and both were
/// silently inheriting the skip:
///
/// * the KDA RECURRENT STATE (`kv.{l}.state`, `kv.{l}.conv_state.*`). The
///   recurrence is `state = state * decay(gate) + beta * (v - state·k) ⊗ k`, so
///   it READS `state` on the very first token of the very first sequence. From
///   uninitialised HBM that is garbage folded into an accumulator over up to
///   10^6 rank-1 updates, and it never washes out.
/// * the ATTNRES SNAPSHOT RING (`kv.blkres`), which AttnRes mixes over from the
///   first layer that has a snapshot.
///
/// Neither faults and neither reports a missing weight. They are `kv.`-named
/// because `packet::names::is_checkpoint_weight` classifies by EXCLUSION, so
/// the prefix is what stops the loader demanding them of the checkpoint — it
/// was never a claim about their write-before-read discipline.
pub(super) fn kv_skips_zeroing(name: &str) -> bool {
    name.starts_with("kv.") && !is_carried_state(name)
}

/// Kimi-K3's AttnRes score weight, folded from the TWO tensors the checkpoint
/// actually ships. `None` when `name` is not one of them.
///
/// `runtime/amd/op_k3.h` states the relation as the reference implementation:
///
/// ```text
/// score_weight = norm.weight.float() * proj.weight.squeeze(0).float()
/// scores       = (k * score_weight).sum(-1)
/// ```
///
/// so the emitter declares ONE f32 `[hidden]` per site while
/// `models--moonshotai--Kimi-K3` ships two bf16 tensors — `*_res_norm.weight`
/// `[7168]` and `*_res_proj.weight` `[1, 7168]` — 93 of each, at both the
/// attention and the MLP site. Without this fold every one of those 186 handles
/// resolves to MISSING WEIGHT and no real-weight K3 run can start.
///
/// The fold is exact, not an approximation, and it is worth saying why it is
/// ALLOWED to be a plain elementwise product. The score is
/// `proj · rmsnorm(x, norm)`, and RMS normalisation scales the whole row by the
/// single scalar `1/rms(x)`. A scalar commutes out of the dot product, so
/// `proj · (x/rms · norm) == (proj ⊙ norm) · (x/rms)` — the gain can be folded
/// into the projection ahead of time and the kernel divides by the RMS itself.
/// If the norm were anything per-element-nonlinear this would not hold.
///
/// f32 because the fold is a PRODUCT OF TWO bf16 VALUES: keeping the result in
/// bf16 would round away most of what the multiply just computed, and the packet
/// declares f32 for that reason. There is no TP axis here — `[hidden]` is
/// replicated on every rank — so this runs identically at any `--num-gpus`.
/// `PLOW_KDA_PF_GROUP_GEMM`'s `…derived.in_proj_cat.weight`: this rank's slices of q|k|v|g_a|f_a|b
/// stacked by rows (`DevOp::GemmGroupPf`'s weight). Each part shards as its own checkpoint name.
/// `None` unless `name` is that derived name.
pub(super) fn kda_in_proj_cat(
    c: &crate::asset::checkpoint::Checkpoint,
    name: &str,
    rank: u32,
    n_gpu: u32,
) -> Option<Result<Vec<u8>>> {
    use crate::asset::shard::{shard_of, slice_for, Shard};
    const KDA: &[&str] = &[
        "q_proj", "k_proj", "v_proj", "g_a_proj", "f_a_proj", "b_proj",
    ];
    const QKVA: &[&str] = &["q_a_proj", "derived.kv_a_latent"];
    let (stem, parts) = match name.strip_suffix("derived.in_proj_cat.weight") {
        Some(stem) => (stem, KDA),
        None => (name.strip_suffix("derived.qkv_a_cat.weight")?, QKVA),
    };
    let mut out = Vec::new();
    for part in parts {
        let pn = format!("{stem}{part}.weight");
        let Some((src, shape)) = c.tensor_ex(&pn) else {
            return Some(Err(RuntimeError::Device(format!(
                "MISSING WEIGHT: {name} is DERIVED and needs `{pn}`"
            ))));
        };
        let want = match shard_of(&pn) {
            Shard::Replicated => src.len() as u64,
            Shard::Column => src.len() as u64 / u64::from(n_gpu),
            other => {
                return Some(Err(RuntimeError::Device(format!(
                    "{name}: part `{pn}` shards as {other:?}, not row-stackable"
                ))))
            }
        };
        match slice_for(&pn, src, shape, want, rank, n_gpu) {
            Ok(slice) => out.extend_from_slice(&slice),
            Err(e) => return Some(Err(e)),
        }
    }
    Some(Ok(out))
}

pub(super) fn fold_res_score(
    c: &crate::asset::checkpoint::Checkpoint,
    name: &str,
) -> Option<Result<Vec<u8>>> {
    let stem = name.strip_suffix("_res_score.weight")?;
    let bf16 = |n: &str| -> Option<Vec<f32>> {
        let (raw, _) = c.tensor_ex(n)?;
        Some(
            raw.chunks_exact(2)
                .map(|b| f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16))
                .collect(),
        )
    };
    let (nn, pn) = (
        format!("{stem}_res_norm.weight"),
        format!("{stem}_res_proj.weight"),
    );
    let (Some(g), Some(p)) = (bf16(&nn), bf16(&pn)) else {
        // Name matched the pattern but the sources are absent: report the pair
        // rather than the derived name, which is in no checkpoint by design.
        return Some(Err(RuntimeError::Device(format!(
            "MISSING WEIGHT: {name} is DERIVED and needs both `{nn}` and `{pn}`; \
             at least one is not in the checkpoint"
        ))));
    };
    if g.len() != p.len() {
        return Some(Err(RuntimeError::Device(format!(
            "{name}: norm is {} wide and proj is {} — they must agree",
            g.len(),
            p.len()
        ))));
    }
    let mut out = Vec::with_capacity(g.len() * 4);
    for (a, b) in g.iter().zip(&p) {
        out.extend_from_slice(&(a * b).to_le_bytes());
    }
    Some(Ok(out))
}

/// Resolve every checkpoint weight the blob declares, BEFORE anything is uploaded.
///
/// The load path used to answer "is this weight in the checkpoint, and does it bind to the
/// declared byte count?" one tensor at a time inside the upload loop, so the answer arrived
/// after every earlier tensor had already been DMA'd. On a 181 GiB/rank GLM-5.3 that is
/// minutes of upload on four ranks before a refusal that was decidable from the safetensors
/// index at t=0. This is that decision, taken once, up front.
///
/// It reads NO payload: `tensor_ex` returns a subrange of an mmap without touching it, and
/// `slice_for` only measures. The `n_gpu > 1` row-parallel skip is `touched`'s guard for the
/// same reason it has one — a row gather is the single arm that copies, and doing it twice
/// would cost more than the check is worth. Those tensors keep the old late failure; every
/// other class now fails at t=0.
///
/// The three rules below are the upload loop's own, not a second opinion about them:
/// `is_checkpoint_weight` as the gate, `fp8/` routing to the twin checkpoint, and the
/// two-spelling lookup. Getting any of them wrong here would refuse a load that works.
pub(super) fn preflight_weights(
    blob: &DevBlob,
    shards: &crate::asset::shard::DeclaredShards,
    ckpt: Option<&crate::asset::checkpoint::Checkpoint>,
    fp8_ckpt: Option<&crate::asset::checkpoint::Checkpoint>,
    rank: u32,
    n_gpu: u32,
) -> Result<()> {
    for td in &blob.tensors {
        if !packet::names::is_checkpoint_weight(&td.name) {
            continue;
        }
        let is_fp8 = td.name.starts_with("fp8/");
        let Some(c) = (if is_fp8 { fp8_ckpt } else { ckpt }) else {
            // No checkpoint at all is not this function's error: the loop reports the
            // missing `PLOW_FP8_DIR`, and a checkpoint-less bind is a legal packet-only load.
            continue;
        };
        let stripped = td.name.strip_prefix("fp8/").unwrap_or(&td.name);
        // DERIVED, and in no checkpoint by design — `fold_res_score` builds it from a norm
        // and a proj. Without this exemption a Kimi-K3 load reports 186 false MISSING
        // WEIGHTs before it starts.
        if stripped.ends_with("_res_score.weight")
            || stripped.ends_with(".derived.in_proj_cat.weight")
            || stripped.ends_with(".derived.qkv_a_cat.weight")
        {
            continue;
        }
        let Some((src, shape)) = c.tensor_ex(&td.name).or_else(|| c.tensor_ex(stripped)) else {
            return Err(RuntimeError::Device(format!(
                "MISSING WEIGHT: {} (tried that name and the `fp8/`-stripped form{}) \
                 — refused before the upload, not after it",
                td.name,
                if is_fp8 { " in PLOW_FP8_DIR" } else { "" }
            )));
        };
        // The DSA indexer's two projections are declared bf16 and may be block-fp8 on disk;
        // `plan` is the only thing that can tell a bindable one from a refusable one, and it
        // must be asked BEFORE `slice_for`, which would reject the fp8 byte count outright.
        if let Some(plan) = crate::asset::dsa_indexer::plan(c, stripped, td.bytes) {
            plan?;
            continue;
        }
        // A row-parallel gather is the one arm that allocates. Skipped for exactly the
        // shapes `touched` skips it for; everything else is measured here.
        let axis = shards.axis(stripped);
        let row = n_gpu > 1 && shape.len() == 2 && axis == crate::asset::shard::Shard::Row;
        if !row {
            crate::asset::shard::slice_for_as(stripped, axis, src, shape, td.bytes, rank, n_gpu)?;
        }
    }
    Ok(())
}

/// A `kv.`-namespace tensor that CARRIES STATE ACROSS TOKENS rather than being
/// appended to — the KDA recurrent state, its three conv windows, and the AttnRes
/// snapshot ring.
///
/// Two callers, and separating them was the bug. [`kv_skips_zeroing`] asks whether
/// LOAD may skip the memset; [`AmdEngine::begin_slot`] asks what a NEW SEQUENCE
/// must clear. Those are the same set for the same reason — these tensors are read
/// before they are written — but they were not the same code, and only the first
/// existed. So the state was correctly zeroed once at model load and then never
/// again: request 2 inherited request 1's recurrence and conv windows, and a
/// linear-attention model conditioned on the previous conversation. Nothing faults
/// and nothing reports a missing weight; the second answer is merely wrong, in a
/// way that reads as fluent.
///
/// Substring, not suffix: `conv_state.q`/`.k`/`.v` are three tensors under one
/// idea, and a future `kv.{l}.state.v` must not slip through a match written
/// against today's exact spellings.
pub(super) fn is_carried_state(name: &str) -> bool {
    name.starts_with("kv.") && (name.contains("state") || name.contains("blkres"))
}

pub(super) fn is_tp_collective(op: u16) -> bool {
    matches!(
        DevOp::from_u16(op),
        Some(
            DevOp::XReduce
                | DevOp::XReduceTwoShot
                | DevOp::XReduceAddNorm
                | DevOp::XArgmaxFin
                | DevOp::XReduceScatter
                | DevOp::XAllGather
                | DevOp::XAllToAllHeads
                | DevOp::XDcpGather
        )
    )
}

/// The table `plow_xctr_audit` scans: `insts` filtered to TP collectives, in program order.
pub(super) fn xaudit_insts(insts: &[DevInst64]) -> Vec<DevInst64> {
    insts
        .iter()
        .copied()
        .filter(|d| is_tp_collective(d.op))
        .collect()
}

pub(super) fn patch_tp_xaudit(insts: &mut [DevInst64], status_id: u32) {
    for d in insts {
        if is_tp_collective(d.op) {
            d.fj[2] = status_id + 1;
        }
    }
}
