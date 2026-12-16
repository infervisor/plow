use super::*;

/// This rank's place in a TP group — everything the engine needs from
/// [`crate::exec::tp::TpGroup`], as plain device addresses.
///
/// Deliberately NOT a borrow of `TpRank`. The engine needs four numbers and a
/// base address; taking the rank itself would couple the AMD engine to the group
/// type, drag an `Arc<dyn Backend>` alongside the `Arc<HsaBackend>` it already
/// holds, and make the binding untestable without eight GPUs. Every field here
/// is one `TpRank` accessor.
#[derive(Clone, Copy, Debug)]
pub struct TpBind {
    /// This rank's index in the group — `PlowProgram::rank`.
    pub rank: u32,
    /// TP degree — `PlowProgram::n_gpu`.
    ///
    /// The interpreter's convention is that **0 means single-GPU** (`n_gpu: 0`
    /// in [`AmdEngine::kernarg`] when there is no group), so this is never 0
    /// here; a group of one is still `1`.
    pub n_gpu: u32,
    /// `[n_gpu]` device table of every rank's peer-region base —
    /// `PlowProgram::peer_scratch`. From `TpRank::peer_scratch_table`.
    pub peer_table: u64,
    /// This rank's cross-GPU counters, inside its own peer region —
    /// `PlowProgram::xctr`. From `TpRank::xctr`.
    pub xctr: u64,
    /// Reserved xctr id used by the compact device audit status line.
    pub xstatus_id: u32,
    /// This rank's peer-region base (`peer_scratch[rank]`). `act.og_tp` binds at
    /// offset 0 and `act.dg_tp` at [`TpBind::slot_b`], so the row-parallel
    /// o_proj/down write their partials where peers can read them.
    pub scratch_base: u64,
    /// Byte offset of partial slot B — `DevBlob::tp`'s `slot_bytes`, which is
    /// what `devgen` baked into every `XReduce`'s `i[2]`. Read from the blob
    /// rather than recomputed: a host that computed its own would put `dg_tp`
    /// where no peer reads it, and nothing would say so.
    pub slot_b: u64,
}

#[derive(Clone, Copy)]
#[repr(C)]
pub(super) struct XAuditArgs {
    pub(super) insts: u64,
    pub(super) n_inst: u32,
    pub(super) _pad: u32,
    pub(super) xctr: u64,
    pub(super) n_xctr: u32,
    pub(super) n_gpu: u32,
    pub(super) status: u64,
}

#[derive(Clone, Copy)]
#[repr(C)]
pub(super) struct TokenCaptureArgs {
    pub(super) ids: u64,
    pub(super) ring: u64,
    pub(super) step: u32,
    pub(super) quantum: u32,
    pub(super) batch: u32,
}

/// Ceiling on the AMD deferred-read decode quantum.
///
/// 4 put it BELOW the nominal `--multistep` default of 8, so the knob's own default was
/// unreachable on this backend. Nothing device-side is sized by it: `plow_token_capture` takes
/// `step`/`quantum`/`batch` as runtime arguments, `d_token_ring` is allocated from it
/// (`batch * steps * 4` bytes), and `read_token_capture` stages through `h_scalar`, which is at
/// least 64 KiB against a 640-byte read at batch 20.
pub(crate) const DEFERRED_TOKEN_MAX_STEPS: usize = 8;

#[derive(Clone, Copy)]
#[repr(C)]
pub(super) struct StateClearRange {
    pub(super) base: u64,
    pub(super) slot_stride: u64,
    pub(super) words: u32,
    pub(super) _pad: u32,
}

#[derive(Clone, Copy)]
#[repr(C)]
pub(super) struct StateClearArgs {
    pub(super) ranges: u64,
    pub(super) n_ranges: u32,
    pub(super) slot: u32,
}

pub(super) const STATE_CLEAR_CHUNK: u64 = 256 * 1024;

pub(super) fn state_clear_ranges(
    devp: &[DeviceMem],
    carried: &[(usize, u64)],
) -> Result<Vec<StateClearRange>> {
    let mut out = Vec::new();
    for &(i, stride) in carried {
        let m = devp.get(i).ok_or_else(|| {
            RuntimeError::Device(format!("carried-state tensor index {i} is out of range"))
        })?;
        if m.base == 0 || stride == 0 {
            continue;
        }
        if m.base % 4 != 0 || stride % 4 != 0 {
            return Err(RuntimeError::Device(format!(
                "carried-state range {i} is not u32-aligned: base={:#x} stride={stride}",
                m.base
            )));
        }
        let mut off = 0;
        while off < stride {
            let bytes = (stride - off).min(STATE_CLEAR_CHUNK);
            out.push(StateClearRange {
                base: m.base + off,
                slot_stride: stride,
                words: u32::try_from(bytes / 4).map_err(|_| {
                    RuntimeError::Device(format!("carried-state clear chunk is too large: {bytes}"))
                })?,
                _pad: 0,
            });
            off += bytes;
        }
    }
    Ok(out)
}

/// [`AmdEngine::chunk_steps_from`] over any rung lookup. Each entry of `chunks` is both the bucket
/// and the row advance, so only a chunk clipped by `n_prompt` runs fewer rows than its bucket.
pub(crate) fn chunk_steps_over(
    prog_for: impl Fn(u32) -> Option<usize>,
    chunks: &[u32],
    from: u32,
    n_prompt: u32,
) -> Result<Vec<ChunkStep>> {
    let mut out = Vec::with_capacity(chunks.len());
    let mut c0 = from;
    for &ch in chunks {
        if c0 >= n_prompt {
            break;
        }
        let prog = prog_for(ch)
            .ok_or_else(|| RuntimeError::Device(format!("no compiled bucket for chunk T={ch}")))?;
        out.push(ChunkStep {
            prog,
            c0,
            clen: (n_prompt - c0).min(ch),
        });
        c0 += ch;
    }
    Ok(out)
}

/// The program one chunk runs: the bucket's row-split `sibling` only for a full chunk the sibling
/// can key. The all-to-all arm (`PLOW_GLM_ROWSPLIT_ATTN`) needs every row to own the 2048 causal
/// keys; the row-band arm (`rowband`, `PLOW_GLM_ROWBAND_ATTN`) also takes a chunk whose low bands
/// read every causal key (`amd_sparse_mla::band_keys`), which includes a first chunk at prior 0.
/// Every other chunk runs the bucket exactly as without the lever.
pub(crate) fn rowsplit_chunk_prog(
    step: ChunkStep,
    bucket_rows: u32,
    sibling: Option<usize>,
    rowband: bool,
) -> usize {
    let keyed = if rowband {
        amd_sparse_mla::rowsplit_prior_ok(step.c0, bucket_rows / 8)
    } else {
        step.c0 >= amd_sparse_mla::SPAN_MIN_PRIOR
    };
    match sibling {
        Some(s) if step.clen == bucket_rows && keyed => s,
        _ => step.prog,
    }
}

/// One chunk of a prefill plan: which bucket program runs it, and over which
/// absolute token range.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChunkStep {
    /// Index of the compiled bucket program.
    pub prog: usize,
    /// Absolute position of the chunk's first row.
    pub c0: u32,
    /// REAL rows in the chunk; rows `[clen, t)` are padding.
    pub clen: u32,
}

/// One decode rung's MLA KV-split sites, plus the host image the patch edits.
///
/// The image is OWNED here rather than taken from `h_inst`: that pinned slab holds
/// only the WIDEST decode program, and a `PLOW_DECODE_BATCH_LADDER` blob dispatches
/// a NARROWER rung whenever the mux admits fewer sequences
/// (`decode_step_batched_at(.., dp)`). Patching only the widest would leave the rung
/// that actually runs on its baked split count — a silent no-op that reads as a
/// clean null. Every rung is therefore patched, so whichever the mux picks is right.
pub(super) struct MlaNsplitProg {
    /// Index into `progs`.
    pub(super) prog: usize,
    /// Offsets into `image` (NOT instruction indices) whose `i[4]` is the split
    /// count — flash AND merge, which stride the same partials.
    pub(super) sites: Vec<usize>,
    /// First instruction of `image` within the program.
    pub(super) lo: usize,
    /// `insts[lo ..= hi]`, patched in place and uploaded whole.
    pub(super) image: Vec<DevInst64>,
}

/// MLA KV-split state under `PLOW_MLA_NS_LIVE`.
///
/// `cur` exists so the step pays nothing in the common case: the live count is a
/// step function of `kv_len` (it moves only at a multiple of `NS_PER`, and not at
/// all below `NS_FLOOR * NS_PER`), so the patch + upload runs a handful of times
/// over a whole generation rather than every token. That is also why the upload
/// is an ordinary `upload` (which page-locks its source per call) rather than the
/// pinned-slab path `patch_kvrow` needs: this is not the hot path.
pub(super) struct MlaNsplit {
    /// One entry per decode rung, all sharing `baked`/`cur`.
    pub(super) progs: Vec<MlaNsplitProg>,
    /// What the emitter wrote, from its `max_ctx`. A ceiling: buffers are sized
    /// for it and the live value only ever goes down.
    pub(super) baked: u32,
    /// What is resident on the device right now.
    pub(super) cur: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct PackedPrefillBinding {
    pub(super) prog: usize,
    pub(super) n_spans: u32,
    pub(super) n_rows: u32,
    /// A token-batch body: the kernarg also carries the `PlowTokenBatch` descriptor pointer.
    pub(super) token_batch: bool,
}

pub(super) fn validate_packed_prefill(
    prog: usize,
    rung: u32,
    batch: usize,
    spans: &[PrefillSpan],
    parked: &[u32],
) -> Result<PackedPrefillBinding> {
    if spans.is_empty() {
        return Err(RuntimeError::Device(
            "packed prefill requires at least one span".into(),
        ));
    }
    let prog_u32 = u32::try_from(prog)
        .map_err(|_| RuntimeError::Device(format!("prefill program index {prog} exceeds u32")))?;
    let rows = validate_amd_packed_rows(prog_u32, 0, rung, batch, spans, parked)
        .map_err(|error| RuntimeError::Device(format!("packed prefill: {error}")))?;
    Ok(PackedPrefillBinding {
        prog,
        n_spans: rows.n_spans,
        n_rows: rung,
        token_batch: false,
    })
}

pub(super) fn validate_packed_prompt_slices(
    rung: u32,
    spans: &[PrefillSpan],
    prompt_slices: &[&[u32]],
) -> Result<u32> {
    if spans.len() != prompt_slices.len() {
        return Err(RuntimeError::Device(format!(
            "packed prefill has {} spans but {} prompt slices",
            spans.len(),
            prompt_slices.len()
        )));
    }
    let mut rows = 0u32;
    for (i, (span, prompt)) in spans.iter().zip(prompt_slices).enumerate() {
        if prompt.len() != span.n_rows as usize {
            return Err(RuntimeError::Device(format!(
                "packed prefill span {i} has {} rows but its prompt slice has {} tokens",
                span.n_rows,
                prompt.len()
            )));
        }
        rows = rows.checked_add(span.n_rows).ok_or_else(|| {
            RuntimeError::Device("packed prefill prompt row count overflows u32".into())
        })?;
    }
    if rows == 0 || rows > rung {
        return Err(RuntimeError::Device(format!(
            "packed prefill prompt slices contribute {rows} rows for rung {rung}"
        )));
    }
    Ok(rows)
}

pub(super) fn stage_packed_prompt_rows(
    stage: &mut [u8],
    rung: u32,
    spans: &[PrefillSpan],
    prompt_slices: &[&[u32]],
) -> Result<u32> {
    let rows = validate_packed_prompt_slices(rung, spans, prompt_slices)?;
    let bytes = rung as usize * 4;
    if stage.len() < bytes * 2 {
        return Err(RuntimeError::Device(format!(
            "packed prefill input staging has {} bytes, needs {}",
            stage.len(),
            bytes * 2
        )));
    }
    stage[..bytes * 2].fill(0);
    for (span, prompt) in spans.iter().zip(prompt_slices) {
        for (local, &id) in prompt.iter().enumerate() {
            let row = span.row0 as usize + local;
            stage[row * 4..row * 4 + 4].copy_from_slice(&id.to_le_bytes());
            let pos = span.kv_row0 + local as u32;
            let off = bytes + row * 4;
            stage[off..off + 4].copy_from_slice(&pos.to_le_bytes());
        }
    }
    Ok(rows)
}

/// Bytes of the `PlowTokenBatch` header (`runtime/common/dev_isa.h`: 8 u32 + 5 pointers).
pub(super) const TOKEN_BATCH_HEADER_BYTES: usize = 72;

impl AmdEngine {
    /// Write the shared `PlowTokenBatch` descriptor for a slot-band body step: header, then
    /// `input_ids`, `positions`, `active` (`row_capacity` each) and `sample_rows_idx` (the band,
    /// identity — every band row is sampled on the device, the host reads the rows it planned).
    /// `spans` points at the packed span table uploaded just before, so the two views agree.
    pub(super) fn upload_token_batch_descriptor(
        &mut self,
        plan: &plow_asset::mixed_step::Plan,
        rung: u32,
        band: u32,
    ) -> Result<()> {
        let cap = self.prefill_row_capacity;
        let (Some(d), Some(h)) = (self.d_token_batch.as_ref(), self.h_token_batch.as_mut()) else {
            return Err(RuntimeError::Device(
                "token-batch descriptor storage was not allocated (no body programs at load)"
                    .into(),
            ));
        };
        let ids_off = TOKEN_BATCH_HEADER_BYTES;
        let pos_off = ids_off + cap * 4;
        let act_off = pos_off + cap * 4;
        let smp_off = act_off + cap * 4;
        let total = smp_off + band as usize * 4;
        let s = h.as_mut_slice();
        if s.len() < total || plan.rows.len() > cap {
            return Err(RuntimeError::Device(format!(
                "token-batch descriptor staging has {} bytes, needs {total}",
                s.len()
            )));
        }
        s[..total].fill(0);
        let header: [u32; 8] = [
            packet::dev::TOKEN_BATCH_VERSION,
            rung,
            plan.real_rows,
            band,
            plan.prefill_spans.len() as u32,
            0,
            0,
            0,
        ];
        for (i, w) in header.iter().enumerate() {
            s[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
        }
        let pointers: [u64; 5] = [
            self.d_prefill_spans.base,
            d.base + ids_off as u64,
            d.base + pos_off as u64,
            d.base + act_off as u64,
            d.base + smp_off as u64,
        ];
        for (i, p) in pointers.iter().enumerate() {
            let at = 32 + i * 8;
            s[at..at + 8].copy_from_slice(&p.to_le_bytes());
        }
        for (row, r) in plan.rows.iter().enumerate() {
            s[ids_off + row * 4..ids_off + row * 4 + 4].copy_from_slice(&r.token.to_le_bytes());
            s[pos_off + row * 4..pos_off + row * 4 + 4].copy_from_slice(&r.position.to_le_bytes());
            let active = u32::from(plan.parked[row] == 0);
            s[act_off + row * 4..act_off + row * 4 + 4].copy_from_slice(&active.to_le_bytes());
        }
        for t in 0..band as usize {
            s[smp_off + t * 4..smp_off + t * 4 + 4].copy_from_slice(&(t as u32).to_le_bytes());
        }
        self.be.memcpy_htod_pinned(d.base, &h.as_slice()[..total])
    }
}

/// The slot-band width a token-batch body samples: its selection stage's `n_batch`.
pub(super) fn token_batch_band(insts: &[DevInst64]) -> Option<u32> {
    insts
        .iter()
        .find(|d| d.op == DevOp::Argmax as u16)
        .map(|d| d.i[1])
        .filter(|&band| band > 0)
}

/// `PlowKvSpan` (`runtime/common/dev_isa.h`): one request's rows and KV addressing for the
/// host-launched sparse-prefill kernels. `kv_base` is an explicit cache-row offset, never
/// recomputed from the slot on the device.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct KvSpan {
    pub row0: u32,
    pub n_rows: u32,
    pub kv_row0: u32,
    pub kv_len: u32,
    pub kv_base: u32,
    pub _pad: [u32; 3],
}

pub(super) const _: () = assert!(std::mem::size_of::<KvSpan>() == 32);

/// The `PlowKvSpan` table of a staged packed binding: cache row 0 of slot `s` is `s * kv_rows`
/// rows into the (slot-0-based) cache tensors, `kv_rows` being the packet's context capacity.
pub(crate) fn kv_span_table(spans: &[PrefillSpan], kv_rows: u32) -> Result<Vec<KvSpan>> {
    spans
        .iter()
        .map(|s| {
            let kv_base = s.slot.checked_mul(kv_rows).ok_or_else(|| {
                RuntimeError::Device(format!(
                    "packed span slot {} * ctx {kv_rows} overflows the KV span table",
                    s.slot
                ))
            })?;
            Ok(KvSpan {
                row0: s.row0,
                n_rows: s.n_rows,
                kv_row0: s.kv_row0,
                kv_len: s.kv_len,
                kv_base,
                _pad: [0; 3],
            })
        })
        .collect()
}

pub(super) fn check_packed_prefill_dispatch(
    binding: Option<PackedPrefillBinding>,
    prog: usize,
) -> Result<()> {
    if let Some(bound) = binding.filter(|b| b.prog != prog) {
        return Err(RuntimeError::Device(format!(
            "packed-prefill metadata is staged for program {}, refusing to dispatch program {prog}; clear or restage it first",
            bound.prog
        )));
    }
    Ok(())
}

pub(super) fn packed_prefill_kernarg(
    binding: Option<PackedPrefillBinding>,
    prog: usize,
    spans: u64,
    parked: u64,
) -> (u64, u64, u32, u32) {
    match binding.filter(|b| b.prog == prog) {
        Some(b) => (spans, parked, b.n_spans, b.n_rows),
        None => (0, 0, 0, 0),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PackedSegmentRoute {
    Primary,
    MlaNorm,
    MlaFlash,
    Kda,
    /// A token-batch body's slot-band attention segment: the decode object, whose inventory
    /// carries the batched MLA decode / index arms the band runs.
    Band,
}

pub(super) fn packed_segment_route(
    active: bool,
    class: u8,
    mla_norm: bool,
    mla_flash: bool,
    kda: bool,
) -> Result<PackedSegmentRoute> {
    // The KDA family object is also the spill-isolation object for ordinary prefill.  Its
    // capability marker proves it supports null packed metadata; older packed-only objects
    // are never loaded into `kda` and retain the primary fallback here.
    if class == 7 && kda {
        return Ok(PackedSegmentRoute::Kda);
    }
    if !active {
        return Ok(PackedSegmentRoute::Primary);
    }
    if class == 0 || class == 8 {
        return Ok(PackedSegmentRoute::Primary);
    }
    let (available, route, name) = match class {
        5 => (mla_norm, PackedSegmentRoute::MlaNorm, "MLA norm/cache"),
        6 => (mla_flash, PackedSegmentRoute::MlaFlash, "MLA flash"),
        7 => (kda, PackedSegmentRoute::Kda, "KDA"),
        packet::devbuild::TOKEN_BATCH_BAND_SEGMENT_CLASS => {
            (true, PackedSegmentRoute::Band, "token-batch band")
        }
        _ => {
            return Err(RuntimeError::Device(format!(
                "packed-prefill segment has unknown operator-family class {class}"
            )))
        }
    };
    if !available {
        return Err(RuntimeError::Device(format!(
            "packed-prefill {name} segment has no exact capability object; refusing to fall \
             back to the production interpreter"
        )));
    }
    Ok(route)
}

/// Resolve a prefill program to the PACKED topology that serves it: itself when it already is
/// a packed sibling, else the sibling of the same width, else itself (a legacy single-topology
/// blob). A decode rung has no packed form and answers `None`.
///
/// The search is by ROLE and WIDTH, so it does not care where the sibling sits in the table.
pub(super) fn packed_prefill_topology_index(
    requested: usize,
    n_prog: usize,
    role: impl Fn(usize) -> Option<ProgramRole>,
) -> Option<usize> {
    let requested_role = role(requested)?;
    if requested_role.is_decode_rung() {
        return None;
    }
    if requested_role.is_packed_sibling() {
        return Some(requested);
    }
    let rows = requested_role.rows();
    (0..n_prog)
        .find(|&candidate| role(candidate) == Some(ProgramRole::PackedSibling { of_rows: rows }))
        .or(Some(requested))
}

/// Per-program local counter-bank state.
///
/// TP keeps `current` on the bank used by the last dispatch so diagnostic
/// snapshots still read that dispatch's counters. The other bank must be
/// re-armed successfully before a later TP dispatch may select it.
pub(super) struct CounterBankState {
    pub(super) current: Cell<u32>,
    pub(super) inactive_ready: Cell<bool>,
}

impl CounterBankState {
    pub(super) fn new() -> Self {
        Self {
            current: Cell::new(0),
            // Both banks are zeroed at allocation time.
            inactive_ready: Cell::new(true),
        }
    }

    pub(super) fn current(&self) -> u32 {
        self.current.get()
    }

    pub(super) fn inactive(&self) -> u32 {
        1 - self.current()
    }

    pub(super) fn inactive_ready(&self) -> bool {
        self.inactive_ready.get()
    }

    /// Select the already-clean inactive bank for a TP dispatch.
    ///
    /// Returns `false` for the single-bank fallback, whose caller must re-arm
    /// the current bank synchronously. A failed/omitted inactive clear leaves
    /// `inactive_ready == false`, so stale local counters cannot be reused.
    pub(super) fn begin_tp(&self, double_buffered: bool) -> std::result::Result<bool, ()> {
        if !double_buffered {
            return Ok(false);
        }
        if !self.inactive_ready.replace(false) {
            return Err(());
        }
        self.current.set(self.inactive());
        Ok(true)
    }

    pub(super) fn mark_inactive_ready(&self) {
        self.inactive_ready.set(true);
    }

    pub(super) fn select_rearmed_inactive(&self) {
        self.current.set(self.inactive());
        // The old current bank was dirtied by the dispatch that just launched.
        self.inactive_ready.set(false);
    }
}

/// One program's device-resident tables.
pub(super) struct AmdProg {
    pub(super) t: u32,
    /// What this program is FOR (`packet::devbuild::ProgramRole`), copied from the blob.
    pub(super) role: packet::devbuild::ProgramRole,
    /// Runs the gathered (DSA) attention arm — indexer plus sparse flash — whose cost is set by
    /// the selection width, not the prior context. Decides long-context tail placement, and a
    /// span packed onto it needs `kv_row0 >= amd_sparse_mla::SPAN_MIN_PRIOR` (fixed-width CSR).
    pub(super) sparse_prefill: bool,
    pub(super) packed_dense: bool,
    pub(super) packed_dense_error: Option<String>,
    pub(super) packed_needs_mla: bool,
    pub(super) packed_mla_compatible: bool,
    pub(super) packed_mla_segmented: bool,
    /// A packed sibling whose tail samples every span's last row (`RowGather` over the host's
    /// `in.pf_term` table): the most spans one launch may carry. 0 = the tail samples one row.
    pub(super) packed_terms: u32,
    /// A packed sibling / body with the sparse chain that the loaded objects cannot run per
    /// span, by name (`packed_sparse_refusal`). `check_packed_prefill_program` refuses it.
    pub(super) packed_sparse_error: Option<String>,
    pub(super) packed_needs_kda: bool,
    pub(super) packed_kda_compatible: bool,
    pub(super) packed_kda_segmented: bool,
    /// `PLOW_AMD_RIDER_KDA`: per segment, the rider chain of the KDA layer whose conv3 it runs.
    pub(super) kda_rider: Option<Vec<Option<KdaRiderArgs>>>,
    /// §3/§5.4 of `plans/unified-token-batch.md`, from
    /// [`crate::exec::amd::packed::recurrent_span_limit`]: `Ok(n)` = at most `n` request spans in
    /// one packed launch, `Err(msg)` = this program's recurrent operators have no packed form at
    /// all and `msg` names which one. Computed once at load, not per tick.
    pub(super) packed_recurrent_spans: std::result::Result<u32, String>,
    /// [`token_batch_body_native_routes`] for a token-batch body; `Ok` for every other program.
    pub(super) token_batch_native_routes: std::result::Result<(), String>,
    pub(super) trace_records: usize,
    pub(super) n_counter: u32,
    pub(super) d_inst: DeviceMem,
    /// The program's collective instructions only. `plow_xctr_audit` derives each gate's
    /// expectation from collective opcodes and skips every other instruction, so scanning this
    /// table gives the same verdict without walking the whole program once per gate.
    pub(super) d_xaudit_inst: DeviceMem,
    pub(super) n_xaudit_inst: u32,
    pub(super) d_stream: DeviceMem,
    pub(super) d_sofs: DeviceMem,
    pub(super) d_slen: DeviceMem,
    pub(super) d_waits: DeviceMem,
    pub(super) d_succs: DeviceMem,
    pub(super) d_ctr: DeviceMem,
    /// `[n_cu][n_seg+1]` per-(CU, segment) window bounds into each CU's own
    /// stream slice, so a segment launch starts at its own first entry instead
    /// of rescanning the whole stream and filtering. The static path's analogue
    /// of `AmdGq::d_seg_ofs`. Derived from the uploaded stream, never read from
    /// the blob — see `PlowProgram::seg_ofs` in `runtime/common/dev_isa.h`.
    pub(super) d_seg_ofs: DeviceMem,
    /// `[n_seg]` wave classes.
    pub(super) seg_class: Vec<u8>,
    pub(super) small_mla_segment: Vec<bool>,
    pub(super) small_mla_split_segments: Vec<bool>,
    pub(super) small_mla_split_sites: Vec<mla_prefill::SplitSite>,
    /// Ordered decode route for each segment. Raw KDA entries carry fully resolved rank-local
    /// kernargs, so the hot launch path performs no descriptor parsing or allocation.
    pub(super) decode_routes: Vec<DecodeSegmentRoute>,
    /// Optional raw gfx950 route for a pure MXFP4 grouped-MoE Down+Combine segment.
    pub(super) prefill_routes: Vec<PrefillSegmentRoute>,
    /// `PLOW_PREFILL_SEG_TIMING` only: each segment's instruction ops, `Op*count` (diagnostic).
    pub(super) seg_ops: Vec<String>,
    /// `PLOW_SEG_GEOM` per segment: the interpreter launch's override, and the raw route's grid
    /// (0 = shipped). Empty when unset.
    pub(super) seg_geom_interp: Vec<seg_geom::SegGeom>,
    pub(super) seg_geom_route: Vec<u32>,
    /// Per segment: the sparse flash segment whose active route leaves this `IndexUnionPf` unread.
    pub(super) union_skip: Vec<Option<usize>>,
    /// Immutable device-side typed arguments for raw XR+AttnRes routes. Routes retain only their
    /// addresses; this owner therefore keeps every pointer valid across queued segment launches.
    pub(super) _xreduce_attnres_args: Vec<DeviceMem>,
    /// `[n_seg]` pure packed-consumer family: 5=MLA norm/cache, 6=MLA flash,
    /// 7=serial KDA, 0=not safely routable to a family object.
    pub(super) packed_seg_family: Vec<u8>,
    /// Pure rank-local seam norms. Their local band rows must not consume global packed spans.
    pub(super) packed_plain_segment: Vec<bool>,
    /// Pure dense bf16 MLA segments eligible for the dedicated gfx950 V2+SV object.
    pub(super) raw_mla_v2_segment: Vec<bool>,
    /// Global-queue tables; `None` when the blob carries no GQ appendix.
    pub(super) gq: Option<AmdGq>,
    /// L2-domain placement (`PLOW_L2_PLACE`): XCD queues per ordered segment, or 0.
    pub(super) l2_domains: u32,
    /// Base counter id of the two-level maintenance scratch; 0 = off. See `DevProgram::hier_base`.
    pub(super) hier_base: u32,
    /// Bytes in ONE counter bank — `n_counter * CTR_STRIDE_U32 * 4`, i.e. what
    /// the old single-bank allocation was in total.
    pub(super) ctr_span: u64,
    /// Local counter/cursor bank state. See [`AmdEngine::run`] and the TP
    /// begin/post-launch methods.
    pub(super) bank: CounterBankState,
}

pub(super) fn program_hier_base(p: &DevProg) -> u32 {
    // Token-batch bodies shrink packet block counts to the live row set at dispatch. Their
    // emitted NPER values describe the full rung, so a hierarchical rendezvous would wait for
    // slices that the patched packet no longer launches. Keep the per-XCD queue windows, but use
    // the ordinary per-workgroup gate until NPER is patched with the body.
    if p.l2_domains == 0 || p.role.is_token_batch_body() {
        return 0;
    }
    p.n_counter
        .saturating_sub(3 * p.insts.len() as u32 * p.l2_domains)
}

pub(super) struct AmdGq {
    pub(super) d_stream: DeviceMem,
    pub(super) d_seg_ofs: DeviceMem,
    /// One cursor LINE per segment, not one word. RUNSEG enqueues every
    /// segment without a host wait and zeroes state once before the loop, so a
    /// shared cursor would be corrupted by the segment that ran first.
    pub(super) d_cursor: DeviceMem,
    pub(super) n_seg: u32,
    /// Bytes in ONE cursor bank. The allocation holds `ctr_banks` of them.
    pub(super) cur_span: u64,
}
